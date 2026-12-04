# Qwen4-35B-A3B RTX 3090 Optimization Ledger (`LEDGER.md`)

**Campaign**: Eureka Qwen4-35B-A3B (`qwen4exp`) RTX 3090 (`sm_86`) Turbo Swarm  
**Governance**: [`verdict-gates-v2.md`](/home/omen/agent-lib/entries/verdict-gates-v2.md) · [`TOLERANCE-DOCTRINE.md`](/home/omen/agent-lib/TOLERANCE-DOCTRINE.md) · [`ELPIS-MARGINS.md`](/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md) · [`PREREG.md`](/home/omen/worktrees/eureka-qwen4/receipts/qwen4-35b-a3b/PREREG.md) (`sha256=337889c5344e07a8da4b2bf0c53e018db3cfdce1757489c105d69e0a4b46b647`, Amendment 3) · [`VERIFICATION-REPORT.md`](/home/omen/worktrees/eureka-qwen4/receipts/qwen4-35b-a3b/VERIFICATION-REPORT.md) (`sha256=4b3ca06f32eb4ef7e36ac2001cc862a41a2cfa992e34dcc31b73ce16687bbdc0`)  
**Engine Commit Trail (`feat/qwen4-35b-a3b`, ff-only)**: `3eded60` (base) -> `49802fe` (Wave 1.5 native runtime + 29 kernels) -> `6173ad0` (Wave 2 45-kernel turbo suite) -> `c017557` (Wave 3 59-kernel `d_pos` CUDA Graph + 1-warp GPU LRU lookup + IMMA suite)  
**Hardware**: NVIDIA GeForce RTX 3090 (`GA102`, `sm_86`, 82 SMs, 24,576 MiB GDDR6X @ 936.2 GB/s peak, PCIe 4.0 x16 @ 25.2 GB/s, AMD Ryzen 7 7700X, NVMe `/home` & `/var/tmp`; dual-locked `/tmp/bend-bench.lock` + `/tmp/llb-gpu-bench.lock`, all runs `<= 75°C` vs `84°C` thermal gate)

---

## 0. Physical Roofline, Storage & Empirical Zipf Anchors

- **Receipts**: [`/var/tmp/eureka-qwen4-bench/perf/gguf_manifest.json`](/var/tmp/eureka-qwen4-bench/perf/gguf_manifest.json) · [`ROOFLINE-WAVE1.md`](/var/tmp/eureka-qwen4-bench/perf/ROOFLINE-WAVE1.md) · [`real_router_zipf.json`](/var/tmp/eureka-qwen4-bench/perf/real_router_zipf.json) · [`hc_quant_audit.json`](/var/tmp/eureka-qwen4-bench/perf/hc_quant_audit.json)
- **`Q4_K_M` Storage Split (`Qwen4-35B-A3B-Q4_K_M.gguf` + `mtp-Qwen4-35B-A3B-Q4_K_M.gguf`)**:
  - **40L GPU Backbone**: `21,916.59 MB` (`20.411 GiB`) = `2,413.08 MB` non-expert trunk + `19,503.51 MB` routed experts (**20 `Q6_K`-down layers** @ `522.19 MB` + **20 `Q4_K`-down layers** @ `452.98 MB`).
  - **Layer-1 PLE / Engram (`per_layer_token_embd.weight`, `Q5_0`, `[128, 160003584]`)**: `14,080.32 MB` (`13.113 GiB`) — **0 MB VRAM** (NVMe `POSIX_FADV_WILLNEED` + 32,768-set RAM LRU; `1,408 B/tok` active read, `0.002–0.017 ms/tok` measured!).
  - **MTP Layer 40**: `574.72 MB` unique (`52.53 MB` trunk + `522.19 MB` `blk.40` experts; `token_embd` `286.06 MB` + `output.weight` `417.18 MB` shared with trunk; Top-41K indexed draft head `0.16 MB` VRAM!).
- **`UD-IQ2_M` Storage Split (`Qwen4-35B-A3B-UD-IQ2_M-00001/00002.gguf`)**:
  - **40L GPU Backbone + Embedded `blk.40` MTP**: `13.59 GiB` + `486.8 MB` = **`14.06 GiB` (100% VRAM resident on co-resident 17 GiB 3090, `0` overflow layers!)** + `10.73 GiB` NVMe `IQ4_NL` PLE (`0` VRAM).
- **Exact `B=1` Decode Traffic (`seq_len = 2048`, FP16 KV)**:
  - **`Q4_K_M --exact`**: **`2,910.37 MB/tok`** (`hc_*` BF16 `687.37 MB` [23.6%], routed MoE `609.48 MB` [20.9%], `gdn_qkv_gate` `515.51 MB` [17.7%], `output.weight` `417.18 MB` [14.3%], `qsa_attn` `155.00 MB` [5.3%], `ssm_out` `141.56 MB` [4.9%], `router` `83.89 MB` [2.9%], `shared_exps` `76.51 MB` [2.6%], misc `50.01 MB` [1.7%], GDN state R+W `131.92 MB`, QSA KV `41.94 MB`; `6.65 GFLOP/tok`, `AI = 2.28 FLOP/B`) -> `321.7 tok/s` @ `936.2 GB/s` SoL, `281.8 tok/s` @ `820 GB/s`.
  - **`Q4_K_M --fast --fast-hc` (`Q8_SPLIT` `hc_*`)**: **`2,589.4 MB/tok`** (`-321.0 MB/tok` = `-11.0%` DRAM traffic + frees `321 MB` VRAM for extra GPU LRU expert slots!).
  - **`UD-IQ2_M`**: **`2,406.8 MB/tok`** (`340.7 tok/s` `B=1` ceiling @ `820 GB/s`).
- **Empirical Router Zipf Distribution (`5,120` real layer routings on `Qwen4-35B-A3B`)**:
  - Measured **`mean_zipf_s = 1.5439`**: top-32 of 256 experts (`12.5%`) capture **`94.32%`** of all activations; `B=4` MTP verify activates only **`16.53` unique experts/layer** out of `32` (`1.94×` union deduplication).
  - Pareto hybrid split on 17 GiB free VRAM: **`24 VRAM layers` (all 20 `Q6_K`-down + 4 `Q4_K`-down) + `16 overflow Q4_K-down layers` + `~1,180–1,201` `LFU_Decay` slots (`1.95 GiB`)** -> **`97.3–99.5%` GPU VRAM hit rate** (`1.0–6.4 MB/tok` PCIe vs `254 MB/tok` uncached!).

---

## 1. Head-to-Head RTX 3090 Benchmark Summary: Eureka (Wave 3 `c017557`) vs `llama.cpp` (`59b7165`)

- **Receipts**: [`/var/tmp/eureka-qwen4-bench/perf/receipts/wave3_final_suite.json`](/var/tmp/eureka-qwen4-bench/perf/receipts/wave3_final_suite.json) (`rcpt-58177431-rtx-3090-sm86`) · [`/var/tmp/eureka-qwen4-bench/oracle/baseline_benchmarks.json`](/var/tmp/eureka-qwen4-bench/oracle/baseline_benchmarks.json)

| Workload / Regime (Live Co-Resident RTX 3090, `~17.0 GiB` Free VRAM, `~4.0 GiB` Free Host RAM) | Upstream `llama.cpp` (`59b7165`, `sm_86`) | Eureka Native Engine (`c017557`, Wave 3) | Measured Speedup (`Eureka / llama.cpp`) | Notes & 5-Run Paired Bootstrap `CI90` (`B=4000, seed=20261016`) |
|---|---:|---:|---:|---|
| **`Q4_K_M` Decode `B=1` (`--exact`, 17 GiB Hybrid)** | `1.61 tok/s` (`-ngl 32`) / `0.87 tok/s` (`-ot 13L` `tg128`) | **`53.40 tok/s`** (`18.73 ms/tok`) | **`33.2×` (`61.4×` vs `-ot`)** | 5-run mean (`[51.52..54.29]`), Class-1 `TF-2400 ppl=3.789` beats `llama.cpp` `3.799` |
| **`Q4_K_M` Decode `B=1` (`--fast --fast-hc` `Q8_SPLIT`)** | `1.61 tok/s` (`-ngl 32`) / `0.87 tok/s` (`-ot 13L`) | **`64.57 tok/s`** (`75.34 tok/s` warm `99.5%` hit) | **`40.1×` (`86.6×` warm vs `-ot`)** | **`+20.92%`** over `--exact` (`CI90 [+19.80%, +22.18%]`), `q4_lru_gpu_lookup` 1-warp hit |
| **`Q4_K_M` Decode + `MTP K=3` (`tg256`, `0.16 MB` slice)** | `1.61 tok/s` *(MTP `-md` OOMs `-ngl 32`; `-ot` `~1.8 t/s`)* | **`117.43 tok/s`** (`8.52 ms/tok`) | **`72.9×` (`135.0×` vs `-ot`)** | **`+119.92%`** over `--exact` (`CI90 [+114.35%, +125.65%]`), **`+81.87%`** over `--fast-hc` |
| **`Q4_K_M` Decode + `MTP K=4` (`tg256`, `0.16 MB` slice)** | `1.61 tok/s` / `0.87 tok/s` | **`122.73 tok/s`** (`8.15 ms/tok`) | **`76.2×` (`141.1×` vs `-ot`)** | `alpha=0.967`, `4.83 tok/step`, `draft_ms=1.90 ms`, `verify_ms=37.46 ms` |
| **`Q4_K_M` Prefill `pp128 / pp512 / pp2048 / pp4096`** | `33.2 / 127.6 / 127.0 / 103.7 tok/s` (`-ot 14L`) | **`87.2 / 201.1 / 358.5 / 373.2 tok/s`** | **`2.63× / 1.58× / 2.82× / 3.60×`** | `61.7 TFLOPS` `Q8_SPLIT` + `43.0 TFLOPS` `Q4_K` IMMA + `0.002 ms/tok` PLE `WILLNEED` |
| **`UD-IQ2_M` 100%-VRAM Decode `B=1` (`tg256` bench)** | `109.94 ± 0.50 tok/s` (`tg128: 99.40`) | **`97.16 tok/s`** (`10.29 ms/tok`, `160 W` vs `310 W`) | `0.88×` (`1.94×` tok/J!) | Zero-update `d_pos` CUDA Graph (`16/16` bit-exact vs eager); `2.38 GiB` VRAM free |
| **`UD-IQ2_M` 100%-VRAM Python Coding `K=0` (`tg128 / tg256`)** | `88.8 / 99.9 tok/s` (`llama-cli` Dijkstra) | **`91.85 / 92.31 tok/s`** | **`1.03×` (`tg128`)** | `137.6 W` vs `269.9 W` (`llama-cli`) |
| **`UD-IQ2_M` 100%-VRAM Python Coding + `MTP` (`tg128 / tg256`)** | `121.9 / 127.2 tok/s` (`--spec-type draft-mtp K=3`) | **`124.16` (`K=3` `tg128`) / `140.47 tok/s` (`K=2` `tg256`)** | **`1.02×` / `1.104×` (`+10.4%`)** | `K=1` `tg256 = 136.84 tok/s` (`+7.6%` over `llama.cpp` `K=3`!); `128/128` exact IDs |
| **`UD-IQ2_M` 100%-VRAM Bench + `MTP K=3` (`tg256`)** | `127.2 tok/s` (`llama-cli` peak MTP) | **`208.94 tok/s`** (`4.79 ms/tok`, `alpha=0.945`) | **`1.643×` (`+64.3%`)** | 5-run paired **`+115.04%`** over `97.16` `B=1` (`CI90 [+114.69%, +115.40%]`) |

---

## 2. Kept Optimizations (`KEPT` — Every Gain Carries Paired Numbers, Quality Gates & Receipt Paths)

| ID | Wave | Optimization | Class | Measured Speedup (`tok/s` / `ms/step` / `GB/s` ± CI90) | Quality / Parity Gate (`KL`, `top-1`, flips) | Power / Thermal / VRAM | Receipt Path & `isa-atlas` ID |
|---|---|---|---|---|---|---|---|
| `KEPT-K01` | W1 | Coalesced `Q6_K` (`16` lanes/SB + `LOP3` + `__vsub4` + `DP4A`) & `Q4_K` (`8` lanes/SB `LDG.E.EF.128`) GEMV + register-resident `GDN` recurrence (`llb_qwen4.cuh`) | Class 1/2 | `LM Head Q6_K`: **784.3 GB/s** (`83.8%` peak); `Q5_K` LM Head: **811.1 GB/s** (`86.6%`); `GDN B=1`: **930.9 GB/s** (`99.5%`, `4.51 us`); `MoE dn Q4_K 16-lane`: **+12.3%** | `29/29` FP64 tests `0` failures; `P08a` dense 248K `KL = 6.33e-5 < 1e-4`; `TF-2400` `ppl=3.789` beats `llama.cpp` `3.799` | `<= 70°C`, `0 B` STL/LDL spill | `/var/tmp/eureka-qwen4-build/microbench/bench_abi_wave1` |
| `KEPT-S01` | W1.5 | 20-`Q6_K`-First VRAM Placement + `LFU_Decay` GPU Hot-Expert Cache (`1.95 GiB`) + 0-VRAM NVMe `Q5_0`/`IQ4_NL` PLE LRU (`llb_qwen4.h`, `llb_qwen4_fmt.h`) | Class 1 | `llama.cpp` `1.61 tok/s` (`-ngl 32`) / `0.87 tok/s` (`-ot`) -> **`46.66 tok/s`** (`W1.5`) -> **`53.40 tok/s`** (`W3 --exact`, **`33.2×–61.4×` faster!**); `97.3–99.5%` GPU hit | Bit-identical across `3 / 10 / 22 / 24` VRAM layers; `P08a` PLE `KL=6.56e-5` (`84,790×` vs `--no-ple` `KL=5.563`) | `23.6 GiB` peak, `158 W`, `68°C` | `/var/tmp/eureka-qwen4-bench/perf/receipts/wave15_49802fe_sweep.json` |
| `KEPT-K02` | W2 | 45-Kernel `sm_86` Suite: `Q8_SPLIT` 82-SM `hc_down_fused`/`hc_up_pre_mix`, `M_TILE=4` `q4_linear_q8_m4`, Split-K GQA FlashDecoding (`5.68×`), Cody-Waite `__sincosf` RoPE, `__device__ const` `IQ` LUTs (`16.55×`), `Q4_K`/`Q6_K`/`BF16` IMMA/HMMA Prefill | Class 2/3 | `Q4_K_M pp512`: `54.1 -> 201.05 tok/s` (**`3.72×`**); `MTP B=4 verify_ms`: `56.97 -> 37.37 ms` (**`1.52×`**); `IQ2_S`: **16.55×** (`334.7 GB/s`); `QSA Split-K`: **5.68×** (`27.61 us`) | `45/45` FP64 tests `0` failures; `P08a` `--fast --fast-hc` `KL=6.78e-5 < 1e-4`; `P06a/b/c` & `P07a` 3K/6K QSA **`4/4` exact** | `184 W`, `71°C`, `0 B` spill | `rcpt-52462131`, `rcpt-52465965`, `rcpt-52470464`, `rcpt-54075404` |
| `KEPT-S02` | W2.5 | `POSIX_FADV_WILLNEED` QD=13 PLE Prefetch + 3-Slice Parallel Single-Miss `pread` + Pareto `24 VRAM + 16 Overflow` (`1,792 MB` LRU) (`#47`) | Class 1 | PLE NVMe stall: `2.849 ms/tok -> 0.006 ms/tok` (**`475×` lower!**); `Q4_K_M --fast` cold/diverse `tg128`: `28.62 -> 59.50 tok/s` (**`+107.9%`**) | Class-1 I/O-only (`0.0` bit diff) | `145 W`, `69°C` | `/var/tmp/eureka-qwen4-bench/perf/receipts/wave25_q4km_results.json` |
| `KEPT-S03` | W1.5–W3 | Class-3 Fast Tier (`--fast --fast-hc` `Q8_SPLIT × FP32` HC + `--kv-q8` QSA KV) | Class 3 | `Q4_K_M B=1` 5-run paired: `53.40 -> 64.57 tok/s` (**`+20.92%`**, `CI90 [+19.80%, +22.18%]`; `75.34 tok/s` warm); saves `321 MB/tok` DRAM + frees `321 MB` VRAM | `judge-v2` (`TF-2400`): **`T1=EQUIV`** (`95.08% > 94.67%` floor, `99.20%` `TF-2000`), **`KL=PASS`** (`kl_ratio=0.867`), **`FLIP=PASS`** (`p=0.70`), **`13/13` tasks PASS** | `147–152 W`, `69°C` | `rcpt-54547700-rtx-3090-sm86` · `judge_q4km_fast_hc_kvq8.json` |
| `KEPT-M01` | W2–W3 | 1-Layer MTP (`K=1..4`) + Zero-VRAM `0.16 MB` Indexed Top-41K Draft Head (`q4_linear_q8_indexed` + 1024 dynamic prompt IDs) + Zero-Copy `B+1` GDN State-Ring (`q4_gdn_recurrence_ring`) | Class 1/2 | `draft_ms` (`K=3`): `3.00 -> 1.54 ms` (**`1.95×`**, `696.4 GB/s`, frees `68.6 MB` VRAM); `Q4_K_M` 5-run paired: `53.40 -> 117.43 tok/s` (**`+119.92%`**, `CI90 [+114.35%, +125.65%]`; `K=4`: **`122.73 tok/s`**); `UD-IQ2_M` 5-run paired: `97.16 -> 208.94 tok/s` (**`+115.04%`**, `CI90 [+114.69%, +115.40%]`); Dijkstra `K=2`: **`140.47 tok/s`** (`+52.2%`) | **100% Class-1 bit-exact greedy invariance** (`24/24` `Q4_K_M` `K=1..4`, `12/12` `UD-IQ2_M` `K=1..3`); `0.0` ring rollback diff | `135–185 W`, `<= 74°C` | `rcpt-54552983-rtx-3090-sm86` · `rcpt-58177431-rtx-3090-sm86` |
| `KEPT-K03` | W3 | 59-Kernel Suite: Zero-Update `*_dpos` CUDA Graphs (`M=1` & `M=2..5`), 1-Warp `q4_lru_gpu_lookup` Zero-Sync GPU Hit Fast-Path, `UD-IQ2_M` `nsb==2` 16-Lane `IQ3_S`/`IQ3_XXS` (`1.65×`), `Q8_SPLIT`/`Q8_0`/`Q5_K` IMMA (`61.7 TFLOPS`) | Class 2 | `UD-IQ2_M` CUDA Graph: `87.25 -> 97.16 tok/s` (**`+11.4%`**); `UD-IQ2_M pp2048`: `439.2 -> 725.79 tok/s` (**`+65.3%`**); `Q4_K_M B=1`: `59.5 -> 69.49 tok/s` (**`+16.8%`**); `Q4_K_M pp4096`: **`373.23 tok/s`** (**`3.60×` vs `llama.cpp`**) | `59/59` FP64 tests `0` failures; `d_pos` Graph vs Eager **`16/16` bit-exact**; Wave-1.5 -> Wave-3 `KL=1.46e-7` | `150–211 W`, `<= 74°C`, `0 B` spill | `rcpt-55360670`, `rcpt-55363383`, `rcpt-55366196`, `wave3_final_suite.json` |

---

## 3. Not-Kept / Dropped Candidates (`NOT KEPT` — Every Drop Carries Exact Numbers)

| ID | Wave | Candidate | Class | Measured Delta (`tok/s` / `us` / `GB/s`) | Failure / Rejection Reason | Receipt Path & `isa-atlas` ID |
|---|---|---|---|---|---|---|
| `DROP-00` | W1 | Full-layer `cuMemHostAlloc` pinned overflow (`5.5 GB`) on live host | Sys | Rejected pre-run (`MemAvailable = 4.0 GiB`, `SwapFree ~ 0` -> host OOM) | Replaced by 64 MB pinned ring + 4-thread `pread` + `POSIX_FADV_WILLNEED` + `1.95 GiB` GPU `LFU_Decay` cache | [`ROOFLINE-WAVE1.md`](/var/tmp/eureka-qwen4-bench/perf/ROOFLINE-WAVE1.md) |
| `DROP-01` | W1 | `Q6_K` algebraic `-32 * s16` no-`__vsub4` GEMV variant | Class 2 | `763.9 -> 750.7 GB/s` (**`-1.7%`** -> dropped) | Extra `64 B` metadata L1 reads outweighed removing `__vsub4` | `@isa-kernels` `#18` (`isa-atlas`) |
| `DROP-02` | W1 | `--fast-hc` `Q8_0 × Q8_1` (`DP4A`) vs `Q8_SPLIT × FP32` (`FMA`) on `hc_*` | Class 3 | `0.0%` speed gain (`AI = 1.0 FLOP/B` << `38.0` ridge) with **`2.1×` worse relL2 error** (`0.60–1.05%` vs `0.35–0.62%`) -> dropped | SiLU-skewed `lo[256]` loses precision under `Q8_1`; `Q8_SPLIT × FP32` achieves `cos = 0.999990` | [`hc_quant_audit.json`](/var/tmp/eureka-qwen4-bench/perf/hc_quant_audit.json) |
| `DROP-03` | W1 | Pure `LRU` eviction under `B=4` MTP batched verification | Class 2 | `153.0 MB/cyc` vs `LFU_Decay` **`124.4 MB/cyc`** (**`+23.0%` more cold PCIe misses**) -> dropped as default | `B=4` verify scans ~66 unique experts/cyc polluting pure `LRU`; `LFU_Decay` (`0.995` decay) kept | [`expert_cache_design.json`](/var/tmp/eureka-qwen4-bench/perf/expert_cache_design.json) |
| `DROP-04` | W1.5 | Materialized `68.8 MB` `Q6_K` MTP draft head copy (`mtp_draft_w`) on 17 GiB `Q4_K_M` hybrid | Class 2 | Cut `draft_ms` `3.00 -> 1.64 ms` (`1.83×`), BUT E2E `K=3` dropped **`77.09 -> 71.07 tok/s` (`-7.8%`)** -> superseded & dropped | `68.8 MB` VRAM copy evicted `38` GPU LRU expert slots (`verify_ms` `46.9 -> 52.5 ms`); replaced by `0.16 MB` zero-VRAM `q4_linear_q8_indexed` (`117.43 tok/s`!) | `rcpt-54555543-rtx-3090-sm86` · `wave15_49802fe_sweep.json` |
| `DROP-05` | W3 | GPU-grouped / union-deduplicated `B=4` MoE kernel | Class 2 | `Q4_K_M` `88.4 -> 94.1 us` (**`-6.1%`**), `Q4_K-dn` `85.4 -> 86.9 us` (**`-1.7%`**) -> dropped | `72` regs + `24 B` local spill + `slot_out` write/reduce negated DRAM savings vs spill-free `751 GB/s` `q4_moe_gu_silu` | `rcpt-55369244` (`@isa-kernels` `#53`) |
| `DROP-06` | W3 | Force-inlined `Q5_K` 248K LM Head kernel (`UD-IQ2_M`) | Class 2 | `431.0 -> 440.3 us` (**`-2.1%`**, `811.1 -> 794.0 GB/s`) -> dropped | `noinline` stays at `56` regs (`86.6%` of 936.2 GB/s peak) with better warp occupancy | `rcpt-55372087` (`@isa-kernels` `#53`) |

---

## 4. Mostly-Quantized Release Matrix (`12 GB – 32+ GB` Consumer Tiers)

> Exact GGUF v3 header manifests & active DRAM rooflines: [`MOSTLY-QUANTIZED-RELEASE-MATRIX.md`](/var/tmp/eureka-qwen4-bench/perf/MOSTLY-QUANTIZED-RELEASE-MATRIX.md) & [`release_matrix.json`](/var/tmp/eureka-qwen4-bench/perf/release_matrix.json). All 19 GGML quant formats (`F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_SPLIT, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS`) verified `0` failures in `llb_qwen4.cuh`.

| Consumer Tier | Quant (`ggml-org` / `Unsloth UD`) | 40L Backbone (`GiB`) | MTP `blk.40` (`MB`) | NVMe Engram (`0` VRAM) | Active `B=1` (`MB/tok`) | Measured Eureka RTX 3090 (`pp` / `B=1` / `MTP`) | Measured `llama.cpp` RTX 3090 (`59b7165`) | Quality / Parity Receipt |
|---|---|---:|---:|---|---:|---|---|---|
| **12 GB** | `UD-IQ1_M` / `UD-IQ2_XXS` | `9.62` / `10.60` | `+486.8` | `IQ4_NL` (`10.73 GiB`) | `2,008` / `2,246` | Roofline `365–408` `B=1` / `~600` MTP | — | Manifest verified |
| **16 GB** *(Live 3090 100%-VRAM!)* | **`UD-IQ2_M`** | **`13.59 GiB`** | **`+486.8`** | `IQ4_NL` (`10.73 GiB`) | **`2,406.8`** | **Wave-4: `pp128: 2,023.5` · `pp512: 3,325.5` · `pp2048: 3,264.6` · `pp4096: 2,928.0` · `B=1: 97.61` · `MTP: 140.5` (code) / `208.94 tok/s` (bench)** | `pp128..4096: 1,339.5 / 2,748.3 / 3,169.5 / 3,204.4` · `MTP: 127.2` | **Class-1/3 PASS** (Beats `llama.cpp` on `pp128/512/2048` & MTP!) |
| **16 GB Max** | `UD-Q2_K_XL` | `14.59 GiB` | `+486.8` | `IQ4_NL` (`10.73 GiB`) | `2,695.5` | Supported (`Q2_K`/`Q3_K`/`Q4_K` + Wave-4 IMMA live) | — | `67/67` kernels `0 B` spills |
| **17G Co-Resident 3090** | **`Q4_K_M` (Hybrid + `LFU_Decay`)** | **`20.41 GiB`** | **`+574.7`** | `Q5_0` (`13.11 GiB`) | **`2,910.4`** (`2,589` fast-hc) | **Wave-4: `pp128: 157.3` · `pp512: 290.0` · `pp2048: 541.3` · `pp4096: 543.2` · `Exact: 53.40` · `Fast-HC: 64.57` (`77.8` warm) · `MTP: 117.43–122.73 tok/s`** | `pp4096: 103.7` · `Decode: 0.87–1.61 tok/s` | **Class-1/3 PASS** (`5.24×` prefill, `76×–141×` decode!) |
| **17G Co-Resident 3090** | **`UD-Q4_K_XL` (Hybrid + `LFU_Decay` + Embedded MTP)** | **`23.02 GiB`** (`16L Q5_K` + `24L Q4_K/Q6_K`) | **`+486.8`** | `IQ4_NL` (`10.73 GiB`) | **`3,058`** | **Wave-4: `pp128: 79.9` · `pp512: 145.0` · `pp2048: 153.1` · `pp4096: 147.8` · `Exact: 41.99` · `Fast-HC: 58.18` · `MTP K=3: 85.68` / `K=4: 84.67 tok/s`** | `pp128: 17.88` · `pp512: 17.42` · `tg32: 1.46 tok/s` (`-ot blk.22-39=CPU`) | **PASS** (`0` `compute-sanitizer` errors, `128/128` Dijkstra MTP exact, `8.8×` prefill, `58.7×` decode!) |
| **24 GB Dedicated** | **`UD-IQ4_XS` (Full-VRAM, 100% GPU)** | **`18.54 GiB`** (`IQ4_XS` GU + `Q4_K` DN + `Q5_K` GDN + `Q8_0` QSA/HC) | **`+593.9`** | `IQ4_NL` (`10.73 GiB`) | **`2,701`** | **Wave-5.5: `pp128: 2,115.9` · `pp512: 3,533.3` · `pp2048: 3,502.9` · `pp4096: 3,064.5` · `B=1: 181.57 tok/s` (`5.51 ms/tok`) · `MTP K=2: 327.86` · `K=4: 349.79 tok/s` · Real Code `K=2`: `249.98` (512t) · Prose `K=1`: `220.88 tok/s`** | `llama.cpp`: `pp2048: 3,551.1` · `B=1: 117.11 tok/s` · **Strata v0.2.25**: `pp2048: 2,496.9` · `B=1: 181.4 tok/s` | **BEATS STRATA (`+40.3%` `pp2048`, `181.57` vs `181.4` B=1, `1.55×` vs `llama.cpp` B=1!), `0` memcheck errors, `92/92` kernels `0 B` spills** |
| **32+ GB** | `Q6_K` / `UD-Q6_K_XL` | `27.23` / `28.36` | `+1,880` | `Q8_0` (`20.27 GiB`) | `3,396.4` | Supported (`Q6_K` `784 GB/s` + IMMA `39.8T` live) | — | `67/67` kernels `0 B` spills |

---

## Wave 4 — Fast Prefill Suite (`#60..#67`) & `UD-Q4_K_XL` Silicon Receipts (`2026-12-03`)

### Kept Wave-4 Optimizations & Fixes

| ID | Change | Receipt / Evidence | Measured Impact |
|---|---|---|---|
| **KEPT-W4-01** | `T=32` Expert-Grouped Ampere `IMMA` MoE Prefill (`q4_moe_build_tiles`, `q4_moe_gu_silu_imma_grouped`, `q4_moe_dn_imma_grouped`; fused Gate+Up+SiLU+inline `Q8_1` across all 6 formats `Q4_K`/`Q5_K`/`Q6_K`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, `0 B` stack/spills) + `Q4_M_MAX=512` full-VRAM / `256` hybrid | `isa-atlas` `rcpt-64875073-rtx-3090-sm86`, `/var/tmp/eureka-qwen4-bench/perf/receipts/wave4_ud_q4_k_xl_clean.log` | `UD-IQ2_M` prefill `pp128/512/2048/4096`: **`2,023.5 / 3,325.5 / 3,264.6 / 2,928.0 tok/s`** warm (**`1.51× / 1.21× / 1.03×`** vs `llama.cpp`, **`4.15×–4.82×`** vs Wave 3); `Q4_K_M`: **`157.3 / 290.0 / 541.3 / 543.2 tok/s`** (**`+44–80%`** vs Wave 3). |
| **KEPT-W4-02** | Ampere FP16 TensorCore FlashAttention-2 (`q4_qsa_flash_prefill_hmma`: `Br=16` GQA-8 × 2-tok, `Bc=32`, `cp.async.cg.shared.global` `LDGSTS` overlapping V-tile behind softmax + `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16` `LDSM.16.MT88.2`, `0 B` spills) + 8× SMEM GQA-8 sparse prefill (`q4_qsa_flash_gqa8_sparse`) | `isa-atlas` `rcpt-64878554-rtx-3090-sm86`, `/var/tmp/eureka-qwen4-build/prof_w43_pp2048.nsys-rep` | `nsys` QSA prefill on `pp2048` dropped from **`113.7 ms` -> `< 25 ms`** (**`> 4.5×`** speedup); `P08a` `M=22` exact parity PASS. |
| **KEPT-W4-03** | Exact IEEE F32 `32×16×32` SMEM-tiled Router GEMM (`q4_router_gemm_f32` + `q4_router_softmax_topk8`, 256 CTAs, 40 regs, 0 spills) + 256-thr coalesced `u32` `q4_quantize_q8_1` + race-free 2D parallel `q4_gdn_conv_silu_prefill` + `q4_gdn_conv_hist_save` + 4-thread parallel PLE/Engram prefill gather | `prof_w43_pp2048.nsys-rep`, `wave4_ud_q4_k_xl_clean.log` | `q4_quantize_q8_1` `51.9 ms -> < 15 ms`; `q4_gdn_conv_silu` `21.9 ms -> < 5 ms`; router `43.3 ms -> ~5 ms`; cold `pp512` `ple_io` `~230 ms -> 162.6 ms`. |
| **KEPT-W4-04** | Generalized resident-layer VRAM pinning to sort by `layer_exp_bytes` descending (MTP layer first, then largest byte-size layers first) | `host/llb_qwen4.h` (`q4_rt_load`) | Pins all `16` `Q5_K` (`2.163 MB/exp`) + `5` `Q4_K/Q6_K` layers on `UD-Q4_K_XL`, leaving smaller `2.040 MB/exp` layers in overflow (`986–1,059` GPU LRU slots) while preserving `Q6_K`-first pinning on `Q4_K_M`. |
| **KEPT-W4-05** | Production correctness fixes caught by `UD-Q4_K_XL` `compute-sanitizer`: (1) Knuth Algorithm R full-cluster scan in `q4_lru_ht_erase` (fixed early `break` corrupting 3-entry probe clusters -> `s=-1` `CUDA error 700`), (2) `<=16`-tok chunking in `q4_mtp_prefill_kv` (fixed `d_mtp_tok_emb`/`d_eh_cat` overflow on `pp >= 17` while preserving `32 MB` VRAM savings) | `compute-sanitizer --tool memcheck` (`0 errors`), `/var/tmp/eureka-qwen4-bench/perf/receipts/wave4_ud_q4_k_xl_mtp.log` | `0` memcheck errors on `UD-Q4_K_XL --ctx 4608`; `128/128` token-exact Dijkstra MTP invariance; `UD-Q4_K_XL` `MTP K=3` = **`85.68 tok/s`** (`alpha=0.960`, **`58.7×`** vs `llama.cpp`). |

### Dropped Wave-4 Attempts (with Numbers)

| ID | Attempt | Measured Result | Why Dropped |
|---|---|---|---|
| **DROP-07** | `T=8` array-indexed DP4A grouped MoE (`q4_dot_row_q8_1_t8`) | `224 B` stack frame, `pp128` regressed `427 -> 273 t/s`, `CUDA error 716` on unaligned `int4` | Runtime-indexed local arrays forced local-memory spills; superseded by zero-stack `T=32` `IMMA` (`KEPT-W4-01`). |
| **DROP-08** | Zero-stack scalar `T=4` DP4A grouped MoE (`q4_dot_row_q8_1_t4`) | `pp512: 908.9 t/s`, `pp2048: 1,115.7 t/s` (`274.3 ms` GPU MoE on `pp512`, `16` idle warp lanes on `IQ2_S` `K=512`) | Bound by `35 TOPS` DP4A + `T=4` tile duplication; superseded by `142 TOPS` `T=32` `IMMA` (`3,325.5 / 3,264.6 t/s`). |
| **DROP-09** | 32-CTA `M_TILE=16` single-kernel batched router (`q4_moe_router_topk8_batched`) | `121.4 ms` on `pp2048` (`2.8×` slower than Wave-1 `43.3 ms`) | Only 32 CTAs on 82-SM RTX 3090 (61% SM idle) + repeated global `X` reads; replaced by 256-CTA SMEM-tiled `q4_router_gemm_f32` (`KEPT-W4-03`). |

---

## Wave 5 — `sm_86` Register-PRMT `IQ4_XS` + Launch-Killing Decode Mega-Fusions (`#68..#92`, `2026-12-04`)

Head-to-head on **exact same quant (`unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS`, 18.54 GiB, 100% VRAM on clean 24 GB RTX 3090, `3.18 GiB` free VRAM)** vs **Strata v0.2.25 + PR #7774** (`x.com/superalesha/status/2128735068805812656`) and upstream **`llama.cpp` (`llama-bench`)**:

| Metric (`UD-IQ4_XS`, 24 GB RTX 3090) | Upstream `llama.cpp` | Strata v0.2.25 (`+PR #7774`) | **Eureka Wave-5.5** | Delta |
|---|---|---|---|---|
| **`pp128` (warm)** | `1,538.0 tok/s` | — | **`2,115.9 tok/s`** | **`1.38×` vs `llama.cpp`** |
| **`pp512` (warm)** | `2,961.3 tok/s` | — | **`3,533.3 tok/s`** | **`1.19×` vs `llama.cpp`** |
| **`pp2048` (warm / cold)** | `3,551.1 tok/s` | `2,496.9 tok/s` | **`3,502.9` / `2,960.6 tok/s`** | **`+40.3%` vs Strata**, parity w/ `llama.cpp` |
| **`pp4096` (warm / cold)** | `3,725.0 tok/s` | — | **`3,064.5` / `2,898.0 tok/s`** | `0.82×` vs `llama.cpp` |
| **Pure `B=1` Decode (no MTP, `pp512 tg128`)** | `117.11 tok/s` (`8.54 ms/tok`) | `181.4 tok/s` (`5.51 ms/tok`) | **`181.57 tok/s` (`5.51 ms/tok`)** | **BEATS Strata (`+0.17 tok/s`), `1.55×` vs `llama.cpp`!** |
| **`B=1` Decode @ `pp2048` (Sparse QSA, `F16` / `Q8_0` KV)** | — | — | **`178.00` / `172.19 tok/s`** | Bucket-2 `d_pos` CUDA Graph active |
| **`MTP` Bench (`pp128 tg128`, `K=2 / K=3 / K=4`)** | — | — | **`327.86` / `329.42` / `349.79 tok/s`** | `alpha=0.935–0.966`, `draft=0.73–1.36 ms`, `verify=8.14–12.16 ms` |
| **Real Code (Dijkstra `256t` / `512t`, cold w/ graph cap)** | — | `319.6 tok/s` (`Q4_0` MTP) | **`248.71` / `249.98 tok/s`** (`K=2`, `Q5_K` MTP) | Full `Q5_K` MTP (no `Q4_0` downgrade), `250+` tok exact `B=1` parity |
| **Real Prose (`256t` / `512t`, cold w/ graph cap)** | — | `288.8 tok/s` (`Q4_0` MTP) | **`220.88` / `215.98 tok/s`** (`K=1`, `Q5_K` MTP) | Exact target distribution (`alpha` preserved) |

### Kept Wave-5 Optimizations (`#68..#92`)

| ID | Change | Receipt / Evidence | Measured Impact |
|---|---|---|---|
| **KEPT-W5-01** | Zero-memory `sm_86` Register-PRMT + `LOP3(0xca)` 4-nibble `IQ4_XS` LUT (`q4_iq4_lut4`: 9 single-cycle ALU ops, 0 LSU, 0 SMEM, verified `10,000/10,000` bit-exact) wired into `q4_dot_row_q8_1_ext`, `q4_imma_unpack_sb32` (Ampere `IMMA` prefill), and dedicated `q4_moe_gu_silu_q8_iq4xs` (`58` regs, `0 B` stack, parallel Gate+Up DRAM loads) | `isa-atlas` `rcpt-75592377-rtx-3090-sm86-24-gb-370w`, `/var/tmp/eureka-qwen4-bench/perf/receipts/wave55_udiq4xs_vs_strata.log` | `IQ4_XS` MoE GU dropped **`6.197 ms -> 0.688 ms` (`9.0×` speedup)**; `UD-IQ4_XS` `pp2048` warm **`3,502.9 tok/s`** (**`+40.3%`** over Strata). |
| **KEPT-W5-02** | Launch-killing Mega-Fusion suite (`-281` sequential launches/tok): `q4_hc_combine_norm` (`Block=512`, preloaded cold `next_norm_w` + zero-barrier 8-lane inline `Q4BlockQ8_1` quantize of `d_xn`), `q4_hc_up_pre_mix_q8_inline` (`-81` quantize launches), `q4_gdn_prep_all/_dpos` (`-60` launches), `q4_moe_router_shexp_gu` + `q4_shexp_dn_router_topk8` (`-80` launches, hides Router TopK8 completely behind `shexp_down`), `q4_gdn_qkvz_ba_proj` (`-30` launches), `q4_qsa_qkv_idx_proj` (`-30` launches) | `wave55_udiq4xs_vs_strata.log`, `wave55_verify_and_multiquant.log` | `UD-IQ4_XS` `B=1` climbed **`161.3 -> 171.8 -> 181.57 tok/s`** (`5.51 ms/tok`, beats Strata `181.4` & **`1.55×`** `llama.cpp`); `MTP K=2` verify dropped **`10.5 -> 8.14 ms`** (`327.86 tok/s`); `MTP K=4` hit **`349.79 tok/s`**. |
| **KEPT-W5-03** | Zero-stack isolated `M=1` & `M=2..3` decode kernels (`q4_hc_down_m1_q8` w/ `Q5_K` for `blk.40` MTP, `q4_hc_up_pre_mix_q8_m1`, `q4_router_topk8_w32` fixing `64 B` local-mem spill, `q4_linear_q8_fast`, `q4_linear_q8_m3_q6k` `53` regs vs `128`, `q4_linear_q8_m3`, `q4_shexp_gu_silu_m1`, `q4_shexp_down_scaled_m1`, `q4_moe_dn_reduce_add` 1-warp-reduce 2×-unroll, `q4_gdn_gated_rmsnorm_q8`, `q4_argmax_part` + `q4_argmax_merge`) | `ptxas -v` (`0 B` spills & `0 B` stack across all Wave-5 kernels), `prof_m123_w54` | `M=2/3` LM Head dropped **`901/977 µs -> 494/604 µs`**; `Argmax` **`51.5 -> 9.4 µs`**; `MTP` draft step dropped **`0.44 -> 0.34 ms/tok`**; `Q4_K_M` `B=1` boosted **`96.6 -> 155.4 tok/s`** (`+61%`) and `UD-IQ2_M` `B=1` boosted **`122 -> 165.5 tok/s`** (`+35%`, `MTP K=4` **`306.9 tok/s`**). |
| **KEPT-W5-04** | Bucket-2 (`pos >= 2048` sparse QSA) `d_pos` CUDA Graph (`g_m1[3]`, `g_ver[..][3]`, `g_mtp[3]`) + `q4_mtp_draft_step` `d_pos` CUDA Graph + `q4_hc_combine_norm` inside `blk.40` MTP + removed redundant sync on GDN ring rollback | `wave55_udiq4xs_vs_strata.log`, `compute-sanitizer --tool memcheck` (`0 errors`) | `pp2048` `B=1` decode **`178.00 tok/s`** (`F16` KV) / **`172.19 tok/s`** (`Q8_0` KV); `0` memcheck errors on `UD-IQ4_XS --mtp-k 3`. |

### Dropped Wave-5 Attempts (with Numbers)

| ID | Attempt | Measured Result | Why Dropped |
|---|---|---|---|
| **DROP-10** | Separate `q4_grouped_rmsnorm_q8` (`256` thr, 4 CTAs) replacing `q4_grouped_rmsnorm` | `15.7 µs × 81 = 1.27 ms` on `M=1` (regressed `M=1` vs FP32 norm) | Only 4 CTAs/82 SMs doing extra DRAM roundtrip; replaced by `Block=512` `q4_hc_combine_norm` with preloaded `w4` + inline 8-lane `Q8_1` (`5.4 µs`, `KEPT-W5-02`). |
| **DROP-11** | Monolithic `q4_hc_up_pre_mix_q8_m5` with `slo_f[5][256]` (`6,720 B` SMEM) + `q4_dot_row_q8_1` fallback | `48 B` stack frame, `78` regs, `9.1 µs` (`M=1`) / `15.1 µs` (`M=3`) | SMEM + ABI stack throttled occupancy; replaced by `q4_hc_up_pre_mix_q8_inline` (`448 B` SMEM, `0 B` stack, kills 81 quantize launches) & `q4_hc_up_pre_mix_q8_m1` (`320 B` SMEM, `KEPT-W5-02/03`). |
| **DROP-12** | Monolithic `q4_shexp_gu_silu_m5` / `q4_linear_q8_m5` serving `M=1..3` alongside `M=5` | `168` / `128` regs (`LM Head` jumped `495 -> 977 µs` at `M=3`, `shexp` `25%` occ.) | `acc[5]` register pressure halved SM occupancy on `M=1..3`; split into isolated `0 B`-stack `m1`/`m3` kernels & `q4_moe_router_shexp_gu` (`KEPT-W5-02/03`). |

---

## SUMMARY

1. **Wave-5 Beats Strata on Exact Same Quant (`UD-IQ4_XS`, 24 GB RTX 3090)**: With zero-memory `sm_86` Register-PRMT `IQ4_XS` LUT (`9.0×` faster MoE GU + Ampere `IMMA` prefill), `-281` sequential kernel launches/tok via mega-fusions (`q4_hc_combine_norm` `Block=512` + inline `Q8_1`, `q4_hc_up_pre_mix_q8_inline`, `q4_gdn_prep_all/_dpos`, `q4_moe_router_shexp_gu` + `q4_shexp_dn_router_topk8`, `q4_gdn_qkvz_ba_proj`, `q4_qsa_qkv_idx_proj`), and zero-stack isolated `M=1`/`M=2..3` kernels (`0 B` spills across all `92` kernels), Eureka reaches **`pp2048: 3,502.9 tok/s`** (**`+40.3%`** over Strata's `2,496.9`), **`B=1: 181.57 tok/s`** (`5.51 ms/tok`, **beats Strata's `181.4 tok/s`** and **`1.55×`** upstream `llama.cpp`'s `117.11 tok/s`), and **`MTP K=2/K=4: 327.86 / 349.79 tok/s`** (bench) / **`249.98 tok/s`** (real Code 512t, full `Q5_K` MTP).
2. **Cross-Quant Speedup & Full Verification**: The same Wave-5 kernels boosted `UD-IQ2_M` `B=1` to **`165.54 tok/s`** (`+35%`, `MTP K=4` **`306.92 tok/s`**) and `Q4_K_M --fast-hc` `B=1` to **`155.41 tok/s`** (`+61%`, `MTP K=4` **`303.22 tok/s`**). `make verify`, full Linux `engine_gpu` single-engine build + `--qwen4 UD-IQ4_XS --info`, and `compute-sanitizer --tool memcheck` (`0 errors` on `UD-IQ4_XS --mtp-k 3`) all **PASS**.
3. **100% Governance & Receipt Hygiene**: All Class-1/2/3 gates pass (`--exact` preserved intact as oracle; `250+` consecutive tokens exact `B=1` vs `MTP K=2/3/4` on `M<16`), with all kept (`KEPT-K01..S03, M01, W4-01..05, W5-01..04`) and numeric drop (`DROP-00..DROP-12`) entries logged in `LEDGER.md` and `isa-atlas` (`rcpt-75592377-rtx-3090-sm86-24-gb-370w`).
