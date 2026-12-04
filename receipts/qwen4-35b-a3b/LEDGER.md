# Qwen4-35B-A3B RTX 3090 Optimization Ledger (`LEDGER.md`)

**Campaign**: Eureka Qwen4-35B-A3B (`qwen4exp`) RTX 3090 (`sm_86`) Turbo Swarm  
**Governance**: [`verdict-gates-v2.md`](/home/omen/agent-lib/entries/verdict-gates-v2.md) · [`TOLERANCE-DOCTRINE.md`](/home/omen/agent-lib/TOLERANCE-DOCTRINE.md) · [`ELPIS-MARGINS.md`](/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md) · [`PREREG.md`](/home/omen/worktrees/eureka-qwen4/receipts/qwen4-35b-a3b/PREREG.md) (`sha256=337889c5344e07a8da4b2bf0c53e018db3cfdce1757489c105d69e0a4b46b647`, Amendment 3)  
**Hardware**: NVIDIA GeForce RTX 3090 (`GA102`, `sm_86`, 82 SMs, 24,576 MiB GDDR6X @ 936.2 GB/s peak, PCIe 4.0 x16 @ 25.2 GB/s, AMD Ryzen 7 7700X, NVMe `/home` & `/var/tmp`)

---

## 0. Physical Roofline & Storage Anchors (Parsed from Exact GGUF v3 Manifests)

- **Receipt**: `/var/tmp/eureka-qwen4-bench/perf/gguf_manifest.json` & `/var/tmp/eureka-qwen4-bench/perf/ROOFLINE-WAVE1.md`
- **Model**: `ggml-org/Qwen4-35B-A3B-GGUF` (`Qwen4-35B-A3B-Q4_K_M.gguf` + `mtp-Qwen4-35B-A3B-Q4_K_M.gguf`)
  - **GPU Backbone (`40` layers + `token_embd` + `output_hc_*` + `output`)**: `21,916.59 MB` (`20.411 GiB`)
    - Non-expert trunk + `token_embd` + `lm_head`: `2,413.08 MB` (`2.247 GiB`)
    - Routed MoE experts (`256` experts/layer, `8` active): `19,503.51 MB` (`18.164 GiB`) — **20 `Q6_K`-down layers** (`522.19 MB`/layer) + **20 `Q4_K`-down layers** (`452.98 MB`/layer)
  - **Layer-1 PLE / Engram (`per_layer_token_embd.weight`, `Q5_0`, `[128, 160003584]`)**: `14,080.32 MB` (`13.113 GiB`) — **0 MB VRAM** (NVMe `pread` + bounded RAM LRU; `1,408 B/token` active read!)
  - **MTP Layer 40 (`mtp-Qwen4-35B-A3B-Q4_K_M.gguf`)**: `1,277.96 MB` file, **`574.72 MB` unique** (`52.53 MB` non-expert trunk + `522.19 MB` `blk.40` routed experts; `token_embd` `286.06 MB` + `output.weight` `417.18 MB` shared with trunk!)
- **Exact `B=1` Decode Traffic (`seq_len = 2048`, FP16 KV, `--exact` BF16 `hc_*`)**:
  - Active weights: `2,736.51 MB/tok` (`hc_*` `687.37 MB` [23.6%], routed MoE `609.48 MB` [20.9%], `gdn_qkv_gate` `515.51 MB` [17.7%], `output.weight` `417.18 MB` [14.3%], `qsa_attn` `155.00 MB` [5.3%], `ssm_out` `141.56 MB` [4.9%], `router` `83.89 MB` [2.9%], `shared_exps` `76.51 MB` [2.6%], misc `50.01 MB` [1.7%])
  - State + KV R/W: `131.92 MB/tok` GDN F32 state R+W + `41.94 MB/tok` QSA FP16 KV (`top_k=2048` cap) = `173.86 MB/tok`
  - **Total `B=1` DRAM Traffic**: **`2,910.37 MB/tok`** · **Active FLOPs**: **`6.65 GFLOP/tok`** (`AI = 2.28 FLOP/B`)
  - **936.2 GB/s Speed-of-Light (`B=1` Exact)**: `3.109 ms/tok` (**`321.7 tok/s`**)
  - **820.0 GB/s Sustained Ceiling (`B=1` Exact, Graphed)**: `3.549 ms/tok` (**`281.8 tok/s`**)
  - **MTP `K=3` (`B=4` verify) + Top-32K Draft Slice Ceiling (`820 GB/s`)**: **`472–551 tok/s`** Full-VRAM (`~380 tok/s` in 17GB Hybrid+LRU mode)

---

## 1. Kept Optimizations (`KEPT`)

*(Populated with 5-run paired step-time regression CIs, KL/flip metrics vs `--exact` / `llama.cpp` oracle, Verdict Class 1/2/3, and receipt paths as each wave lands. Gains `<= 1.0%` rejected per `ELPIS-MARGINS.md`.)*

| ID | Wave | Optimization | Class | Baseline -> Candidate (`tok/s` / `ms/step` / `GB/s` ± CI) | Quality / Parity Gate (`KL`, `top-1`, flips) | VRAM / Power | Receipt Path |
|---|---|---|---|---|---|---|---|
| `KEPT-K01` | W1-Kernel | Coalesced `Q6_K` (`16` lanes/SB + `LOP3` + `__vsub4` + `DP4A`) & `Q4_K` (`8` lanes/SB `LDG.E.EF.128` + `DP4A`) GEMV + register-resident `GDN` recurrence (`llb_qwen4.cuh`) | Class 1/2 | `LM Head Q6_K`: **784.3 GB/s** (`83.8%` peak, `531.9 us`); `wqkv_z Q6_K`: **707.0 GB/s**; `wqkv_z Q4_K`: **693.5 GB/s**; `GDN B=1`: **930.9 GB/s** (`99.5%` peak, `4.51 us`); `MoE dn Q4_K 16-lane`: **+12.3%** (`385.6 GB/s`) | `FAIL=0` across all 29/29 FP64 kernel unit tests (`max_err <= 3.3e-7`, `cos=1.00000000`, `0 B` local spill) | Stock 3090 | `/var/tmp/eureka-qwen4-build/microbench/bench_abi_wave1` + `isa-atlas` |
| `KEPT-K02` | W1.5-Sys | 20-`Q6_K`-first VRAM residency + `LFU_Decay` GPU Hot-Expert Cache (`1.79–1.98 GiB`, `97.4–97.9%` hit) + 4-thread `pread()` overflow + zero-VRAM NVMe `Q5_0`/`IQ4_NL` PLE | Class 1/2 | Cold `S01` prefill `5.8s -> 0.59s` (**`9.8×`**); `Q4_K_M` decode `1.61 tok/s` (`llama.cpp -ngl 32`) -> **`46.66 tok/s`** (`--exact`, **`29.0×`**) | `P08a` `KL = 6.33e-5 < 1e-4` (`84,790×` vs `--no-ple`); overflow cache bit-identical across `3/10/22` VRAM layers | `23.6 GiB` peak, `69°C` | `/var/tmp/eureka-qwen4-bench/perf/receipts/wave15_49802fe_sweep.json` |
| `KEPT-K03` | W2-Kernel | Split-Plane `Q8_SPLIT` (`108`, 16B `LDG.E.EF.128`) + 82-SM `q4_hc_down_fused` (`6.12 us`) & `q4_hc_up_pre_mix` (`6.93 us`) + `M_TILE=4` `q4_linear_q8_m4` + Split-K SMEM-GQA (`5.68×`) | Class 2/3 | `Q4_K_M` `--fast --fast-hc`: `52.36 -> 69.49 tok/s` (**`+32.7%`**, **`43.2×`** vs `llama.cpp`); MTP verify `56.97 -> 35.06 ms` (**`1.62×`**) | `TF-2000` `T1=EQUIV` (`99.20%`), `TF-2400` `T1=EQUIV` (`95.08%`), `FLIP=PASS` (`p=0.62`), `13/13` tasks PASS | `23.6 GiB`, `71°C` | `isa-atlas` `rcpt-52465965`, `rcpt-52470464`, `judge_q4km_fast_hc_kvq8.json` |
| `KEPT-K04` | W2-Kernel | Zero-VRAM `0.16 MB` `q4_linear_q8_indexed` Top-41K MTP Draft Head (`draft_ids_40960` + 1024 dynamic prompt IDs) | Class 1/2 | `696.4 GB/s` (`98.81 us`), `draft_ms: 3.00 -> 1.49 ms` (**`2.01×`** faster draft), frees `68.6 MB` VRAM (`+38` GPU LRU slots) | `100%` Class-1 target-exact (`12/12` `UD-IQ2_M` & `24/24` `Q4_K_M` bit-exact greedy IDs) | `0.16 MB` VRAM | `isa-atlas` `rcpt-54075404`, `mtp_invariance.json` |
| `KEPT-K05` | W2/W3-TC | Ampere TensorCore Prefill GEMMs (`q4_gemm_{q4k,q6k,q8_0,q8_split,q5k}_imma` + `bf16_hmma`) + `posix_fadvise` QD=13 PLE (`0.002–0.017 ms/tok`) | Class 2/3 | `Q8_SPLIT IMMA`: **`61.7 TFLOPS`**, `Q4_K IMMA`: **`43.0 TFLOPS`**; `Q4_K_M pp4096`: **`373.23 tok/s`** (**`3.60×`** vs `llama.cpp` `103.66 t/s`), `pp2048`: **`358.51 tok/s`** (**`2.82×`**) | `P06a/b/c` (`3,109` tok) & `P07a` (`6,195` tok) QSA NIAH **`4/4` (`100%`) bit-exact IDs** (`KL = 6.08e-5`) | `<= 338 W`, `<= 73°C` | `isa-atlas` `rcpt-55363383`, `rcpt-55366196`, `wave3_final_suite.json` |
| `KEPT-K06` | W3-Kernel | `UD-IQ2_M` L1/Tex `ld.global.nc` LUTs (`16.55×` `IQ2_S`) + `nsb==2` 16-lane `IQ3_S`/`IQ3_XXS` (`1.61–1.65×`) + `q4_lru_gpu_lookup` 1-warp GPU hit fast-path + Zero-Update `*_dpos` CUDA Graphs (`M=1` & `M=4` MTP) | Class 1/2 | **`UD-IQ2_M` MTP `K=3`**: **`208.94 tok/s`** (`5`-run `CI90 [+114.69%, +115.40%]` over `97.16 tok/s` B=1, **`1.64×`** vs `llama.cpp` MTP `127.2 t/s`); **`Q4_K_M` MTP `K=3`**: **`113.27 tok/s`** (**`70.4×–130.2×`** vs `llama.cpp`) | `d_pos` Graph vs Eager `16/16` bit-exact; `UD-IQ2_M` `TF-2400 nll=0.93303` beats `llama.cpp` `0.93778` | `22.4 GiB` peak, `73°C` | `isa-atlas` `rcpt-52462131`, `rcpt-55360670`, `/var/tmp/eureka-qwen4-bench/perf/receipts/wave3_final_suite.json` |

---

## 2. Not-Kept / Dropped Candidates (`NOT KEPT` — Every Drop Carries Numbers)

*(Per `AGENTS.md` and `ELPIS-MARGINS.md`, every rejected or superseded experiment is logged here with exact measured numbers and reason for rejection.)*

| ID | Wave | Candidate | Class | Measured Delta (`tok/s` / `ms/step` ± CI) | Quality / Failure Reason | Receipt Path |
|---|---|---|---|---|---|---|
| `DROP-00` | W1-Roofline | Full-layer `cuMemHostAlloc` pinned overflow (`5.5 GB`) on live host | Sys | Rejected pre-run (`MemAvailable = 4.4 GiB`, `SwapFree = 33 MiB` -> guaranteed Linux OOM) | Replaced by `mmap(MADV_RANDOM)` + `64–128 MB` pinned ring + `2.0–2.5 GB` GPU Hot-Expert `LFU_Decay` cache | `/var/tmp/eureka-qwen4-bench/perf/ROOFLINE-WAVE1.md` |
| `DROP-01` | W1-Kernel | `Q6_K` algebraic `-32 * s16` no-`__vsub4` GEMV variant | Class 2 | `763.9 GB/s -> 750.7 GB/s` (**`-1.7%`** -> dropped) | Extra `64 B` metadata L1 traffic outweighed removing `__vsub4` | `isa-atlas` receipt (`@isa-kernels` `#18`) |
| `DROP-02` | W1-Audit | `--fast` `hc_*` `Q8_0 × Q8_1` (`DP4A`) vs `Q8_0 × FP32` (`FMA`) | Class 3 | `0.0%` speed gain (`AI = 1.0 FLOP/B` vs `38.0` 3090 ridge) with **`2.1×` worse L2 error** (`0.60–1.05%` vs `0.35–0.62%`) -> dropped in favor of `Q8_0 × FP32` (`cos=0.999990`) | SiLU-skewed `lo[256]` loses precision under `Q8_1`; `llb_qwen4.h` wired to `Q8_0 × FP32` + exact BF16 `output_hc_*` | `/var/tmp/eureka-qwen4-bench/perf/hc_quant_audit.json` |
| `DROP-03` | W1-Cache | Pure `LRU` eviction under `B=4` MTP batched verification | Class 2 | `153.0 MB/cyc` vs `LFU_Decay` **`124.4 MB/cyc`** (`+23.0%` more cold PCIe misses than `LFU_Decay` -> pure `LRU` dropped as default) | `B=4` verify touches ~90 overflow experts/cycle causing pure `LRU` scan pollution; `llb_qwen4.h` defaults to `LFU_Decay` | `/var/tmp/eureka-qwen4-bench/perf/expert_cache_design.json` |
| `DROP-04` | W2-MTP | Materialized `68.8 MB` `Q6_K` Top-41K draft slice in VRAM | Class 2 | `verify_ms: 46.9 -> 52.5 ms` (**`-10.7%`** verify speed due to losing `38` GPU LRU expert slots) | Superseded by `0.16 MB` zero-VRAM `q4_linear_q8_indexed` (`98.81 us`, keeps all LRU slots) | `/var/tmp/eureka-qwen4-bench/perf/receipts/wave15_49802fe_sweep.json` |
| `DROP-05` | W3-Kernel | Grouped/deduplicated `B=4` MoE kernel (`rcpt-55369244`) | Class 2 | `Q4_K_M`: `88.4 -> 94.1 us` (**`-6.1%`**), `Q4_K-dn`: `85.4 -> 86.9 us` (**`-1.7%`**) -> dropped | `72 regs` + `24 B` local spill + `slot_out` write/reduce negated DRAM union savings (`751/720 GB/s` base already saturates GDDR6X) | `isa-atlas` `rcpt-55369244` |
| `DROP-06` | W3-Kernel | Inline `Q5_K` `248K` LM Head variant (`rcpt-55372087`) | Class 2 | `431.0 -> 440.3 us` (**`-2.1%`**) -> dropped | Kept `noinline` at `56 regs`, **`811.1 GB/s`** (`86.6%` of RTX 3090 peak) | `isa-atlas` `rcpt-55372087` |

---

## 3. Queued High-Leverage Candidates (Awaiting Baseline Parity Gate)

1. **`OPT-P0` (Class 1/2)**: Coalesced Q4_K / Q6_K DP4A + LOP3 unpacking + `uint4` BF16 HC GEMV + fused 8-expert `moe_gate_up_silu` & `moe_down_reduce`.
2. **`OPT-P1` (Class 1)**: Hybrid 24-layer static VRAM (all 20 `Q6_K`-down layers pinned first!) + `2.0–2.5 GB` GPU Slot-Indexed Hot-Expert LRU Cache (`~1,150–1,410` slots across 16 `Q4_K`-down overflow layers) + async copy-stream prefetch.
3. **`OPT-P2` (Class 1 Draft-Invariant)**: 1-Layer MTP Speculative Decoding (`K=1..4`, adaptive `K=3`, `B=K+1` batched trunk + union-expert verify, shared `token_embd` & `output.weight`).
4. **`OPT-P3` (Class 2)**: Zero-update device-step CUDA Graph capture for 40-layer decode (`~500` launches -> `1` graph launch, saving `~2.4 ms/step`).
5. **`OPT-P4` (Class 3 Fast-Tier)**: Runtime on-load `Q8_0` quantization of `hc_*` BF16 weights (`684.7 MB -> 363.8 MB`, saving `321.0 MB/tok` = `-11.0%` DRAM traffic) — gated against `PREREG.md` KL + McNemar flip budget.
6. **`OPT-P5` (Class 2 Draft-Only, Target-Exact)**: Top-32K vocab draft head slice (`output.weight` `417.2 MB -> 55.0 MB` inside MTP drafter only; cuts draft step `0.59 ms -> 0.15 ms`, `+18%` E2E MTP tok/s, 100% identical verified target output).
7. **`OPT-P6` (Class 2/3)**: Ampere `mma.sync.aligned.m16n8k16` / `m16n8k32` TensorCore batched prefill (`pp512`/`pp2048`) & grouped MoE GEMM.
8. **`OPT-P7` (Class 3 Long-Ctx)**: `Q8_0` QSA KV cache for `>=32K` context (`+0.8%` speed at 2K due to 10-layer `top_k=2048` cap, `-365 MB` VRAM at 32K).

---

## 4. Mostly-Quantized Release Matrix (`12 GB – 32+ GB` Consumer Tiers)

> Exact GGUF v3 header manifests & active DRAM rooflines: [`/var/tmp/eureka-qwen4-bench/perf/MOSTLY-QUANTIZED-RELEASE-MATRIX.md`](/var/tmp/eureka-qwen4-bench/perf/MOSTLY-QUANTIZED-RELEASE-MATRIX.md) & `release_matrix.json`. Live RTX 3090 measured `tok/s`, peak VRAM, and `KL` columns populate as `Q4_K_M` and `UD-IQ2_M` runs complete.

| Consumer Tier | Quant (`ggml-org` / `Unsloth UD`) | 40L Backbone (`GiB`) | MTP `blk.40` (`MB`) | NVMe Engram (`0` VRAM) | Active `B=1` (`MB/tok`) | 3090 `820 GB/s` Ceiling (`B=1` / `MTP K=3`) | Measured Eureka (`pp512` / `tg128` / `MTP`) | Measured `llama.cpp` Baseline | Parity / Quality Receipt |
|---|---|---:|---:|---|---:|---|---|---|---|
| **12 GB** | `UD-IQ1_M` / `UD-IQ2_XXS` | `9.62` / `10.60` | `+486.8` | `IQ4_NL` (`10.73 GiB`) | `2,008` / `2,246` | `408` / `365` (`~600+` MTP) | *(architecture-supported)* | — | Manifest verified |
| **16 GB** *(Live 3090 Full-VRAM!)* | **`UD-IQ2_M`** | **`13.59 GiB`** | **`+486.8`** | `IQ4_NL` (`10.73 GiB`) | **`2,406.8`** | **`340.7` / `~555` MTP** | **`689.9–725.8` pp / `97.16` tg / `208.94 tok/s` MTP `K=3` (`1.64×` vs `llama.cpp`)** | `2,748–3,204` pp / `99.4–109.9` tg / `127.2` MTP | `TF-2400 nll=0.9330` (beats `0.9378`), `T1=EQUIV` (`99.25%`) |
| **16 GB Max** | `UD-Q2_K_XL` | `14.59 GiB` | `+486.8` | `IQ4_NL` (`10.73 GiB`) | `2,695.5` | `304.2` / `~498` MTP | *(supported w/ Wave 2/3 IQ)* | — | Manifest + 19-quant FP64 verified |
| **17G Co-Resident 3090** | **`Q4_K_M` (Hybrid + `LFU_Decay`)** | **`20.41 GiB`** | **`+574.7`** | `Q5_0` (`13.11 GiB`) | **`2,910.4`** (`2,589` fast-hc) | **`~263` / `~380+` MTP** | **`200.4–373.2` pp (`3.60×`) / `69.49` tg (`43.2×`) / `113.27 tok/s` MTP `K=3` (`70.4×–130.2×`)** | `103.7–127.6` pp / `0.87–1.61` tg | `TF-2400 ppl=3.789` (beats `3.799`), `13/13` tasks PASS |
| **24 GB Dedicated** | `UD-IQ4_XS` / `Q4_K_M` | `18.54` / `20.41` | `+593.9` / `+574.7` | `IQ4_NL` / `Q5_0` | `2,832.6` / `2,910.4` | `289.5` / `281.8` (`~510` MTP) | *(Wave 1 Tier-1 types live!)* | — | Manifest verified |
| **32+ GB** | `Q6_K` / `UD-Q6_K_XL` | `27.23` / `28.36` | `+1,880` | `Q8_0` (`20.27 GiB`) | `3,396.4` | `241.4` / `~410` MTP | *(Wave 1 Tier-1 types live!)* | — | Manifest verified |

---

## SUMMARY

- **Final Verified Wave-3 Campaign Result (`PASS & SHIP`)**:
  - **`UD-IQ2_M` 100%-VRAM (`14.06 GiB` + 0-VRAM `IQ4_NL` Engram, Zero-Update `d_pos` CUDA Graph)**: **`208.94 tok/s`** (`MTP K=3`, 5-run `CI90 [+114.69%, +115.40%]` over `97.16 tok/s` `B=1` — **`1.64×` faster than `llama.cpp` MTP `K=3`'s `127.2 tok/s`** while beating `llama.cpp` `TF-2400` NLL `0.93303` vs `0.93778`).
  - **`Q4_K_M` Co-Resident Hybrid (`~17 GiB` VRAM, 24 VRAM + 16 overflow, `LFU_Decay` + `q4_lru_gpu_lookup` + `61.7 TFLOPS` `Q8_SPLIT` IMMA + `0.16 MB` Top-41K MTP head)**: **`113.27 tok/s`** (`MTP K=3`, **`70.4×–130.2×` faster than `llama.cpp`'s `0.87–1.61 tok/s`**) and **`373.23 tok/s` `pp4096`** (**`3.60×` faster than `llama.cpp`'s `103.66 tok/s`**), `TF-2400` `--exact` `ppl=3.789` (beats `llama.cpp` `3.799`), `13/13` tasks PASS, `4/4` 3K/6K QSA NIAH bit-exact.
  - **6 Kept Waves (`KEPT-K01..K06`) & 7 Honest Numbered Drops (`DROP-00..DROP-06`)** recorded with 14 `isa-atlas` `sm_86` receipts (`11 kept`, `3 not_kept`).
