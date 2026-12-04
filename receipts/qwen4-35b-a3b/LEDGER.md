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

---

## 2. Not-Kept / Dropped Candidates (`NOT KEPT` — Every Drop Carries Numbers)

*(Per `AGENTS.md` and `ELPIS-MARGINS.md`, every rejected or superseded experiment is logged here with exact measured numbers and reason for rejection.)*

| ID | Wave | Candidate | Class | Measured Delta (`tok/s` / `ms/step` ± CI) | Quality / Failure Reason | Receipt Path |
|---|---|---|---|---|---|---|
| `DROP-00` | W1-Roofline | Full-layer `cuMemHostAlloc` pinned overflow (`5.5 GB`) on live host | Sys | Rejected pre-run (`MemAvailable = 4.4 GiB`, `SwapFree = 33 MiB` -> guaranteed Linux OOM) | Replaced by `mmap(MADV_RANDOM)` + `64–128 MB` pinned ring + `2.0–2.5 GB` GPU Hot-Expert `LFU_Decay` cache | `/var/tmp/eureka-qwen4-bench/perf/ROOFLINE-WAVE1.md` |
| `DROP-01` | W1-Kernel | `Q6_K` algebraic `-32 * s16` no-`__vsub4` GEMV variant | Class 2 | `763.9 GB/s -> 750.7 GB/s` (**`-1.7%`** -> dropped) | Extra `64 B` metadata L1 traffic outweighed removing `__vsub4` | `isa-atlas` receipt (`@isa-kernels` `#18`) |
| `DROP-02` | W1-Audit | `--fast` `hc_*` `Q8_0 × Q8_1` (`DP4A`) vs `Q8_0 × FP32` (`FMA`) | Class 3 | `0.0%` speed gain (`AI = 1.0 FLOP/B` vs `38.0` 3090 ridge) with **`2.1×` worse L2 error** (`0.60–1.05%` vs `0.35–0.62%`) -> dropped in favor of `Q8_0 × FP32` (`cos=0.999990`) | SiLU-skewed `lo[256]` loses precision under `Q8_1`; `llb_qwen4.h` wired to `Q8_0 × FP32` + exact BF16 `output_hc_*` | `/var/tmp/eureka-qwen4-bench/perf/hc_quant_audit.json` |
| `DROP-03` | W1-Cache | Pure `LRU` eviction under `B=4` MTP batched verification | Class 2 | `153.0 MB/cyc` vs `LFU_Decay` **`124.4 MB/cyc`** (`+23.0%` more cold PCIe misses than `LFU_Decay` -> pure `LRU` dropped as default) | `B=4` verify touches ~90 overflow experts/cycle causing pure `LRU` scan pollution; `llb_qwen4.h` defaults to `LFU_Decay` | `/var/tmp/eureka-qwen4-bench/perf/expert_cache_design.json` |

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
| **16 GB** *(Live 3090 Full-VRAM!)* | **`UD-IQ2_M`** | **`13.59 GiB`** | **`+486.8`** | `IQ4_NL` (`10.73 GiB`) | **`2,406.8`** | **`340.7` / `~555` MTP** | *(pending Wave 2 run)* | *(pending `@model-oracle`)* | `PREREG.md` §5.1 |
| **16 GB Max** | `UD-Q2_K_XL` | `14.59 GiB` | `+486.8` | `IQ4_NL` (`10.73 GiB`) | `2,695.5` | `304.2` / `~498` MTP | *(supported w/ Wave 2 IQ)* | — | Manifest verified |
| **17G Co-Resident 3090** | **`Q4_K_M` (Hybrid + `LFU_Decay`)** | **`20.41 GiB`** | **`+574.7`** | `Q5_0` (`13.11 GiB`) | **`2,910.4`** (`2,589` fast-hc) | **`~263` / `~380+` MTP** | *(pending Wave 1/2 run)* | *(pending `@model-oracle`)* | `PREREG.md` §§2–3 |
| **24 GB Dedicated** | `UD-IQ4_XS` / `Q4_K_M` | `18.54` / `20.41` | `+593.9` / `+574.7` | `IQ4_NL` / `Q5_0` | `2,832.6` / `2,910.4` | `289.5` / `281.8` (`~510` MTP) | *(Wave 1 Tier-1 types live!)* | — | Manifest verified |
| **32+ GB** | `Q6_K` / `UD-Q6_K_XL` | `27.23` / `28.36` | `+1,880` | `Q8_0` (`20.27 GiB`) | `3,396.4` | `241.4` / `~410` MTP | *(Wave 1 Tier-1 types live!)* | — | Manifest verified |

---

## SUMMARY

- `LEDGER.md` initialized with exact GGUF v3 byte/FLOP roofline anchors (`2,910.37 MB/tok` `B=1` exact traffic, `321.7 tok/s` 936 GB/s SoL, `281.8 tok/s` 820 GB/s sustained ceiling, `472–551 tok/s` with `K=3` Sliced MTP), `DROP-00` host-RAM OOM guard documented, and prioritized P0–P7 experiment queue ready for Wave 1–4 execution.
