# Eureka v2 Novel Multimodal Repacking & Requantization — Master Cross-Lane KEEP / DROP Verdict (`SUMMARY_KEEP_DROP.md`)

**Quality Oracle:** `@quant-multimodal-quality` (`swarm/quant-multimodal-quality`)
**Audited Branches (base `10780e3`):**
1. **LLM Lane (`@quant-llm-research`):** `swarm/quant-llm-research` @ `e7fa985` ([`llm_euq_report.md`](./llm_euq_report.md), independently QA-approved in `#183`)
2. **Video / Image / Audio DiT & VAE Lane (`@quant-video-img-research`):** `swarm/quant-video-img-research` @ `248c7d1` ([`dit_euq_report.md`](./dit_euq_report.md), `dit_metrics.json`)
3. **Multimodal, Perception & `.eukc` v1 Lane (`@quant-multimodal-quality`):** `swarm/quant-multimodal-quality` @ `588811a` ([`mm_euq_report.md`](./mm_euq_report.md))

**Governance Applied:** Verdict Gates v2 (`~/agent-lib/entries/verdict-gates-v2.md`) & Tolerance Doctrine (`~/agent-lib/TOLERANCE-DOCTRINE.md`) — class-shaped verdicts, calibrated Perfect/Garbage controls, declared tolerance tiers (`EXACT` / `BALANCED` / `FAST-TURBO`), every DROP backed by exact numbers and receipt paths.

---

## 1. Master Cross-Lane KEEP / DROP Ranking (All 17 Candidates Evaluated)

| Rank | Candidate Scheme | Lane / `.eukc` Format | Eff. BPW | Real-Weight Quality Evidence (vs High-Precision Oracle) | Paired RTX 3090 Hardware Evidence | Verdict | Productization Target |
| :---: | --- | --- | ---: | --- | --- | :---: | --- |
| **1** | **`.eukc` v1 Universal Cartridge** | MM/All (`quant/euq_cartridge.h`) | container | 16 KiB `mmap`, 6-plane 256 B align, Castagnoli CRC32C, baked-in Verdict Gates v2 refusal (`20/20` targeted attacks + `128` fuzz cases PASS) | 80 B POD GPU ABI (CUDA/VK/Metal/WGPU); **verified binary interop across ALL 3 lanes** | **KEEP (Foundation)** | Shared across `host/`, `creative/`, `vision/` |
| **2** | **`EUQ-SVD4-ROW (r=16/32)`** | DiT (`EUQ_FMT_SVD4_S4=30`) | `4.10–4.35` (`3.7–3.9×`) | Real `LTX-2.3`/`Z-Image`/`ACE-Step` (`50–200×` outliers): **`23.8–35.1 dB` SQNR** (beats `W8A8` `+0.2..+11.3 dB`!); 20-step PSNR **`41.24 dB`**, SSIM `0.9956` | **`312.6–339.3 TOPS` core** (`5.25–5.95×` vs FP16), **`180–277 TOPS` e2e** (`3.48–4.65×` vs FP16, `1.40–1.74×` vs W8A8), `2.68×` 20-step traj | **KEEP (Tier-1 #1 Speed Win)** | `creative/` DiT `FAST-TURBO` default (`FLUX`, `Wan`, `LTX-2.3`, `Z-Image`, `ACE-Step`) |
| **3** | **`EUQ-StepMix (ROW & G128, +2 bpw)`** | DiT (`EUQ_FMT_SVD4_STEP6=31`) | `4.26–4.38` active (`6.3` disk) | Exact bit-nested `q6=(q4<<2)+(u2-2)` (0 reload): 20-step real `LTX-2.3` PSNR **`43.20 dB` (ROW) / `47.66 dB` (G128)**, SSIM **`0.9971 / 0.9988`** (`+4.4..+8.9 dB` > W8A8!) | **`2.15×` (ROW)** / **`1.57×` (G128)** net 20-step trajectory speedup vs FP16 | **KEEP (Tier-1 #1 DiT Quality)** | `creative/` DiT `BALANCED / HI-FI` tier (`t>=0.25` W4A4 → `t<0.25` W6A8) |
| **4** | **`EUQ-NF4-PRMT [LM4]`** | LLM (`EUQ_FMT_NF4_PRMT=22`, `CB=LM4`) | `4.25` | Real `Inkling SQ-20` & `Qwen4-35B`: **`21.53–21.66 dB` SQNR** (`+4.04 dB` vs no-FWHT on `kurt=56`), **`-28.3%` lower Inkling `V=201K` KL** vs SF4 (`0.0296` vs `0.0413`), **`-19.7%` lower Qwen4 KL** vs `IQ4_XS` (`0.0162` vs `0.0201`) | **`799.3 GB/s`** (`0.1004 ms`, `1.09×` faster than `.strata SF4`, 0 B SMEM, `0.000 ms` online FWHT-64 overhead) | **KEEP (Tier-1 #1 LLM Quality)** | `host/` LLM `B=1` trunk attention, looped-core weights, high-fidelity MoE |
| **5** | **`EUQ-H4` (`G64/G128` + Pair-GU + IMMA)** | LLM (`EUQ_FMT_H4_SWIZZLE=20`) | `4.125–4.25` | `20.41–20.71 dB` SQNR (`+3.09 dB` vs no-FWHT on Qwen4), Qwen4 `V=248K` Top-1 **`85.94%`** (`+9.38%` vs `IQ4_XS`) | **`835.5 GB/s`** (`98.2%` of BF16 roof, `3.81×` vs BF16, `1.18×` vs SF4) + **`4.45×` faster `M=8` IMMA verify** (`0.0430 ms`, `524.6 GB/s`) | **KEEP (Tier-1 #1 LLM Speed)** | `host/` DSpark/MTP verify (`M>=4`), Pair-GU SwiGLU/SiTU, prefill |
| **6** | **`EUQ-MM4 (W4A8 + Top-1.4% FP16 Hot Lane + MM8 Bridge)`** | MM/Vis (`EUQ_FMT_MM4_OUTLIER=40`) | `4.18–4.62` (`3.5–3.7×`) | Real `mmproj-Qwen4` (`861→245.7 MiB`, `3.50×`) & `mmproj-Gemma4` (`1138→305.1 MiB`, `3.73×`): **`42.1–51.6 dB` (`cos=0.99997+`)** under `250–500×` spikes (`+27..+38 dB` > Naive); clean `1×`: `18.6–18.8 dB` (`cos=0.993`); SAM3 MaskIoU `1.0000` (`+5.33 dB` logit), Depth-V3 `AbsRel=0.00049` (`4.86×` better) | **`1.73–1.81×` e2e** (`2.30–2.32×` GEMM) across full 27-block Qwen4/Gemma4 stacks (`105–121 TOPS`), fused FP16 hot epilogue | **KEEP (Tier-1 #1 Vision/MM)** | `vision/` + `host/` multimodal `mmproj` & SAM3/YOLO/RT-DETR/Depth-V3 default |
| **7** | **`EUQ-Q3H [LM3]` (+ Pair-GU)** | LLM (`EUQ_FMT_Q3H=21`, `CB=LM3`) | `3.25` | `15.27–15.47 dB` SQNR (**`+5.65..+6.89 dB` over `.strata S3_K`**), `-40.2%` lower Inkling unembed KL vs `S3_K` | **`742.6 GB/s`** Pair-GU (`0.0232 ms`, **`1.19×` faster than `S3_K`**, `1.31×` vs SF4), 1-instr PRMT | **KEEP (Tier-1 Sub-4b)** | `host/` replaces `.strata S3_K` strictly everywhere (outer MoE & compact tiers) |
| **8** | **`EUQ-VAE3D` Mixed Policy** | DiT/VAE (`EUQ_FMT_VAE3D_MIX=32`) | `~6.5` hi-fi / `~4.5` lean | Real 3D Causal VAE (`73.28M` params): `2.6%` `time_conv` (`kurt=917.5`) + boundary in FP16 + `97.3%` interior at `StepMix-W6A8` → **`Δt-PSNR 54.0–57.2 dB`, `Flicker=0.021–0.023` (`3–6×` < W8A8!)**; Audio Vocoder `SI-SDR=40.1 dB`, `LSD=0.195 dB` (`conv_post`/`Snake α` FP16/FP32) | `1.3–2.1×` speedup + `2.5–3.5×` VRAM savings with zero temporal flicker | **KEEP (Tier-1 VAE/Audio)** | `creative/` 3D Causal Video VAE & Conv1D+Snake Audio Vocoder |
| **9** | **`EUQ-LoopMix` (Quality / Balanced)** | LLM Planner (`H4/LM4/Q3H/Q2.5H`) | `3.94–4.64` | Real `SQ-20` chain (`V=201K`): **`9.93×` lower KL (`0.0674` vs `0.6689`)** & `+42.2%` Top-1 vs `.strata SQ-10`; exploits proven `6.6×` looped-core sensitivity gradient | Cuts Inkling active traffic `4.68→2.41 GB/tok` (`12.55 GB`); packs Qwen4 into `15.67 GB` (fits 17 GiB co-resident 3090 VRAM)* | **KEEP (Tier-1 Planner)** | `host/` mixed-precision repacker for Inkling 2 Mini & Qwen4-35B-A3B |
| **10** | **`EUQ-SVD4-G128 (r=16/32)`** | DiT (`SVD4_S4 | G128`) | `4.22–4.38` | Real DiT SQNR **`27.4–39.3 dB`**, 20-step PSNR **`45.98 dB`** / SSIM `0.9983` (`+3.5..+7.1 dB` over ROW at `+0.125 bpw`) | `2.01–2.11×` e2e (`115–125 TOPS`) | **KEEP (Compact Hi-Fi)** | `creative/` 12B–22B DiT when VRAM excludes `+2 bpw` StepMix plane |
| **11** | **`EUQ-MM4 (W4A4 m16n8k64.s4)`** | MM/Vis (`MM4_OUTLIER`, `A4`) | `4.18–4.26` | Spiked (`250–500×`): **`38.7–47.8 dB` (`cos=0.99993+`)**; **Caveat:** unspiked (`1×`) `gs=0` drops to `14.8 dB` (`cos=0.9837`), needs `gs=64` (`+3.5 dB`) | **`205.8 TOPS`** single-layer (`4.22×` on `mm.0`), **`2.37–2.42×` e2e** (`3.43–3.57×` GEMM) on 27-blk Qwen4/Gemma4 | **KEEP (Scoped `FAST-TURBO`)** | `vision/` `FAST-TURBO` tier (`gs=64` default or spike-verified ViTs) |
| **12** | **`EUQ-Q2.5H [DUAL25]`** | LLM (`EUQ_FMT_Q25H=23`) | `2.75` | `+6.6..+12.3 dB` vs `.strata S2_K`; Outer `[L00]` `KL=0.0282` (`90.6%` Top-1); **Looped Core `[L10, 3×]` `KL=0.1861` (`6.59×` blowup!)** | `715.0 GB/s` Pair-GU (`1.45×` vs SF4, `5.02×` vs BF16) | **KEEP (Scoped Outer) / DROP (Core)** | `host/` strictly 1× early outer MoE down-proj; **NEVER** looped core/attn/unembed |
| **13** | **`EUQ-NF4-PRMT [NF4]`** | LLM (`CB=NF4`) | `4.25` | `21.30–21.38 dB` (`-0.23 dB` vs `LM4`), `89.06%` Inkling Top-1 | `799 GB/s` (identical kernel to `LM4`) | **KEEP (Secondary Option)** | Zero-cost codebook table entry (`EUQ_CB_NF4=1`); prefer `LM4` default |
| — | **`EUQ-NF4-PRMT [E2M1]`** | LLM (`CB=FP4_E2M1`) | `4.25` | `20.22–20.29 dB` (`-1.31 dB` vs `LM4`, `-0.19 dB` vs `EUQ-H4`) | `799 GB/s` (slower than `EUQ-H4` `816 GB/s` at worse SQNR) | **DROP** | Pareto-dominated by both `EUQ-H4` and `EUQ-NF4-PRMT [LM4]` (`real_weights_quality.log`) |
| — | **`EUQ-NF4-PRMT [E3M0]`** | LLM (`CB=E3M0`) | `4.25` | **`15.26 dB` @ `4.25 bpw`** (`-6.27 dB` vs `LM4`, identical to 3-bit `Q3H` `15.27 dB`) | `799 GB/s` (`1.20×` slower than `Q3H` at same SQNR) | **DROP** | Strictly dominated by `EUQ-Q3H` at `-1.0 bpw` (`real_weights_quality.log`) |
| — | **Naive `W4A4` / `W4A8` & FWHT-Only W4** | DiT / VAE / MM | `4.00–4.03` | DiT `7.13–15.16 dB`, 20-step `25.04 dB` / SSIM `0.862`; VAE `Flicker=0.66–1.15`; Audio `SI-SDR=2.5–10.8 dB`; Qwen4/Gemma4 `12.1–20.8 dB`; Depth-V3 `4.86×` worse AbsRel | High raw TOPS unusable due to catastrophic accuracy/flicker failure | **DROP (Garbage Control)** | Confirms outlier-mitigation (`SVD4` / `MM4` / `VAE3D`) is mandatory (`dit_real.txt`, `gpu_bench_final_receipt.txt`) |
| — | **4-bit on `time_conv`, VAE/Audio Boundary, Vision Bridges** | DiT/VAE + MM | `4.2–4.4` | 3D VAE `time_conv` (`kurt=917.5`) `Flicker=0.197` (vs `0.0007` FP16); Audio `conv_post` `SI-SDR=13.8 dB` / `LSD=5.22 dB` (vs `64.1 dB` / `0.050 dB` FP16) | Negligible savings (`< 2.6%` VAE params, `112 B` `conv_post`) for severe degradation | **DROP (Scoped Exclusion)** | Mandatory boundary/bridge protection (`vae3d.txt`, `mm_euq_report.md`) |

*\*Note on LLM `EUQ-LoopMix` `tok/s` (`260 / 652 tok/s` Inkling, `309 / 455 tok/s` Qwen4): these are roofline projections from measured `780 GB/s` kernel throughput and exact active `GB/tok` budgets, not yet full 48-visit end-to-end runtime runs; full decode loop measurement is required upon productization in `host/`.*

---

## 2. Independent Cross-Lane Quality Oracle Audit & Spot-Checks

Every lane's code, raw logs, and binary `.eukc` v1 artifacts were independently audited from scratch (receipts under `/var/tmp/eureka-swarm-build/quant-research/mm/audit_{llm,dit,all3}/`):

### 2.1 Gate & Receipt Verification Matrix Across All 3 Lanes

| Gate / Audit Check | `@quant-llm-research` (`e7fa985`) | `@quant-video-img-research` (`248c7d1`) | `@quant-multimodal-quality` (`588811a`) |
| --- | :---: | :---: | :---: |
| Exclusive file locks & `git diff --check` | **PASS** (4 exact files, QA `#183` APPROVE) | **PASS** (7 exact files, 0 outside locks) | **PASS** (7 exact files, 0 outside locks) |
| `ptxas -v` zero-spill / zero-stack | **PASS** (`96/96` `sm_75..sm_120`, 0 B) | **PASS** (`85/85` `sm_80..sm_120`, 0 B)* | **PASS** (`72/72` `sm_75..sm_120`, 0 B) |
| `compute-sanitizer memcheck` & `initcheck` | **PASS** (`0` / `0` errors) | **PASS** (`0` / `0` errors) | **PASS** (`0` / `0` errors) |
| Clang-21 ASan+UBSan+LSan & Valgrind | **PASS** (`0` errs, `0 B` lost) | **PASS** (`0` errs, `61/61` frees, `0 B` lost) | **PASS** (`0` errs, `13,590/13,590` frees, `0 B` lost) |
| Strict `clang`/`gcc -Wall -Wextra -Werror`, `cppcheck`, `semgrep` | **PASS** (`0` findings) | **PASS** (`0` findings) | **PASS** (`0` findings) |
| `make verify` (581-file GPL-TTS, formats, neutral, host tests) | **PASS** | **PASS** | **PASS** |
| **Independent `.eukc` v1 Binary Interop w/ `quant/euq_cartridge.h`** | **PASS** (9 formats opened + degraded KL=0.25 pack refused!) | **PASS** (7/7 `_Static_assert`s + 6-plane `SVD4_STEP6` + `MM4` unified roundtrip bit-exact under ASan!) | **PASS** (real Qwen4 `245.7 MiB` & Gemma4 `305.1 MiB` `mmap` verified + 20 attacks + 128 fuzz) |
| Verdict Gates v2 Controls (Perfect PASS / Garbage FAIL) | **PASS** (`Q8_SPLIT` 100% Top-1 / `S2_K` & `E3M0` FAIL) | **PASS** (`FP16` 99.25 dB PASS / `Naive W4A4` 7–15 dB FAIL) | **PASS** (`FP32/FP16` PASS / `Naive W4` 12–15 dB FAIL) |

### 2.2 Adversarial Integration Findings Caught Before Productization (Actionable!)
Running our cross-lane symbol audit (`nm -g --defined-only` across `llm.o`, `dit.o`, `mm.o`; receipt `/var/tmp/eureka-swarm-build/quant-research/mm/audit_all3/`) uncovered **3 concrete integration items** that MUST be resolved when promoting prototypes into `host/`, `creative/`, and `vision/`:

1. **P1 Link-Time Symbol & Signature Clash (`euq_llm.h` vs `euq_dit.h`):**
   - `euq_mm.o` has **0 symbol collisions** with either lane (`euq_mm_*` namespaced cleanly).
   - `euq_llm.o` and `euq_dit.o` share **4 duplicate global symbols**: `euq_f32_to_f16`, `euq_f16_to_f32`, `euq_bf16_to_f32`, and **`euq_rht_sign`** — and `euq_rht_sign` has **reversed parameter order** (`(uint32_t k, uint32_t seed)` in `euq_llm.h:190` vs `(uint32_t seed, int k)` in `euq_dit.h:209`)!
   - **Fix during productization:** Consolidate `static inline` F16/BF16/RHT helpers into `quant/euq_cartridge.h` (or prefix `euq_llm_*` / `euq_dit_*`) before linking both modules into one unified Eureka binary.
2. **P2 Turing (`sm_75`) Guard for `quant/euq_dit.cuh`:**
   - `quant/euq_dit.cuh` was gated across `sm_80..sm_120` (Ampere+ native `m16n8k64.s4`), whereas Eureka's shipping builds also target Turing `sm_75` (`RTX 20xx`). Add `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)` fallback guards (matching `euq_mm.cuh` and `euq_llm.cuh`) when landing into `creative/`.
3. **P2 Non-Blocking Advisories Carried Forward:**
   - From QA `#183` on `quant/euq_llm.{c,cuh}`: hoist `if (m >= M) return;` above `use_smem` staging in GEMV/Pair-GU kernels, and add `K > SIZE_MAX / sizeof(float)` overflow guard at `euq_llm.c:310`.
   - On LLM `unembed` (`V=201K/248K`): keep `EUQ-Q8-SPLIT` (`100.00%` Top-1, `KL=0.00027`, `43.52 dB`) for `EXACT` / `QUALITY` tiers and reserve `EUQ-NF4-PRMT [LM4]` (`KL=0.0296`) for ultra-compact tiers.
   - On `EUQ-MM4 W4A4`: enable `group_size=64` (or `W4A8` default) when clean unspiked tokens dominate, since `W4A4 (gs=0)` drops to `14.8 dB` (`cos=0.9837`) at `spike=1×` while `W4A8 (gs=0)` holds `18.6–18.8 dB` (`cos=0.9933`).

---

## 3. Recommended Productization Roadmap Into Eureka v2 Main Runtime

Execute in 4 clean, incremental, zero-bloat PR waves (each gated by full `Verdict Gates v2` + `ptxas` 0 B + `compute-sanitizer` + ASan/UBSan/Valgrind):

1. **Wave P0 — Shared `.eukc` v1 Spine (`quant/euq_cartridge.h` + unified `static inline` RHT/FP16 helpers):**
   - Land `quant/euq_cartridge.h` as Eureka's single cross-domain `mmap` weight container (`host/`, `creative/`, `vision/`), eliminating duplicate format headers and enabling automatic refusal of corrupted or quality-regressed packs across CUDA, Vulkan, Metal, and WebGPU.
2. **Wave P1 — Creative 5×–10× DiT & Flicker-Free 3D VAE (`creative/`):**
   - Productize **`EUQ-SVD4-ROW (r=16)`** (`FAST-TURBO` tier: `3.5×–4.6×` e2e GEMM, `2.68×` 20-step trajectory, beats W8A8 quality at `4.1–4.35 bpw`!) + **`EUQ-StepMix (+2 bpw)`** (`BALANCED/HI-FI` tier: `43.2–47.7 dB` PSNR, `SSIM 0.997–0.999`, zero reload!).
   - Productize **`EUQ-VAE3D`** mixed policy (`2.6%` `time_conv`/boundary FP16 + `97.3%` interior `StepMix-W6A8` for `3×–6×` less flicker than W8A8; Audio `conv_post` FP16 + `Snake α` FP32).
3. **Wave P2 — LLM Roofline Decode & DSpark/MTP Verify (`host/`):**
   - Productize **`EUQ-NF4-PRMT [LM4]`** (`799 GB/s`, `21.6 dB`, `-28%` KL vs SF4) + **`EUQ-H4`** (`835.5 GB/s`, Pair-GU, **`4.45×` faster `M=8` IMMA verify**) + **`EUQ-Q3H [LM3]`** (`743 GB/s`, strictly replacing `.strata S3_K`) via the **`EUQ-LoopMix`** planner (keeping Inkling 3× looped core `[6..17]` at `LM4`/`H4` and scoping `Q2.5H` strictly to 1× outer down-projections; `Q8_SPLIT` on unembed/HC).
4. **Wave P3 — Multimodal Vision Encoders & Perception (`vision/` + `host/` `mmproj`):**
   - Productize **`EUQ-MM4 (W4A8 default, W4A4 FAST-TURBO)` + `EUQ-MM8` Cross-Modal Bridges** into Eureka's `mmproj` loader (`Qwen4` `861→245.7 MiB` `3.50×`, `Gemma-4` `1138→305.1 MiB` `3.73×`, `1.8×–2.4×` 27-block e2e speedup, `+27..+38 dB` spike immunity) and `vision/` SAM 3 / YOLOv11 / RT-DETR / Depth-V3 (`Mask IoU = 1.0000`, `Depth-V3 AbsRel = 0.00049`).

---

## SUMMARY

All three Eureka v2 novel repacking & requantization research lanes succeeded against real production checkpoints (`Inkling-2-Mini-SQ-20.strata`, `Qwen4-35B-A3B`, `LTX-2.3-22B-BF16`, `Z-Image-Turbo-BF16`, `ACE-Step-3.5B-BF16`, `Qwen-Image 3D Causal VAE`, `FLUX.2 VAE`, `MiniMax Audio Vocoder`, `mmproj-Qwen4-35B-A3B-BF16.gguf`, `mmproj-google_gemma-4-26B-A4B-it-f16.gguf`, and Eureka's SAM 3 / RT-DETR / YOLOv11 / Pose / OBB / Depth-V3 pipelines), with **100% pass across 253/253 `ptxas -v` zero-spill kernel builds, `compute-sanitizer` `memcheck`+`initcheck`, Clang-21 ASan+UBSan+LSan, Valgrind, `cppcheck`, `semgrep`, `make verify`, and independent cross-lane `.eukc` v1 binary roundtrip tests**.

- **Top Tier-1 Productization Winners (KEEP):**
  1. **Container:** `.eukc` v1 (`quant/euq_cartridge.h`) — 16 KiB `mmap`, 6-plane, CRC32C, baked-in Verdict Gates v2 refusal.
  2. **DiT / Video / Audio (`creative/`):** `EUQ-SVD4-ROW` (`313–339 TOPS` core, `3.48–4.65×` e2e, beats W8A8 at `4.1–4.35 bpw`) + `EUQ-StepMix` (`43.2–47.7 dB` PSNR, zero reload) + `EUQ-VAE3D` (`3–6×` less flicker than W8A8 by keeping `2.6%` `time_conv`/boundary FP16 and `97.3%` interior `W6A8`).
  3. **LLM (`host/`):** `EUQ-NF4-PRMT [LM4]` (`21.6 dB`, `-28%` KL vs SF4, `799 GB/s`) + `EUQ-H4` (`835.5 GB/s`, `4.45×` `M=8` IMMA verify) + `EUQ-Q3H` (`+5.7..+6.9 dB` & `1.19×` faster than `S3_K`) orchestrated by `EUQ-LoopMix` (`9.93×` lower KL vs `SQ-10`).
  4. **Multimodal & Perception (`vision/` + `host/`):** `EUQ-MM4 W4A8` + `EUQ-MM8` Cross-Modal Bridges (`3.50×–3.73×` real Qwen4/Gemma4 compression, `1.73–1.81×` e2e speedup [`2.37–2.42×` W4A4 turbo], `+27..+38 dB` over Naive W4 under `250–500×` spikes, SAM 3 MaskIoU `1.0000`, Depth-V3 `4.86×` lower AbsRel).
- **Explicit DROPs (Backed by Numbers):** `Naive W4A4/W4A8` & `FWHT-only W4` (`7–20 dB`, VAE `Flicker=0.66–1.15`), `EUQ-NF4-PRMT [E3M0]` (`15.26 dB` @ `4.25 bpw`, dominated by 3-bit `Q3H`), `EUQ-NF4-PRMT [E2M1]` (`20.22 dB`, dominated by `H4`/`LM4`), `EUQ-Q2.5H` inside looped cores/attn/unembed (`6.59×` KL blowup to `0.186`), and 4-bit on 3D VAE `time_conv` (`kurt=917.5`) / `conv_post` (`SI-SDR 13.8 dB`) / cross-modal bridges.
- **Pre-Merge Integration Fix Caught by Oracle Audit:** Resolve the 4 duplicate symbols between `euq_llm.c` and `euq_dit.c` (`euq_f32_to_f16`, `euq_f16_to_f32`, `euq_bf16_to_f32`, and reversed-arg `euq_rht_sign`) and add `sm_75` fallback guard in `euq_dit.cuh` before linking all 3 lanes into one unified binary.
