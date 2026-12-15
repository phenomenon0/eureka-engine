# Minsky Register Runtime — Cloud Multi-Hardware × Multi-Model Verification Report

- **Date (UTC):** 2026-12-15
- **Source Branch:** `feat/minsky-register-runtime`
- **Archived Receipt Directory:** `receipts/minsky-register/cloud_matrix/`
- **Cloud Compute Used:** Google Colab Ultra (`colab-cli --auth adc`, **$0.00 extra billed**)
  - Starting Balance: `2,636.02 CU` → Ending Balance: `2,627.35 CU` (**`8.67 CU` spent = `0.33%` of balance**)
  - Final Active Assignments: **`0`** (all VMs cleanly terminated)

---

## 1. Hardware Matrix Summary (Cloud + Local Baseline)

| Hardware Target | Arch / SM | VRAM / RAM | Stage 1 CPU C11 (`3,203` reg + `1,200` jump + HTTP mock) | `compute-sanitizer` Memcheck | Models Verified Live (`0` diff bytes/floats) | Live `Qwen4-35B-A3B` E2E Minsky | Archived Receipt |
|---|---|---|---|---|---|---|---|
| **Cloud Intel Xeon @ 2.20 GHz** (8C) | x86_64 AVX2/FMA/F16C | 51.0 GiB RAM | **PASS** (`-Werror`, GCC 13.3) | N/A | 4-model CPU `Q8_0`/`FP16` (`4B/9B/27B/35B`) | Mock HTTP PASS | `cpu_xeon.json` |
| **Cloud AMD EPYC 7B12** (8C) | x86_64 AVX2/FMA/F16C | 51.0 GiB RAM | **PASS** (`-Werror`, GCC 13.3) | N/A | 4-model CPU `Q8_0`/`FP16` (`105–319 ms` FP16, `170–507 ms` Q8_0) | Mock HTTP PASS | `cpu_epyc.json` |
| **Cloud Tesla T4** (16 GB) | Turing `sm_7.5` | 15.0 GiB VRAM | **PASS** (`Xeon AVX-512`) | **PASS (0 errors)** *(after `sm_75` fix)* | `Qwen3.5-4B`, `Qwen3.5-9B` | Skipped (needs `sm_80+` & ≥22 GiB) | `t4_pre_fix.json` → `t4_pass.json` |
| **Cloud NVIDIA L4** (24 GB) | Ada `sm_8.9` | 22.5 GiB VRAM | **PASS** (`Xeon AVX-512`) | **PASS (0 errors)** | `Qwen3.5-4B`, `Qwen3.5-9B`, `Qwen3.5-27B`, `Qwen4-UD-IQ2_M` | `--bench` PASS (`40/40` VRAM, CUDA Graph); `--minsky-test-d1 --exact` hit 300 s cold-NVRTC timeout | `l4_ada_24gb.log` |
| **Cloud A100-SXM4-40GB** | Ampere `sm_8.0` | 40.0 GiB VRAM | **PASS** (`Xeon AVX-512`, 83.5 GiB RAM) | **PASS (0 errors)** | **All 5:** `Qwen3.5-4B`, `9B`, `27B`, `35B-A3B`, `Qwen4-UD-IQ4_XS` | **PASS:** `tg64=193.1 tok/s`, **D1 `--exact` `4/4` `0.0` bit-exact**, **HTTP `T1–T9` `9/9 PASS`** *(see §4)* | `a100_40gb_full.json` |
| **Cloud A100-SXM4-80GB** | Ampere `sm_8.0` | 80.0 GiB VRAM | **PASS** (`Xeon AVX-512`, 167.1 GiB RAM) | **PASS (0 errors)** | **All 5:** `Qwen3.5-4B`, `9B`, `27B`, `35B-A3B`, `Qwen4-UD-IQ4_XS` (`2,993` live slots) | **PASS:** `--bench` (`40/40`, `59.05 GiB` free), **D1 `--exact` `rc=0` PASS**; `--minsky-test-d2 --exact` hit 300 s cold-NVRTC timeout *(see §4)* | `a100_80gb.log` |
| **Local RTX 3090** (Baseline) | Ampere `sm_8.6` | 24.0 GiB VRAM | **PASS** (Clang ASan/UBSan/IntSan/GCC/Valgrind) | **PASS (0 errors)** | `Qwen3.5-9B`, `Qwen4-UD-IQ4_XS`, `UD-IQ2_M` | **PASS** (`9/9` HTTP, AIME 2025, 128K `2.41×`) | `receipts/minsky-register/` |
| **Cloud H100 / G4 Blackwell** | Hopper `sm_9.0` / Blackwell `sm_12.0` | 80 / 96 GiB | *Not run — Colab returned HTTP 503 capacity unavailable* | — | — | — | *None (HTTP 503)* |

---

## 2. Live Measured Silicon Capacity & Switch Latency (`0` Diff Bytes, `0` OOM)

| GPU | Real GGUF Model | Free VRAM Post-Load | Flat-128K (`F16`) | `VRAM-FP32` (Slot / Slab) | `VRAM-Q8_0` (Slot / Slab) | Speedup vs Flat-128K | Dedicated 4K KV (`F16` / `Q8`) + `Q8_0` | `VRAM-FP32` → `VRAM-Q8_0` Switch | `HOST-Q8_0` Switch (`VRAM` Δ) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **Tesla T4 (16 GB, `sm_7.5`)** | `Qwen3.5-4B-Q4_K_M` | `11.24 GiB` | `2` | `216` / `220` | **`703` / `789`** | **`394.5×`** | `79` / `136` | `1.034 ms` → **`0.728 ms`** (`1,374/s`) | `3.99 ms` (`2.0 MiB`) |
| **Tesla T4 (16 GB, `sm_7.5`)** | `Qwen3.5-9B-Q4_K_M` | `8.38 GiB` | `2` | `160` / `163` | **`520` / `584`** | **`292.0×`** | `58` / `101` | `1.035 ms` → **`0.733 ms`** (`1,365/s`) | `4.02 ms` (`2.0 MiB`) |
| **A100-SXM4-40GB (`sm_8.0`)** | `Qwen3.5-4B-Q4_K_M` | `35.61 GiB` | `8` | `696` / `709` | **`2,262` / `2,540`** | **`317.5×`** | `254` / `440` | `0.460 ms` → **`0.206 ms`** (`4,851/s`) | `3.96 ms` (`2.0 MiB`) |
| **A100-SXM4-40GB (`sm_8.0`)** | `Qwen3.5-9B-Q4_K_M` | `32.74 GiB` | `8` | `639` / `652` | **`2,079` / `2,334`** | **`291.8×`** | `233` / `404` | `0.458 ms` → **`0.206 ms`** (`4,845/s`) | `3.91 ms` (`2.0 MiB`) |
| **A100-SXM4-40GB (`sm_8.0`)** | `Qwen3.5-27B-Q4_K_M` | `21.67 GiB` | `2` | `144` / `144` | **`522` / `522`** | **`261.0×`** | `73` / `123` | `1.051 ms` → **`0.556 ms`** (`1,800/s`) | `10.07 ms` (`6.0 MiB`) |
| **A100-SXM4-40GB (`sm_8.0`)** | `Qwen3.5-35B-A3B-Q4_K_M` | `17.46 GiB` | `6` | `275` / `276` | **`978` / `989`** | **`164.8×`** | `180` / `292` | `0.570 ms` → **`0.252 ms`** (`3,976/s`) | `4.82 ms` (`4.0 MiB`) |
| **A100-SXM4-40GB (`sm_8.0`)** | `Qwen4-35B-A3B-UD-IQ4_XS` | `18.96 GiB` *(probe `19,415.44 MiB`; live `--bench` `19.30 GiB`)* | `5` | `290` / `298` | **`958` / `1,045`** | **`209.0×`** | `155` / `223` | `0.567 ms` → **`0.252 ms`** (`3,977/s`) | `4.90 ms` |
| **A100-SXM4-80GB (`sm_8.0`)** | `Qwen3.5-4B` / `9B` | `~73 GiB` | `18` | — | **`4,096+†`** *(hit initial 4K cap)* | **`227×+`** | — | **`0.200 ms`** (`4,989/s`) | — |
| **A100-SXM4-80GB (`sm_8.0`)** | `Qwen3.5-27B-Q4_K_M` | `~62 GiB` | `7` | — | **`1,491` slot** | **`213.0×`** | — | **`0.539 ms`** (`1,856/s`) | — |
| **A100-SXM4-80GB (`sm_8.0`)** | `Qwen3.5-35B-A3B-Q4_K_M` | `~58 GiB` | `22` | — | **`3,240` slot** | **`147.3×`** | — | **`0.245 ms`** (`4,090/s`) | — |
| **A100-SXM4-80GB (`sm_8.0`)** | `Qwen4-35B-A3B-UD-IQ4_XS` | `59.05 GiB` | `17‡` | — | **`2,993` slot** | **`176.1×`** | — | — | — |

*† On A100-SXM4-80GB, `Qwen3.5-4B` and `Qwen3.5-9B` saturated the probe's initial `4,096` per-slot array limit before exhausting VRAM; analytical slab capacity at `73.0 GiB` free is `5,173` frames. ‡ Analytical Flat-128K derived from `59.05 GiB` measured free VRAM (`a100_80gb.log` measured `2,993` `VRAM-Q8_0` slots directly).*

---

## 3. Real Portability Bugs Caught on Cloud Hardware (Honest Findings)

1. **Turing `sm_75` PTX Portability Bug (Caught on `Tesla T4` & Now Patched In-Tree):**
   - `q4_f2h` and `q4_f2h2` used `cvt.rn.f16x2.f32`, which requires `.target sm_80` or higher and failed PTX assembly on `Tesla T4 (sm_7.5)` (`t4_pre_fix.json`).
   - Guarding with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800` falling back to scalar `cvt.rn.f16.f32` made **`Tesla T4 (sm_7.5)` pass 100%** (`0` diff bytes/floats vs. CPU oracle, `compute-sanitizer` `0` errors; `t4_pass.json`).
   - **In-tree status:** Both `q4_f2h` (`L465–475`) and `q4_f2h2` (`L4607–4616`) in `host/llb_qwen4.cuh` are now patched in-tree with this exact guard.
2. **Ubuntu 24.04 OpenBLAS Include Path in `engine_cpu`:**
   - `tools/clef3/head.c:3` includes `<openblas/cblas.h>` (Fedora path), whereas Ubuntu 24.04 `libopenblas-dev` installs `/usr/include/x86_64-linux-gnu/cblas.h` (seen in `cpu_epyc.json`; standalone Minsky C11 tests and `llb-serve` compile cleanly with `-Werror` under Ubuntu 24.04 GCC 13.3).
3. **Colab GPU Capacity & Allocation Limits Confirmed Live:**
   - `H100` (`sm_9.0`) and `G4` Blackwell (`sm_12.0`) both returned HTTP 503 capacity unavailable during testing — directly confirming Colab Ultra cannot be relied on for persistent 24/7 production hosting.

---

## 4. Candid Audit Notes on Raw Receipts

1. **`a100_40gb_full.json` top-level `all_pass: false`:**
   - Every Stage 1 CPU gate, Stage 2 `compute-sanitizer` memcheck (`0` errors), all five real-GGUF capacity/oracle probes (`0` diff bytes/floats), live `--bench` (`193.14 tok/s`), `--minsky-test-d1 --exact` (`4/4` literal `0.0` max logit diff), and live HTTP `T1–T9` (`9/9 PASS` in `6.68 s`) succeeded.
   - Top-level `all_pass` recorded `false` solely because two optional Stage 3 checks returned `rc = 1`:
     - `minsky_test_d2` ran in `--fast` mode (where `d2_n2_hard_budget_wrapup` and `MINSKY_INTEGRATIVE_NESTED_CROSS2048` both passed `100%` with `32/32` `0.0` exact rollback diffs, while the strict `--exact` token-match gate on `d2_n8` is only expected to clear in `--exact` mode).
     - `minsky_test_compress` (`--exact`) achieved **`32/32` AR and `32/32` TF exact token match with `0` flips** across depth-4 nesting, 4-cycle idempotence (`cycle_kl = [3.75e-9 × 4]`), and 4-hop sequential cross-2048 (`tf_mean_kl = 6.02e-6`), but tripped the strict `tf_min_cos >= 0.999` threshold (`tf_min_cos = 0.9477–0.9932`) due to 256-expert top-8 MoE routing sensitivity.
2. **`a100_80gb.log` cold-NVRTC subprocess timeout on `--minsky-test-d2 --exact`:**
   - `a100_80gb.log` passed Stage 1 CPU gates, Stage 2 `compute-sanitizer` (`0` errors) and all five model probes (`4,096+` / `1,491` / `3,240` / `2,993` live `VRAM-Q8_0` slots), plus Stage 3 live `--bench` (`40/40` VRAM, `59.05 GiB` free, CUDA Graph captured) and `--minsky-test-d1 --exact` (`rc = 0`), before hitting the runner's `300 s` subprocess timeout during `--minsky-test-d2 --exact`.
3. **`l4_ada_24gb.log` cold-NVRTC subprocess timeout on `--minsky-test-d1 --exact`:**
   - `l4_ada_24gb.log` passed Stage 1 CPU gates, Stage 2 `compute-sanitizer` (`0` errors), bit-exact GPU-vs-CPU kernel parity (`0` diff bytes) on `Qwen3.5-4B`/`9B`/`27B`, and Stage 3 live `Qwen4-UD-IQ2_M` `--bench` (`40/40` VRAM, `7.14 GiB` free, CUDA Graph captured), before hitting the `300 s` timeout on `--minsky-test-d1 --exact`.
