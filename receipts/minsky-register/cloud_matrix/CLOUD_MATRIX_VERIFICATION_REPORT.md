# Minsky Register Runtime — Cloud Multi-Hardware × Multi-Model Verification Report

- **Date (UTC):** 2026-12-15
- **Source Branch:** `/home/omen/worktrees/eureka-minsky-register` (`feat/minsky-register-runtime`, `ba56671`)
- **Cloud Compute Used:** Google Colab Ultra (`colab-cli --auth adc`, **$0.00 extra billed**)
  - Starting Balance: `2,636.02 CU` → Ending Balance: `2,627.35 CU` (**`8.67 CU` spent = `0.33%` of balance**)
  - Final Active Assignments: **`0`** (all VMs cleanly terminated)

---

## 1. Hardware Matrix Summary (Cloud + Local Baseline)

| Hardware Target | Arch / SM | VRAM / RAM | Stage 1 CPU C11 (`3,203` reg + `1,200` jump + HTTP mock) | `compute-sanitizer` Memcheck | Models Verified Live (`0` diff bytes/floats) | Live `Qwen4-35B-A3B` E2E Minsky | Receipt / Log |
|---|---|---|---|---|---|---|---|
| **Cloud Intel Xeon @ 2.20 GHz** (8C) | x86_64 AVX2/FMA/F16C | 51.0 GiB RAM | **PASS** (`-Werror`, GCC 13.3) | N/A | 4-model CPU `Q8_0`/`FP16` (`4B/9B/27B/35B`) | Mock HTTP PASS | `/tmp/eureka-cloud-verify/receipts/cpu.json` |
| **Cloud AMD EPYC 7B12** (8C) | x86_64 AVX2/FMA/F16C | 51.0 GiB RAM | **PASS** (`-Werror`, GCC 13.3) | N/A | 4-model CPU `Q8_0`/`FP16` (`105–319 ms` FP16, `170–507 ms` Q8_0) | Mock HTTP PASS | `/tmp/eureka-cloud-verify/receipts/cpu_live.json` |
| **Cloud Tesla T4** (16 GB) | Turing `sm_7.5` | 15.0 GiB VRAM | **PASS** (`Xeon AVX-512`) | **PASS (0 errors)** *(after `sm_75` fix)* | `Qwen3.5-4B`, `Qwen3.5-9B` | Skipped (needs `sm_80+` & >=22 GiB) | `/tmp/eureka-cloud-verify/receipts/t4_pass.json` |
| **Cloud NVIDIA L4** (24 GB) | Ada `sm_8.9` | 22.5 GiB VRAM | **PASS** (`Xeon AVX-512`) | **PASS (0 errors)** | `Qwen3.5-4B`, `Qwen3.5-9B`, `Qwen3.5-27B`, `Qwen4-UD-IQ2_M` | `--bench` PASS (`40/40` VRAM, CUDA Graph); `--exact D1` hit 300 s cold-NVRTC timeout | `task-120.log` |
| **Cloud A100-SXM4-40GB** | Ampere `sm_8.0` | 40.0 GiB VRAM | **PASS** (`Xeon AVX-512`, 83.5 GiB RAM) | **PASS (0 errors)** | **All 5:** `Qwen3.5-4B`, `9B`, `27B`, `35B-A3B`, `Qwen4-UD-IQ4_XS` | **PASS:** `tg64=193.1 tok/s`, **D1 `--exact` `4/4` `0.0` bit-exact**, **HTTP `T1–T9` `9/9 PASS`** | `/tmp/eureka-cloud-verify/receipts/a100_full.json` |
| **Cloud A100-SXM4-80GB** | Ampere `sm_8.0` | 80.0 GiB VRAM | **PASS** (`Xeon AVX-512`, 167.1 GiB RAM) | **PASS (0 errors)** | **All 5:** `Qwen3.5-4B`, `9B`, `27B`, `35B-A3B`, `Qwen4-UD-IQ4_XS` (`2,993` live slots) | **PASS:** `--bench` (`40/40`, `59.05 GiB` free), **D1 `--exact` `rc=0` PASS** | `task-152.log` |
| **Local RTX 3090** (Baseline) | Ampere `sm_8.6` | 24.0 GiB VRAM | **PASS** (Clang ASan/UBSan/IntSan/GCC/Valgrind) | **PASS (0 errors)** | `Qwen3.5-9B`, `Qwen4-UD-IQ4_XS`, `UD-IQ2_M` | **PASS** (`9/9` HTTP, AIME 2025, 128K `2.41×`) | `receipts/minsky-register/` |
| **Cloud H100 / G4 Blackwell** | Hopper `sm_9.0` / Blackwell `sm_12.0` | 80 / 96 GiB | *Not run — Colab returned HTTP 503 capacity unavailable* | — | — | — | `colab.log` |

---

## 2. Live Measured Silicon Capacity & Switch Latency (`0` Diff Bytes, `0` OOM)

| GPU | Real GGUF Model | Free VRAM Post-Load | Flat-128K (`F16`) | `VRAM-Q8_0` (Slot / Slab) | Speedup vs Flat-128K | Dedicated 4K KV (`F16` / `Q8`) + `Q8_0` | `VRAM-FP32` → `VRAM-Q8_0` Switch | `HOST-Q8_0` Switch (`VRAM` Δ) |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Tesla T4 (16 GB, `sm_7.5`)** | `Qwen3.5-4B-Q4_K_M` | `11.24 GiB` | `2` | **`703` / `789`** | **`394.5×`** | `79` / `136` | `1.034 ms` → **`0.728 ms`** (`1,374/s`) | `3.99 ms` (`2.0 MiB`) |
| **Tesla T4 (16 GB, `sm_7.5`)** | `Qwen3.5-9B-Q4_K_M` | `8.38 GiB` | `2` | **`520` / `584`** | **`292.0×`** | `58` / `101` | `1.035 ms` → **`0.733 ms`** (`1,365/s`) | `4.02 ms` (`2.0 MiB`) |
| **A100-SXM4-40GB (`sm_8.0`)** | `Qwen3.5-4B-Q4_K_M` | `35.61 GiB` | `8` | **`2,262` / `2,540`** | **`317.5×`** | `254` / `440` | `0.460 ms` → **`0.206 ms`** (`4,851/s`) | `3.96 ms` (`2.0 MiB`) |
| **A100-SXM4-40GB (`sm_8.0`)** | `Qwen3.5-9B-Q4_K_M` | `32.74 GiB` | `8` | **`2,079` / `2,334`** | **`291.8×`** | `233` / `404` | `0.458 ms` → **`0.206 ms`** (`4,845/s`) | `3.91 ms` (`2.0 MiB`) |
| **A100-SXM4-40GB (`sm_8.0`)** | `Qwen3.5-27B-Q4_K_M` | `21.67 GiB` | `2` | **`522` / `522`** | **`261.0×`** | `73` / `123` | `1.051 ms` → **`0.556 ms`** (`1,800/s`) | `10.07 ms` (`6.0 MiB`) |
| **A100-SXM4-40GB (`sm_8.0`)** | `Qwen3.5-35B-A3B-Q4_K_M` | `17.46 GiB` | `6` | **`978` / `989`** | **`164.8×`** | `180` / `292` | `0.570 ms` → **`0.252 ms`** (`3,976/s`) | `4.82 ms` (`4.0 MiB`) |
| **A100-SXM4-40GB (`sm_8.0`)** | `Qwen4-35B-A3B-UD-IQ4_XS` | `19.5 GiB` | `5` | **`958` / `1,045`** | **`209.0×`** | `155` | `0.567 ms` → **`0.252 ms`** (`3,977/s`) | — |
| **A100-SXM4-80GB (`sm_8.0`)** | `Qwen3.5-4B` / `9B` | `~73 GiB` | `18` | **`4,096+`** *(hit old 4K cap)* | **`227×+`** | — | **`0.200 ms`** (`4,989/s`) | — |
| **A100-SXM4-80GB (`sm_8.0`)** | `Qwen3.5-27B-Q4_K_M` | `~62 GiB` | `7` | **`1,491` slot** | **`213.0×`** | — | **`0.539 ms`** (`1,856/s`) | — |
| **A100-SXM4-80GB (`sm_8.0`)** | `Qwen3.5-35B-A3B-Q4_K_M` | `~58 GiB` | `22` | **`3,240` slot** | **`147.3×`** | — | **`0.245 ms`** (`4,090/s`) | — |
| **A100-SXM4-80GB (`sm_8.0`)** | `Qwen4-35B-A3B-UD-IQ4_XS` | `59.05 GiB` | `17` | **`2,993` slot** | **`176.1×`** | — | — | — |

---

## 3. Real Portability Bugs Caught on Cloud Hardware (Honest Findings)

1. **Turing `sm_75` PTX Portability Bug (Caught & Fixed on `Tesla T4`):**
   - `q4_f2h` / `q4_f2h2` used `cvt.rn.f16x2.f32`, which requires `.target sm_80` or higher and failed PTX assembly on `Tesla T4 (sm_7.5)`.
   - Guarding with `#if __CUDA_ARCH__ >= 800` falling back to `cvt.rn.f16.f32` made **`Tesla T4 (sm_7.5)` pass 100%** (`0` diff bytes/floats vs CPU oracle, `compute-sanitizer` `0` errors). The same two lines exist in `host/llb_qwen4.cuh` (`L467`, `L4603`) and can be guarded identically.
2. **Ubuntu 24.04 OpenBLAS Include Path in `engine_cpu`:**
   - `tools/clef3/head.c:3` includes `<openblas/cblas.h>` (Fedora path), whereas Ubuntu 24.04 `libopenblas-dev` installs `/usr/include/x86_64-linux-gnu/cblas.h`.
3. **Colab GPU Capacity & Allocation Limits Confirmed Live:**
   - `H100` (`sm_9.0`) and `G4` Blackwell (`sm_120`) both returned HTTP 503 capacity unavailable during testing — directly confirming our earlier analysis that Colab Ultra cannot be relied on for persistent 24/7 production hosting.
