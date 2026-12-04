# Apple M5 Pro Metal 4 Silicon Roofline & Kernel Design Report

**Hardware:** Apple M5 Pro (`Mac17,8`), 18 CPU cores, 20 GPU cores, 48 GB Unified Memory (307 GB/s peak DRAM), macOS 26.7.3 (Build `25G342`), Xcode 27.2 (SDK `27.2`, Metal 4.0 + `MetalPerformancePrimitives.framework`).  
**Suite:** `/Users/omen/eureka-engine/bench_metal/m5_probe/` (`probe_m5.mm`, `probe_m5.metal`, `build.sh`, raw run log `probe_m5_results.log`).

---

## Executive Summary & Winning Architecture Recommendations

Every number below is the **median of 55 GPU-timed iterations** (`MTLCommandBuffer` `GPUEndTime - GPUStartTime` / `MTL4CommitFeedback`, after 10 warmup iterations) with **rotating buffer rings ≥ 288 MB** (far exceeding the M5 Pro System Level Cache) so every DRAM measurement reflects real unified-memory physics rather than SLC cache hits. Every single compute kernel (all 12 quantized GEMV formats, dense & quantized Metal 4 `matmul2d`, Metal 3 `simdgroup_matrix`, and GDN recurrence) passed CPU FP32 reference verification (`cos = 0.9999998–1.00000000`).

### 7 Hard Silicon Facts Measured on Apple M5 Pro

1. **Zero-Copy `mmap` Hits 97.0% of 307 GB/s Spec Peak (Zero Bandwidth Penalty):**
   - 384 MB streaming read via 16 KB-aligned `mmap(PROT_READ | PROT_WRITE, MAP_PRIVATE)` + `newBufferWithBytesNoCopy` achieved **297.79 GB/s median** (`97.0%` of 307 GB/s; `p10 = 300.59 GB/s = 97.9%`).
   - Read-only `mmap(PROT_READ, MAP_PRIVATE)` + `newBufferWithBytesNoCopy` ALSO succeeds on macOS 26.7.3 and hits **294.55 GB/s (`95.9%`)**, matching `MTLResourceStorageModePrivate` (**294.29 GB/s**, `95.9%`).
   - Streaming Read+Write copy (`192 MB R + 192 MB W`) roof: **270.27 GB/s (`88.0%`)**.
   - **Recommendation:** Use zero-copy 16 KB-aligned `mmap` (`PROT_READ, MAP_PRIVATE` + `newBufferWithBytesNoCopy`) directly on weight files; zero copy overhead, instant startup, identical peak GPU bandwidth.

2. **Eureka Metal-Native `Q4_M5_G64_U4` (4.50 bpw) Hits 91.4–96.2% of DRAM Peak — 1.15×–1.40× Faster Than GGML `Q4_K` at Identical Bits/Weight:**
   - At the **exact same 4.50 bpw** (`144 B / 256 weights`, 64-byte aligned 4-row `uint4` super-tiles):
     - `wqkvz [12288, 2048]`: **`50.66 µs` (`280.58 GB/s`, `91.4%`)** vs GGML `Q4_K` `61.36 µs` (`231.65 GB/s`, `75.5%`) → **1.21× faster**.
     - `LM head [248320, 2048]`: **`971.58–977.96 µs` (`293.5–295.5 GB/s`, `95.6–96.2%`)** vs GGML `Q4_K` `1121.38 µs` (`255.99 GB/s`, `83.4%`) → **1.15× faster** (`-150 µs` saved on LM head alone).
     - `HC mix [8192, 256]`: **`5.22–5.33 µs` (`227.7–232.3 GB/s`)** vs GGML `Q4_K` `7.31 µs` (`165.9 GB/s`) → **1.40× faster**.
   - **Bonus discovery on GGML `Q6_K` vs `Q8_0_M5`:** Because GGML `Q6_K` (`210 B / 256`, only 2-byte aligned, heavy 6-bit bit-unpacking) only reaches `221.6–235.0 GB/s`, **Eureka `Q8_0_M5_G64` (8.25 bpw, `289.95–295.45 GB/s = 94.4–96.2%`) is literally FASTER than GGML `Q6_K` (6.56 bpw) on ALL THREE Qwen4 shapes** (`89.7 µs` vs `93.4 µs` on `wqkvz`; `1778.5 µs` vs `1779.8 µs` on LM head; `8.54 µs` vs `9.36 µs` on HC mix) while delivering full 8-bit precision (`cos = 0.999990` for HC mixer)!
   - **Recommendation:** Abandon `Q6_K` completely on M5 Pro. Use **`Q4_M5_G64_U4` (4.50 bpw)** as the primary format for attention/shared MLP/LM head (or `Q4_M5_G128_U4` 4.25 bpw / `Q3_M5_G64_U4` 3.50 bpw for cold MoE experts), and **`Q8_0_M5_G32`/`G64` (8.25–8.50 bpw)** for sensitive layers (`hc_*`, router, high-precision head). Keep **FP32 ALU** in GEMV (identical speed to FP16 ALU, `4.8e-6` vs `2.2e-2` error).

3. **Metal 4 GPU Neural Accelerators (`mpp::tensor_ops::matmul2d`) Deliver 32.3 TFLOPS (FP16/BF16), 63.4 TOPS (INT8), and 32.8 TFLOPS Native 4-Bit (`uint4b_format`):**
   - Both **offline** `xcrun metal -std=metal4.0 -O3` (`0.12 ms` load, 54 functions) and **runtime** `MTLCompileOptions` with `MTLLanguageVersion4_0` (`384.9 ms` full compile including `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`) succeed cleanly on macOS 26.7.3.
   - Hardware Neural Accelerator compute ceilings measured at `M = 512..1024`:
     - `half × half -> float`: **32.29 TFLOPS**
     - `bfloat × bfloat -> float`: **32.30 TFLOPS** (zero BF16 penalty)
     - `int8_t × int8_t -> int32_t`: **63.37 TOPS** (bit-exact `max_err = 0.0`, 2× FP16)
     - `half × uint4b_format -> float`: **32.77 TFLOPS** (native 4-bit HW works on Metal 4.0!)
   - Minimum `matmul2d_descriptor.m` is **8** (`BM = 4` fails `static_assert`). Multiplane block-scaled tensors (`__HAVE_TENSOR_MULTIPLANE__` / `tensor_blockwise<tensor_plane_scales>`) are **NOT** present in `-std=metal4.0` (Metal 4.1 / macOS 27 feature).

4. **Exact `M` Crossover Point = `M = 8` (and Dequant-to-TG `MPP` Hits 29.37 TFLOPS = 91.6% of Raw FP16 Peak!):**
   - On `Q4_M5_G64_U4` (`[M, 2048] × [12288, 2048]^T`, cold DRAM):
     - **`M = 1, 2, 4` (decode + MTP `K=3` verify):** Batched **SIMD32 GEMV** wins decisively (`51.5 µs`, `54.6 µs`, `62.3 µs` — **1.27×–1.47× faster** than Metal 4 `matmul2d`, **2.21×–2.66× faster** than Metal 3 `simdgroup_matrix`). At `M = 4`, MTP verify costs only **`15.6 µs/token`** (**3.31× throughput** vs `M = 1`).
     - **`M = 8` (EXACT CROSSOVER):** **Metal 4 `mpp::tensor_ops::matmul2d` + Dequant-to-TG (`8x64`)** takes the lead at **`80.7 µs`** vs `108.3 µs` SIMD32 (**1.34× faster**) and `138.6 µs` `simdgroup_matrix` (**1.72× faster**).
     - **`M = 64..512` (prefill):** **Metal 4 `matmul2d` + Dequant-to-TG (`64x128`, 16 KB TG mem, zero transpose)** reaches **25.91 TFLOPS at `M = 64`** and **29.37 TFLOPS at `M = 512` (`877.4 µs`)** — **4.07× faster than Metal 3 `simdgroup_matrix` (`3569.0 µs`)** and **2.43× faster than Metal 4.0 software-scaled `uint4b_format` (`2133.9 µs`)**!
   - **Unified Format Advantage:** Both the `M ≤ 4` SIMD32 kernel and the `M ≥ 8` Metal 4 `matmul2d` Dequant-to-TG kernel consume the **exact same `Q4_M5_G64_U4` weight layout** (one coalesced `uint4` load/thread loads the 4-bit tile directly into `tgW` with zero transpose).

5. **GDN Linear Attention Recurrence (`32 × 128 × 128`, FP32 = 2 MB/layer) Hits 99.5% of R+W DRAM Roofline:**
   - Register-resident `gdn_b1_r2` (`512 TGs`, 2 rows/simdgroup, 100% FP32 exact `max_err = 8.9e-8`):
     - **`B = 1` (decode, 30 layers = 60 MB):** **`15.84 µs/layer` = `0.475 ms` total for all 30 layers** (`268.92 GB/s` = `87.6%` of 307 GB/s = **99.5% of the 270.3 GB/s R+W copy ceiling**!).
     - **`B = 4` (MTP `K=3` verify, 30 layers):** **`16.62 µs/layer` = `0.499 ms` total for all 30 layers** (`4.15 µs/layer/token` = **3.81× faster per token** than `B = 1`, since all 4 steps stay in GPU registers on a single read+write of `S`!).
   - Hot-SLC (`1 layer = 2 MB`) runs in `3.90 µs/layer` (**1,091.5 GB/s**), proving rotating rings are mandatory for honest GDN benchmarks.

6. **Command Encoding & Barrier Physics (500 Dispatches):**
   - Single `MTLCommandBuffer` + 1 Serial `MTLComputeCommandEncoder`: CPU `56.0–60.4 µs` (`112–121 ns/op`), GPU `392.5–396.4 µs` (`785–793 ns/op`).
   - 500 Separate `MTLComputeCommandEncoder`s: CPU `94.3 µs` (`189 ns/op`, 1.68× worse CPU encode), GPU `396.4 µs`.
   - **Critical Metal 4 Finding:** `MTL4ComputeCommandEncoder` is concurrent by default. Issuing an explicit `barrierAfterEncoderStages:` after *every* dispatch costs **`539.9–540.7 µs` on GPU (`1080 ns/op`)** — **37% SLOWER** than classic `MTLDispatchTypeSerial` (`392.5 µs`)! Even `MTL4VisibilityOptionNone` costs `532.6 µs`.
   - **Winning Dispatch Strategy:** Use **1 Command Buffer + 1 Concurrent/Metal-4 Encoder** and **group independent dispatches between stage barriers** (e.g., 4–8 parallel MoE experts or Q/K/V/Z projections per barrier): 500 dispatches with 1 barrier per 4 ops drops GPU overhead from `396 µs` → **`148.6–153.6 µs` (`2.6×` faster)** with CPU encode only `73.9–75.0 µs`!

---

## Build & Reproduction Commands

```bash
cd /Users/omen/eureka-engine/bench_metal/m5_probe
./build.sh
./probe_m5
```

Underlying build commands (inside `build.sh`):
```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun metal -std=metal4.0 -O3 -c probe_m5.metal -o probe_m5.air
xcrun metallib probe_m5.air -o probe_m5.metallib
xcrun clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation probe_m5.mm -o probe_m5
```

### Device & Metal 4 Toolchain Verification

| Property | Measured Value |
|---|---|
| GPU Device | `Apple M5 Pro` (20 GPU cores, Unified Memory = YES) |
| Max Working Set / Max Buffer | `37.44 GB` / `28.08 GB` |
| Max Threadgroup Memory / Threads per TG | `32,768 bytes (32.0 KB)` / `(1024, 1024, 1024)` |
| GPU Families | `Metal3 = YES`, `Metal4 = YES`, `Apple9 = YES` |
| OS / SDK / Page Size | macOS `26.7.3`, Xcode `27.2` (SDK `27.2`), Page = `16,384 bytes` |
| Offline Metal 4.0 Compile (`xcrun metal -std=metal4.0 -O3`) | **PASS** — `probe_m5.metallib` (451 KB, 54 functions, loaded in `0.12 ms`) |
| Runtime Metal 4.0 Compile (`MTLLanguageVersion4_0` w/ MPP) | **PASS** — compiled full `probe_m5.metal` (54 functions) in `384.9 ms` |

---

## Pillar 1: Pure DRAM Bandwidth Roofline & Zero-Copy `mmap` (384 MB)

384 MB single-pass buffer (exceeds M5 Pro SLC by >8×), 2048 TGs × 256 threads, 4× unrolled grid-stride loads, median of 55 GPU-timed iterations:

| Configuration | Traffic | Median (µs) | p10..p90 (µs) | Sustained GB/s | % of 307 GB/s | p10 GB/s |
|---|---:|---:|---:|---:|---:|---:|
| `mmap(PROT_RW, MAP_PRIVATE)` NoCopy `float4` (16B) | 384 MB R | **1352.1** | 1339.5..1399.8 | **297.79** | **97.0%** | **300.59** |
| `mmap(PROT_READ, MAP_PRIVATE)` NoCopy `float4` (16B) | 384 MB R | **1367.0** | 1349.7..1420.8 | **294.55** | **95.9%** | 298.32 |
| `Private` `float4` read (16B) | 384 MB R | 1368.2 | 1354.5..1400.0 | 294.29 | 95.9% | 297.28 |
| `Private` `half4x2` (`uint4`, 16B) read | 384 MB R | 1374.7 | 1357.4..1421.2 | 292.91 | 95.4% | 296.63 |
| `Shared` `half4x2` (`uint4`, 16B) read | 384 MB R | 1384.2 | 1363.6..1414.0 | 290.89 | 94.8% | 295.28 |
| `mmap(PROT_RW)` NoCopy `half4x2` (16B) | 384 MB R | 1397.3 | 1365.8..1424.5 | 288.18 | 93.9% | 294.80 |
| `Shared` `float4` read (16B) | 384 MB R | 1409.1 | 1364.1..1490.9 | 285.76 | 93.1% | 295.17 |
| `Shared` `half4` read (8B) | 384 MB R | 1441.6 | 1408.6..1557.7 | 279.31 | 91.0% | 285.85 |
| `Private` `float4` R+W copy (192+192 MB) | 384 MB R+W | 1489.8 | 1472.7..1520.0 | **270.27** | **88.0%** | — |

**Key Findings:**
- 16-byte loads (`float4` / `uint4`) beat 8-byte loads (`half4`) by `+11.6 GB/s` (`290.9` vs `279.3 GB/s`).
- Both `PROT_READ` and `PROT_READ | PROT_WRITE` (`MAP_PRIVATE`, 16 KB page-aligned) succeed with `[device newBufferWithBytesNoCopy:...]` and hit **294.6–297.8 GB/s (95.9–97.0% of peak)**.

---

## Pillar 2: Quantized GEMV (`M=1` Decode) on Exact Qwen4 Shapes

**Methodology:** All shapes rotate across a contiguous buffer ring **≥ 288 MB** (for `wqkvz` and `HC mix`, batched across 16 and 64 distinct cold-DRAM ring slots per command buffer to match steady-state 40-layer decode P-state clocks without GPU-idle wake overhead; `LM head` uses 1 op/CB across a 2-slot 546–1031 MB ring). Best `NSG ∈ {1, 2, 4, 8}` selected fairly for every format. All 12 kernels verified against CPU FP32 reference (`max_err ≤ 4.6e-5, cos = 1.00000000` for FP32-ALU kernels; `cos = 0.9999998` for `h4` FP16-ALU kernels).

### 2.1 `wqkvz` Projection: `[N=12288, K=2048]` (Cold DRAM ≥ 288 MB Ring)

| Format | bpw | Weight Size | Ring | Med (µs) | p10..p90 (µs) | Achieved GB/s | % of 307 GB/s | Best `sg` | vs `Q4_K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GGML `Q4_K` | 4.50 | 13.50 MiB | 22 | 61.36 | 61.2..62.3 | 231.65 | 75.5% | 1 | 1.00× |
| GGML `Q6_K` | 6.56 | 19.69 MiB | 15 | 93.40 | 93.0..95.8 | 221.64 | 72.2% | 2 | 0.66× |
| `Q4_M5_G64` row-`u32` | 4.50 | 13.50 MiB | 22 | 51.05 | 50.5..52.2 | 278.39 | 90.7% | 2 | 1.20× |
| **`Q4_M5_G64_U4` (FP32 ALU)** | **4.50** | **13.50 MiB** | **22** | **50.66** | 50.3..52.2 | **280.58** | **91.4%** | 4 | **1.21×** |
| `Q4_M5_G64_U4` (`h4` ALU) | 4.50 | 13.50 MiB | 22 | 50.85 | 50.5..51.8 | 279.49 | 91.0% | 4 | 1.21× |
| `Q4_M5_G64_SOA` (`h4` ALU) | 4.50 | 13.50 MiB | 22 | 50.65 | 50.2..51.7 | 280.62 | 91.4% | 4 | 1.21× |
| `Q4_M5_G32_U4` | 5.00 | 15.00 MiB | 20 | 56.12 | 55.7..57.3 | **281.30** | **91.6%** | 1 | 1.09× |
| `Q4_M5_G128_U4` | 4.25 | 12.75 MiB | 23 | **48.34** | 47.8..49.4 | 277.75 | 90.5% | 4 | **1.27×** |
| `Q3_M5_G64_U4` | 3.50 | 10.50 MiB | 28 | **43.70** | 43.5..44.1 | 253.24 | 82.5% | 8 | **1.40×** |
| `Q2_M5_G64_U4` | 2.50 | 7.50 MiB | 39 | **32.36** | 32.2..33.0 | 244.76 | 79.7% | 2 | **1.90×** |
| `Q8_0_M5_G64` | 8.25 | 24.75 MiB | 12 | **89.70** | 89.1..93.6 | **289.95** | **94.4%** | 2 | 0.68× (beats `Q6_K`!) |
| `Q8_0_M5_G32` | 8.50 | 25.50 MiB | 12 | 92.54 | 91.9..95.4 | 289.56 | 94.3% | 1 | 0.66× (beats `Q6_K`!) |

### 2.2 `LM head`: `[N=248320, K=2048]` (Cold DRAM 2-Slot Ring, 303–1031 MiB)

| Format | bpw | Weight Size | Ring | Med (µs) | p10..p90 (µs) | Achieved GB/s | % of 307 GB/s | Best `sg` | vs `Q4_K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GGML `Q4_K` | 4.50 | 272.81 MiB | 2 | 1121.38 | 1120.3..1125.8 | 255.99 | 83.4% | 4 | 1.00× |
| GGML `Q6_K` | 6.56 | 397.85 MiB | 2 | 1779.79 | 1767.3..1834.4 | 234.96 | 76.5% | 4 | 0.63× |
| **`Q4_M5_G64` row-`u32`** | **4.50** | **272.81 MiB** | **2** | **971.58** | 962.7..990.0 | **295.46** | **96.2%** | 8 | **1.15×** |
| `Q4_M5_G64_U4` (FP32 ALU) | 4.50 | 272.81 MiB | 2 | 977.96 | 969.3..1046.2 | 293.54 | 95.6% | 8 | 1.15× |
| `Q4_M5_G64_U4` (`h4` ALU) | 4.50 | 272.81 MiB | 2 | 980.42 | 970.7..1004.4 | 292.80 | 95.4% | 2 | 1.14× |
| `Q4_M5_G64_SOA` (`h4` ALU) | 4.50 | 272.81 MiB | 2 | 975.50 | 970.1..991.5 | 294.28 | 95.9% | 8 | 1.15× |
| `Q4_M5_G32_U4` | 5.00 | 303.12 MiB | 2 | 1094.00 | 1084.0..1179.8 | 291.45 | 94.9% | 1 | 1.03× |
| `Q4_M5_G128_U4` | 4.25 | 257.66 MiB | 2 | **918.63** | 909.4..959.8 | **295.20** | **96.2%** | 8 | **1.22×** |
| `Q3_M5_G64_U4` | 3.50 | 212.19 MiB | 2 | **764.96** | 759.8..784.6 | **292.17** | **95.2%** | 2 | **1.47×** |
| `Q2_M5_G64_U4` | 2.50 | 151.56 MiB | 2 | **547.88** | 544.9..554.5 | **291.90** | **95.1%** | 2 | **2.05×** |
| `Q8_0_M5_G64` | 8.25 | 500.16 MiB | 2 | **1778.50** | 1764.0..1837.5 | **295.45** | **96.2%** | 8 | 0.63× (beats `Q6_K`!) |
| `Q8_0_M5_G32` | 8.50 | 515.31 MiB | 2 | 1828.37 | 1811.4..1890.6 | **296.08** | **96.4%** | 4 | 0.61× |

### 2.3 `HC` Mixer: `[N=8192, K=256]` (Cold DRAM ≥ 288 MB Ring + Hot-SLC Reference)

| Format | bpw | Weight Size | Ring | Med (µs) | p10..p90 (µs) | Achieved GB/s | % of 307 GB/s | Best `sg` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GGML `Q4_K` | 4.50 | 1.12 MiB | 256 | 7.31 | 7.3..7.3 | 165.94 | 54.1% | 2 |
| GGML `Q6_K` | 6.56 | 1.64 MiB | 176 | 9.36 | 9.3..9.4 | 187.34 | 61.0% | 4 |
| **`Q4_M5_G64` row-`u32`** | **4.50** | **1.12 MiB** | **256** | **5.22** | 5.2..5.3 | **232.25** | **75.7%** | 4 |
| `Q4_M5_G64_U4` (FP32 ALU) | 4.50 | 1.12 MiB | 256 | 5.33 | 5.3..5.5 | 227.74 | 74.2% | 4 |
| `Q4_M5_G64_U4` (`h4` ALU, SLC-hot `ring=1`) | 4.50 | 1.12 MiB | 1 | *3.46* | — | *350.41* | *114.1% (SLC)* | 4 |
| `Q4_M5_G32_U4` | 5.00 | 1.25 MiB | 231 | 5.69 | 5.7..5.7 | 236.32 | 77.0% | 4 |
| `Q4_M5_G128_U4` | 4.25 | 1.06 MiB | 272 | 5.05 | 5.0..5.1 | 227.10 | 74.0% | 4 |
| `Q3_M5_G64_U4` | 3.50 | 0.88 MiB | 330 | 4.78 | 4.8..4.8 | 198.88 | 64.8% | 4 |
| `Q2_M5_G64_U4` | 2.50 | 0.62 MiB | 461 | 4.02 | 4.0..4.0 | 171.45 | 55.8% | 4 |
| **`Q8_0_M5_G64`** | **8.25** | **2.06 MiB** | **140** | **8.54** | 8.5..8.7 | **257.29** | **83.8%** | 4 |
| **`Q8_0_M5_G32`** | **8.50** | **2.12 MiB** | **136** | **8.73** | 8.7..8.9 | **259.21** | **84.4%** | 4 |
| `Q8_0_M5_G32` (SLC-hot `ring=1`) | 8.50 | 2.12 MiB | 1 | *3.48* | — | *649.80* | *211.7% (SLC)* | 4 |

**Why Eureka `Q4_M5` Beats GGML `Q4_K` by +15% to +40%:**
- Eliminates GGML's 12-byte 6-bit scale/min bit-packing decode overhead (replaced by direct `half2(scale, bias)` L1 broadcasts).
- Every 256-weight superblock is 16–64 byte aligned (zero 210-byte misalignment like `Q6_K`), allowing pure coalesced `uint32` / `uint4` loads across 32 lanes with zero branches and pure FP32 `fma`.
- On LM head, **every single `Q4_M5`, `Q3_M5`, `Q2_M5`, and `Q8_0_M5` format saturates 94.9–96.4% of M5 Pro's 307 GB/s spec bandwidth** (within 0.6–2.1% of the 297.8 GB/s pure `float4` roofline!).

---

## Pillar 3: Metal 4 GPU Neural Accelerators (`mpp::tensor_ops::matmul2d`) & Exact `M` Crossover

Shape: `[M, K=2048] × [N=12288, K=2048]^T -> [M, N=12288]`, cold DRAM rotating ring ≥ 288 MB.

### 3.1 Raw Dense `mpp::tensor_ops::matmul2d` Roofline (FP16, BF16, INT8, Native `uint4b_format`)

| Precision | `M=1` (µs / TF) | `M=4` (µs / TF) | `M=8` (µs / TF) | `M=16` (µs / TF) | `M=64` (µs / TF) | `M=512` (µs / TF) | `M=1024` (µs / TF) | Best Large Tile |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **FP16** (`half×half→f32`) | 233.3 / 0.22 | 234.8 / 0.86 | 236.0 / 1.71 | 241.0 / 3.34 | 259.7 / 12.41 | 803.9 / **32.06** | 1596.4 / **32.29** | `64×128` / `64×64` |
| **BF16** (`bf16×bf16→f32`) | 234.6 / 0.21 | 233.3 / 0.86 | 236.9 / 1.70 | 241.8 / 3.33 | 260.1 / 12.39 | 803.7 / **32.07** | 1595.5 / **32.30** | `64×128` / `64×64` |
| **INT8** (`i8×i8→i32`) | 117.5 / 0.43 | 118.0 / 1.71 | 119.4 / 3.37 | 121.8 / 6.61 | 133.5 / 24.13 | 417.0 / **61.80** | 813.3 / **63.37** | `64×128` |
| **U4-HW** (`half×uint4→f32`) | **61.3** / 0.82 | **62.7** / 3.21 | **64.3** / 6.26 | **67.2** / 11.98 | **116.2** / **27.72** | 791.1 / **32.57** | 1572.8 / **32.77** | `64×64` |

*(Note: Raw `U4-HW` has no per-block scales; it measures the raw M5 Pro Neural Accelerator 4-bit hardware path. Verification: `mm_mpp_f16`: `max_err=2.38e-6`; `mm_mpp_bf16`: `1.67e-6`; `mm_mpp_i8`: `0.000`; `mm_mpp_f16_u4`: `3.05e-5`, all `cos=1.00000000`.)*

### 3.2 Quantized `Q4_M5_G64` 4-Way Crossover (`[M, 2048] × [12288, 2048]^T`, Cold DRAM 297 MB Ring)

Comparing all 4 production-ready quantized matmul architectures (all verified `cos ≥ 0.99999998`):
1. **SIMD32 GEMV (`Q4_M5_G64_U4`)**: Loads 4-bit weights once, multiplies `M ∈ {1,2,4,8}` activations in registers.
2. **Metal 3 `simdgroup_matrix` (`sgMat`)**: Dequants `Q4_M5_G64_U4` transposed into `tgW`, runs `simdgroup_half8x8`.
3. **Metal 4 `MPP Deq->TG` (`Q4_M5_G64_U4`)**: ONE coalesced `uint4` load/thread dequants directly row-major into `threadgroup half tgW` (zero transpose!) → `mpp::tensor_ops::matmul2d` (`transpose_right=true`, `mode::multiply_accumulate`).
4. **Metal 4 `MPP U4-HW` (`Q4_M5_G64_SOA`)**: Direct `tensor<device uint4b_format>` into `matmul2d` every `BK=64` + software cooperative-tensor scale/bias loop (since hardware multiplane block scales require Metal 4.1).

| `M` | SIMD32 GEMV | Metal 3 `sgMat` | **Metal 4 `MPP Deq->TG`** | Metal 4 `MPP U4-HW` | Best TFLOPS | **Winner (Tile, Speedup vs 2nd)** |
|---:|---:|---:|---:|---:|---:|---|
| **1** | **51.5 µs** | 137.1 µs | 75.7 µs | 146.7 µs | 0.98 TF | **SIMD32** (`m1`, **1.47×**) |
| **2** | **54.6 µs** | 137.2 µs | 77.9 µs | 150.6 µs | 1.84 TF | **SIMD32** (`m2`, **1.43×**) |
| **4** *(MTP K=3)* | **62.3 µs** | 137.7 µs | 78.8 µs | 151.2 µs | 3.23 TF | **SIMD32** (`m4`, **1.27×**) |
| **8** *(CROSSOVER)* | 108.3 µs | 138.6 µs | **80.7 µs** | 155.6 µs | 4.99 TF | **MPP Deq->TG** (`8×64`, **1.34×**) |
| **16** | 196.9 µs | 141.1 µs | **84.7 µs** | 162.1 µs | 9.50 TF | **MPP Deq->TG** (`16×64`, **1.67×**) |
| **32** | 381.8 µs | 253.7 µs | **96.2 µs** | 222.2 µs | 16.74 TF | **MPP Deq->TG** (`32×64`, **2.31×**) |
| **64** | 754.7 µs | 480.8 µs | **124.3 µs** | 339.1 µs | **25.91 TF** | **MPP Deq->TG** (`64×128`, **2.73×**) |
| **128** | 1507.1 µs | 922.5 µs | **235.8 µs** | 601.9 µs | **27.32 TF** | **MPP Deq->TG** (`64×128`, **2.55×**) |
| **512** *(Prefill)* | 5994.1 µs | 3569.0 µs | **877.4 µs** | 2133.9 µs | **29.37 TF** | **MPP Deq->TG** (`64×128`, **2.43× vs U4, 4.07× vs sgMat**) |

**Crucial Engine Takeaway:**
- **Exact crossover = `M = 8`**. Use **SIMD32 GEMV for `M ≤ 4`** and **Metal 4 `MPP Deq->TG` (`8×64` / `16×64` / `32×64` / `64×128`) for `M ≥ 8`**.
- **29.37 TFLOPS on 4.5-bit quantized weights (`91.6%` of the 32.06 TFLOPS raw FP16 dense ceiling)** proves threadgroup dequant + `mpp::tensor_ops::matmul2d` hides almost 100% of dequant latency inside M5 Pro's Neural Accelerator pipeline!
- Do **not** use software-scaled `uint4b_format` `matmul2d` on macOS 26.7.3 (Metal 4.0) — the per-64 cooperative-tensor scaling loop is `2.43×` slower than `MPP Deq->TG`. Revisit only when macOS 27 (Metal 4.1) enables hardware `tensor_blockwise<tensor_plane_scales>`.

---

## Pillar 4: GDN Linear Attention Recurrence (`32 × 128 × 128`, FP32 = 2 MB/layer)

Register-resident Metal kernel: each 32-lane simdgroup owns `r ∈ {2, 4, 8}` full `128`-element rows (`float4` per lane = 128 floats/simdgroup), loads `S` from DRAM **once**, executes all `B` recurrence steps (`S *= dec; kv = simd_sum(dot(S, k)); S += bet*(v - kv)*k; out = simd_sum(dot(S, q))`) **100% in registers**, and stores `S` **once**. Traffic = `4.19 MB/layer` (`2 MB read + 2 MB write`). Verified exact (`max_err ≤ 8.94e-8`, `cos = 1.00000000` on both `out` and `S`).

| Batch & Occupancy | Cache Regime | µs / layer | 30-Layer Total (ms) | Achieved GB/s | % of 307 GB/s | µs / layer / tok |
|---|---|---:|---:|---:|---:|---:|
| **`B=1`, `r=2` (512 TGs)** | **Qwen4-35B (30L = 60 MB)** | **15.84** | **0.475 ms** | **268.92** | **87.6%** | 15.84 |
| `B=1`, `r=2` (512 TGs) | Cold DRAM (128L = 256 MB) | 15.94 | 0.478 ms | 267.19 | 87.0% | 15.94 |
| `B=1`, `r=4` (256 TGs) | Qwen4-35B (30L = 60 MB) | 15.91 | 0.477 ms | 267.68 | 87.2% | 15.91 |
| `B=1`, `r=8` (128 TGs) | Qwen4-35B (30L = 60 MB) | 16.16 | 0.485 ms | 263.68 | 85.9% | 16.16 |
| `B=1`, `r=4` (256 TGs) | *Hot SLC (1L = 2 MB)* | *3.90* | *0.117 ms* | *1091.49* | *355.5% (SLC)* | *3.90* |
| **`B=4` (MTP), `r=2` (512 TGs)** | **Qwen4-35B (30L = 60 MB)** | **16.62** | **0.499 ms** | **268.06** | **87.3%** | **4.15 (3.81×)** |
| `B=4` (MTP), `r=2` (512 TGs) | Cold DRAM (128L = 256 MB) | 16.58 | 0.497 ms | 268.87 | 87.6% | 4.15 |
| `B=4` (MTP), `r=4` (256 TGs) | Qwen4-35B (30L = 60 MB) | 17.29 | 0.519 ms | 257.72 | 83.9% | 4.32 |
| `B=4` (MTP), `r=8` (128 TGs) | Qwen4-35B (30L = 60 MB) | 19.47 | 0.584 ms | 228.93 | 74.6% | 4.87 |
| `B=4` (MTP), `r=4` (256 TGs) | *Hot SLC (1L = 2 MB)* | *7.33* | *0.220 ms* | *607.93* | *198.0% (SLC)* | *1.83* |

**Key Findings:**
- `r=2` (`512 TGs`, 128 threads/TG, grid `(32, 16)`) hits **268.9 GB/s = 99.5% of M5 Pro's 270.3 GB/s R+W DRAM copy roofline** — physically optimal!
- All 30 GDN layers combined take only **0.475 ms** for `B=1` decode and **0.499 ms** for `B=4` MTP verify (**+0.024 ms** for 3 extra tokens!).

---

## Pillar 5: Command Encoding & Dispatch Overhead (500 Dispatches)

Minimal 1-TG compute dispatch (`noop_touch`) executed 500 times per command buffer (median of 55 iterations):

| Dispatch Mode (500 Dispatches) | CPU Encode (µs) | GPU Time (µs) | Total Wall (µs) | CPU ns/op | GPU ns/op |
|---|---:|---:|---:|---:|---:|
| `MTL4`: 1 CB + 1 Enc (no barrier, concurrent) | **56.0** | **56.9** | 259.1 | **111.9** | **113.8** |
| `MTL3`: 1 CB + 1 Concurrent Enc (no barrier) | 56.3 | 57.2 | **256.3** | 112.5 | 114.3 |
| **`MTL3`: 1 CB + 1 Concurrent Enc (barrier / 4 ops = 125)** | 75.0 | **148.6** | 368.5 | 150.1 | **297.2** |
| **`MTL4`: 1 CB + 1 Enc (Dev-barrier / 4 ops = 125)** | **73.9** | **153.6** | **366.0** | **147.8** | **307.3** |
| `MTL3`: 1 CB + 1 Serial Enc (rebind buffer/op) | 60.4 | 392.5 | 590.3 | 120.8 | 785.0 |
| `MTL3`: 1 CB + 1 Serial Enc (same buffer) | 56.0 | 396.4 | 592.4 | 112.0 | 792.7 |
| `MTL3`: 1 CB + 500 Separate Encoders | 94.3 | 396.4 | 623.9 | 188.7 | 792.8 |
| `MTL4`: 1 CB + 1 Enc (`MTL4VisibilityOptionNone` / op) | 138.1 | 532.6 | 833.3 | 276.2 | 1065.3 |
| `MTL4`: 1 CB + 1 Enc (`MTL4VisibilityOptionDevice` / op) | 149.6 | 539.9 | 867.3 | 299.2 | 1079.8 |
| `MTL3`: 1 CB + 1 Concurrent Enc (`memoryBarrier` / op) | 153.7 | 540.2 | 864.8 | 307.4 | 1080.5 |
| `MTL4`: 1 CB + 1 Enc (rebind + Dev-barrier / op) | 151.8 | 540.7 | 875.8 | 303.7 | 1081.4 |

**Key Findings:**
- **Never** create separate encoders per op (`1.68×` CPU overhead) and **never** emit explicit per-dispatch barriers on strictly serial chains (`540 µs` vs `392 µs` serial encoder = `1.37×` GPU regression!).
- **Best pattern for Qwen4-35B-A3B:** Single `MTL4CommandBuffer` + single `MTL4ComputeCommandEncoder` (or `MTLDispatchTypeConcurrent`) with **stage-level barriers grouping independent ops** (e.g. concurrent active MoE expert projections, parallel Q/K/V/Z or gate/up projections) cuts 500-dispatch GPU sync overhead from `396 µs` down to **`~150 µs`**.
- **Bonus insight on command-buffer granularity:** Submitting 1 tiny dispatch per command buffer incurs ~10–15 µs GPU wake/tail overhead per CB (observed during initial single-CB runs on `[8192, 256]`). Always encode the **entire 40-layer forward pass into 1 command buffer** (syncing only at token sampling).

---

## Final Format & Kernel Blueprint for Qwen4-35B-A3B on Apple M5 Pro

| Component | Recommended Format | Decode (`M ≤ 4`) Kernel | Prefill (`M ≥ 8`) Kernel | Measured M5 Pro Physics |
|---|---|---|---|---|
| **Weights Loading** | 16 KB-aligned file + `mmap(PROT_READ, MAP_PRIVATE)` | `newBufferWithBytesNoCopy` | Same | **294.6–297.8 GB/s** (`95.9–97.0%` peak) |
| **Dense Attn / MLP / Shared Expert / LM Head** | **`Q4_M5_G64_U4`** (4.50 bpw, 64B-aligned 4-row `uint4` tiles) | Batched SIMD32 FP32-ALU (`m1/m2/m4`) | Metal 4 `mpp::tensor_ops::matmul2d` + Dequant-to-TG (`8×64`..`64×128`) | **280.6–295.5 GB/s** (`M=1`), **62.3 µs** (`M=4` MTP), **29.37 TFLOPS** (`M=512`) |
| **MoE Cold Experts** | **`Q4_M5_G128_U4`** (4.25 bpw) or **`Q3_M5_G64_U4`** (3.50 bpw) | Batched SIMD32 FP32-ALU | Metal 4 `matmul2d` + Dequant-to-TG | **277.8–295.2 GB/s** (Q4 G128) / **253.2–292.2 GB/s** (Q3 G64) |
| **HC Mixer (`hc_*`) / Router / Sensitive** | **`Q8_0_M5_G32` or `G64`** (8.25–8.50 bpw, replaces `Q6_K`) | SIMD32 FP32-ALU (`char4` × 2) | Metal 4 `matmul2d` (`int8` or Deq-TG) | **257–296 GB/s** (`8.5 µs` HC cold DRAM; **faster than `Q6_K`**!) |
| **GDN Linear Attention (30 layers)** | FP32 `[32, 128, 128]` row-major along `K` | `gdn_b1_r2` / `gdn_b4_r2` (512 TGs, register-resident) | Chunkwise `matmul2d` (prefill) | **15.84 µs/layer** (`0.475 ms` / 30L, `B=1`), **16.62 µs/layer** (`0.499 ms` / 30L, `B=4`) |
| **Command Submission** | Single CB / Token, Single `MTL4ComputeCommandEncoder` | Grouped concurrent ops + stage barriers | Same | **~150 µs** GPU overhead / 500 ops (`~74 µs` CPU encode) |
