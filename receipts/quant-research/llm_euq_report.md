# Eureka v2 Novel LLM Repacking & Requantization Research Report (`llm_euq_report.md`)

**Lane:** `@quant-llm-research` (`swarm/quant-llm-research`, base `10780e3`)
**Hardware:** 1× NVIDIA GeForce RTX 3090 (`GA102`, `sm_86`, 82 SMs, 24,576 MiB GDDR6X @ `936.2 GB/s` spec peak; dual-locked `/tmp/bend-bench.lock` + `/tmp/llb-gpu-bench.lock`, all GPU runs `60–68°C <= 78°C`)
**Governance:** `TOLERANCE-DOCTRINE.md` · `verdict-gates-v2.md` · `AGENTS.md`
**Code Artifacts:** `quant/euq_llm.h`, `quant/euq_llm.c`, `quant/euq_llm.cuh` (aligned 1:1 with `quant/euq_cartridge.h` `.eukc` v1 @ `588811a`)
**Real Weight Sources:**
- `/var/tmp/eureka-swarm-build/roof/qa/models/Inkling-2-Mini-SQ-20.strata` (`19.347 GB`: pure BF16 trunk + BF16 unembed + MX8 L20–L23 & SF4 L00–L19 experts) and `Inkling-2-Mini-SQ-10.strata` (`10.472 GB`)
- `/home/omen/hf-models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf` (`36.008 GB`: BF16 Hyper-Connections + Q6_K high-kurtosis `attn_qkv_gate`/`ffn_down_exps`/`output.weight`) & `UD-IQ4_XS` (`20.516 GB`)

**Raw Receipts Archive (`/var/tmp/eureka-swarm-build/quant-research/llm/`):**
- Paired RTX 3090 kernel benchmarks & 16-kernel selfcheck: `gpu_bench_v2.log` (`test_euq_llm_gpu.cu`)
- Real-weight quality, outlier-activation, 201K/248K vocab logit KL & 3× loop-core sweep: `real_weights_quality.log` (`bench_euq_real_weights.c`)
- 6-arch `ptxas -v`: `gates/ptxas_sm_{75,80,86,89,90,120}.log`
- Dynamic memory/init/leak & static gates: `gates/{memcheck,initcheck,asan_ubsan,valgrind,cppcheck,semgrep,make_verify}.log`

---

## 1. Novel Repacking & Requantization Schemes Invented & Implemented

All schemes share **deterministic Rademacher Block-FWHT (`B ∈ {64, 128}`, seed `0x51A7F00Du`)** — crucially unlocking Hadamard rotation for **non-power-of-two LLM dimensions** (`K = 2304, 1152, 3072` in Inkling 2 Mini as well as `K = 512, 2048, 4096, 8192` in Qwen4-35B-A3B, whereas prior full-K Hadamard `EM4C_Q4_HROW` required `(K & (K-1)) == 0`) — and **256B-aligned multi-plane `.eukc` v1 storage** (`plane 0 = payload_lo`, `plane 1 = fp16 scales`, `plane 2 = payload_hi` for sub-4-bit).

1. **`EUQ-H4` (`EUQ_FMT_H4_SWIZZLE`, `4.25 bpw` @ `G=64` / `4.125 bpw` @ `G=128`)**:
   - Offline Block-FWHT-64/128 + MSE-clipped symmetric INT4 `q ∈ [-8..+7]` (stored biased `u = q + 8 ∈ [0..15]`, zero-point absorbed via precomputed `EuqBlockQ8_1.s` with zero extra bias plane).
   - **DP4A-Direct Byte-Lane Pre-Packing**: Packs `u[0..3]` in low nibbles and `u[4..7]` in high nibbles of each `uint32_t`, eliminating **100% of `__byte_perm` bit-transpose instructions** on `sm_86` (`pk & 0x0f0f0f0fu` and `(pk >> 4) & 0x0f0f0f0fu` feed `dp4a.s32.s32` and `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` directly!).
   - **Gate+Up Pair-Interleaved 128B Stripe (`EUQ_TFLAG_PAIR_GATE_UP`)**: Interleaves 128B Gate + 128B Up stripes per output feature `j` + coalesced `half2(s_g, s_u)` scales -> 16 lanes issue a **single contiguous 256B (`2 × 128B` L2 sector) streaming `LDG.E.EF.128` burst** + 1 cross-half shuffle for fused SiTU/SwiGLU!
   - **Coalesced `m16n8k32.s8` IMMA `M=8` Verify Kernel (`euq_h4_imma_verify_kernel`)**: Stages 4-block K-tiles via coalesced 64B `LDG.E.EF.128` into 5.9 KB smem, reading weights ONCE across 8 DSpark/MTP draft tokens.

2. **`EUQ-NF4-PRMT` (`EUQ_FMT_NF4_PRMT`, `4.25 bpw` @ `G=64`)**:
   - Exploits the mathematical synergy that **Block-FWHT-64/128 Gaussianizes heavy-tailed weights** (crushing Qwen4 `blk.0.attn_qkv_gate` kurtosis `133.80 -> 5.24` and `hc_attn_down` `55.87 -> 6.95`; Inkling `unembed` `5.48 -> 3.05`), making **Max-Lloyd Optimal Gaussian 16-level (`LM4`)** and **QLoRA `NF4`** information-theoretically optimal!
   - **Zero-LDS 4-Register `PRMT` Decoder (`7` single-cycle PTX ops / 4 weights, `0 B` SMEM, `0` bank conflicts)**: Compiles all 16 signed `int8_t` levels into 4 compile-time `uint32_t` registers (`__byte_perm` + `lop3.b32`), supporting 4 codebooks (`EUQ_CB_NF4`, `EUQ_CB_LM4`, `EUQ_CB_FP4_E2M1`, `EUQ_CB_E3M0`) + Pair-Interleaved Gate/Up SiTU/SwiGLU.

3. **`EUQ-Q3H` (`EUQ_FMT_Q3H`, `3.25 bpw` @ `G=64` / `3.125 bpw` @ `G=128`) & `EUQ-Q2.5H` (`EUQ_FMT_Q25H`, `2.75 bpw` @ `G=64` / `2.625 bpw` @ `G=128`)**:
   - **`EUQ-Q3H`**: Block-FWHT-64/128 + 8-level Max-Lloyd Gaussian `LM3` (`{-127, -79, -45, -14, 14, 45, 79, 127}`) in a **100% 16B/8B-aligned 3-plane layout** (`q2` `uint4` + `sc` `fp16` + `q1` `uint2`, eliminating `.strata S3_K`'s misaligned 102B superblocks!). Pre-packed bit-lanes assemble a 4-nibble `PRMT` selector in 2 ops and decode 4 non-linear 3-bit weights in **1 SINGLE `PRMT` instruction**!
   - **`EUQ-Q2.5H`**: Block-FWHT-64/128 + **Pair-Shared Dual-Zone Gaussian Codebook** (`inner4 = {-73,-18,+18,+73}`, `outer4 = {-127,-38,+38,+127}`) where every adjacent weight pair shares a 1-bit zone selector (`m ∈ {0, 1}`, 32 bits / 64 weights = `0.50 bpw`). Expanded via `((qm >> q) & 0x0101u) * 0x44u` into the exact same **1-instruction `PRMT`** (`__byte_perm(Q25_IN, Q25_OUT, sel)`)!

4. **`EUQ-LoopMix` (Depth-Aware & Sensitivity-Weighted Mixed Precision)**:
   - Empirically calibrated from Inkling 2 Mini's 3× looped core `[6..17]` (36/48 visits = **75% of all token traffic**, measured **`6.1×–6.6×` higher downstream KL sensitivity** than outer layers!) and Qwen4's early/late boundary layers (`L0..3, L36..39`) + Hyper-Connections.

---

## 2. Real-Weight Quality & Activation-Outlier Gates (`real_weights_quality.log`)

Measured via `bench_euq_real_weights` (exact `quant/euq_llm.c` CPU oracles vs real FP32/BF16/MX8/Q6_K weights, `M=16` Gaussian activations `GaussY` and `1%` channels × `25×` spike activations `OutlrY` with `Q8_1` activation quantization):

### 2.1 High-Kurtosis Real `Qwen4-35B-A3B` Tensors (`blk.0.attn_qkv_gate` Q6_K `kurt=133.8` & `blk.0.hc_attn_down_inject` BF16 `kurt=55.9`)

| Scheme | bpw | `qkv_gate` Wt SQNR | `qkv_gate` Wt Cos | `qkv_gate` OutlrY dB | `hc_attn_dn` Wt SQNR | `hc_attn_dn` Wt MaxR | `hc_attn_dn` OutlrY dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASE: `.strata SF4` (no-H) | 4.500 | 20.71 dB | 0.99575 | 21.31 dB | 20.74 dB | 1.50× | 21.41 dB |
| BASE: `GGUF IQ4_XS` (no-H) | 4.250 | 19.94 dB | 0.99495 | 20.45 dB | 19.84 dB | 3.99× | 19.46 dB |
| BASE: `.strata S3_K` (no-H) | 3.188 | 9.75 dB | 0.95174 | 10.90 dB | 8.58 dB | 5.98× | 9.27 dB |
| BASE: `.strata S2_K` (no-H) | 2.188 | 1.53 dB | 0.80420 | 2.77 dB | 0.41 dB | 13.97× | 1.12 dB |
| ABL: `U4 G64` (NO-FWHT) | 4.250 | 17.76 dB | 0.99160 | 18.15 dB | 17.62 dB | 3.15× | 17.65 dB |
| **`EUQ-H4` (G64, FWHT-64)** | **4.250** | **20.62 dB** | **0.99565** | **21.48 dB** | **20.71 dB** | **1.24×** | **21.27 dB** |
| **`EUQ-H4` (G128, FWHT-128)** | **4.125** | **20.06 dB** | **0.99506** | **20.93 dB** | **20.13 dB** | **1.32×** | **20.55 dB** |
| **`EUQ-NF4-PRMT [NF4]`** | **4.250** | **21.37 dB** | **0.99634** | **22.37 dB** | **21.38 dB** | **1.19×** | **22.00 dB** |
| **`EUQ-NF4-PRMT [LM4]`** | **4.250** | **21.63 dB** | **0.99656** | **22.61 dB** | **21.66 dB** | **1.11×** | **21.93 dB** |
| `EUQ-NF4-PRMT [E2M1]` | 4.250 | 20.25 dB | 0.99527 | 21.04 dB | 20.29 dB | 1.35× | 20.72 dB |
| `EUQ-NF4-PRMT [E3M0]` (DROP) | 4.250 | 15.25 dB | 0.98495 | 16.20 dB | 15.29 dB | 4.08× | 15.81 dB |
| **`EUQ-Q3H [LM3]` (G64)** | **3.250** | **15.40 dB** | **0.98547** | **16.42 dB** | **15.47 dB** | **2.27×** | **15.98 dB** |
| **`EUQ-Q2.5H [DUAL25]` (G64)** | **2.750** | **12.59 dB** | **0.97210** | **13.53 dB** | **12.68 dB** | **2.59×** | **13.39 dB** |

> **Key Finding:** On heavy-tailed real Qwen4 layers, Block-FWHT-64 alone adds **`+2.86 to +3.09 dB`** (`EUQ-H4` vs `NO-FWHT`), and pairing FWHT-64 with 0-LDS Max-Lloyd **`LM4`** reaches **`21.66 dB`** (`+4.04 dB` over `NO-FWHT`, `+1.82 dB` over `GGUF IQ4_XS`, `+0.92 dB` over `.strata SF4` at lower bpw!). At 3-bit, **`EUQ-Q3H` beats `.strata S3_K` by `+5.65 to +6.89 dB`**; at 2.5-bit, **`EUQ-Q2.5H` beats `.strata S2_K` by `+11.06 to +12.27 dB`**!

### 2.2 Real `Inkling-2-Mini-SQ-20.strata` Trunk (BF16) & Experts (MX8) Summary

| Scheme | bpw | `L00.wq_du` BF16 SQNR / OutlrY | `L10.wo_ud` BF16 SQNR / OutlrY | `unembed` BF16 SQNR / OutlrY | `L20.exp0.gu` MX8 SQNR / RMS% | `L20.exp0.dn` MX8 SQNR / RMS% |
|---|---:|---:|---:|---:|---:|---:|
| BASE: `.strata SF4` (no-H) | 4.500 | 20.45 / 20.35 dB | 20.47 / 19.97 dB | 20.46 / 20.04 dB | 20.40 dB / 9.55% | 20.39 dB / 9.56% |
| BASE: `GGUF IQ4_XS` (no-H) | 4.250 | 21.22 / 21.12 dB | 21.11 / 20.76 dB | 20.92 / 20.81 dB | 21.24 dB / 8.67% | 21.19 dB / 8.72% |
| BASE: `.strata S3_K` (no-H) | 3.188 | 13.22 / 13.22 dB | 12.96 / 12.76 dB | 12.24 / 11.50 dB | 13.31 dB / 21.59% | 13.74 dB / 20.55% |
| BASE: `.strata S2_K` (no-H) | 2.188 | 5.79 / 5.94 dB | 5.43 / 5.32 dB | 4.37 / 3.59 dB | 5.91 dB / 50.64% | 6.37 dB / 48.04% |
| ABL: `U4 G64` (NO-FWHT) | 4.250 | 20.29 / 19.64 dB | 20.04 / 19.24 dB | 19.55 / 18.77 dB | 20.38 dB / 9.57% | 20.33 dB / 9.63% |
| **`EUQ-H4` (G64, FWHT-64)** | **4.250** | **20.41 / 20.39 dB** | **20.41 / 20.04 dB** | **20.44 / 19.96 dB** | **20.39 dB / 9.56%** | **20.40 dB / 9.55%** |
| **`EUQ-H4` (G128, FWHT-128)** | **4.125** | **19.87 / 19.93 dB** | **19.89 / 19.47 dB** | **19.92 / 19.47 dB** | **19.87 dB / 10.15%** | **19.88 dB / 10.14%** |
| **`EUQ-NF4-PRMT [NF4]`** | **4.250** | **21.30 / 21.49 dB** | **21.30 / 21.12 dB** | **21.32 / 20.62 dB** | **21.30 dB / 8.61%** | **21.31 dB / 8.60%** |
| **`EUQ-NF4-PRMT [LM4]`** | **4.250** | **21.53 / 21.66 dB** | **21.53 / 21.35 dB** | **21.54 / 20.96 dB** | **21.53 dB / 8.39%** | **21.53 dB / 8.39%** |
| **`EUQ-Q3H [LM3]` (G64)** | **3.250** | **15.27 / 15.29 dB** | **15.27 / 15.06 dB** | **15.29 / 14.73 dB** | **15.26 dB / 17.26%** | **15.27 dB / 17.23%** |
| **`EUQ-Q2.5H [DUAL25]`** | **2.750** | **12.49 / 12.47 dB** | **12.48 / 12.14 dB** | **12.50 / 12.10 dB** | **12.48 dB / 23.78%** | **12.48 dB / 23.76%** |

---

## 3. Full-Vocab Logit Gates (Top-1% & KL Divergence) & 3× Looped-Core Empirical Sensitivity (`real_weights_quality.log`)

### 3.1 Full-Vocab Unembed Gates (`Inkling V=201,024` BF16 softcap=30 & `Qwen4 V=248,320` Q6_K, `M=64` real hidden states)

| Scheme | bpw | Inkling Top-1 % | Inkling KL mean / p99 | Inkling Lg SQNR / Cos | Qwen4 Top-1 % | Qwen4 KL mean / p99 | Qwen4 Lg SQNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASE: `.strata SF4` (no-H) | 4.500 | 79.69% | 0.04127 / 0.05609 | 21.92 dB / 0.99679 | — | — | — |
| BASE: `GGUF IQ4_XS` (no-H) | 4.250 | 79.69% | 0.03304 / 0.04815 | 22.68 dB / 0.99733 | 76.56% | 0.02013 / 0.04026 | 21.21 dB |
| BASE: `.strata S3_K` (no-H) | 3.188 | 57.81% | 0.21228 / 0.43559 | 14.75 dB / 0.98371 | — | — | — |
| ABL: `U4 G64` (NO-FWHT) | 4.250 | 79.69% | 0.04060 / 0.06306 | 21.65 dB / 0.99658 | 70.31% | 0.02542 / 0.04105 | 19.78 dB |
| `EUQ-Q8-SPLIT` (G64, FWHT) | 8.250 | **100.00%** | **0.00027 / 0.00041** | **43.52 dB / 0.99998** | — | — | — |
| **`EUQ-H4` (G64, FWHT-64)** | **4.250** | **82.81%** | **0.03885 / 0.06390** | **21.80 dB / 0.99670** | **85.94%** | **0.02057 / 0.02582** | **20.50 dB** |
| `EUQ-H4` (G128, FWHT-128) | 4.125 | 79.69% | 0.04364 / 0.06981 | 21.32 dB / 0.99630 | — | — | — |
| **`EUQ-NF4-PRMT [NF4]`** | **4.250** | **89.06%** | **0.03283 / 0.05350** | **22.79 dB / 0.99737** | — | — | — |
| **`EUQ-NF4-PRMT [LM4]`** | **4.250** | **85.94%** | **0.02959 / 0.03819** | **23.01 dB / 0.99750** | **78.12%** | **0.01616 / 0.02366** | **21.64 dB** |
| `EUQ-Q3H [LM3]` (G64) | 3.250 | 78.12% | 0.12696 / 0.19681 | 16.73 dB / 0.98935 | 56.25% | 0.06863 / 0.12725 | 15.39 dB |
| `EUQ-Q2.5H [DUAL25]` (G64) | 2.750 | 64.06% | 0.25230 / 0.38299 | 13.91 dB / 0.97952 | — | — | — |

### 3.2 Empirical 3× Looped-Core Depth-Sensitivity Sweep (Real `SQ-20.strata` Chain -> `V=201,024` Logits)

Propagating `M=64` real embedded hidden states through `L00` (1×) -> `L10` (3× looped core recurrence) -> `L20` (1×) -> `L23` (1×) -> exact BF16 `unembed`:

| Perturbed Zone / End-to-End Profile | Top-1 % | KL mean | KL p99 | Lg SQNR | Depth Amplification Insight |
|---|---:|---:|---:|---:|---|
| Early Outer `[L00, 1×]` -> `EUQ-Q2.5H (2.75)` | 90.62% | **0.02822** | 0.05281 | 23.11 dB | Safe for sub-3b down-proj (`1.0×` baseline) |
| **3× Looped Core `[L10, 3×]` -> `EUQ-Q2.5H (2.75)`** | 70.31% | **0.18611** | 0.28341 | 15.22 dB | **`6.59×` KL blowup -> NEVER put 2.5b in loop core!** |
| Early Outer `[L00, 1×]` -> `EUQ-Q3H (3.25)` | 93.75% | **0.01542** | 0.02712 | 25.76 dB | Near-lossless for outer MoE |
| **3× Looped Core `[L10, 3×]` -> `EUQ-Q3H (3.25)`** | 79.69% | **0.09422** | 0.14020 | 18.00 dB | **`6.11×` KL blowup vs outer** |
| **3× Looped Core `[L10, 3×]` -> `EUQ-LM4 (4.25)`** | **81.25%** | **0.02231** | **0.03638** | **24.18 dB** | **`4.22×` lower KL than Q3H; `43.8×` lower than `S2_K`!** |
| 3× Looped Core `[L10, 3×]` -> BASE `.strata S2_K` | 34.38% | 0.97654 | 1.76498 | 8.22 dB | Severe recurrent drift |
| E2E Chain: BASE `.strata SQ-10` (`S3/S2` no-H) | 40.62% | 0.66894 | 1.28238 | 9.68 dB | Baseline 10 GB `.strata` chain |
| **E2E Chain: `EUQ-LoopMix-QUALITY`** | **82.81%** | **0.06737** | **0.09549** | **19.52 dB** | **`9.93×` lower KL mean (`13.4×` lower p99!) vs SQ-10** |
| **E2E Chain: `EUQ-LoopMix-BALANCED`** | **79.69%** | **0.07620** | **0.12794** | **18.93 dB** | **`8.78×` lower KL mean vs SQ-10** |

---

## 4. Paired RTX 3090 Hardware Roofline Benchmarks (`gpu_bench_v2.log`)

All kernels compiled in a single binary (`nvcc -arch=sm_86 -O3`), executed back-to-back under dual GPU lock (`flock /tmp/bend-bench.lock flock /tmp/llb-gpu-bench.lock`, `67 -> 68°C`), median of `120` CUDA-event timed iterations after `25` warmups:

### 4.1 Online Activation Rotation Overhead (`K = 2304`)
| Kernel | Batch `M` | Latency (ms) | Delta vs No-FWHT |
|---|---:|---:|---:|
| `euq_act_q8_1_kernel` (No FWHT baseline) | 1 | `0.0031 ms` | `0.0000 ms` |
| **`euq_fwht64_q8_1_kernel` (0-SMEM warp butterfly)** | **1** | **`0.0031 ms`** | **`+0.0000 ms` (0% overhead!)** |
| `euq_fwht128_q8_1_kernel` (0-SMEM warp butterfly) | 1 | `0.0041 ms` | `+0.0010 ms` |
| **`euq_fwht64_q8_1_kernel` (DSpark Block-8)** | **8** | **`0.0031 ms`** | **`0.39 µs/token`!** |

### 4.2 Asymptotic L2-Cold GDDR6X Roofline (`Shape D [65536 × 2304]`, `B=1`) & 8-Expert MoE (`Shape A [18432 × 2304]`, `Shape B [18432 × 1152]`)

| Kernel / Format | bpw | Shape D Time | Shape D GB/s | Speedup vs BF16 | Speedup vs SF4 | Shape A (8-Exp GU) Time / GB/s | Shape B (8-Exp DN) Time / GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASE: `BF16` | 16.000 | 0.3551 ms | 850.4 GB/s | 1.00× | 0.31× | 0.1024 ms / 829.4 GB/s | — |
| BASE: `.strata SF4` | 4.500 | 0.1096 ms | 775.2 GB/s | 3.24× | 1.00× | 0.0295 ms / 810.5 GB/s | 0.0174 ms / 686.1 GB/s |
| BASE: `GGUF Q4_K` | 4.500 | 0.1034 ms | 821.2 GB/s | 3.43× | 1.06× | 0.0307 ms / 777.6 GB/s | — |
| BASE: `GGUF IQ4_XS` (136B unal.) | 4.250 | 0.1014 ms | 791.3 GB/s | 3.50× | 1.08× | 0.0297 ms / 759.7 GB/s | — |
| BASE: `.strata S3_K` (102B unal.) | 3.188 | 0.0963 ms | 625.0 GB/s | 3.69× | 1.14× | 0.0276 ms / 612.0 GB/s | — |
| **`EUQ-H4 G64` (2D / Pair-GU)** | **4.250** | **0.0983 ms** | **816.0 GB/s** | **3.61×** | **1.12×** | **0.0286 ms / 788.6 GB/s** | **0.0164 ms / 688.5 GB/s** |
| **`EUQ-H4 G128`** | **4.125** | **0.0932 ms** | **835.5 GB/s** | **3.81×** | **1.18×** | **0.0287 ms / 763.7 GB/s** | — |
| **`EUQ-NF4-PRMT [LM4]`** | **4.250** | **0.1004 ms** | **799.3 GB/s** | **3.54×** | **1.09×** | **0.0289 ms / 779.9 GB/s** | **0.0174 ms / 648.0 GB/s** |
| **`EUQ-Q3H` (2D / Pair-GU)** | **3.250** | **0.0839 ms** | **731.1 GB/s** | **4.23×** | **1.31×** | **0.0232 ms / 742.6 GB/s** | **0.0154 ms / 561.6 GB/s** |
| **`EUQ-Q2.5H` (2D / Pair-GU)** | **2.750** | **0.0785 ms** | **661.0 GB/s** | **4.52×** | **1.40×** | **0.0204 ms / 715.0 GB/s** | **0.0134 ms / 545.7 GB/s** |

- **DSpark / MTP Verify Batch (`Shape C`, `M=8`, `[18432 × 2304]`, `EUQ-H4 G64`, `22.56 MB` weights read ONCE)**:
  - `EUQ-H4 DP4A Loop (8× B=1)`: `0.1915 ms` (`117.8 GB/s` effective weight rate)
  - **`EUQ-H4 IMMA m16n8k32.s8 M=8 Verify`**: **`0.0430 ms` (`524.6 GB/s`) -> `4.45×` FASTER than 8× DP4A (verifies 8 draft tokens in only `1.50×` of a single `B=1` token!)**

---

## 5. End-to-End `EUQ-LoopMix` Model Roofline (`Inkling 2 Mini` & `Qwen4-35B-A3B` @ Measured `780 GB/s`)

| Model & Configuration | Disk/VRAM | Active GB/tok (`B=1`) | Avg Active bpw | RTX 3090 `B=1` tok/s | Speculative (DSpark/MTP) tok/s | Notes / Anchor |
|---|---:|---:|---:|---:|---:|---|
| Inkling-2-Mini `.strata SQ-20` (measured) | 19.35 GB | 4.678 GB/tok | 8.21 bpw | `110.8` (meas.) | `115.1` (meas. Tree-8) | `QA_REVIEW_DECODE_R2.md` / `#179` |
| Inkling-2-Mini `.strata SQ-10` (measured) | 10.47 GB | 2.905 GB/tok | 4.62 bpw | `148.3` (meas.) | `133.1` (meas. Blk-8) | `QA_REVIEW_DECODE_R2.md` / `#179` |
| **`Inkling EUQ-LoopMix-QUALITY`** | **12.68 GB** | **2.418 GB/tok** | **3.96 bpw** | **`259.7` (proj.)** | **`650.5` (proj.)** | `1.93×` less traffic than SQ-20; `9.93×` lower KL than SQ-10 |
| **`Inkling EUQ-LoopMix-BALANCED`** | **12.55 GB** | **2.407 GB/tok** | **3.94 bpw** | **`260.7` (proj.)** | **`652.6` (proj.)** | `EUQ-H4` core GU + `LM4` core attn + `Q3H`/`Q2.5H` outer |
| `Inkling EUQ-LoopMix-TURBO` | 10.58 GB | 2.124 GB/tok | 3.41 bpw | `287.9` (proj.) | `709.6` (proj.) | Max-speed tier (`Q3H` core, `Q2.5H` early outer, `LM4` final) |
| Qwen4-35B-A3B `Q4_K_M` (`--exact` anchor) | 21.92 GB* | 2.910 GB/tok | 5.71 bpw | `265–282` (roof) | — | `receipts/qwen4-35b-a3b/LEDGER.md` (*excl. NVMe PLE) |
| Qwen4-35B-A3B `UD-IQ4_XS` (anchor) | 20.52 GB* | 2.786 GB/tok | 5.45 bpw | `275–290` (roof) | — | `Q5_K`/`Q8_0` trunk + `IQ4_XS` GU + `Q4_K` DN |
| **`Qwen4 EUQ-LoopMix-QUALITY`** | **17.96 GB*** | **2.305 GB/tok** | **4.64 bpw** | **`285.3` (proj.)** | **`423.1` (proj.)** | Fits 100% in 24GB 3090 w/ zero overflow (`Q8_SPLIT` HC + `LM4` trunk) |
| **`Qwen4 EUQ-LoopMix-BALANCED`** | **15.67 GB*** | **2.094 GB/tok** | **4.45 bpw** | **`309.1` (proj.)** | **`455.1` (proj.)** | Fits 100% inside 17 GiB co-resident 3090 budget! |
| `Qwen4 EUQ-LoopMix-TURBO` | 14.68 GB* | 1.883 GB/tok | 3.83 bpw | `337.4` (proj.) | `492.6` (proj.) | `1.55×` less traffic than `Q4_K_M` (`1.48×` vs `UD-IQ4_XS`) |

---

## 6. Verdict Gates v2 Keep / Drop Ledger

| Candidate | Bitrate | Key Quality Evidence | Key RTX 3090 Speed Evidence | Verdict | Scope / Reason |
|---|---:|---|---|---:|---|
| **`EUQ-NF4-PRMT [LM4]`** | `4.25 bpw` | **`21.53–21.66 dB` SQNR**, `Cos=0.9965`, Inkling `KL=0.0296` (`-28.3%` vs SF4), Qwen4 `KL=0.0162` (`-19.7%` vs IQ4_XS) | **`799.3 GB/s`** (`0.1004 ms`, `1.09×` faster than SF4, 0 SMEM) | **KEEP (Tier 1 Winner)** | Best quality-per-bit 4-bit format; default for trunk attn, core GU, final L20–L23, unembed |
| **`EUQ-H4` (`G64`/`G128` + Pair-GU + IMMA)** | `4.25 / 4.125` | `20.41–20.71 dB` SQNR (`+3.09 dB` vs no-FWHT on Qwen4), Qwen4 Top-1 **`85.94%`** | **`835.5 GB/s`** (`98.2%` of BF16 roof, `1.18×` vs SF4) + **`4.45×` IMMA `M=8`** | **KEEP (Tier 1 Speed Winner)** | Fastest 4-bit kernel & IMMA verify engine; zero `PRMT` overhead |
| **`EUQ-Q3H [LM3]` (+ Pair-GU)** | `3.25 bpw` | `15.27–15.47 dB` SQNR (**`+5.65..+6.89 dB` over `.strata S3_K`**), Inkling unembed KL `-40.2%` vs `S3_K` | **`742.6 GB/s`** Pair-GU (`0.0232 ms`, **`1.19×` faster than `S3_K`**, **`1.31×` vs SF4**) | **KEEP (Tier 1 Sub-4b Winner)** | Strictly dominates `.strata S3_K` on BOTH speed (`+131 GB/s`) & quality (`+2..+7 dB`) |
| **`EUQ-Q2.5H [DUAL25]`** | `2.75 bpw` | `12.48–12.68 dB` (`+6.6..+12.3 dB` over `S2_K`); Outer `KL=0.0282` (`90.6%` Top-1) vs Core `KL=0.1861` | **`715.0 GB/s`** Pair-GU (`0.0204 ms`, **`1.45×` vs SF4**, **`5.02×` vs BF16**) | **KEEP (Scoped) / DROP (Core)** | **KEPT** for 1× outer early MoE down-proj; **DROPPED** for 3× looped core & unembed (`KL=0.186`) |
| **`EUQ-LoopMix` (Quality / Balanced)** | `3.94–4.64` | **`9.93×` lower KL (`0.0674` vs `0.6689`)** & `+42.2%` Top-1 vs `.strata SQ-10` | `2.41 GB/tok` Inkling (`1.93×` less than SQ-20); `15.67 GB` Qwen4 fits 17 GiB VRAM | **KEEP** | Directly exploits empirical `6.6×` looped-core sensitivity gradient |
| `EUQ-NF4-PRMT [NF4]` | `4.25 bpw` | `21.30–21.38 dB` (`-0.23 dB` vs `LM4`), `89.06%` Inkling unembed Top-1 | `799 GB/s` (identical 7-instr PRMT kernel to `LM4`) | **KEEP (Secondary)** | Kept as zero-cost codebook option (`EUQ_CB_NF4=1`); `LM4` preferred default |
| `EUQ-NF4-PRMT [E2M1]` | `4.25 bpw` | `20.22–20.29 dB` (`-1.31 dB` vs `LM4`, `-0.19 dB` vs `EUQ-H4`) | `799 GB/s` (slower than `EUQ-H4` `816 GB/s` at lower SQNR) | **DROP** | Pareto-dominated by `EUQ-H4` (`+0.19..0.42 dB`, faster) and `LM4` (`+1.31 dB`, same speed) |
| `EUQ-NF4-PRMT [E3M0]` | `4.25 bpw` | **`15.26 dB` @ `4.25 bpw`** (`-6.27 dB` vs `LM4`, equal to 3-bit `EUQ-Q3H` `15.27 dB`) | `799 GB/s` | **DROP** | Strictly dominated by `EUQ-Q3H` (same SQNR at `-1.0 bpw` & `1.20×` faster!) |

---

## 7. Mandatory Engineering, Sanitizer & Security Gates (Post-Final-Edit)

| Gate | Command / Scope | Result | Receipt |
|---|---|---|---|
| **6-Arch `ptxas -v` Zero-Spill** | `nvcc -arch={sm_75,sm_80,sm_86,sm_89,sm_90,sm_120} -O3 -Xptxas=-v` on all 16 kernels in `quant/euq_llm.cuh` | **PASS — `96/96` kernels (`16 × 6`) = `0 B` stack / `0 B` STL / `0 B` LDL, `0` warnings** (`sm_86`: `20–63` regs) | `gates/ptxas_sm_*.log` |
| **16-Kernel CPU-vs-GPU Selfcheck** | All 23 cases (FWHT-0/64/128, H4/NF4/LM4/E2M1/E3M0/Q3H/Q2.5H/Q8, Pair-GU SiTU/SwiGLU, IMMA `M=8`) | **PASS — `23/23` PASS (`0.00e+00` to `2.29e-05` max error)** | `gpu_bench_v2.log` |
| **`compute-sanitizer memcheck`** | All 16 CUDA kernels on RTX 3090 (`--selfcheck-only`, dual-flocked) | **PASS — `0 errors`** | `gates/memcheck.log` |
| **`compute-sanitizer initcheck`** | All 16 CUDA kernels on RTX 3090 (`--selfcheck-only`, dual-flocked) | **PASS — `0 errors`** | `gates/initcheck.log` |
| **Clang-21 ASan+UBSan+LSan** | `-fsanitize=address,undefined -fno-sanitize-recover=all` on roundtrip + `.eukc` v1 write/open/degraded-refusal + overflow fuzz tests | **PASS — `0 errors / 0 leaks`** | `gates/asan_ubsan.log` |
| **Valgrind Memcheck** | `--leak-check=full --show-leak-kinds=all --error-exitcode=1` on same host + `.eukc` v1 suite | **PASS — `0 errors, 0 bytes leaked`** | `gates/valgrind.log` |
| **Strict Multi-Compiler** | `clang-21 -std=c11`, `clang-21 -std=c23`, `gcc -std=c11` (`-O2 -Wall -Wextra -Werror -Wpedantic`) + `.eukc` dual-order include check | **PASS — `0 warnings`** | `gates/{c11,c23,gcc11}.o` |
| **Static Analysis** | `cppcheck --enable=warning,performance,portability --std=c11 --error-exitcode=1` & `semgrep --config p/c --error` | **PASS — `0 findings`** | `gates/{cppcheck,semgrep}.log` |
| **Repo Hygiene & `make verify`** | `make verify` + `git diff --check` + exclusive lock audit | **PASS — `0` issues** | `gates/make_verify.log` |

---

## SUMMARY

We invented, implemented as clean C11 + zero-spill `sm_75..sm_120` CUDA prototypes (`quant/euq_llm.{h,c,cuh}` aligned 1:1 with `.eukc` v1 `quant/euq_cartridge.h`), and rigorously evaluated **4 novel LLM repacking & requantization formats plus `EUQ-LoopMix`** on real `Inkling-2-Mini-SQ-20.strata` and `Qwen4-35B-A3B` weights on 1× RTX 3090:

- **`EUQ-NF4-PRMT [LM4]` (`4.25 bpw`, 0-LDS 4-reg `PRMT` + Block-FWHT-64)** achieves the highest 4-bit fidelity across every real tensor (**`21.53–21.66 dB` SQNR**, `+4.04 dB` vs no-FWHT on high-kurtosis Qwen4 `hc_attn_down`, **`-28.3%` lower Inkling unembed KL** vs `.strata SF4` and **`-19.7%` lower Qwen4 KL** vs `GGUF IQ4_XS`) while running at **`799.3 GB/s`** (`1.09×` faster than `.strata SF4`).
- **`EUQ-H4` (`4.25 / 4.125 bpw`, DP4A-direct zero-`PRMT` + Gate/Up Pair-Interleaved 128B Stripe + Coalesced `m16n8k32.s8` IMMA Verify)** hits **`835.5 GB/s`** (`98.2%` of RTX 3090 BF16 HBM ceiling, `3.81×` faster than BF16, `1.18×` faster than `.strata SF4`), with **`0.0000 ms` online FWHT-64 activation overhead** (`3.1 µs` vs `3.1 µs`) and **`4.45×` faster `M=8` DSpark/MTP verification** (`0.0430 ms`, `524.6 GB/s`).
- **`EUQ-Q3H` (`3.25 bpw`, 1-instr `PRMT` `LM3`)** strictly dominates `.strata S3_K` in BOTH speed (**`742.6 GB/s` Pair-GU, `+19–23%` faster**) AND quality (**`+2.0 to +6.9 dB` higher SQNR, `-40.2%` lower unembed KL**).
- **`EUQ-Q2.5H` (`2.75 bpw`, 1-instr `PRMT` Pair-Shared Dual-Zone)** beats `.strata S2_K` by **`+6.6 to +12.3 dB`** at **`715.0 GB/s`** (`1.45×` faster than SF4) and is scoped strictly to 1× early outer MoE down-projections after our real 3× looped-core sensitivity sweep proved **`6.1×–6.6×` higher KL amplification inside Inkling's `[6..17]` core**.
- **`EUQ-LoopMix`** cuts Inkling-2-Mini active traffic from `4.68 GB/tok` (`SQ-20`) to **`2.41 GB/tok`** (`12.55 GB` cartridge, `9.93×` lower KL than `SQ-10`) and packs `Qwen4-35B-A3B` into **`15.67 GB` (`2.09 GB/tok`, 100% resident inside co-resident 17 GiB 3090 VRAM)**.
- Honest drops (`E3M0`, `E2M1`, and `Q2.5H` in looped core) are documented with numbers; all **96/96 6-arch `ptxas` zero-spill**, **`compute-sanitizer memcheck`+`initcheck`**, **Clang-21 ASan+UBSan+LSan**, **Valgrind**, **`.eukc` v1 roundtrip**, **`cppcheck`**, **`semgrep`**, and **`make verify`** gates pass with **0 errors / 0 warnings / 0 leaks**.
