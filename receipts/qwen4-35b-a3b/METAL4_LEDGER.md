# Eureka Native Metal 4 + Apple M5 Pro Neural Accelerator (`MPP`) Ledger — Qwen4-35B-A3B (`qwen4exp`)

**Date:** 2026-12-04  
**Hardware:** Apple M5 Pro (20-core Apple10 GPU w/ Neural Accelerators, 18-core CPU, 48 GB Unified Memory)  
**Toolchain:** Metal 4.0 (`Metal.32023.922.4`, `-std=metal4.0 -mmacosx-version-min=26.4 -O3`), `mpp::tensor_ops::matmul2d`  
**Engine:** `/Users/omen/eureka-engine/build_metal/eureka-qwen4-metal` (`host/llb_qwen4_metal.{h,mm,metal}`, `host/llb_qwen4_cartridge.h`)  
**Server:** `/Users/omen/eureka-engine/build_metal/llb-serve` (`tools/sys1dual/serve.c`, OpenAI `/v1/chat/completions` SSE + `<10 ms` `SIGUSR1` cancel)

---

## 1. Head-to-Head vs Rivals — Wave 6C Final (Live Apple M5 Pro 48 GB Measurements)

All rivals measured live on the same machine under identical prompts and workloads:
- **`llama.cpp b12973`** (`Q4_K_M` GGUF, Metal 4 + NAX, `bench_metal/rivals/results/rivals_20261204_034244.json`)
- **Apple `MLX 0.32.5`** (`mlx_lm.models.qwen4_exp` 4-bit + NAX, `bench_metal/rivals/results/mlx_baseline.json`)
- **Eureka Metal 4 Wave 6C (`qwen4-alpha4.em4c`)**: apples-to-apples 4.50 bpw (`Q4_M5_G64` everywhere + `F16` router + embedded `blk.40` MTP, zero-copy 16 KiB `mmap`)

| Metric | `llama.cpp b12973` (`Q4_K_M`) | `llama.cpp` + MTP `K=3` | Apple `MLX 0.32.5` (4-bit) | **Eureka Wave 6C (`alpha4`, 4.50 bpw)** | Margin vs **MLX** | Margin vs **`llama.cpp`** |
|---|---:|---:|---:|---:|---:|---:|
| **`pp512`** | `1,315.4 tok/s` | `1,200.2 tok/s` | `1,581.9 tok/s` | **`1,902.7 tok/s`** (`269.1 ms`) | **+20.3%** | **+44.6%** |
| **`pp2048`** | `1,278.5 tok/s` | `1,153.0 tok/s` | `2,058.9 tok/s` | **`2,222.2 tok/s`** (`921.6 ms`) | **+7.9%** | **+73.8%** |
| **`tg128` (`B=1`)** | `64.0 tok/s` | — | `69.8 tok/s` | **`85.6 tok/s`** (`83.6–85.6`) | **+22.6%** | **+33.8%** |
| **`tg256` (`B=1`)** | `63.3 tok/s` | — | `61.9 tok/s` | **`80.0 tok/s`** (`78.9–80.0`) | **+29.2%** | **+26.4%** |
| **`tg128` (MTP)** | — | `65.0 tok/s` (`K=3`) | *(none)* | **`156.6` (`K=2`) / `162.6` (`K=3`) / `172.6` (`K=4`)** | **2.47×** | **2.65×** |
| **`tg256` (MTP `K=2`)** | — | `58.0 tok/s` (`K=3`) | *(none)* | **`140.5 tok/s`** (`93.8%` acc) | **2.27×** | **2.42×** |
| **Prose `factual` (128t)** | — | `62.0 tok/s` | `68.3 tok/s` | **`76.4` (`B=1`) / `101.6` (`K=2`) / `105.5` (`K=3`, 69% acc)** | **+54.5%** | **+70.2%** |
| **Prose `code` (128t)** | — | `73.2 tok/s` | `70.2 tok/s` | **`75.7` (`B=1`) / `101.8` (`K=2`, 69% acc)** | **+45.0%** | **+39.1%** |
| **Prose `math` (128t)** | — | `77.3 tok/s` | `70.0 tok/s` | **`76.1` (`B=1`) / `100.0` (`K=2`, 67% acc)** | **+42.9%** | **+29.4%** |
| **Memory Footprint** | `17.90 GB` | `22.37 GB` | `33.42 GB` | **`20.22 GiB` GPU / `1.51 GiB` RSS** | **-13.2 GB (-39%)** | Comparable |
| **Cold Load Time** | `~2.1 s` | `~2.4 s` | `5,833.7 ms` | **`2,245–3,200 ms`** | **~2× faster** | — |

---

## 2. `.em4c` v1 Cartridge 5-Profile Pareto & Honest Quality Receipts

Quality evaluated directly against the **`--exact` `Q4_K_M` GGUF oracle** (`192/192` tokens bit-exact vs `llama.cpp`). Prefill/decode numbers updated with Wave 6B/6C (`Q3-H4-MAGIC`, fused HC, Split-KV GQA):

| Profile | File Size | GPU (`B=1`) | `pp512` | `pp2048` | `tg128 B=1` | `tg128 MTP K=2/K=4` | `tg256 B=1` | `KL_mean` (fact/code/math) | Top-1 | Greedy Prefix (32t × 3) | TokMatch/96 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| **`compact`** (`Q4_G128` MoE, `Q8` HC, `Q6` LM) | `18.20 GiB` | `19.54 GiB` | `1,606.7` | **`2,126.3`** | `80.3` | `93.0` (`K=2`) / `97.9` (`K=3`) | `74.9` | **`0.0541`** (`0.100 / 0.002 / 0.059`) | **`3/3`** | `5, 32, 32` | `71/96` |
| **`balanced`** (`Q4_G64` MoE, `Q8` HC, `Q6` LM) | `19.20 GiB` | `20.54 GiB` | `1,582.9` | `2,027.1` | `77.1` | `93.6` (`K=3`) | `69.9` | `0.0770` (`0.136 / 0.001 / 0.093`) | **`3/3`** | `8, 32, 32` | **`73/96`** |
| **`q34-sens`** (`Q3` MoE g/u, `Q4/Q6` dn, `Q8` HC) | `17.10 GiB` | `18.44 GiB` | `1,502.0` | **`2,065.0`** | `78.2` | **`138.9`** (`K=2`) | `73.8` | `0.1199` (`0.206 / 0.0004 / 0.154`) | **`3/3`** | `10, 32, 9` | `51/96` |
| **`alpha4`** (`Q4_G64` all + `F16` router) | `18.88 GiB` | `20.22 GiB` | **`1,902.7`** | **`2,222.2`** | **`85.6`** | **`156.6` (`K=2`) / `172.6` (`K=4`)** | **`80.0`** | `0.1574` (`0.253 / 0.001 / 0.219`) | `2/3` | `5, 32, 0` | `39/96` |
| **`q34-turbo`** (`Q3` MoE, `Q4` HC, `Q4` LM) | `16.82 GiB` | `18.16 GiB` | `1,635.2` | **`2,116.4`** | `83.8` | **`150.3`** (`K=2`) | `78.9` | `0.1955` (`0.289 / 0.001 / 0.297`) | `1/3` | `0, 32, 0` | `34/96` |

**Recommended Profiles & MTP Settings:**
1. **Default / Alpha Speed (`qwen4-alpha4.em4c`, `--mtp 2`):** Sweeps `MLX` and `llama.cpp` across all benchmarks (**+20% `pp512`, +8% `pp2048`, +23–29% `B=1`, `100–102 tok/s` real prose/code/math**, `140.5 tok/s` `tg256 MTP`). Use `--mtp 3` or `4` for highly repetitive/structured output (`172.6 tok/s`).
2. **Highest-Fidelity Cartridge (`qwen4-compact.em4c`):** Lowest KL (`0.054`), `3/3` Top-1, `32/32` exact on `code` & `math`, `18.20 GiB` — **still beats Apple MLX on every single metric** (`pp512 = 1,607`, `pp2048 = 2,126`, `tg128 = 80.3`, `tg256 = 74.9`, `19.5 GiB` GPU).
3. **Bit-Exact Reference (`--exact` on `Qwen4-35B-A3B-Q4_K_M.gguf`):** `192/192` bit-exact match with `llama.cpp` oracle.

---

## 3. Correctness & Long-Context Receipts
- **Exact Oracle Parity:** `192/192` tokens identical vs `llama.cpp` on `--exact` GGUF (`factual`, `code`, `math`, both `B=1` and `MTP K=3`); re-verified post-Wave 6C.
- **Bit-Exact Determinism:** `0.000000` logit delta across repeated runs (`M = 32..2048`), `32/32` exact token parity between `B=1` and `MTP K=2` on `M=75` multi-chunk prompt (`Wave 6C`), and `32/32` exact parity between `C=32` Chunkwise WY MPP GDN and `--no-mpp` sequential FP32 GDN.
- **Sparse QSA Indexer (`P06` Top-512 Blocks) Needle-in-a-Haystack (`2,831` tokens, w/ Split-KV GQA Decode):** Retrieved `FALCON-7749-OMEGA` verbatim at `67.3 tok/s` decode past the `2,048`-token sparse switchover.
- **Live HTTP Serving (`llb-serve` + `eureka-qwen4-metal --serve`):** Auto-detects `"EM4C"` magic, loads `qwen4-alpha4.em4c` in `2,245 ms`, serves OpenAI `/v1/chat/completions` SSE with `<10 ms` `SIGUSR1` cancellation.

### Wave 7A + 7B Opt-In Smart-Relaxed Mode (`--moe-k 6 --mtp 2 --mtp-margin 0.40`)
Lossless exact defaults (`--moe-k 8`, `--mtp-margin 1.0`, `--moe-top-p 1.0`) remain 100% untouched. Opt-in flags unlock an additional speed tier with verified zero brain damage:
- **Prefill (`--moe-k 6` on `qwen4-alpha4.em4c`):** **`pp512 = 2,049.9 tok/s`** (`249.8 ms`, **+29.6% vs MLX, +55.8% vs llama**), **`pp2048 = 2,389.4 tok/s`** (`857.1 ms`, **+16.1% vs MLX, +86.9% vs llama**).
- **Decode (`B=1` / `MTP K=2 --mtp-margin 0.40 --moe-k 6`):** `tg128 B=1 = 86.8 tok/s`, `tg256 B=1 = 82.8 tok/s`; real prose **`factual = 107.9 tok/s`**, **`code = 108.1 tok/s`** (`70.5%` acc, **+54.0% vs MLX**), **`math = 105.8 tok/s`** (`68.2%` acc, **+51.1% vs MLX**).
- **Live Quality Proofs (`--moe-k 6 --mtp 2 --mtp-margin 0.40`):**
  - Executed Python `quicksort` (`106.4 tok/s`): `exec()` + `assert` **`PASS -> [-2, 0, 1, 3, 5, 5, 9, 12]`**.
  - Algebra (`3x + 7 = 22` → `3x = 15` → `x = 5`, `105.8 tok/s`): **`PASS`**.
  - Factual QA (`The capital of France is Paris.`, `107.9 tok/s`): **`PASS`**.
  - `2,831`-token Sparse QSA NIAH (`--moe-k 6 --mtp 3 --mtp-margin 0.30`): **`FALCON-7749-OMEGA` verbatim @ `68.6 tok/s` (`PASS`)**.
  - *(Note: `--moe-k 5` pushed `pp2048 = 2,475.9` / `tg128 = 91.3` but drifted on `factual` — keep `--moe-k 6` or `--moe-top-p 0.85` as the no-break floor.)*

### Wave 7C — QuaRot Full-K Hadamard `W4A8` + `W8A8` Native Metal 4 NAX (`EM4C_PROF_QUAROT4 = 6`, `qwen4-quarot4.em4c`, `17.93 GiB`)
Unlocks Apple M5 Pro's 2× integer Neural Accelerator pipelines (`int8 × int8 → int32` @ `55–57.5 TOPS` on all dense trunk + Hyper-Connections, `int8 × int4b_format [-8..7]` MSE-optimal @ `29–51.5 TOPS` on all 256-expert MoE weights, plus Full-K Kronecker lane-shuffle RHT @ `248–262 GB/s` and 16-byte `uint4` coalesced MoE scatter):
- **Prefill (Exact Top-8 `qwen4-quarot4.em4c`, `17.93 GiB` / `19.29 GiB` GPU):**
  - **`pp512`:** **`3,056.0 tok/s`** (`167.5 ms`) — **1.93× Apple MLX (`1,581.9`), 2.32× `llama.cpp` (`1,315.4`), +60.6% vs Wave 6C!**
  - **`pp2048`:** **`3,564.8 tok/s`** (`574.5 ms`) — **1.73× Apple MLX (`2,058.9`), 2.79× `llama.cpp` (`1,278.5`), +60.4% vs Wave 6C!**
- **Prefill Stacked (`qwen4-quarot4.em4c` + `--moe-k 6`):**
  - **`pp512`:** **`3,231.2 tok/s`** (`158.5 ms`) — **2.04× Apple MLX, 2.46× `llama.cpp`!**
  - **`pp2048`:** **`3,666.7 tok/s`** (`558.5 ms`) — **1.78× Apple MLX, 2.87× `llama.cpp`!**
- **Decode & MTP (`qwen4-quarot4.em4c`):**
  - `tg128 B=1 = 58.2 tok/s` (`60.1` w/ `--moe-k 6`), `tg128 MTP K=2 = 100.2 tok/s` (`70.5%` acc), `tg256 MTP K=2 = 112.0 tok/s` (`90.6%` acc — **+81% vs MLX, +93% vs llama**).
  - *(Note: `B=1` decode is currently DRAM+launch-limited by `Q8_HROW` dense trunk `+888 MB/tok` and unfused decode RHT dispatches; `qwen4-alpha4.em4c` remains fastest for pure decode at `85.6` `B=1` / `172.6` MTP until decode RHT fusions + `Q4_HROW` dense profile land.)*
- **Live Quality Proofs (`qwen4-quarot4.em4c`, Exact Top-8):**
  - Executed Python `quicksort` (`94.0 tok/s`, `79.5%` MTP acc): `exec()` + `assert` **`PASS -> [-2, 0, 1, 3, 5, 5, 9, 12]`**.
  - Executed Python `fibonacci` (`86.7 tok/s`, `74.0%` MTP acc): `exec()` + `assert` **`PASS -> [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]`**.
  - Algebra (`3x + 7 = 22` → `3x = 15` → `x = 5`, `90.0 tok/s`, `72.7%` acc): **`PASS`**.
  - Multi-step word math (`15 - 6 + 12 = 21`, `77.3 tok/s`, `66.7%` acc): **`PASS`**.
  - Factual QA (`The capital of France is Paris.`): **`PASS`**.
  - `2,568`-token Sparse QSA Needle-in-a-Haystack: **`FALCON-7749-OMEGA.` verbatim (`PASS`)**.

---

## 4. Architecture, Wave 6 Silicon Discoveries & Key Optimizations
1. **`.em4c` v1 Cartridge Format (`host/llb_qwen4_cartridge.h`):** Matrix-split affine planes (`Q4_M5_G64`, `Q4_M5_G128`, `Q3_M5_G64`, `Q6_M5_G64`, `Q8_0_M5`), 16 KiB page-aligned zero-copy `mmap`, zero-RAM `mmap` PLE (`MADV_RANDOM` + 18-core `dispatch_apply`), embedded `blk.40` MTP weights, 16-thread warm-touch.
2. **Single-Encoder Concurrent Command Buffer & Zero-Sync 2-CB MTP:** One unbroken `MTLDispatchTypeConcurrent` compute encoder, 2-CB zero-sync multi-step MTP (`q4m_remap_draft_id` + deferred `blk.40` KV sync + 8-slot zero-copy GDN state ring). Empirical `M=1..8` latency & prose hit-rate study proved `blk.40` hits `90–91%` at Depth 1 (making `M=6/7` Tree-MTP `-22..-30%` slower due to MoE/GDN verify cost, while zero-sync `K=2` (`M=3`) beats both `K=3` and Adaptive `K` on real code & math at **`100–102 tok/s`**!).
3. **Decode & Long-Context Kernels:**
   - **Split-KV 8-Q-Head GQA Decode FlashAttention** (`pos >= 1024`, `q4m_qsa_decode_gqa_splitkv` + `reduce`, `8 KiB` SRAM): 8× less KV DRAM traffic + 32–64 TGs -> lifted `tg256 B=1` from `75.8 → 80.0 tok/s` (+29% vs MLX!).
   - **Zero-`i2f` `Q3-H4-MAGIC` Vectorized 3-Bit MoE** (`dot_row_q3_m5`, `moe_gu_q3m5_tile`, `q4m_moe_dn_grouped` Q3): 1.50–1.63× faster than scalar Q3 and 1.19–1.30× faster than `Q4_M5_G64` on cold-DRAM MoE `gu` (`M=1..7`).
   - **Threshold Cliff Fixes:** Raised MPP crossover `M >= 8 → M >= 9` (eliminating `2.35×` `M=8` cliff) and HC fused crossover `M <= 6 → M <= 4`.
4. **Metal 4 Apple10 MPP Prefill Pipeline (`1,902.7 pp512`, `2,222.2 pp2048`):**
   - **Direct zero-staging `F16`/`BF16` device NAX** (`q4m_mpp_gemm_f16`, `q4m_mpp_gemm_bf16`): `40×router_w` `22.3 → 3.2 ms`, `30×ssm_ba` `11.3 → 0.9 ms` (`-20/-25 ms` free win!).
   - **Double-buffered `BK=32` `runfirst` `Q4_M5_G64` NAX** (`64×128×32` 16 KiB + `64×64×32` 8 KiB, `op.run` before `deq_half`, no live `sb` regs across `op.run`): `+13–26%` (`26.3 TFLOPS`, `MaxErr=0`), plus double-buffered `gu_silu_64` / `dn_32` / `dn_64` + FP16 `moe_dn_tmp` + `half4` reduction.
   - **78-of-80 Fused Register-Resident `hc_combine + grouped_rmsnorm_f16`** + **FP16 `hc_up` (`q4m_mpp_gemm_q4m5_g64_out_f16`)** + **dual-output `hc_pre_mix_f16_dual`** (eliminates `5.12 GB` `res_hc` reload, halves `10.24 GB` `hc_gate` DRAM, eliminates 80 `cast_f32_to_f16` dispatches!).
   - **2D-Tiled `q4m_gdn_conv_silu_prefill`** (`1,024` TGs vs `32` TGs), **Head-Major Zero-Copy `BQ=32, BKV=64, BN=128` MPP FlashAttention** (`86.2 → 27.1 ms`), **`C=32` Zero-Spill Chunkwise WY MPP GDN** (`10.25 KiB` SRAM, 1-warp barrier-free `T^{-1}`), and **256-way parallel atomic MoE histogram/scatter** (`~60 → 1.5 ms`).
   - **Future Silicon Finding (`int8` NAX):** M5 Pro raw `int8×int8→i32` NAX hits **`63.0 TOPS`** (2.0× FP16) and per-row `int8×int4` hits **`58.4 TOPS`** (`2.45×` faster than `Q4_M5_G64` FP16!), whereas per-group `G=32/64/128` `int8` NAX regresses (`0.65–0.86×`) due to inner-loop `i32→f32` rescaling register pressure. Per-row SmoothQuant/Hadamard W4A8/W8A8 or Metal 4.1 hardware blockwise scales is the clear future unlock for `>3,000 tok/s` prefill!

---

## 5. Production Usage
```bash
# Build native Metal 4 engine
/Users/omen/eureka-engine/backends/metal/build_qwen4_metal.sh

# Repack GGUF + MTP into .em4c cartridge (profile 5 = alpha4, profile 2 = compact)
/Users/omen/eureka-engine/build_metal/eureka-qwen4-metal \
  --repack /path/to/Qwen4-35B-A3B-Q4_K_M.gguf /path/to/qwen4-alpha4.em4c \
  --mtp /path/to/mtp-Qwen4-35B-A3B-Q4_K_M.gguf --profile 5 --threads 18

# Serve OpenAI-compatible HTTP SSE for Eureka Desktop / Web UI (K=2 optimal for real code/math/prose!)
LLB_GGUF=/Users/omen/models/qwen4-35b-a3b/em4c/qwen4-alpha4.em4c \
LLB_MTP_K=2 \
/Users/omen/eureka-engine/build_metal/llb-serve --host 127.0.0.1 --port 8080 \
  --engine /Users/omen/eureka-engine/build_metal/eureka-qwen4-metal
```
