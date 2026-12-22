# Breaking the 24 GB Ceiling on Inkling-2-Mini: Sensitivity-Tiered Quantization, MoE Speculation Width, and Microsecond CoW Rollback on RTX 3090

**Eureka Systems Group** · Measured on 1x NVIDIA GeForce RTX 3090 (24 GB GDDR6X, `sm_86`), December 2026

- Code: `feat/inkling-euq-minsky-peak` (commit `6d24aa0`; `quant/euq_inkling_repack.c`, `host/llb_inkling_euq.cuh`, `host/llb_inkling_minsky.h`, `host/llb_inkling_dspark_euq.cuh`)
- Model: `Inkling-2-Mini-SQ-20.strata` (26.4B parameters, 24 physical layers, 48 visits: 40 SWA + 8 Global, 128 experts Top-8)
- Receipts: `receipts/inkling-peak/peak_results.json`, `receipts/quant-research/llm_euq_report.md`, `receipts/CAMPAIGN_CHRONICLE.md`, `docs/inkling_peak_claims.json`
- Gates: 702/702 `nvcc` `sm_75..sm_120` builds 0 B spills; Clang-21 `-Werror`, ASan/UBSan/LSan, `cppcheck`, and `compute-sanitizer memcheck` 0 errors

## Abstract

Running Inkling-2-Mini on a single 24 GB RTX 3090 hits three coupled limits in its shipping `SQ-20.strata` layout. The file occupies 18.02 GiB on disk, leaving 2.69 GiB of free VRAM for KV caches, streams 4.68 GB of weights per token across 48 recurrent layer visits (103.05 tok/s plain CUDA-Graph decode; 81.4 tok/s on MIT Strata), and suffers a net slowdown when speculating on high-entropy prose (91.47 vs 99.73 tok/s plain) because verifying M tokens fans out across 128 sparse experts.

We implement and evaluate three coordinated changes in Eureka Engine: (1) Eureka Quantization (`EUQ-LoopMix`), a sensitivity-tiered `.eukc v1` cartridge layout with online zero-overhead Block-FWHT-64 (Fast Walsh-Hadamard Transform) rotation and in-flight SSE4.2 CRC32C checks; (2) tree-width control paired with a compressed `DSpark-EUQ` speculative drafter (0.620 ms live Tree-8); and (3) a 48-visit Minsky copy-on-write (CoW) paged runtime (`Paged-SWA-CoW`) covering 40 sliding-window visits, 8 global visits, and 3.66 MiB (3.83 MB) of ShortConv4 state. On the same five-prompt RTX 3090 harness, plain decode reaches 158.32 tok/s on `BALANCED` (90.62% Top-1 agreement vs SQ-20, 8.48 GiB free) and 162.71 tok/s on `TURBO` (10.20 GiB free); speculative decode reaches 228.09 tok/s on math, 224.70 tok/s on long code, and 163.51 tok/s on prose; 64 prefix-sharing sessions occupy 96.00 MiB of live KV with 3.80 us rollback. We also report two negative findings: widening speculation to Tree-16 drops math throughput from 228.09 to 189.67 tok/s despite higher acceptance, and untrained 4-layer self-drafting drops throughput to 56.11-70.25 tok/s. Full downstream benchmark suites (HumanEval, MATH) and multi-GPU scaling remain unmeasured.

---

## 1. Baselines on a single RTX 3090

Throughput claims mean little without an anchored baseline on the same GPU. Inkling-2-Mini is a 26.4B-parameter sparse Mixture-of-Experts model with an unusual execution graph: 24 physical layers run for 48 logical visits per token because layers 6 through 17 execute three times in a recurrent core, routing each visit to 8 of 128 experts. On an RTX 3090 (23.56 GiB usable VRAM, 936.2 GB/s theoretical GDDR6X peak), every unbatched token streams weights through memory bandwidth rather than tensor-core FLOPs.

Numbers labeled Sourced come from published community 1x RTX 3090 reports with different quantizations and prompt suites and provide external context only: `llama.cpp` (~10 GiB GGUF) runs 77-131 tok/s plain and 183-231 tok/s drafted, while `vLLM` (1x 3090 overlay) runs 100-140 tok/s plain and 130-242 tok/s with DSpark (333+ tok/s requires 2x 3090 TP2). Numbers labeled Measured ran on this exact RTX 3090 under dual GPU locks (with MIT Strata baselines recorded on an earlier three-prompt oracle harness on the same card). Throughout this report, batch-size-one single-token decode (`B = 1`) corresponds to verification width `M = 1`. Unmodified `Inkling-2-Mini-SQ-20.strata` leaves 2.69 GiB of VRAM free and decodes at 103.05 tok/s in M=1 CUDA-Graph mode (97.12 to 100.23 tok/s end-to-end across five prompts), while MIT Strata on the same card measures 79.3 to 81.4 tok/s plain and 65.8 to 101.7 tok/s with DSpark (Inkling's built-in lightweight speculative draft head) at Tree-8.

| Stack and cartridge | Grade | Size / Free (GiB) | Plain B=1 | Spec. Math | Spec. Code | Spec. Prose |
|---|---|---:|---:|---:|---:|---:|
| `llama.cpp` GGUF (community 1x 3090) | Sourced | ~10 / — | 77-131 | 183-231 (community draft, across domains) | — | — |
| `vLLM` 3090 overlay (1x 3090; 333+ is 2x TP2) | Sourced | varies | 100-140 | 130-242 (DSpark single 3090, across domains) | — | — |
| MIT Strata `SQ-20.strata` (local ref) | Measured | 18.02 / — | 81.4 | 69.5 | 101.7 | 65.8 |
| MIT Strata `SQ-10.strata` (local ref) | Measured | 9.75 / — | 100.0 | 112.0 | 125.2 | 81.1 |
| Eureka unmodified `SQ-20.strata` | Measured | 18.02 / 2.69 | 103.05 | 134.17 | 152.38 | 91.47 |
| Eureka `EUQ-LoopMix-QUALITY.eukc` | Measured | 12.61 / 8.45 | 154.18 | 209.18 | 209.23 | 138.95 |
| Eureka `EUQ-LoopMix-BALANCED.eukc` | Measured | 12.49 / 8.48 | 158.32 | 228.09 | 207.14 | 140.89 |
| Eureka `EUQ-LoopMix-TURBO.eukc` | Measured | 10.86 / 10.20 | 162.71 | 212.90 | 224.70 | 163.51 |

*(Plain B=1 prose outperforms speculative prose on SQ-20, QUALITY, and BALANCED; TURBO Tree-5 flips prose to a speculative win.)*

Three operational defects show up in the baseline rows. First, `SQ-20.strata` consumes 18.02 GiB for weights alone (16-bit BF16 attention trunk and unembed, 8-bit MX8 late experts, 4.5-bit SF4 early experts), starving multi-session KV memory down to 2.69 GiB. Second, short prompt prefill (44 to 52 tokens) stalls at 314.7 to 321.7 tok/s before crossing the engine's batched prefill threshold (at 75 tokens on `code_long_256`, `SQ-20` jumps to 999.9 tok/s vs 1,280.2 tok/s on `TURBO`). Third, speculative decoding on `SQ-20` loses speed on prose (91.47 tok/s vs 99.73 tok/s plain) because verifying even five draft tokens triggers too many unique experts per layer.

---

## 2. Looped-core sensitivity and EUQ-LoopMix

The naive fix for an 18.02 GiB weight file is uniform aggressive quantization, which is what `SQ-10.strata` does using unrotated 3.19-bit (`S3_K`) and 2.19-bit (`S2_K`) superblocks. That cuts disk size to 9.75 GiB (10.47 GB), but on a looped architecture uniform low-bit quantization damages logits far worse than on a flat stack. Because physical layers 6 through 17 execute three times per token, they carry 36 of the 48 visits (75% of active traffic) and feed their own quantization error back through the residual stream twice.

To measure this effect directly, we propagated 64 real embedded hidden states from `SQ-20.strata` through the four-stage recurrence chain (`L00` once, `L10` three times, `L20` once, `L23` once) into exact BF16 unembed logits (`V = 201,024`). Quantizing early outer layer `L00` with 2.75 bpw `EUQ-Q2.5H` produced a mean KL divergence of 0.02822 (90.62% Top-1). Applying the exact same 2.75 bpw format to the 3x looped core layer `L10` raised mean KL divergence to 0.18611, a 6.59x amplification. Even 3.25 bpw `EUQ-Q3H` amplified KL by 6.11x inside the core (0.09422 vs 0.01542), whereas 4.25 bpw `EUQ-LM4` held core KL to 0.02231.

### 2.1 Zero-overhead Block-FWHT-64 and aligned codebooks

Quantizing non-power-of-two dimensions (`K = 2304, 1152, 3072`) without rotation leaves heavy-tailed channels that force wide quantization scales. In `quant/euq_inkling_repack.c` and `host/llb_inkling_euq.cuh`, we apply a deterministic Rademacher Block-FWHT-64 (64-element Fast Walsh-Hadamard Transform) offline to weights and online to activations inside a zero-shared-memory (0-SMEM) warp butterfly. On RTX 3090 at `K = 2304`, `euq_fwht64_q8_1_kernel` takes 0.0031 ms, matching unrotated activation quantization (0.0031 ms, 0.0000 ms overhead). Because Block-FWHT-64 Gaussianizes weight blocks (reducing Inkling unembed kurtosis from 5.48 to 3.05), two 4-bit kernels cover the high-sensitivity tiers: `EUQ-LM4` (group size 64, 4.25 bpw) decodes a 16-level Max-Lloyd Gaussian codebook in four registers using zero shared memory via PTX byte-permute (`PRMT`) instructions (21.53 dB Signal-to-Quantization-Noise Ratio, SQNR, at 799.3 GB/s), while `EUQ-H4` (4.25 bpw at `G64`; 4.125 bpw at group size 128, `G128`) pre-packs byte lanes directly for 4-way INT8 dot-product (`dp4a.s32.s32`) and INT8 Tensor-Core matrix multiply-accumulate (`m16n8k32.s8` IMMA) without permute transposes (835.5 GB/s at `G128`, 98.2% of BF16 GDDR6X bandwidth).

Sub-4-bit tiers use 100% 16-byte-aligned split planes rather than misaligned superblocks. `EUQ-Q3H` (3.25 bpw) decodes four 3-bit Max-Lloyd levels in one `PRMT` instruction at 742.6 GB/s (beating `.strata S3_K` by 2.0 to 6.9 dB and 131 GB/s). `EUQ-Q2.5H` (2.75 bpw) pairs adjacent weights under a 1-bit inner/outer Gaussian zone selector and runs at 715.0 GB/s, restricted strictly to 1x-visited early outer MoE down-projections (`DN`; paired Gate+Up projections are `GU`) in `BALANCED`. Embeddings, norms, controllers, ShortConv4 filters, MoE routers, and DSpark weights remain verbatim lossless, and the unembed matrix uses `EUQ-LM4` (21.54 dB SQNR in `llm_euq_report.md`).

### 2.2 Fail-closed cartridge loading and in-flight CRC32C

Our loader in `host/llb_inkling.h` validates every parsed dimension, plane byte count, and `meta.tokenizer_json` boundary before allocation or device copies, and streams the tensor arena through pinned host buffers while computing hardware SSE4.2 CRC32C in flight overlapped with asynchronous H2D DMA. Loading and CRC-verifying the entire 12.49 GiB `BALANCED.eukc` cartridge takes 6.63 s (faster than `SQ-20.strata` at 9.96 s without payload CRC). Crafted malformed files with out-of-bounds tokenizer sizes, zero block sizes, undersized planes, or a single flipped bit in tensor 0 all fail closed with exit code 1 and zero crashes.

Across the three tiers, `EUQ-LoopMix` raises short prompt prefill (44 to 52 tokens) from 314.7-321.7 tok/s on `SQ-20` to 1,011-1,089 tok/s on `BALANCED` (3.2x to 3.4x faster) and 1,068-1,139 tok/s on `TURBO` (3.4x to 3.6x faster), while raising plain M=1 CUDA-Graph decode from 103.05 tok/s to 154.18 (`QUALITY`), 158.32 (`BALANCED`), and 162.71 tok/s (`TURBO`).

---

## 3. MoE expert fanout, DSpark-EUQ, and 4L

A common assumption from dense models is that widening a speculative verification tree always helps until compute saturates. On Inkling-2-Mini, the data shows the opposite. On `BALANCED math_128`, widening DSpark from Tree-8 to Tree-16 raises mean accepted tokens per step from 3.735 to 4.097, yet net throughput drops by 16.8% from 228.09 tok/s down to 189.67 tok/s. Every one of the five prompts slows down under Tree-16 across all three EUQ tiers.

The cause is sparse MoE expert fanout. Each visit routes every token to `k = 8` of `E = 128` experts. On a 128-expert MoE, verifying `M` tokens activates the union of their routed expert sets. Under independent uniform routing, the expected number of unique experts loaded per visit follows a coupon-collector bound:

```text
E_active(M) <= E * (1 - (1 - k / E)^M)
  [E = 128, k = 8: M=1 -> 8.0, M=5 -> 35.3, M=8 -> 51.6, M=16 -> 82.4]
```

Coherent draft trees share some experts across sibling tokens, so real fanout sits below the independent upper bound, yet verify latency still climbs steeply with `M`. On `BALANCED.eukc`, isolated verify time rises from 6.316 ms at `M = 1` to 12.140 ms at `M = 5`, 14.467 ms at `M = 8`, and 20.312 ms at `M = 16` (on `TURBO.eukc`: 6.146, 11.697, 13.747, and 19.123 ms). Net speculative throughput is governed by the step ratio:

```text
T_spec(M) = 1000 * alpha(M) / (t_draft(M) + t_verify(M) + t_commit)
  beats plain M=1 iff alpha(M) > alpha*(M) = (t_draft + t_verify + t_commit) / t_M1
```

On `BALANCED prose_128 Tree-5`, break-even requires `alpha* = (0.623 + 13.543 + 0.137) / 6.627 = 2.16`; measured acceptance is 2.016, so speculation trails plain decode (140.88 vs 150.90 tok/s). On `TURBO prose_128 Tree-5`, lower weight traffic brings verify time down to 12.941 ms (`alpha* = 2.15`) while measured acceptance reaches 2.250, flipping prose into a net win at 163.51 tok/s (128/128 bit-exact, +78.8% above `SQ-20` speculative 91.47 tok/s and 2.48x MIT Strata `SQ-20` prose 65.8 tok/s). For `BALANCED math_128`, Tree-8 hits `alpha = 3.735` against a 16.364 ms step (0.620 ms draft + 15.556 ms verify + 0.188 ms commit; live verify rises to 20.782 ms at Tree-16), delivering 228.09 tok/s (step formula predicts 228.25 tok/s, 0.07% error).

### 3.1 DSpark-EUQ drafting latency vs candidate quality

In `host/llb_inkling_dspark_euq.cuh`, we compress Inkling's native DSpark draft head and its 200K vocabulary screening step onto GPU-resident graphs with zero host synchronization. In isolated RTX 3090 microbenchmarks (`tests/test_inkling_4l_dspark.c`), 1-bit `Q1H` screening drafts an 8-token block in 0.399 ms (beating MIT Strata's 0.45 ms RTX 5090 target on an older GPU), while 2-bit `Q2H` runs in 0.462 ms. End-to-end on real prompts, however, `Q1H` loses 0.07 to 0.67 accepted tokens relative to `Q2H` across all 15 tier-by-prompt Tree-8 cells (195.21 vs 228.09 tok/s on `BALANCED math_128`), whereas live `Q2H` costs 0.620 to 0.662 ms (0.620 to 0.640 ms on 128-token prompts, over 3x faster than MIT Strata's 1.89 to 2.00 ms on RTX 3090) and beats `Q1H` on every prompt. Comparing against exact 8-bit `Q8` screening (0.770 to 0.809 ms live), `Q2H` wins on `BALANCED math_128` (228.09 tok/s) and `TURBO prose_128` (163.51 tok/s), while `Q8` wins 10 of 15 tier-by-prompt cells overall (most code prompts, adding +0.07 to +0.41 accepted tokens on Tree-5), yielding our 224.70 tok/s `code_long_256` and 218.01 tok/s `code_binsearch_128` peaks on `TURBO Tree-5`.

### 3.2 Negative result: untrained 4-layer KV-borrowing self-drafting

In `host/llb_inkling_4l_spec.h`, we also implemented zero-extra-KV 4-layer drafting (`draft_4l_k4`, generating `k = 4` draft tokens for `M = 5` verification) supporting both a trained assistant head (Mode B1) and a zero-extra-weight self-drafter running early layers plus the final exit layer (Mode B2). Because Inkling-2-Mini ships without a trained 4-layer head, we benchmarked Mode B2 directly. Across all five prompts and all three EUQ tiers, untrained 4L self-drafting achieved only 1.016 to 1.215 accepted tokens per step while spending 3.27 to 3.44 ms drafting and 13.09 to 15.01 ms verifying, cutting throughput to 56.11-70.25 tok/s (~0.42x of plain decode). Commit overhead was 41.7 to 47.0 us; the failure is strictly representational because skipping the 36 looped-core visits breaks next-token alignment without a trained projection head.

---

## 4. 48-visit Minsky Paged-SWA-CoW rollback

Speculative decoding and multi-branch agent serving both require fast state rollback and multi-session KV sharing. On Inkling-2-Mini, the 48 visits split into three distinct structures: 40 sliding-window attention visits (`win = 1024`), 8 global attention visits (visits 5, 11, 17, 23, 29, 35, 41, and 47), and 48 per-visit ShortConv4 recurrent buffers (width-4 causal convolution requires 3 history slots per visit: `48 x 3 x 6656 x 4 B = 3,833,856 B = 3.66 MiB`, or 3.83 MB decimal).

Naively duplicating KV state for 64 concurrent sessions requires 6,144.00 MiB of KV VRAM alone, which cannot fit inside `SQ-20.strata`'s 2.69 GiB free budget. Freeing 8.48 GiB via `BALANCED.eukc` opens the headroom, and `host/llb_inkling_minsky.h` eliminates duplication by separating the 40 sliding-window ring page tables from the 8 unbounded global page tables under copy-on-write reference counts, paired with a compact ShortConv4 checkpoint stack for O(1) rollback.

Measured directly inside `bench_inkling_peak` on live `BALANCED.eukc` weights, all 64 slots allocate cleanly (64/64), consume 96.00 MiB of live KV plus 3.66 MiB of ShortConv4 state (98.44% CoW reduction vs 6,144.00 MiB virtual), and leave 7.86 GiB of VRAM free (down 54 MiB from the 7.91 GiB pre-Minsky baseline, which already held the runtime's default single-slot KV allocation). Forking a session takes 10.51 us, pushing a rollback checkpoint takes 0.08 us, rolling back takes 3.80 us, and real-model differential checks after rollback match 100/100 tokens with `0.00e+00` maximum logit error. Note the boundary condition: 98.44% reduction applies to prefix-sharing workloads; 64 completely disjoint conversations with zero shared prefix pages receive 0% CoW deduplication and require host-tier paging or fewer active slots.

---

## 5. Full five-prompt scoreboard and limits

Every `plain_b1` trajectory across all three EUQ cartridges (15 of 15 runs) is 100% self-deterministic. Relative to `SQ-20.strata` across 64 positions, `BALANCED.eukc` achieves the highest Top-1 agreement at 90.62% (58/64, mean KL 0.2153, cosine 0.9676), `QUALITY.eukc` records the lowest mean KL at 0.2094 (87.50% Top-1, cosine 0.9679), and `TURBO.eukc` trades higher KL (0.3018, 87.50% Top-1, cosine 0.9457) for 10.20 GiB free VRAM and top speed on code and prose.

| Cartridge / mode | `code_128` | `math_128` | `prose_128` | `code_long_256` | `code_binsearch_128` |
|---|---:|---:|---:|---:|---:|
| `SQ-20` `plain_b1` | 100.19 | 100.23 | 99.73 | 97.12 | 99.82 |
| `SQ-20` `dspark_q8_t8` | 113.21 | 125.69 | 85.28 | 100.94 | 127.82 |
| `SQ-20` `dspark_q8_t5` | 126.11 | 134.17 | 91.47 | 119.57 | 152.38 |
| `QUALITY` `plain_b1` | 149.98 | 150.07 | 149.51 | 143.37 | 149.72 |
| `QUALITY` `dspark_q8_t5` | 172.23 | 198.00 | 124.77 | 160.03 | 209.23 |
| `QUALITY` `dspark_euq_t5_q2h` | 166.16 | 209.18 | 138.95 | 153.10 | 196.85 |
| `QUALITY` `dspark_euq_t16_q2h` | 117.93 | 158.44 | 100.04 | 111.52 | 156.48 |
| `QUALITY` `draft_4l_k4` (untrained) | 58.70 | 63.55 | 56.11 | 61.27 | 63.04 |
| `BALANCED` `plain_b1` | 151.43 | 151.62 | 150.90 | 144.54 | 151.07 |
| `BALANCED` `dspark_q8_t5` | 174.16 | 215.84 | 140.89 | 201.49 | 207.14 |
| `BALANCED` `dspark_euq_t5_q2h` | 166.83 | 213.56 | 140.88 | 192.24 | 196.67 |
| `BALANCED` `dspark_euq_t8_q2h` | 153.95 | 228.09 | 133.28 | 181.21 | 191.12 |
| `BALANCED` `dspark_euq_t16_q2h` | 120.55 | 189.67 | 108.85 | 146.39 | 160.60 |
| `BALANCED` `draft_4l_k4` (untrained) | 60.30 | 67.56 | 57.98 | 61.95 | 62.38 |
| `TURBO` `plain_b1` | 157.13 | 157.29 | 156.43 | 149.55 | 156.49 |
| `TURBO` `dspark_q8_t5` | 170.20 | 212.90 | 150.89 | 224.70 | 218.01 |
| `TURBO` `dspark_euq_t5_q2h` | 176.03 | 202.77 | 163.51 | 199.08 | 216.43 |
| `TURBO` `dspark_euq_t16_q2h` | 124.84 | 159.30 | 118.77 | 155.93 | 165.62 |
| `TURBO` `draft_4l_k4` (untrained) | 65.02 | 69.63 | 64.29 | 70.25 | 65.14 |

### 5.1 1-ULP IMMA-vs-DP4A tie divergence and `--verify-exact`

In greedy decoding, fast `M > 1` `m16n8k32.s8` IMMA verification and `M = 1` DP4A plain decode accumulate FP32 sums in slightly different orders. Single-kernel parity stays within `7.15e-7`, yet on `BALANCED prose_128` a `3.7e-9` rounding delta flips one of 2,304 block-quantized 8-bit activation (`Q8_1`, hidden size `H = 2,304`) bins by +/-1 at a near-tie logit pair, causing trajectories to diverge at token 14/128 (similarly at 147/256 on `TURBO code_long_256` and 127/128 on `TURBO code_binsearch_128`). We confirmed zero memory errors with `compute-sanitizer` and wired `--verify-exact` in `host/llb_inkling.h` to verify each tree node via the exact `M = 1` DP4A path. Under `--verify-exact`, `BALANCED prose_128` matches plain decode 128/128 bit-exact (empty `diff -u`).

### 5.2 Known boundaries and unmeasured scope

Four regime boundaries govern deployment. First, when high-entropy prompts drop acceptance below `alpha*` (about 2.16 on `BALANCED Tree-5`), disable speculation or switch to `TURBO Tree-5`. Second, avoid `Tree-16` on sparse 128-expert MoE models where fanout outpaces acceptance. Third, Minsky CoW saves 98.44% only on shared prefixes; completely disjoint sessions require host-tier paging. Fourth, our fidelity checks measure 64-position logit KL, cosine similarity, Top-1 agreement against `SQ-20.strata`, and greedy trajectory parity; full downstream evaluations (HumanEval, GSM8K, MATH) and multi-GPU tensor parallelism remain unmeasured.

---

## 6. Reproducibility, sources, and receipts

All 117 production CUDA kernels across six architectures (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, and `sm_120`, totaling 702 `nvcc` compilations) compile with 0 B local stack and 0 B register spills. Independent post-edit verification passed Clang-21 `-Wall -Wextra -Werror` across all six binaries, CPU ASan/UBSan/LSan (994/994 Minsky unit checks, 0 EUQ failures), `cppcheck --error-exitcode=1` across all eight source files, and `compute-sanitizer --tool memcheck` with 0 errors across plain, Tree-8, Tree-16 verify, 4L, and 64-slot Minsky paths.

```bash
# 1. Repack SQ-20.strata into BALANCED.eukc (CRC32C-verified .eukc v1)
./euq_inkling_repack --tier balanced \
  Inkling-2-Mini-SQ-20.strata Inkling-2-Mini-EUQ-LoopMix-BALANCED.eukc

# 2. Run the paired 4-cartridge x 5-prompt x 3-rep RTX 3090 suite + live 64-slot Minsky
flock -w 60 /tmp/bend-bench.lock flock -w 60 /tmp/llb-gpu-bench.lock \
  ./bench_inkling_peak --reps 3 --models-dir /var/tmp/inkling-peak-models \
  --out-json receipts/inkling-peak/peak_results.json

# 3. Verify strict bit-exact greedy parity on BALANCED prose_128
./ink_cli --inkling Inkling-2-Mini-EUQ-LoopMix-BALANCED.eukc \
  --dspark-euq --dspark-tree --dspark-tree-n 8 --verify-exact -n 128
```

Primary sources and receipts:
1. `receipts/inkling-peak/peak_results.json` and `receipts/inkling-peak/peak_verbatim.txt` (post-audit 5-prompt x 3-rep RTX 3090 measurements and live 64-slot Minsky CoW verification, December 22, 2026).
2. `receipts/quant-research/llm_euq_report.md` (real-weight 3x looped-core 6.59x KL sensitivity sweep, online Block-FWHT-64 0.0031 ms timing, and Shape D 835.5 GB/s bandwidth measurements).
3. `receipts/CAMPAIGN_CHRONICLE.md` (locally measured MIT Strata RTX 3090 reference baselines: `SQ-20` 81.4 plain / 65.8-101.7 Tree-8; `SQ-10` 100.0 plain / 81.1-125.2 Tree-8).
4. `docs/inkling_peak_claims.json` (machine-checked claims register, competing hypotheses, regime kill-switches, and numerical model checks).
5. External community context (surveyed December 22, 2026): `llama.cpp` single-3090 GGUF reports (77-131 plain, 183-231 drafted), `vLLM` 3090 overlay reports (100-140 plain, 130-242 DSpark; 333+ on 2x 3090 TP2), and MIT Strata RTX 5090 release notes (~198.9-250 tok/s, 0.45 ms draft target).
