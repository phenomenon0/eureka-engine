# VERIFICATION_REPORT.md — Minsky Register Runtime (D1, D2, Combined 1+2, Real Tasks & 4K–128K Sweep)

**Date:** 2026-12-14
**Branch:** `feat/minsky-register-runtime` (base commit `be9e4c920b04722d7753c90700281749b740594a`)
**PREREG Hash:** `c12ac8ceab04d3da516f1017097d05c2bdc8b103ba2d6194a013129150649721` (`sha256sum -c receipts/minsky-register/PREREG.sha256`: **OK**)
**Hardware & Model:** NVIDIA GeForce RTX 3090 (`sm_86`, 24.5 GiB VRAM), `Qwen4-35B-A3B-UD-IQ2_M` (`40/40` VRAM layers, `0` overflow, PLE NVMe+LRU `0` VRAM, identical `kv=f16` across all points)
**Final Verdict (Verdict Gates v2):** **PASS** (Unanimous sign-off: `@qa-verifier` PASS, `@socratic-critic` CONFIRMED PASS, `@js-socratic-tutor` PASSED `86%`, all 7 pillars `>= 4/5`)

---

## 1. Gate-by-Gate Verification Matrix

| Gate (Frozen `PREREG.md`) | Threshold | Measured Result | Receipt | Status |
|---|---|---|---|---|
| **D1 CPU Sanitizers & Valgrind** | 100% PASS, 0 leaks, 0 UB | `2,575/2,575` PASS (Clang ASan+UBSan `-Werror`, Clang UBSan+IntSan, GCC `-Werror`, Valgrind `0` leaks) | `d1_receipt.json`, `d2_receipt.json` | **PASS** |
| **D1 Bit-Exact Continuation (`--exact` & `--fast`)** | `32/32` tokens, `max_abs <= 1e-5` across `dense_127` + `sparse_2113`, VRAM + HOST | **8/8 cases:** `32/32` tokens, **`max_abs_logit_diff = 0.0`**, `cosine = 1.000000000000` (plus depth-2 nested & all-4 `pos%4` remainders `0.0` diff!) | `d1_receipt.log`, `d2_receipt.log` | **PASS** |
| **D1 CUDA Memcheck** | `0` errors (dense & sparse) | **`0` errors** on `--minsky-smoke-d1` AND independent sparse `q4_idx_score_topk`/`_dpos` (`pos=2053`) | `d1_receipt.log`, `d2_receipt.log` | **PASS** |
| **D1 8-Turn AB/BA (`16K`)** | Peak KV `>= 3.0×`, `push+pop <= 2.0 ms` (VRAM) / `<= 20.0 ms` (HOST), speedup `> +1.0%` | Peak KV **`4.73×`** (`14,848 → 3,136`); VRAM: `0.919 ms`, late `tg` **`+34.08%`** CI90 `[+33.26%, +34.29%]`, wall **`+15.38%`** CI90 `[+14.51%, +15.41%]`; HOST: `5.400 ms`, late `tg` **`+34.30%`**, wall **`+14.67%`** | `d1_receipt.json`, `d1_receipt.log` | **PASS** |
| **D2 CPU Sanitizers & Valgrind** | 100% PASS, 0 leaks, 0 UB | `1,200/1,200` PASS across Clang ASan+UBSan (`-Wshadow -Wshorten-64-to-32 -Werror`), Clang IntSan, GCC `-Werror`, Valgrind `0` leaks | `d2_receipt.json`, `d2_receipt.log` | **PASS** |
| **D2 Batched Sync Equivalence (`--exact` & `--fast`)** | `--exact` `cos >= 0.99999`, `KL < 1e-4`, `100%` JSON & `DECJZ` | `--exact`: **12/12 PASS** (`9/9` spans `k=4..32` dense/sparse/cross2048 `cos >= 0.9999999994, KL <= 4.17e-10`; `d2_n8` **`423/423` exact match**, `KL = 4.91e-9`; `d2_n2` `54/54`); `--fast`: **12/12 PASS** (`9/9` spans top-1, `100%` JSON/`DECJZ`); Integrative `NESTED_CROSS2048`: **`32/32`, `0.0` diff** in both modes | `d2_receipt.json`, `d2_receipt.log` | **PASS** |
| **D2 CUDA Memcheck** | `0` errors | **`0` errors** on `--minsky-smoke-d2` (final binary) | `d2_receipt.log` | **PASS** |
| **D2 5-Round AB/BA (`slot_budget=38`)** | GPU calls `>= 20%` cut, eff `tok/s >= +10.0%`, CI90 `> +1.0%` | GPU calls **`-30.05%`** (`376 → 263`), eff `tok/s` **`+30.12%`** CI90 `[+29.06%, +31.01%]` (`161.76 → 210.05 tok/s`), wall **`+24.49%`** CI90 `[+23.48%, +25.34%]`, `all_valid = 1` | `d2_receipt.json`, `d2_receipt.log` | **PASS** |
| **Combined D1+D2 5-Round AB/BA** | Paired AB/BA receipts, `100%` valid JSON | Wall **`+28.09%`** CI90 `[+27.18%, +29.48%]`, eff `tok/s` **`+66.15%`** CI90 `[+64.51%, +68.17%]`, Peak KV **`4.04×`** (`14,172 → 3,504`, final `1,988`), GPU calls **`-34.48%`**, `8/8` valid | `combined_receipt.json`, `combined_receipt.log` | **PASS** |
| **Amendment 1: Real Varied Tasks A–D** | Real tokenized repo files/docs, `100%` valid JSON & spill recall | **Task A (6 C headers):** `+40.88%` wall, `3.92×` KV, `-47.22%` calls (`6/6` valid). **Task B (6 doc chunks):** `+41.16%` wall, `4.69×` KV, `-39.80%` calls (`6/6` valid). **Task C (tool/exact-6/budget):** `+41.93%` / `+47.44%` / `-69.23%` calls (`100%` valid). **Task D (Spill Recovery):** `UNKNOWN` without `LOAD` → `CANARY-EUREKA-7F4B-9471` verbatim with `LOAD(R[5])`. | `real_tasks_receipt.json`, `real_tasks_receipt.log` | **PASS** |
| **Amendment 1: 4K → 128K Long-KV Sweep** | 5-round AB/BA per point, `40/40 VRAM (0 overflow)`, `100%` valid | Scales monotonically (`4K → 16K → 32K → 64K → 128K`) to **`+140.57%` (`2.41×`)** wall CI90 `[+139.74%, +141.77%]`, **`29.75×` KV** (`126,775 → 4,262` tok; `3,249.9 → 173.5 MiB` `-94.7%`), **`6.93×` late `tok/s`** (`29.7 → 205.9 tok/s`), **`-41.59%` calls** at `128K` (`3,730.6 MiB` free VRAM). | `kv_sweep_receipt.json`, `kv_sweep_receipt.log` | **PASS** |

---

## 2. Long-KV Scaling Curve (`4K → 128K`, Identical `f16` KV, `40/40` VRAM, 5-Round AB/BA)

| Target Context | Tier | Flat Peak KV (VRAM) | Combined Peak KV (VRAM*) | KV Cut | Late `tok/s` (Flat → D1 → Comb) | D1 Wall Speedup | Combined Wall Speedup (CI90) | GPU Calls Cut |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **4,096** | VRAM | 3,864 (`99.05 MiB`) | 1,437 (`101.09 MiB`*) | 2.69× | `132.7 → 160.5 → 245.1` | `+5.76%` | **`+33.72%`** `[+32.62%, +34.46%]` | `-41.21%` |
| **4,096** | HOST | 3,864 (`99.05 MiB`) | 1,437 (`36.84 MiB`) | 2.69× | `133.2 → 159.9 → 243.7` | `+4.98%` | **`+31.35%`** `[+31.00%, +32.06%]` | `-41.21%` |
| **16,384** | VRAM | 15,920 (`408.08 MiB`) | 2,638 (`131.88 MiB`) | 6.03× | `98.3 → 137.6 → 225.6` | `+14.01%` | **`+38.63%`** `[+37.77%, +39.26%]` | `-46.72%` |
| **32,768** | VRAM | 31,845 (`816.28 MiB`) | 2,942 (`139.67 MiB`) | 10.82× | `74.1 → 135.9 → 214.7` | `+28.02%` | **`+54.44%`** `[+54.15%, +54.72%]` | `-42.49%` |
| **65,536** | VRAM | 64,228 (`1,646.47 MiB`) | 3,486 (`153.62 MiB`) | 18.42× | `49.2 → 133.4 → 211.6` | `+62.17%` | **`+95.28%`** `[+94.76%, +95.34%]` | `-45.52%` |
| **131,072** | VRAM | 126,775 (`3,249.85 MiB`) | 4,262 (`173.51 MiB`) | **29.75×** | `29.7 → 130.0 → 205.9` (**6.93×**) | **`+104.63%`** | **`+140.57%`** `[+139.74%, +141.77%]` | `-41.59%` |

*\*VRAM column includes the `64.25 MiB` VRAM stack snapshot (`0 MiB` extra VRAM for HOST tier).*

---

## 3. Socratic Hardening Audit & Head-to-Head A/B Test: Jane Street `socratic-tutor` vs. Standard Critic

We ran a **blinded head-to-head A/B evaluation** across two full critique → hardening → confirmation passes:
- **Arm A (`@socratic-critic`):** Standard adversarial code/systems critic.
- **Arm B (`@js-socratic-tutor`):** Jane Street's `socratic-tutor` (`janestreet/agent_skills`, installed globally at `~/.agents/skills/socratic-tutor/SKILL.md`), applying its 0–5 ASCII Mastery Map, strict "2+ independent checks, no flattery" rule, Devil's Advocate pressure testing, spaced review, and integrative final assessment.

### Side-by-Side Findings Breakdown
- **Caught by BOTH independently (4 critical issues):**
  1. `pos0 ∈ {2048, 2049, 2050}` CUDA Graph `ge_m1[2]` bug capturing dense $O(L)$ attention up to `128K` (`llb_qwen4.h:3461, 3992, 4277`).
  2. `q4_tok_encode` returning unclamped `n > out_cap` (OOB risk on large files).
  3. MTP `blk.40` unsnapshotted state (resolved via fail-closed guard in `q4_minsky_stack_init`).
  4. `out_logits_h != NULL` disabling `ge_m1` CUDA Graph and `Q6_K_BP3`.
- **Uniquely caught by Jane Street `socratic-tutor` (Arm B — 9 defects + mathematical proof + integrative test):**
  - `DECJZ` budget off-by-one before stop-token check; non-transactional VM mutation on jump-buffer overflow; uninitialized `piece[256]` stack UB; silent `" ok"` corruption injection; missing `sync_on_halt` contract for non-popping continuations; blind post-divergence logit comparison; `commit_cap=16` truncating summaries before `"summary"`; unchecked return codes / `malloc`s; honest `4K` VRAM crossover math (`99.1 → 101.1 MiB` VRAM vs `36.8 MiB` HOST); Devil's Advocate `Q5.2` proof showing `idx_pool_cache[b_partial]` is strictly redundant under current kernels; and the multi-pillar `NESTED_CROSS2048` integrative stress test.
  - **Skill Map Progression:** `37%` (Pass 1) → **`86%`** (Pass 2, all 7 pillars `>= 4/5`; 2 pillars at `5/5` mastery, 5 held strictly at `4/5` with explicit non-flattery notes).
- **Uniquely caught by Standard Adversarial Critic (Arm A — 6 systems/benchmark/receipt issues):**
  - `q4_impl_idx_score_topk` uniform `gt_cnt` `3 → 2` barrier reduction + Pass-1 early exit for fair 128K flat timing; `d_idx_scores` (`128 MiB`) missing from `MMAX` VRAM headroom check; `parse_special=0` preventing literal `"<|im_start|>"` inside repo headers from splitting prompts; Task D Spill-on-Pop Cache-Miss Needle Recovery confound; paired vs unpaired median consistency; and same-binary `d2_receipt.log` traceability (`slot_budget=38`).
- **A/B Verdict:** Jane Street's `socratic-tutor` **genuinely adds high-value rigor** beyond a normal critic (especially invariant-pillar decomposition, refusing happy-path passes, Devil's Advocate proofs, and integrative multi-pillar tests), while a direct systems/kernel critic has lower turn overhead and stronger CUDA micro-arch / benchmark-confound instincts. **Best practice:** use **Jane Street `socratic-tutor` for deep learning, first-principles breakdown, and invariant-matrix verification** alongside a **direct systems critic for kernel/benchmark/receipt checks**.

---

## 4. Honest Non-Blocking Caveats & Residual Observations
1. **Conservative `--fast` token counts:** Under `--fast`, MoE top-8 routing sensitivity caused candidate arms to generate slightly *more* tokens on `d2_n8` (`393` vs `376`, `+17` tokens) and `128K` (`3,341` vs `3,287`, `+54` tokens) — making the measured wall-time speedups (`+24.49%` D2, `+140.57%` 128K) slightly conservative while `--exact` stayed `423/423` bit-identical (`KL = 4.91e-9`).
2. **Task B greedy 2-bit repetition:** In `real_tasks_receipt.log`, Task B chunks 1–3 (`CAMPAIGN_CHRONICLE.md`) repeated Chunk 1's claim verbatim under `T=0` greedy 2-bit decoding (all 6 turns 100% valid JSON/`DECJZ`; Task A code audit, Task C2 exact-6 facts, and Task D canary recall all produced distinct accurate outputs).
3. **Single-shot vs 5-round AB/BA:** Real Tasks A–D (`real_tasks_receipt.json`) are single-shot semantic/validity runs; all headline speedup numbers (D1, D2, Combined, and all 6 `4K–128K` KV-sweep points) are full 5-round interleaved AB/BA runs with exact $5^5=3,125$ CI90s.
4. **Future hardening backlog (non-blocking):** `llb_minsky_spill_load` returns interior arena pointers (consider a copy-out API if callers ever hold pointers across subsequent pushes); full MTP `blk.40` snapshotting if MTP + stack-frame folding are combined later.

---

## 5. Phase 3 Publication Ceiling Verification (Amendment 2, `PREREG.sha256`: `1e62ad0c890acb9f...`)

**Phase 3 Sign-Off:** `@qa-auditor` **PASS** (`#62`, `0` blocking defects) · `@socratic-examiner` **PASSED** (`#63`, **`91%`**, `9/9` pillars `>= 4/5`, `5` pillars at `5/5` Mastery, Integrative Final Assessment PASS).

| Phase 3 Gate (`PREREG.md` §6–§8 + 9B) | Measured Result | Receipt | Status |
|---|---|---|---|
| **Leg 1 CUDA Kernels & Sanitizers** | `3,203/3,203` (`test_minsky_reg.c`) + `1,200/1,200` (`test_minsky_jump.c`) PASS across 4 toolchains + Valgrind (`0` leaks); independent `compute-sanitizer --tool memcheck --minsky-smoke-compress` = **`0` errors**; `GPU-vs-CPU = 0.0` diff. | `leg1_compress_receipt.{json,log}` | **PASS** |
| **Leg 1 Compression Speed & Fidelity** | `FP16`: `32.38 MiB` (`1.98×`), `0.302 ms` VRAM (`+89.3%` faster than FP32). `Q8_0`: **`18.32 MiB` (`3.51×`)**, **`0.313 ms` VRAM (`+83.0%` faster)**, `3.30 ms` HOST (`0` VRAM, `-71.5%` RAM). `--exact` sparse `Q8_0` `step0_kl = 1.41e-6`, `seq4_hop_cross2048` `1.24e-5` (`32/32` AR & TF); `dense_127_vram_q8_0` MoE routing cliff `step0_kl = 2.59e-3` (`32/32` greedy, `PASS-EQUIV`, honestly disclosed). | `leg1_compress_receipt.{json,log}` | **PASS / PASS-EQUIV** |
| **Leg 1 Max Concurrent Agents (Real `cuMemAlloc`, 0 OOM)** | `UD-IQ4_XS` (`40/40` VRAM, `212 tok/s`, `2.03 GiB` free): Flat-64K `1`, Flat-32K `2`, FP32 `25` (OOM @ 32), FP16 `50` (OOM @ 64), **`Q8_0 = 85` slot / `99` slab** (`42.5×–85×`, only VRAM format fitting `K=64`!). `UD-IQ2_M`: **`345` slot / `382` slab** `Q8_0`. `HOST-Q8_0`: **`857`** in `16.7 GiB` available RAM; Tier-2 NVMe: `57,244/TiB` (`52,063/TB`). | `leg1_compress_receipt.{json,log}` | **PASS** |
| **Medium-9B Silicon Probe & Cross-Scale Theory** | `5/5` binary GGUF headers verified (`4B/9B/27B/35B-A3B`). Live RTX 3090 `Qwen3.5-9B-Q4_K_M` (`5.46 GiB`, `pp512 = 3,459.5` / `tg128 = 124.27 tok/s`): `Q8_0` **`14.25 MiB`** (`0.225 ms` = `4,446 switches/s`, `memcheck = 0 errors`, `L_crossover = 456 tok`), real `cuMemAlloc` **`973` slot / `1,093` slab** (`ctx=16K`, `324×–364×` vs Flat-128K `3`), `108–109` dedicated-4K-KV agents, `-72.06%` Host RAM (`1,724` in 24 GiB RAM), `73,584/TiB` NVMe. | `medium_9b_scaling_receipt.{json,log}` | **PASS** |
| **Leg 3 Native `/v1/minsky/*` HTTP API** | `0` warnings (`clang/gcc -Werror`), ASan+UBSan `--mock` `0` leaks/errors, **independent live RTX 3090 re-run (`UD-IQ4_XS`, `ctx=16384`) = `9/9` suites (`T1–T9`) PASS** (`32/32` FP32 rollback, HTTP spill recovery, `DECJZ` wrap-up, `-47.37%` D2 GPU calls @ `323.9 eff tok/s`, `q8_0` `19,207,168 B` `34/34` factual, OpenAI parity + `409 Conflict`, `0` orphans). | `leg3_http_receipt.{json,log}` | **PASS** |
| **Leg 2 Official AIME 2025 (30 Problems, 4-bit `UD-IQ4_XS`)** | Independent re-grading of all **`194` raw transcripts** = `0` bugs, `30/30` verbatim `A2[0]==A1` canary across `1,720` live HTTP calls. `A1 = 10/30` (`33.3%`, `18/30` trunc) → `B1 = 15/30` (`50.0%`, `+5/-0`, `0/12` cutoff harms) → `A2 = 15/30` (`50.0%`, `53/85` trunc, `6,357` KV, `883.57 s`) → **`B = 16/30` (`53.3%`, `0/79` trunc, `11/30` early exit, `2,256` KV = `2.82×` cut, `726.21 s` = `-17.81%` wall / `+21.67%` throughput, `25.03 ms` push+pop)**. Exact McNemar `B vs A1`: **`+20.0 pp`, `p = 0.03125`**; `B vs A2`: `+3.3 pp`, `p = 1.0`, wall CI95 `[+3.42 s, +7.10 s]`/prob. | `aime2025_receipt.{json,log}` | **PASS** |
| **Leg 2 Code Recall (12 Real Cross-File Questions)** | Independent re-grading of all `24` transcripts: **`12/12` vs `12/12`** (`100%` JSON), `2.37×` peak / `47.06×` resting KV cut, `-32.43%` calls, `Q05` spill causality verified, honest `-35.63%` wall speedup across 12 forced reloads (flat overflowed `ctx=16384`). | `code_recall_receipt.{json,log}` | **PASS** |
| **Plain-English Paper & Repo Hygiene** | `docs/MINSKY_REGISTER_PAPER_PLAIN_ENGLISH.md` (`438` lines): `86/86` automated raw-JSON cross-checks PASS, `0` pending markers, all 4 polish items applied (`#65`), `PREREG.sha256: OK`, `0` stray ELF binaries, `/home/omen/worktrees/eureka-platform` untouched. | `docs/MINSKY_REGISTER_PAPER_PLAIN_ENGLISH.md` | **PASS** |

---

## SUMMARY
Foundation (D1, D2, Combined 1+2, Real Tasks A–D, `4K → 128K` sweep) AND Phase 3 Publication Ceiling (Leg 1 `FP16`/`Q8_0` GDN compression & concurrency, Medium-9B silicon scaling & 3-tier RAM/NVMe hierarchy, Leg 3 native `/v1/minsky/*` HTTP API, Leg 2 official 30-problem AIME 2025 & 12-problem Code Recall exams on 4-bit `UD-IQ4_XS`, and finalized plain-English paper) are **independently verified PASS** (`@qa-auditor` PASS, `@socratic-examiner` PASSED `91%` with `9/9` pillars `>= 4/5`, `0` sanitizer/Valgrind/memcheck errors, `0` AIME re-grading bugs, `86/86` paper-vs-JSON checks matched).
