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

## SUMMARY
Both **Direction 1 (Stack-Frame / Register-Folded Agent Memory)** and **Direction 2 (Counter-Guarded Jump-Forward Decoding)** — plus their Combined runtime, Real Varied Tasks A–D, and full `4K → 128K` Long-KV Scaling Sweep — are **independently verified PASS** on RTX 3090 `Qwen4-35B-A3B` (`0` sanitizer/Valgrind/memcheck errors, `0.0` bit-exact D1 + nested cross-2048 parity, `423/423` `--exact` D2 parity, and **`2.41×` wall speedup / `29.75×` peak KV reduction / `6.93×` late-turn decode** at `128K`). The blinded Socratic A/B experiment confirmed that Jane Street's `socratic-tutor` caught 9 concrete state-machine/soundness bugs missed by a normal critic and pairs cleanly with a systems critic.
