# Minsky Register Runtime for Eureka Engine

> **Branch:** `feat/minsky-register-runtime` (base: `experimental` `be9e4c9`)
> **Status:** Verified PASS on RTX 3090 Silicon (Direction 1, Direction 2, Combined 1+2, Real Tasks A–D, 4K–128K Sweep)
> **Target Engine:** Eureka Native CUDA Qwen4-35B-A3B (`host/llb_qwen4.h` / `host/llb_qwen4.cuh`, 30 GDN + 10 QSA + 1 PLE + 3B-active MoE)

---

## 1. Motivation & Core Principle

Literal Minsky counter encodings (unary $\pm 1$ stepping, base-$b$ stacks packed into floats, or Gödel prime products) fail inside LLM weights/activations because low-precision floating-point mantissas (BF16/FP8/INT4) collapse after a few pushes and unary stepping is exponentially slow.

What *does* transfer cleanly to agentic LLM inference is the **Minsky register-machine division of labor**:
- Maintain a **tiny, exact CPU-side register bank** (`INC`, `DECJZ`, `ADD`, `SUB`, `SET`, `CMP`, `PUSH_FRAME`, `POP_FRAME`) for counts, budgets, retries, nesting depth, and spill pointers—eliminating neural state-tracking drift.
- Separate **transient scratchpad work** from **persistent parent state** using LIFO stack frames over the engine's KV + recurrent buffers.
- Use **zero-test (`DECJZ`) counter transitions** to skip deterministic/count-gated tokens on CPU and batch-sync them through the GPU in a single forward pass.

This work implements and tests **two complementary systems mechanisms** sequentially, requiring **zero model pretraining**:

1. **Direction 1 — Stack-Frame / Register-Folded Agent Memory ($O(1)$ Active KV Cache)**
2. **Direction 2 — Counter-Guarded Jump-Forward Decoding (Batched GPU Skip)**

---

## 2. Direction 1: Stack-Frame / Register-Folded Agent Memory

### 2.1 Architecture on Qwen4 Hybrid State (GDN + QSA + PLE)

Unlike pure-attention models, `Qwen4-35B-A3B` is a **hybrid recurrent + sparse full-attention + Engram** model. A complete exact execution state at sequence position `pos` consists of:

| State Component | Layers | Layout / Size | Stack `POP` Behavior |
|---|---|---|---|
| **QSA KV Cache (`kv_k`, `kv_v`)** | 10 QSA | `[kv_cap, 2, 256]` F16/Q8 | **$O(1)$ zero-copy LIFO truncation** (`rt->pos = saved_pos`, zero RoPE shift!) |
| **QSA Indexer Raw (`idx_raw_cache`)** | 10 QSA | `[kv_cap, 128]` F32 | **$O(1)$ zero-copy LIFO truncation** |
| **QSA Indexer Partial Pool Block** | 10 QSA | `1 × 128` F32 (`512 B/layer`, `5 KiB` total) | Defensive snapshot & restore of block `saved_pos / idx_kpool` when `saved_pos % idx_kpool != 0` (redundant under current `q4_idx_pool_blocks` non-RMW rewrite, retained for zero-stale-state hygiene at 0.007% overhead) |
| **GDN Recurrent Matrix (`gdn_S`)** | 30 GDN | `[32, 128, 128]` F32 (`2 MiB/layer`, `60 MiB` total) | Snapshot on `PUSH`, restore on `POP` (measured RTX 3090 VRAM DtoD `~0.30–0.46 ms`, or pinned host RAM `~2.68 ms` per op) |
| **GDN Conv History (`gdn_conv_hist`)** | 30 GDN | `[4, 8192]` F32 (`128 KiB/layer`, `3.75 MiB` total) | Snapshot on `PUSH`, restore on `POP` |
| **PLE Conv History (`ple_conv_hist`)** | 1 PLE (L1) | `[16, 8192]` F32 (`512 KiB`) | Snapshot on `PUSH`, restore on `POP` |
| **Host Sequence & Register Metadata** | Global | `pos`, `mtp_pos`, `ple_prev_hist[3]`, `R[K]`, `spill_id` (`< 1 KiB`) | Exact host copy |

**Total snapshot footprint per active stack frame:** **`~64.26 MiB`** (constant regardless of trajectory length!).

### 2.2 Key Systems Guarantees

1. **Zero Prefix/RoPE Invalidation (Strict LIFO Stack Discipline):**
   - Evicting tokens from the *middle* of a context shifts RoPE positions and forces full re-prefill.
   - Pushing a frame at `saved_pos`, running an arbitrary multi-thousand-token scratchpad / tool-log frame (`saved_pos .. saved_pos + W_scratch`), committing a compact structured result + updated register delta, and popping back to `saved_pos` truncates all scratchpad KV entries in **$O(1)$** with **zero RoPE drift** and **100% bit-exact parent continuation**.
   - Registers are never mutated inside the immutable prefix; only a tiny register-delta suffix is appended after `POP`.
2. **Spill-on-Pop Handle Store:**
   - Every popped frame's raw token trace is stored in a host-side spill arena indexed by an integer handle written into a Minsky register, allowing explicit `LOAD(handle)` recovery on rare cache misses.
3. **Two Snapshot Tiers & MTP Guard:**
   - **VRAM-resident frames** (`cuMemcpyDtoDAsync`, `~0.30–0.46 ms` push/pop when spare VRAM allows, e.g., `UD-IQ2_M` on RTX 3090; `64.25 MiB` per frame).
   - **Pinned-host-spill frames** (`cuMemcpyDtoHAsync` / `cuMemcpyHtoDAsync`, `~2.68 ms` per op, `0 MiB` incremental VRAM overhead for short contexts `< 5K`, deep nesting, or tight-VRAM models like `UD-IQ4_XS`).
   - **Fail-closed MTP guard:** `q4_minsky_stack_init` rejects `rt->mtp_ready != 0` (`LLB_MR_ERR_ARG`) because `blk.40` MTP state is not snapshotted.

### 2.3 Expected Gains (Direction 1)
- **Peak active KV length:** Constant $O(W_{\text{frame}})$ across $N$-turn agent trajectories instead of growing as $O(N \cdot W_{\text{turn}})$.
- **Late-turn decode throughput (`tg tok/s`):** Sustained high decode speed across 8–16+ turns where flat trajectories slow down under growing KV-cache reads and sparse QSA indexing overhead.
- **Zero state-tracking drift:** Exact `int64_t` Minsky registers (`INC`, `DECJZ`, `ADD`, `SUB`, `CMP`) track retries, budgets, cursor offsets, and remaining subgoals with zero hallucination.

---

## 3. Direction 2: Counter-Guarded Jump-Forward Decoding

### 3.1 Architecture: Minsky Counter Automaton + Batched `q4_forward_chunk`

Standard constrained decoders (regex FSMs / GBNF CFGs) cannot enforce runtime integer invariants (exact item counts, byte/token budgets, dynamic field counts, retry termination) and typically mask logits one serial decode step at a time.

Direction 2 pairs the `host/llb_minsky_reg.h` register file with a **Counter-Guarded Jump-Forward Automaton** (`host/llb_minsky_jump.h`):

- **Automaton Node Types:**
  - `MJ_OP_LITERAL`: Emit deterministic UTF-8 span (coalesced with adjacent `LITERAL`/`EMIT_INT` strings before a single canonical BPE encode — zero artificial boundary splits).
  - `MJ_OP_INC(reg, next)`, `MJ_OP_SET_IMM(reg, imm, next)`, `MJ_OP_ADD(dst, src, next)`, `MJ_OP_SUB(dst, src, next)`: Exact CPU `int64_t` register arithmetic on `LlbMinskyVM`.
  - `MJ_OP_DECJZ(reg, next_nz, next_z)`: If `R[reg] > 0`, decrement `R[reg] -= 1` and branch to `next_nz`; else branch to `next_z` (exact Minsky instruction!).
  - `MJ_OP_EMIT_INT(reg, next)`: Format exact `int64_t` `R[reg]` directly into the coalesced UTF-8 jump buffer.
  - `MJ_OP_GEN_UNTIL(stop_tok, stop_str, budget_reg, min_tokens, flags, next_stop, next_budget)`: Let the LLM decode freely until `stop_tok`/`stop_str` (with BPE merged closing-quote prefix recovery and faithful JSON escaping) or until `DECJZ(budget_reg)` hits `0` for hard budget enforcement (exact `R[budget_reg] == initial - emitted` accounting).
  - `MJ_OP_HALT`: Terminate cleanly without overshoot (explicit `sync_on_halt` parameter: `0` skips trailing GPU sync for terminal/D1-folded turns before `POP`; `1` batch-syncs trailing tokens for flat multi-turn continuations).
- **Batched GPU State Synchronization:**
  - Whenever the CPU automaton advances through consecutive `LITERAL` / `INC` / `DECJZ` / `EMIT_INT` states (transactional rollback on overflow/loop-limit errors) and produces a forced span of $k \ge 1$ tokens `[t_0, ..., t_{k-1}]`:
    - If exiting `GEN_UNTIL` with a pending generated token `last_free`, coalesce `[last_free, t_0, ..., t_{k-1}]` into a single `q4_forward_chunk` GPU call.
    - If the automaton hits `HALT` with `sync_on_halt == 0`, emit the final forced tokens directly with **0 GPU calls**.
    - Otherwise, synchronize the entire span into `Q4Runtime` via **one batched call** `q4_forward_chunk(rt, sync_buf, k, 0, 0, &next_tok, logits)` — updating KV cache, GDN state, PLE history, and producing the exact logits/token immediately following the jumped span in **~1 forward pass** instead of $k$ serial `M=1` memory-bound decode steps!

### 3.2 Expected Gains (Direction 2)
- **Decode speedup on structured/agentic outputs:** Skips 15%–45% of GPU decode steps on JSON/tool-call envelopes, fixed-count item lists, and stack-frame control headers (`~1.15×–1.6×` raw decode speedup).
- **Exact numeric & budget invariants:** 100% exact item count / nesting depth / token-budget adherence via `DECJZ`, eliminating wasted schema-repair / off-by-one retry turns.
- **Synergy with Direction 1 (Combined 1+2):** Direction 1's register file directly drives Direction 2's `DECJZ` transitions, while Direction 2 fast-forwards Direction 1's frame envelopes and register-delta headers at near-zero GPU cost.

---

## 4. Implementation Files & Verification Artifacts

| Path | Role |
|---|---|
| `host/llb_minsky_reg.h` | Standalone C11 Minsky Register VM, spill arena, and `Q4Runtime` Stack-Frame `PUSH`/`POP` engine |
| `host/llb_minsky_jump.h` | Standalone C11 Counter-Guarded Jump-Forward Automaton + batched `q4_forward_chunk` driver |
| `host/llb_qwen4.h` | Clean CLI hooks (`--minsky-test-d1`, `--minsky-smoke-d1`, `--minsky-bench-d1`, `--minsky-test-d2`, `--minsky-smoke-d2`, `--minsky-bench-d2`, `--minsky-bench-combined`, `--minsky-real-tasks`, `--minsky-kv-sweep`, `--minsky-kv-target`, `--minsky-tier`, `--minsky-rounds`, `--minsky-repo-root`) |
| `tests/test_minsky_reg.c` | CPU unit + fuzz/edge-case suite for Direction 1 (ASan/UBSan clean) |
| `tests/test_minsky_jump.c` | CPU unit + `DECJZ` invariant suite for Direction 2 (ASan/UBSan clean) |
| `receipts/minsky-register/PREREG.md` | Frozen pre-run acceptance thresholds & SHA-256 hash |
| `receipts/minsky-register/LEDGER.md` | Keep/drop ledger with paired AB/BA silicon numbers |
| `receipts/minsky-register/VERIFICATION_REPORT.md` | Full QA, Socratic A/B, and silicon verification report |

---

## 5. Verified RTX 3090 Silicon Summary (`Qwen4-35B-A3B UD-IQ2_M`, `40/40` VRAM, `kv=f16`)

- **Correctness & Safety:** `2,575/2,575` (`test_minsky_reg.c`) + `1,200/1,200` (`test_minsky_jump.c`) PASS across Clang ASan+UBSan, Clang IntSan, GCC `-Werror`, Valgrind (`0` leaks); `compute-sanitizer --tool memcheck` = **`0` errors** (dense, sparse `q4_idx_score_topk`/`_dpos`, and D2); D1 parity **`8/8` `0.0` bit-exact** + depth-2 nested cross-2048 **`32/32`, `0.0` diff** (`--exact` & `--fast`); D2 `--exact` **`423/423` exact match** (`KL = 4.91e-9`); Task D Spill-on-Pop recovery (`UNKNOWN` → `CANARY-EUREKA-7F4B-9471` verbatim).
- **Direction 1 Standalone (8-turn `16K` 5-round AB/BA):** **`4.73×` peak KV reduction** (`14,848 → 3,136`); VRAM tier (`0.919 ms` push+pop): **`+34.08%`** late `tg`, **`+15.38%`** wall; HOST tier (`5.400 ms`, `0 MiB` extra VRAM): **`+34.30%`** late `tg`, **`+14.67%`** wall.
- **Direction 2 Standalone (8-item real JSON 5-round AB/BA, `33.6%` forced):** **`+30.12%` eff `tok/s`** CI90 `[+29.06%, +31.01%]`, **`+24.49%` wall**, **`-30.05%` GPU calls**, `100%` valid JSON & exact `DECJZ` counts.
- **Long-KV Scaling Sweep (`4K → 128K`, 5-round AB/BA per point, `100%` valid JSON):**
  - `4K` (VRAM / HOST): `2.69×` KV (`99.1 → 101.1 MiB` VRAM crossover vs `36.8 MiB` HOST), Combined wall **`+33.72%` / `+31.35%`**.
  - `16K` → `32K` → `64K` (VRAM): `6.03×` → `10.82×` → `18.42×` KV; Combined wall **`+38.63%` → `+54.44%` → `+95.28%`**.
  - **`128K` (VRAM, `3,730.6 MiB` free, 48 real turns):** **`29.75×` KV** (`126,775 → 4,262` tok; `3,249.9 → 173.5 MiB`, `-94.7%`), D1 wall **`+104.63%` (`2.05×`)**, Combined wall **`+140.57%` (`2.41×`)** CI90 `[+139.74%, +141.77%]`, late-turn decode **`29.7 → 205.9 tok/s` (`6.93×`)**, **`-41.59%` GPU calls**.

Full receipts & logs live in `receipts/minsky-register/{PREREG.md,LEDGER.md,VERIFICATION_REPORT.md,d1_receipt.*,d2_receipt.*,combined_receipt.*,real_tasks_receipt.*,kv_sweep_receipt.*}`.

---

## SUMMARY
This document defines and summarizes the verified **Minsky Register Runtime** for Eureka Engine (`Qwen4-35B-A3B` hybrid GDN+QSA+PLE), covering **Direction 1** (LIFO Stack-Frame Folding with `64.25 MiB` exact GDN+PLE+partial-indexer snapshots and $O(1)$ KV truncation) and **Direction 2** (CPU `INC`/`DECJZ` Counter-Guarded Jump-Forward Decoding with single-pass batched `q4_forward_chunk` GPU sync). Both directions passed all frozen gates in `receipts/minsky-register/PREREG.md` through `128K` context on RTX 3090 silicon (`2.41×` wall speedup, `29.75×` peak KV reduction, `6.93×` late-turn decode, `0` memcheck errors).
