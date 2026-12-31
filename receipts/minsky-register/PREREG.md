# PREREG.md — Minsky Register Runtime (Directions 1 & 2) Frozen Acceptance Specification

**Status:** FROZEN (pre-implementation, pre-GPU-run)
**Date:** 2026-12-13
**Branch:** `feat/minsky-register-runtime` (base commit `be9e4c9`)
**Hardware:** NVIDIA GeForce RTX 3090 (`sm_86`, 24.5 GiB VRAM, co-resident desktop display)
**Primary Model:** `/home/omen/hf-models/qwen4-35b-a3b/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf` (full-VRAM resident with headroom for `ctx_cap=16384..32768` + VRAM stack frames)
**Secondary Tight-VRAM Check (optional):** `UD-IQ4_XS` with pinned-host-spill stack frames
**Governing Policy:** `AGENTS.md`, `~/agent-lib/entries/verdict-gates-v2.md`, `~/agent-lib/TOLERANCE-DOCTRINE.md`

---

## 0. Governance Invariants

1. **Frozen Before Execution:** All thresholds below are frozen and SHA-256 hashed (`PREREG.sha256`) BEFORE any Direction 1 or Direction 2 silicon benchmark runs.
2. **Sequential Execution Order:** Direction 1 is implemented, unit-tested, silicon-verified, and QA-signed **before** Direction 2 touches GPU silicon.
3. **GPU Lock & Scratch Hygiene:** Every GPU invocation MUST acquire dual locks:
   `flock -w 30 /tmp/bend-bench.lock flock -w 30 /tmp/llb-gpu-bench.lock <cmd>`.
   All compiled binaries and scratch dumps live strictly under `/tmp/eureka-minsky-build` (ZERO binaries inside `/home/omen/worktrees/eureka-minsky-register`).
4. **Statistical Method:** Every silicon speedup comparison uses **5 interleaved paired AB/BA rounds** (1 warmup round discarded + 5 measured paired rounds) with **median** timing (immune to compositor jitter) and 90% bootstrap CI. Gains `<= +1.0%` are rejected for stability per `verdict-gates-v2.md`.

---

## 1. Direction 1 — Stack-Frame / Register-Folded Agent Memory

### Verdict Class
- **Correctness:** Class 1 (Bit-Exact / Output-Neutral State Restoration).
- **Performance:** Class 2 (Runtime Memory & Latency Refactor).

### Frozen Acceptance Gates (D1)
1. **CPU Unit & Sanitizer Gate:**
   - `tests/test_minsky_reg.c` compiled with `clang -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all` MUST pass 100% of test cases (`INC`, `DECJZ`, `ADD`, `SUB`, `CMP`, nested `PUSH`/`POP`, stack overflow/underflow guards, spill arena `STORE`/`LOAD` integrity, 0 leaks, 0 UB).
2. **Silicon Bit-Exact Parent Continuation Gate (`--exact` AND `--fast`):**
   - Test both **dense regime** (`saved_pos = 127`, deliberately non-multiple of `idx_kpool=4`) AND **sparse QSA regime** (`saved_pos = 2113 > 2048`, deliberately non-multiple of `4`):
   - **Arm A (Clean Oracle):** Prefill parent prompt `0..saved_pos`, generate 32 greedy continuation tokens `C_oracle`.
   - **Arm B (Push-Scratchpad-Pop):** Prefill identical parent prompt `0..saved_pos`, execute `q4_frame_push()`, prefill+decode a 512-token noisy scratchpad frame (`saved_pos..saved_pos+512`), execute `q4_frame_pop()`, generate 32 greedy continuation tokens `C_popped`.
   - **PASS requirement:**
     - `100%` (32/32) greedy token ID identity (`C_popped == C_oracle`) in BOTH dense (`pos=127`) and sparse (`pos=2113`) regimes, for BOTH VRAM-resident and pinned-host-spill tiers.
     - Logit max abs diff `<= 1e-5` (bit-exact `0.0` expected on deterministic `--exact` path!).
   - **Memcheck Gate:** `compute-sanitizer --tool memcheck` on D1 push/scratchpad/pop smoke test MUST report **`0` errors**.
3. **Multi-Turn Agent Trajectory Silicon Benchmark (`--minsky-bench-d1`, 5 paired AB/BA rounds):**
   - Workload: `N = 8` sequential agent turns sharing a `1024`-token system/parent prefix; each turn runs a `1536`-token tool/scratchpad trace + `128`-token decode, producing a `64`-token committed summary + register delta.
   - **Arm A (Flat Append-Only Trajectory):** Context grows from `1024` -> `~14,848` tokens across 8 turns (active KV grows linearly; full trajectory re-attended each turn).
   - **Arm B (Stack-Frame Folded Trajectory):** Each turn `PUSH`es at the parent top, executes the `1536`-token scratchpad + `128`-token decode, `POP`s back to parent top, and appends only the `64`-token summary + register delta (active KV bounded at `~3,100` peak instead of `~14,848`).
   - **PASS requirements:**
     - Peak active KV token count reduction **`>= 3.0×`** (measured `peak_kv_flat / peak_kv_folded`).
     - Snapshot `PUSH + POP` overhead **`<= 2.0 ms`** (VRAM tier) or **`<= 20.0 ms`** (pinned-host-spill tier).
     - Late-turn (turns 5–8) median decode throughput (`tg tok/s`) improvement **`> +1.0%`** (or total end-to-end multi-turn wall-time improvement **`> +1.0%`** with 90% CI excluding `<= 0%`), AND zero crash/OOM.
     - Note: If Qwen4's sparse QSA `top_k=2048` cap already bounds per-token attention compute past 2048 (making late-turn `tg` speedup smaller while KV VRAM reduction + indexer scan savings remain large), record the EXACT measured numbers honestly—never inflate or hide a trade-off!

---

## 2. Direction 2 — Counter-Guarded Jump-Forward Decoding

### Verdict Class
- **Correctness:** Class 1 (Bit-Exact / Output-Neutral Batched Sync Equivalence + 100% Exact `DECJZ` Count Invariants).
- **Performance:** Class 2 (Structured Decode Throughput Speedup).

### Frozen Acceptance Gates (D2)
1. **CPU Unit & Sanitizer Gate:**
   - `tests/test_minsky_jump.c` compiled with `clang -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all` MUST pass 100% of test cases (deterministic literal chains, `DECJZ` exact-count loop of `N` JSON records, nested structure depth tracking, hard token-budget `DECJZ` wrap-up transition, 0 leaks, 0 UB).
2. **Batched Jump-Forward Equivalence Gate (`--exact` AND `--fast`):**
   - Compare **Arm A (Serial `M=1` Forced Token Feed)** vs **Arm B (Batched `q4_forward_chunk(M=k)` Jump-Forward Sync)** on a structured multi-record JSON/tool-call template with `k = 4..32` jumped literal/counter tokens interleaved with LLM-generated free slots:
   - **PASS requirement:**
     - Exact post-jump logit parity under `--exact`: cosine similarity `>= 0.99999`, `KL < 1e-4`, and `100%` greedy token parity (or `PASS-EQUIV` per `verdict-gates-v2` if WY-chunked GDN FP32 summation order introduces sub-tie `< 1e-3` margin noise, which must be traced and logged).
     - `100%` exact `DECJZ` count & schema invariant satisfaction (`N` of `N` records emitted, balanced delimiters, exact budget stop, `0` malformed outputs).
   - **Memcheck Gate:** `compute-sanitizer --tool memcheck` on D2 jump-forward smoke test MUST report **`0` errors**.
3. **Structured Decode Silicon Benchmark (`--minsky-bench-d2`, 5 paired AB/BA rounds):**
   - Workload: Generate a `N = 8`-record structured agent tool/extraction payload (`{"items":[{"id":...,"status":"ok","summary":"..."},...],"count":8}`) + nested tool-call envelopes, where deterministic structural + `DECJZ`-gated tokens comprise `~30%–45%` of total output tokens (`~350–500` total tokens).
   - **Arm A (Serial Step-by-Step Decode):** Every token (including deterministic boilerplate & count-gated transitions) takes 1 serial `M=1` GPU decode step.
   - **Arm B (Counter-Guarded Jump-Forward Decode):** CPU `INC`/`DECJZ` automaton emits consecutive forced tokens and syncs each span in 1 batched `q4_forward_chunk(M=k)` GPU call (and skips the final EOG GPU call on `HALT`).
   - **PASS requirements:**
     - GPU decode forward-pass call count reduced by **`>= 20%`**.
     - End-to-end effective output throughput (`total_output_tokens / wall_s`, median of 5 paired AB/BA rounds) improvement **`>= +10.0%`** with 90% CI strictly above `+1.0%`.

---

## 3. Combined Direction 1 + Direction 2 Benchmark (`--minsky-bench-combined`)

- Workload: 8-turn structured agent loop where each turn `PUSH`es a scratchpad frame, runs tool work, emits a `DECJZ`-guarded structured return envelope via jump-forward decoding, `POP`s the scratchpad frame, and commits the compact register-updated result.
- Measure: Combined peak KV reduction, combined GPU forward-pass reduction, and combined end-to-end wall-time speedup vs flat serial baseline (5 paired AB/BA rounds).

---

## Amendment 1 (2026-12-13 23:25, Owner-Directed): Long-KV Scaling Sweep & Real Varied Agent Tasks

**Rationale:** Owner explicitly requested (a) sweeping across bigger, longer KV-cache lengths (`4K → 16K → 32K → 64K → 128K` within RTX 3090 VRAM headroom), and (b) evaluating **varied, realistic agent tasks** rather than synthetic token-ID streams alone. Prior frozen gates (§1–§3) remain untouched and still apply; this amendment adds §4–§5 as an expanded real-workload evaluation suite.

### 4. Real Varied Task Battery (Real Tokenized Text, Real LLM Generation, Verified Outputs)
All tasks use real tokenized natural language & source code from this repository and real greedy LLM generation (zero dummy `760 + i%1000` token loops):
1. **Task A — Multi-File Code Audit & Patch Triage Agent (Real C/CUDA Source):**
   - Multi-turn inspection of real Eureka files (`host/llb_grammar.h`, `host/llb_kv_impl.h`, `host/llb_banks_impl.h`, `host/llb_minsky_reg.h`, `host/llb_qwen4_fmt.h`, `tools/sys1dual/serve_structured.h`), folding each raw file-read scratchpad frame via D1 `PUSH`/`POP` after emitting a D2 `DECJZ`-guarded structured JSON finding (`file`, `symbol`, `risk`, `action`).
2. **Task B — Long-Document Technical Synthesis & Audit Agent (Real Long Markdown/Docs):**
   - Multi-turn reading of real long technical documents (`receipts/CAMPAIGN_CHRONICLE.md`, `docs/ARCHITECTURE.md`, `docs/backends.md`, `receipts/qwen4-35b-a3b/PREREG.md`), scanning chunks across long trajectories, tracking exact section/fact counters in Minsky registers, popping raw document chunks, and committing structured extracted claims via D2 jump-forward JSON.
3. **Task C — Strict Multi-Tool Call & Exact-Count Schema Extraction (Varied Real Prompts):**
   - Varied real structured tasks: (i) multi-tool function-calling workflow (`<tool_call>` / JSON arguments), (ii) exact $N$-row JSON table extraction from technical specs with `DECJZ(R_items)` count enforcement, and (iii) hard token-budget `DECJZ(R_budget)` wrap-up test proving clean JSON closure at exact budget `0` (zero mid-JSON truncation).

### 5. Long-KV Scaling Sweep (`4K`, `16K`, `32K`, `64K`, `128K`)
- Sweep flat trajectory length across **`4,096`**, **`16,384`**, **`32,768`**, **`65,536`** (and **`131,072`** if VRAM fits cleanly with `--kv-q8` / `f16` leaving `>= 512 MiB` headroom) on real tokenized corpus text (`CAMPAIGN_CHRONICLE.md` + `host/*.h`), comparing:
  - **Flat Append-Only** vs **D1 Stack-Frame Folded** (bounded active window `~4K`) vs **Combined D1 + D2** (stack-frame folding + counter-guarded jump-forward structured decode).
- Measure at EVERY length point (interleaved paired AB/BA medians): peak active KV tokens, peak KV VRAM (MiB), decode `tg tok/s`, prefill/sync ms, total wall-time speedup `%`, GPU forward-pass count reduction `%`, and output JSON/task validity rate (`100%` valid JSON + exact `DECJZ` counts required).

---

## Amendment 2 (2026-12-14, Phase 3 Frozen Acceptance Gates): Leg 1 Compressed GDN Snapshots & Concurrency, Leg 2 AIME 2025 & Multi-File Code Accuracy Eval, Leg 3 Native HTTP Serving API

**Status:** FROZEN (pre-Phase-3 implementation, pre-Phase-3 GPU execution)
**Rationale:** Expand the verified Phase 1–2 foundation (`a59ea1f`, §1–§5 untouched) into three production & publishability pillars: (1) compressed GDN stack-frame snapshots (`FP16`, `Q8_0`) unlocking `2×–3.5×` more concurrent VRAM agent/branch frames at sub-millisecond switch latency; (2) controlled end-to-end accuracy & reasoning evaluation on official **AIME 2025 (30 problems)** and a **12-problem multi-file codebase recall benchmark**; and (3) a native stateful **HTTP serving API** (`/v1/minsky/*`) inside `tools/sys1dual/serve.c` + `host/llb_minsky_sys1.h`.

### 6. Leg 1 — Compressed GDN Stack Snapshots (`FP16`, `Q8_0`) & Multi-Agent Concurrency Scaling

#### Verdict Class
- **Correctness (`FP32`):** Class 1 (Bit-Exact / Output-Neutral State Restoration — unchanged from §1).
- **Correctness (`FP16`, `Q8_0`):** Class 3 (Tolerance-Gated Compressed State Restoration per `verdict-gates-v2.md` & `TOLERANCE-DOCTRINE.md`; `--exact` remains the high-precision oracle).
- **Performance & Concurrency:** Class 2 (Runtime Snapshot Compression, Latency, and Live VRAM Frame Capacity).

#### Exact Snapshot Frame Formats (`Q4MinskySnapFmt` in `Q4MinskyStack`)
- **`Q4_MINSKY_SNAP_FP32` (baseline):** `gdn_S` FP32 (`60.00 MiB`) + `gdn_conv_hist` FP32 (`3.75 MiB`) + `ple_conv_hist` FP32 (`0.50 MiB`) + `idx_pool_blk` FP32 (`5 KiB`) = **`64.25 MiB`/frame** (`67,376,128` B).
- **`Q4_MINSKY_SNAP_FP16`:** `gdn_S` FP16 (`30.00 MiB`, `2.00×`) + `gdn_conv_hist` FP16 (`1.875 MiB`, `2.00×`) + `ple_conv_hist` FP32 (`0.50 MiB`) + `idx_pool_blk` FP32 (`5 KiB`) = **`32.38 MiB`/frame** (`33,952,768` B, **`1.98×`** total frame reduction).
- **`Q4_MINSKY_SNAP_Q8_0`:** `gdn_S` split-plane block-32 symmetric INT8 + FP16 scale (`34` B per `32` floats = `15.94 MiB`, **`3.76×`** `gdn_S` reduction) + `gdn_conv_hist` FP16 (`1.875 MiB`) + `ple_conv_hist` FP32 (`0.50 MiB`) + `idx_pool_blk` FP32 (`5 KiB`) = **`18.32 MiB`/frame** (`19,207,168` B, **`3.51×`** total frame reduction).
- **CUDA Pack/Unpack Kernels (`host/llb_qwen4.cuh`):** `q4_gdn_snap_pack_f16`, `q4_gdn_snap_unpack_f16`, `q4_gdn_snap_pack_q8_0`, `q4_gdn_snap_unpack_q8_0` (clamped finite FP16 bounds, subnormal-safe `f16` scale dequantization during `Q8_0` pack, batched across all 30 GDN layers; `HOST` tier reuses a single-layer `<= 1.0 MiB` staging buffer so host slots add `0 MiB` VRAM/frame).

#### Frozen Acceptance Gates (Leg 1)
1. **CPU Unit, Quantization & Sanitizer Gate:**
   - `tests/test_minsky_reg.c` (extended with `Q4MinskySnapFmt` validation + CPU reference FP16/Q8_0 pack/unpack round-trip & edge-case tests: zeros, subnormals, FP16 saturation `> 65504`, `NaN`/`Inf`, sign symmetry, non-32-aligned tails, overflow guards) MUST pass `100%` with `0` leaks and `0` UB across Clang ASan+UBSan (`-Wall -Wextra -Wshadow -Wshorten-64-to-32 -Werror`), Clang UBSan+IntSan, GCC `-Werror`, and Valgrind (`0` leaks).
   - CLI validation: invalid `--minsky-snap-fmt` MUST fail closed with exit code `2`.
2. **CUDA Memcheck Gate:**
   - `compute-sanitizer --tool memcheck` exercising BOTH `FP16` and `Q8_0` pack/unpack kernels (VRAM and HOST tiers) MUST report **`0` errors**.
3. **Compressed Snapshot Fidelity Gate (`--minsky-test-compress`, `--exact` AND `--fast`):**
   - Evaluated on BOTH **dense (`saved_pos = 127`)** AND **sparse (`saved_pos = 2113`)**, plus **depth-4 nested push/pop** (`pos = 127 → 255 → 383 → 511`, verifying all 4 restored levels on unwind) AND **4-cycle repeated re-push/re-pop idempotency** at sparse `pos = 2113` (verifying bounded drift across repeated tree-branch re-quantization cycles).
   - Report BOTH step-0 logits, 32-token free autoregressive match, AND 32-step teacher-forced logit parity (`KL(oracle || cand)`, `cos`, `max_abs_diff`, plus exact `margin_a` for every flipped position per `verdict-gates-v2.md`):
     * **`FP32`:** `32/32` greedy match, `max_abs <= 1e-5` (`0.0` expected), `cos = 1.0`, `KL = 0.0`.
     * **`FP16`:** `KL < 1e-4`, `cos >= 0.99999`, `>= 31/32` greedy match (expected `32/32`; any single flip margin logged).
     * **`Q8_0`:** `KL < 5e-4`, `cos >= 0.9999`, `>= 30/32` greedy match (document exact flip margins per `verdict-gates-v2.md`; single near-tie flips do not auto-kill when KL/cos and teacher-forced margins are documented).
     * **Depth-4 Nested & 4-Cycle Repeated Drift:** Every restored depth level (`1..4`) and final 4th cycle MUST remain inside its format's `KL`/`cos`/greedy tolerance without unbounded error growth.
4. **Snapshot Latency Gate (VRAM Tier):**
   - Median `push + pop < 1.5 ms` in VRAM for both `FP16` and `Q8_0`.
5. **Multi-Agent Concurrency & Tree-Branch Scaling Benchmark (`--minsky-bench-concurrency`):**
   - Measure **real `cuMemAlloc`-verified maximum simultaneous live VRAM frames** (leaving `>= 256 MiB` free VRAM safety headroom — NO synthetic-only arithmetic) on BOTH **`UD-IQ2_M`** AND **`UD-IQ4_XS`**, comparing:
     `Flat 32K/64K` vs `FP32 Stack (64.25 MiB)` vs `FP16 Stack (32.38 MiB)` vs `Q8_0 Stack (18.32 MiB)` vs `HOST-spill (0 MiB VRAM/slot)`.
   - Measure live branch-switch throughput (5 interleaved paired rounds, median + CI90) executing real `PUSH` / branch prefill+decode / `POP` across `K = 8, 16, 32, 64` simultaneous active frames in VRAM (`FP32`, `FP16`, `Q8_0`, and `HOST`).
   - Record live `UD-IQ4_XS` load residency, spare VRAM headroom, `Q8_0` frame capacity, and baseline decode `tok/s` so Leg 2 selects the strongest viable model transparently.
6. **Non-Regression:** Existing `--minsky-smoke-d1` and `--minsky-smoke-d2` remain `100%` PASS.

### 7. Leg 2 — Official AIME 2025 (30-Problem Competition Math Exam) & 12-Problem Multi-File Codebase Accuracy Eval

#### Verdict Class
- **Correctness & Scientific Rigor:** Eval-Only Controlled Comparison (`AGENTS.md` TDB hygiene + `verdict-gates-v2.md` paired McNemar / bootstrap evaluation).

#### Frozen Acceptance Gates (Leg 2)
1. **Eval Hygiene & Dataset Integrity (`receipts/minsky-register/aime2025_problems.json`):**
   - Exactly `30` unique deduplicated official AIME 2025 problems with verified exact integer gold answers (`000..999`), zero duplicate problem statements, SHA-256 recorded, zero answer leakage into prompts, and zero prompt tuning against test answers.
   - Prompt templates and deterministic integer answer extractor (`\boxed{NNN}` primary + explicit labeled fallback, leading-zero normalized) frozen and unit-tested BEFORE GPU execution.
2. **Fair 3-Arm Controlled AIME 2025 Protocol (`tests/eval_aime2025.py` over live Leg 3 `/v1/minsky/*` HTTP API):**
   - Identical model, quantization, decoding temperature/seed, and identical total token budget (`3 × B`) between Arm A2 and Arm B across all 30 problems:
     * **Arm A1 (Single-Shot Baseline, budget `B`):** Standard single-pass reasoning, no stack frames, no `DECJZ` wrap-up.
     * **Arm A2 (Compute-Matched Flat Multi-Attempt, total budget `3 × B`):** 3 sequential attempts appended flatly in one growing KV cache, standard hard truncation.
     * **Arm B (Minsky Stack-Frame Tree/Verify + Compressed GDN `Q8_0`/`FP16` + `DECJZ` Wrap-Up, max budget `3 × B`):** Shared problem prefix prefilled ONCE (`0` re-prefill), up to 3 isolated branches × budget `B` via compressed `PUSH`/`POP`, exact Minsky registers `R[1..3]` + `CMP` adaptive early exit when `R[1] == R[2]`, plus `DECJZ` hard-budget wrap-up cleanly closing `</think>` and emitting `\boxed{NNN}`.
   - Required receipts (`receipts/minsky-register/aime2025_receipt.{json,log}`): raw per-problem transcripts for all 3 arms, exact accuracy (`X/30`), truncation-death rate, early-exit rate, total wall time, peak KV tokens, peak VRAM, and paired McNemar exact p-value + bootstrap CI. Report outcomes strictly honestly (never spin a tie or loss).
3. **12-Problem Multi-File Codebase Debugging & Spill-Recall Eval (`tests/eval_code_recall.py`):**
   - 12 objectively gradable engineering questions across 6–8 real Eureka headers (exact symbol names, struct field types, constants, cross-file interactions), with `>= 4` questions requiring live HTTP `/v1/minsky/spill/load` recall of previously popped file frames.
   - Compare **Arm A (Flat Full-Context Append)** vs **Arm B (Minsky Folded + `LOAD(spill_handle)` + D2 Structured Answer)** on exact accuracy (`X/12`), peak KV tokens, peak VRAM, and wall time (`receipts/minsky-register/code_recall_receipt.{json,log}`).

### 8. Leg 3 — Native Production HTTP Serving API (`tools/sys1dual/serve.c` + `host/llb_minsky_sys1.h` + `host/llb_qwen4.h`)

#### Frozen Acceptance Gates (Leg 3)
1. **Clean Build & Safety:** `llb-serve` and `qwen4_minsky` compile with `-Wall -Wextra` (`0` new warnings); strict bounds checks on `reg` (`0..31`), stack `depth`, `handle`, `max_tokens`, and JSON buffers; slot mutex serializes stateful session calls cleanly; zero regression on `/v1/chat/completions` & `/v1/completions`.
2. **Stateful HTTP API Coverage:** `POST /v1/minsky/reset`, `/v1/minsky/prefill`, `/v1/minsky/frames/push`, `/v1/minsky/frames/pop`, `/v1/minsky/spill/load`, `/v1/minsky/registers`, `/v1/minsky/generate`, and `GET /v1/minsky/status`.
3. **Live HTTP Integration Verification (`tests/test_minsky_http.py` → `receipts/minsky-register/leg3_http_receipt.{json,log}`):**
   - Bit-exact parent continuation rollback over HTTP (`FP32`),
   - Live spill-on-pop needle recovery over HTTP (`UNKNOWN` → exact canary via `/v1/minsky/spill/load`),
   - Exact Minsky register operations (`SET`/`INC`/`DECJZ`/`ADD`/`SUB`/`CMP`),
   - `DECJZ` hard-budget wrap-up (`</think>` + `\boxed{`) over HTTP,
   - D2 counter-guarded jump-forward structured decode over HTTP,
   - Compressed `Q8_0` snapshot frames over HTTP,
   - `0` crashes, `0` leaks, and `0` orphan server processes on shutdown.

---

## SUMMARY
Frozen pre-run acceptance criteria for Direction 1 (Stack-Frame Register-Folded Agent Memory), Direction 2 (Counter-Guarded Jump-Forward Decoding), Combined 1+2, Amendment 1 (Real Varied Agent Task Battery & Long-KV Scaling Sweep `4K → 128K`), and Amendment 2 (Phase 3: Leg 1 Compressed GDN Snapshots `FP16`/`Q8_0` & Concurrency Scaling, Leg 2 Official AIME 2025 30-Problem Exam & 12-Problem Multi-File Code Recall Eval, and Leg 3 Native `/v1/minsky/*` HTTP Serving API) on RTX 3090 `Qwen4-35B-A3B`.
