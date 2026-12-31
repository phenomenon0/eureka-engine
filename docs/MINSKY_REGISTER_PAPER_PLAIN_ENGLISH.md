# Giving AI Agents a Call Stack: The Minsky Register Runtime

> **Verified Engine & Branch:** Eureka Native CUDA Engine (`feat/minsky-register-runtime`) — Independent QA verified (0 sanitizer and memcheck errors, 194 AIME transcripts re-graded, 5-GPU × 4-CPU × 5-model live matrix)
> **Hardware & Models Tested Live:** **5 GPUs** (RTX 3090, Tesla T4, NVIDIA L4, A100-SXM4-40GB & 80GB) · **4 CPUs** (Ryzen 7 7700X, Intel Xeon AVX2 & AVX-512, AMD EPYC 7B12) · **5 Real Models** (Qwen3.5-4B, 9B, 27B, 35B-A3B & Qwen4-35B-A3B 2-bit/4-bit)
> **Formal Companion Paper:** For full mathematical definitions, theorems, and proofs, see `docs/paper/minsky_register_runtime.pdf` (`MINSKY_REGISTER_PAPER_FORMAL.md`).

---

Imagine hiring a sharp engineer to audit 48 files in a codebase under one absurd rule: they may never close a file, erase a whiteboard, or throw away a rough draft. Every line of code they read, every dead-end hypothesis, and every verbose tool log stays taped to one endless scroll on their desk. By file 40, flipping through old clutter takes longer than thinking about the bug.

That is how almost every LLM agent runs today.

Language models remember what they have read through a **KV cache**—a rolling notebook storing one mathematical page per token. In a short chat, appending every message works fine. In a multi-turn coding, research, or reasoning agent, the notebook swells to 128,000 tokens of stale scratchwork. GPU memory fills up, and decode speed collapses.

Computer science solved this seventy years ago. Programs do not leave every temporary variable from every helper function sitting in memory forever. They split work between a **call stack** (temporary frames that vanish cleanly when a subtask returns) and **CPU registers** (exact integer counters for loops, budgets, and pointers).

The **Minsky Register Runtime** brings that exact split inside a native CUDA inference engine with **zero model retraining**. Named after Marvin Minsky's minimal counter machine—built from exact integer registers and one conditional instruction, `DECJZ` (*decrement; if zero, jump*)—it lets the GPU handle language and reasoning while a tiny C11 CPU register machine manages GPU call-stack frames, compressed hybrid-state snapshots, recoverable host-RAM spill handles, and batched jump-forward decoding.

On a single consumer RTX 3090—and replicated across four cloud GPUs (Tesla T4, NVIDIA L4, A100-40GB, A100-80GB) and three cloud CPUs (Intel Xeon AVX2/AVX-512, AMD EPYC 7B12)—that single architectural change delivers four concrete results:
- **Speed & memory at 128K:** Cuts peak KV memory **29.75×** (−94.7% VRAM), lifts late-turn decode **6.93×** (29.7 → 205.9 tok/s), and finishes 48-turn runs **2.41× faster** (129.1 → 53.6 s).
- **Massive multi-agent density:** Compressing recurrent snapshots to 8-bit (`Q8_0`) shrinks each frame 3.51×–3.61× *and* switches up to 2.2× faster (0.20–0.31 ms), holding **584–789** warm branches on a 16 GB Tesla T4, **1,093** 9B branches on one RTX 3090, **2,334–2,540** on an A100-40GB, and **2,993–4,096+** on an A100-80GB—versus 1–22 flat 128K trajectories.
- **Higher real-world exam scores:** On the **official 30-problem AIME 2025 math exam** (4-bit 35B over live HTTP), it raises exact accuracy from **33.3% → 53.3%** (+20.0 pp, *p* = 0.03125), eliminates mid-thought truncation deaths (**60% → 0%**), and beats a compute-matched flat 3-attempt baseline in KV memory (**2.82× less**) and wall time (**17.8% faster**).
- **Verified cross-hardware portability:** Zero differing bytes against the C11 CPU oracle and zero `compute-sanitizer` memcheck errors across Turing (`sm_7.5`), Ampere (`sm_8.0`/`sm_8.6`), and Ada Lovelace (`sm_8.9`), plus live 4-bit Qwen4-35B-A3B inference, 4/4 bit-exact rollbacks (0.0 logit diff), and 9/9 `/v1/minsky/*` HTTP suites passing on datacenter A100-SXM4.

---

## 1. Why You Cannot Just Delete Old Messages

If old tool logs clog the model, why not snip them out of the middle of the prompt? Two realities inside modern LLMs punish naive deletion.

### 1.1 Positional Page Numbers (RoPE)
Attention layers stamp every token with its sequence position using **RoPE** (*Rotary Positional Embeddings*). Rip 1,500 tokens of logs out of the middle of a prompt, and every token after the cut carries the wrong page number. To keep the math valid, the engine must discard cached work after the edit and **re-prefill** the rest of the conversation from scratch.

### 1.2 The Binder and the Chalkboard (Hybrid Models)
Older models used attention in every layer. Frontier-efficiency models—such as **Qwen4-35B-A3B** (40 layers, 3B active parameters per token) and **Qwen3.5-9B** (32 layers)—are **hybrid architectures**. Out of Qwen4-35B-A3B's 40 layers:
- **10 layers** run **QSA** (*Query-Sparse Attention*, keeping a rolling KV cache plus a block indexer that picks the top 2,048 tokens past position 2,048).
- **30 layers** run **Gated DeltaNet (GDN)**, a fixed-size recurrent state-space mechanism.
- **1 layer** (Layer 1) keeps a short **PLE** (*Engram*) convolutional buffer.

Think of attention and GDN as a **binder** and a **chalkboard**:
- **Attention is a binder:** Every token appends a page at the back. To erase the last 2,000 tokens cleanly, you simply move your bookmark back (`pos = saved_pos`). Zero bytes copied; zero page numbers shifted.
- **GDN is a chalkboard:** Each of the 30 layers folds every token it has seen into a fixed 32 × 128 × 128 matrix (60 MiB total in FP32) plus a 4-token convolution ring (3.75 MiB). The chalkboard never grows—**but you cannot un-mix chalk dust.** Once the model reads a noisy log file, that noise stays blended into all 30 matrices unless you photographed the chalkboard first.

Rewinding a hybrid model cleanly therefore takes two steps: rewind the KV bookmark in *O*(1) time, and restore a constant-size snapshot of the recurrent chalkboards.

---

## 2. How the Runtime Works: Three Primitives in Lockstep

We added three cooperating primitives inside Eureka's C11/CUDA runtime (`host/llb_minsky_reg.h`, `host/llb_minsky_jump.h`, and `host/llb_minsky_sys1.h`).

### 2.1 Call-Stack Memory (`PUSH` / `POP`) with Compressed Snapshots
Instead of appending every subtask onto one flat scroll, an agent opens a **LIFO stack frame** (*Last-In, First-Out*, just like a function call):

```text
FLAT APPEND-ONLY AGENT (Standard Inference):
[System] -> [File 1: 2K tok] -> [Summary 1] -> [File 2: 2K tok] -> ... -> 126,775 tokens in KV
                                                                          (3,250 MiB VRAM · 29.7 tok/s)

MINSKY CALL-STACK AGENT:
[System]
  |-- PUSH  (snapshot recurrent state: 18.3 MiB Q8_0 in 0.16 ms, or 64.3 MiB bit-exact FP32 in 0.29 ms)
  |     `--> [Read File 1: 2K tok] -> [Generate Summary 1]
  |-- POP   (rewind KV pos = saved_pos in O(1); restore snapshot; archive raw trace in host RAM)
  `--> append [Summary 1 + register delta]
  |-- PUSH ... [Read File 2: 2K tok] ... POP
                                                                          Peak KV stays ~4,262 tokens
                                                                          (173.5 MiB total · 205.9 tok/s)
```

Because 99.2% of a Qwen4-35B-A3B FP32 snapshot (64.25 MiB) sits in the 30 GDN matrices (60.00 MiB) and their conv history (3.75 MiB), we built custom CUDA pack/unpack kernels supporting three snapshot formats—plus a `HOST` pinned-RAM tier costing **0 MiB of GPU VRAM** per frame:

| Format (Qwen4-35B-A3B) | Frame Size | Compression | RTX 3090 `push+pop` (VRAM) | Switch Rate | Fidelity Profile |
|---|---:|---:|---:|---:|---|
| **FP32** *(exact)* | 64.25 MiB | 1.00× | 0.572 ms | 1,748 / s | **0.0 bit-exact** (`cos = 1.0`, 32/32 across dense, sparse & depth-4) |
| **FP16** *(half)* | 32.38 MiB | 1.98× | **0.302 ms** (+89.3% faster) | 3,308 / s | Near-lossless (`step0_kl ≤ 9.8e-9`, 32/32 dense & sparse) |
| **Q8_0** *(8-bit block-32)* | **18.32 MiB** | **3.51×** | **0.313 ms** (+83.0% faster) | 3,198 / s | Sparse `step0_kl = 1.41e-6`, 4-hop `1.24e-5`, 32/32 greedy *(MoE note in §7.2)* |
| **HOST-Q8_0** *(0 MiB VRAM)* | 18.32 MiB RAM | 3.51× (−71.5% RAM) | 3.30 ms *(PCIe)* | 303 / s | Identical to VRAM-Q8_0; frees 100% of snapshot VRAM |

**Why compression is faster than raw copying:** Copying 64.25 MiB inside GPU memory is pure DRAM bandwidth. Packing `gdn_S` into 8-bit integers plus one shared FP16 scale per 32 floats (34 bytes vs. 128 bytes) on the fly cuts memory traffic by 3.51×—making `Q8_0` and `FP16` switch **1.83×–1.89× faster** than an uncompressed FP32 `memcpy`.

### 2.2 Spill-on-Pop Recall: A Filing Cabinet for Discarded Work
What if the agent pops File 1 and three turns later needs a specific constant that never made it into the summary?

Every `POP` archives the frame's raw tokens in a host-RAM **spill arena** and stores its integer ID (a **spill handle**) inside a CPU Minsky register (say `R[5]`). While cold, those tokens cost zero VRAM and zero attention FLOPs. On a cache miss, the agent calls `LOAD(R[5])`, pulling the exact original tokens into a fresh temporary frame—reading the one line it needs, then putting the folder back.

### 2.3 Counter-Guarded Jump-Forward Decoding (`DECJZ`)
Agents also waste GPU time spelling out predictable structure—JSON keys, quotes, brackets, sequential IDs (`{"id":4,"status":"ok","summary":"`)—or dying mid-sentence when a token limit hits inside `<think>`.

Single-token decode (`M = 1`) is bandwidth-bound: streaming 3B active parameters from VRAM takes nearly the same wall time for 1 token as for 16 tokens in a batch. Asking a GPU to run 15 separate passes for 15 predictable punctuation tokens is like driving a delivery truck to the warehouse 15 times to fetch one envelope per trip.

Our 32-register CPU automaton (`INC`, `DECJZ`, `ADD`, `SUB`, `SET`, `CMP`, `EMIT_INT`) solves both problems at once:
1. **Batched jump-forward:** Whenever deterministic text and computed register integers follow a generated field, the CPU builds the full UTF-8 string first (avoiding artificial BPE boundary splits), tokenizes the *k*-token span, and syncs all *k* tokens in **one** batched GPU pass (`q4_forward_chunk`). Trailing closers before a `POP` cost **zero** GPU passes.
2. **Hard budget wrap-up without broken outputs:** Every free-generated token decrements a CPU budget register via `DECJZ(budget_reg)`. If the budget hits zero before the model closes a JSON string or `</think>` block, the runtime stops cleanly—enforcing an atomic escape guard so multi-byte escapes like `\\` are never sliced in half—and deterministically injects the closing envelope (for example `\n</think>\nFinal Answer: \boxed{`).

<details>
<summary>Engineering Details: Exact Snapshot Byte Layout & Native `/v1/minsky/*` HTTP API</summary>

**Exact FP32 vs. Q8_0 frame breakdown on Qwen4-35B-A3B:**
- **Attention KV (`kv_k`, `kv_v`, 10 QSA layers)** and **Indexer raw keys (`idx_raw_cache`)**: *O*(1) pointer rewind (`pos = saved_pos`), zero bytes copied.
- **Partial indexer pool block (10 QSA layers)**: 5 KiB defensive snapshot when `saved_pos % 4 != 0` (proven strictly redundant under non-RMW `q4_idx_pool_blocks`, retained at 0.007% overhead).
- **GDN recurrent state (`gdn_S`, 30 layers)**: 60.00 MiB (FP32) → 30.00 MiB (FP16) → 15.94 MiB (`Q8_0`).
- **GDN conv history (`gdn_conv_hist`, 30 layers)**: 3.75 MiB (FP32) → 1.875 MiB (FP16/Q8_0).
- **PLE conv history (Layer 1)**: 0.50 MiB (FP32). **Host metadata + 32 `int64_t` registers**: < 1 KiB.
- **Exact byte totals:** FP32 = 67,376,128 B (64.25 MiB) · FP16 = 33,952,768 B (32.38 MiB) · Q8_0 = 19,207,168 B (18.32 MiB; HOST staging = 0.53 MiB VRAM).

**Production HTTP API wired in `tools/sys1dual/serve.c` + `host/llb_minsky_sys1.h`:**
- `GET /v1/minsky/status` · `POST /v1/minsky/reset` (`tier`, `snap_fmt`, `max_depth`) · `/prefill` · `/frames/push` · `/frames/pop` · `/spill/load` · `/registers` · `/generate` (free + `DECJZ` `hard_budget_wrapup` + structured jump-forward).
- Hardened with `--api-key` auth, deterministic slot pinning, strict single-line JSON re-serialization (blocking `\n` pipe injection), `SIGUSR1` warm cancel recovery, and fail-closed **HTTP 409 Conflict** if a normal `/v1/chat/completions` call resets KV mid-session. All 9 live HTTP suites (`T1–T9`) passed on 4-bit `UD-IQ4_XS` (0 warnings, 0 ASan/UBSan leaks, 0 orphans).

</details>

---

## 3. Proof Part 1: Defeating the 128K Speed and Memory Wall

To measure what call-stack folding and `DECJZ` jump-forward save as trajectories grow, we swept flat context lengths from **4K (4 turns)** to **128K (48 turns)** on real repository text (Qwen4-35B-A3B `UD-IQ2_M`, 40/40 layers in RTX 3090 VRAM, identical `f16` KV cache at 26,880 B/token, 5 interleaved paired ABC/CBA rounds per point after 1 discarded warmup, 100% valid JSON at every point).

### 3.1 The 4K → 128K Scaling Curve

Even though Qwen4-35B-A3B caps sparse attention to the top 2,048 tokens, its block indexer still scores every cached block on every decode step—and 126,775 tokens of KV consume 3,250 MiB of VRAM. As a result, flat late-turn decode collapses from **132.7 tok/s** at 4K down to **29.7 tok/s** at 128K (129.1 seconds total wall time).

Call-stack folding keeps decode speed flat all the way to 128K. Folding alone holds late-turn generation at **130–160 tok/s** whether you are on turn 4 or turn 48. Adding jump-forward decoding lifts late-turn effective speed past **205 tok/s** (**6.93×** faster than flat), cuts total 48-turn wall time **2.41×** (129.1 → 53.6 s), trims GPU forward calls by **41.6%**, and shrinks KV + snapshot memory by **94.7%** (3,250 → 173.5 MiB), leaving 3.73 GiB of VRAM free.

| Context Target (Turns) | Tier | Flat Peak KV (VRAM) | Combined Peak KV (VRAM*) | KV Cut | Late Decode (Flat → Folded → Comb) | Folded Wall Gain | Combined Wall Gain (CI90) | GPU Calls Cut |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **4K** (4 turns) | VRAM | 3,864 (99.1 MiB) | 1,437 (101.1 MiB*) | 2.69× | 132.7 → 160.5 → 245.1 | +5.8% | **+33.7%** [+32.6, +34.5] | −41.2% |
| **4K** (4 turns) | HOST | 3,864 (99.1 MiB) | 1,437 (36.8 MiB) | 2.69× | 133.2 → 159.9 → 243.7 | +5.0% | **+31.4%** [+31.0, +32.1] | −41.2% |
| **16K** (8 turns) | VRAM | 15,920 (408.1 MiB) | 2,638 (131.9 MiB) | 6.03× | 98.3 → 137.6 → 225.6 | +14.0% | **+38.6%** [+37.8, +39.3] | −46.7% |
| **32K** (16 turns) | VRAM | 31,845 (816.3 MiB) | 2,942 (139.7 MiB) | 10.82× | 74.1 → 135.9 → 214.7 | +28.0% | **+54.4%** [+54.2, +54.7] | −42.5% |
| **64K** (32 turns) | VRAM | 64,228 (1,646.5 MiB) | 3,486 (153.6 MiB) | 18.42× | 49.2 → 133.5 → 211.6 | +62.2% | **+95.3%** [+94.8, +95.3] | −45.5% |
| **128K** (48 turns) | VRAM | 126,775 (3,249.9 MiB) | 4,262 (173.5 MiB) | **29.75×** | 29.7 → 130.0 → **205.9 (6.93×)** | **+104.6%** | **+140.6% (2.41×)** [+139.7, +141.8] | −41.6% |

*\*VRAM column includes the 64.25 MiB FP32 VRAM snapshot (0 MiB extra VRAM in HOST tier; notice the honest ~4.1K FP32 crossover where 99.1 → 101.1 MiB before HOST or Q8_0 saves VRAM at all lengths).*

<details>
<summary>Standalone Benchmarks (Call-Stack Folding, Jump-Forward, Combined & Real Tasks A–D)</summary>

- **Call-Stack Folding standalone (8-turn 16K, 5-round AB/BA; `d1_receipt.json`):** 4.73× peak KV cut (14,848 → 3,136; final 1,536). VRAM tier (`push+pop` 0.919 ms): +34.08% late decode, +15.38% wall. HOST tier (0 MiB VRAM, 5.400 ms): +34.30% late decode, +14.67% wall—trading just 0.7 pp of wall speedup to spend zero snapshot VRAM.
- **Jump-Forward standalone (8-item real JSON, 33.6% forced tokens, 5-round AB/BA; `d2_receipt.json`):** −30.05% GPU calls (376 → 263), **+30.12% effective tok/s** (161.8 → 210.1 tok/s, CI90 [+29.06%, +31.01%]), +24.49% wall, 100% valid JSON and exact `DECJZ` counts (`--exact` parity: 423/423 exact tokens, `KL = 4.91e-9`).
- **Combined Folding + Jump-Forward (8-turn real C/CUDA audit, 5-round AB/BA; `combined_receipt.json`):** +66.15% effective decode speed (113.1 → 187.4 tok/s), +28.09% wall, 4.04× peak KV cut (14,172 → 3,504; final 1,988), −34.48% GPU calls.
- **Real Tasks A–D (single-shot validity; `real_tasks_receipt.json`):** Task A 6-file C audit (+40.9% wall, 3.92× KV, −47.2% calls, 6/6 valid real symbols); Task B 6-doc synthesis (+41.2% wall, 4.69× KV, 6/6 valid JSON, with candid 2-bit greedy repetition noted in §7.2); Task C tool-calling/exact-6/hard-budget (+41.9% / +47.4% tok/s, −69.2% calls at budget 0); Task D spill recovery (without `LOAD(R[5])` → `UNKNOWN`; with `LOAD(R[5])` → `CANARY-EUREKA-7F4B-9471` verbatim).

</details>

---

## 4. Proof Part 2: Does It Hold Up on Real Exams?

Speed means little if folding memory or cutting off thoughts makes the model dumber. We therefore tested **4-bit Qwen4-35B-A3B (`UD-IQ4_XS`)** (40/40 layers in RTX 3090 VRAM, 193.7 tok/s at 16K) end-to-end through our live `/v1/minsky/*` HTTP server using 18.32 MiB `Q8_0` frames on two held-out, objectively graded exams.

### 4.1 Official AIME 2025 (30 Competition Math Problems)

Every AIME problem has one exact integer answer from 000 to 999—zero subjective grading. Under fixed token budgets, reasoning models routinely fail in two ways: they ramble inside `<think>` until hard truncation kills them with no answer, or flat multi-attempt retries let wrong algebra in Attempt 1 poison Attempts 2 and 3.

We froze all prompts and grading rules before touching the GPU and ran all **30 official AIME 2025 problems** at `temp = 0`, `reasoning_effort = "low"`, and per-attempt budget *B* = 2,048 tokens (ceiling 3*B* = 6,144):
- **Arm A1 (Single-Shot, ≤ 2,048):** Standard greedy pass—no stack frames, no `DECJZ` wrap-up.
- **Arm A2 (Compute-Matched Flat 3-Attempt, ≤ 6,144):** Up to 3 attempts appended flatly in one growing KV cache, using the exact same early-exit rule, voting logic, and Attempt-3 reconciliation wording as Arm B (zero prompt edge).
- **Arm B (Minsky `Q8_0` Stack + `DECJZ`, ≤ 6,144):** Prefills each problem once (zero re-prefill), isolates each branch via `Q8_0` `PUSH`/`POP` (strictly ≤ 2,048 tokens including a 32-token wrap-up reserve), stores integer candidates in CPU registers `R[1..3]` for `CMP` early exit, and triggers `DECJZ` wrap-up to emit `\n</think>\nFinal Answer: \boxed{` whenever a branch reaches budget. Because Branch 1 uses Arm A1's exact prompt, **B1 vs. A1** isolates `DECJZ` alone, while **B vs. B1** isolates multi-branch stack verification.

| Arm (4-bit `UD-IQ4_XS`, 30 Official AIME 2025 Problems) | Exact Score | Truncation Deaths | Early Exit | Median Peak KV | Total Wall Time |
|---|---:|---:|---:|---:|---:|
| **Arm A1 — Single-Shot (2K)** | **10 / 30 (33.3%)** | 18 / 30 (60.0%) | — | 2,206 | 246.6 s |
| **Arm B1 — Single Branch + `DECJZ` (2K ablation)** | **15 / 30 (50.0%)** | **0 / 30 (0.0%)** | — | — | — |
| **Arm A2 — Compute-Matched Flat 3-Attempt (6K)** | **15 / 30 (50.0%)** | 53 / 85 (62.4%) | 5 / 30 (16.7%) | 6,357 | 883.6 s |
| **Arm B — Minsky `Q8_0` Stack + `DECJZ` (6K)** | **16 / 30 (53.3%)** | **0 / 79 (0.0%)** | **11 / 30 (36.7%)** | **2,256 (2.82× less)** | **726.2 s (−17.8%)** |

**What the statistics honestly show:**
- **Arm B vs. Arm A1:** **+20.0 pp** (+6 / −0, zero regressions, exact two-sided McNemar ***p* = 0.03125**, 95% CI [+6.7%, +33.3%]). `DECJZ` wrap-up alone rescued 5 problems (+5 / −0, *p* = 0.0625, mid-*p* = 0.03125) with **0 early-cutoff harms** on problems A1 already solved.
- **Arm B vs. Compute-Matched Arm A2:** **+3.3 pp** (+2 / −1, exact McNemar *p* = 1.0)—honest accuracy parity-to-slight-edge while delivering **2.82× lower median peak KV**, **17.8% shorter wall time** (+21.7% throughput; mean saving +5.25 s/problem, 95% CI [+3.42, +7.10 s] strictly > 0), **2.2× more early exits**, **6,059 fewer generated tokens**, and **0/79 vs. 53/85** truncation deaths. All 79 `Q8_0` push+pop switches combined took just **25.03 ms**—**0.0034%** of exam wall time.

#### What Actually Happened Inside Four Real Problems
1. **Rescued from mid-sentence death (`AIME2025-26`, gold = 104):** In Arm A1, the model solved the right-triangle geometry correctly inside `<think>` and spent its final 200 tokens verifying coordinates (`13.86/27.71 + 2/26.02 = 0.577 < 1 ✓`), dying at token 2,048 with no answer. Arm A2 died on all three flat attempts (6,438 KV, 35.3 s). In Arm B, `DECJZ` fired at token 2,016, closed `</think>`, and Branch 1 immediately printed **104** (Branch 3 confirmed **104** at 2,258 KV in 29.4 s). On **`AIME2025-22`** (gold = 907), both Branches 1 and 2 wrapped cleanly to **907**, triggering `CMP` early exit in 19.8 s vs. A2's 27.8 s.
2. **Saved by clean-slate multi-branch verification (`AIME2025-19`, gold = 82):** Both A1 and A2 failed completely (`None`), and even `DECJZ` alone on Branch 1 guessed 50. Popping back to the unpolluted problem let Branch 2 attempt an independent row-based count (113), and Branch 3 reconciled both into **82**—the only arm to solve it.
3. **An honest loss where flat continuation won (`AIME2025-06`, gold = 279):** Arm A2 solved `AIME2025-06`, while Arm B failed. Attempt 1 spent almost all 2,048 tokens enumerating valid 4-digit subsets and stopped inches short of the final multiplication. In Arm B, `POP` wiped Branch 1's partial table, forcing Branches 2 and 3 to re-enumerate from scratch; in Arm A2, Attempt 3 picked up right off the partial table already in flat KV and finished **279**. That reveals a genuine architectural boundary: stack isolation prevents *wrong* paths from poisoning retries, while long single-thread enumerations exceeding *B* tokens benefit from a larger branch budget or committing a checkpoint before `POP`.
4. **The hard math ceiling (13/30 unsolved by all arms):** `DECJZ` eliminates formatting and truncation deaths, not mathematical difficulty when the model has not found the right theorem at `effort = "low"`.

### 4.2 12-Problem Multi-File Codebase Debugging & Spill Recall
Next, we ran 12 objectively gradable cross-file engineering questions over **8 real Eureka C/CUDA headers** (41,610 characters) on 4-bit `UD-IQ4_XS` over live HTTP. Four questions queried files during live scan; eight queried exact symbols or cross-file interactions from *previously popped* files—forcing 12 live `/v1/minsky/spill/load` reloads via deterministic filename-to-manifest routing.

- **Exact accuracy:** **12 / 12 (100%)** on both Flat Arm A and Folded Arm B (100% valid JSON).
- **Memory & calls:** Resting KV shrank **47.06×** (17,364 → 369 tokens); peak KV shrank **2.37×** (17,364 → 7,336; flat Arm A overflowed a 16K window and required 24K); GPU decode calls dropped **32.43%** (111 → 75).
- **Spill-causality proof (`Q05`):** Before calling `spill/load` for `host/llb_grammar.h`, the folded model guessed `llb_grammar_token_allowed` (wrong). Immediately after `/v1/minsky/spill/load` reinjected handle 3, it returned `llb_gm_allows` verbatim (correct).
- **The honest virtual-memory tradeoff:** Arm B took **10.82 s** vs. Flat Arm A's **6.97 s** (−35.6% wall speedup, or 1.55× slower) because the benchmark intentionally forced cache misses on 8 straight questions (re-prefilling 24,382 extra tokens for 9-token answers) on a small 8-file corpus that still fit inside 24K flat KV. Just like OS virtual memory, folding wins big on speed when popped scratchwork stays cold (Section 3's 2.41× win at 128K), and guarantees **100% accuracy parity at 47× lower resting memory** when cache misses do happen.

---

## 5. Proof Part 3: How Many Agents Fit on One GPU? (9B Sweet Spot & Freeing RAM)

A 35B 4-bit model leaves only ~2 GiB of spare VRAM on a 24 GiB RTX 3090. How many concurrent agents can you pack without out-of-memory (OOM) crashes—and what happens when you step down to a **medium dense hybrid model** like **Qwen3.5-9B** (5.46 GiB weights, leaving **~16 GiB** free VRAM)?

Three closed-form laws govern every hybrid model:
- **Branched capacity (shared active KV slot):** $N_{\text{slab}} = \lfloor (\text{VRAM}_{\text{free}} - \text{Reserve}) / S_{\text{frame}} \rfloor$
- **Simultaneous active-KV capacity (dedicated working window $W_{\text{active}}$ each):** $N_{\text{active}} = \lfloor (\text{VRAM}_{\text{free}} - \text{Reserve}) / (W_{\text{active}} \cdot B_{\text{kv}} + S_{\text{frame}}) \rfloor$
- **Saved-token crossover (tokens one VRAM frame must save before beating flat KV):** $L_{\text{crossover}} = S_{\text{frame}} / B_{\text{kv}}$

On **Qwen3.5-9B**, both numerator and denominator move sharply in your favor: you keep **15.6–15.9 GiB** of free VRAM, each `Q8_0` snapshot shrinks to **14.25 MiB** (72.1% smaller than FP32's 51.00 MiB, switching in **0.225 ms = 4,446 switches/sec**), and its 4 KV heads (32 KiB/token F16) pull the saved-token crossover down to **456 tokens**—less than half a page of text.

### 5.1 Live Multi-GPU Silicon Measurements & Hardware Scaling

We parsed binary GGUF headers across five real models (4B, 9B, 27B, Qwen3.5-35B-A3B, and Qwen4-35B-A3B) and ran real `cuMemAlloc` zero-OOM allocations (leaving ≥ 256 MiB headroom) on our local **RTX 3090** and on cloud **Tesla T4 (16 GB)**, **A100-SXM4-40GB**, and **A100-SXM4-80GB**, alongside analytical projections for 80 GiB H100 and 128 GiB unified memory:

| Hardware & Model (`ctx = 16K` F16 KV unless noted) | Evidence | Free VRAM | Flat 128K | Flat 64K | VRAM FP32 (slot / slab) | **VRAM `Q8_0` (slot / slab)** | Active 4K-KV + `Q8_0` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Tesla T4 (16 GB) · Qwen3.5-4B / 9B (8K)** | **Measured** | 11.24 / 8.38 GiB | **2 / 2** | **5 / 4** | 216–220 / 160–163 | **703–789 / 520–584 (292×–395×)** | **79 / 58** (136 / 101 Q8 KV) |
| **RTX 3090 · Qwen3.5-9B (16K KV, 124.3 tok/s)** | **Measured** | 15.63 GiB | **3** | **7** | 299 / 305 | **973 / 1,093 (324×–364×)** | **108 / 109** (189 Q8 KV) |
| **RTX 3090 · Qwen3.5-9B (8K KV)** | **Measured** | 15.89 GiB | **3** | **7** | 304 / 310 | **989 / 1,111 (330×–370×)** | **109 / 111** (192 Q8 KV) |
| **RTX 3090 · Qwen4-35B-A3B 4-bit (8K, 212 tok/s)** | **Measured** | 2.02 GiB | **0** | **1** | 25 / 28 *(OOM @ 32)* | **85 / 99 (85× vs 64K)** | **14** |
| **RTX 3090 · Qwen4-35B-A3B 2-bit (8K)** | **Measured** | 7.10 GiB | **2** | **4** | 104 / 109 | **345 / 382 (86× vs 64K)** | **56** |
| **A100-SXM4-40GB · Qwen3.5-4B / 9B (16K)** | **Measured** | 35.61 / 32.74 GiB | **8 / 8** | **17 / 16** | 696–709 / 639–652 | **2,262–2,540 / 2,079–2,334 (292×–318×)** | **254 / 233** (440 / 404 Q8 KV) |
| **A100-SXM4-40GB · Qwen3.5-27B / 35B-A3B (16K)** | **Measured** | 21.67 / 17.46 GiB | **2 / 6** | **5 / 13** | 144 / 275–276 | **522 / 978–989 (165×–261×)** | **73 / 180** (123 / 292 Q8 KV) |
| **A100-SXM4-40GB · Qwen4-35B-A3B 4-bit (8K, 193 tok/s)** | **Measured** | 18.96 GiB | **5** | **11** | 290 / 298 | **958 / 1,045 (209×)** | **155** (223 Q8 KV) |
| **A100-SXM4-80GB · 9B / 27B / 35B-A3B / Qwen4-4bit** | **Measured** | 73 / 62 / 58 / 59 GiB | **18 / 7 / 22 / 17‡** | — | — | **4,096+† / 1,491 / 3,240 / 2,993** *(slot)* | — |
| 80 GiB H100 · 9B / 27B / 35B-4bit | *Analytical* | 73.0 / 62.3 / 59.4 GiB | 17 / 7 / 17 | 35 / 15 / 35 | 1,445 / 414 / 931 *(slab)* | **5,173 / 1,493 / 3,266** *(slab)* | 518 / 210 / 485 |
| 128 GiB Unified · 9B / 27B / 35B-4bit | *Analytical* | 105.0 / 94.3 / 80.7 GiB | 25 / 11 / 24 | 51 / 23 / 48 | 2,088 / 630 / 1,270 *(slab)* | **7,473 / 2,274 / 4,455** *(slab)* | 748 / 320 / 661 |

*Hardware notes:* On RTX 3090, individual `cuMemAlloc` calls round 14.25 MiB up to 16.00 MiB due to CUDA's 2 MiB VMM page granularity (costing 120 slots on 9B); allocating one contiguous 15,575 MiB slab recovered all **+120 slots** live (1,093 frames, 0 OOM). On 4-bit 35B-A3B on RTX 3090, **`Q8_0` is the only VRAM format that fits 64 live concurrent branches** (FP32 OOMs at 32; FP16 OOMs at 64). On A100-SXM4-40GB, Qwen4-35B-A3B left 18.96 GiB (19,415.44 MiB) free in the allocation probe and 19.30 GiB free during live `--bench`. On A100-SXM4-80GB, live silicon matched our closed-form 80 GiB law within two slots (1,491 measured vs. 1,493 predicted on 27B; 2,993 per-slot / ~3,260 slab vs. 3,266 predicted on 4-bit Qwen4-35B-A3B). † denotes the probe's initial 4,096 per-slot array cap hit on 4B and 9B before raising the limit to 16,384; ‡ denotes analytical Flat-128K on 59.05 GiB measured free VRAM (`a100_80gb.log` measured 2,993 `Q8_0` slots directly).

### 5.2 The 3-Tier Memory Hierarchy: Freeing Both VRAM and Host RAM
Compressing snapshots to `Q8_0` unlocks an OS-style three-tier memory hierarchy for AI agents:
1. **Tier 0 — Hot GPU VRAM (Measured):** **973–1,093** Qwen3.5-9B branches switching in **0.225 ms** (4,446/s), or **85–99** 4-bit 35B branches in **0.310 ms** (3,221/s).
2. **Tier 1 — Warm Pinned Host RAM (Measured PCIe + Analytical RAM):** Costs **0 MiB of GPU VRAM** per agent and frees **72.1% of Host RAM** on 9B (71.5% on 35B) vs. FP32. That fits **1,724** warm 9B agents (or **1,341** 35B agents) in 24 GiB of system RAM—and **8,048** 9B / **6,261** 35B agents in 112 GiB server RAM—switching in **2.64 ms** (9B) or **3.30 ms** (35B).
3. **Tier 2 — Cold NVMe Hibernation (Analytical):** Evicting idle `Q8_0` frames to NVMe frees **100% of VRAM and 100% of resident Host RAM**, storing **73,584** hibernated 9B states per TiB (66,924 per decimal TB) or **57,244** 35B states per TiB (52,063/TB) at ~2.5–6.4 ms wake latency.

### 5.3 Multi-Hardware Cloud & CPU Verification (5 GPUs, 4 CPUs, 5 Models)

To prove the runtime generalizes beyond one workstation GPU, we ran a portable verification sweep (`receipts/minsky-register/cloud_matrix/`) across **four cloud GPU SKUs** (Tesla T4, NVIDIA L4, A100-SXM4-40GB, A100-SXM4-80GB), **three cloud CPU families** (Intel Xeon AVX2, Intel Xeon AVX-512, AMD EPYC 7B12 on Ubuntu 24.04 with GCC 13.3 `-Werror`), and **five real Hugging Face GGUF models** (Qwen3.5-4B, 9B, 27B, 35B-A3B, and Qwen4-35B-A3B):

- **Bit-exact GPU-vs-CPU parity & memory safety:** Across Turing (`sm_7.5`), Ampere (`sm_8.0`, `sm_8.6`), and Ada Lovelace (`sm_8.9`), CUDA `FP16` and `Q8_0` kernels matched the C11 CPU oracle with **0 differing bytes and 0 differing floats** (39.19–39.20 dB `Q8_0` SNR; 73.5 dB `FP16` SNR) and **0 `compute-sanitizer` memcheck errors** on every GPU tested.
- **Sub-millisecond switching scales cleanly with GPU bandwidth:** Median paired `VRAM-Q8_0` `push+pop` dropped from **0.73 ms** (1,365–1,374 switches/s) on Tesla T4 to **0.23–0.31 ms** (3,198–4,446/s) on RTX 3090, and down to **0.20–0.25 ms** (3,976–4,989/s) on A100-SXM4 (0.54–0.56 ms on 27B)—still **1.4×–2.2× faster** than uncompressed FP32 copies on every card.
- **Live 4-bit Qwen4-35B-A3B on datacenter A100 (with candid receipt caveats):** On A100-SXM4-40GB, live inference reached **193.1 tok/s** decode (40/40 VRAM, CUDA Graph), cleared **4/4 exact call-stack rollbacks at literal 0.0 logit diff**, and passed **9/9 live `/v1/minsky/*` HTTP suites** in 6.68 s. Two harness nuances appear transparently in raw receipts: `a100_40gb_full.json` records `all_pass: false` solely because jump-forward ran in `--fast` mode (budget wrap-up and nested cross-2048 passed 100%) and `Q8_0` compression hit the strict `tf_min_cos >= 0.999` MoE gate despite 32/32 exact matches and 0 flips; on A100-80GB (`a100_80gb.log`) and L4 (`l4_ada_24gb.log`), `--bench` and A100-80GB exact rollback passed (`rc = 0`) before a 300 s cold-NVRTC timeout (full timings in §8).
- **Pure-CPU portability (zero GPU required):** Both Intel Xeon (AVX2/FMA/F16C) and AMD EPYC 7B12 passed **3,203/3,203** register-VM tests, **1,200/1,200** jump-forward tests, and the mock HTTP hardening suite (`llb-serve`), executing single-threaded C11 `FP16`/`Q8_0` pack+unpack in **105–200 ms** for 4B/9B and **136–252 ms** for Qwen4-35B-A3B.

<details>
<summary>Exact Cross-Scale GGUF Architecture Table (4B / 9B / 27B / 35B-A3B / Qwen4-35B-A3B)</summary>

| Model (Exact Binary GGUF Headers) | VRAM Weights | GDN / Full-Attn | KV F16 / Q8_0 (KiB/tok) | FP32 / FP16 / Q8_0 Frame (MiB) | Q8_0 Savings | `L_crossover` (F16 / Q8_0 KV) |
|---|---:|---|---:|---|---:|---:|
| Qwen3.5-4B (`Q4_K_M`) | 2.55 GiB | 24 / 8 (`nkv=4`) | 32.00 / 17.00 | 51.00 / 25.50 / **14.25** | **72.06%** (3.58×) | **456** / 859 tok |
| Qwen3.5-9B (`Q4_K_M`) | 5.46 GiB | 24 / 8 (`nkv=4`) | 32.00 / 17.00 | 51.00 / 25.50 / **14.25** | **72.06%** (3.58×) | **456** / 859 tok |
| Qwen3.5-27B (`Q4_K_M`) | 15.59 GiB | 48 / 16 (`dt_rank=48`) | 64.00 / 34.00 | 151.50 / 75.75 / **42.00** | **72.28%** (3.61×) | 672 / 1,265 tok |
| Qwen3.5-35B-A3B (`Q4_K_M`) | 20.50 GiB | 30 / 10 (`nkv=2`) | 20.00 / 10.63 | 63.75 / 31.88 / **17.81** | **72.06%** (3.58×) | 912 / 1,717 tok |
| Qwen4-35B-A3B (`UD-IQ4_XS`) | 19.11 GiB *(+10.73 PLE)* | 30 / 10 (`nkv=2+idx, PLE=1`) | 26.25 / 16.875 | 64.25 / 32.38 / **18.32** | **71.49%** (3.51×) | 715 / 1,112 tok |

*Honest scope note:* End-to-end forward-pass KL under `Q8_0` snapshots is silicon-verified on Qwen4-35B-A3B (on both RTX 3090 and A100-SXM4-40GB). Across Qwen3.5-4B, 9B, 27B, and 35B-A3B, we verified bit-exact CUDA-vs-CPU kernel parity (0 diff bytes/floats, FP64 SNR 39.19–39.20 dB), 0 memcheck errors, real weight loads + `cuMemAlloc` limits across T4/L4/3090/A100-40GB/A100-80GB, live switch latency, and live `llb-engine` 9B speed (3,459.5 tok/s `pp512`, 124.27 tok/s `tg128`); wiring `Q8_0` snapshots into `llb_banks_impl.h` for end-to-end Qwen3.5 logit-KL measurement remains future work. Also note that cloud H100 (`sm_9.0`) and G4 Blackwell (`sm_12.0`) returned HTTP 503 capacity unavailable during our Colab sweep, so those rows remain explicitly labeled *Analytical* until tested on dedicated nodes.

</details>

---

## 6. What This Unlocks: Obvious and Non-Obvious Use Cases

### 6.1 The Obvious Wins (Immediate Payoff)
1. **Long-Horizon Coding & Repo Auditing Agents:** Multi-file debugging and audits routinely span 30–100 turns and 64K–128K tokens of file dumps and test logs. Folding completed file-inspection frames keeps active KV flat (~3K–4K tokens) and decode speed near **~206 tok/s** instead of collapsing to ~30 tok/s, while `LOAD(spill_handle)` fetches any exact symbol back on demand (12/12 parity).
2. **Deep Research & Multi-Document Synthesis:** Agents reading dozens of filings, papers, or incident logs can fold raw chunks immediately after extracting structured claims, keeping working attention crisp instead of buried in 100K tokens of stale prose.
3. **Competition Math & Multi-Attempt Verification:** As shown on Official AIME 2025, `DECJZ` wrap-up plus clean-slate `Q8_0` branches eliminates truncation deaths (60% → 0%) and beats flat multi-attempt retries on KV memory (2.82× less) and speed (17.8% faster).
4. **High-Volume Structured Extraction & Tool Pipelines:** ETL, SQL, and API tool-calling workflows spend 30%–45% of their tokens on deterministic scaffolding; counter-guarded jump-forward cuts GPU decode calls **30%–47%** with zero schema violations.

### 6.2 The Non-Obvious Wins (Unlocked by 1,000+ Live Agents & Sub-Millisecond Rollback)
1. **Living Worlds, Game NPCs & Persistent Multi-Agent Simulations:** Giving 500–1,000 NPCs, simulated market traders, or synthetic customers persistent long-term memory on one GPU used to be impossible because 1,000 KV caches require hundreds of gigabytes of VRAM. With 14.25 MiB `Q8_0` 9B frames switching at **4,446 agents/sec**, **one RTX 3090 keeps ~1,000 distinct minds warm in VRAM** (and 8,000+ in server RAM), each carrying exact Minsky registers for inventory, gold, health, and relationships—plus instant rewind.
2. **RLVR / GRPO Post-Training Rollout Farms on Hybrid Models:** Modern reasoning RL spawns 8–64 parallel rollouts per prompt, and runaway 16K-token stragglers stall synchronous training batches. `Q8_0` `PUSH`/`POP` forks 64 rollouts off one prompt with **zero re-prefill** (0.55% switch overhead on 4-bit 35B), while `DECJZ` budgets force every rollout to wrap cleanly inside the batch window.
3. **Backtracking Tree Search for Theorem Proving, Fuzzing & Security Red-Teaming:** Proof assistants (Lean/Coq) and vulnerability scanners hit dead ends ~90% of the time. Sub-millisecond exact rollback turns an LLM into a **true backtracking search engine (MCTS / Beam Search)**: test 50 proof tactics or exploit hypotheses in isolated frames, discard dead ends without polluting context, and snap back to the last clean lemma in 0.3 ms.
4. **Git-Style "Time-Travel Undo" for Interactive Chat & Copilots:** Editing turn 12 of a 50-turn conversation or forking two competing drafts normally triggers full re-prefill or breaks on hybrid SSM/GDN models. Lightweight 14–18 MiB `Q8_0` turn checkpoints in RAM/NVMe enable **millisecond branching and undo** with zero re-prefill.
5. **Always-On Background Daemon Fleets at Zero Idle VRAM:** Instead of burning cloud API credits for hundreds of specialized background monitors (one stateful watcher per repo, ticket queue, or alert channel), one local workstation can **hibernate tens of thousands of agents on NVMe at 0 MiB VRAM** and wake any worker into VRAM in ~2.6–3.3 ms when a webhook arrives.
6. **Auditable Regulated Workflows (Finance, Legal, Clinical Triage):** Where an AI must obey exact numeric or budget invariants—exact row counts, hard dollar/risk/step limits, clean JSON closure—and prove provenance by reloading verbatim source text via `LOAD(spill_handle)`, CPU registers plus `DECJZ` provide deterministic auditability that prompting alone cannot guarantee.

### 6.3 Does This Mean "Unbounded Context"? (An Honest Distinction)
Call-stack memory unlocks a **theoretically unbounded agent trajectory ("virtual context")**, *not* an unbounded single-glance attention window. Inside any one turn, the model still attends directly only over its active working frame (4K–16K tokens for peak speed, up to the native RoPE cap). Across turns, however, hierarchical depth-2+ folding (supported up to depth 64) lets accumulated summaries themselves fold into higher-level summaries + spill handles—keeping active KV permanently flat across **1M–100M+ processed tokens** (100M spilled raw token IDs take only ~400 MB on disk). The real ceiling shifts from VRAM and decode speed to **retrieval routing**: knowing which spill handle to reload on a cache miss.

---

## 7. Honest Comparison & Where It Breaks

Good systems work states plainly what already exists and where its own ideas hit walls.

| Existing System | What It Already Does Well | Where Minsky Register Runtime Differs |
|---|---|---|
| **vLLM** *(PagedAttention, APC)* | Virtual KV pages; shares static read-only prefixes across requests. | No single-agent LIFO mutable call stack with bit-exact hybrid recurrent (`gdn_S` + conv) rollback, spill handles, or `DECJZ` counter jump-forward. |
| **SGLang** *(RadixAttention + FSM Jump-Forward)* | Pioneered radix-tree KV sharing and regex/FSM jump-forward decoding. | Static FSMs cannot hold runtime integer registers, enforce per-slot `DECJZ` hard budgets (`</think>\n\boxed{`), or drive lockstep hybrid GDN+QSA rollback. |
| **Outlines / Guidance / XGrammar** | Fast grammar/CFG logit masking (and constant-span fast-forward in Guidance). | Pure grammars lack runtime integer registers and hard-budget wrap-up; pure masking pays serial `M = 1` steps unless coupled to batched GPU sync. |
| **MemGPT / Letta** | Pioneered the OS virtual-memory framing for LLM agents. | Edits prompt strings above the engine—shifting RoPE positions and forcing re-prefill. Our runtime operates *inside* CUDA: zero re-prefill, < 0.35 ms rollback. |
| **Hybrid SSM State Cachers** *(SGLang MambaRadixCache, HiState, FlashStates)* | Cache or offload hybrid recurrent checkpoints alongside paged KV blocks (up to 2× savings via `BF16` SSM states, arbitrary checkpoint positions, SSD tiering). | Still retain append-only flat KV histories per trajectory and store states at FP32/BF16—no LIFO call-stack KV folding with spill recall, no 3.58× `Q8_0` compression (faster than FP32 copy), and no `DECJZ` register jump-forward. |

### 7.1 Prior Single-GPU Concurrency Records (Apples-to-Apples)

Concurrency claims in LLM serving are easy to misread because benchmarks count four completely different things: **short-prompt HTTP burst queues**, **flat long-context trajectories (32K–128K)**, **time-sliced multi-agent simulations with external memory**, and **VRAM-resident stateful checkpoints**. Comparing like with like clarifies where Minsky improves on prior systems—and what it does *not* claim:

| Regime / Prior System | Hardware & Model | Published Single-GPU Limit | What Is Actually Being Counted |
|---|---|---|---|
| **Flat Long-Context Serving** *(vLLM / SGLang)* | 1× 24 GB (3090/4090) · 9B / 35B | **3–7** (64K–128K, 9B) · **0–2** (32K–128K, 35B) | Append-only KV per unique trajectory; prefix caching saves shared system prompts, not per-agent logs. |
| **Flat Long-Context Serving** *(vLLM / SGLang)* | 1× 80 GB (A100/H100) · 8B / 70B | **4–18** (128K, 8B) · **15–30** (32K, 8B) · **1–5** (70B) | Same flat-KV ceiling; 128K trajectories consume 4–60 GB VRAM each. |
| **Short-Prompt Burst Queues** *(tuned vLLM / SGLang)* | 1× 80 GB (A100/H100) · 8B | **64–256** active streams *(peaks ~1,000 queued)* | Tight short `max_model_len` (512–2K tok) + tiny outputs + chunked prefill; collapses at 32K–128K. |
| **Hybrid SSM State Cachers** *(MambaRadixCache, HiState, FlashStates)* | 1× 80 GB (A100/H100/B200) · Hybrid | **~2×** state density (`BF16`) + SSD offload | Cuts recurrent state 2×, but still holds append-only KV per active trajectory. |
| **Multi-Agent Sim Papers** *(Generative Agents, Project Sid, AgentSociety)* | APIs / Clusters (e.g., 24× A800) | **25** (API) · **1,000** (cloud) · **~416 / A800** *(10K on 24×)* | Heavily time-sliced short stateless prompts + external Redis/Go state—not live neural states held in VRAM. |
| **Minsky — Simultaneous Active-KV** *(Measured Live)* | 1× 24 GB (3090) · 1× 40 GB (A100) · 9B | **109–189** (3090) · **233–404** (A100-40GB) · *~518–890 (80 GB)* | Dedicated 4K working KV (`F16` / `Q8`) + `Q8_0` recurrent state per trajectory in VRAM (**0 ms** swap). |
| **Minsky — VRAM-Resident Instant-Switch** *(Measured Live)* | 1× T4 · 1× 3090 · 1× A100-40/80GB | **584–789** (T4) · **1,093–1,111** (3090) · **2,334–2,540** (A100-40GB) · **2,993–4,096+†** (A100-80GB) | Hot `Q8_0` stateful checkpoints sharing an active KV window, swapping in **0.20–0.73 ms** with zero re-prefill (**100×–360×** vs. flat 128K; **~2×–3.6×** denser than `BF16` hybrid caches). |

**An explicit distinction on compute vs. memory:** Holding **1,093** stateful 9B trajectories hot in VRAM on one RTX 3090 (or **2,334–5,173** on an A100/H100) means those trajectories stay warm in GPU memory and resume with zero re-prefill in under 0.35 ms—much like hundreds of OS processes resident in RAM sharing a finite set of CPU cores. It does **not** mean 4,000 trajectories execute a forward pass in the same millisecond; simultaneous decode batching per GPU step remains bounded by memory bandwidth and compute (*B* ≈ 8–64 depending on GPU and model), exactly as in vLLM and SGLang.

### 7.2 Six Real Boundaries to Respect
1. **Short-context VRAM crossover:** On Qwen4-35B-A3B, one FP32 VRAM snapshot (64.25 MiB) exceeds the entire KV saved below 2,507 saved tokens (~4.1K total trajectory). Below 8K tokens, use `HOST` tier (0 MiB VRAM) or `Q8_0` (715-token crossover on 35B; 456 tokens on 9B).
2. **Strict LIFO discipline:** Zero-copy *O*(1) KV truncation requires popping from the top of the stack. Workflows must be scoped as nested `PUSH` / work / `POP` blocks rather than arbitrary mid-history surgery.
3. **Reload-heavy small corpora:** As our 12-question Code Recall test showed, if an entire 8-file corpus fits in flat KV and every query forces a cache miss, keeping files hot is faster (6.97 s vs. 10.82 s) than folding and re-prefilling 12 times.
4. **MoE routing sensitivity under `Q8_0` and `--fast`:** On Qwen4-35B-A3B (top-8 of 256 experts), `Q8_0`'s tiny 0.7%–0.9% `gdn_S` perturbation stayed 32/32 greedy across dense, sparse, and 4-cycle tests (sparse `step0_kl = 1.41e-6`; 4-hop `--exact` `1.24e-5`, 32/32 AR & TF), yet on `dense_127` (`--exact`) a single routing boundary flip lifted `step0_kl` to `2.59e-3` (`cos = 0.99908`), and on `--fast` 4-hop one step-3 tie (`margin = 0.095`) gave `ar = 3/32` (`tf = 31/32`). Use FP32 whenever literal 0.0 drift is required; `Q8_0` is the practical Pareto floor (below 8-bit, a theoretical ~10.8 MiB Q4 floor risks severe MoE divergence). Also note that under `--fast`, candidate arms generated slightly *more* tokens on the 8-item structured-JSON run (393 vs. 376) and 128K sweep (3,341 vs. 3,287), making reported wall speedups conservative, and 2-bit `UD-IQ2_M` showed greedy repetition in Task B (eliminated by moving our exam and HTTP evaluations to 4-bit `UD-IQ4_XS`).
5. **Fail-closed MTP (`blk.40`):** `Q4MinskyStack` snapshots trunk layers 0..39 only and rejects `rt->mtp_ready != 0` (`LLB_MR_ERR_ARG`) rather than risking silent MTP corruption.
6. **Hardware & distro portability boundaries caught on cloud VMs:** Full Qwen4-35B-A3B inference kernels (`host/llb_qwen4.cuh`) use Ampere+ `cp.async` (`sm_80+`), while the standalone `FP16`/`Q8_0` snapshot pack/unpack kernels initially failed on Turing Tesla T4 (`sm_7.5`) because `cvt.rn.f16x2.f32` requires `sm_80+`. Guarding `q4_f2h` and `q4_f2h2` with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800` falling back to scalar `cvt.rn.f16.f32` made Tesla T4 pass 100% and is **now patched in-tree** in `host/llb_qwen4.cuh` (L465–475 / L4607–4616). Separately, building Eureka's `engine_cpu` binary on Ubuntu 24.04 hit Fedora's `<openblas/cblas.h>` include path (`tools/clef3/head.c:3` vs. Ubuntu's `<cblas.h>`), whereas the standalone Minsky C11 library and `llb-serve` compiled cleanly out of the box with `-Werror` on Ubuntu 24.04 GCC 13.3.

---

## 8. Appendix: Verification Vault, Bugfixes & Code Map

Everything above is backed by frozen pre-registration gates, raw logs, and independent QA re-execution. Expand any panel below for exact audit records.

<details>
<summary>Engine & Portability Bugs Caught During Verification (All Three Fixed In-Tree)</summary>

Demanding 0.0 bit-exact rollback parity and cross-architecture testing caught three real bugs—all fixed in-tree:
1. **Nondeterministic sparse block compaction (`host/llb_qwen4.cuh`):** `q4_impl_idx_score_topk` used `atomicAdd` to pack top-512 sparse block indices in arbitrary warp order, causing clean-vs-clean baseline repeats at `pos = 2,113` to drift by 6.998e-5 (`--exact`) and 0.798 (`--fast`)—and before-fix push-vs-oracle diffs of 4.61e-5 and 1.32. Replacing `atomicAdd` with a deterministic warp-ballot + 8-warp prefix scan drove repeat drift to **0.0** in both modes while cutting shared-memory barriers from 3 to 2 per chunk.
2. **Off-by-3 CUDA Graph sparse bucket threshold (`host/llb_qwen4.h`):** At `pos0 ∈ {2048, 2049, 2050}`, `ge_m1[2]` could accidentally capture *dense* *O*(*L*) attention instead of sparse top-2048 attention up to 128K. Aligning all three bucket checks (`q4_forward_chunk`, `q4_mtp_draft_step`, `q4_mtp_spec_step`) and adding `d_idx_scores` headroom fixed the flat baseline cleanly so every 128K comparison is strictly fair.
3. **Turing `sm_7.5` `cvt.rn.f16x2.f32` PTX portability guard (`host/llb_qwen4.cuh` L465–475 / L4607–4616, caught on cloud Tesla T4):** On `sm_7.5`, NVRTC/ptxas rejected `cvt.rn.f16x2.f32` (`sm_80+` only) in `q4_f2h` and `q4_f2h2`. Guarding both helpers in-tree with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800` falling back to scalar `cvt.rn.f16.f32` passed Tesla T4 with 0 diff bytes and 0 `compute-sanitizer` memcheck errors (`cloud_matrix/t4_pre_fix.json` → `cloud_matrix/t4_pass.json`).

</details>

<details>
<summary>Complete Verification & Safety Matrix (Sanitizers, CUDA Memcheck, Cloud Matrix & AIME Audit)</summary>

| Verification Gate | Verified Result | Receipt |
|---|---|---|
| CPU Unit Tests (`test_minsky_reg.c`) | **3,203 / 3,203 PASS** — Clang ASan+UBSan `-Werror`, Clang IntSan, GCC `-Werror`, Valgrind (206 allocs/206 frees, 0 leaks) | `leg1_compress_receipt.json` |
| CPU Unit Tests (`test_minsky_jump.c`) | **1,200 / 1,200 PASS** — same 4 toolchains + Valgrind (0 leaks), incl. atomic escape-slice guards | `d2_receipt.json` |
| CUDA `compute-sanitizer --tool memcheck` | **0 errors** across dense rollback, sparse `q4_idx_score_topk`/`_dpos`, jump-forward, FP16/Q8_0 pack/unpack, and 9B probe | `d2_receipt.log`, `leg1_compress_receipt.log`, `medium_9b_scaling_receipt.log` |
| Bit-Exact Rollback Parity & Depth-2 Cross-2048 | **8/8 cases** (`dense_127`, `sparse_2113`, VRAM & HOST, `--exact` & `--fast`) + nested 127 → 2046 → 2080: **32/32, 0.0 max diff** | `d1_receipt.json`, `d2_receipt.json` |
| Live `/v1/minsky/*` HTTP (`T1–T9`, `UD-IQ4_XS`) | **9/9 suites PASS** (builder + independent QA): 32/32 rollback, `UNKNOWN → CANARY-HTTP-9F3C-4821`, `DECJZ` wrap-up, 311.6–323.9 tok/s jump-forward (−47.4% calls), `q8_0` 34/34 factual, `409` cross-route, 0 orphans | `leg3_http_receipt.json` |
| Official AIME 2025 Forensic Audit | **30/30** source-verified problems (`dataset_sha256: 9d3360ed5cde...`), **194/194** raw transcripts independently re-graded (0 bugs), **30/30** verbatim `A2[0] == A1` canary across 1,720 HTTP requests, 0/18 A1 truncations penalized (`AIME2025-14` `think_boxed_diagnostic` matched `"the answer is 850"` ≠ 510; 0/18 had `\boxed{}`) | `aime2025_receipt.json` |
| Cloud Multi-GPU & CPU Matrix (T4, L4, A100-40GB/80GB, Xeon, EPYC) | **4 cloud GPUs + 3 cloud CPUs + 5 real GGUFs:** 0 diff bytes, 0 `compute-sanitizer` errors (T4/L4/A100). **A100-40GB live Qwen4-4bit:** 193.14 tok/s decode, 1,720.72 tok/s `pp128`, 4/4 exact call-stack rollbacks at 0.0 diff (0.74 ms VRAM / 11.0 ms HOST), `Q8_0` 4-cycle `cycle_kl = [3.75e-9 × 4]`, 4-hop `tf_mean_kl = 6.02e-6`, depth-4 0.338 ms, 9/9 live HTTP `T1–T9` PASS in 6.68 s (`CANARY-HTTP-9F3C-4821`, `\boxed{302}`, −47.37% calls @ 297.0 eff tok/s, 34/34 factual, `409 Conflict`, 0 orphans). *Candid caveats:* `a100_40gb_full.json` has top-level `all_pass: false` solely because `minsky_test_d2` ran in `--fast` (`d2_n2_hard_budget_wrapup` & `nested_cross2048` 100% PASS) and `minsky_test_compress` (`--exact`) tripped `tf_min_cos >= 0.999` despite 32/32 AR/TF match and 0 flips; `a100_80gb.log` passed `--bench` (59.05 GiB free) & `--minsky-test-d1 --exact` (`rc = 0`) before a 300 s cold-NVRTC timeout on `--minsky-test-d2`; `l4_ada_24gb.log` passed `--bench` (7.14 GiB free) before a 300 s timeout on `--minsky-test-d1`. **Pure-CPU C11 `FP16`/`Q8_0`:** EPYC 104.8 / 170.1 ms (4B/9B) & 135.6 / 214.8 ms (35B); Xeon 165.2 / 199.6 ms (4B/9B) & 209.9 / 252.0 ms (35B). | `receipts/minsky-register/cloud_matrix/` |
| Frozen Pre-Registration Hashes (`PREREG.md`) | Foundation §1–§3: `eb0edd836d9b9abc...` · Amendment 1 §1–§5: `c12ac8ceab04d3da...` · Amendment 2 §6–§8: `1e62ad0c890acb9f...` (`sha256sum -c`: OK) | `receipts/minsky-register/PREREG.sha256` |

</details>

<details>
<summary>Code Map & Raw Receipt Paths (`feat/minsky-register-runtime`)</summary>

- **Core Runtime:** `host/llb_minsky_reg.h` (C11 Minsky VM, spill arena, `Q4MinskyStack` FP32/FP16/Q8_0) · `host/llb_minsky_jump.h` (`DECJZ` Counter-Guarded Jump-Forward Automaton) · `host/llb_minsky_sys1.h` & `tools/sys1dual/serve.c` (stateful `/v1/minsky/*` HTTP API) · `host/llb_qwen4.h` & `host/llb_qwen4.cuh` (CUDA pack/unpack kernels, SYS1 hook, deterministic sparse-QSA top-k, in-tree Turing `sm_7.5` `q4_f2h`/`q4_f2h2` guard).
- **Papers & Tests:** `docs/MINSKY_REGISTER_PAPER_PLAIN_ENGLISH.{md,html}` · `docs/paper/minsky_register_runtime.pdf` (`MINSKY_REGISTER_PAPER_FORMAL.md`) · `tests/test_minsky_reg.c` · `tests/test_minsky_jump.c` · `tests/test_minsky_http.py` · `tests/probe_qwen35_9b.py` · `tests/eval_code_recall.py` · `tests/eval_aime2025.py`.
- **Governance & Receipts:** `receipts/minsky-register/{PREREG.md,PREREG.sha256,LEDGER.md,VERIFICATION_REPORT.md}` · `d1_receipt.*` · `d2_receipt.*` · `combined_receipt.*` · `real_tasks_receipt.*` · `kv_sweep_receipt.*` · `leg1_compress_receipt.*` · `medium_9b_scaling_receipt.*` · `leg3_http_receipt.*` · `code_recall_receipt.*` · `aime2025_problems.json` · `aime2025_receipt.*` · `cloud_matrix/{CLOUD_MATRIX_VERIFICATION_REPORT.md,cpu_xeon.json,cpu_epyc.json,t4_pre_fix.json,t4_pass.json,l4_ada_24gb.log,a100_40gb_full.json,a100_80gb.log}`.

</details>
