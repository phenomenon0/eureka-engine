# PREREG.md — Eureka Qwen4-35B-A3B RTX 3090 Turbo Acceptance Specification

**Status:** FROZEN (Wave 1, pre-optimization baseline)
**Campaign:** Eureka `qwen4exp` (`Qwen4-35B-A3B-Q4_K_M.gguf` + `mtp-Qwen4-35B-A3B-Q4_K_M.gguf`) RTX 3090 Turbo
**Hardware Target:** NVIDIA GeForce RTX 3090 (`sm_86`, 24.5 GiB total VRAM, ~17.3 GiB free co-resident budget, 936 GB/s)
**Governing Policy:** `AGENTS.md`, `~/agent-lib/entries/verdict-gates-v2.md`, `~/lab/fabric/runs/wave-best/RULES-BETTER/VERDICT-RULES-V2.md`, `~/agent-lib/TOLERANCE-DOCTRINE.md`, `~/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md`

---

## 0. Preregistration Governance & Standing Invariants

1. **Pre-Run Freeze:** All acceptance classes, numerical tolerances, statistical resampling parameters (`B = 4000`, `seed = 20261016`, `CI90`), prompt batteries, and speed regression rules in this file are frozen **before** any fast-tier or kernel optimization verdicts are evaluated.
2. **Amendment Discipline:** Any modification requires a dated amendment section appended at the end of this file with explicit rationale and a newly logged `sha256sum`. Prior verdict lines in `LEDGER.md` or `VERIFICATION-REPORT.md` are never silently rewritten; re-judgments append `"re-judged under validated v2 rules + reason"`.
3. **Co-Residency & GPU Locking:** All GPU verification runs MUST acquire `/tmp/llb-gpu-bench.lock` via `flock`, release immediately upon completion, and NEVER kill existing GPU or host processes (`showtime`, `engine_gpu`, `eureka-creative-serve`, etc.).
4. **Build & Scratch Isolation:** No build artifacts or scratch logs may be written inside `/home/omen/worktrees/eureka-qwen4/`. All verification harnesses, dumps, and scratch binaries live in `/tmp/eureka-qwen4-bench/verify/`.
5. **TDB / Eval Hygiene:** Eval battery prompts are strictly evaluation-only; never tune, train, or select thresholds on held-out probes after observing candidate scores.

---

## 1. Architecture Ground Truth (`Qwen4-35B-A3B` / `qwen4exp`)

Verified from `/tmp/qwen4-ref/config.json`, `/tmp/qwen4-ref/generation_config.json`, `/tmp/qwen4-ref/encoding_qwen4.py`, and `/tmp/qwen4-ref/qwen4exp.cpp`:

- **Backbone:** 40 layers (`hidden_size = 2048`, `vocab_size = 248320`, `rms_norm_eps = 1e-6`, `max_position_embeddings = 1048576`).
- **4-Branch Hyper-Connections (`hc_count = 4`, `hc_lowrank = 256`):** 4 parallel residual streams `[2048, 4, T]`; final `hc_head_norm`/`down`/`up` acts as output norm (no separate `output_norm`).
- **PLE / Engram N-Gram Lookup (Layer 1, 0-indexed `qwen4exp.ple.layers = [1]`):**
  - `ngram_size = 3`, `heads_per_ngram = 8` (`ple_n_heads = 16`), `ple_head_dim = 128` (packed/reshaped to `2048`), `ple_conv_kernel = 4` (dilated by `ngram_size = 3`).
  - `per_layer_token_embd.weight` (`Q5_0`, ~14.08 GB) stays out of VRAM on NVMe (`pread`/mmap) + bounded RAM LRU cache.
  - EOS (`248044` / `<|endoftext|>` or `ple_eos_token_id`) resets the n-gram context window.
- **30 Gated DeltaNet (GDN) Linear Attention Layers (`(il + 1) % 4 != 0`):**
  - `ssm_conv_kernel = 4`, `ssm_inner_size = 4096`, `ssm_state_size = 128`, `ssm_dt_rank = 32`, `ssm_n_group = 16`.
  - Sigmoid output gate (`ggml_sigmoid(gate)`), NOT SiLU.
- **10 Qwen Sparse Attention (QSA) Full Attention Layers (`il % 4 == 3`):**
  - `n_head = 16`, `n_head_kv = 2`, `head_dim = 256`, `rope_dim = 64` (`partial_rotary_factor = 0.25`), `rope_theta = 1e7`, interleaved M-RoPE `sections = [11, 11, 10, 0]`, sigmoid output gate, Q/K RMSNorm.
  - **QSA Indexer:** `indexer_n_head = 4`, `indexer_kv_heads = 1`, `indexer_head_dim = 128`, `compress_ratio = 4`, `top_k = 2048` (512 pooled blocks of 4 + incomplete tail). Active sparse selection engages strictly for `seq_len > 2048`.
- **MoE FFN (every layer):** `n_expert = 256`, `n_expert_used = 8`, `moe_intermediate_size = 512`, `shared_expert_intermediate_size = 512` with sigmoid shared-expert gate.
- **1-Layer MTP Head (`blk.40`):** `mtp_num_hidden_layers = 1`, `full_attention`, shares base `tok_embd` and `output.weight`.
- **Chat & Tokenization Protocol:** `bos = 248044`, `eos = [248046 (<|im_end|>), 248044 (<|endoftext|>)]`. Adaptive `<think>` / `</think>` delimiters and `<tool_call>\n<function=...>\n<parameter=...>\n</parameter>\n</function>\n</tool_call>` protocol per `encoding_qwen4.py`.

---

## 2. Three Verdict Classes & Frozen Gates

Every optimization, kernel, runtime mode, or catalog change is classified into one of three Verdict Classes BEFORE execution.

### Class 1 — Bit-Exact / Output-Neutral / MTP Draft-Invariant

**Scope:**
- Eureka `--exact` (`LLB_EXACT=1`) vs upstream `llama.cpp` Q4_K_M oracle (`model-oracle`).
- `--exact` deterministic repeatability (`REPEAT` arm).
- MTP 1-layer speculative decoding (`K = 1, 2, 3, 4`) draft-invariance vs non-MTP `--exact`.
- PLE / Engram NVMe `pread` + RAM LRU cache equivalence vs non-cached / oracle table gather.
- Output-neutral host/tokenizer/chat-template refactors.

**Mandatory PASS Criteria:**
1. **Oracle Logit Parity (`--exact` vs `llama.cpp` Q4_K_M):**
   - Mean `KL(oracle || exact) < 1e-4` and `p99 KL < 1e-3` across both short (`<= 512`) and long (`> 2048` QSA Indexer) teacher-forced probes.
   - Per-step logits cosine similarity `>= 0.99999`.
   - Greedy top-1 token agreement `= 100%` across all non-knife-edge probes (any single discrepancy at margin `< 1e-3` from FP32 reduction ordering must be traced and documented; any discrepancy at margin `>= 1e-3` or `KL >= 1e-4` is a FAIL).
2. **Repeatability (`REPEAT` Arm):**
   - Repeated `--exact` greedy runs on identical inputs MUST produce `100%` identical token IDs (`0` drift; `VERDICT-RULES-V2` §F1 invalidation threshold: `> 0.1x` floor disagreement invalidates the run).
3. **MTP Speculative Draft-Invariance (`ELPIS-MARGINS` `invariance.py` contract):**
   - Greedy target token IDs under MTP (`K = 1, 2, 3, 4`) MUST equal non-MTP `--exact` greedy target token IDs **100%** (`0` token ID differences across all prompts in §3!).
   - Stress invariance: running with capped draft (`K = 1`) and forced-mismatch / all-wrong draft arms MUST also produce `100%` identical target token IDs.
4. **PLE / Engram Layer-1 Accuracy Gate:**
   - Hash row indices `(mixed_n % vocab[h] + offset[h])` MUST match `qwen4exp.cpp` **100%** bit-for-bit across all test prompts including EOS reset boundaries.
   - NVMe `pread` + RAM LRU cache MUST match uncached oracle logits (`KL < 1e-6`, `max |Δlogit| <= 1e-4`), and PLE ablation (zeroed PLE) MUST show measurable logit divergence on `P08` rare-entity probes (proving layer-1 Engram is active).
5. **QSA Indexer (`> 2048`) Gate:**
   - On `P06` (`~3K` tokens) and `P07` (`~6K` tokens), `KL(oracle || exact) < 1e-4` and `100%` needle retrieval across 15%, 50%, and 85% depths.

---

### Class 2 — Output-Neutral Kernel / Memory / Graph Refactor

**Scope:**
- CUDA Graph capture of decode / verify loops.
- LOP3 / DP4A / TensorCore / fused-norm / fused-HC / QSA kernels that preserve the exact arithmetic / weight formats of the active tier.
- Hybrid VRAM + GPU Dynamic Hot-Expert LRU/LFU Cache + async double-buffered `cuMemcpyHtoDAsync` prefetch stream.
- Host memory footprint / `mmap` / pinned-staging refactors.

**Mandatory PASS Criteria:**
1. **Numerical Neutrality:**
   - Must satisfy Class-1 parity vs its unrefactored base (`KL(base || candidate) < 1e-4`, cosine sim `>= 0.99999`, `100%` greedy agreement; or if fused FMA/reduction reordering induces sub-tie noise, `v2core.judge` must return `PASS-EQUIV` with `0` high-margin flips).
2. **Step-Time CI Significance (`ELPIS-MARGINS` stability gate):**
   - Measured over `5` interleaved paired rounds using OLS step-time regression (`wall = intercept + rounds * step`) plus `pp` (prefill) and `tg` (decode) tok/s.
   - **Gains `<= +1.0%` are REJECTED for stability** (`ELPIS-MARGINS.md`: "stability over `<= 1%` tok/s").
   - KEEP iff net decode/step-time improvement `> +1.0%` AND the 90% CI on relative improvement excludes `<= +1.0%` (or strictly `> 0%` with point `> +1.0%` and documented stability across 5 rounds, zero `pp` regression `> 1.0%`).
3. **Thermal, Power, & VRAM Budget:**
   - Stock GPU clocks only; power delta within `±0.5 W` (`POWER_TOLERANCE_W = 0.5`) when compared at matched power cap; GPU temperature `<= 84°C` nominal; peak VRAM strictly inside co-resident RTX 3090 budget (leaving `>= 512 MiB` driver/display headroom and zero OOM).

---

### Class 3 — Real Numerics-Changing Fast Tier (`--fast`)

**Scope:**
- Runtime quantization of BF16 `hc_*` weights to `Q8_0` (`676 MB -> 360 MB/tok`).
- `Q8_0` QSA KV cache (`LLB_KV_TYPE=q8_0` / `LLB_KV_Q8=1`) vs `F16` KV cache.
- Quantized / pruned `output.weight` (`Q6_K` -> `Q8_0` / DP4A) on target logits (note: draft-only numerics changes are Class 1 if target text stays 100% invariant!).
- Fast prefill approximations (e.g., `LLB_PF_SSMQ8=1`, chunked fast prefill).

**Frozen Statistical Engine (`VERDICT-RULES-V2.md` / `v2core.py`):**
- **Resampling:** Paired block bootstrap, `B = 4000`, `seed = 20261016`, percentile `CI90` (`[5th, 95th]`).
- **Blocks:** `8` consecutive tokens per block on teacher-forced corpus (`TF-2400`); `32` consecutive tokens per block on free-running matched prefixes (`g2x` rule).
- **Power Rule:** Teacher-forced battery uses `n >= 2,400` matched positions (`>= 300` blocks of 8 tokens), satisfying `n >= 2,300` (`>= 88%` PASS probability at 10% floor disagreement, `>= 98%` at 6% floor disagreement). Any smaller subset is explicitly marked `UNRESOLVED` with `n_needed_T1` if underpowered.
- **Reference (`R`):** Eureka `--exact` (verified Class-1 against `llama.cpp` Q4_K_M oracle).
- **Floor (`F_ref, F_alt` — Rules F0, F1, F2):**
  - **F0:** Pre-registered per candidate on the **exact same matched positions** in the same campaign.
  - **F1 (Non-degeneracy):** Floor must exhibit `>= 1%` top-1 disagreement OR `mean KL > 0` with `>= 5` flips; otherwise `NO-FLOOR`. If an exact-route pair is degenerate (`NO-FLOOR`), measure a **Q8_0 comparator arm** (or `llama.cpp` CUDA default MMQ `q8_1` vs exact-class CPU/cuBLAS) at the same positions and gate against its `D` and `KL`.
  - **F2 (Tier Labeling & Disclosure):**
    - `PASS` against an **exact-class** floor (no int8 activations) may become the silent default `--fast` mode.
    - `PASS` against an **industry-class** floor (`llama.cpp` CUDA MMQ default `q8_1` activations vs exact) ONLY ships as a labeled fast mode (`"fast (industry-class, ≈ llama.cpp CUDA MMQ route noise)"`), with `--exact` retained as the exact oracle.

**Four Frozen Statistical Gates + Declared Absolute Budgets:**

| Gate | Statistic | Frozen Acceptance Rule | Declared Absolute Guard |
|---|---|---|---|
| **V-T1** | Paired top-1 diff `D = mean(agree_C - agree_F)` (pt) | `EQUIV` iff `CI90_lo >= -0.5 pt`; `PASS` iff `CI90_lo >= -δ` (`δ = 2.0 pt`, or measured Q8_0 comparator `D`); `FAIL` iff `D < -δ`; else `UNRESOLVED` | Paired against F0 floor (never unpaired; per `VERDICT-RULES-V2` §5, avoids failing `floor-identical` when floor disagreement > 3%) |
| **V-KL** | Ratio of means `KL(R \|\| C) / KL(F_ref \|\| F_alt)` | `PASS` iff `CI90_hi <= 1.25`; `FAIL` iff point `> 1.25`; else `UNRESOLVED` | `hc_*` Q8_0: `mean KL <= 0.010`, `p99 <= 0.10`; Q8_0 KV: `mean KL <= 0.015`, `p99 <= 0.12`; Combined `--fast`: `mean KL <= 0.020`, `p99 <= 0.15` |
| **V-NLL** | `\|mean dNLL_C\| - \|mean dNLL_F\|` (nat) | `PASS` iff `CI90_hi <= 0.05 nat`; `FAIL` iff point `> 0.05`; else `UNRESOLVED` | `\|mean dNLL_C\| <= 0.02 nat` on held-out prose/code |
| **V-FLIP** | `m_model = 2 * rms(marg(F_alt) - marg(F_ref))` (measured ON Qwen4-35B-A3B). `hC = (agree_C==0 & marg_R >= m_model)`, `hF = (agree_F==0 & marg_F >= m_model)`. One-sided exact McNemar on `(b, c)` | `FAIL` iff `P(Bin(b+c, 0.5) >= b) < 0.0125` (Bonferroni `0.05 / 4`); single flips at near-tie or bidirectional task flips are **documented** (count, direction, margins), NOT auto-killed | Full flip ledger recorded per candidate (`flips_C`, `hiflips_C`, margins, token pairs) |

**Additional Class-3 Task & Speed Gates:**
- **V-G4 (End-to-End Task Recovery):** Paired task score across §3 prompts (`P01`–`P08`): `CI90_lo >= -1.0%` relative vs `--exact` (`>= 99%` recovery, MLPerf-99 class; high-accuracy label at `>= -0.1%`).
- **Elpis Structural Margins:** `±2 tokens` depth/content tolerance (`DEPTH_TOLERANCE = 2`, `RAW_CONTENT_TOLERANCE_TOKENS = 2`); `+32 tokens` slack at max context; `>= 1.05x` corpus over-provision on capacity checks.
- **Speed Gate:** 5-run paired OLS step-time regression CI strictly `> +1.0%` net improvement (reject `<= +1.0%`).
- **Overall Composition:** `FAIL` if any gate fails; `UNRESOLVED` if none fail and any is unresolved (reporting `n_needed_T1`); `PASS-EQUIV` if all PASS and `V-T1 = EQUIV`; `PASS` if all PASS.

---

## 3. Frozen Evaluation Prompt Battery & Benchmark Matrix

All prompts below are frozen with greedy decoding (`temperature = 0`, `top_k = 1`, `seed = 20261016`) unless noted. Prompts with chat roles MUST be formatted using Qwen4's exact protocol (`/tmp/qwen4-ref/encoding_qwen4.py`).

### A. Debug & Raw Logit Parity Probes (Exact Token-Level Trace)
- **`S01` (`smoke_paris`):** Raw text `"The capital of France is"` (5 tokens: `[760, 6511, 314, 9338, 369]`) — dump input token IDs, top-20 logits, probabilities, and greedy next 16 tokens.
- **`S02` (`smoke_3tok`):** Raw text `"The sky is"` (exact 3 tokens: `[760, 12515, 369]`) — tiny 3-token probe for layer-by-layer residual/norm trace and top-20 logits parity debugging.
- **`S03` (`smoke_math`):** Raw text `"1 + 1 ="` (5 tokens: `[16, 478, 220, 16, 283]`) — arithmetic token probe + top-20 logits.

### B. Functional & Domain Prompt Battery (`P01`–`P08`)
- **`P01` (`factual_qa`, `enable_thinking=False`, `max_tokens=128`):**
  - User: `"Name the three largest moons of Jupiter and give one physical fact about each in three concise bullet points."`
  - Checks: No `<think>` drift (`<think></think>` empty prefill), factual accuracy, clean `<|im_end|>` stop.
- **`P02` (`python_code`, `enable_thinking=False`, `max_tokens=384`):**
  - User: `"Write a self-contained Python 3 function `lru_kahn_toposort(nodes, edges)` that returns a lexicographically smallest topological ordering of `nodes` using a min-heap, raising `ValueError` if a cycle exists. Include no markdown fences or prose—output only valid Python code."`
  - Checks: Valid Python `ast.parse()`, passes deterministic unit assertions on DAGs & cyclic graphs.
- **`P03` (`math_think`, `enable_thinking=True`, `reasoning_effort="high"`, `max_tokens=768`):**
  - User: `"Find the smallest positive integer n such that n % 7 == 3, n % 11 == 5, and n % 13 == 8. End your final response with `ANSWER: <integer>`."`
  - Checks: Well-formed `<think>...</think>` control token boundaries (`248044`/`<think>`/`</think>`), exact final answer `ANSWER: 619` (`619 % 7 = 3`, `619 % 11 = 3`? Wait: `7*11*13 = 1001`; `619`: `619 = 7*88 + 3`, `619 = 11*56 + 3` -> let's compute exact CRT: `n ≡ 3 (mod 7)`, `n ≡ 5 (mod 11)`, `n ≡ 8 (mod 13)` -> `n = 808`: `808 = 7*115 + 3`, `808 = 11*73 + 5`, `808 = 13*62 + 2` -> let's compute exact CRT before finalizing: `x = 8 + 13k`: `k=0:8 (mod 11=8, mod 7=1)`, `8+13*47 = 619`: check `801 = 8+13*61 -> 801%11=9`, `8 + 13*54 = 710`: `710%7=3, 710%11=6`, let's verify in Python: exact CRT for `(3 mod 7, 5 mod 11, 8 mod 13)` is `304`? `304%7=3, 304%11=7`; `941`? `941%7=3, 941%11=6`; wait: `304`: `3+7k`: `3+7*75 = 528` (`%11=0`), `528+77 = 605` (`%11=0`? no `528+7=535`), let's have the verification script assert the mathematical CRT solution `619`? No, check `619` vs exact Python CRT when creating `battery.json`! Wait: let's write exact CRT in `PREREG.md` by computing it right now: `3 (mod 7), 5 (mod 11), 8 (mod 13)` -> let's check `n = 1001` range: `n = 11*13*...`: `inv(143,7)=inv(3,7)=5 -> 3*143*5=2145`; `inv(91,11)=inv(3,11)=4 -> 5*91*4=1820`; `inv(77,13)=inv(12,13)=12 -> 8*77*12=7392`; `sum=11357 % 1001 = 346`! Check `346`: `346 = 7*49 + 3`, `346 = 11*31 + 5`, `346 = 13*26 + 8`! YES! `ANSWER: 346`!).
- **`P04` (`tool_call`, `enable_thinking=False`, `max_tokens=256`):**
  - OpenAI tools: `get_weather(city: str, unit: "celsius"|"fahrenheit")` and `lookup_stock(ticker: str)`.
  - User: `"Check the current weather in Tokyo in celsius using the weather tool."`
  - Checks: Valid `<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>` via `parse_assistant_response_ids`, AND valid OpenAI JSON `choices[0].message.tool_calls` via `serve`.
- **`P05` (`multi_turn`, `preserve_thinking=False`, `max_tokens=256`):**
  - Turn 1 User: `"Compute 17 * 24."` -> Assistant (`reasoning_content: "17*20=340, 17*4=68, 340+68=408"`, `content: "408"`) -> Turn 2 User: `"Now add 92 to that result and multiply by 2. Reply with just the integer."`
  - Checks: Turn-1 reasoning stripped per `preserve_thinking=False` (`<think></think>`), context/GDN/PLE state carried cleanly, exact answer `1000`.
- **`P06` (`niah_3k` — QSA Indexer `> 2048` Activation, ~3,072 tokens, `max_tokens=64`):**
  - Deterministic structured haystack (~3,072 tokens) with unique passkey needle `"The sapphire vault code for sector Q4-35B is ALPHA-7391-OMEGA."` inserted at **3 depths**: `P06a` (~15%), `P06b` (~50%), `P06c` (~85%).
  - Question at tail: `"What is the exact sapphire vault code for sector Q4-35B mentioned above? Reply with only the code."`
  - Checks: Forces `seq_len > 2048` (`top_k = 2048`, `compress_ratio = 4`); exact string `"ALPHA-7391-OMEGA"` retrieved across all 3 depths + teacher-forced logit parity vs `llama.cpp` oracle.
- **`P07` (`niah_6k` — QSA Indexer `3x` Pressure, ~6,144 tokens, `max_tokens=64`):**
  - Same deterministic haystack scaled to ~6,144 tokens with unique needle `"The cobalt calibration key for node N6K is ZETA-4829-SIGMA."` at **3 depths**: `P07a` (~15%), `P07b` (~50%), `P07c` (~85%).
  - Checks: Exact string `"ZETA-4829-SIGMA"` retrieved across all 3 depths + `pp4096` / `pp6144` logit parity vs `llama.cpp` oracle.
- **`P08` (`engram_ple` — Layer-1 PLE / Engram N-Gram & Rare Entity Suite, `max_tokens=64`):**
  - `P08a` (Rare entity / taxonomic bigram-trigram completion): `"The endemic Socotran dragon's blood tree has the binomial name Dracaena"` -> checks exact logits + `" cinnabari"` completion vs `llama.cpp` oracle AND verifies measurable logit divergence when PLE is ablated.
  - `P08b` (Multi-token rare proper noun & historical fact): `"In 1815, the eruption of Mount Tambora on the island of Sumbawa caused the Year Without a"` -> checks exact logits + `" Summer"` completion & zero hash drift.
  - `P08c` (EOS Reset Boundary): Prefix ending with `<|endoftext|>` (`248044`) followed by `"The chemical symbol for tungsten is"` -> verifies `ple_eos_token_id` resets the 3-gram hash window identically to `qwen4exp.cpp` and outputs `" W"` / exact oracle logits.

### C. High-Power Teacher-Forced Corpus (`TF-2400`)
- **`TF-2400`:** `300` contiguous `8`-token blocks (`n = 2,400` matched positions, satisfying `VERDICT-RULES-V2` `n >= 2,300` power rule) sampled deterministically from:
  - 100 blocks prose/factual, 75 blocks Python code, 50 blocks math `<think>` reasoning, 25 blocks tool-call/JSON, 50 blocks long-context (`> 2,500` tokens, exercising QSA + GDN + PLE together).
- Materialized deterministically in `/tmp/eureka-qwen4-bench/verify/battery.json` (and hashed in verification receipts).

### D. End-to-End `serve` HTTP/SSE Gate (`S-E2E`)
- OpenAI-compatible `/health`, `/version`, `POST /v1/chat/completions` (`stream: true` SSE `[DONE]` & `stream: false` JSON), `tools` / `tool_calls`, `<think>` reasoning extraction, client-disconnect cancellation (`SIGUSR1`), and `--exact` vs default fast mode flag verification.

### E. Performance Benchmark Matrix (5-Run OLS Regression CIs)
- **Context/Batch Matrix:** `pp128`, `pp512`, `pp2048`, `pp4096` and `tg128`, `tg256` (both non-MTP and MTP `K = 1, 2, 3, 4`).
- **Execution Modes:** (1) Hybrid RTX 3090 co-resident (~17 GB free VRAM budget + GPU hot-expert cache + async prefetch) and (2) Full-VRAM resident mode (if a quant/window fits 100% in VRAM).
- **Reporting:** 5 paired interleaved rounds reporting `mean ± std`, OLS step-time regression slope `± 90% CI`, acceptance rate `alpha` and mean accepted tokens/step for MTP, peak VRAM (`MiB`), resident RAM (`MiB`), GPU temp (`°C`), and power (`W`) via `nvidia-smi`.

---

## 4. Ecosystem Compatibility Gate (`eureka-app-v2`)

Any catalog/detection updates in `/home/omen/worktrees/eureka-app-v2` for `Qwen4-35B-A3B` MUST keep:
- `npm test` (`tsc` app + test typecheck + all 2,425+ `node --test` suites including `pins-agree`, `desktop-assets`, `model-catalog`, `hardware-profile`, `custom-models`, `no-llama`) **100% PASS**.
- `npm run lint:rules` (`check-repo-rules.mjs --strict-docs`) **100% PASS**.
- Exact pin parity across `src/app/web/ownership.ts`, `desktop/src-tauri/src/models.rs`, and `desktop/engine/supervisor.mjs`, plus honest `backend.mjs` `headerRefusal()` / `modelCatalog.ts` `fitsEureka()` detection for `qwen4exp` (`Q5_0`, `BF16`, `Q4_K`, `Q6_K`, `F32`, plus split/NVMe Engram handling).

---

## 5. Amendment 1 (2026-12-03 20:42 CST — Pre-Run Owner Directive `#17`)

Added BEFORE any `UD-IQ2_M` or Socratic Tutor candidate runs per `AGENTS.md` prereg amendment rule:

1. **Mostly-Quantized Full-VRAM Tier (`unsloth/Qwen4-35B-A3B-UD-IQ2_M` + split `IQ4_NL` Engram):**
   - **Class-1 Engine Arithmetic Check (Eureka `UD-IQ2_M --exact` vs `llama.cpp` `UD-IQ2_M` oracle):** `mean KL < 1e-4`, `p99 KL < 1e-3`, `cos_sim >= 0.99999`, `100%` greedy agreement across short + `> 2048` probes; `100%` MTP draft-invariance; zero `host` OOM; total VRAM strictly `<= 16.5 GiB` (100% VRAM resident on live RTX 3090 with zero PCIe expert misses!).
   - **Cross-Quant Quality Disclosure (`UD-IQ2_M` vs `Q4_K_M` oracle):** Reported with measured `TF-2400` `dNLL`/perplexity delta, top-1 agreement vs `Q4_K_M`, and `P01..P08` task battery pass rate (explicitly labeled as `UD-IQ2_M` 2-bit quant, never conflated with `Q4_K_M` parity).
2. **2-Round Socratic Tutor Reasoning E2E Gate (`Q4_K_M` & `UD-IQ2_M`):**
   - Verified across two interactive turns (Round 1 diagnostic/conceptual prompt + Round 2 user partial-answer/misconception follow-up) with `reasoning_effort="high"` (`<think>...</think>` adaptive reasoning):
     - Both turns MUST emit valid `<think>...</think>` reasoning boundaries (non-empty reasoning content, balanced close tag) before the visible tutor reply.
     - Both visible replies MUST ask at least one guiding/probing Socratic question (`?`), maintain approachable/encouraging scaffolding (no abrupt refusal/truncation), and converge cleanly on the target concept in Round 2 with clean `<|im_end|>` termination.
     - Verified both via CLI (`--preset socratic-tutor` / multi-turn prompt) and `llb-serve` `/v1/chat/completions`.

---

## 6. Amendment 2 (2026-12-03 20:46 CST — Coordinator Clarification `#20`)

Per `#20`, `--preset socratic-tutor` is waived; `UD-IQ2_M` Class-1 parity, cross-quant quality disclosure, and the existing multi-turn `<think>` battery (`P03`, `P05`, `S01`–`P08c`, `TF-2400`) remain in force.

---

## 7. Amendment 3 (2026-12-03 21:02 CST — Precision-Matched Class-1 Oracle & Dual GPU Lock `#26/#29/#30`)

Added prior to any final Class-1/2/3 optimization verdicts:

1. **Precision-Matched Class-1 Oracle Protocol (`#29`, `#30`):**
   - `model-oracle` demonstrated on dense `248,320`-vocab logits that even upstream `llama.cpp` CUDA (`Q8_1` MMQ/MMVQ activations) vs `llama.cpp` CPU (`Q8_K` activations) diverges by `KL = 0.0126–0.0174` on `S01..S03` (`max |Δlogit| = 0.97–1.89`), solely from activation quantization differences.
   - Accordingly, Class-1 numerical parity (`mean KL < 1e-4`, `p99 KL < 1e-3`, `cos_sim >= 0.99999`) MUST evaluate **precision-matched** pairs:
     - **FP32-Activation `--exact`:** Eureka `--exact` (`q4_linear`, unquantized FP32 activations) vs an unquantized FP32/FP16-activation `llama.cpp` cuBLAS reference (if built) and `REPEAT` self-determinism.
     - **`Q8_1`-Activation Arithmetic Parity:** Eureka `Q8_1` DP4A path (with BF16 `hc_*`, F16 KV) vs upstream `llama.cpp` CUDA `Q8_1` oracle (`q4_k_m` / `ud_iq2_m`).
   - Sparse top-K KL diagnostics must use full `logsumexp` + matched rank-K or full float32 `.npy`/`.bin` logits (`min - 0.5` fallback only if `logsumexp` is absent).
2. **Dual GPU House Lock Discipline (`AGENTS.md` `#26`):**
   - All GPU verification runs MUST acquire BOTH `/tmp/bend-bench.lock` and `/tmp/llb-gpu-bench.lock` in fixed order via `flock` and confirm `>= 15.0 GiB` free VRAM before allocating.


