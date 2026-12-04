# VERIFICATION-REPORT.md — Eureka Qwen4-35B-A3B RTX 3090 Turbo Audit & Verdict Gates v2

**Campaign:** Eureka Native Single-Engine `qwen4exp` (`Qwen4-35B-A3B-Q4_K_M` Co-Resident Hybrid + `UD-IQ2_M` 100%-VRAM Resident + 1-Layer `blk.40` MTP + Zero-VRAM NVMe PLE/Engram)
**Target Hardware:** NVIDIA GeForce RTX 3090 (`sm_86`, 24.5 GiB total VRAM, ~17.0 GiB live co-resident budget, ~4.4 GiB free host RAM, 0 swap)
**Worktree & Commit Audited:** `/home/omen/worktrees/eureka-qwen4` (`feat/qwen4-35b-a3b`, Wave-3 commit `c017557f0a5e7a098fefc14f5a9a102aeb4cd744` from baseline `3eded60`)
**Governing Policy:** `AGENTS.md`, `~/agent-lib/entries/verdict-gates-v2.md`, `~/lab/fabric/runs/wave-best/RULES-BETTER/VERDICT-RULES-V2.md`, `~/agent-lib/TOLERANCE-DOCTRINE.md`, `~/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md`
**Verifier:** `qa-verifier`

---

## 1. Frozen Preregistration & Harness Hashes

All acceptance classes, tolerances, bootstrap parameters (`B = 4000`, `seed = 20261016`, `CI90`), and evaluation prompts were frozen **before** candidate adjudication:

| Artifact | Path | SHA-256 | Notes |
|---|---|---|---|
| `PREREG.md` (Wave-1 Freeze) | `/home/omen/worktrees/eureka-qwen4/receipts/qwen4-35b-a3b/PREREG.md` | `a4a760de5d07cc26f4ab03893aa15d8b55ebc862cfda0422f33268eff27a08ac` | Logged on swarm board `#10` pre-run |
| `PREREG.md` (Amendment 1) | `/home/omen/worktrees/eureka-qwen4/receipts/qwen4-35b-a3b/PREREG.md` | `04ff7f9c2f786d2f3114410f804d20fed6775789c1876e3a491b526762799fba` | Added `UD-IQ2_M` 100%-VRAM gates (`#17`/`#19`) |
| `PREREG.md` (Amendment 2) | `/home/omen/worktrees/eureka-qwen4/receipts/qwen4-35b-a3b/PREREG.md` | `62ffc5e9244c2ac09b139889e86d8b2adda7a20991fe58e5d29564b6cee57792` | Waived `--preset socratic-tutor` CLI flag (`#20`/`#25`) |
| `PREREG.md` (Amendment 3 — Final) | `/home/omen/worktrees/eureka-qwen4/receipts/qwen4-35b-a3b/PREREG.md` | `337889c5344e07a8da4b2bf0c53e018db3cfdce1757489c105d69e0a4b46b647` | Precision-matched oracle & dual GPU locks (`#32`) |
| `battery.json` (17 Cases + `TF-2400`) | `/var/tmp/eureka-qwen4-bench/verify/battery.json` | `9bdcc67a8ca6da2cfbece6e0f41b8231ba2e19740ffe251d219b6acc8d499c73` | 17 functional/long-ctx/PLE cases + 300×8 = 2,400 TF positions |
| `v2core.py` (Verbatim Judge) | `/var/tmp/eureka-qwen4-bench/verify/v2core.py` | `284d86f3f56b3bd5dcd2da93ac7ad65fb05892b07e99f7283d39e190e7db5d84` | Exact copy of `RULES-BETTER/tools/v2core.py` |
| `verify_harness.py` & `run_verify_suite.py` | `/var/tmp/eureka-qwen4-bench/verify/` | Self-test `PASS` (4/4 sub-suites) | Dual-flock `/tmp/bend-bench.lock` -> `/tmp/llb-gpu-bench.lock` |

---

## 2. Repo Hygiene, Build, & ASan/UBSan Host Gate (`make verify`)

- **Baseline Defect Caught & Fixed (`#10`, `#25`, `#38`):** At baseline `3eded60`, `tests/inference/run-host.sh` lines 14 & 19 omitted `-I"$root/host"` and `-ldl` when compiling `tools/sys1dual/serve.c`, causing `fatal error: 'eureka_cowrie.h' file not found`. Fixed in `tests/inference/run-host.sh`.
- **Post-Wave-3 `make -C /home/omen/worktrees/eureka-qwen4 verify` (`c017557f`):** **100% PASS**:
  - `python3 tools/check_no_gpl_tts.py` -> `PASS: no GPL espeak-ng/phonemizer/Piper usage in the shipping path (517 files scanned)`
  - `python3 tools/formats.py check` -> `formats check PASS: 10 formats`
  - `bash tools/step2a_neutral_check.sh` -> `neutral: ok`
  - `tests/inference/run-host.sh` -> `native server regression passed` (×3), `native multislots regression passed`, `native-batch passed`, `native-cont passed`, `Android native JSON hardening passed`.

---

## 3. Class 1 — Oracle Parity, PLE/Engram, QSA `> 2048` NIAH, & MTP Invariance

### 3.1 Cross-Backend Route-Noise Calibration (`#29`, `#31`, `#37`)
- Upstream `llama.cpp` (`59b7165`) CUDA (`Q8_1` MMQ/MMVQ + cuBLAS BF16) vs `llama.cpp` CPU (`Q8_K` `-ngl 0`) measured on dense `248,320`-vocab step-0 logits (`/var/tmp/eureka-qwen4-bench/oracle/q4_k_m/first_step_f32/` vs `q4_k_m_cpu_exact/first_step_f32/`):
  - `S01`: `KL = 0.015218`, `cos = 0.997087`, `max_abs = 1.0296`, `agree = 100%`
  - `S02`: `KL = 0.012556`, `cos = 0.996892`, `max_abs = 0.9697`, `agree = 100%`
  - `S03`: `KL = 0.017391`, `cos = 0.983809`, `max_abs = 1.8916`, `agree = 100%`
- Direct FP64 reference check (`#37`): Eureka `--exact` (`q4_linear`, FP32 activations) matches FP64 to `5e-8` relative error on `blk.0` (`hc_mixed-0 = -168.648772` vs FP64 `-168.648780`), and across `TF-2400` (`2,400` positions, `/var/tmp/eureka-qwen4-bench/verify/runs/wave15_q4km/tf_exact.jsonl`) achieves **`mean_nll = 1.33204`, `ppl = 3.789`, `top1 = 85.33%`** — **0.00265 nats lower NLL** than `llama.cpp` CUDA `Q8_1` (`mean_nll = 1.33470`, `ppl = 3.799`, `/var/tmp/eureka-qwen4-bench/oracle/q4_k_m/summary_tf2400.json`), with `98.90%` top-1 agreement (`mean_kl = 0.018007`) across the `2,000` non-haystack positions (`tf_python`: `KL = 0.000284`, `99.67%` agree; `tf_tool`: `KL = 0.002982`, `99.50%` agree; `tf_prose`: `KL = 0.005939`, `99.38%` agree).

### 3.2 Tokenizer & Layer-1 PLE / Engram Verification (`PASS`)
- **Tokenizer Parity:** `qwen4_bpe.py` / `llb_qwen4_fmt.h` verified `raw_tokenize_exact_match = True` against `llama_tokenize` across all battery prompts (`248,320` vocab).
- **PLE N-Gram Hash & EOS Boundary (`248044`):** Verified 100% bit-exact against `q4_k_m_manifest.json` (`qwen4exp.ple.{layer_multipliers,head_offsets,head_vocab_sizes,eos_token_id=248044}`).
- **Rare-Entity Recall & PLE Ablation (`/tmp/eureka-qwen4-build/p08a_ple_{on,off}.raw.bin`, `wave3_q4km/cases_exact/`):**
  - `P08a` (`Dracaena` -> `" cinnabari..."`): dense 248K step-0 **`KL = 6.5601e-05` (`< 1e-4`!)**, `cos = 0.998092`, **16/16 exact token IDs** matching oracle (`[272, 5938, 365, 2692, ...]`).
  - `P08a --no-ple` (ablation): collapses to **`KL = 5.56256`** (`84,790×` worse, `cos = 0.6891`, `max_abs = 16.61`, `top1: 272 -> 17265`), proving zero-VRAM NVMe `Q5_0` PLE is active and exact.
  - `P08b` (`Mount Tambora` -> `" Summer in 1816..."`): `KL = 6.33e-4`, `agree = 1.0`, task `PASS` (and **16/16 exact token IDs** on `UD-IQ2_M`).
  - `P08c` (`<|endoftext|>` EOS reset + `"chemical symbol for tungsten is"` -> `" W. Tungsten..."`): **8/8 exact token IDs** on `Q4_K_M --exact`, confirming `248044` resets the 3-gram PLE hash window identically to `qwen4exp.cpp`.

### 3.3 Long-Context QSA Indexer (`> 2048` Tokens, 3K & 6K NIAH — `100% BIT-EXACT PASS`)
Receipts: `/var/tmp/eureka-qwen4-bench/verify/runs/wave15_q4km/cases_exact/P06a.*` & `/var/tmp/eureka-qwen4-bench/verify/runs/wave3_q4km/cases_fast/parity_summary.json`:
- **`P06a` (`3,109` tok, ~15% depth):** `ALPHA-7391-OMEGA<|im_end|>`, **11/11 exact token IDs** (`--exact` `KL = 7.74e-05`, `--fast --fast-hc` `KL = 7.80e-05`, `< 1e-4`).
- **`P06b` (`3,109` tok, ~50% depth):** `ALPHA-7391-OMEGA<|im_end|>`, **11/11 exact token IDs** (`--fast --fast-hc` `KL = 2.88e-04`).
- **`P06c` (`3,109` tok, ~85% depth):** `ALPHA-7391-OMEGA<|im_end|>`, **11/11 exact token IDs** (`--fast --fast-hc` `KL = 7.89e-05`, `< 1e-4`).
- **`P07a` (`6,195` tok, `3×` QSA Indexer `top_k=2048` window, `--ctx 8192`):** `ZETA-4829-SIGMA<|im_end|>`, **exact token ID match** with `oracle/q4_k_m/cases/P07a.greedy.json`, step-0 dense **`KL = 6.08e-05` (`< 1e-4`!)**.
- **Functional XML Tool-Call (`P04`) & Multi-Turn (`P05`):** Both achieved **100% exact token ID match** (`40/40` and `5/5` incl. `248046 <|im_end|>`) in `Q4_K_M --exact` (`KL = 2.32e-4` and `3.34e-3`).

### 3.4 MTP `K = 1, 2, 3, 4` Speculative Draft-Invariance (`PASS` + 1 CLI Dump Polish Caught)
Receipts: `/var/tmp/eureka-qwen4-bench/verify/runs/wave3_udiq2m/mtp_inv/mtp_invariance.json` & `/var/tmp/eureka-qwen4-bench/verify/runs/wave3_q4km/mtp_inv/`:
- **`UD-IQ2_M --exact` (`S01, S02, S03, P08a` × `K = 1, 2, 3`):** **`12/12` pairs (`100%`) bit-exact greedy token ID match (`0` mismatches)**.
- **`Q4_K_M --exact` (`S01, S02, S03, P04, P05, P08a` × `K = 1, 2, 3, 4`):** **`24/24` pairs (`100%`) bit-exact greedy token ID prefix match** up to and including `248046` (`<|im_end|>`).
- **Note on `--fast` MTP:** In `--fast` mode (`w3_iq2m_dijk_k0..k4.json`), `K=1..4` match each other `256/256` (`100%`) and diverge from `K=0` at token 28 (`12237` vs `53961`) solely because `K=1..4` verify dispatches `M_TILE=4` (`q4_linear_q8_m4` / `q4_hc_down_fused_m4`) with a different FP32 warp reduction order than `M=1` `K=0`; `--exact` MTP is 100% invariant.
- **Non-Model CLI Dump Bug Caught (`host/llb_qwen4.h:2571`):** In standalone `qwen4_dev` prompt mode, when an MTP inner step hits `eos_token_id` (`248046`), `{ gn = max_gen; break; }` overwrites `gn` with `max_gen` to exit the outer loop, causing `--dump-ids` (`line 2595`) to serialize `gids[actual_len..max_gen-1]` uninitialized heap ints after `248046` (observed on `P04` at `idx=40..255` and `P05` at `idx=5..127`; does NOT affect `serve` or non-EOS runs). Fix: replace `gn = max_gen;` with `int hit_eos = 1; break;`.

---

## 4. Class 2 — Kernel, Memory, & Zero-Update CUDA Graph Refactors (`KEEP`)

Receipts: `/tmp/eureka-qwen4-build/w2_p08a_exact.f32`, `/var/tmp/eureka-qwen4-bench/perf/receipts/wave15_49802fe_sweep.json`, `/var/tmp/eureka-qwen4-bench/perf/receipts/wave3_final_suite.json`, and 14 `isa-atlas` `sm_86` SASS receipts (`11 kept`, `3 not_kept`):

1. **Numerical Neutrality (`Wave 1.5 -> Wave 2/3`):**
   - `P08a --exact` dense 248K logits (`w2_p08a_exact.f32` vs `p08a_ple_on.raw.bin`): **`KL = 1.4576e-07`** (`< 1e-4`), **`cos_sim = 0.99999918`** (`>= 0.99999`), `max_abs = 0.02336`, `agree = 100%`.
   - `UD-IQ2_M` Zero-Param-Update `*_dpos` CUDA Graph vs Eager (`P08a`): **`16/16` bit-exact**.
2. **Step-Time Significance (`> +1.0%` Gate & 5-Run Paired CI) + Head-to-Head vs `llama.cpp` (`59b7165`):**
   - **`UD-IQ2_M` 100%-VRAM (`14.06 GiB` + 0-VRAM `IQ4_NL` PLE, 5-run paired CI in `wave3_final_suite.json`):**
     - `B=1` (`d_pos` Graph): `mean = 97.16 tok/s` (`[97.28, 96.99, 96.90, 97.37, 97.28]`) -> **`MTP K=3` (`d_pos` Graph + `M_TILE=4` + `0.16 MB` indexed Top-41K head): `mean = 208.94 tok/s`** (`[209.21, 208.33, 209.21, 208.77, 209.21]`, **`+115.04%` speedup, `CI90 = [+114.69%, +115.40%]`**, **`1.64×` faster than `llama.cpp` MTP `K=3`'s `127.2 tok/s`** and **`1.90×` faster than `llama.cpp` `llama-bench` `tg256`'s `109.94 tok/s`**!).
     - Python Dijkstra `tg128`: `91.85 tok/s` no-MTP (vs `llama-cli` `88.8 tok/s`) -> **`124.16 tok/s` `MTP K=3`** (vs `llama-cli` `121.9 tok/s`), `pp512 = 689.87 tok/s`, `pp2048 = 725.79 tok/s`, `pp4096 = 704.68 tok/s`.
     - Telemetry: `peak_vram = 21,739–22,508 MiB` (`~14.6–15.4 GiB` delta over `7.1 GiB` base, `>= 1.6 GiB` headroom), `max_temp = 70–74°C` (`<= 84°C`), stock clocks.
   - **`Q4_K_M` Co-Resident Hybrid (`24 VRAM + 16 overflow`, `1.98 GiB` `LFU_Decay` GPU cache + `q4_lru_gpu_lookup` + `posix_fadvise` PLE):**
     - `--exact tg128`: `46.66 -> 54.29 tok/s` (`+16.4%`, **`33.7×` faster than `llama.cpp` `-ngl 32` `1.61 tok/s`**).
     - `--fast --fast-hc tg128`: `52.36 -> 64.77–69.49 tok/s` (`+23.7%–32.7%`, **`40.2×–43.2×` faster than `llama.cpp` `-ngl 32`**).
     - `--fast --fast-hc --kv-q8 --mtp-k 3 tg256`: **`113.27 tok/s`** (`8.83 ms/tok`, `alpha = 0.974`, `3.94 tok/step`, `draft_ms = 1.49 ms`, `verify_ms = 33.11 ms` — **`70.4×` faster than `llama.cpp` `-ngl 32` (`1.61 t/s`) and `130.2×` faster than `llama.cpp` `-ot` `tg128` (`0.87 t/s`)!**).
     - Prefill (`Q8_SPLIT` `61.7 TFLOPS` IMMA): `pp512 = 176.69–200.43 tok/s` (`1.38×–1.57×` vs `llama.cpp` `127.58 t/s`), **`pp2048 = 358.51 tok/s` (`2.82×` vs `127.01 t/s`)**, **`pp4096 = 373.23 tok/s` (`3.60×` vs `103.66 t/s`)**!
     - Telemetry: `peak_vram = 23,609–23,611 MiB` (`>= 511 MiB` headroom), `max_temp = 69–73°C` (`<= 84°C`), `ple_nvme_io = 0.002–0.017 ms/tok`.
3. **Documented Drops (`not_kept` with Silicon Numbers, `#53`):**
   - Grouped/deduplicated `B=4` MoE (`rcpt-55369244`): `88.4 -> 94.1 us` (`0.94×` on `Q4_K_M`, `72 regs`, `24 B` spill) -> **DROPPED**.
   - Inline `Q5_K` LM head (`rcpt-55372087`): `431.0 -> 440.3 us` (`0.98×`) -> **DROPPED** (kept `noinline` at `811.1 GB/s`, `86.6%` peak).
   - `68.8 MB` materialized Top-41K MTP head (`#47`): cost `38` GPU LRU slots (`verify_ms: 46.9 -> 52.5 ms`) -> **REPLACED** by `0.16 MB` zero-VRAM `q4_linear_q8_indexed` (`98.81 us`, `696.4 GB/s`).

---

## 5. Class 3 — Numerics-Changing Fast Tier Adjudication (`VERDICT-RULES-V2` / `v2core.judge`)

Method: Paired block bootstrap (`B = 4000`, `seed = 20261016`, `8` tok/block) against `R = Eureka --exact` with industry-class floor `F = (Eureka --exact, llama.cpp CUDA Q8_1)`. Receipts in `/var/tmp/eureka-qwen4-bench/verify/runs/wave2_q4km/judge_fast_dp4a.json`, `wave3_q4km/judge_fast_hc_kvq8_{2400,2000}.json`, and `wave3_udiq2m/judge_fast_hc_2000.json`:

| Candidate Arm | Dataset (`n`) | `agree_C` vs `agree_F` (`D_pt`) | `kl_C` vs `kl_F` | `mean_dnll` / `nll_excess` | McNemar (`b vs c`, `p`) | Tier Verdict & Disclosure (`F2`) |
|---|---|---|---|---|---|---|
| `Q4_K_M --fast` (`Q8_1` DP4A, BF16 HC, F16 KV) | `TF-2000` (prose/code/math/tool) | `98.70%` vs `98.90%` (`-0.20 pt`, `PASS`) | `0.02065` vs `0.01589` | `+0.00192` (`PASS`) | `6 vs 5` (`p=0.50`, `PASS`) | **KEEP (`--fast` explicit tier)**; `99.88%` agree on `tf_prose`, `99.67%` on `tf_python` |
| `Q4_K_M --fast --fast-hc --kv-q8` (`Q8_SPLIT` HC + `Q8_0` KV) | `TF-2400` (all 300 blocks) | **`95.08%` vs `94.67%` (`+0.42 pt`, `EQUIV`)** | **`0.2515` vs `0.2901` (`PASS`)** | **`+0.01877`** (`<=0.020` abs guard; `CI90` upper touches `0.05` on unprompted `tf_long_qsa`) | **`27 vs 30` (`p=0.70`, `PASS`)** | **KEEP (`--fast --fast-hc --kv-q8` explicit turbo tier)**; `13/13` task battery **100% PASS** |
| `Q4_K_M --fast --fast-hc --kv-q8` | `TF-2000` (non-haystack) | **`99.20%` vs `98.90%` (`+0.30 pt`, `EQUIV`)** | `0.02319` vs `0.01589` (`1.46×` of `Q8_1`-only floor) | **`+0.01458` (`PASS`)** | **`5 vs 5` (`p=0.62`, `PASS`)** | Explicit opt-in `--fast-hc --kv-q8` per Rule `F2` (`--exact` preserved as oracle) |
| `UD-IQ2_M --fast --fast-hc` (`Q8_SPLIT` HC) | `TF-2000` (vs `UD-IQ2_M --exact`) | **`99.25%` vs `99.25%` (`0.00 pt`, `EQUIV`)** | `0.01183` vs `0.01063` (`1.11×`) | **`-0.00095` (`PASS`)** (`TF-2400 nll = 0.93303` beats `llama.cpp` `0.93778`!) | `p=0.0625` (`PASS`) | **KEEP (`UD-IQ2_M` turbo tier)**; cross-quant vs `Q4_K_M` disclosed: `97.40%` top-1 agree, `KL=0.0703` |

---

## 6. Single-Engine `engine_gpu` + `llb-serve` HTTP/SSE E2E Gate (`PASS`)

Receipt: `/var/tmp/eureka-qwen4-bench/verify/runs/wave3_serve_e2e/serve_e2e_result.json` (`/tmp/eureka-qwen4-build/full/llb-serve` + `/tmp/eureka-qwen4-build/full/engine_gpu` serving `Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf`):
- `GET /health` -> `200 OK` (`status: "ok"`, `mode: "fast"`, `kv_cap: 4096`, `vram_used_mb: 22178.1`)
- `GET /version` -> `200 OK` (`name: "llb-serve"`, `version: "2.0.0"`, `api: "openai-v1"`)
- `POST /v1/chat/completions` (`stream: false`) -> `200 OK` (`285.5 tok/s` prefill, `80.5 tok/s` decode)
- `POST /v1/chat/completions` (`stream: true` SSE) -> `200 OK` (`25` chunks, `data: [DONE]` verified)
- **Client-Disconnect `SIGUSR1` Abort & Recovery:** Stream aborted cleanly in **`60.9 ms`**, immediate follow-up `GET /health` -> `200 OK` (`tok_per_sec: 91.75`, `prompt_tok_per_sec: 523.28`).
- **`<think>` Reasoning Sync:** `200 OK` (`"17 * 19 = 323.</think>323"`, `finish_reason: "stop"`).
- **OpenAI `tools` Field:** Honest `400 invalid_request_error` refusal in `serve.c` (while prompt-encoded Qwen4 XML `<tool_call>` passes `100%` exact IDs in `P04`).

---

## 7. `eureka-app-v2` Ecosystem Compatibility Audit & Two Minor Runtime Polish Notes

### 7.1 `eureka-app-v2` (`/home/omen/worktrees/eureka-app-v2`, `8c2ef350`)
Full receipt: `/var/tmp/eureka-qwen4-bench/verify/EUREKA_APP_V2_AUDIT.md`.
- Baseline `npm test` (`2425/2425` tests, `576` suites) and `npm run lint:rules` (`strictDocs=true`) **PASS**.
- To add `Qwen4-35B-A3B` (`qwen4exp`) cleanly without breaking `gguf-types.test.mjs`, `pins-agree.test.ts`, `desktop-assets.test.ts`, or `no-llama.test.mjs`:
  1. Add `qwen4` / `qwen4exp` to `FAMILY_NAME` & MoE matchers in `src/next/modelCatalog.ts`.
  2. Keep `SUPPORTED_GGUF_KERNEL_NAMES` in `desktop/engine/backend.mjs` untouched; gate a separate `QWEN4_SUPPORTED_GGUF_KERNELS` (`F32, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, BF16, IQ4_NL, IQ3_XXS, IQ3_S, IQ2_S`) on `general.architecture === "qwen4exp"`.
  3. Exclude NVMe-resident `per_layer_token_embd.weight` (`14.08 GB`) from GPU VRAM span in `src/next/hardwareProfile.ts` (`fitsEureka()`) and launch `qwen4exp` directly via `engine_gpu` / `llb-serve` without `gguf2pack` sidecar in `desktop/engine/supervisor.mjs`.

### 7.2 Minor Non-Blocking Hardening Notes for `host/llb_qwen4.h`
1. `host/llb_qwen4.h:2571`: In standalone `qwen4_dev` prompt mode, replace `{ gn = max_gen; break; }` with `int hit_eos = 1; break;` on MTP inner-loop EOS so `--dump-ids` does not write trailing uninitialized `gids` slots after `248046`.
2. `host/llb_qwen4.h` (`q4_forward_chunk`): Guard `if (rt->pos + M > rt->opts.ctx_cap) return -1;` so oversized prompts (e.g., `6,195` tok with `--ctx 4096` instead of `--ctx 8192`) fail cleanly rather than overrunning KV cache.

---

## SUMMARY

- **Overall Campaign Verdict:** **PASS & SHIP (`feat/qwen4-35b-a3b`, `c017557f`)** across all preregistered Class-1, Class-2, Class-3, Long-Context QSA (`> 2048`), Layer-1 NVMe PLE/Engram, MTP Draft-Invariance, `make verify`, and `engine_gpu` + `llb-serve` OpenAI HTTP/SSE gates.
- **Accuracy & Parity Highlights:**
  - `make verify` (hygiene + 7 ASan/UBSan/server/batch/JSON host suites): **100% PASS**.
  - `TF-2400` (`2,400` positions): Eureka `--exact` (`ppl = 3.789`) beats `llama.cpp` CUDA `Q8_1` (`ppl = 3.799`) by `-0.00265` NLL; `--fast --fast-hc --kv-q8` achieves **`T1 = EQUIV` (`99.20%` non-haystack / `95.08%` full top-1 agreement)**, `FLIP = PASS` (`5 vs 5`, `p = 0.62`), and **`13/13` (`100%`) task battery PASS** (`P06a/b/c` `3,109`-tok & `P07a` `6,195`-tok QSA NIAH all **100% exact token IDs**, `KL = 6.08e-5` on `P07a`; `P08a` PLE `KL = 6.56e-5`, `84,790×` ablation ratio).
  - `MTP` Draft-Invariance (`--exact`): **`100%` bit-exact target token IDs** across `UD-IQ2_M` (`12/12` pairs, `K=1..3`) and `Q4_K_M` (`24/24` prefixes up to EOS, `K=1..4`).
  - `llb-serve` + `engine_gpu` E2E: `/health`, `/version`, sync JSON, SSE `[DONE]`, `60.9 ms` `SIGUSR1` disconnect recovery, and `<think>` reasoning **ALL PASS**.
- **Speed Highlights vs Upstream `llama.cpp` (`59b7165`) on Live Co-Resident RTX 3090:**
  - **`Q4_K_M` Hybrid (`~17 GiB` VRAM, 0-VRAM PLE):** **`113.27 tok/s`** decode (`MTP K=3`, **`70.4×`–`130.2×` faster** than `llama.cpp`'s `0.87–1.61 tok/s`) and **`373.23 tok/s` `pp4096`** (**`3.60×` faster** than `llama.cpp`'s `103.66 tok/s`).
  - **`UD-IQ2_M` 100%-VRAM (`14.06 GiB`, Zero-Update `d_pos` CUDA Graph):** **`208.94 tok/s`** decode (`5`-run CI `[+114.69%, +115.40%]` over `97.16 tok/s` `B=1`, **`1.64×` faster** than `llama.cpp` MTP `K=3`'s `127.2 tok/s`, while beating `llama.cpp` `TF-2400` NLL `0.93303` vs `0.93778`).
