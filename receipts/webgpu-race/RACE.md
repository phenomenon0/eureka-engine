# RACE — the in-browser speed race, 2026-10-14

**Rig (every row):** Apple M3 Ultra (`metal-3`, subgroups + shader-f16 exposed), macOS, **HeadlessChrome 154.0.8037.99** (`--use-angle=metal --enable-unsafe-webgpu`), one session, every run under `heavy.lock` (`exclusive.py`). Persistent browser profile (local model caches).

**Protocol (every engine, `harness/web/common.js`):** the same raw text prompt (Qwen chat template, thinking off) → **86 prompt tokens** (all four engines tokenized it to 86); **128 new tokens, greedy, EOS ignored**, ctx 4096. Per launch: load → 1 warm-up generation (16 tokens, excluded) → **3 measured reps**. Timing is wall clock in JS:
- **TTFT** = generate call → first generated token in JS (includes prefill)
- **decode** = (n−1) / (t_last − t_first)
- **prefill** = prompt tokens / TTFT

Each engine was run in **two separate Chrome launches (r1, r2)**. A second shape, **"long"**, uses a **413-token prompt** with the same 128-token generation. That approximates the paper's prefill shape: Llamas-on-the-Web uses 512 prompt / 128 generated.

## The table

Medians of 3 reps; decode is shown as min / median. Model: **Qwen3.5-4B in every row.**

| engine | model file · quant | prompt | prefill tok/s | **decode tok/s** (min / med) | TTFT ms | e2e ms (P+128) | load ms (warm) | notes |
|---|---|---|---|---|---|---|---|---|
| **ours (Turbo, shipped tab engine)** | `Qwen3.5-4B-Q4_K_M.gguf` read in place | 86 | 78 | **75.6 / 75.7** (r2: 75.7 / 76.4) | 1101 | **2766** | 3234 / 3489 | 384 dispatches/token; prefill is token-at-a-time (no batched prefill) |
| wllama 3.8.1 (llama.cpp wasm + WebGPU) | **the same GGUF**, split into 7×≤512 MB parts (`llama-gguf-split`) | 86 | 198 | 53.0 / 53.3 (r2: 52.9 / 53.1) | 435 | 2817 | 3867 / 2281 | cross-origin isolated, 14 threads; its own timings say 53.27 tok/s; **output text byte-identical to ours (553/553 chars)** |
| WebLLM 0.2.86 (MLC) | `Qwen3.5-4B-q4f16_1-MLC` (prebuilt) | 86 | **500** | 48.4 / 48.6 (r2: 48.1 / 48.5) | **172** | 2788 | 70613 cold (download) / **1697** | its own stats: decode 48.69 tok/s, prefill 499 tok/s |
| Transformers.js 4.3.1 (ORT-web 1.31-dev WebGPU) | `onnx-community/Qwen3.5-4B-ONNX` q4f16 | 86 | 22 | 21.4 / 21.4 | 3869 | 9816 | 76952 cold / 1945 | AutoModelForCausalLM; r1 dropped because of a streamer bug (below), r2 is clean |
| llama.cpp-web (llamaref driver, llama.cpp `e70802a0`) | the same GGUF, wasm64 | 16 (n_batch 1) | — | 53.5–53.8 (old protocol) | — | — | — | same-day re-run of the 10-09 harness (19 positions, ctx 128): **53.8 tok/s** (was 52.4); ids match 16/16 ×3 |
| MediaPipe LLM (tasks-genai 0.10.29) | — | — | — | **not run** | | | | the web runtime only accepts "web-formatted" `.task`/`.litertlm` files. `litert-community/Qwen3.5-4B` ships native LiteRT-LM files only, and the web API is maintenance-only |

### Long prompt (413 tokens, same 128-token generation; `receipts/*-long.json`)

| engine | prefill tok/s | **decode tok/s** (min / med) | TTFT ms | e2e ms |
|---|---|---|---|---|
| ours | 74 | **68.5 / 70.5** | 5613 | 7411 |
| wllama | 409 | 52.1 / 52.3 | 1010 | **3441** |
| WebLLM | **633** | 42.6 / 42.8 | **652** | 3619 |
| Transformers.js | 23 | 21.0 / 21.0 | 17808 | 23856 |

### Head-to-head ratios (ours ÷ rival; above 1 means we are faster)

| | decode, short | decode, long | TTFT, short | TTFT, long | e2e, short | e2e, long |
|---|---|---|---|---|---|---|
| vs wllama (same GGUF, same output) | **1.42×** | **1.35×** | 0.40× (we are 2.5× slower) | 0.18× (5.6× slower) | 1.02× (tie) | **0.46× (we lose, 2.2×)** |
| vs WebLLM (same model, its own q4f16) | **1.56×** | **1.65×** | 0.16× (6.4× slower) | 0.12× (8.6× slower) | 1.01× (tie) | **0.49× (we lose, 2.0×)** |
| vs Transformers.js | **3.5×** | **3.4×** | 3.5× | 3.2× | 3.5× | 3.2× |

**Where the end-to-end result flips.** Our end-to-end time is about P/78 + G/76 seconds; WebLLM's is about P/500 + G/48.5 (P = prompt tokens, G = generated tokens). So we finish a turn first only while **P ≲ 0.7 × G**. The same crossover holds against wllama.

## Fairness notes: where the model or the method differs
- **ours ↔ wllama ↔ llama.cpp-web is the true apples-to-apples pair:** same GGUF bytes, and greedy output is identical. wllama reads the file through llama.cpp's own split format (the tensors are unchanged).
- **WebLLM runs its own conversion** (q4f16_1: 4-bit, group 32, f16 scales). This differs from Q4_K_M, which mixes 4- and 6-bit and keeps a Q6_K head. Its text diverges after 10 chars. **Transformers.js** runs ONNX q4f16 and diverges after 10 chars too. Both are the same Qwen3.5-4B, at a different 4-bit quant.
- **"Ours on each rival's model":** not possible. Our engine loads only Qwen3.5 GGUF/web packs; it cannot read MLC (WebLLM) or ONNX (Transformers.js) weights. The cross-engine row on a common file is therefore ours vs wllama/llama.cpp.
- **Timer placement:** ours is stamped inside the worker, right after each step's readback. The rivals are stamped in the page at their streaming callback. The rivals' internal stats agree with our wall numbers (WebLLM 48.69 vs 48.6; wllama 53.27 vs 53.3), so the overhead is negligible.
- **Load times are not one race:** ours and wllama read the GGUF from a localhost server; WebLLM and Transformers.js read from their Cache Storage copy (warm) or from HF (cold).
- **88.5 vs 75.7:** 88.5 tok/s (TURBO-CANON) is the GPU submit→map time of positions 2–15 at ctx 128. 75.7 is the wall clock of a 128-token turn at ctx 4096, with the host loop, readback and attention to position ~214 included. **Use 75.7 (short) and 70.5 (long) for race claims.**

## Published numbers (brackets only; different rigs, never equated)

Source: research pass, see REPORT.md §3. **None of these sources tests Qwen3.5-4B or an M3 Ultra.**

| source | engine · model · rig | figure |
|---|---|---|
| arXiv 2605.20706 *Llamas on the Web* | llama.cpp WebGPU (in wllama) vs WebLLM vs TJS, Llama3.2-1B **f16**, 4 GPUs incl. M4 Pro, Chrome; 512 prompt / 128 generated | LlamaWeb decode **+54% vs WebLLM**, +69% vs TJS; prefill **49% of WebLLM's**, 79% of TJS's; on the M4 Pro, WebLLM beat it on prefill |
| same | LlamaWeb, Llama3.2-1B q4_k_m, Apple M3, Chrome | ~52 tok/s decode |
| WebLLM paper arXiv 2412.15803 | WebLLM 0.2.75, M3 Max, Chrome Canary 133, 4-bit | Phi-3.5-mini 71.1 tok/s (79.6% of native MLC); Llama-3.1-8B 41.1 tok/s |
| HF blog *Transformers.js v4* | "GPT-OSS 20B q4f16 ~60 tok/s on an M4 Pro Max" | MoE (~3.6B active), unclear whether it ran in a browser or a server runtime, chip name not real. **Not comparable to a dense 4B.** Today's measured TJS dense 4B: 21.4 tok/s |
| litert-community/Qwen3.5-4B card | **native** LiteRT-LM (not a browser), M4 Max GPU | 62.0 (int8) / 68.5 (mixed int4) tok/s decode; 669–672 tok/s prefill |

Our same-day pattern (decode ahead, prefill behind WebLLM) matches the paper's direction for llama.cpp vs WebLLM. We sit further out on both axes: decode is further ahead, and prefill is further behind.

## Crown verdict

**TRUE today (measured; wording to use):**
> "**Fastest measured in-browser decode for Qwen3.5-4B (4-bit) on an Apple M3 Ultra in Chrome 154**: 75.7 tok/s vs llama.cpp/wllama 53.3 (1.42×, same GGUF, byte-identical output), WebLLM 48.6 (1.56×) and Transformers.js 21.4 (3.5×). Same machine, same day, same prompt; 128-token greedy generation, ctx 4096, median of 3 reps × 2 launches. At a 413-token prompt we still lead decode: 70.5 vs 52.3 / 42.8 / 21.0."

**NOT true / do not claim:**
- **"Fastest in-browser LLM engine," unqualified.** We **lose prefill and time-to-first-token by 2.5–8.6×**. WebLLM has the best prefill and TTFT: 500–633 tok/s and 172 ms vs our 78 tok/s and 1.1 s. Our prefill steps one token at a time.
- **"Faster end to end."** On a short-prompt chat turn (86 in / 128 out) all three leaders finish in **2.77–2.82 s, a tie**. On a 413-token prompt **we finish 2.0–2.2× later** than wllama and WebLLM. We only win end to end when the prompt is shorter than about 0.7× the generation.
- **"Fastest in-browser" for any model besides Qwen3.5-4B, or in any other browser or chip.** Not tested.
- **"1.69× llama.cpp-web."** That was the 10-09 micro-protocol. Today's fair-protocol number vs the llama.cpp WebGPU backend is **1.42×** (1.35× at the long prompt).

**Rows still needed before a broader crown:**
1. A batched prefill in our web engine. This is the lever that turns the e2e tie or loss into a win; without it TTFT stays the headline loss.
2. WebKit/Safari rows for WebLLM and wllama. Our WebKit number (58.8, 10-09) has no same-day rival rows.
3. A second chip (an M-series laptop, plus a Windows/NVIDIA box with Chrome) to show the lead isn't specific to the M3 Ultra.
4. A longer generation (≥1k tokens) to show how decode holds as attention grows: ours fell 75.7 → 70.5 by position ~540.
5. Rivals on a model we also run, at another size (9B) once our web trunk exists.
