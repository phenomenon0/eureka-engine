# Backends

Eureka Engine runs on five backends. Each backend serves the same five verbs
through the same HTTP contract: `chat`, `decide`, `see`, `hear`, and `speak`.
This page lists what runs on each backend, what was measured, and the known
gaps.

## Status

The backend-parity battery grades every backend on every verb: a real HTTP
route, the model that ships for that backend, a declared quality tolerance, a
performance floor, a stability run, and a clean teardown. On 2026-10-21, all
25 cells passed. 24 cells are at `final` maturity. `metal-macos` `chat` is at
`v1`.

| Backend | Tier | Device tested | Engine | chat | decide | see | hear | speak |
|---|---|---|---|---|---|---|---|---|
| CUDA | Native | RTX 3090 (24 GB), Linux | Bend, emitted as C + CUDA | Pass | Pass | Pass | Pass | Pass |
| Metal, macOS | Native | Mac Studio, M3 Ultra, 96 GB | Bend, emitted as C + Metal (`sys1mac`) | Pass (v1) | Pass | Pass | Pass | Pass |
| Metal, iOS | Native | iPhone 18 Pro Max, 12 GB | Bend Metal engine in the iOS app | Pass | Pass | Pass | Pass | Pass |
| Android | Native | Pixel 6a, Tensor G1, 5.46 GB | Bend CPU engine (`libbendengine.so`) in the Android app | Pass | Pass | Pass | Pass | Pass |
| WebGPU | Preview | Browser tab on the M3 Ultra; cross-check on the RTX 3090 | Hand-written WGSL port | Pass | Pass | Pass | Pass | Pass |

Native backends are product targets. The WebGPU backend is a test bed and a
zero-install preview. It is not the reference implementation.

## Measured chat performance

Each row uses the model that ships for that backend. The rows are not
comparable to each other: model size, quantization, prompt, and metric differ.

| Backend | Model | Result | Metric | Comparison |
|---|---|---|---|---|
| CUDA | Qwen3.8-27B Q4_K_M | 38.8 tok/s | Decode, `LLB_Q4_DP4A=9`, 3 interleaved rounds | 1.011x [1.009..1.012] of llama.cpp `tg128` in the same rounds |
| CUDA | clef-flash Q4_K_S (9B) | 95.1 tok/s | Decode median, answers up to 64 tokens | No same-model llama.cpp result in the receipt |
| Metal, macOS | clef-flash Q4_K_S (9B) | 70.2 tok/s | Server decode, 128 tokens, 1 warm-up and 10 runs | llama.cpp `e70802a01` cannot load this GGUF file |
| Metal, iOS | Kev-4B Q4_K_M | 20.6 tok/s | End to end, over loopback HTTP | None |
| Android | Kev-4B Q4_K_M | 3,176.4 ms | End-to-end wall time, 19-token prompt, 2-token answer, median of 10 | The earlier Pixel 6a baseline was about 3.3 s |
| WebGPU | clef-flash Q4_K_S (9B) | 35.8 tok/s | Decode median, in-tab, M3 Ultra | 16.4 tok/s on the RTX 3090 through Vulkan/ANGLE |

The CUDA 27B row is from the `unify1` release; current RTX 3090 paired receipts
across Qwen4-35B-A3B, Gemma-4-26B-A4B MoE, Inkling 2 Mini (`.strata` & `.eukc`),
Creative Studio, and real HF CUDA Vision live in
[`receipts/CAMPAIGN_CHRONICLE.md`](../receipts/CAMPAIGN_CHRONICLE.md),
[`receipts/inkling-peak/peak_imix_results.json`](../receipts/inkling-peak/peak_imix_results.json),
and [`receipts/vision-vs-pytorch/`](../receipts/vision-vs-pytorch/eureka_sam_all4.txt).

## Cross-platform parity matrix (Linux · Windows · macOS)

| Platform & Backend | LLM (`engine_*` / `sys1mac`) | Creative Studio (`eureka-creative-serve`) | Real HF Vision (`/v1/vision/*`) | Honest Verification Status |
|---|---|---|---|---|
| **Linux x64 CUDA** (`sm_75`–`sm_120`) | Qwen3.5 (`0.8B`–`27B`, `35B-A3B` MoE), Qwen4-35B-A3B, Gemma-4-26B-A4B MoE (dense/PLE refused), Inkling 2 Mini (`.strata` + `.eukc` iMix) | 7/7 engines verified (Wan 2.2 TI2V-5B HD, LTX-2.3-22B 49f, FLUX.2, Z-Image, ACE-Step 1.5, TRELLIS.2, IDOL) | Real HF CUDA (`SAM-ViT-Base/Large`, `SlimSAM-50/77`, `Depth-Anything-V2-Small/Base`, `YOLOS-Small/Tiny`) with fused 2D rel-pos HMMA FA2 + `/v1/vision/unload` | **Primary reference platform** — 112-case E2E corpus (`0` OOM) & paired PyTorch 2.11 / llama.cpp receipts on RTX 3090 |
| **Linux x64 Vulkan 1.3** (`RADV` / `ANV` / NVIDIA / Lavapipe) | Qwen3.5, Qwen4 (`138.2 tok/s`), Gemma-4-26B-A4B MoE (`112.5 tok/s`, dense/PLE refused), Inkling `--bench` (`156.5 tok/s`) | 7/7 portable engines (shares Wan 2.2, FLUX.2, ACE-Step, `ec_nvenc` fixes) | Vulkan perception kernels for standard ViT/Conv ops; SAM 2D rel-pos attention (`ec_p_mha_rel_pos_2d`) falls back to CPU | Verified on RTX 3090 & AMD RDNA2 (`RADV`) + Mesa Lavapipe CI |
| **Linux x64 AMD HIP** | Uses Vulkan 1.3 LLM backend | `EC_BACKEND=hip` (`dlopen(libamdhip64)`, zero `DT_NEEDED`), 7/7 portable engines | CPU fallback inside Creative server | Verified `.hsaco` dispatch on ROCm Linux |
| **Linux x64 CPU** | `engine_cpu` (Qwen3.5 + Inkling `InkCpuPool` with `realpath()` tokenizer lookup) | Not targeted (use GPU backend) | Pure C11 reference (`ec-perception-cli` & server fallback) | Verified in Linux CI (`backends/linux/build.sh`) |
| **Windows 11 x64 CUDA** | `engine_gpu.exe` via `backends/windows/build.ps1` (`winabi.ps1` + `wincuda.ps1`, `_fullpath()` Inkling tokenizer lookup, Gemma-4 MoE guard) | Builds via `EC_BACKEND=cuda` or Vulkan path; `ec_nvenc.c` uses `_popen` + `-af apad` | `ec_vision_http.h` supports Win32 `\`/`/` path normalization, drive-letter abs paths, `;`-delimited `EC_STORAGE_ROOTS`, and `TEMP` staging | LLM verified on Windows 11 RTX 3090 (`9B 94 tok/s`, `27B 38 tok/s`, `35B-A3B 144 tok/s`); Windows Creative CUDA/Vision end-to-end run pending Windows hardware pass |
| **Windows 11 x64 Vulkan / CPU** | `engine_cpu.exe` verified in Windows CI (`build.ps1 -NoCuda -NoVulkan -NoCreative`); `engine_vulkan.exe` wired in `build.ps1` | `eureka-creative-serve.exe` Vulkan target wired in `build.ps1` (clang++ + `backends/windows/compat/`) | Pure C11 CPU fallback inside Vulkan Creative server | CPU build verified in GitHub Actions `windows-verify`; Windows Vulkan untested on Windows GPU hardware |
| **macOS Apple Silicon Metal** | `sys1mac` (Qwen3.5/Qwen4 Metal 3/4, `3,667 pp2048` M5 Pro) + `engine_cpu` | `EC_BACKEND=metal` (`ec_backend_metal.mm` + `ec_creative.metal`, VideoToolbox H.264/HEVC, shares Wan 2.2 / FLUX.2 / ACE-Step fixes) | `ec_perception_metal.mm` MSL kernels; SAM 2D rel-pos attention currently CPU fallback | `sys1mac` & Metal Creative build verified on macOS Apple Silicon (M3 Ultra / M5 Pro) |
| **WebGPU (Browser)** | Qwen3.5, Qwen4, Gemma-4 in-browser GGUF (`web/runtime/`) | WebGPU Studio (`web/studio.html`) | Preview WGSL shaders | Verified on M3 Ultra & RTX 3090 browsers; untested on AMD/Intel Windows browsers |

## Models and context

Every backend reads the model's shape from the file instead of matching a
list of known models. Each one was checked against llama.cpp on sizes it did
not run before, and against its own earlier build on the sizes it did.

| Backend | Qwen3.5 models | Weight formats | Longest prompt tested | Context bound |
|---|---|---|---|---|
| CUDA | Any dense size (0.8B, 2B, 4B, 9B, 27B, clef, Kev); any MoE (`qwen35moe`: any expert count, top-k and expert widths), checked on synthetic files only | GGUF K-quants (Q4_K, Q5_K, Q6_K) and Q8_0; MoE router F32 | 145,115 tokens, 0.8B, RTX 3090 | VRAM (f32 KV allocated by position, up to 2^26) |
| Metal, macOS | Any dense size from a quant pack; any MoE (`qwen35moe`: 35B-A3B run, any expert count / top-k / widths) | Quant pack (K-quants); MoE experts F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, mapped from the GGUF | 153,031 tokens, 0.8B and 2B, M3 Ultra; 153,352 tokens, 35B-A3B MoE (exact prefill, 4.1 h) | Largest Metal buffer (f32 KV, up to 2^27 slots); MoE experts streamed past the GPU working set |
| Metal, iOS | Same engine as macOS | Quant pack | Compiled, not run at new sizes | Device's largest buffer |
| Android | Any dense pack | Pack (F32, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K) | Launch-time capacity; prompts up to 16,384 | `--decide CTX` |
| WebGPU | Any size, dense or MoE (35B-A3B, 122B-A10B, 397B-A17B), any head, state, and conv size | 21 GGUF formats, F32 to IQ1_S | 153,352 tokens, 0.8B, on an RTX 3090 and an M3 Ultra | GPU binding limit for one layer's f16 KV (about 2 million tokens for the 0.8B) |

A model must still fit in memory: no backend offloads dense weights. The CUDA
MoE path keeps the routed experts in VRAM, in pinned host RAM, or streams the
chosen experts from the mmapped GGUF, picked from free memory
(see [`reference/hybrid-experts.md`](reference/hybrid-experts.md) and
[`receipts/CAMPAIGN_CHRONICLE.md`](../receipts/CAMPAIGN_CHRONICLE.md)).

## Cross-backend agreement

For `decide`, the CUDA, Metal macOS, and WebGPU backends return the same
answer on 30 of 30 questions.

## What runs on the Bend engine

The Bend engine runs the language model: `chat` and `decide`. The other verbs
use established models and runtimes, which the server routes to:

| Verb | Model | Runtime examples |
|---|---|---|
| `see` | D-FINE-N | ONNX Runtime; native CUDA on the CUDA backend |
| `hear` | Whisper base.en or tiny.en | whisper.cpp with ggml-Metal or GGML_CUDA; Apple SpeechAnalyzer on iOS |
| `speak` | Kokoro-82M | ONNX Runtime |

The runtime for each cell is recorded in its receipt.

## Where each backend is built

See [`backends/`](../backends/README.md). Each backend has a page with its
source location and build commands.

## Known gaps

- Android runs on the CPU. The Vulkan path for Android is not built yet. The
  battery labels the cells `android-vulkan`, but every Android receipt
  declares the CPU route.
- Native Vulkan 1.2/1.3+ on Linux is active for both the LLM stack
  (`engine_vulkan`, `backends/vulkan/`) and Creative Studio
  (`eureka-creative-serve`, `creative/backends/ec_backend_vulkan.c`), verified
  on NVIDIA RTX 3090 and AMD RDNA2 (`RADV`). As of 2026-11-27, all five Vulkan
  Turbo phases (`T1` through `T5`) are implemented and verified: single-submit
  LLM graph + wave32 `dp4a` + `BM=8` batched prefill (`416.122 tok/s` prefill,
  `105.343 tok/s` decode on `Qwen3.5-4B-Q4_K_M`, RTX 3090; `16/16` exact CLI
  parity on RTX 3090 and AMD RDNA2), GPU-resident Creative glue shaders +
  `VK_KHR_cooperative_matrix` (`57.643 TF` BF16, `53.990 TF` FP16, `148.066 TOPS`
  INT8, `29.872 TF` FA2 BF16, `601.26 ms` warm `FLUX.2-klein-4B` `256x256`
  4-step), disk `VkPipelineCache`, and automatic Tier-0 SPIR-V 1.3 fallback; see
  [`backends/vulkan/turbo-path.md`](../backends/vulkan/turbo-path.md). Windows
  Vulkan build wiring exists in `backends/windows/build.ps1` and is untested on
  Windows hardware.
- There is no CPU/WASM build of the engine.
- Windows (2026-11-16): `backends/windows/build.ps1` builds the CUDA engine
  (`engine_gpu.exe`, the emitted Bend engine with `winabi.ps1` and `wincuda.ps1`)
  and the CPU engine. Both run on Windows 11 with an RTX 3090:
  - 9B: 94 tok/s.
  - 27B Q4_K_M: 38 tok/s.
  - 35B-A3B Q4_K_S: 144 tok/s.

  The bend-app desktop app ships them behind `llb-serve.exe`. Remaining gaps:
  - the WebGPU backend is untested on AMD and Intel GPUs;
  - a 35B-A3B needs its experts in VRAM, and a smaller card streams them at about
    1 tok/s until [hybrid experts](reference/hybrid-experts.md) lands;
  - WSL2 is not tested.

  Details: [`backends/windows/BUILD.md`](../backends/windows/BUILD.md) and
  [`docs/PACKAGING.md`](PACKAGING.md).
- For Vision (`/v1/vision/*`), fused 2D relative-position HMMA FlashAttention-2
  (`ec_p_mha_rel_pos_2d`) runs on CUDA (`EC_PERCEPTION_CUDA=1`) and CPU; Vulkan
  and Metal perception backends do not yet implement a GPU 2D rel-pos attention
  shader.
- Dense/PLE Gemma-4 checkpoints (such as `gemma-4-e4b`) are explicitly refused
  on both CUDA (`host/llb_gemma4.h`) and Vulkan (`backends/vulkan/llb_gemma4_vulkan.c`);
  only Gemma-4 MoE (`26B-A4B`) is supported by `--gemma4`.
- The Metal macOS `see` cell runs D-FINE-N on the ONNX Runtime CPU execution
  provider, not on Metal.
- The iOS receipts come from a debug build with Swift optimization `-O`.
- The Android result is on one mid-tier phone. The iOS result is on one
  flagship phone.

## Receipts

The battery, its gate definitions, and the 25 cell receipts are kept in the
project's lab archive, not in this repository. Each receipt records the route,
the model file and its sha256, the device, and the measured result.
