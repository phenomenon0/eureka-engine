![Eureka Engine](docs/img/header.svg)

<p align="center">
  <img src="https://img.shields.io/badge/CUDA%20%7C%20Vulkan%201.3%20%7C%20Metal%204%20%7C%20WebGPU%20%7C%20CPU-5%20Backends-0B6654?style=flat&colorA=121312" alt="5 Backends" />
  <img src="https://img.shields.io/badge/Zero%20Python%20%7C%20Zero%20cuBLAS%20%7C%20Zero%20ggml-Apache--2.0-121312?style=flat&colorA=282D2A" alt="Native Apache-2.0" />
  <img src="https://img.shields.io/badge/Phase%20C%20ptxas-1%2C904%2F1%2C904%200%20B%20Spills-0B6654?style=flat&colorA=121312" alt="Zero Spill Kernels" />
</p>

<p align="center">
  <em>Unified zero-dependency native AI engine: Open LLMs &amp; MoE (Qwen4, Gemma-4-26B-A4B MoE, Inkling 2 Mini <code>.strata</code>/<code>.eukc</code>, Qwen3.5), 7/7 native Creative frontier pipelines across CUDA/Vulkan/Metal/HIP, real HF CUDA Vision (SAM-ViT, SlimSAM, Depth-Anything-V2, YOLOS), and zero-server WebGPU execution.</em>
</p>

<p align="center">
  <a href="https://omenworks.dev/eureka-engine/"><strong>Site &amp; Receipts</strong></a> ·
  <a href="https://phenomenon0.github.io/eureka-engine/"><strong>GitHub Pages Mirror</strong></a> ·
  <a href="https://omenworks.dev/eureka-engine/models.html"><strong>Models &amp; 55 Recipes</strong></a> ·
  <a href="https://omenworks.dev/eureka-engine/vision.html"><strong>Vision &amp; SAM</strong></a> ·
  <a href="https://omenworks.dev/eureka-engine/stage.html"><strong>Multimodal Dev Stage</strong></a> ·
  <a href="https://omenworks.dev/eureka-engine/studio.html"><strong>WebGPU Studio</strong></a> ·
  <a href="https://omenworks.dev/eureka-engine/docs.html"><strong>Docs</strong></a>
</p>

---

## Architecture at a Glance

Eureka Engine v2 unifies four zero-Python native C11/CUDA/Vulkan/Metal/WebGPU stacks behind a shared local HTTP/SSE surface (`:8080` / `:8099` / `:9932`) and Rust CLI (`cli/eureka`):

1. **LLMs, Sparse MoE & Decision Runtime (`host/`, `backends/`, `tools/sys1dual/`):**
   - Native **Qwen4-35B-A3B** (CUDA + Vulkan 1.3: lossless Top-8 MTP `K=4..6`, `5.5K` `pp2048`, `138.2 tok/s` Vulkan 1.3), **Gemma-4-26B-A4B MoE** (native CUDA `177.3 tok/s`, Vulkan 1.3 `112.5 tok/s`, and WebGPU browser runtime; dense/PLE Gemma-4 variants explicitly refused at load time on both CUDA and Vulkan), **Inkling 2 Mini** (`.strata` and `.eukc` EUQ-v2 iMix cartridges via `engine_gpu --inkling` with symlink-following `realpath()` / `_fullpath()` companion `tokenizer.json` lookup + on-GPU DSpark + CPU `InkCpuPool`; Vulkan `--bench`/probe), **Gemma-3-12B** LTX-2.3 text encoder, Qwen3.5 (`0.8B`–`27B`, `35B-A3B` MoE), Llama, and DeepSeek.
   - Tolerance-gated Fast tier enabled by default (`mode: "fast"`), bit-exact regression oracle isolated via `--exact` / `LLB_EXACT=1` (`dec_graph[4]` isolation), configurable `llb-serve --engine-timeout` silence watchdog (default `180 s`), opt-in fail-closed `LLB_EE_DISPATCH_TABLE` v2 kernel dispatch, and **[The Omen Runtime](docs/OMEN_RUNTIME.md)** unifying the Minsky Register memory/rollback layer with the Omega V2.2 unbounded parallel branching, 512-step resumable streaming, loop-retirement, and crash-proof 6-seal `LlbOmegaTx` 2PC execution layer ([detailed guide](docs/MINSKY_OMEGA_V22.md)).
2. **Eureka Creative Engine (`creative/`, 7/7 Portable Frontier Pipelines + Multi-Arch Probes):**
   - Single-binary `eureka-creative-serve` (`:8099`) shipping all **7** end-to-end native frontier engines across **CUDA, Vulkan 1.3, Metal, and AMD HIP** (`ec_flux2`, `ec_zimage`, `ec_wan22`, `ec_ltx2` 22B joint A/V, `ec_acestep` 1.5 XL, `ec_trellis2` 3D, and `ec_idol` 1M 3DGS), plus 21 additional safetensors architecture probe/benchmark schemas in `creative/ec_models.cu` and 55 curated preset recipes (`creative/ec_recipes.c`).
   - Verified production fixes across shared portable sources: **Wan 2.2 TI2V-5B** (`b==3` VAE encoder identity shortcut raising frame-0 I2V PSNR `20.6 -> 35.4 dB`, isotropic cover-crop with `0%` aspect stretch, warm DiT `load_ms=0` giving `6.6–7×` faster consecutive 480p clips, `25f` non-distilled floor, HD `1280×704 49f@24fps` preset), **LTX-2.3-22B** Joint A/V (`-af apad` audio mux preserving `49/49` frames), **FLUX.2-Klein-4B** Img2Img empirical-mu `sigma0 = denoise` inversion at exact step counts, **ACE-Step 1.5** exact BF16 GQA FA2 cross-attention + automatic vocal/lyrics SFT routing (`28 steps`, `CFG 5.0`), and strict single-owner GPU arbitration (`g_gpu_arb_mu`) between Creative and Vision routes.
3. **Real HF CUDA Vision & Multi-Paradigm Perception Suite (`vision/`):**
   - Zero-Python native CUDA & CPU adapters (`vision/ec_vision_hf.h`, `vision/ec_vision_http.h`, `vision/ec_perception_cuda.cu`) running real HuggingFace `.safetensors` checkpoints directly over `/v1/vision/{health,models,unload,detect,segment,track,depth}`: **`SAM-ViT-Base` / `SAM-ViT-Large` / `SlimSAM-50` / `SlimSAM-77`** (fused 2D rel-pos HMMA FlashAttention-2 + HMMA `ConvTranspose2d`, beating PyTorch 2.11 `torch.compile` FP16 on SAM-ViT-Large/Base and SlimSAM-77), **`Depth-Anything-V2-Small` / `Depth-Anything-V2-Base`**, and **`YOLOS-Small` / `YOLOS-Tiny`** (beating PyTorch 2.11 `torch.compile` FP16 on YOLOS-Small).
   - `creative/build.sh` auto-links CUDA Perception into `eureka-creative-serve` when `EC_BACKEND=cuda`. Named schema aliases (`sam3`, `dfine`, `gdino`, `rtdetr`, `yolo-world`, etc.) remain local synthetic fixture harnesses when real HF checkpoints are not provided.
4. **`.eukc` v1 Quantization (`quant/`), Dev Stage & WebGPU Studio (`web/`):**
   - 16 KiB-aligned CRC32C-verified `.eukc` v1 repacker, verifier, iMix planner (`quant/euq_imix.c`, `quant/euq_planner.c`), and native CUDA runtime execution for Inkling 2 Mini `.eukc` cartridges (`EUQ-LoopMix` `QUALITY` / `BALANCED` / `TURBO`), alongside `eureka repack` for `EUQ-H4` / `EUQ-SVD4` / `EUQ-MM4`.
   - Interactive **Multimodal Dev Stage** (`web/stage.html`), **Vision Workbench** (`web/vision.html`), and zero-server **WebGPU Studio** (`web/studio.html`).

---

## Verified RTX 3090 Receipts (`main` · v0.6.0-beta)

All numbers below are paired measurements on `1× NVIDIA GeForce RTX 3090 (sm_86, 24 GiB, CUDA 13.1, Vulkan 1.3 CoopMat)` audited in the **[Campaign Chronicle (Markdown)](receipts/CAMPAIGN_CHRONICLE.md)** and **[Interactive HTML Chronicle](receipts/CAMPAIGN_CHRONICLE.html)**. Execution modes are separated and never conflated.

### LLM & Sparse MoE Throughput

| Workload & Exact Mode | Eureka Engine v2 | Reference / Baseline | Notes |
|---|---:|---:|---|
| **Qwen4-35B-A3B** Pure `B=1` decode (`UD-IQ4_XS`) | **`214.9 tok/s`** (`208.5` QA) | `181.4` Strata · `117.1` llama.cpp | `1.84×` vs llama.cpp `B=1` |
| **Qwen4-35B-A3B** Lossless Top-8 MTP (`K=4 / K=5 / K=6`) | **`485.9 / 506.5 / 519.7 tok/s`** | `214.9 tok/s` (`B=1`) | `64/64` Quicksort bit-exact · `99.22%` TF-512 Top-1 |
| **Qwen4-35B-A3B** Prefill `pp2048` · Vulkan 1.3 | **`5,512 tok/s`** · **`138.2 tok/s`** Vk | `3,551` llama.cpp · `2,497` Strata | `2.21×` vs Strata `pp2048` · `3.65×` Vulkan decode |
| **Inkling 2 Mini** Real `SQ-10` / `SQ-20` Plain `B=1` | **`148.5 / 112.0 tok/s`** | `99.8 / 80.3` MIT Strata 3090 | `1.49× / 1.40×` Strata · `832/832` bit-exact `SQ-20` |
| **Inkling 2 Mini** Real `SQ-10` / `SQ-20` DSpark | **`240.8 / 206.5 tok/s`** (`177.8`/`162.8` T8) | `198.9` MIT RTX 5090 Strata | Beats RTX 5090 Strata on 1× RTX 3090 · `233.6` live SSE |
| **Inkling 2 Mini** `.eukc` EUQ-v2 iMix (`QUALITY` / `BALANCED` / `TURBO`) | **`159.8 / 161.6 / 170.0`** `B=1` · **`236.6 / 230.6 / 269.4`** DSpark T5 | `100.1 tok/s` `SQ-20` `B=1` | `12.61 / 12.49 / 10.86 GiB` · up to `296.4 tok/s` live Bend App SSE ([receipt](receipts/inkling-peak/peak_imix_results.json)) |
| **Inkling 2 Mini** Vulkan 1.3 CoopMat (`--bench`) · TC `pp1024` | **`156.5 tok/s`** Vk · **`4,824`** `pp1024` | `1.56×` faster than Strata CUDA | `12.09 ms` `M=8` verify · Vulkan `--bench`/probe (`16/16` RTX 3090 + `9/9` Lavapipe) |
| **Gemma-4-26B-A4B** Native CUDA · Vulkan 1.3 (`Q5_K_M`) | **`177.3 tok/s`** CUDA · **`112.5`** Vk | `146.6` llama.cpp `tg128@16` | `1.21×` vs llama.cpp · `96/96` code bit-exact · WebGPU runtime + `3.73×` `EUQ-MM4` preview |

### Real HF CUDA Vision vs PyTorch 2.11 (`cu128`, RTX 3090)

Paired warm CUDA Graph timings on real HuggingFace `.safetensors` checkpoints (`receipts/vision-vs-pytorch/`, `0 B` ptxas spills across `sm_75..sm_120`, `171/171` CUDA tests PASS):

| Real HF Checkpoint | Eureka CUDA (FP16 / INT8) | PyTorch 2.11 Eager FP16 | PyTorch 2.11 `torch.compile` FP16 | Accuracy vs FP32 Oracle |
|---|---:|---:|---:|---|
| **SAM-ViT-Large** (`312M`, `1024px`) | `82.27` / **`54.01 ms`** enc (`55.96 ms` full) | `94.91` (`96.15` full) | `69.77 ms` enc | `1.29×` vs compile · IoU `1.0000` (FP16) / `0.9984` (INT8) |
| **SAM-ViT-Base** (`93.7M`, `1024px`) | `29.87` / **`23.94 ms`** enc (`25.92 ms` full) | `38.37` (`39.29` full) | `26.86 ms` enc | `1.12×` vs compile · IoU `0.9985` (FP16) / `0.9955` (INT8) |
| **SlimSAM-77** (`9.7M`, `1024px`) | `8.60` / **`8.32 ms`** enc (`10.27 ms` full) | `78.88` (`79.26` full) | `31.85 ms` enc | `3.83×` vs compile · IoU `0.9988` (FP16) / `0.9917` (INT8) |
| **SlimSAM-50** (`27.9M`, `1024px`) | `16.31` / `15.47 ms` enc (`17.35 ms` full) | `25.70` (`27.68` full) | `14.20 ms` enc | `1.66×` vs eager · IoU `0.9996` (FP16) / `0.9973` (INT8) |
| **YOLOS-Small** (`30.7M`, `512×864`) | `5.83` / **`5.47 ms`** (`182.9 FPS`) | `14.96 ms` | `6.85 ms` | `1.25×` vs compile · `5/5` dets, IoU `0.9995` (FP16) |
| **YOLOS-Tiny** (`6.5M`, `800×1328`) | `8.70` / `8.99 ms` (`115.0 FPS`) | `7.18 ms` | `6.87 ms` | `3/3` dets, IoU `0.9987` (FP16; PyTorch faster here) |
| **Depth-Anything-V2-Small** (`24.8M`, `518px`) | `7.96` / `7.41 ms` (`135.0 FPS`) | `4.67 ms` | `3.77 ms` | `cos=1.000000`, `AbsRel=0.00080` (PyTorch faster here) |
| **Depth-Anything-V2-Base** (`97.5M`, `518px`) | `17.47` / `15.67 ms` (`63.8 FPS`) | `12.31 ms` | `11.08 ms` | `cos=1.000000`, `AbsRel=0.00111` (PyTorch faster here) |

### Detection & SAM 3 (17 Paradigms), Creative Wave 5 (28 Archs / 55 Recipes) & `.eukc` v1

| Subsystem & Kernel / Pipeline | CUDA (`sm_86`) | Vulkan 1.3 (`CoopMat`) | Parity & Verification |
|---|---:|---:|---|
| **640px YOLO 3-Stage Spine (Implicit-GEMM TC)** | **`671.4 FPS`** (`1.489 ms`, **`7.91×`**) | **`400.8 FPS`** (`2.495 ms`, `2.79×`) | `17.5×` Conv3×3 · `171/171` PASS |
| **Perception ViT-B / ViT-L W4A8 (`cp.async`)** | **`1,058.4 FPS`** / **`388.3 FPS`** | **`517.9 FPS`** / **`146.4 FPS`** | `0.00e+00` whole-model graph · `336/336` 0-spill |
| **1024px SAM 3 Global Attention (HMMA / CoopMat FA2)** | **`1.30 ms`** (**`25.25×`**) | **`2.72 ms`** (**`34.87×`**) | Presence `0.9965` vs `0.0060` · ByteTrack `0` switches |
| **Creative Wave 5 HD Image (`W4A8` + `TaylorSeer-2`)** | **`10.28 ms`** (**`7.27×`**) | **`13.97 ms`** (**`5.78–6.22×`**) | `cos=1.0000` · `334×` lower ODE MSE · `TAEF1` `0.12 ms` |
| **CausVid 4-Step Streaming Video · `SpargeAttn`** | **`12.15 ms`** (**`6.16×`**, **`1,317 FPS`**) · **`5.15×`** | **`16.42 ms`** (`4.98×`, `974 FPS`) · **`2.70×`** | `2.66 ms` 1st chunk · `255/255` 0-spill · `29/29` SPIR-V |
| **GPU Audio `iSTFT OLA` · `3D VAE` · `Conv1D+Snake`** | **`1,929×`** · **`429×`** · **`352×`** | **`1,627×`** · **`322×`** · **`280×`** | `cos=1.000000` · `28/28` models · `55/55` recipes |
| **`.eukc` v1 Quant (`EUQ-H4` / `SVD4` / `MM4`)** | **`835.5 GB/s`** · **`344.7 TOPS`** (`5.96×`) | Host C11 + CRC32C verifier | `3.50–3.73×` `mmproj` · SAM 3 `MaskIoU 1.0000` · `270/270` 0-spill |

### Zero-Spill Matrix, Binary Diet & Security Verification

- **Phase C Zero-Spill Proof:** `ptxas -v` verified **`1,904 / 1,904`** kernel-architecture builds (`sm_75..sm_120`) with **`0 B` stack / `0 B` STL / `0 B` LDL** and `0` compiler warnings.
- **Anti-Bloat Discipline:** Phase A pruned `-1.75 MiB` ELF / `-2.29 MiB` `.nv_fatbin` (`-4,985` net LOC, 50 duplicate kernels deleted); Creative Wave 5 added W4A8, Sage2/Sparge, CausVid, 8 new models, and 10 recipes in just `+32–54 KiB` `.text` (Vulkan `2.43 MiB`).
- **Adversarial QA Trail:** 9/9 formal QA/visual rejections caught and independently closed across Phases A–D plus formal TLA+ verification (`9/9` TLC specs, `7/7` mutants); `0` errors across `compute-sanitizer` (`memcheck` & `initcheck`), Clang 21 ASan+UBSan+LSan (incl. Mesa Lavapipe), Valgrind `--leak-check=full`, `cppcheck`, and `semgrep`.

---

## Native Backends

| Backend | Platform & Targets | Honest Support Status | Guide |
|---|---|---|---|
| **CUDA** | Linux & Windows (`sm_75`–`sm_120`) | Verified on Linux & Windows 11 RTX 3090: Qwen3.5/Qwen4/Gemma-4 MoE/Inkling (`.strata` & `.eukc`), 7/7 Creative frontier engines, real HF CUDA Vision (`SAM-ViT`, `SlimSAM`, `Depth-Anything-V2`, `YOLOS`) | [backends/cuda](backends/cuda/README.md) · [backends/windows](backends/windows/BUILD.md) |
| **Vulkan 1.3** | Linux & Windows (NVIDIA / AMD / Intel / Lavapipe) | Linux verified on RTX 3090 & AMD RDNA2 (`RADV`): `138.2 tok/s` Qwen4, `112.5 tok/s` Gemma-4 MoE, 7/7 Creative engines (incl. Wan 2.2 / FLUX.2 / ACE-Step fixes), Inkling `--bench` (`156.5 tok/s`). Windows Vulkan wired in `backends/windows/build.ps1` (untested on Windows GPU). Vision 2D rel-pos attention falls back to CPU on non-CUDA | [backends/vulkan](backends/vulkan/README.md) |
| **AMD HIP** | Linux ROCm (`gfx1036`/`gfx942`/`gfx950`/`gfx1201`) | Native Creative HAL (`EC_BACKEND=hip`, `dlopen(libamdhip64)`, zero `DT_NEEDED`), 7/7 frontier engines + verified `.hsaco` dispatch | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| **Metal** | macOS Apple Silicon (Unified Memory) | `sys1mac` Qwen3.5/Qwen4 (`3,667 pp2048` M5 Pro), 7/7 Creative frontier engines + `.metallib` override consumer; Vision runs MSL/CPU (2D rel-pos SAM currently CPU fallback) | [backends/metal](backends/metal/README.md) |
| **WebGPU** | Zero-install Browser Runtime (`web/`) | In-browser GGUF execution for Qwen3.5, Qwen4 & Gemma-4 (`web/runtime/`), WASM tokenizer, Dev Stage & Studio (untested on AMD/Intel Windows browsers) | [Live Dev Stage](https://omenworks.dev/eureka-engine/stage.html) · [WebGPU Studio](https://omenworks.dev/eureka-engine/studio.html) |
| **SIMD CPU & Mobile** | Linux/Windows/macOS AVX2/NEON · iOS & Android | Verified `engine_cpu` + `InkCpuPool` (`cos=1.000000`), standalone `ec-perception-cli`, `eureka-repack`, iOS/Android mobile engines | [backends/ios](backends/ios/README.md) · [backends/android](backends/android/README.md) |

---

## Quick Start

### One-Line Install

```sh
# Linux (CUDA · Vulkan · CPU + native tray)
curl -LsSf https://omenworks.dev/eureka-engine/install.sh | sh

# Linux / Docker / SSH headless CLI only
curl -LsSf https://omenworks.dev/eureka-engine/install.sh | sh -s -- --cli-only

# macOS Apple Silicon (Metal 4)
brew install --cask phenomenon0/tap/eureka-app
```

```powershell
# Windows 11 x64 (CUDA · Vulkan)
irm https://omenworks.dev/eureka-engine/install.ps1 | iex
```

### Scratch-Only Source Builds

All builds write to scratch (`OUT=/tmp/eureka-engine-build` by default) and never dirty the source tree:

```sh
# Hygiene + ASan/UBSan host regression suite
make verify

# Build CUDA LLM, Vulkan LLM, and Creative/Vision servers
make build-gpu
make build-vulkan
make build-creative-cuda
make build-creative-vulkan

# Package self-contained Linux release bundle (CUDA + Vulkan + CPU + SHA256SUMS)
make package-linux

# Run Rust CLI tests (scratch target dir)
CARGO_TARGET_DIR=/tmp/eureka-cargo cargo test --manifest-path cli/eureka/Cargo.toml
```

### Detection, SAM 3 & `.eukc` Repack CLI Examples

```sh
# Probe 17-paradigm perception server (:8099) & run open-vocab detection / SAM 3 / Depth-Pro
eureka vision health  --port 8099
eureka vision detect  street.png --model yolo-world --prompt "person . car . drone . helmet" --port 8099
eureka vision detect  frame.png  --model deim --score 0.30 --port 8099
eureka vision segment scene.png  --model sam3 --prompt "red ball" --presence 0.45 --port 8099
eureka vision track   start f0.png --model bytetrack+sam3 --prompt "person . car . drone" --port 8099
eureka vision depth   room.png   --model depth-pro --out depth.png --port 8099

# Novel .eukc v1 multimodal quantization & CRC32C cartridge verification
eureka repack mmproj mmproj-google_gemma-4-26B-A4B-it-f16.gguf gemma4_mm4.eukc --mode w4a4 --json
eureka repack dit    z_image_turbo.safetensors z_image_svd4.eukc --rank 32 --json
eureka repack verify gemma4_mm4.eukc --json
```

---

## Documentation & Receipts

- [receipts/MAC_PAIRED_BENCHMARKS.md](receipts/MAC_PAIRED_BENCHMARKS.md) · [receipts/qwen4-35b-a3b/METAL4_LEDGER.md](receipts/qwen4-35b-a3b/METAL4_LEDGER.md) · [bench_metal/m5_probe/M5_PRO_ROOFLINE.md](bench_metal/m5_probe/M5_PRO_ROOFLINE.md) — Consolidated paired Apple Silicon benchmarks (Apple M5 Pro Metal 4 vs. MLX `0.32.5` & `llama.cpp`, M3 Ultra Metal MoE/dense vs. `llama.cpp`, and M3 Ultra WebGPU race vs. `wllama` / `WebLLM` / `Transformers.js`)
- [receipts/CAMPAIGN_CHRONICLE.md](receipts/CAMPAIGN_CHRONICLE.md) · [receipts/CAMPAIGN_CHRONICLE.html](receipts/CAMPAIGN_CHRONICLE.html) — Complete Edition 3 Campaign Chronicle (Phases A–D receipts, zero-spill matrix, QA rejections, Verdict Gates v2 drops)
- [receipts/vision-vs-pytorch/eureka_sam_all4.txt](receipts/vision-vs-pytorch/eureka_sam_all4.txt) · [receipts/vision-vs-pytorch/eureka_yolos_both.txt](receipts/vision-vs-pytorch/eureka_yolos_both.txt) · [receipts/vision-vs-pytorch/eureka_vision_results_v2.txt](receipts/vision-vs-pytorch/eureka_vision_results_v2.txt) — Real HF CUDA Vision vs PyTorch 2.11 paired RTX 3090 receipts
- [receipts/inkling-peak/peak_imix_results.json](receipts/inkling-peak/peak_imix_results.json) · [docs/inkling_peak_explainer.md](docs/inkling_peak_explainer.md) — Inkling 2 Mini `.eukc` EUQ-v2 iMix & Minsky register receipts and explainer
- [receipts/TLA_VERIFICATION_REPORT.md](receipts/TLA_VERIFICATION_REPORT.md) · [docs/tla/UnifiedServeEngineFSM.tla](docs/tla/UnifiedServeEngineFSM.tla) — Exhaustive TLA+/TLC state-machine verification report (9/9 specs, 7/7 mutants)
- [receipts/v2-frontier-swarm/LEDGER.md](receipts/v2-frontier-swarm/LEDGER.md) — Phase A/B commit chain and paired hardware receipts
- [receipts/quant-research/SUMMARY_KEEP_DROP.md](receipts/quant-research/SUMMARY_KEEP_DROP.md) — Novel `.eukc` v1 quantization keep/drop ledger
- [docs/README.md](docs/README.md) — Documentation map
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Engine, host, HAL, and server layout
- [docs/PACKAGING.md](docs/PACKAGING.md) — Cross-platform build & release packaging (Linux, macOS, Windows)
- [docs/backends.md](docs/backends.md) — Backend capability matrix
- [docs/reference/http-api.md](docs/reference/http-api.md) — HTTP/SSE endpoints (`/v1/chat/completions`, `/v1/creative/*`, `/v1/vision/*`, `/v1/vision/unload`, `/v1/decide`)
- Live Sites: [omenworks.dev/eureka-engine](https://omenworks.dev/eureka-engine/) (canonical) · [phenomenon0.github.io/eureka-engine](https://phenomenon0.github.io/eureka-engine/) (GitHub Pages mirror)
