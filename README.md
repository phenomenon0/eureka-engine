![Eureka Engine](docs/img/header.svg)

<p align="center">
  <img src="https://img.shields.io/badge/CUDA%20%7C%20Vulkan%201.3%20%7C%20Metal%204%20%7C%20WebGPU%20%7C%20CPU-5%20Backends-0B6654?style=flat&colorA=121312" alt="5 Backends" />
  <img src="https://img.shields.io/badge/Zero%20Python%20%7C%20Zero%20cuBLAS%20%7C%20Zero%20ggml-Apache--2.0-121312?style=flat&colorA=282D2A" alt="Native Apache-2.0" />
</p>

<p align="center">
  <em>Four AI runtimes in one zero-dependency native binary: open LLMs and MoE, 20 Creative image/video/audio architectures (45 recipes), from-scratch SAM 3 + 13-architecture perception, and zero-server WebGPU execution.</em>
</p>

<p align="center">
  <a href="https://omenworks.dev/eureka-engine/"><strong>Site &amp; Receipts</strong></a> ·
  <a href="https://omenworks.dev/eureka-engine/models.html"><strong>Models &amp; 45 Recipes</strong></a> ·
  <a href="https://omenworks.dev/eureka-engine/vision.html"><strong>SAM 3 Vision Workbench</strong></a> ·
  <a href="https://omenworks.dev/eureka-engine/studio.html"><strong>WebGPU Studio</strong></a> ·
  <a href="https://omenworks.dev/eureka-engine/docs.html"><strong>Docs</strong></a>
</p>

---

## Architecture at a Glance

Eureka Engine v2 unifies four zero-Python native C11/CUDA/Vulkan/Metal/WebGPU stacks behind a shared local HTTP/SSE surface (`:9932` / `:8080`) and Rust CLI (`cli/eureka`):

1. **LLMs, Sparse MoE & Decision Runtime (`host/`, `backends/`, `tools/sys1dual/`):**
   - Native Qwen4 35B-A3B, Inkling 2 Mini (`.strata`, `host/llb_inkling*.{h,cuh}`), Qwen3.5, Llama, Gemma, and DeepSeek via direct GGUF v3 streaming, zero-update CUDA/Vulkan graphs, FP16/Q8_0 KV cache, Split-K FlashDecoding, lossless MTP `K=4`, and Cowrie Merkle StatePages.
   - Tolerance-gated Fast tier enabled by default (`mode: "fast"`), with a bit-exact regression oracle always available via `--exact` / `LLB_EXACT=1`.
2. **Eureka Creative Engine (`creative/`, 20 Architectures + 45 Curated Recipes):**
   - Single-binary `eureka-creative-serve` auto-detecting 20 Hugging Face safetensors families across Image, Video, and Audio: **FLUX.1 / Schnell / FLUX.2**, **Chroma / FLUX-Krea**, **SD3.5 MMDiT-X**, **Qwen-Image**, **Sana Linear-DiT**, **HiDream-I1**, **Z-Image**, **HunyuanVideo**, **CogVideoX**, **Wan 2.2 / VACE**, **LTX-2.3 / 2.5 Dual A/V**, **Mochi-1**, **Cosmos-Predict2**, **SeedVR2**, **ACE-Step 1.5 XL**, and **Stable Audio Open** — plus 45 built-in recipes (`creative/ec_recipes.c`).
   - 100% GPU-resident audio vocoder (`Conv1D+Snake`, zero-atomic gather `iSTFT OLA`), tiled 3D causal video VAE, exponential-integrator **DPM-Solver++ 2M** and **UniPC** RF ODE samplers, W8A8/FP8 TensorCore DiT GEMMs, and TeaCache video loops across CUDA, Vulkan SPIR-V 1.3, Metal MSL, and WebGPU WGSL.
3. **Native SAM 3 & 13-Architecture Unified Perception (`vision/`):**
   - Zero Python, zero PyTorch, zero ONNX Runtime, zero cuBLAS/cuDNN across all 5 backends (CUDA HMMA/IMMA, Vulkan 1.3 `VK_KHR_cooperative_matrix`, Metal 4 MSL, WebGPU WGSL, SIMD CPU).
   - **SAM 3** (PE-Core ViT + SimpleFPN + Text/Point/Box/Exemplar/Mask prompts + DETR concept detector + decoupled **Presence Head** hallucination gate + multi-object simultaneous video memory tracker), **RT-DETR**, **RF-DETR**, **D-FINE**, **Grounding-DINO**, **OWL-v2**, **YOLOv11**, **YOLOv12**, **YOLOv11-Pose (17-kpt)**, **YOLOv11-OBB (Sutherland-Hodgman rotated NMS)**, and **Depth Anything V2 / V3**.
   - Exposed over `/v1/vision/{health,models,segment,track,detect,depth}`, `eureka vision` Rust CLI, and standalone `ec-perception-cli` (CUDA/Vulkan/CPU).
4. **Zero-Server WebGPU Studio & Local Bridge (`web/`):**
   - Runs GGUF models directly in the browser GPU via WGSL + WASM, inspects GGUF headers and VRAM fit offline, and bridges explicitly to local `eureka-creative-serve` and `eureka serve` endpoints.

---

## Verified RTX 3090 Receipts (v2)

All numbers below are paired measurements on `1× NVIDIA GeForce RTX 3090 (sm_86, 24 GiB, CUDA 13.1, Vulkan 1.3 CoopMat)` recorded in [receipts/v2-frontier-swarm/LEDGER.md](receipts/v2-frontier-swarm/LEDGER.md) (`feat/eureka-v2-frontier-swarm @ a8aad55`). Execution modes are listed separately and never conflated.

### LLM & Sparse MoE Throughput

| Workload & Exact Mode | Eureka Engine v2 | Reference / Baseline | Notes |
|---|---:|---:|---|
| **Qwen4-35B-A3B** Pure `B=1` decode (`UD-IQ4_XS`) | **`189.9 tok/s`** | `181.4` Strata · `117.1` llama.cpp | `1.62×` vs llama.cpp `B=1` |
| **Qwen4-35B-A3B** Prefill `pp2048` (`UD-IQ4_XS`) | **`4,513 tok/s`** (`4,580` peak) | `3,551` llama.cpp · `2,497` Strata | `1.27×` vs llama.cpp · `1.81×` vs Strata (`3,667` Metal 4 M5 Pro) |
| **Qwen4-35B-A3B** Lossless MTP `K=4` (Top-8 exact) | **`391.6 tok/s`** | `189.9 tok/s` (`B=1`) | `2.06×` lossless multi-token prediction |
| **Qwen4-35B-A3B** Opt-in Relaxed MTP (`--moe-k 6 --mtp-margin 0.40`) | **`414.1 tok/s`** | `189.9 tok/s` (`B=1`) | `2.18×` opt-in relaxed speculative mode |
| **Inkling 2 Mini** SQ-10 CUDA Graph (`S5_K + SF4`, 48 visits) | **`171.3 tok/s`** (`5.84 ms`) | `13.9 tok/s` (`72.09 ms`) | `12.35×` decode · `1,600.1 tok/s` `pp512` (`31.2×`) · `489.3 GB/s` |
| **Inkling 2 Mini** SQ-15 / SQ-20 CUDA Graph | **`128.7`** / **`105.0 tok/s`** | `16.1` / `13.8 tok/s` | `7.97×` / `7.60×` · `530.3` / `652.2 GB/s` |
| **Inkling 2 Mini** Vulkan 1.3 BDA `VkGraph` (48-visit E2E) | **`80.8 tok/s`** (`12.38 ms`) | `1.68×` faster than base CUDA | `633.9 GB/s` `Q8_ROW` · 9/9 PASS on RTX 3090 + Lavapipe |

### Creative Studio (20 Architectures, 45 Recipes) & SAM 3 Perception (13 Architectures)

| Subsystem & Kernel / Pipeline | CUDA (`sm_86`) | Vulkan 1.3 (`CoopMat`) | Parity & Verification |
|---|---:|---:|---|
| **Zero-Atomic Gather `iSTFT OLA`** | **`1,929×`** (`41.3 → 0.02 ms`) | **`1,627×`** | `cos=1.000000`, 100% GPU-resident |
| **Tiled 3D Causal Video VAE Conv** | **`429×`** (`27.0 → 0.06 ms`) | **`322×`** | `cos=1.000000`, Wan 2.2 / Hunyuan / LTX |
| **Fused `Conv1D + Snake` Audio Vocoder** | **`352×`** (`17.9 → 0.05 ms`) | **`280×`** | `cos=1.000000`, ACE-Step 1.5 / Stable Audio |
| **Sana Linear Attn vs FA2 · Bidir A/V (`V↔A`)** | **`5.89×`** · **`0.02 ms`** | **`4.02×`** · **`0.19 ms`** | `7.44×` W4 Vulkan batch speedup |
| **W8A8 / FP8 DiT · TeaCache 16-Step Video** | **`1.99×`** · **`1.51×`** | **`1.80×`** · **`1.46×`** | `63.2 dB` PSNR · UniPC/DPM++ `2×` fewer steps |
| **Perception ViT-Base (12 blk) INT8-IMMA Graph** | **`490.2 FPS`** (`2.04 ms`) | **`365.9 FPS`** (`2.73 ms`) | `0.00e+00` bit-exact graph replay |
| **Perception ViT-Large (24 blk) INT8-IMMA Graph** | **`190.9 FPS`** (`5.24 ms`) | **`146.4 FPS`** (`6.83 ms`) | `140/140` PASS on both CUDA & Vulkan |
| **SAM 3 Image / Video / RT-DETR / Depth-V3 E2E** | **`1,212` / `802` / `1,687` / `1,241 FPS`** | Full parity | Presence Head: `0.9965` present vs `0.0060` absent |

### Anti-Bloat Diet, Register Spills & Security Verification

- **Net Binary Shrink After All 15 Feature Commits (`3b3e0e7 → a8aad55`, 3 Diet Passes):**
  - `eureka-creative-serve` (CUDA): ELF `18.61 → 16.77 MiB` (**`-1.75 MiB`**), `.nv_fatbin` `15.86 → 13.46 MiB` (**`-2.29 MiB`**).
  - `ec-bench` (CUDA): ELF `18.51 → 16.83 MiB` (**`-1.60 MiB`**), `.nv_fatbin` `15.86 → 14.02 MiB` (**`-1.76 MiB`**).
  - `-4,985` net LOC pruned across `diet-refactor` (`-1,990`), `vision/` W4 (`-2,959`), and `ec_models.cu` W4 (`-36`), including 50 duplicate CUDA kernels deleted.
- **Zero-Spill Kernels:** `ptxas -v` verified **`0 B` stack / `0 B` STL / `0 B` LDL** across `252 / 252` Inkling builds (`42` kernels × `sm_75, sm_80, sm_86, sm_89, sm_90, sm_120`) and `131 / 131` Creative CUDA kernels.
- **Zero-Defect Sanitizer & Security Gates:** `make verify` PASS (578 files); `ec-bench` `75/75` CUDA & `79/79` Vulkan PASS; `ec-perception-test` `140/140` CUDA & Vulkan PASS; `compute-sanitizer` `memcheck` & `initcheck` `0 errors`; Clang 21 ASan+UBSan+LSan (including Vulkan Mesa Lavapipe) & Valgrind `--leak-check=full` `0 errors / 0 leaks`; `cppcheck` & `semgrep` `0 findings`; strict `-Wall -Wextra -Werror` `0 warnings`.
- **Hardened Boundaries:** `realpath()` path containment (`ec_safetensors.c`, `ec_vision_http.h`), constant-time API auth + bounded worker threads + `Content-Length` overflow checks (`ec_serve.c`), `ffmpeg`/`ffprobe` leading-`-` argument injection blocks & codec allowlists (`ec_media.c`, `ec_nvenc.c`), PPM/PNG/DEFLATE/SHM ring bounds checks, and unsigned underflow / div-by-zero guards across JSON & `.strata` loaders.

---

## Five Native Backends

| Backend | Platform & Targets | Capabilities | Guide |
|---|---|---|---|
| **CUDA** | Linux & Windows (`sm_75`–`sm_120`) | HMMA/IMMA TensorCores, zero-update CUDA Graphs, 0 B spills, Qwen4/Inkling/Creative/SAM 3 | [backends/cuda](backends/cuda/README.md) · [backends/windows](backends/windows/BUILD.md) |
| **Vulkan 1.3** | Linux & Windows (NVIDIA / AMD / Intel / Lavapipe) | `VK_KHR_cooperative_matrix`, BDA `VkGraph`, 12 Creative SPIR-V shaders, 366 FPS ViT-B | [backends/vulkan](backends/vulkan/README.md) |
| **Metal 4** | macOS Apple Silicon (Unified Memory) | 10/10 Inkling SIMD MSL kernels, Creative A/V MSL, Perception MSL, `3,667 pp2048` M5 Pro | [backends/metal](backends/metal/README.md) |
| **WebGPU** | Zero-install Browser Runtime (`web/`) | Dawn/Tint-verified WGSL (`9/9` Inkling, `12/12` Creative, Perception), WASM tokenizer | [Live WebGPU Studio](https://omenworks.dev/eureka-engine/studio.html) |
| **SIMD CPU & Mobile** | AVX2 / FMA / ARM NEON · iOS & Android | Multi-core `InkCpuPool` (`cos=1.000000`), standalone `ec-perception-cli`, mobile engines | [backends/ios](backends/ios/README.md) · [backends/android](backends/android/README.md) |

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

### Vision & Creative CLI Examples

```sh
# Probe local perception server health & run SAM 3 concept segmentation
eureka vision health
eureka vision segment --image scene.png --prompt "red ball"
eureka vision detect  --image street.png --model yolo11-pose
eureka vision depth   --image room.png   --model depth-v3
```

---

## Documentation

- [receipts/v2-frontier-swarm/LEDGER.md](receipts/v2-frontier-swarm/LEDGER.md) — Complete Phase A v2 commit chain and paired hardware receipts
- [docs/README.md](docs/README.md) — Documentation map
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Engine, host, HAL, and server layout
- [docs/PACKAGING.md](docs/PACKAGING.md) — Cross-platform build & release packaging (Linux, macOS, Windows)
- [docs/backends.md](docs/backends.md) — Backend capability matrix
- [docs/reference/http-api.md](docs/reference/http-api.md) — HTTP/SSE endpoints (`/v1/chat/completions`, `/v1/creative/*`, `/v1/vision/*`, `/v1/telemetry`, `/v1/decide`)
