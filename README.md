![Eureka Engine](docs/img/header.svg)

<p align="center">
  <img src="https://img.shields.io/badge/Linux%20%7C%20Windows%20%7C%20macOS%20%7C%20iOS%20%7C%20Android%20%7C%20Web-supported-success?style=flat&colorA=2d2d2d&colorB=4a4a4a" alt="Platforms" />
  <img src="https://img.shields.io/badge/CUDA-76B900?style=flat&logo=nvidia&logoColor=white" alt="CUDA" />
  <img src="https://img.shields.io/badge/Metal-000000?style=flat&logo=apple&logoColor=white" alt="Metal" />
  <img src="https://img.shields.io/badge/Vulkan-AC162C?style=flat&logo=vulkan&logoColor=white" alt="Vulkan" />
  <img src="https://img.shields.io/badge/Zero%20Python%20%7C%20Zero%20cuBLAS%20%7C%20Zero%20ggml-orange?style=flat" alt="Native" />
</p>

<p align="center">
  <em>Your models, your device, no cloud. One unified native AI runtime for LLM chat, resident vision, local decisions, speech, and GPU image/video/3D/music generation.</em>
</p>

<p align="center">
  <a href="https://phenomenon0.github.io/eureka-engine/"><strong>Try Eureka Engine Live in Your Browser (WebGPU Studio, GGUF Inspector &amp; Local Bridge) →</strong></a>
</p>

---

## Architecture at a Glance

Eureka Engine unifies two zero-Python native stacks behind a single OpenAI-compatible HTTP/SSE surface (`tools/sys1dual/serve.c`, shared across Linux, macOS Metal, and Windows):

1. **LLM + Multimodal Runtime (`engine_qwen35_gpu.bend`, `host/`, `vision/`, `backends/`, `tools/sys1dual/`):**
   - Bend-compiled Qwen3.5 dense & MoE + native Inkling 2 Mini (`host/llb_inkling*.{h,cuh}`), direct GGUF v3 streaming, zero-update CUDA graphs, FP16/Q8_0 KV cache + Split-K FlashDecoding, `LLB_SPEC_AUTO` + `LLB_DRAFT_GGUF` speculative decoding, Cowrie v1.2 SHA-NI Merkle StatePages, writable per-user NVRTC cache, and a resident `cudavis-cli --daemon` vision tower.
   - Tolerance-gated **Fast** tier on by default (`mode: "fast"`), with a bit-exact regression oracle always available via `--exact` / `LLB_EXACT=1` / `mode: "exact"`.
2. **Eureka Creative Engine (`creative/`, 3-Backend HAL: CUDA · Metal · Vulkan):**
   - Single-binary `eureka-creative-serve` powering 7 native pipelines: **FLUX.2** (klein/base/HiRes), **Z-Image-Turbo 6.15B**, **Wan 2.2** video, **LTX-2.3 22B** joint A/V, **TRELLIS.2 4B** 512³ O-Voxel PBR 3D, **IDOL** 1M 3D Gaussian Splatting, and **ACE-Step 1.5-XL** 8-stem music — with native PTX W8A8/Q8_G64/BF16 TensorCore GEMMs, SageAttn-I8, CUDA Graphs, clean-Euler MagCache, and Cowrie v2 prompt caching.

---

## Certified RTX 3090 Performance (v2)

| Workload | Speed / Latency | Quality / Notes |
|---|---:|---|
| **Qwen3.5-4B Q4_K_M** (prose / code / `code_edit`) | `195` / `211` / **`530 tok/s`** | `--exact`: 128/128 bit-exact |
| **Qwen3.5-4B 8K / 14K Long-Ctx Decode** | **`169–177`** / **`148 tok/s`** | `1.46 s` 8K prefill (`83 ms` Turn-2 prefix hit) |
| **Qwen3.5-9B Q4_K_M** (prose / 0.8B draft / `code_edit`) | `120` / `142` / **`285 tok/s`** | `106 tok/s` @ 8K, `98 tok/s` @ 14K |
| **Resident CUDA Vision (`cudavis-cli --daemon`)** | **`28.6–188 ms`** (512²–1024²) | 100% SHA-256 bit-exact; `sm_75` FA2 fallback |
| **Joint Vision + LLM E2E (`1024²` + 48 tok)** | **`692 ms`** (4B) / **`1.10 s`** (9B) | `16 ms` mid-stream SSE cancel drain |
| **FLUX.2-klein-4B (`1024²`, `s=4` / `s=8`)** | **`1.63 s`** / **`2.05 s`** | PSNR `33.5` / `28.2 dB`, SSIM `0.983` / `0.952` |
| **Z-Image-Turbo 6.15B (`1024²`, `s=8`)** | **`4.27 s`** (`17.1 s` 4-img batch) | PSNR `26.8 dB`, SSIM `0.928`, 240 ms NHWC VAE |
| **ACE-Step 1.5 Turbo (`10 s` 48 kHz music)** | **`493–635 ms`** | ~20× realtime |

---

## Backends

| Backend | Platform | Guide |
|---|---|---|
| **CUDA** | Linux & Windows (NVIDIA `sm_75`–`sm_120`) | [backends/cuda](backends/cuda/README.md) · [backends/windows](backends/windows/BUILD.md) |
| **Metal** | macOS Apple Silicon (Metal 3.1 + unified memory) | [backends/metal](backends/metal/README.md) |
| **Vulkan** | Linux & Windows (AMD / Intel / NVIDIA SPIR-V) | [backends/vulkan](backends/vulkan/README.md) |
| **iOS & Android** | Mobile native engines | [backends/ios](backends/ios/README.md) · [backends/android](backends/android/README.md) |
| **WebGPU** | Zero-install browser studio (`web/`) | [Live WebGPU Studio](https://phenomenon0.github.io/eureka-engine/) |

---

## Quick Start (Scratch-Only Builds)

All builds write to scratch (`OUT=/tmp/eureka-engine-build` by default) and never dirty the source tree:

```sh
# Hygiene + ASan/UBSan host regression suite
make verify

# Build CUDA LLM engine, Vulkan LLM engine, and Creative Studio
make build-gpu
make build-vulkan
make build-creative-cuda
make build-creative-vulkan

# Build and package a self-contained Linux release bundle (CUDA + Vulkan + CPU + SHA256SUMS)
make package-linux
```

Windows (`PowerShell`) and macOS (`Metal`) build & packaging instructions live in [docs/PACKAGING.md](docs/PACKAGING.md).

---

## Documentation

- [docs/README.md](docs/README.md) — Documentation map
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Engine, host, HAL, and server layout
- [docs/PACKAGING.md](docs/PACKAGING.md) — Cross-platform build & release packaging (Linux, macOS, Windows)
- [docs/backends.md](docs/backends.md) — Backend capability matrix
- [docs/reference/http-api.md](docs/reference/http-api.md) — HTTP/SSE endpoints (`/v1/chat/completions`, `/v1/telemetry`, `/v1/decide`, `/v1/vision/unload`, Creative API)
