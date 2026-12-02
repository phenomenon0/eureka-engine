![Eureka Engine](docs/img/header.svg)

<p align="center">
  <img src="https://img.shields.io/badge/Windows%20%7C%20Linux%20%7C%20macOS%20%7C%20iOS%20%7C%20Android%20%7C%20Web-supported-success?style=flat&colorA=2d2d2d&colorB=4a4a4a" alt="Platforms" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/CUDA-76B900?style=flat&logo=nvidia&logoColor=white" alt="CUDA" />
  <img src="https://img.shields.io/badge/Metal-000000?style=flat&logo=apple&logoColor=white" alt="Metal" />
  <img src="https://img.shields.io/badge/Vulkan-AC162C?style=flat&logo=vulkan&logoColor=white" alt="Vulkan" />
  <img src="https://img.shields.io/badge/Android-3DDC84?style=flat&logo=android&logoColor=white" alt="Android" />
  <img src="https://img.shields.io/badge/WebGPU-8A2BE2?style=flat&logo=googlechrome&logoColor=white" alt="WebGPU" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/API-OpenAI--compatible-412991?style=flat&logo=openai&logoColor=white" alt="OpenAI-compatible API" />
  <img src="https://img.shields.io/badge/Models-GGUF-blue?style=flat" alt="GGUF" />
  <img src="https://img.shields.io/badge/Written%20in-Bend%20%2B%20C11-orange?style=flat" alt="Written in Bend + C11" />
</p>

<p align="center">
  <em>Your models, your device, no cloud. One unified local AI engine for LLM chat, vision, speech, transcription, and native GPU image/video/3D/music generation.</em>
</p>

<p align="center">
  <a href="https://phenomenon0.github.io/eureka-engine/"><strong>Try Eureka Engine Live in Your Browser (WebGPU + GGUF Inspector + Local Bridge) →</strong></a>
</p>

<br>

## Try It on the Web (Zero Install)

Open **[phenomenon0.github.io/eureka-engine](https://phenomenon0.github.io/eureka-engine/)** in any WebGPU browser (Chrome, Edge, Safari 26+) to:

- **Run Qwen3.5 GGUF models directly on your local GPU** over HTTP byte-ranges (1-click 0.8B / 2B / 4B / OmenWorks 4B Q8_0) or drag-and-drop any local `.gguf` file with 0 B uploaded and OPFS local caching.
- **Inspect any GGUF header & VRAM footprint** across 2K–128K contexts (works in every browser, even without WebGPU).
- **Bridge to a local native daemon** (`CUDA` / `Metal` / `Vulkan`) for full-speed `/v1/chat/completions` and Creative Studio `/v1/images/generations`.

## Backends

<div align="center">

| Backend | Runs on | Measured speed | Guide |
| :---: | :---: | :---: | :---: |
| **CUDA** | NVIDIA, Linux and Windows | `144 tok/s` 35B-A3B · `94 tok/s` 9B · `38.8 tok/s` 27B | [cuda](backends/cuda/README.md), [windows](backends/windows/BUILD.md) |
| **Metal** | macOS | `70.2 tok/s` 9B | [metal](backends/metal/README.md) |
| **Vulkan** | AMD / Intel / NVIDIA SPIR-V | LLM + Creative T1–T5 HAL | [vulkan](backends/vulkan/README.md), [architecture](docs/ARCHITECTURE.md) |
| **iOS** | iPhone | `20.6 tok/s` 4B | [ios](backends/ios/README.md) |
| **Android** | Android phones | `3.2 s` per reply, 4B | [android](backends/android/README.md) |
| **WebGPU** | WebGPU browsers (live web app) | `169 tok/s` 0.8B · `35.8 tok/s` 9B | [webgpu](backends/webgpu/README.md), [live web](https://phenomenon0.github.io/eureka-engine/) |

</div>

All five backends pass all five verbs on a real HTTP route (2026-10-21).
Devices, conditions, and gaps: [docs/backends.md](docs/backends.md).

Windows (2026-11-16): the CUDA engine runs natively on an RTX 3090. Chat speeds
are 94 tok/s on the 9B, 38 tok/s on the 27B Q4_K_M, and 144 tok/s on the
35B-A3B MoE Q4_K_S, with the first token in about 60 ms. The CPU build is the
fallback. Build and status: [backends/windows](backends/windows/BUILD.md),
[WINDOWS-TEST-STATUS.md](WINDOWS-TEST-STATUS.md).

Next: a hybrid placement for MoE experts. The most-used experts stay in VRAM,
and the CPU computes the rest. This would run a 35B-A3B on 6 to 16 GB cards:
[design](docs/reference/hybrid-experts.md).

## What it does

<p align="center">
  <img src="docs/img/fig-five-verbs.svg" width="900" alt="Five panels, one per verb. chat: POST /v1/chat/completions, What is the capital of France? in, Paris. out. decide: POST /v1/decide, three choices (refund, escalate, ignore), refund out. see: an image in chat, a box labeled cup out. hear: POST /v1/audio/transcriptions, audio in, turn on the lights out. speak: POST /v1/audio/speech, hello in, speech audio out." />
</p>

<p align="center"><em>What each verb takes in and gives back, and the model behind it.</em></p>

<div align="center">

| Verb | What you get | Model |
| :---: | :--- | :--- |
| **chat** | Text generation, streaming, tool calls, JSON output | Qwen3.5 family, on the Bend engine |
| **decide** | A labeled choice with probabilities | Decision head on the same model |
| **see** | Object detection on an image | D-FINE-N |
| **hear** | Speech to text | Whisper |
| **speak** | Text to speech | Kokoro-82M |
| **create** | Native GPU image, video, 3D PBR, 3DGS, and 8-stem music | Z-Image-Turbo 6.15B, FLUX.2, Wan 2.2, LTX-2.3 22B, TRELLIS.2 4B, ACE-Step 1.5-XL, IDOL 1M 3DGS |

</div>

## Unified Creative Stack (3-Backend HAL: CUDA · Metal · Vulkan)

Eureka includes a zero-Python, single-binary creative engine (`creative/eureka-creative-serve`) sharing the same local HTTP surface and VRAM lease broker:

- **Images:** Z-Image-Turbo 6.15B (8-step with on-manifold RF-SDE batch diversity + dynamic shift) and FLUX.2 Dev/HiRes (`1.99 s` 1024² via Q8_G64 DiT + SageAttn-I8).
- **Video & Audio-Video:** Wan 2.2 (BT.709 / RES / Hero-I2V / Lightning) and LTX-2.3 22B Joint Audio+Video.
- **3D & Music:** TRELLIS.2 4B 512³ O-Voxel Multi-Material PBR, IDOL 1M 3D Gaussian Splatting (`.ply`), and ACE-Step 1.5-XL 4B 8-stem music mastering.

## Results

<div align="center">

| Metric | Score |
| :---: | :---: |
| **Decode speed vs llama.cpp (↑)**, 27B Q4_K_M | `1.011x` |
| **Prefill speed vs llama.cpp (↑)**, 3,011-token prompt | `0.953x` |
| **Speculative decoding (↑)**, same tokens as greedy | `65.4 tok/s` |
| **Cold load from GGUF (↓)**, 27B | `17.9 s` |
| **Same `decide` answer on CUDA, Metal, WebGPU (↑)** | `30 / 30` |

</div>

## Install

Linux (x86-64, NVIDIA):

```sh
curl -fsSL https://github.com/phenomenon0/eureka-engine/releases/latest/download/install.sh | sh
```

The installer detects your platform, checks the download's sha256 before it
unpacks anything, and installs `llb` to `~/.local/bin`. To see what it would
do without installing, end the command with `sh -s -- --dry-run` instead of
`sh`.

## Quick start from source

### Step 1: Build the engine

```sh
LLB_BEND=BEND_CHECKOUT LLB_OUT=$PWD/build ./build.sh
```

`BEND_CHECKOUT` is the [pinned Bend compiler](docs/guides/run-on-cuda.md#pinned-compiler).
On a Mac, add `LLB_BACKEND=metal`.

### Step 2: Package it

```sh
tools/unify/bundle.sh 0.2.0 build && cd release/llb-linux-x86_64-cuda-0.2.0
```

### Step 3: Run a model

```sh
LLB_MODELS=MODELS_DIR ./llb run 27b "The capital of France is" -n 16
```

`MODELS_DIR` holds `Qwen3.8-27B-Q4_K_M.gguf`.

### Step 4: Call the API

```sh
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 32}'
```

Start the server with the [server quickstart](tools/sys1dual/README.md).

## Directory structure

```text
eureka-engine/
├── engine_qwen35_gpu.bend   # The LLM engine, in Bend
├── kernels/                 # Bend kernels
├── host/                    # Modular C11 host: GGUF reader, sampler, grammar, tool calls, Cowrie
├── creative/                # Unified 3-backend Creative stack (CUDA PTX / Metal / Vulkan SPIR-V)
├── backends/                # CUDA, Metal, Vulkan, iOS, Android, WebGPU, Windows, Linux
├── web/                     # Hosted WebGPU Studio, GGUF Inspector & Local Native Bridge
├── tools/                   # Build, server (sys1dual/), CLI (llb/), gates
├── vision/                  # Vision encoder
├── release/                 # Release templates
├── docs/                    # Architecture, guides, reference, records
└── reports/, receipts/      # Measurements and raw logs
```

## Documentation

<div align="center">

| Page | Description |
| :---: | :--- |
| [Backends](docs/backends.md) | Status, devices, and gaps for each backend |
| [Run on CUDA](docs/guides/run-on-cuda.md) | Full build and run guide |
| [HTTP API](docs/reference/http-api.md) | Endpoints, fields, streaming, errors |
| [Multimodal content](docs/reference/multimodal-content.md) | Images, audio, and video in requests |
| [Structured output](docs/guides/structured-output.md) | JSON schema, grammars, tool calls |
| [Build on Windows](backends/windows/BUILD.md) | CPU and CUDA engines on Windows |
| [Hybrid experts](docs/reference/hybrid-experts.md) | Design: MoE experts split between VRAM and the CPU |
| [All docs](docs/README.md) | Full index |

</div>

## License

Apache 2.0. See [LICENSE](LICENSE).

<sub>Figures drawn in the iso-glow style (MIT). Sources: <a href="docs/img/src/">docs/img/src/</a>.</sub>
