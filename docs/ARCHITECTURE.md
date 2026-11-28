# Eureka Engine Architecture

Eureka Engine unifies two native local-AI stacks in one repository with zero Python runtime dependency, zero cuBLAS, and zero ggml:

1. **LLM + Multimodal Runtime** (`engine_qwen35_gpu.bend`, `host/`, `backends/`, `tools/`, `vision/`)
2. **Eureka Creative Engine** (`creative/` — 7 native generative pipelines across image, video, audio, and 3D)

All builds are **scratch-only** (artifacts go to `/tmp` or `LLB_OUT`/`OUT`, never inside source worktrees).

---

## 1. Repository Layout

```text
eureka-engine/
├── engine_qwen35_gpu.bend          # Primary Qwen3.5 Bend GPU graph (dense + MoE)
├── kernels/                        # Bend compute kernels
├── host/                           # C/CUDA LLM runtime host (modularized domain headers)
│   ├── llb_host.c                  # Top-level orchestrator, format dispatch, pass/gen_run loop
│   ├── llb_backend.h               # Backend abstraction interface
│   ├── llb_backend_cuda.h          # CUDA driver API & graph capture helpers
│   ├── llb_formats.h               # Generated quant format registry (via tools/formats.py)
│   ├── llb_gguf.c                  # Direct GGUF v3 parser + tensor loader
│   ├── llb_pf.h / llb_pf.cuh       # Fast prefill + GPU-native exact sampler kernels
│   ├── llb_moe_impl.h              # MoE expert loader, residency, and dispatch
│   ├── llb_kv_impl.h               # Split-K attention, FP16/Q8 KV cache, FlashDecoding, YaRN
│   ├── llb_banks_impl.h            # Cross-request prefix cache and multi-bank state
│   ├── llb_spec_impl.h             # Speculative decoding (LLB_SPEC, MTP drafter, N-gram auto)
│   ├── llb_vision_impl.h           # Multimodal vision embedding splice & M-RoPE
│   ├── llb_batch_impl.h            # Native lockstep & continuous batching
│   ├── llb_sampler_impl.h          # Sampling pipeline (top-k/p/min-p/temperature/penalties)
│   ├── llb_grammar_impl.h          # GBNF + JSON-schema constrained decoding
│   ├── llb_toolcall_impl.h         # Structured tool-call parser
│   ├── llb_json_impl.h             # Zero-dependency JSON reader/writer
│   └── llb_inkling*.{h,cuh}        # Native Inkling 2 Mini runtime (CUDA + CPU)
├── backends/
│   ├── linux/                      # Linux desktop bundle builder (build.sh, linuxcuda.py)
│   ├── vulkan/                     # Cross-vendor Vulkan 1.2+ LLM engine (engine_vulkan)
│   │   ├── llb_vulkan_gemv.{c,h}   # Vulkan GEMV + T1–T5 turbo dispatch
│   │   ├── shaders/                # Hand-written GLSL 4.60 compute shaders
│   │   ├── generated/              # Generated SPIR-V C headers (via compile_spv.py)
│   │   └── compile_spv.py          # libshaderc GLSL -> SPIR-V header generator
│   ├── metal/                      # Apple Silicon Metal engine + native HTTP server
│   ├── windows/                    # Native Windows CUDA/CPU engine & compat shims
│   ├── ios/, android/, webgpu/     # Mobile and browser backends
├── vision/                         # Native Qwen3.5 vision encoder (vpre, vmm, vitc, cudavis-cli)
├── tools/
│   ├── build_gpu.sh                # Bend compiler patch stack + C emitter
│   ├── remap_cc.sh                 # Host C compiler + CUDA/NVRTC link driver
│   ├── formats.py / formats.tsv    # Single source of truth for quant format IDs
│   ├── step2a_neutral_check.sh     # Header-neutrality check (llb_host.c with no CUDA headers)
│   ├── sys1dual/                   # Request driver (dual.c) and OpenAI HTTP server (serve.c)
│   └── clef3/, glue/, metrics/     # Decision heads, multimodal glue, Prometheus metrics
├── creative/                       # Unified 3-backend Creative Studio runtime (v18)
│   ├── build.sh                    # Parallel build driver (EC_BACKEND=cuda|vulkan|metal)
│   ├── ec_hal.h                    # Portable GPU HAL (CUDA PTX, Metal 3, Vulkan SPIR-V)
│   ├── ec_ops.{h,cu}               # Shared TensorCore/FP32/CFG-Zero*/RES-Multistep/FA2 ops
│   ├── ec_studio.cu                # Unified studio orchestrator (multi-engine VRAM broker)
│   ├── ec_studio_util.h            # Extracted studio utilities, JSON, paths, VRAM/checkpoint helpers
│   ├── ec_serve.c                  # Async HTTP/SSE API server
│   ├── ec_flux2.*, ec_acestep.*, ec_trellis2.*, ec_wan22.*  # Portable multi-backend engines
│   ├── ec_zimage.*, ec_ltx2.*, ec_idol.*                    # CUDA-native frontier engines
│   └── backends/
│       ├── ec_backend_vulkan.c     # Vulkan 1.2/1.3 compute backend
│       ├── ec_backend_metal.mm     # Apple Metal backend + ec_creative.metal
│       ├── ec_ops_common.h         # Portable CPU/unified-memory auxiliary operators
│       ├── ec_model_kernels_portable.h # Portable barrier/warp-shuffle kernel dispatch
│       ├── ec_frontier_stubs.c     # Non-CUDA link stubs for CUDA-only frontier engines
│       ├── shaders/                # Hand-written GLSL compute shaders
│       └── generated/              # Generated SPIR-V C headers
└── tests/                          # Host HTTP/JSON/slot/batch/cancel & multimodal test suites
```

---

## 2. LLM Host Modularization & Build Invariants

`tools/payload-host.patch` inlines `host/llb_host.c` into the Bend-emitted C translation unit, and `tools/remap_cc.sh` passes `-I"$R/host"`. Domain subsystems live in `host/llb_*_impl.h` headers included at column 0 from `host/llb_host.c`:

- **Format-table parity (`tools/formats.py check`):** Format dispatch (`fm == n ? gpu_...`) remains in `host/llb_host.c` so `formats.py` validates every quantized format ID against `tools/formats.tsv`.
- **CUDA-header neutrality (`tools/step2a_neutral_check.sh`):** `host/llb_host.c` and all included `llb_*_impl.h` headers compile cleanly against `tools/step2a_stub.h` with zero CUDA headers.
- **Post-emit anchors (`backends/linux/linuxcuda.py`, `backends/windows/wincuda.ps1`):** Platform post-processors match specific lines in the Bend-emitted C (`gen_ok`, `gen_run`, `gpu_span`, `io_big`, `main`). Keeping those anchor lines in `host/llb_host.c` ensures both Linux and Windows builds stay synchronized.

---

## 3. Creative Engine 3-Backend HAL Contract

`creative/` compiles the same model pipelines across `EC_BACKEND=cuda`, `EC_BACKEND=vulkan`, and `EC_BACKEND=metal`:

- **1D embarrassingly-parallel kernels:** Dispatched via `EC_LAUNCH_1D(...)` (CUDA kernel launch on `nvcc`, OpenMP/GCD parallel grid executor on Vulkan/Metal).
- **Barrier / warp-shuffle / atomic kernels:** Guarded with `#ifdef __CUDACC__` and dispatched via `EC_DISPATCH_PORT(...)`, routing to `ec_port_*` implementations in `creative/backends/ec_model_kernels_portable.h` on non-CUDA backends.
- **Core heavy ops (`ec_ops_*`):** Implemented in PTX TensorCore kernels (`creative/ec_ops.cu`), Metal (`creative/backends/ec_backend_metal.mm`), Vulkan SPIR-V (`creative/backends/ec_backend_vulkan.c`), and shared portable fallbacks (`creative/backends/ec_ops_common.h`).
- **CUDA-only frontier engines (`ec_zimage`, `ec_ltx2`, `ec_idol`):** Built natively when `EC_BACKEND=cuda`; linked cleanly via `creative/backends/ec_frontier_stubs.c` when `EC_BACKEND=vulkan` or `EC_BACKEND=metal`.
- **Generated SPIR-V isolation:** Precompiled SPIR-V arrays are separated under `backends/vulkan/generated/` and `creative/backends/generated/` away from hand-written sources.

---

## 4. Verification Entrypoints

Run all checks and scratch builds via `Makefile` (artifacts default to `/tmp/eureka-engine-build`):

```sh
make check-hygiene          # GPL-TTS check + formats.py check + header-neutral check
make test-host              # ASan/UBSan JSON, Metal/CUDA HTTP server, batch/cancel, Android, WebGPU tests
make build-vulkan           # Native Vulkan LLM engine -> $(OUT)/vulkan
make build-creative-vulkan  # Creative Studio (Vulkan) -> $(OUT)/creative-vulkan
make build-creative-cuda    # Creative Studio (CUDA, all 7 engines) -> $(OUT)/creative-cuda
make build-gpu              # Bend-emitted CUDA LLM engine -> $(OUT)/gpu
make verify                 # Full hygiene + host regression suite
```
