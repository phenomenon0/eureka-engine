# Eureka Engine Documentation

## Core Docs
- [ARCHITECTURE.md](ARCHITECTURE.md) — Repository layout, LLM host modularization, 3-backend Creative HAL, and build invariants.
- [PACKAGING.md](PACKAGING.md) — Scratch-only build & release packaging for Linux (CUDA/Vulkan/CPU), macOS (Metal), and Windows (CUDA/Vulkan/CPU).
- [backends.md](backends.md) — Platform & backend capability overview.

## Guides
- [guides/run-on-cuda.md](guides/run-on-cuda.md) — Running on Linux/Windows NVIDIA GPUs.
- [guides/load-gguf-directly.md](guides/load-gguf-directly.md) — Direct GGUF v3 loading & tiny sidecars.
- [guides/structured-output.md](guides/structured-output.md) — GBNF & JSON-schema constrained decoding.
- [guides/decision-cli.md](guides/decision-cli.md) — Local calibrated `decide` heads (CLEF-3 / Kev).
- [guides/build-moe-pack.md](guides/build-moe-pack.md) — MoE model setup.
- [guides/macos-cli-adapter.md](guides/macos-cli-adapter.md) — macOS Metal CLI integration.

## Reference
- [reference/http-api.md](reference/http-api.md) — OpenAI-compatible HTTP/SSE API, `/v1/telemetry`, `/v1/vision/unload`, `/v1/decide`.
- [reference/multimodal-content.md](reference/multimodal-content.md) — Vision & multimodal wire format.
- [reference/decide-configuration.md](reference/decide-configuration.md) — Decision head configuration.
- [reference/dual-mode-residency.md](reference/dual-mode-residency.md) — Chat + Creative VRAM co-residency.
- [reference/hybrid-experts.md](reference/hybrid-experts.md) — Hybrid MoE expert placement.
- [reference/module-contract.md](reference/module-contract.md) — Engine binary & supervisor contract.
- [reference/clean-machine-requirements.md](reference/clean-machine-requirements.md) — Runtime dependencies on clean machines.
