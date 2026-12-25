# Eureka Engine Documentation

Live documentation & receipts: [omenworks.dev/eureka-engine](https://omenworks.dev/eureka-engine/) (canonical) · [phenomenon0.github.io/eureka-engine](https://phenomenon0.github.io/eureka-engine/) (GitHub Pages mirror).

## Core Docs
- [ARCHITECTURE.md](ARCHITECTURE.md) — Repository layout, LLM host modularization, 4-backend Creative HAL, single-owner Creative/Vision GPU arbitration, and build invariants.
- [PACKAGING.md](PACKAGING.md) — Scratch-only build & release packaging for Linux (CUDA/Vulkan/CPU), macOS (Metal), and Windows (CUDA/Vulkan/CPU).
- [backends.md](backends.md) — Cross-platform & backend capability matrix (Linux, Windows, macOS, iOS, Android, WebGPU) and honest parity limits.
- [MINSKY_REGISTER_RUNTIME.md](MINSKY_REGISTER_RUNTIME.md) — Minsky paged-SWA-CoW register runtime design.
- [inkling_peak_explainer.md](inkling_peak_explainer.md) — Inkling 2 Mini `.eukc` EUQ-v2 iMix + Minsky register architecture explainer.

## Guides
- [guides/run-on-cuda.md](guides/run-on-cuda.md) — Running LLMs (Qwen3.5, Qwen4, Gemma-4 MoE, Inkling `.strata`/`.eukc`), Creative Studio, and real HF CUDA Vision on NVIDIA GPUs.
- [guides/load-gguf-directly.md](guides/load-gguf-directly.md) — Direct GGUF v3 loading & tiny sidecars.
- [guides/structured-output.md](guides/structured-output.md) — GBNF & JSON-schema constrained decoding.
- [guides/decision-cli.md](guides/decision-cli.md) — Local calibrated `decide` heads (CLEF-3 / Kev).
- [guides/build-moe-pack.md](guides/build-moe-pack.md) — MoE model setup.
- [guides/macos-cli-adapter.md](guides/macos-cli-adapter.md) — macOS Metal CLI integration.

## Reference
- [reference/http-api.md](reference/http-api.md) — OpenAI-compatible `llb-serve` API (`--engine-timeout`, `/v1/chat/completions`, `/v1/decide`) plus `eureka-creative-serve` Creative Studio & real HF CUDA Vision routes (`/v1/videos/generations`, `/v1/images/generations`, `/v1/audio/music`, `/v1/vision/*`, `/v1/vision/unload`).
- [reference/multimodal-content.md](reference/multimodal-content.md) — Vision & multimodal wire format.
- [reference/decide-configuration.md](reference/decide-configuration.md) — Decision head configuration.
- [reference/dual-mode-residency.md](reference/dual-mode-residency.md) — Chat + Creative VRAM co-residency.
- [reference/hybrid-experts.md](reference/hybrid-experts.md) — Hybrid MoE expert placement.
- [reference/module-contract.md](reference/module-contract.md) — Engine binary & supervisor contract.
- [reference/clean-machine-requirements.md](reference/clean-machine-requirements.md) — Runtime dependencies on clean machines.

## Receipts
- [../receipts/CAMPAIGN_CHRONICLE.md](../receipts/CAMPAIGN_CHRONICLE.md) — Verified RTX 3090 campaign receipts and Verdict Gates v2 keep/drop ledger.
- [../receipts/vision-vs-pytorch/eureka_sam_all4.txt](../receipts/vision-vs-pytorch/eureka_sam_all4.txt) — Real HF CUDA Vision (`SAM-ViT`, `SlimSAM`, `YOLOS`, `Depth-Anything-V2`) vs PyTorch 2.11 receipts.
- [../receipts/inkling-peak/peak_imix_results.json](../receipts/inkling-peak/peak_imix_results.json) — Inkling 2 Mini `.eukc` EUQ-v2 iMix benchmark receipts.
