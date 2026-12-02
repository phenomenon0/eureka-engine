# Cross-Platform Build & Release Packaging

All builds are **scratch-only** — outputs go to `/tmp` (or `OUT=...`), never inside the git worktree.

## Bundle Contract

Every platform desktop bundle produces clean per-provider directories (zero `llama.cpp` binaries, zero machine-specific `*.gpu` NVRTC blobs — NVRTC caches compile lazily to the user's writable cache directory):

```text
<bundle>/
├── cuda/        # llb-serve, engine_gpu, gguf2pack, llb-tok, cudavis-cli, eureka-creative-serve, libnvrtc*
├── vulkan/      # llb-serve, engine_vulkan, gguf2pack, llb-tok, eureka-creative-serve
├── cpu/         # llb-serve, engine_cpu, gguf2pack, llb-tok
├── metal/       # (macOS) llb-serve, sys1mac, gguf2pack, llb-tok, eureka-creative-serve, ec_creative.metallib
├── MANIFEST.json
└── SHA256SUMS
```

## 1. Linux (x86_64 / arm64 — CUDA + Vulkan + CPU)

```sh
# Build & verify everything into /tmp/eureka-engine-dist and create versioned .tar.gz + SHA256SUMS
make package-linux OUT=/tmp/eureka-engine-dist

# Or run the packager directly:
OUT=/tmp/eureka-engine-dist bash release/package.sh --version v2.0.0
```

- **Writable NVRTC cache:** `engine_gpu` resolves `$BEND_GPU_CACHE_DIR` → `$XDG_CACHE_HOME/eureka/nvrtc` → `$HOME/.cache/eureka/nvrtc` → `/tmp/eureka-nvrtc-cache`, keyed by source hash + `sm_XY`. Safe on read-only `/usr/lib/Eureka` installs.
- **Multiarch deps:** `backends/linux/build.sh` resolves OpenBLAS and NVRTC libraries across both Fedora (`/usr/lib64`) and Debian/Ubuntu (`/usr/lib/x86_64-linux-gnu`).
- **Desktop app wiring:** Point `bend-app` at the staged bundle with `EUREKA_LINUX_ENGINE=/tmp/eureka-engine-dist/bundle` or runtime override `EUREKA_ENGINE_DIR=/tmp/eureka-engine-dist/bundle`.

## 2. macOS (Apple Silicon — Metal)

```sh
# Build Metal LLM engine, unified serve.c, and Metal Creative Studio into scratch:
make package-macos OUT=/tmp/eureka-engine-dist
```

- `backends/metal/build.sh` emits `sys1mac`, `backends/metal/server/src/serve.c` wraps unified `tools/sys1dual/serve.c`, and `EC_BACKEND=metal bash creative/build.sh` compiles `eureka-creative-serve` + `ec_creative.metallib`.
- `bend-app`'s `desktop/engine/metal/build.sh` consumes this repo directly via `EUREKA_ENGINE_SRC=../eureka-engine`.

## 3. Windows (x86_64 — CUDA + Vulkan + CPU)

```powershell
# Build LLM (CUDA + Vulkan + CPU) and Creative Studio (Vulkan):
powershell -ExecutionPolicy Bypass -File backends\windows\build.ps1

# Build multi-arch CUDA Vision tower (cudavis-cli.exe with Win32 --daemon support):
powershell -ExecutionPolicy Bypass -File backends\windows\build-vision.ps1 -Arch multi
```

- **Writable NVRTC cache:** `backends/windows/wincuda.ps1` resolves `%BEND_GPU_CACHE_DIR%` → `%LOCALAPPDATA%\Eureka\nvrtc` → `%TEMP%\eureka-nvrtc-cache` (safe under read-only `Program Files`).
- **Desktop app wiring:** Set `EUREKA_WINDOWS_ENGINE` to the staged `cuda/` + `vulkan/` + `cpu/` directory before running `bend-app/desktop/engine/build.sh`.

## 4. Verification Before Tagging / Pushing

```sh
make verify               # GPL-TTS gate + format-table parity + CUDA-neutral check + clang ASan/UBSan host tests
make build-vulkan         # Verify Vulkan LLM engine compiles cleanly
make build-creative-vulkan # Verify Creative HAL (Vulkan) compiles cleanly
make build-creative-cuda  # Verify Creative CUDA (all 7 engines + ec-bench) compiles cleanly
```
