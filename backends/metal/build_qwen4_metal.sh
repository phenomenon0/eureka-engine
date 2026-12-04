#!/usr/bin/env bash
# backends/metal/build_qwen4_metal.sh — Build Native Apple M5 Pro Metal 4 + MPP Qwen4-35B-A3B Engine
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/build_metal}"
mkdir -p "$OUT_DIR"

export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
export TOOLCHAINS="${TOOLCHAINS:-com.apple.dt.toolchain.Metal.32023.922.4}"

echo "[1/2] Compiling Metal 4.0 + MPP Neural Accelerator kernels..."
xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.4 -O3 \
  -c "$ROOT/host/llb_qwen4_metal.metal" -o "$OUT_DIR/llb_qwen4_metal.air"
xcrun -sdk macosx metallib "$OUT_DIR/llb_qwen4_metal.air" -o "$OUT_DIR/llb_qwen4_metal.metallib"

echo "[2/2] Compiling Objective-C++ runtime & CLI (eureka-qwen4-metal)..."
clang++ -O3 -std=c++20 -mcpu=native -fobjc-arc -DEUREKA_QWEN4_METAL_STANDALONE \
  -I"$ROOT/host" -I"$ROOT/tools" \
  "$ROOT/host/llb_qwen4_metal.mm" \
  -framework Metal -framework Foundation -lpthread -lm \
  -o "$OUT_DIR/eureka-qwen4-metal"

echo "Built:"
ls -lh "$OUT_DIR/llb_qwen4_metal.metallib" "$OUT_DIR/eureka-qwen4-metal"
