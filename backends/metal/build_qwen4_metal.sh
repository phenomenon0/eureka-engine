#!/usr/bin/env bash
# backends/metal/build_qwen4_metal.sh — Build Native Apple Silicon Metal 4 + MPP Suite
# Compiles Qwen4-35B-A3B (Phase C: Q6_K_BP3 LM Head + Fused QSA/GDN/HC + MTP K=4..6),
# Inkling 2 Mini Wave 2 (SIMDGroup TC + DSpark Block-8/Tree-8), Gemma-4-26B-A4B, and `.eukc` EUQ!
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/build_metal}"
mkdir -p "$OUT_DIR"

export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"

detect_metal_toolchain() {
  if [ -n "${TOOLCHAINS:-}" ]; then
    return 0
  fi
  if xcrun -sdk macosx metal --version >/dev/null 2>&1; then
    return 0
  fi
  local tc=""
  if command -v xcodebuild >/dev/null 2>&1; then
    tc="$(xcodebuild -showComponent MetalToolchain 2>/dev/null \
      | sed -n 's/^Toolchain Identifier:[[:space:]]*//p' | head -n 1)"
  fi
  if [ -z "$tc" ]; then
    local plist=""
    for plist in \
      /var/run/com.apple.security.cryptexd/mnt/com.apple.MobileAsset.MetalToolchain*/Metal.xctoolchain/ToolchainInfo.plist \
      /Library/Developer/Toolchains/*Metal*.xctoolchain/Info.plist \
      "$DEVELOPER_DIR"/Toolchains/*Metal*.xctoolchain/Info.plist; do
      if [ -f "$plist" ]; then
        tc="$(/usr/libexec/PlistBuddy -c 'Print :Identifier' "$plist" 2>/dev/null \
          || /usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$plist" 2>/dev/null || true)"
        [ -n "$tc" ] && break
      fi
    done
  fi
  if [ -n "$tc" ]; then
    export TOOLCHAINS="$tc"
  fi
  if ! xcrun -sdk macosx metal --version >/dev/null 2>&1; then
    echo "error: Metal compiler not usable (install via: xcodebuild -downloadComponent MetalToolchain)" >&2
    exit 1
  fi
}

detect_metal_toolchain

echo "[1/4] Compiling Qwen4 Metal 4.0 + Phase C (Q6_K_BP3 / Fused QSA-GDN-HC / MTP K=4..6)..."
xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.4 -O3 \
  -c "$ROOT/host/llb_qwen4_metal.metal" -o "$OUT_DIR/llb_qwen4_metal.air"
xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.4 -O3 \
  -c "$ROOT/backends/metal/llb_qwen4_phasec_metal.metal" -o "$OUT_DIR/llb_qwen4_phasec_metal.air"
xcrun -sdk macosx metallib "$OUT_DIR/llb_qwen4_metal.air" "$OUT_DIR/llb_qwen4_phasec_metal.air" \
  -o "$OUT_DIR/llb_qwen4_metal.metallib"

echo "[2/4] Compiling Inkling Wave 2 + Gemma-4-26B-A4B + EUQ Metal 4.0 libraries..."
xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.4 -O3 \
  -c "$ROOT/backends/metal/llb_inkling_metal.metal" -o "$OUT_DIR/llb_inkling_metal.air"
xcrun -sdk macosx metallib "$OUT_DIR/llb_inkling_metal.air" -o "$OUT_DIR/llb_inkling_metal.metallib"
xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.4 -O3 \
  -c "$ROOT/backends/metal/llb_gemma4_metal.metal" -o "$OUT_DIR/llb_gemma4_metal.air"
xcrun -sdk macosx metallib "$OUT_DIR/llb_gemma4_metal.air" -o "$OUT_DIR/llb_gemma4_metal.metallib"
xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.4 -O3 \
  -c "$ROOT/quant/euq_metal.metal" -o "$OUT_DIR/euq_metal.air"
xcrun -sdk macosx metallib "$OUT_DIR/euq_metal.air" -o "$OUT_DIR/euq_metal.metallib"

echo "[3/4] Compiling Objective-C++ runtime & CLI (eureka-qwen4-metal with Phase C + MTP K=4..6)..."
clang++ -O3 -std=c++20 -mcpu=native -fobjc-arc \
  -DEUREKA_QWEN4_METAL_STANDALONE -DEUREKA_QWEN4_PHASE_C=1 -DEUREKA_MTP_MAX_K=6 \
  -I"$ROOT/host" -I"$ROOT/tools" -I"$ROOT/backends/metal" \
  "$ROOT/host/llb_qwen4_metal.mm" \
  -framework Metal -framework Foundation -lpthread -lm \
  -o "$OUT_DIR/eureka-qwen4-metal"

echo "[4/4] Built Metal 4.0 artifacts:"
ls -lh "$OUT_DIR/llb_qwen4_metal.metallib" "$OUT_DIR/llb_inkling_metal.metallib" \
       "$OUT_DIR/llb_gemma4_metal.metallib" "$OUT_DIR/euq_metal.metallib" \
       "$OUT_DIR/eureka-qwen4-metal"
