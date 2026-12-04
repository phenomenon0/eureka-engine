#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer

echo "[1/3] Compiling Metal 4.0 shader (offline: xcrun metal -std=metal4.0 -O3)..."
xcrun metal -std=metal4.0 -O3 -c "$DIR/probe_m5.metal" -o "$DIR/probe_m5.air"

echo "[2/3] Linking metallib..."
xcrun metallib "$DIR/probe_m5.air" -o "$DIR/probe_m5.metallib"

echo "[3/3] Compiling Objective-C++ host harness..."
xcrun clang++ -O3 -std=c++20 -fobjc-arc \
    -framework Metal -framework Foundation \
    "$DIR/probe_m5.mm" -o "$DIR/probe_m5"

echo "Build complete: $DIR/probe_m5"
