#!/usr/bin/env bash
# Package native Apple Silicon Eureka.app + Eureka.dmg (~2–4 MB total) in scratch OUT.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
REPO=$(cd -- "$ROOT/../.." && pwd)
OUT=${OUT:-/tmp/eureka-macos-dist}
APP="$OUT/Eureka.app"

mkdir -p "$OUT"
CARGO_TARGET_DIR="$OUT/cargo-target" cargo build --release --manifest-path "$REPO/cli/eureka/Cargo.toml"
swift build -c release --package-path "$ROOT" --scratch-path "$OUT/swift-build"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$ROOT/Resources/Info.plist" "$APP/Contents/Info.plist"
cp "$OUT/swift-build/release/EurekaMenuBar" "$APP/Contents/MacOS/EurekaMenuBar"
cp "$OUT/cargo-target/release/eureka" "$APP/Contents/MacOS/eureka"
strip -x "$APP/Contents/MacOS/EurekaMenuBar" "$APP/Contents/MacOS/eureka" 2>/dev/null || true

hdiutil create -volname "Eureka" -srcfolder "$APP" -ov -format UDZO "$OUT/Eureka-arm64.dmg"
ls -lh "$OUT/Eureka-arm64.dmg"
