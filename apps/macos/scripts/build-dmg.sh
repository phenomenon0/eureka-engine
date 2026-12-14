#!/usr/bin/env bash
# Package native Apple Silicon Eureka.app + drag-to-Applications .dmg in scratch OUT.
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
REPO=$(cd -- "$ROOT/../.." && pwd)
OUT=${OUT:-/tmp/eureka-macos-dist}
VERSION="0.6.0-beta"
ENGINE_DIR=""
EUREKA_BIN=""

while [ $# -gt 0 ]; do
  case "$1" in
    --out)        OUT="$2"; shift 2 ;;
    --version)    VERSION="$2"; shift 2 ;;
    --engine-dir) ENGINE_DIR="$2"; shift 2 ;;
    --eureka)     EUREKA_BIN="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--out DIR] [--version VER] [--engine-dir DIR] [--eureka BIN]"
      exit 0 ;;
    *) echo "build-dmg.sh: unknown option: $1" >&2; exit 2 ;;
  esac
done

VER_CLEAN="${VERSION#v}"
BUNDLE_VER="${VER_CLEAN%%-*}"
DMG_STAGE="$OUT/dmg-stage"
APP="$DMG_STAGE/Eureka.app"

mkdir -p "$OUT"
if [ -z "$EUREKA_BIN" ]; then
  CARGO_TARGET_DIR="$OUT/cargo-target" cargo build --release --manifest-path "$REPO/cli/eureka/Cargo.toml"
  EUREKA_BIN="$OUT/cargo-target/release/eureka"
fi
swift build -c release --package-path "$ROOT" --scratch-path "$OUT/swift-build"

rm -rf "$DMG_STAGE"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$ROOT/Resources/Info.plist" "$APP/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString ${VER_CLEAN}" "$APP/Contents/Info.plist" 2>/dev/null || true
/usr/libexec/PlistBuddy -c "Set :CFBundleVersion ${BUNDLE_VER}" "$APP/Contents/Info.plist" 2>/dev/null || true

cp "$OUT/swift-build/release/EurekaMenuBar" "$APP/Contents/MacOS/EurekaMenuBar"
cp "$EUREKA_BIN" "$APP/Contents/MacOS/eureka"

if [ -n "$ENGINE_DIR" ] && [ -d "$ENGINE_DIR" ]; then
  for bin in sys1mac llb-serve gguf2pack llb-tok eureka-repack eureka-creative-serve ec_creative.metallib llb_gemma4_metal.metallib llb_inkling_metal.metallib libcowrie_core.dylib; do
    if [ -f "$ENGINE_DIR/$bin" ]; then
      cp -f "$ENGINE_DIR/$bin" "$APP/Contents/MacOS/$bin"
    fi
  done
fi

strip -x "$APP/Contents/MacOS/EurekaMenuBar" "$APP/Contents/MacOS/eureka" 2>/dev/null || true
codesign --force --deep -s - "$APP" 2>/dev/null || true

# Add drag-to-Applications shortcut and Quick Start note inside DMG
ln -s /Applications "$DMG_STAGE/Applications"
cat > "$DMG_STAGE/Quick-Start.txt" <<EOF
Eureka Engine ${VER_CLEAN} for macOS (Apple Silicon)
==================================================

1. Drag Eureka.app into the Applications folder.
2. First launch (if macOS asks): Right-click Eureka.app -> Open -> Open.
3. Optional Terminal quick starter test (~600 MB small test pack):
     /Applications/Eureka.app/Contents/MacOS/eureka quickstart
     /Applications/Eureka.app/Contents/MacOS/eureka serve

More downloads & guide: https://omenworks.dev/downloads
EOF

DMG_OUT="$OUT/Eureka-Engine-${VER_CLEAN}-macos-arm64.dmg"
rm -f "$DMG_OUT"
hdiutil create -volname "Eureka Engine ${VER_CLEAN}" -srcfolder "$DMG_STAGE" -ov -format UDZO "$DMG_OUT"
cp -f "$DMG_OUT" "$OUT/Eureka-arm64.dmg"
ls -lh "$DMG_OUT"
