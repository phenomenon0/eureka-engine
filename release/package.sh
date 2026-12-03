#!/usr/bin/env bash
# release/package.sh — Scratch-only, reproducible Eureka Engine release packager (Linux & macOS).
# Outputs versioned tar.gz + MANIFEST.json + SHA256SUMS into OUT (default /tmp/eureka-engine-dist).
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
OUT=${OUT:-/tmp/eureka-engine-dist}
VERSION=""
SKIP_BUILD=0

while [ $# -gt 0 ]; do
  case "$1" in
    --out)        OUT="$2"; shift 2 ;;
    --version)    VERSION="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--out DIR] [--version TAG] [--skip-build]"
      exit 0 ;;
    *) echo "package.sh: unknown option: $1" >&2; exit 2 ;;
  esac
done

case "$OUT" in
  "$ROOT"|"$ROOT"/*)
    echo "package.sh: OUT ($OUT) must be outside the source tree ($ROOT)" >&2
    exit 1 ;;
esac

OS=$(uname -s | tr '[:upper:]' '[:lower:]')
ARCH=$(uname -m)
SHA=$(git -C "$ROOT" rev-parse --short=8 HEAD 2>/dev/null || echo "nogit")
if [ -z "$VERSION" ]; then
  VERSION="v2-${SHA}"
fi

BUNDLE="$OUT/bundle"
DIST="$OUT/dist"
mkdir -p "$BUNDLE" "$DIST"

echo "=== Eureka Engine Packager [$OS-$ARCH · $VERSION · sha=$SHA] ==="
echo "  source: $ROOT"
echo "  output: $OUT"

if [ "$SKIP_BUILD" = "0" ]; then
  if [ "$OS" = "linux" ]; then
    OUT="$OUT/linux-work" DEST="$BUNDLE" bash "$ROOT/backends/linux/build.sh"
  elif [ "$OS" = "darwin" ]; then
    METAL_OUT="$BUNDLE/metal"
    mkdir -p "$METAL_OUT"
    LLB_OUT="$OUT/metal-work" bash "$ROOT/backends/metal/build.sh"
    cp "$OUT/metal-work/sys1mac" "$METAL_OUT/sys1mac"
    cc -O2 -std=c11 -D_GNU_SOURCE "$ROOT/tools/gguf2pack.c" -o "$METAL_OUT/gguf2pack"
    cc -O2 "$ROOT/tools/llb/llb-tok.c" -o "$METAL_OUT/llb-tok"
    clang -D_GNU_SOURCE -std=c11 -O2 -Wall -Wextra -pthread \
      -I"$ROOT/vision" -I"$ROOT/host" -I"$ROOT/tools/sys1dual" \
      "$ROOT/backends/metal/server/src/serve.c" \
      "$ROOT/backends/metal/server/src/json.c" \
      "$ROOT/backends/metal/server/src/speak_route.c" \
      "$ROOT/tools/sys1dual/serve_structured.c" \
      "$ROOT/host/llb_structured.c" \
      "$ROOT/vision/vpre.c" -lm -Wl,-rpath,@executable_path -o "$METAL_OUT/llb-serve"
    EC_BACKEND=metal bash "$ROOT/creative/build.sh" "$OUT/creative-metal"
    cp "$OUT/creative-metal/eureka-creative-serve" "$METAL_OUT/eureka-creative-serve"
    [ -f "$OUT/creative-metal/ec_creative.metallib" ] && cp "$OUT/creative-metal/ec_creative.metallib" "$METAL_OUT/"
    COWRIE_DYLIB=""
    if [ -n "${COWRIE_LIB:-}" ] && [ -f "$COWRIE_LIB" ]; then
      COWRIE_DYLIB="$COWRIE_LIB"
    elif [ -n "${COWRIE_DIR:-}" ] && [ -f "$COWRIE_DIR/crates/cowrie-core/Cargo.toml" ] && command -v cargo >/dev/null 2>&1; then
      CARGO_TARGET_DIR="$OUT/cowrie-target" cargo build --release --no-default-features \
        --manifest-path "$COWRIE_DIR/crates/cowrie-core/Cargo.toml"
      [ -f "$OUT/cowrie-target/release/libcowrie_core.dylib" ] && COWRIE_DYLIB="$OUT/cowrie-target/release/libcowrie_core.dylib"
    fi
    if [ -n "$COWRIE_DYLIB" ] && [ -f "$COWRIE_DYLIB" ]; then
      install -m 0755 "$COWRIE_DYLIB" "$METAL_OUT/libcowrie_core.dylib"
      command -v strip >/dev/null 2>&1 && strip -x "$METAL_OUT/libcowrie_core.dylib" || true
      echo "staged libcowrie_core.dylib into $METAL_OUT"
    fi
  else
    echo "package.sh: use backends/windows/build.ps1 + build-vision.ps1 on Windows" >&2
    exit 1
  fi
fi

# Strip any machine-specific *.gpu NVRTC blobs so bundles stay portable across GPU models
find "$BUNDLE" -maxdepth 3 -name '*.gpu' -delete 2>/dev/null || true

# Generate MANIFEST.json + SHA256SUMS
python3 - "$BUNDLE" "$VERSION" "$SHA" "$OS" "$ARCH" <<'PYEOF'
import hashlib, json, os, sys
from datetime import datetime, timezone

bundle, version, sha, os_name, arch = sys.argv[1:6]
entries = {}
lines = []
for root, _, files in os.walk(bundle):
    for fn in sorted(files):
        if fn in ("MANIFEST.json", "SHA256SUMS"):
            continue
        fp = os.path.join(root, fn)
        if not os.path.isfile(fp):
            continue
        rel = os.path.relpath(fp, bundle).replace(os.sep, "/")
        h = hashlib.sha256()
        with open(fp, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        dig = h.hexdigest()
        entries[rel] = {"sha256": dig, "bytes": os.path.getsize(fp)}
        lines.append(f"{dig}  {rel}")

lines.sort(key=lambda s: s.split("  ", 1)[1])
with open(os.path.join(bundle, "SHA256SUMS"), "w") as f:
    f.write("\n".join(lines) + ("\n" if lines else ""))

manifest = {
    "product": "eureka-engine",
    "version": version,
    "commit": sha,
    "platform": f"{os_name}-{arch}",
    "built_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "providers": sorted(d for d in ("cuda", "vulkan", "cpu", "metal") if os.path.isdir(os.path.join(bundle, d))),
    "files": dict(sorted(entries.items())),
}
with open(os.path.join(bundle, "MANIFEST.json"), "w") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
print(f"Manifest: {len(entries)} files across providers={manifest['providers']}")
PYEOF

ARCHIVE="$DIST/eureka-engine-${VERSION}-${OS}-${ARCH}.tar.gz"
tar -C "$BUNDLE" -czf "$ARCHIVE" .
(cd "$DIST" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256")
echo "=== Packaged: $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1)) ==="
cat "$ARCHIVE.sha256"
