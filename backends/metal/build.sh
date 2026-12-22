#!/usr/bin/env bash
# backends/metal/build.sh: the Mac Metal engine (sys1mac) from THIS tree. Opt-in: build.sh runs it only
# under LLB_BACKEND=metal; the CUDA build never reads backends/.
#   1. export the pinned Bend compiler (same commit as build.sh) and apply the SHARED head of the CUDA
#      patch stack: tools/build_gpu.sh's list up to and including $FORK (the Mac fork point; the 36 files
#      are byte-identical to the Mac integrate stack's, see README.md)
#   2. cc/metal-cc.patch: the Mac compiler delta from that point (integrate metal-port/9b/batch + M36 release
#      cc 01-14 + M38 + M41 + sys1mac + the 4B stack), --fuzz=0
#   3. a scratch copy of the engine sources + engine/metal-engine.patch (the Mac engine at engine-vision3's
#      default build); VISION=1 adds the three vendored vision patches, as mac/build.sh does there
#   4. emit C (platform-independent); on Darwin also link sys1mac exactly as engine-vision3/mac/build.sh
#   5. (default) cc/metal-anyshape-cc.patch + engine/metal-anyshape-engine.patch: any Qwen3.5 dense shape and any
#      context (docs/limits.md); LLB_METAL_BASE=1 leaves them out and reproduces the product hashes above
#   6. (default) cc/metal-moe-cc.patch + engine/metal-moe-engine.patch: any qwen35moe shape on the general MoE path
#      (README.md "Any MoE"); LLB_METAL_ANY=1 stops after step 5 (the any-shape build, emitted C 00979448), and so
#      does VISION=1
#   7. (default) cc/metal-catchup-cc.patch + engine/metal-catchup-engine.patch: the MoE decode kernels, the MoE fast
#      prefill chunk, the MoE trunk GEMVs (README.md "Any MoE", reports/metal-catchup); LLB_METAL_MOE1=1 stops after
#      step 6 (the first MoE build, emitted C a20c8ee2)
# Env: LLB_ROOT, LLB_BEND (Bend checkout), LLB_OUT (default $LLB_ROOT/build/metal), VISION, LLB_METAL_EMIT_ONLY,
#      LLB_METAL_BASE, LLB_METAL_ANY, LLB_METAL_MOE1.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
LLB_ROOT=${LLB_ROOT:-$(cd -- "$here/../.." && pwd)}
LLB_BEND=${LLB_BEND:-$LLB_ROOT/../bend}
LLB_OUT=${LLB_OUT:-$LLB_ROOT/build/metal}
BEND_COMMIT=$(sed -n 's/^BEND_COMMIT=//p' "$LLB_ROOT/build.sh")
FORK=tools/gemv-q8-rw.patch
# the product hashes this recipe must reproduce (engine-vision3 REPORT.md: default / VISION=1)
EXPECT_C=c13b9e28d36ca618f2e041e0648e53ad744482db8537c1586666599fa58b61ee
EXPECT_C_VISION=fbdefec75fe9f02a1f85e5bc8b7a3f1f461a8501c47db51dd8e0f454cd25f10a
# the same with the any-shape patches (the default build)
EXPECT_C_ANY=009794484c3860bd111eb131a9fc1d73f995a031ee81114847ecfc221b93fb55
EXPECT_C_ANY_VISION=85c8d3c489dda683d5bbd12b8928e2645a6268efdec6871d3e755fd1d6c56447
# the same with the general MoE patches too (the default build; VISION=1 does not take them)
EXPECT_C_MOE=a20c8ee2c4fcf772ad4ae9b8d3130d6f40054b697695fd5a87f3deb2e17e550e
# the same with the MoE catch-up patches (the default build)
EXPECT_C_CATCHUP=5a766ce4998cdbf40b6fc73a4829ba97da264ed707697386db50ac2f99aa7901
EXPECT_C_IQ4=45c295c0596d1b806c84d907c06a0b69eaed7ceb6942bc08e4395c23bb9a83c2
die() { echo "backends/metal/build.sh: $*" >&2; exit 1; }
BUN=$(command -v bun || echo "$HOME/.bun/bin/bun"); [ -x "$BUN" ] || die "missing tool: bun"
(cd "$here" && sha256sum -c --quiet SHA256SUMS 2>/dev/null || shasum -a 256 -c --quiet SHA256SUMS) \
  || die "vendored patch hashes differ (SHA256SUMS)"

rm -rf "$LLB_OUT/cc" "$LLB_OUT/cc.src" "$LLB_OUT/tree"; mkdir -p "$LLB_OUT/cc/bend2" "$LLB_OUT/tree"
if [ -f "$LLB_BEND/.commit" ] && [ "$(cat "$LLB_BEND/.commit")" = "$BEND_COMMIT" ]; then
  src=$LLB_BEND   # an already-exported bend-pinned dir (build.sh's $LLB_OUT/bend-pinned)
elif git -C "$LLB_BEND" cat-file -e "$BEND_COMMIT^{commit}" 2>/dev/null; then
  src=$LLB_OUT/cc.src; mkdir -p "$src"; git -C "$LLB_BEND" archive "$BEND_COMMIT" bend2 | tar -xm -C "$src"
else
  # the pin may be local (pins/...) or only remote (origin/pins/...) in a fresh clone
  BEND_TREE=$(sed -n 's/^BEND_TREE=//p' "$LLB_ROOT/build.sh"); BENDREF=
  for ref in pins/bend-240ecef4 origin/pins/bend-240ecef4; do
    [ -n "$BEND_TREE" ] && [ "$(git -C "$LLB_ROOT" rev-parse -q --verify "$ref:bend2" 2>/dev/null)" = "$BEND_TREE" ] && BENDREF=$ref && break
  done
  [ -n "$BENDREF" ] || die "LLB_BEND=$LLB_BEND is neither a Bend checkout nor a bend-pinned export of $BEND_COMMIT (run: git fetch origin pins/bend-240ecef4:pins/bend-240ecef4)"
  src=$LLB_OUT/cc.src; mkdir -p "$src"; git -C "$LLB_ROOT" archive "$BENDREF" bend2 | tar -xm -C "$src" # the content record (build.sh)
fi
cp -r "$src/bend2/"{bend.ts,comp.ts,main.ts,hand.ts,export.ts,base.bend,effs} "$LLB_OUT/cc/bend2/"
n=0
for p in $(grep -oE 'tools/[a-z0-9/_-]+\.patch' "$LLB_ROOT/tools/build_gpu.sh"); do
  patch --batch --silent --fuzz=0 --forward -d "$LLB_OUT/cc" -p1 < "$LLB_ROOT/$p" || die "shared $p"
  n=$((n + 1)); [ "$p" = "$FORK" ] && break
done
[ "$n" = 36 ] || die "fork point $FORK is entry $n of build_gpu.sh, expected 36"
patch --batch --silent --fuzz=0 -d "$LLB_OUT/cc" -p1 < "$here/cc/metal-cc.patch" || die "metal-cc.patch"

for x in engine_qwen35_gpu.bend engine_gpu.bend gguf.bend kernels; do
  cp -r "$LLB_ROOT/$x" "$LLB_OUT/tree/"; done
mkdir -p "$LLB_OUT/tree/host" "$LLB_OUT/tree/tools/sys1dual"
cp "$LLB_ROOT/host/llb_gguf.js" "$LLB_OUT/tree/host/"
cp "$LLB_ROOT"/tools/sys1dual/sys1.{bend,c,js} "$LLB_OUT/tree/tools/sys1dual/"
# the engine patch is a diff against 543caec4 (the G7 base); files the CUDA line has moved since are pinned in base/
(cd "$here/base" && find . -type f ! -name SHA256SUMS -exec cp {} "$LLB_OUT/tree/{}" \;)
patch --batch --silent --fuzz=0 -E -d "$LLB_OUT/tree" -p1 < "$here/engine/metal-engine.patch" || die "metal-engine.patch"
expect=$EXPECT_C
if [ -n "${VISION:-}" ]; then
  patch --batch --silent --fuzz=0 -d "$LLB_OUT/tree" -p1 < "$here/vision/engine-mmproj.patch" || die "engine-mmproj"
  patch --batch --silent --fuzz=0 -d "$LLB_OUT/cc" -p1 < "$here/vision/metal-imrope.patch" || die "metal-imrope"
  patch --batch --silent --fuzz=0 -d "$LLB_OUT/cc" -p1 < "$here/vision/metal-vision.patch" || die "metal-vision"
  expect=$EXPECT_C_VISION
fi
if [ -z "${LLB_METAL_BASE:-}" ]; then
  patch --batch --silent --fuzz=0 -d "$LLB_OUT/cc" -p1 < "$here/cc/metal-anyshape-cc.patch" || die "metal-anyshape-cc"
  patch --batch --silent --fuzz=0 -d "$LLB_OUT/tree" -p1 < "$here/engine/metal-anyshape-engine.patch" \
    || die "metal-anyshape-engine"
  expect=$([ -n "${VISION:-}" ] && echo "$EXPECT_C_ANY_VISION" || echo "$EXPECT_C_ANY")
  # (the vision patches move host/llb_gguf.c: a VISION=1 build stays the any-shape build)
  if [ -z "${LLB_METAL_ANY:-}" ] && [ -z "${VISION:-}" ]; then
    patch --batch --silent --fuzz=0 -d "$LLB_OUT/cc" -p1 < "$here/cc/metal-moe-cc.patch" || die "metal-moe-cc"
    patch --batch --silent --fuzz=0 -d "$LLB_OUT/tree" -p1 < "$here/engine/metal-moe-engine.patch" || die "metal-moe-engine"
    expect=$EXPECT_C_MOE
    if [ -z "${LLB_METAL_MOE1:-}" ]; then
      patch --batch --silent --fuzz=0 -d "$LLB_OUT/cc" -p1 < "$here/cc/metal-catchup-cc.patch" || die "metal-catchup-cc"
      patch --batch --silent --fuzz=0 -d "$LLB_OUT/tree" -p1 < "$here/engine/metal-catchup-engine.patch" \
        || die "metal-catchup-engine"
      expect=$EXPECT_C_CATCHUP
      patch --batch --silent --fuzz=0 -d "$LLB_OUT/cc" -p1 < "$here/cc/metal-iq4-cc.patch" || die "metal-iq4-cc"
      expect=$EXPECT_C_IQ4
    fi
  fi
fi
find "$LLB_OUT/cc" "$LLB_OUT/tree" -name '*.orig' -delete
(cd "$LLB_OUT/tree" && BEND_NO_TELEMETRY=1 "$BUN" ../cc/bend2/main.ts engine_qwen35_gpu.bend -o "$LLB_OUT/sys1mac.c" \
  2>&1 | grep -v '^- \|bend update' | tail -3)
got=$( (sha256sum "$LLB_OUT/sys1mac.c" 2>/dev/null || shasum -a 256 "$LLB_OUT/sys1mac.c") | cut -d' ' -f1)
echo "sys1mac.c $got"
[ "$got" = "$expect" ] || [ -n "${LLB_METAL_NOHASH:-}" ] || die "emitted C $got != product $expect"
lab=$([ -n "${LLB_METAL_BASE:-}" ] || { [ -n "${LLB_METAL_ANY:-}${VISION:-}" ] && echo "any-shape " \
  || { [ -n "${LLB_METAL_MOE1:-}" ] && echo "any-shape + MoE " || echo "any-shape + MoE + catch-up "; }; })
echo "emitted C == the Mac product build (${VISION:+VISION=1 }$lab${expect:0:8})"

[ "$(uname -s)" = Darwin ] && [ -z "${LLB_METAL_EMIT_ONLY:-}" ] || exit 0
# Darwin: the engine-vision3 mac/build.sh link (default build; VISION=1's tower objects live in that tree)
[ -z "${VISION:-}" ] || die "VISION=1 native link is not carried yet (tower sources are in ~/engine-vision3/vision)"
O=$LLB_OUT; mkdir -p "$O/obj" "$O/inc"
if [ -d /opt/homebrew/opt/openblas/include ] && [ -d /opt/homebrew/opt/openblas/lib ]; then
  ln -sfn /opt/homebrew/opt/openblas/include "$O/inc/openblas"
  BLAS_LIBS=(-L/opt/homebrew/opt/openblas/lib -lopenblas)
else
  rm -rf "$O/inc/openblas"; mkdir -p "$O/inc/openblas"
  printf '#define ACCELERATE_NEW_LAPACK 1\n#include <Accelerate/Accelerate.h>\n' > "$O/inc/openblas/cblas.h"
  BLAS_LIBS=(-framework Accelerate)
fi
# dual.c: the S1D pin (llama-bend-sys1dual @ 7e61bda, link/dual.c); the tree's own moved on (twoheads S3)
# (METAL-ANYSHAPE) + link/dual-anyshape.patch (a generate prompt up to the KV capacity) unless LLB_METAL_BASE
dual=$here/link/dual.c
if [ -z "${LLB_METAL_BASE:-}" ]; then
  mkdir -p "$O/link"; cp "$here/link/dual.c" "$O/link/dual.c"; dual=$O/link/dual.c
  patch --batch --silent --fuzz=0 -d "$O/link" -p1 < "$here/link/dual-anyshape.patch" || die "dual-anyshape"
fi
for f in "$dual" "$LLB_ROOT"/tools/clef3/{head,weights,spans,json}.c "$LLB_ROOT/tools/qwen35_tokenizer.c"; do
  clang -D_POSIX_C_SOURCE=200809L -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Wno-unused-function -I"$O/inc" \
    -I"$LLB_ROOT/tools/sys1dual" -c "$f" -o "$O/obj/$(basename "$f" .c).o"
done
(cd "$O" && clang -DBEND_METAL=1 -x objective-c -fobjc-arc -fmodules -fmodules-cache-path="$O/modules" \
  -std=c11 -O3 -ffp-contract=off sys1mac.c -x none obj/*.o "${BLAS_LIBS[@]}" -lpthread -lm \
  -o sys1mac)
# Optional Metal 4 Gemma-4-26B-A4B + Inkling Wave 2 metallibs (co-built cleanly alongside sys1mac without altering pinned SHA256SUMS!)
if [ -z "${TOOLCHAINS:-}" ] && ! xcrun -sdk macosx metal --version >/dev/null 2>&1; then
  tc="$(xcodebuild -showComponent MetalToolchain 2>/dev/null | sed -n 's/^Toolchain Identifier:[[:space:]]*//p' | head -n 1 || true)"
  [ -n "$tc" ] && export TOOLCHAINS="$tc"
fi
if [ -f "$here/llb_gemma4_metal.metal" ] && xcrun -sdk macosx metal --version >/dev/null 2>&1; then
  xcrun -sdk macosx metal -std=metal3.2 -O3 -c "$here/llb_gemma4_metal.metal" -o "$O/llb_gemma4_metal.air"
  xcrun -sdk macosx metallib "$O/llb_gemma4_metal.air" -o "$O/llb_gemma4_metal.metallib"
  xcrun -sdk macosx metal -std=metal3.2 -O3 -c "$here/llb_inkling_metal.metal" -o "$O/llb_inkling_metal.air"
  xcrun -sdk macosx metallib "$O/llb_inkling_metal.air" -o "$O/llb_inkling_metal.metallib"
  echo "Metal 4 Gemma-4 (--gemma4) & Inkling Wave 2 metallibs built in $O"
fi
shasum -a 256 "$O/sys1mac.c" "$O/sys1mac" "$O"/obj/*.o
