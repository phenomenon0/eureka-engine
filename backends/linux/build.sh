#!/usr/bin/env bash
# Linux desktop engine build: eureka-engine -> EUREKA_LINUX_ENGINE contract dir (scratch builds only).
#   SRC        engine clone (default: repo root of this script)
#   OUT        build scratch (default /tmp/lp-out; never builds inside $SRC)
#   DEST/STAGE contract dir (default /tmp/eureka-linux-engine)
set -euo pipefail
SRC=${SRC:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
OUT=${OUT:-/tmp/lp-out}
DEST=${DEST:-${STAGE:-/tmp/eureka-linux-engine}}
ARCH=$(uname -m)

case "$OUT" in
  "$SRC"|"$SRC"/*) echo "error: OUT ($OUT) must be a scratch directory outside SRC ($SRC)" >&2; exit 1 ;;
esac

# Auto-discover clang >= 19 (needed for #embed in Bend-emitted C; falls back to any clang/cc when NO_CUDA=1)
if [ -z "${CC:-}" ]; then
  for c in /usr/lib64/rocm/llvm/bin/clang-19 clang-21 clang-20 clang-19 clang; do
    if command -v "$c" >/dev/null 2>&1; then
      ver=$("$c" --version 2>/dev/null | head -n1 | grep -oE '[0-9]+\.[0-9]+' | head -n1 | cut -d. -f1 || true)
      if [ -n "$ver" ] && [ "$ver" -ge 19 ] 2>/dev/null; then CC="$c"; break; fi
    fi
  done
  if [ -z "${CC:-}" ]; then
    for c in clang gcc cc; do
      if command -v "$c" >/dev/null 2>&1; then CC="$c"; break; fi
    done
  fi
  : "${CC:?C compiler not found (set CC=/path/to/clang)}"
fi

# Auto-discover CUDA toolkit across Fedora (/usr/local/cuda) and Debian/Ubuntu (/usr/lib/cuda, /usr).
# When nvcc is absent (or NO_CUDA=1), gracefully build Vulkan 1.3 + CPU tiers only.
CUDA=""
if [ "${NO_CUDA:-0}" != "1" ]; then
  for cand in "${CUDA_HOME:-}" /usr/local/cuda /usr/lib/cuda /usr; do
    if [ -n "$cand" ] && [ -x "$cand/bin/nvcc" ]; then CUDA="$cand"; break; fi
  done
fi
HAS_CUDA=0
if [ -n "$CUDA" ]; then
  HAS_CUDA=1
  export PATH=$HOME/.bun/bin:$CUDA/bin:$PATH CC CUDA_HOME=$CUDA
else
  export PATH=$HOME/.bun/bin:$PATH CC
  echo "note: CUDA toolkit (nvcc) not found or NO_CUDA=1 — building Vulkan 1.3 + CPU tiers only"
fi
mkdir -p "$OUT/libshim" "$OUT/inc/openblas"

# Auto-discover cblas.h across Fedora (/usr/include/openblas) and Debian/Ubuntu (/usr/include/<arch>-linux-gnu)
if [ ! -e /usr/include/openblas/cblas.h ]; then
  for h in \
    "/usr/include/${ARCH}-linux-gnu/cblas.h" \
    /usr/include/x86_64-linux-gnu/cblas.h \
    /usr/include/aarch64-linux-gnu/cblas.h \
    /usr/include/openblas-pthread/cblas.h \
    /usr/include/cblas.h; do
    if [ -e "$h" ]; then
      ln -sf "$h" "$OUT/inc/openblas/cblas.h"
      break
    fi
  done
  export CPATH="$OUT/inc${CPATH:+:$CPATH}"
fi

# Auto-discover libopenblas.so.0 across Fedora (/usr/lib64) and Debian/Ubuntu multiarch (/usr/lib/<arch>-linux-gnu)
OPENBLAS_SO=""
for p in \
  "/usr/lib64/libopenblas.so.0" \
  "/usr/lib/${ARCH}-linux-gnu/libopenblas.so.0" \
  "/usr/lib/${ARCH}-linux-gnu/openblas-pthread/libopenblas.so.0" \
  "/usr/lib/${ARCH}-linux-gnu/openblas-openmp/libopenblas.so.0" \
  "/usr/lib/x86_64-linux-gnu/libopenblas.so.0" \
  "/usr/lib/aarch64-linux-gnu/libopenblas.so.0" \
  "/usr/lib/libopenblas.so.0"; do
  if [ -e "$p" ]; then OPENBLAS_SO="$p"; break; fi
done
if [ -z "$OPENBLAS_SO" ] && command -v ldconfig >/dev/null 2>&1; then
  OPENBLAS_SO=$(ldconfig -p 2>/dev/null | awk '/libopenblas\.so\.0 / { print $NF; exit }' || true)
fi
[ -n "$OPENBLAS_SO" ] && [ -e "$OPENBLAS_SO" ] || {
  echo "error: libopenblas.so.0 not found (install openblas / libopenblas0)" >&2
  exit 1
}
ln -sf "$OPENBLAS_SO" "$OUT/libshim/libopenblas.so"
export LIBRARY_PATH=$OUT/libshim${LIBRARY_PATH:+:$LIBRARY_PATH}

step() { echo; echo "=== $* ($(date +%T))"; }

if [ "$HAS_CUDA" = "1" ]; then
  step "1. engine_gpu: build.sh (pinned bend, patch stack, emit, linuxcuda.py, remap_cc)"
  if [ "${SKIP_GPU:-0}" != 1 ]; then
    LLB_BEND=$SRC LLB_OUT=$OUT/gpu bash "$SRC/build.sh"
  else
    mkdir -p "$OUT/gpu/obj"
    for f in sys1dual/dual.c metrics/metrics.c metrics/tokstream.c glue/glue_out.c clef3/head.c clef3/weights.c clef3/spans.c clef3/json.c qwen35_tokenizer.c; do
      "$CC" -include "$SRC/tools/pkg2/glibc234.h" -D_POSIX_C_SOURCE=200809L -std=c11 -O2 -ffp-contract=off \
        -Wall -Wextra -Wno-unused-function -I"$SRC/host" -c "$SRC/tools/$f" -o "$OUT/gpu/obj/$(basename "$f" .c).o"
    done
  fi
  python3 "$SRC/backends/linux/linuxcuda.py" "$OUT/gpu/llb-engine.c" "$OUT/gpu/llb-engine.linux.c"
  (
    shopt -s nullglob
    gpu_objs=("$OUT"/gpu/obj/*.o)
    cd "$OUT/gpu" && LLB_CC_EXTRA="${gpu_objs[*]} -lopenblas" bash "$SRC/tools/remap_cc.sh" llb-engine.linux.c engine_gpu
  )
else
  step "1. engine_gpu: skipped (NO_CUDA)"
fi

step "2. engine_cpu (backends/windows/engine_cpu.c, native POSIX)"
o=$OUT/cpu/obj; mkdir -p "$o"; objs=()
req=(-std=c11 -O2 -ffp-contract=off -fno-fast-math -D_POSIX_C_SOURCE=200809L -D_GNU_SOURCE -Wall -Wextra -Wno-unused-function -Wno-unused-parameter)
for u in tools/sys1dual/dual.c tools/metrics/metrics.c tools/metrics/tokstream.c tools/glue/glue_out.c tools/clef3/head.c \
         tools/clef3/weights.c tools/clef3/spans.c tools/clef3/json.c host/llb_sampler.c \
         backends/windows/engine_cpu_gguf.c backends/windows/engine_cpu.c; do
  "$CC" "${req[@]}" -c "$SRC/$u" -o "$o/$(basename "$u" .c).o"; objs+=("$o/$(basename "$u" .c).o")
done
"$CC" -O2 -o "$OUT/cpu/engine_cpu" "${objs[@]}" -lopenblas -lpthread -lm -ldl -Wl,--disable-new-dtags,-rpath,'$ORIGIN'

step "3. gguf2pack + llb-tok + eureka-repack (this engine tree: one pack & .eukc contract)"
"$CC" -std=c11 -O2 -Wall -D_GNU_SOURCE -o "$OUT/gguf2pack" "$SRC/tools/gguf2pack.c"
"$CC" -O2 -o "$OUT/llb-tok" "$SRC/tools/llb/llb-tok.c"
if [ -f "$SRC/quant/euq_cli.c" ]; then
  "$CC" -std=c11 -O2 -ffp-contract=off -fno-fast-math -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror \
    -I"$SRC/quant" "$SRC/quant/euq_cli.c" "$SRC/quant/euq_llm.c" "$SRC/quant/euq_dit.c" "$SRC/quant/euq_mm.c" \
    -lm -o "$OUT/eureka-repack"
fi

if [ "$HAS_CUDA" = "1" ]; then
  step "4. cudavis-cli (VITC_NO_CUBLAS, cudart static; Turing sm_75 + Ampere/Ada/Hopper/Blackwell)"
  v=$OUT/vision; mkdir -p "$v"
  CF=(-std=c11 -D_GNU_SOURCE -O3 -ffp-contract=off -I"$SRC/vision" -I"$SRC/host")
  gcc "${CF[@]}" -w -c "$SRC/vision/vpre.c" -o "$v/vpre.o"
  gcc "${CF[@]}" -w -c "$SRC/vision/vmm.c" -o "$v/vmm.o"
  gcc "${CF[@]}" -w -c "$SRC/vision/cudavis_cli.c" -o "$v/cli.o"
  GENC=(-gencode arch=compute_75,code=sm_75
        -gencode arch=compute_80,code=sm_80
        -gencode arch=compute_86,code=sm_86
        -gencode arch=compute_89,code=sm_89
        -gencode arch=compute_90,code=sm_90)
  if nvcc --help 2>/dev/null | grep -q "compute_120"; then
    GENC+=(-gencode arch=compute_120,code=sm_120)
  fi
  nvcc -O3 -fmad=false "${GENC[@]}" -std=c++17 -DVITC_NO_CUBLAS -Xcompiler -ffp-contract=off -I"$SRC/vision" -I"$SRC/host" \
    -c "$SRC/vision/vitc.cu" -o "$v/vitc.o"
  nvcc "${GENC[@]}" -cudart static "$v/cli.o" "$v/vitc.o" "$v/vpre.o" "$v/vmm.o" -lm -lpthread -ldl -lrt -o "$v/cudavis-cli"
fi

step "4b. ec-perception-cli (SAM 3 + Unified Detectors CUDA + Vulkan + CPU via vision/build_perception.sh)"
if [ -f "$SRC/vision/build_perception.sh" ]; then
  if [ "$HAS_CUDA" = "1" ]; then
    EC_BACKEND=cuda CC="$CC" NVCC="$CUDA/bin/nvcc" bash "$SRC/vision/build_perception.sh" "$OUT/perception/cuda"
  fi
  EC_BACKEND=cpu  CC="$CC" bash "$SRC/vision/build_perception.sh" "$OUT/perception/cpu"
  if (pkg-config --exists vulkan 2>/dev/null || [ -e /usr/include/vulkan/vulkan.h ]) && \
     grep -q '"vulkan"' "$SRC/vision/build_perception.sh"; then
    EC_BACKEND=vulkan CC="$CC" bash "$SRC/vision/build_perception.sh" "$OUT/perception/vulkan"
  fi
fi

step "5. llb-serve (unified cross-platform tools/sys1dual/serve.c from SRC, zero external APP tree needed)"
s=$OUT/serve; rm -rf "$s"; mkdir -p "$s"
"$CC" -D_GNU_SOURCE -std=c11 -O2 -ffp-contract=off -w -I"$SRC/vision" -I"$SRC/vision/third_party" \
  -c "$SRC/vision/vpre.c" -o "$s/vpre.o"
"$CC" -D_GNU_SOURCE -DLLB_HAS_SPEAK_ROUTE=1 -DLLB_HAS_VPRE=1 -std=c11 -O2 -Wall -Wextra -Wno-unused-parameter -pthread \
  -I"$SRC/tools/sys1dual" -I"$SRC/tools/clef3" -I"$SRC/host" -I"$SRC/vision" -I"$SRC/backends/metal/server/src" \
  "$SRC/tools/sys1dual/serve.c" \
  "$SRC/tools/sys1dual/serve_structured.c" \
  "$SRC/host/llb_structured.c" \
  "$SRC/tools/sys1dual/mm.c" \
  "$SRC/tools/clef3/json.c" \
  "$SRC/backends/metal/server/src/speak_route.c" \
  "$s/vpre.o" -lm -ldl -Wl,--disable-new-dtags,-rpath,'$ORIGIN' -o "$s/llb-serve"

step "5b. eureka-creative-serve (native Eureka Creative Studio CUDA + Vulkan C11 engine, scratch OUT)"
if [ -x "$SRC/creative/build.sh" ]; then
  EC_CC=$(command -v gcc 2>/dev/null || echo "$CC")
  EC_CXX=$(command -v g++ 2>/dev/null || echo "${CXX:-c++}")
  if [ "$HAS_CUDA" = "1" ]; then
    CC="$EC_CC" CXX="$EC_CXX" OUT="$OUT/creative" bash "$SRC/creative/build.sh" "$OUT/creative"
  fi
  if pkg-config --exists vulkan 2>/dev/null || [ -e /usr/include/vulkan/vulkan.h ]; then
    CC="$EC_CC" CXX="$EC_CXX" EC_BACKEND=vulkan OUT="$OUT/creative-vulkan" bash "$SRC/creative/build.sh" "$OUT/creative-vulkan"
  fi
fi

step "5c. engine_vulkan (native cross-vendor Vulkan 1.2+ LLM engine for AMD Radeon / Intel Arc)"
if [ -f "$SRC/backends/vulkan/build.sh" ] && (pkg-config --exists vulkan 2>/dev/null || [ -e /usr/include/vulkan/vulkan.h ]); then
  SRC="$SRC" OUT="$OUT/vulkan" CC="$CC" bash "$SRC/backends/vulkan/build.sh"
fi

step "6. stage $DEST/{cuda,vulkan,cpu} (unified single-engine binaries: zero duplicate engine_inkling bloat; portable NVRTC SONAME staging)"
rm -rf "$DEST"; mkdir -p "$DEST/cpu"

if [ "$HAS_CUDA" = "1" ]; then
  mkdir -p "$DEST/cuda"
  cp "$s/llb-serve" "$OUT/gguf2pack" "$OUT/llb-tok" "$DEST/cuda/"
  [ -x "$OUT/eureka-repack" ] && install -m 0755 "$OUT/eureka-repack" "$DEST/cuda/eureka-repack"
  # Unified engine_gpu natively serves Qwen3.5, Qwen4 (MTP+PLE), and Inkling 2 Mini (.strata + DSpark via --inkling).
  cp "$OUT/gpu/engine_gpu" "$DEST/cuda/engine_gpu"
  [ -x "$OUT/creative/eureka-creative-serve" ] && install -m 0755 "$OUT/creative/eureka-creative-serve" "$DEST/cuda/eureka-creative-serve"

  find_nvrtc_lib() {
    local pattern="$1"
    local d f
    shopt -s nullglob
    for d in \
      "$CUDA/lib64" \
      "$CUDA/targets/${ARCH}-linux/lib" \
      "$CUDA/targets/x86_64-linux/lib" \
      "$CUDA/targets/sbsa-linux/lib" \
      "$CUDA/lib" \
      "/usr/lib/${ARCH}-linux-gnu" \
      "/usr/lib/x86_64-linux-gnu" \
      "/usr/lib/aarch64-linux-gnu" \
      "/usr/lib64" \
      "/usr/lib"; do
      [ -d "$d" ] || continue
      for f in "$d"/$pattern; do
        if [ -e "$f" ] && [[ "$f" != *.a ]] && [[ "$f" != *_static* ]]; then
          printf '%s\n' "$f"
          shopt -u nullglob
          return 0
        fi
      done
    done
    shopt -u nullglob
    return 1
  }

  stage_soname() {
    local src_lib="$1" dst_dir="$2" soname=""
    if command -v readelf >/dev/null 2>&1; then
      soname=$(readelf -d "$src_lib" 2>/dev/null | sed -n 's/.*Library soname: \[\(.*\)\].*/\1/p' | head -n1 || true)
    fi
    [ -n "$soname" ] || soname=$(basename "$src_lib")
    cp -Lf "$src_lib" "$dst_dir/$soname"
  }

  NVRTC_MAIN=$(find_nvrtc_lib 'libnvrtc.so.[0-9]*' || find_nvrtc_lib 'libnvrtc.so*' || true)
  NVRTC_BUILTINS=$(find_nvrtc_lib 'libnvrtc-builtins.so.[0-9]*' || find_nvrtc_lib 'libnvrtc-builtins.so*' || true)
  [ -n "$NVRTC_MAIN" ] && [ -n "$NVRTC_BUILTINS" ] || {
    echo "error: NVRTC shared libraries (libnvrtc.so / libnvrtc-builtins.so) not found under $CUDA or system multiarch lib dirs" >&2
    exit 1
  }
  stage_soname "$NVRTC_MAIN" "$DEST/cuda"
  stage_soname "$NVRTC_BUILTINS" "$DEST/cuda"

  cp "$v/cudavis-cli" "$DEST/cuda/"
  [ -x "$OUT/perception/cuda/ec-perception-cli" ] && install -m 0755 "$OUT/perception/cuda/ec-perception-cli" "$DEST/cuda/ec-perception-cli"
  # Never ship build-host-specific *.gpu blobs into read-only /usr/lib/Eureka; linuxcuda.py caches per-GPU cubins in XDG_CACHE_HOME.
  rm -f "$DEST/cuda/"*.gpu
fi

cp "$s/llb-serve" "$OUT/gguf2pack" "$OUT/llb-tok" "$OUT/cpu/engine_cpu" "$DEST/cpu/"
[ -x "$OUT/eureka-repack" ] && install -m 0755 "$OUT/eureka-repack" "$DEST/cpu/eureka-repack"
[ -x "$OUT/perception/cpu/ec-perception-cli" ] && install -m 0755 "$OUT/perception/cpu/ec-perception-cli" "$DEST/cpu/ec-perception-cli"
if [ -x "$OUT/vulkan/engine_vulkan" ]; then
  mkdir -p "$DEST/vulkan"
  cp "$s/llb-serve" "$OUT/gguf2pack" "$OUT/llb-tok" "$OUT/vulkan/engine_vulkan" "$DEST/vulkan/"
  [ -x "$OUT/eureka-repack" ] && install -m 0755 "$OUT/eureka-repack" "$DEST/vulkan/eureka-repack"
  [ -x "$OUT/creative-vulkan/eureka-creative-serve" ] && install -m 0755 "$OUT/creative-vulkan/eureka-creative-serve" "$DEST/vulkan/eureka-creative-serve"
  if [ -x "$OUT/perception/vulkan/ec-perception-cli" ]; then
    install -m 0755 "$OUT/perception/vulkan/ec-perception-cli" "$DEST/vulkan/ec-perception-cli"
  elif [ -x "$OUT/perception/cpu/ec-perception-cli" ]; then
    install -m 0755 "$OUT/perception/cpu/ec-perception-cli" "$DEST/vulkan/ec-perception-cli"
  fi
fi

# Stage stripped Cowrie v1.3.1 native library beside every Linux provider ($ORIGIN/libcowrie_core.so)
COWRIE_SO=""
if [ -n "${COWRIE_LIB:-}" ] && [ -f "$COWRIE_LIB" ]; then
  COWRIE_SO="$COWRIE_LIB"
elif [ -f "/tmp/eureka-v2/builds/cowrie-v131/libcowrie_core.so" ]; then
  COWRIE_SO="/tmp/eureka-v2/builds/cowrie-v131/libcowrie_core.so"
elif [ -n "${COWRIE_DIR:-}" ] && [ -f "$COWRIE_DIR/crates/cowrie-core/Cargo.toml" ] && command -v cargo >/dev/null 2>&1; then
  step "6b. build stripped libcowrie_core.so v1.3.1 (--no-default-features) from COWRIE_DIR=$COWRIE_DIR"
  CARGO_TARGET_DIR="$OUT/cowrie-target" cargo build --release --no-default-features \
    --manifest-path "$COWRIE_DIR/crates/cowrie-core/Cargo.toml"
  COWRIE_BUILT="$OUT/cowrie-target/release/libcowrie_core.so"
  if [ -f "$COWRIE_BUILT" ]; then
    cp -f "$COWRIE_BUILT" "$OUT/libcowrie_core.so"
    command -v strip >/dev/null 2>&1 && strip --strip-unneeded "$OUT/libcowrie_core.so" || true
    COWRIE_SO="$OUT/libcowrie_core.so"
  fi
fi
if [ -n "$COWRIE_SO" ] && [ -f "$COWRIE_SO" ]; then
  for d in "$DEST/cuda" "$DEST/vulkan" "$DEST/cpu"; do
    [ -d "$d" ] && install -m 0755 "$COWRIE_SO" "$d/libcowrie_core.so"
  done
  echo "staged libcowrie_core.so from $COWRIE_SO"
else
  echo "warning: libcowrie_core.so not found (set COWRIE_LIB or COWRIE_DIR); StatePages will be disabled in bundle" >&2
fi

step "6c. verify unified single-engine staging (zero separate engine_inkling bloat)"
req_bins=(
  "$DEST/cpu/engine_cpu"
  "$DEST/cpu/llb-serve"
  "$DEST/cpu/eureka-repack"
)
if [ "$HAS_CUDA" = "1" ]; then
  req_bins+=(
    "$DEST/cuda/engine_gpu"
    "$DEST/cuda/llb-serve"
    "$DEST/cuda/gguf2pack"
    "$DEST/cuda/llb-tok"
    "$DEST/cuda/eureka-repack"
  )
fi
for req_bin in "${req_bins[@]}"; do
  [ -x "$req_bin" ] || { echo "error: missing required staged binary: $req_bin" >&2; exit 1; }
done
for opt_bin in \
  "$DEST/cuda/eureka-creative-serve" \
  "$DEST/cuda/ec-perception-cli" \
  "$DEST/cpu/ec-perception-cli" \
  "$DEST/vulkan/engine_vulkan" \
  "$DEST/vulkan/llb-serve" \
  "$DEST/vulkan/eureka-repack" \
  "$DEST/vulkan/eureka-creative-serve" \
  "$DEST/vulkan/ec-perception-cli"; do
  if [ -x "$opt_bin" ]; then
    echo "  [staged] $opt_bin"
  fi
done
# Guard against legacy standalone Inkling binary bloat re-entering any staged backend dir
for d in "$DEST/cuda" "$DEST/vulkan" "$DEST/cpu"; do
  for legacy in engine_inkling_gpu engine_inkling; do
    if [ -e "$d/$legacy" ]; then
      echo "error: legacy duplicate binary $d/$legacy must not be staged (use unified engine_gpu/engine_vulkan/engine_cpu --inkling)" >&2
      exit 1
    fi
  done
done
ls -la "$DEST"/*
