#!/usr/bin/env bash
# Scratch-only Unified Multi-Backend Build for Eureka Creative Engine v18 Frontier Peak
# Supports:
#   EC_BACKEND=cuda   (default on Linux/Windows w/ nvcc — 100% Native PTX TensorCore, all 7 frontier engines)
#   EC_BACKEND=metal  (default on macOS Darwin — Native Apple Silicon Metal 4.1/4.0/3.1 simdgroup_matrix + Unified Memory)
#   EC_BACKEND=vulkan (Cross-Vendor Linux/Windows AMD Radeon, Intel Arc, NVIDIA, Lavapipe SPIR-V Compute)
#   EC_BACKEND=hip    (Linux AMD ROCm/HIP dynamic dlopen(libamdhip64) + verified AMDGPU .hsaco compute)
set -euo pipefail

SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [ -z "${EC_BACKEND:-}" ]; then
  if [ "$(uname -s)" = "Darwin" ]; then
    EC_BACKEND=metal
  else
    EC_BACKEND=cuda
  fi
fi

OUT=${1:-${OUT:-/tmp/eureka-creative-build-${EC_BACKEND}}}
mkdir -p "$OUT/obj" "$OUT/artifacts" "$OUT/receipts"

CC=${CC:-cc}
CXX=${CXX:-c++}
EC_JOBS=${EC_JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}

PIDS=()
wait_jobs() {
  local rc=0
  local pid
  for pid in "${PIDS[@]+"${PIDS[@]}"}"; do
    if ! wait "$pid"; then
      rc=1
    fi
  done
  PIDS=()
  if [ "$rc" -ne 0 ]; then
    echo "ERROR: one or more parallel compilation jobs failed!" >&2
    exit "$rc"
  fi
}

run_job() {
  "$@" &
  PIDS+=($!)
  if [ "${#PIDS[@]}" -ge "$EC_JOBS" ]; then
    wait_jobs
  fi
}

link_creative() {
  local linker="$1"; shift
  local -a pre_flags=()
  local -a post_flags=()
  while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
    pre_flags+=("$1"); shift
  done
  [ "$#" -gt 0 ] && shift
  post_flags=("$@")
  run_job "$linker" "${pre_flags[@]}" "${C_OBJS[@]}" "${GPU_OBJS[@]}" "$OUT/obj/ec_bench.o" \
    "${post_flags[@]}" -o "$OUT/ec-bench"
  run_job "$linker" "${pre_flags[@]}" "${C_OBJS[@]}" "${GPU_OBJS[@]}" "$OUT/obj/ec_studio.o" "$OUT/obj/ec_serve.o" \
    "${VISION_OBJS[@]+"${VISION_OBJS[@]}"}" "${post_flags[@]}" -o "$OUT/eureka-creative-serve"
  wait_jobs
}

echo "=== Building Eureka Creative Engine v18 [EC_BACKEND=$EC_BACKEND, jobs=$EC_JOBS] in $OUT ==="

# 1. Shared Pure C11 Runtime, Server, ComfyUI Graph, Tokenizers, Safetensors & Media
C_FLAGS=(-std=c11 -O3 -Wall -Wextra -Wno-unused-parameter -I"$SRC")
C_SRCS=(ec_safetensors ec_cowrie ec_wshard ec_flow ec_media ec_nvenc ec_storage ec_bpe ec_unigram ec_recipes)
C_OBJS=()
for cf in "${C_SRCS[@]}"; do
  run_job "$CC" "${C_FLAGS[@]}" -c "$SRC/${cf}.c" -o "$OUT/obj/${cf}.o"
  C_OBJS+=("$OUT/obj/${cf}.o")
done

VISION_OBJS=()
VISION_SRC="$SRC/../vision"
USE_CUDA_VISION=0
if [ "$EC_BACKEND" = "cuda" ] && [ "${EC_NO_CUDA_VISION:-0}" != "1" ] && [ -f "$VISION_SRC/ec_perception_cuda.cu" ]; then
  USE_CUDA_VISION=1
fi
if [ "$USE_CUDA_VISION" = "1" ]; then
  run_job "$CC" "${C_FLAGS[@]}" -DEC_VISION_LINKED=1 -DEC_PERCEPTION_CUDA=1 -I"$VISION_SRC" \
    -c "$SRC/ec_serve.c" -o "$OUT/obj/ec_serve.o"
  for vf in ec_perception ec_sam3 ec_detect; do
    run_job "$CC" "${C_FLAGS[@]}" -DEC_PERCEPTION_CUDA=1 -I"$VISION_SRC" \
      -c "$VISION_SRC/${vf}.c" -o "$OUT/obj/vis_${vf}.o"
    VISION_OBJS+=("$OUT/obj/vis_${vf}.o")
  done
else
  run_job "$CC" "${C_FLAGS[@]}" -c "$SRC/ec_serve.c" -o "$OUT/obj/ec_serve.o"
fi

PORTABLE_CUS=(ec_av_turbo ec_dit ec_vram_pool ec_models ec_lora ec_flux2 ec_zimage ec_acestep ec_trellis2 ec_idol ec_wan22 ec_ltx2)
PORTABLE_OBJS=()
for _cu in "${PORTABLE_CUS[@]}"; do
  PORTABLE_OBJS+=("$OUT/obj/${_cu}.o")
done

if [ "$EC_BACKEND" = "cuda" ]; then
  NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}
  GENC=(-gencode arch=compute_80,code=sm_80
        -gencode arch=compute_86,code=sm_86
        -gencode arch=compute_89,code=sm_89
        -gencode arch=compute_90,code=sm_90
        -gencode arch=compute_120,code=[sm_120,compute_120])

  for kf in ec_kernels ec_ops "${PORTABLE_CUS[@]}" ec_studio ec_bench; do
    run_job "$NVCC" -O3 -std=c++17 -DEC_BACKEND_CUDA=1 "${GENC[@]}" -I"$SRC" \
      -c "$SRC/${kf}.cu" -o "$OUT/obj/${kf}.o"
  done
  if [ "$USE_CUDA_VISION" = "1" ]; then
    run_job "$NVCC" -O3 -std=c++17 -DEC_PERCEPTION_CUDA=1 "${GENC[@]}" -I"$VISION_SRC" -I"$SRC" \
      -c "$VISION_SRC/ec_perception_cuda.cu" -o "$OUT/obj/vis_ec_perception_cuda.o"
    VISION_OBJS+=("$OUT/obj/vis_ec_perception_cuda.o")
  fi
  wait_jobs

  GPU_OBJS=("$OUT/obj/ec_kernels.o" "$OUT/obj/ec_ops.o" "${PORTABLE_OBJS[@]}")
  CUDA_RPATH=(-Xlinker --disable-new-dtags -Xlinker -rpath -Xlinker '$ORIGIN')
  link_creative "$NVCC" -O3 "${GENC[@]}" -cudart static -- "${CUDA_RPATH[@]}" -lm -lrt -lpthread -ldl

elif [ "$EC_BACKEND" = "vulkan" ] || [ "$EC_BACKEND" = "hip" ]; then
  if [ "$EC_BACKEND" = "vulkan" ]; then
    BE_DEF=-DEC_BACKEND_VULKAN=1
    BE_SRC=ec_backend_vulkan
    BE_LIBS=(-lvulkan -lm -lpthread -ldl)
  else
    BE_DEF=-DEC_BACKEND_HIP=1
    BE_SRC=ec_backend_hip
    BE_LIBS=(-lm -lpthread -ldl)
  fi

  run_job "$CC" -std=c11 -O3 -Wall -Wextra -Wno-unused-parameter -fopenmp "$BE_DEF" -I"$SRC" \
    -c "$SRC/backends/${BE_SRC}.c" -o "$OUT/obj/${BE_SRC}.o"

  for mf in "${PORTABLE_CUS[@]}" ec_studio ec_bench; do
    run_job "$CXX" -O3 -std=c++17 -fopenmp "$BE_DEF" -x c++ -I"$SRC" \
      -c "$SRC/${mf}.cu" -o "$OUT/obj/${mf}.o"
  done
  wait_jobs

  GPU_OBJS=("$OUT/obj/${BE_SRC}.o" "${PORTABLE_OBJS[@]}")
  if [ "$(uname -s)" = "Darwin" ]; then
    RPATH_FLAGS=(-Wl,-rpath,@executable_path)
  else
    RPATH_FLAGS=(-Wl,--disable-new-dtags,-rpath,'$ORIGIN')
  fi
  link_creative "$CXX" -O3 -fopenmp -- "${RPATH_FLAGS[@]}" "${BE_LIBS[@]}"

elif [ "$EC_BACKEND" = "metal" ]; then
  CLANGXX=${CLANGXX:-clang++}
  OMP_FLAGS=()
  if [ "${EC_DARWIN_OMP:-0}" = "1" ] && [ -d /opt/homebrew/opt/libomp/lib ]; then
    OMP_FLAGS=(-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -lomp)
  fi

  if command -v xcrun >/dev/null 2>&1 && xcrun -sdk macosx metal -v >/dev/null 2>&1; then
    METAL_STD=""
    for cand_std in metal4.1 metal4.0 metal3.2 metal3.1 metal3.0 metal2.4; do
      if xcrun -sdk macosx metal -std="$cand_std" -O3 -c "$SRC/backends/ec_creative.metal" -o "$OUT/obj/ec_creative.air" 2>/dev/null; then
        METAL_STD="$cand_std"
        break
      fi
    done
    if [ -n "$METAL_STD" ]; then
      xcrun -sdk macosx metallib "$OUT/obj/ec_creative.air" -o "$OUT/ec_creative.metallib"
      echo "  [metal] compiled ec_creative.metallib (-std=$METAL_STD)"
    else
      cp "$SRC/backends/ec_creative.metal" "$OUT/ec_creative.metal"
    fi
  else
    cp "$SRC/backends/ec_creative.metal" "$OUT/ec_creative.metal"
  fi

  run_job "$CLANGXX" -O3 -std=c++17 -fobjc-arc -DEC_BACKEND_METAL=1 \
    -DEC_METAL_SHADER_SRC_PATH="\"$SRC/backends/ec_creative.metal\"" \
    "${OMP_FLAGS[@]+"${OMP_FLAGS[@]}"}" -I"$SRC" \
    -c "$SRC/backends/ec_backend_metal.mm" -o "$OUT/obj/ec_backend_metal.o"

  for mf in "${PORTABLE_CUS[@]}" ec_studio ec_bench; do
    run_job "$CLANGXX" -O3 -std=c++17 -DEC_BACKEND_METAL=1 -Wno-unknown-pragmas \
      "${OMP_FLAGS[@]+"${OMP_FLAGS[@]}"}" -x c++ -I"$SRC" \
      -c "$SRC/${mf}.cu" -o "$OUT/obj/${mf}.o"
  done
  wait_jobs

  GPU_OBJS=("$OUT/obj/ec_backend_metal.o" "${PORTABLE_OBJS[@]}")
  link_creative "$CLANGXX" -O3 "${OMP_FLAGS[@]+"${OMP_FLAGS[@]}"}" -- \
    -Wl,-rpath,@executable_path -framework Metal -framework Foundation -lm -lpthread -ldl
else
  echo "Unknown EC_BACKEND=$EC_BACKEND (expected cuda, vulkan, hip, or metal)" >&2
  exit 1
fi

SIZE_FN() { stat -c%s "$1" 2>/dev/null || stat -f%z "$1"; }
echo "=== Built [$EC_BACKEND] $OUT/ec-bench ($(SIZE_FN "$OUT/ec-bench") bytes) ==="
echo "=== Built [$EC_BACKEND] $OUT/eureka-creative-serve ($(SIZE_FN "$OUT/eureka-creative-serve") bytes) ==="
