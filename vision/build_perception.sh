#!/usr/bin/env bash
# Scratch-only Unified Build for Eureka Native Perception Runtime (SAM 3 + Unified Detectors + Depth)
# Zero Python, zero PyTorch, zero ONNX Runtime, zero cuBLAS/cuDNN.
# Modes:
#   EC_BACKEND=cuda   (NVIDIA CUDA sm_75..sm_120 + CPU reference parity, 0 B ptxas spills)
#   EC_BACKEND=vulkan (Cross-vendor Vulkan 1.2/1.3 SPIR-V 1.3 compute — NVIDIA/AMD/Intel/Lavapipe)
#   EC_BACKEND=metal  (Apple Silicon Metal 3.1/4 simdgroup_matrix on macOS Darwin)
#   EC_BACKEND=cpu    (Portable pure-C11 CPU/HAL build — Linux/macOS/Windows)
#   EC_SAN=1          (Clang ASan + UBSan build for memory-safety gate)
#   PTXAS_V=1         (Print & assert 0 B spill stores/loads across all GPU arches)
set -euo pipefail

SRC="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SRC/.." && pwd)"
CREATIVE="$ROOT/creative"

EC_BACKEND="${EC_BACKEND:-$(command -v nvcc >/dev/null 2>&1 && echo cuda || echo cpu)}"
EC_SAN="${EC_SAN:-0}"
PTXAS_V="${PTXAS_V:-0}"
OUT="${1:-${OUT:-/var/tmp/eureka-swarm-build/vision-sam3-det/${EC_BACKEND}}}"
mkdir -p "$OUT/obj" "$OUT/fixtures" "$OUT/receipts"

CC="${CC:-clang}"
if ! command -v "$CC" >/dev/null 2>&1; then CC=gcc; fi

C_FLAGS=(-std=c11 -Wall -Wextra -Werror -I"$SRC" -I"$CREATIVE")
LD_EXTRA=(-lm)
if [ "$(uname -s)" = "Linux" ]; then
  LD_EXTRA+=(-lpthread -ldl -lrt)
else
  LD_EXTRA+=(-lpthread)
fi

if [ "$EC_SAN" = "1" ]; then
  C_FLAGS+=(-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all)
  LD_EXTRA+=(-fsanitize=address,undefined -fno-sanitize-recover=all)
  EC_BACKEND="cpu"
else
  C_FLAGS+=(-O3)
fi

if [ "$EC_BACKEND" = "cuda" ]; then
  C_FLAGS+=(-DEC_PERCEPTION_CUDA=1)
elif [ "$EC_BACKEND" = "vulkan" ]; then
  C_FLAGS+=(-DEC_PERCEPTION_VULKAN=1)
elif [ "$EC_BACKEND" = "metal" ]; then
  C_FLAGS+=(-DEC_PERCEPTION_METAL=1)
fi

echo "=== Building Eureka Native Perception [backend=$EC_BACKEND san=$EC_SAN cc=$CC] -> $OUT ==="

# Shared creative pure-C modules (zero duplication: safetensors mmap + PNG exporter)
"$CC" -std=c11 -O3 -Wall -Wextra -I"$CREATIVE" $([ "$EC_SAN" = "1" ] && echo "-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all") \
  -c "$CREATIVE/ec_safetensors.c" -o "$OUT/obj/ec_safetensors.o"
"$CC" -std=c11 -O3 -Wall -Wextra -I"$CREATIVE" $([ "$EC_SAN" = "1" ] && echo "-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all") \
  -c "$CREATIVE/ec_media.c" -o "$OUT/obj/ec_media.o"

# Vision perception core + SAM 3 + Unified Detectors + CLI + Self-Test
for f in ec_perception ec_sam3 ec_detect ec_perception_cli ec_perception_test; do
  "$CC" "${C_FLAGS[@]}" -c "$SRC/${f}.c" -o "$OUT/obj/${f}.o"
done

COMMON_OBJS=(
  "$OUT/obj/ec_safetensors.o"
  "$OUT/obj/ec_media.o"
  "$OUT/obj/ec_perception.o"
  "$OUT/obj/ec_sam3.o"
  "$OUT/obj/ec_detect.o"
)

if [ "$EC_BACKEND" = "cuda" ]; then
  NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
  GENC=(
    -gencode arch=compute_75,code=sm_75
    -gencode arch=compute_80,code=sm_80
    -gencode arch=compute_86,code=sm_86
    -gencode arch=compute_89,code=sm_89
    -gencode arch=compute_90,code=sm_90
    -gencode arch=compute_120,code=[sm_120,compute_120]
  )
  NV_FLAGS=(-O3 -std=c++17 -DEC_PERCEPTION_CUDA=1 -I"$SRC" -I"$CREATIVE" "${GENC[@]}")
  if [ "$PTXAS_V" = "1" ]; then
    NV_FLAGS+=(-Xptxas=-v)
    "$NVCC" "${NV_FLAGS[@]}" -c "$SRC/ec_perception_cuda.cu" -o "$OUT/obj/ec_perception_cuda.o" \
      2>&1 | tee "$OUT/ptxas.log"
    if grep -E "spill stores|spill loads" "$OUT/ptxas.log" | grep -vq "0 bytes spill stores, 0 bytes spill loads"; then
      echo "ERROR: non-zero register spills detected in ec_perception_cuda.cu!" >&2
      exit 1
    fi
    echo "  [ptxas] VERIFIED: 0 bytes spill stores, 0 bytes spill loads across sm_75..sm_120!"
  else
    "$NVCC" "${NV_FLAGS[@]}" -c "$SRC/ec_perception_cuda.cu" -o "$OUT/obj/ec_perception_cuda.o"
  fi

  "$NVCC" -O3 "${GENC[@]}" -cudart static \
    "${COMMON_OBJS[@]}" "$OUT/obj/ec_perception_cuda.o" "$OUT/obj/ec_perception_test.o" \
    "${LD_EXTRA[@]}" -o "$OUT/ec-perception-test"
  "$NVCC" -O3 "${GENC[@]}" -cudart static \
    "${COMMON_OBJS[@]}" "$OUT/obj/ec_perception_cuda.o" "$OUT/obj/ec_perception_cli.o" \
    "${LD_EXTRA[@]}" -o "$OUT/ec-perception-cli"
elif [ "$EC_BACKEND" = "vulkan" ]; then
  "$CC" "${C_FLAGS[@]}" -c "$SRC/ec_perception_vk.c" -o "$OUT/obj/ec_perception_vk.o"
  "$CC" "${COMMON_OBJS[@]}" "$OUT/obj/ec_perception_vk.o" "$OUT/obj/ec_perception_test.o" "${LD_EXTRA[@]}" -o "$OUT/ec-perception-test"
  "$CC" "${COMMON_OBJS[@]}" "$OUT/obj/ec_perception_vk.o" "$OUT/obj/ec_perception_cli.o"  "${LD_EXTRA[@]}" -o "$OUT/ec-perception-cli"
elif [ "$EC_BACKEND" = "metal" ]; then
  if command -v xcrun >/dev/null 2>&1 && xcrun -sdk macosx metal -v >/dev/null 2>&1; then
    METAL_STD=""
    for cand_std in metal4.1 metal4.0 metal3.2 metal3.1 metal3.0; do
      if xcrun -sdk macosx metal -std="$cand_std" -O3 -c "$SRC/ec_perception.metal" -o "$OUT/obj/ec_perception.air" 2>/dev/null; then
        METAL_STD="$cand_std"
        break
      fi
    done
    if [ -n "$METAL_STD" ]; then
      xcrun -sdk macosx metallib "$OUT/obj/ec_perception.air" -o "$OUT/ec_perception.metallib"
      echo "  [metal] compiled ec_perception.metallib (-std=$METAL_STD)"
    else
      cp -f "$SRC/ec_perception.metal" "$OUT/ec_perception.metal"
    fi
  else
    cp -f "$SRC/ec_perception.metal" "$OUT/ec_perception.metal"
  fi
  clang++ -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Werror -DEC_PERCEPTION_METAL=1 -I"$SRC" -I"$CREATIVE" \
    -c "$SRC/ec_perception_metal.mm" -o "$OUT/obj/ec_perception_metal.o"
  clang++ "${COMMON_OBJS[@]}" "$OUT/obj/ec_perception_metal.o" "$OUT/obj/ec_perception_test.o" \
    -framework Metal -framework Foundation "${LD_EXTRA[@]}" -o "$OUT/ec-perception-test"
  clang++ "${COMMON_OBJS[@]}" "$OUT/obj/ec_perception_metal.o" "$OUT/obj/ec_perception_cli.o" \
    -framework Metal -framework Foundation "${LD_EXTRA[@]}" -o "$OUT/ec-perception-cli"
else
  "$CC" "${COMMON_OBJS[@]}" "$OUT/obj/ec_perception_test.o" "${LD_EXTRA[@]}" -o "$OUT/ec-perception-test"
  "$CC" "${COMMON_OBJS[@]}" "$OUT/obj/ec_perception_cli.o"  "${LD_EXTRA[@]}" -o "$OUT/ec-perception-cli"
fi

ls -lh "$OUT/ec-perception-test" "$OUT/ec-perception-cli"
