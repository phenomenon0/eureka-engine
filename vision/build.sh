#!/usr/bin/env bash
# build $OUT/cudavis-cli (FUS-A: 4B + 9B towers, D 64 / 72): host C -ffp-contract=off, kernels -fmad=false.
# Supports Turing sm_75 + Ampere sm_80/sm_86 + Ada sm_89; scratch-only output dir by default ($OUT).
set -euo pipefail
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/cudavis-build}"
mkdir -p "$OUT"
CF="-std=c11 -D_GNU_SOURCE -O3 -ffp-contract=off -Wall -Wno-unused-function -I$SRC_DIR -I$SRC_DIR/../host"
GENCODES=(
  -gencode arch=compute_75,code=sm_75
  -gencode arch=compute_80,code=sm_80
  -gencode arch=compute_86,code=sm_86
  -gencode arch=compute_89,code=sm_89
)
gcc $CF -c "$SRC_DIR/vpre.c" -o "$OUT/vpre.o" -w
gcc $CF -c "$SRC_DIR/vmm.c" -o "$OUT/vmm.o"
gcc $CF -c "$SRC_DIR/cudavis_cli.c" -o "$OUT/cli.o"
if [[ "${NO_CUBLAS:-0}" == "1" ]]; then
  nvcc -O3 -fmad=false "${GENCODES[@]}" -std=c++17 -DVITC_NO_CUBLAS -Xcompiler -ffp-contract=off -I"$SRC_DIR" -I"$SRC_DIR/../host" -c "$SRC_DIR/vitc.cu" -o "$OUT/vitc.o"
  nvcc "${GENCODES[@]}" -cudart static "$OUT/cli.o" "$OUT/vitc.o" "$OUT/vpre.o" "$OUT/vmm.o" -lm -lpthread -ldl -lrt -o "$OUT/cudavis-cli"
else
  nvcc -O3 -fmad=false "${GENCODES[@]}" -std=c++17 -Xcompiler -ffp-contract=off -I"$SRC_DIR" -I"$SRC_DIR/../host" -c "$SRC_DIR/vitc.cu" -o "$OUT/vitc.o"
  nvcc "${GENCODES[@]}" "$OUT/cli.o" "$OUT/vitc.o" "$OUT/vpre.o" "$OUT/vmm.o" -lcublas -lm -lpthread -o "$OUT/cudavis-cli"
fi
ls -la "$OUT/cudavis-cli"
