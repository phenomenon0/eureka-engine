#!/usr/bin/env bash
# host/llb_host.c must compile with no CUDA header: a stub backend + stub runtime decls only.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cc=${CC:-clang}
if ! command -v "$cc" >/dev/null 2>&1; then
  if [ -x /usr/lib64/rocm/llvm/bin/clang-19 ]; then
    cc=/usr/lib64/rocm/llvm/bin/clang-19
  fi
fi
printf '#define BEND_CUDA 1\n#define LLB_WARP_FID 1\n#include "%s/tools/step2a_stub.h"\n#include "%s"\n' "$root" "${1:-$root/host/llb_host.c}" \
  | "$cc" -I"$root/host" -fsyntax-only -Wall -Wno-unused-function -x c - && echo "neutral: ok"
