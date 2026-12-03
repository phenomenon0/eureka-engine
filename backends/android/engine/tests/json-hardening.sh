#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=$(cd -- "$here/../../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cc -D_POSIX_C_SOURCE=200809L -std=c11 -I "$ROOT/tools/clef3" "$here/tests/json-hardening.c" "$ROOT/tools/clef3/json.c" -lm -o "$work/test"
"$work/test"
