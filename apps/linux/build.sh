#!/usr/bin/env bash
# Build native Linux system tray binary (`eureka-tray`) into scratch OUT.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OUT=${OUT:-/var/tmp/eureka-platform-build/linux-tray}
mkdir -p "$OUT"
export TMPDIR="${TMPDIR:-$OUT}"
CFLAGS=$(pkg-config --cflags gtk+-3.0 libcurl)
LIBS=$(pkg-config --libs gtk+-3.0 libcurl)
${CC:-gcc} -std=c11 -O2 -Wall -Wextra "$ROOT/eureka_tray.c" $CFLAGS $LIBS -o "$OUT/eureka-tray"
strip "$OUT/eureka-tray" 2>/dev/null || true
ls -lh "$OUT/eureka-tray"
