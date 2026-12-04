#!/bin/sh
# Eureka Engine one-line installer (Linux & macOS).
#   curl -LsSf https://omenworks.dev/eureka-engine/install.sh | sh
#   curl -LsSf https://omenworks.dev/eureka-engine/install.sh | sh -s -- --cli-only
#   sh install.sh [--variant auto|cuda|vulkan|cpu] [--cli-only] [--dry-run]
#
# Detects OS/arch/GPU, fetches manifest.json, verifies SHA-256 BEFORE unpacking,
# installs under ~/.local/share/eureka and links ~/.local/bin/eureka (+ eureka-tray unless --cli-only).
set -eu

dry=0
cli_only=0
variant="${EUREKA_VARIANT:-auto}"
usage() {
  echo "usage: sh install.sh [--variant auto|cuda|vulkan|cpu] [--cli-only|--headless] [--dry-run]"
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run) dry=1; shift ;;
    --cli-only|--headless) cli_only=1; shift ;;
    --variant) [ "$#" -ge 2 ] || { usage >&2; exit 2; }; variant="$2"; shift 2 ;;
    --variant=*) variant="${1#--variant=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

die() { echo "eureka-install: $*" >&2; exit 1; }
say() { echo "$*"; }

os="${EUREKA_UNAME_S:-$(uname -s)}"
arch="${EUREKA_UNAME_M:-$(uname -m)}"

if [ "$variant" = "auto" ]; then
  if [ "$os" = "Darwin" ]; then
    variant="metal"
  elif command -v nvidia-smi >/dev/null 2>&1; then
    variant="cuda"
  elif command -v vulkaninfo >/dev/null 2>&1; then
    variant="vulkan"
  else
    variant="cpu"
  fi
fi

case "$os/$arch" in
  Linux/x86_64)
    plat="linux-x86_64-$variant"
    ;;
  Darwin/arm64)
    plat="macos-arm64-metal"
    ;;
  Darwin/*)
    die "Intel macOS ($arch) is not prebuilt; Apple Silicon (arm64) is supported."
    ;;
  MINGW*|MSYS*|CYGWIN*|Windows*)
    die "On Windows, run PowerShell: irm https://omenworks.dev/eureka-engine/install.ps1 | iex"
    ;;
  *)
    die "unsupported platform: $os/$arch"
    ;;
esac

manifest="${EUREKA_MANIFEST:-https://github.com/phenomenon0/eureka-engine/releases/latest/download/manifest.json}"
dest="${EUREKA_PREFIX:-$HOME/.local/share/eureka}"
bin="${EUREKA_BIN:-$HOME/.local/bin}"

say "Eureka Engine Installer"
say "  platform : $plat ($os/$arch)"
say "  mode     : $([ "$cli_only" = "1" ] && echo "engine + CLI only (headless)" || echo "engine + CLI + tray")"
say "  manifest : $manifest"
say "  prefix   : $dest"
say "  bin      : $bin/eureka"

if [ "$dry" = "1" ]; then
  say "  status   : dry-run ok (nothing downloaded or modified)"
  exit 0
fi

command -v curl >/dev/null 2>&1 || die "curl is required"
if command -v sha256sum >/dev/null 2>&1; then
  shacmd="sha256sum"
elif command -v shasum >/dev/null 2>&1; then
  shacmd="shasum -a 256"
else
  die "sha256sum or shasum is required"
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

curl -fsSL "$manifest" -o "$work/manifest.json" || die "failed to download manifest ($manifest)"
field() {
  awk -v p="$plat" -v k="$1" '
    $0 ~ "\"" p "\":[[:space:]]*\\{" { inb=1; next }
    inb && /^[[:space:]]*\}/ { exit }
    inb && $0 ~ "\"" k "\":" {
      v=$0; sub(/^[^:]*:[[:space:]]*/, "", v); sub(/,$/, "", v); gsub(/^"|"$/, "", v); print v; exit
    }' "$work/manifest.json"
}

url=$(field url)
sum=$(field sha256)
ver=$(field version)
missing=$(field missing)
[ -n "$url" ] || die "no prebuilt bundle listed for $plat in manifest${missing:+ ($missing)} — build from source: https://github.com/phenomenon0/eureka-engine"
case "$url" in http://*|https://*) ;; *) url="${manifest%/*}/$url" ;; esac

say "  version  : ${ver:-latest}"
say "  archive  : $url"
curl -fsSL "$url" -o "$work/eureka.tar.gz" || die "download failed: $url"

if [ -n "$sum" ]; then
  got=$($shacmd "$work/eureka.tar.gz" | awk '{print $1}')
  [ "$got" = "$sum" ] || die "SHA-256 mismatch (expected $sum, got $got). Aborting before unpack."
  say "  sha256   : verified"
fi

mkdir -p "$dest" "$bin"
tar -xzf "$work/eureka.tar.gz" -C "$dest"

if [ -x "$dest/eureka" ]; then
  ln -sf "$dest/eureka" "$bin/eureka"
fi
if [ "$cli_only" = "0" ] && [ -x "$dest/eureka-tray" ]; then
  ln -sf "$dest/eureka-tray" "$bin/eureka-tray"
fi

case ":$PATH:" in
  *":$bin:"*) ;;
  *) say "  note     : add $bin to your PATH" ;;
esac

say ""
say "Installed Eureka Engine!"
say "Next steps:"
say "  eureka doctor          # inspect GPU/VRAM & recommended models"
if [ "$cli_only" = "1" ]; then
  say "  eureka serve --no-webui  # start headless OpenAI/Anthropic/Creative API on :9932"
else
  say "  eureka serve           # start unified API + Web UI on http://localhost:9932"
  say "  eureka tray            # launch native system tray"
fi
