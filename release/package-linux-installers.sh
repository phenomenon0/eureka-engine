#!/usr/bin/env bash
# release/package-linux-installers.sh — Build native .deb (Debian/Ubuntu), .rpm (Fedora/RHEL/openSUSE),
# and portable .tar.gz packages for Eureka Engine from a staged Linux tier directory.
# Scratch-only: all build artifacts stay in OUT (outside the source tree).
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
TIER="vulkan"
VERSION="0.6.0-beta"
STAGE_DIR=""
EUREKA_BIN=""
TRAY_BIN=""
OUT="/var/tmp/eureka-linux-pkg"

usage() {
  cat <<EOF
Usage: $0 --stage-dir DIR --eureka BIN [--tray BIN] [--tier cuda|vulkan|cpu] [--version VER] [--out DIR]
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --stage-dir) STAGE_DIR="$2"; shift 2 ;;
    --eureka)    EUREKA_BIN="$2"; shift 2 ;;
    --tray)      TRAY_BIN="$2"; shift 2 ;;
    --tier)      TIER="$2"; shift 2 ;;
    --version)   VERSION="$2"; shift 2 ;;
    --out)       OUT="$2"; shift 2 ;;
    -h|--help)   usage; exit 0 ;;
    *) echo "package-linux-installers.sh: unknown arg: $1" >&2; exit 2 ;;
  esac
done

[ -d "$STAGE_DIR" ] || { echo "error: --stage-dir not found: $STAGE_DIR" >&2; exit 1; }
[ -x "$EUREKA_BIN" ] || { echo "error: --eureka binary not executable: $EUREKA_BIN" >&2; exit 1; }

case "$OUT" in
  "$ROOT"|"$ROOT"/*)
    echo "error: --out ($OUT) must be outside source tree ($ROOT)" >&2
    exit 1 ;;
esac

VER_CLEAN="${VERSION#v}"
# Debian & RPM version normalization: 0.6.0-beta -> 0.6.0~beta (sorts cleanly before 0.6.0)
PKG_VER="${VER_CLEAN//-/\~}"
ARCH_UNAME=$(uname -m)
case "$ARCH_UNAME" in
  x86_64)  DEB_ARCH="amd64"; RPM_ARCH="x86_64" ;;
  aarch64) DEB_ARCH="arm64"; RPM_ARCH="aarch64" ;;
  *) echo "error: unsupported arch: $ARCH_UNAME" >&2; exit 1 ;;
esac

WORK="$OUT/work-${TIER}"
DIST="$OUT/dist"
rm -rf "$WORK"
mkdir -p "$WORK" "$DIST"

# 1. Assemble unified payload directory
PAYLOAD="$WORK/payload"
mkdir -p "$PAYLOAD"
cp -a "$STAGE_DIR"/. "$PAYLOAD/"
install -m 0755 "$EUREKA_BIN" "$PAYLOAD/eureka"
if [ -n "$TRAY_BIN" ] && [ -x "$TRAY_BIN" ]; then
  install -m 0755 "$TRAY_BIN" "$PAYLOAD/eureka-tray"
fi
install -m 0644 "$ROOT/LICENSE" "$PAYLOAD/LICENSE"
# Strip host-specific NVRTC caches if any sneaked in
rm -f "$PAYLOAD"/*.gpu

# 2. Portable .tar.gz (backwards-compatible with install.sh)
TARBALL="$DIST/eureka-linux-${ARCH_UNAME}-${TIER}-${VER_CLEAN}.tar.gz"
tar -C "$PAYLOAD" -czf "$TARBALL" .
echo "Built portable archive: $TARBALL ($(du -h "$TARBALL" | cut -f1))"

TIER_LABEL="Vulkan & CPU"
TIER_DESC="Cross-vendor Vulkan 1.3 (AMD, Intel, NVIDIA) and CPU local AI runtime"
if [ "$TIER" = "cuda" ]; then
  TIER_LABEL="NVIDIA CUDA"
  TIER_DESC="Full NVIDIA CUDA local AI runtime (LLMs, Vision, Voice, Creative Studio)"
elif [ "$TIER" = "cpu" ]; then
  TIER_LABEL="CPU"
  TIER_DESC="Pure SIMD CPU local AI runtime"
fi

# 3. Debian / Ubuntu .deb package
if command -v dpkg-deb >/dev/null 2>&1; then
  DEB_ROOT="$WORK/deb"
  mkdir -p \
    "$DEB_ROOT/DEBIAN" \
    "$DEB_ROOT/usr/lib/eureka-engine" \
    "$DEB_ROOT/usr/bin" \
    "$DEB_ROOT/usr/share/applications" \
    "$DEB_ROOT/usr/share/icons/hicolor/scalable/apps" \
    "$DEB_ROOT/usr/share/doc/eureka-engine"

  cp -a "$PAYLOAD"/. "$DEB_ROOT/usr/lib/eureka-engine/"
  ln -sf /usr/lib/eureka-engine/eureka "$DEB_ROOT/usr/bin/eureka"
  if [ -x "$DEB_ROOT/usr/lib/eureka-engine/eureka-tray" ]; then
    ln -sf /usr/lib/eureka-engine/eureka-tray "$DEB_ROOT/usr/bin/eureka-tray"
  fi
  install -m 0644 "$ROOT/web/favicon.svg" "$DEB_ROOT/usr/share/icons/hicolor/scalable/apps/eureka-engine.svg"
  install -m 0644 "$ROOT/LICENSE" "$DEB_ROOT/usr/share/doc/eureka-engine/LICENSE"

  cat > "$DEB_ROOT/usr/share/applications/eureka-engine.desktop" <<'DESKEOF'
[Desktop Entry]
Type=Application
Name=Eureka Engine
Comment=Private AI on your computer — Chat, Voice, Photos, Image, Video & Music
Exec=/usr/bin/eureka-tray
Icon=eureka-engine
Terminal=false
Categories=Development;Utility;ArtificialIntelligence;
MimeType=x-scheme-handler/eureka;
StartupNotify=false
DESKEOF

  INSTALLED_KB=$(du -sk "$DEB_ROOT/usr" | awk '{print $1}')
  cat > "$DEB_ROOT/DEBIAN/control" <<CTRLEOF
Package: eureka-engine
Version: ${PKG_VER}-1
Section: utils
Priority: optional
Architecture: ${DEB_ARCH}
Installed-Size: ${INSTALLED_KB}
Maintainer: OmenWorks <support@omenworks.dev>
Homepage: https://omenworks.dev/downloads
Depends: libc6, libopenblas0 | libopenblas0-pthread | libopenblas0-openmp
Recommends: libgtk-3-0, libcurl4 | libcurl4t64, libvulkan1
Description: Eureka Engine (${TIER_LABEL}) — Private local AI runtime
 ${TIER_DESC}.
 Run private chat, voice, vision, and creative models directly on your
 computer with zero Python setup and 0 GB idle GPU memory.
 Run 'eureka quickstart' after install to test with the small 0.8B + Phonon pack.
CTRLEOF

  cat > "$DEB_ROOT/DEBIAN/postinst" <<'POSTEOF'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
fi
echo ""
echo "Eureka Engine installed! Quick 1-minute starter test:"
echo "  eureka quickstart   # downloads small 0.8B chat + Phonon voice test pack (~600 MB)"
echo "  eureka serve        # opens Eureka on http://localhost:9932"
POSTEOF
  chmod 0755 "$DEB_ROOT/DEBIAN/postinst"

  cat > "$DEB_ROOT/DEBIAN/postrm" <<'RMEOF'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
RMEOF
  chmod 0755 "$DEB_ROOT/DEBIAN/postrm"

  DEB_OUT="$DIST/eureka-engine-${VER_CLEAN}-linux-${ARCH_UNAME}-${TIER}.deb"
  dpkg-deb --root-owner-group --build "$DEB_ROOT" "$DEB_OUT" >/dev/null
  echo "Built Debian/Ubuntu package: $DEB_OUT ($(du -h "$DEB_OUT" | cut -f1))"
else
  echo "warning: dpkg-deb not found; skipping .deb package" >&2
fi

# 4. Fedora / RHEL / openSUSE .rpm package
if command -v rpmbuild >/dev/null 2>&1; then
  RPM_TOP="$WORK/rpmbuild"
  mkdir -p "$RPM_TOP"/{BUILD,RPMS,SOURCES,SPECS,SRPMS}
  SPEC="$RPM_TOP/SPECS/eureka-engine.spec"

  cat > "$SPEC" <<SPECEOF
%define _build_id_links none
%define debug_package %{nil}
%global __brp_strip %{nil}
%global __brp_check_rpaths %{nil}

Name:           eureka-engine
Version:        ${PKG_VER}
Release:        1
Summary:        Eureka Engine (${TIER_LABEL}) — Private local AI runtime
License:        Apache-2.0
URL:            https://omenworks.dev/downloads
AutoReqProv:    no
Requires:       openblas
Recommends:     gtk3, libcurl, vulkan-loader

%description
${TIER_DESC}.
Run private chat, voice, vision, and creative models directly on your
computer with zero Python setup and 0 GB idle GPU memory.
Run 'eureka quickstart' after install to test with the small 0.8B + Phonon pack.

%install
mkdir -p %{buildroot}/usr/lib/eureka-engine
mkdir -p %{buildroot}/usr/bin
mkdir -p %{buildroot}/usr/share/applications
mkdir -p %{buildroot}/usr/share/icons/hicolor/scalable/apps
mkdir -p %{buildroot}/usr/share/licenses/eureka-engine
cp -a "${PAYLOAD}"/. %{buildroot}/usr/lib/eureka-engine/
ln -sf /usr/lib/eureka-engine/eureka %{buildroot}/usr/bin/eureka
if [ -x %{buildroot}/usr/lib/eureka-engine/eureka-tray ]; then
  ln -sf /usr/lib/eureka-engine/eureka-tray %{buildroot}/usr/bin/eureka-tray
fi
install -m 0644 "${ROOT}/web/favicon.svg" %{buildroot}/usr/share/icons/hicolor/scalable/apps/eureka-engine.svg
install -m 0644 "${ROOT}/LICENSE" %{buildroot}/usr/share/licenses/eureka-engine/LICENSE
cat > %{buildroot}/usr/share/applications/eureka-engine.desktop <<'DESKEOF'
[Desktop Entry]
Type=Application
Name=Eureka Engine
Comment=Private AI on your computer — Chat, Voice, Photos, Image, Video & Music
Exec=/usr/bin/eureka-tray
Icon=eureka-engine
Terminal=false
Categories=Development;Utility;ArtificialIntelligence;
MimeType=x-scheme-handler/eureka;
StartupNotify=false
DESKEOF

%post
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
echo ""
echo "Eureka Engine installed! Quick 1-minute starter test:"
echo "  eureka quickstart   # downloads small 0.8B chat + Phonon voice test pack (~600 MB)"
echo "  eureka serve        # opens Eureka on http://localhost:9932"

%postun
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi

%files
%license /usr/share/licenses/eureka-engine/LICENSE
/usr/lib/eureka-engine
/usr/bin/eureka
%if 0%(test -x "${PAYLOAD}/eureka-tray" && echo 1 || echo 0)
/usr/bin/eureka-tray
%endif
/usr/share/applications/eureka-engine.desktop
/usr/share/icons/hicolor/scalable/apps/eureka-engine.svg
SPECEOF

  rpmbuild -bb --define "_topdir $RPM_TOP" --target "$RPM_ARCH" "$SPEC" >/dev/null
  BUILT_RPM=$(find "$RPM_TOP/RPMS" -name '*.rpm' | head -n1)
  [ -n "$BUILT_RPM" ] && [ -f "$BUILT_RPM" ] || { echo "error: rpmbuild produced no rpm" >&2; exit 1; }
  RPM_OUT="$DIST/eureka-engine-${VER_CLEAN}-linux-${ARCH_UNAME}-${TIER}.rpm"
  cp -f "$BUILT_RPM" "$RPM_OUT"
  echo "Built Fedora/RHEL RPM package: $RPM_OUT ($(du -h "$RPM_OUT" | cut -f1))"
else
  echo "warning: rpmbuild not found; skipping .rpm package" >&2
fi
