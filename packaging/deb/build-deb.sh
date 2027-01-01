#!/bin/sh
set -eu

if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
  echo "Usage: $0 <version> <install-prefix-dir> <output-dir> [arch]" >&2
  exit 2
fi

VER="${1#v}"
PREFIX_DIR="$2"
OUT_DIR="$3"
ARCH="${4:-amd64}"

REPO_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf -- "${STAGE}"' EXIT

mkdir -p "${STAGE}/DEBIAN" "${STAGE}/usr/share/doc/arcflare" "${OUT_DIR}"
cp -a "${PREFIX_DIR}/." "${STAGE}/usr/"
cp "${REPO_ROOT}/LICENSE" "${STAGE}/usr/share/doc/arcflare/copyright"

cat >"${STAGE}/DEBIAN/control" <<EOF
Package: arcflare
Version: ${VER}-1
Section: libs
Priority: optional
Architecture: ${ARCH}
Maintainer: Yusuke Kato <kpango@vdaas.org>
Depends: libstdc++6, libomp5 | libgomp1, libhdf5-103-1t64 | libhdf5-103-1 | libhdf5-310
Homepage: https://github.com/vdaas/ArcFlare
Description: High-performance C++23 SIMD quantized graph ANN search library and CLI
EOF

dpkg-deb --build --root-owner-group "${STAGE}" "${OUT_DIR}/arcflare_${VER}-1_${ARCH}.deb"
