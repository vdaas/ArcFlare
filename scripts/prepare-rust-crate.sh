#!/bin/sh
set -eu

REPO_ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
VENDOR_DIR="${REPO_ROOT}/sdks/rust/arcflare-sys/vendor"

if [ "${1:-}" = "--clean" ]; then
  rm -rf -- "${VENDOR_DIR}"
  exit 0
fi

if [ "$#" -ne 0 ]; then
  echo "Usage: $0 [--clean]" >&2
  exit 2
fi

rm -rf -- "${VENDOR_DIR}"
mkdir -p "${VENDOR_DIR}/cmake" "${VENDOR_DIR}/sdks/c"

cp "${REPO_ROOT}/cmake/ArcFlareSources.cmake" "${VENDOR_DIR}/cmake/ArcFlareSources.cmake"
cp -R "${REPO_ROOT}/include" "${VENDOR_DIR}/include"
cp -R "${REPO_ROOT}/src" "${VENDOR_DIR}/src"
cp "${REPO_ROOT}/sdks/c/CMakeLists.txt" "${VENDOR_DIR}/sdks/c/CMakeLists.txt"
cp -R "${REPO_ROOT}/sdks/c/include" "${VENDOR_DIR}/sdks/c/include"
cp -R "${REPO_ROOT}/sdks/c/src" "${VENDOR_DIR}/sdks/c/src"
