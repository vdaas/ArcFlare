#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WASM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_ST="${WASM_DIR}/build-st"
BUILD_MT="${WASM_DIR}/build-mt"
DIST_DIR="${WASM_DIR}/dist"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

if ! command -v emcmake >/dev/null 2>&1; then
  echo "error: emcmake not found. Install Emscripten or run inside 'nix shell nixpkgs#emscripten'." >&2
  exit 1
fi

echo "==> Configuring single-threaded WASM build (SIMD128)"
emcmake cmake -S "${WASM_DIR}" -B "${BUILD_ST}" -DCMAKE_BUILD_TYPE=Release -DARCFLARE_WASM_PTHREADS=OFF
echo "==> Building single-threaded WASM target"
cmake --build "${BUILD_ST}" -j"${JOBS}"

echo "==> Configuring pthreads WASM build (SIMD128 + SharedArrayBuffer)"
emcmake cmake -S "${WASM_DIR}" -B "${BUILD_MT}" -DCMAKE_BUILD_TYPE=Release -DARCFLARE_WASM_PTHREADS=ON
echo "==> Building pthreads WASM target"
cmake --build "${BUILD_MT}" -j"${JOBS}"

mkdir -p "${DIST_DIR}/wasm" "${DIST_DIR}/wasm-threads"
cp "${BUILD_ST}/arcflare.mjs" "${BUILD_ST}/arcflare.wasm" "${DIST_DIR}/wasm/"
cp "${BUILD_MT}/arcflare-threads.mjs" "${BUILD_MT}/arcflare-threads.wasm" "${DIST_DIR}/wasm-threads/"
if [ -f "${BUILD_MT}/arcflare-threads.worker.js" ]; then
  cp "${BUILD_MT}/arcflare-threads.worker.js" "${DIST_DIR}/wasm-threads/"
fi

if [ -f "${WASM_DIR}/../../LICENSE" ]; then
  cp "${WASM_DIR}/../../LICENSE" "${WASM_DIR}/LICENSE"
fi

if [ -x "${WASM_DIR}/node_modules/.bin/tsc" ]; then
  echo "==> Compiling TypeScript wrapper (local tsc)"
  "${WASM_DIR}/node_modules/.bin/tsc" -p "${WASM_DIR}/tsconfig.json"
elif [ -x "${WASM_DIR}/../../node_modules/.bin/tsc" ]; then
  echo "==> Compiling TypeScript wrapper (repo-root tsc)"
  "${WASM_DIR}/../../node_modules/.bin/tsc" -p "${WASM_DIR}/tsconfig.json"
elif command -v tsc >/dev/null 2>&1; then
  echo "==> Compiling TypeScript wrapper"
  tsc -p "${WASM_DIR}/tsconfig.json"
else
  echo "error: tsc not found; install TypeScript (e.g. 'npm install --no-save --ignore-scripts typescript@5.8.3') to compile sdks/wasm." >&2
  exit 1
fi

ls -lh "${DIST_DIR}/wasm/" "${DIST_DIR}/wasm-threads/"
