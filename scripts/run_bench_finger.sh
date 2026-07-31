#!/usr/bin/env bash
# scripts/run_bench_finger.sh
# Sweep bench for AF_FINGER_GATE_FACTOR across multiple ef values.
# Runs rebuildGraphSelf() once per invocation (expensive — ~minutes for 1M nodes).
#
# Usage:
#   ./scripts/run_bench_finger.sh <idx_dir> <hdf5_path> \
#       [k=10] [n_probe=16] [n_cluster_seeds=128] [rebuild_k=40] [n_threads=4]
#
# EF_LIST can be overridden:  EF_LIST="60 100 150" ./scripts/...
set -euo pipefail

IDX_DIR="${1:?Usage: $0 <idx_dir> <hdf5_path> [k] [n_probe] [ncs] [rebuild_k] [threads]}"
HDF5="${2:?}"
K="${3:-10}"
N_PROBE="${4:-16}"
NCS="${5:-128}"
REBUILD_K="${6:-40}"
THREADS="${7:-4}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_BIN="${SCRIPT_DIR}/../build/tests/bench_finger"

if [[ ! -x "${BENCH_BIN}" ]]; then
    echo "[error] Binary not found: ${BENCH_BIN}" >&2
    echo "        Run: cd <worktree> && cmake -B build . && cmake --build build --target bench_finger" >&2
    exit 1
fi

EF_LIST="${EF_LIST:-60 80 100 130 160 200}"
OUT_DIR="${OUT_DIR:-/tmp/bench_finger}"
mkdir -p "${OUT_DIR}"

echo "# run_bench_finger  idx=${IDX_DIR}  hdf5=${HDF5}"
echo "# k=${K}  n_probe=${N_PROBE}  ncs=${NCS}  rebuild_k=${REBUILD_K}  threads=${THREADS}"
echo "# ef_list=${EF_LIST}"
echo "# NOTE: bench_finger calls rebuildGraphSelf() once per ef value — expect slow startup"
echo

COMBINED="${OUT_DIR}/combined.csv"
echo "ef,variant,factor,recall,qps,p50_us,p99_us" > "${COMBINED}"

for EF in ${EF_LIST}; do
    OUT="${OUT_DIR}/ef${EF}.csv"
    echo "=== ef=${EF} ===" >&2
    # AF_FINGER_GATE_FACTOR must be set so the SearchConfig singleton (initialized
    # inside the first rebuildGraphSelf call) picks up gate_factor >= 0.
    AF_FINGER_GATE_FACTOR=0 \
        "${BENCH_BIN}" "${IDX_DIR}" "${HDF5}" "${K}" "${N_PROBE}" "${EF}" "${NCS}" "${REBUILD_K}" "${THREADS}" \
        | tee "${OUT}"
    grep -v '^#' "${OUT}" | grep -v '^variant' | \
        awk -F',' -v ef="${EF}" 'NF>=6 { print ef","$0 }' >> "${COMBINED}"
    echo
done

echo
echo "=== Combined results: ${COMBINED} ==="
cat "${COMBINED}"
