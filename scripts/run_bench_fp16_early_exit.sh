#!/usr/bin/env bash
# scripts/run_bench_fp16_early_exit.sh
# Sweep bench for AF_FP16_EARLY_EXIT_FACTOR across multiple ef values.
# Outputs one CSV per ef value, then a combined summary to stdout.
#
# Usage:
#   ./scripts/run_bench_fp16_early_exit.sh <idx_dir> <hdf5_path> \
#       [k=10] [n_probe=16] [n_cluster_seeds=128] [n_threads=4]
#
# EF_LIST can be overridden:  EF_LIST="60 100 150 200" ./scripts/...
set -euo pipefail

IDX_DIR="${1:?Usage: $0 <idx_dir> <hdf5_path> [k] [n_probe] [ncs] [threads]}"
HDF5="${2:?}"
K="${3:-10}"
N_PROBE="${4:-16}"
NCS="${5:-128}"
THREADS="${6:-4}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_BIN="${SCRIPT_DIR}/../build/tests/bench_fp16_early_exit"

if [[ ! -x "${BENCH_BIN}" ]]; then
    echo "[error] Binary not found: ${BENCH_BIN}" >&2
    echo "        Run: cd <worktree> && cmake -B build . && cmake --build build --target bench_fp16_early_exit" >&2
    exit 1
fi

EF_LIST="${EF_LIST:-60 80 100 130 160 200}"
OUT_DIR="${OUT_DIR:-/tmp/bench_fp16_early_exit}"
mkdir -p "${OUT_DIR}"

echo "# run_bench_fp16_early_exit  idx=${IDX_DIR}  hdf5=${HDF5}"
echo "# k=${K}  n_probe=${N_PROBE}  ncs=${NCS}  threads=${THREADS}"
echo "# ef_list=${EF_LIST}"
echo

# Combined output: ef + all columns from the per-ef CSV
COMBINED="${OUT_DIR}/combined.csv"
echo "ef,factor,recall,qps,p50_us,p99_us" > "${COMBINED}"

for EF in ${EF_LIST}; do
    OUT="${OUT_DIR}/ef${EF}.csv"
    echo "=== ef=${EF} ===" >&2
    "${BENCH_BIN}" "${IDX_DIR}" "${HDF5}" "${K}" "${N_PROBE}" "${EF}" "${NCS}" "${THREADS}" \
        | tee "${OUT}"
    # Append data rows (skip comment/header lines) with ef prepended
    grep -v '^#' "${OUT}" | grep -v '^factor' | \
        awk -F',' -v ef="${EF}" 'NF>=5 { print ef","$0 }' >> "${COMBINED}"
    echo
done

echo
echo "=== Combined results: ${COMBINED} ==="
cat "${COMBINED}"
