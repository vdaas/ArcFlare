#!/bin/bash
# Repeat one ann_bench config and record, per run: rc, Committed_AS before/after (kB), wall seconds, number of
# "runtime error" lines (UBSan), whether the result block was printed, and the stderr tail.
#   LABEL=<build description> BIN=<ann_bench> IDX=<index dir> H5=<hdf5> bash abort-repro.sh <tag> <runs> [extra ann_bench flags...]
# Config (same as attempt 3): k=10 n_probe=1 ef=256 ncs=128 psm=8 ... beam=sq4, 1 thread.
set -u; tag=$1; N=$2; shift 2
W=$(mktemp -d); ca() { awk '/Committed_AS/{print $2}' /proc/meminfo; }
echo "# $tag: build=${LABEL:-$BIN} flags='$*' overcommit=$(cat /proc/sys/vm/overcommit_memory) CommitLimit_kB=$(awk '/CommitLimit/{print $2}' /proc/meminfo)"
for i in $(seq "$N"); do
  b=$(ca); t0=$(date +%s%N)
  AF_DUMP_IDS=$W/d.bin "$BIN" "$IDX" "$H5" 10 1 256 128 8 -1 -1.0 -1.0 1 sq4 "$@" > "$W/o.txt" 2> "$W/e.txt"; rc=$?
  t1=$(date +%s%N); a=$(ca)
  printf '%s run=%02d rc=%d wall_ms=%s committed_before_kB=%s committed_after_kB=%s ubsan_errors=%s result_block=%s stderr_tail=[%s]\n' \
    "$tag" "$i" "$rc" "$(( (t1 - t0) / 1000000 ))" "$b" "$a" "$(grep -c 'runtime error' "$W/e.txt")" \
    "$(grep -c 'ANN-Benchmarks Result' "$W/o.txt")" "$(tail -n 2 "$W/e.txt" | tr '\n' '|' | cut -c1-200)"
done
command rm -rf "$W"
