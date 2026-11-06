#!/bin/bash
# Attempt to reproduce the attempt-3 `std::bad_alloc` (rc=134) of: ann_bench <sift-b1> sift.hdf5 10 1 256 128 8 -1 -1.0 -1.0 1 sq4 --hnsw-seed=1 --pf2hop=1
#   BIN=<ann_bench> IDX=<sift-b1 dir> H5=<sift hdf5> H5LOOP=<h5loop binary> bash e-repro.sh <runs>
set -u; N=${1:-5}; W=$(mktemp -d)
echo "overcommit_memory=$(cat /proc/sys/vm/overcommit_memory) overcommit_ratio=$(cat /proc/sys/vm/overcommit_ratio) ulimit -v=$(ulimit -v)"
grep -E "CommitLimit|Committed_AS" /proc/meminfo | tr -s ' ' | tr '\n' ' '; echo
for i in $(seq "$N"); do
  b="free_gb=$(free -g | awk '/Mem/{print $4}') committed_kB=$(awk '/Committed_AS/{print $2}' /proc/meminfo)"
  AF_DUMP_IDS=$W/d.bin "$BIN" "$IDX" "$H5" 10 1 256 128 8 -1 -1.0 -1.0 1 sq4 --hnsw-seed=1 --pf2hop=1 > /dev/null 2> $W/e.err; rc=$?
  echo "run $i rc=$rc dump_bytes=$(stat -c %s $W/d.bin 2>/dev/null) before[$b] after[free_gb=$(free -g | awk '/Mem/{print $4}') committed_kB=$(awk '/Committed_AS/{print $2}' /proc/meminfo)]"
done
echo "h5 reader (the code that runs right after '[Load] HDF5'): $("$H5LOOP" "$H5" 500)"
bad=0; for i in $(seq 200); do "$H5LOOP" "$H5" 1 > /dev/null 2>&1 || bad=$((bad+1)); done; echo "h5 reader, 200 separate processes: failures=$bad"
for v in 1500000 2850000; do ( ulimit -v $v; AF_DUMP_IDS=$W/u.bin "$BIN" "$IDX" "$H5" 10 1 256 128 8 -1 -1.0 -1.0 1 sq4 --hnsw-seed=1 --pf2hop=1 > /dev/null 2> $W/u.err; echo "ulimit -v $v: rc=$? last stderr line: $(tail -n 1 $W/u.err | cut -c1-80)" ); done
command rm -rf "$W"
