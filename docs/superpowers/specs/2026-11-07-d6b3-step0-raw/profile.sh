#!/bin/bash
# AF_PROFILE runs (profile build of the same tree), T1 = AF_IMPLICIT_RERANK=1, hs_u_pf2, sift, 3 repeats per band ef, taskset core 20.
#   PBIN=<profile ann_bench> IDX=<dir with sift-b1/> H5=<hdf5> OUT=<profile dir> bash profile.sh
for b in 0.90:24 0.95:40 0.97:48 0.99:128; do for i in 1 2 3; do
  flock /tmp/dig5_bench.lock env AF_IMPLICIT_RERANK=1 taskset -c 20 "$PBIN" "$IDX/sift-b1" "$H5" 10 1 "${b#*:}" 128 8 -1 -1.0 -1.0 1 sq4 --hnsw-seed=1 --sq4u=1 --pf2hop=1 > "$OUT/band${b%:*}_ef${b#*:}_r$i.txt" 2>&1
  echo "band ${b%:*} ef ${b#*:} run $i rc=$?"; done; done
