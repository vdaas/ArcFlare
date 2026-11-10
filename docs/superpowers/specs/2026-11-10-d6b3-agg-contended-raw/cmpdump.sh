#!/usr/bin/env bash
# Flag-off identity check of the bench-only change (--contend-bg-t1): AF_DUMP_IDS of base (3dba7e5) vs new ann_bench.
# env: BASE NEW IDX OUT ; ids only (distances are not dumped). Solo runs pinned to one idle core, serialized with flock.
# Part A: base vs new, ef {24,64,256} x flags {none, +hnsw-seed, +sq4u, +pf2hop(=hs_u_pf2), +d6b3-agg R=64}.
# Part B (new binary, contended --contend=2, taskset 0-3): same ids as solo new for the hs_u_pf2 and agg arms, with and without --contend-bg-t1=1.
set -u
H5=/home/kpango/go/src/github.com/vdaas/ann-benchmarks/data/sift-128-euclidean.hdf5
CORE=${CORE:-20}
mkdir -p "$OUT"; same=0; diff=0; inval=0
run() { # bin outfile taskset-cores args...
  local bin=$1 of=$2 cores=$3; shift 3
  rm -f "$of"
  ( flock 9; AF_DUMP_IDS=$of taskset -c "$cores" "$bin" "$IDX/sift-b1" "$H5" 10 1 "$EF" 128 8 -1 -1.0 -1.0 1 sq4 "$@" > "$of.log" 2>&1; echo "rc=$?" >> "$of.log" ) 9>>/tmp/dig5_bench.lock
}
cmpids() { # a b label
  if [ -s "$1" ] && [ -s "$2" ]; then
    if cmp -s "$1" "$2"; then echo "IDENTICAL $3"; same=$((same+1)); else echo "DIFFERENT $3"; diff=$((diff+1)); fi
  else echo "INVALID $3"; inval=$((inval+1)); fi
}
declare -A FL=( [none]="" [hs]="--hnsw-seed=1" [hsu]="--hnsw-seed=1 --sq4u=1" [hsupf2]="--hnsw-seed=1 --sq4u=1 --pf2hop=1" [agg]="--hnsw-seed=1 --sq4u=1 --pf2hop=1 --d6b3-agg=1 --rerank-n=64" )
for EF in 24 64 256; do
  for k in none hs hsu hsupf2 agg; do
    run "$BASE" "$OUT/base-$k-$EF.ids" "$CORE" ${FL[$k]}
    run "$NEW"  "$OUT/new-$k-$EF.ids"  "$CORE" ${FL[$k]}
    cmpids "$OUT/base-$k-$EF.ids" "$OUT/new-$k-$EF.ids" "A base-vs-new ef=$EF $k"
  done
  for k in hsupf2 agg; do
    run "$NEW" "$OUT/newc-$k-$EF.ids"  "0-3" ${FL[$k]} --contend=2
    run "$NEW" "$OUT/newcb-$k-$EF.ids" "0-3" ${FL[$k]} --contend=2 --contend-bg-t1=1
    cmpids "$OUT/new-$k-$EF.ids" "$OUT/newc-$k-$EF.ids"  "B solo-vs-contended ef=$EF $k"
    cmpids "$OUT/new-$k-$EF.ids" "$OUT/newcb-$k-$EF.ids" "B solo-vs-contended+bg-t1 ef=$EF $k"
  done
done
echo "SUMMARY IDENTICAL=$same DIFFERENT=$diff INVALID=$inval"
