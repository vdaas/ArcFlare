#!/bin/bash
# D6/B3 step0 Step A: default-behaviour check. AF_DUMP_IDS of base(436999a) vs new(flags added) ann_bench, sift, flags absent.
#   BASE=<ann_bench> NEW=<ann_bench> IDX=<sift-b1 dir (with mt_sq4u.bin)> H5=<sift hdf5> OUT=<empty dir> bash cmpdump.sh
# AF_DUMP_IDS = ids only (int32 x k x nq = 400000 B); distances are NOT dumped by ann_bench. Crash/stale/size guard as in 2026-11-06 cmpdump.sh.
set -u
: "${BASE:?}" "${NEW:?}" "${IDX:?}" "${H5:?}" "${OUT:?}"
mkdir -p "$OUT"; RES=$OUT/result.txt; : > "$RES"; START=$(date +%s)
run() { local bin=$1 dump=$2 ef=$3; shift 3
  command rm -f "$dump"
  AF_DUMP_IDS=$dump taskset -c 20 "$bin" "$IDX" "$H5" 10 1 "$ef" 128 8 -1 -1.0 -1.0 1 sq4 "$@" > "$dump.out" 2> "$dump.err"; local rc=$?
  { [ $rc -eq 0 ] || [ $rc -eq 1 ]; } && [ -f "$dump" ] && [ "$(stat -c %Y "$dump")" -ge "$START" ] && [ "$(stat -c %s "$dump")" -eq 400000 ] && echo OK || echo "INVALID(rc=$rc)"; }
ident=0; diff=0; inval=0
for ef in 24 64 256; do
  for fl in "" "--hnsw-seed=1" "--hnsw-seed=1 --sq4u=1" "--hnsw-seed=1 --sq4u=1 --pf2hop=1"; do
    tag=$(echo "ef$ef-$fl" | tr -c 'a-zA-Z0-9\n' '_')
    # shellcheck disable=SC2086
    rb=$(run "$BASE" "$OUT/base_$tag.bin" "$ef" $fl); rn=$(run "$NEW" "$OUT/new_$tag.bin" "$ef" $fl)
    if [ "$rb" != OK ] || [ "$rn" != OK ]; then r="INVALID base=$rb new=$rn"; inval=$((inval+1))
    elif cmp -s "$OUT/base_$tag.bin" "$OUT/new_$tag.bin"; then r=IDENTICAL; ident=$((ident+1)); else r=DIFFERENT; diff=$((diff+1)); fi
    echo "$r  sift ef=$ef flags='$fl'  base_md5=$(md5sum <"$OUT/base_$tag.bin"|cut -c1-12) new_md5=$(md5sum <"$OUT/new_$tag.bin"|cut -c1-12)" | tee -a "$RES"
  done
done
echo "SUMMARY IDENTICAL=$ident DIFFERENT=$diff INVALID=$inval" | tee -a "$RES"
