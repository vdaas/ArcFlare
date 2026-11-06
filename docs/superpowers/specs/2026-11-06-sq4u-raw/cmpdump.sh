#!/bin/bash
# Byte-compare AF_DUMP_IDS of a bb52ea7 build (BASE) against this tree's ann_bench (NEW), 20 configs.
#   BASE=<base ann_bench> NEW=<new ann_bench> IDX=<dir with sift-b1/ fashion-b1/> H5=<dir with the .hdf5> OUT=<empty work dir> bash cmpdump.sh
# Safety (the attempt-3 run compared a stale dump after a crash): every output is deleted before its run, the
# exit code is checked (ann_bench exits 0 when recall>=0.99 else 1 -- both are normal; anything else, e.g. 134, is
# a CRASH), the dump must be fresh (mtime >= script start) and exactly nq*k*4 = 400000 bytes, and a config with
# any invalid side is reported INVALID, never IDENTICAL. Only one instance may run per OUT (flock).
set -u
: "${BASE:?}" "${NEW:?}" "${IDX:?}" "${H5:?}" "${OUT:?}"
mkdir -p "$OUT"; exec 9>"$OUT/.lock"; flock -n 9 || { echo "another cmpdump.sh holds $OUT/.lock" >&2; exit 3; }
RES=$OUT/result.txt; : > "$RES"; START=$(date +%s)
run() { # bin dump idx h5 ef flags... ; prints OK or INVALID(reason)
  local bin=$1 dump=$2 idx=$3 h5=$4 ef=$5; shift 5
  command rm -f "$dump" "$dump.out" "$dump.err"
  AF_DUMP_IDS=$dump "$bin" "$idx" "$h5" 10 1 "$ef" 128 8 -1 -1.0 -1.0 1 sq4 "$@" > "$dump.out" 2> "$dump.err"
  local rc=$?
  if [ $rc -ne 0 ] && [ $rc -ne 1 ]; then echo "INVALID(crash rc=$rc: $(tail -n 1 "$dump.err" | cut -c1-80))"; return; fi
  [ -f "$dump" ] || { echo "INVALID(no dump rc=$rc)"; return; }
  [ "$(stat -c %Y "$dump")" -ge "$START" ] || { echo "INVALID(stale dump)"; return; }
  [ "$(stat -c %s "$dump")" -eq 400000 ] || { echo "INVALID(size $(stat -c %s "$dump"))"; return; }
  echo OK
}
ident=0; diff=0; inval=0
for ds in sift fashion; do
  if [ $ds = sift ]; then idx=$IDX/sift-b1; h5=$H5/sift-128-euclidean.hdf5; efs="64 256"
  else idx=$IDX/fashion-b1; h5=$H5/fashion-mnist-784-euclidean.hdf5; efs="32 128"; fi
  for ef in $efs; do
    for fl in "" "--hnsw-seed=1" "--hnsw-seed=1 --pf2hop=1" "--sq4u=1" "--sq4u=1 --hnsw-seed=1"; do
      tag=$(echo "$ds-ef$ef-$fl" | tr -c 'a-zA-Z0-9\n' '_')
      basefl=${fl//--sq4u=1/}   # base has no --sq4u (inert without a store, so base == default path)
      # shellcheck disable=SC2086
      rb=$(run "$BASE" "$OUT/base_$tag.bin" "$idx" "$h5" "$ef" $basefl)
      # shellcheck disable=SC2086
      rn=$(run "$NEW" "$OUT/new_$tag.bin" "$idx" "$h5" "$ef" $fl)
      if [ "$rb" != OK ] || [ "$rn" != OK ]; then r="INVALID base=$rb new=$rn"; inval=$((inval+1))
      elif cmp -s "$OUT/base_$tag.bin" "$OUT/new_$tag.bin"; then r=IDENTICAL; ident=$((ident+1))
      else r=DIFFERENT; diff=$((diff+1)); fi
      echo "$r  $ds ef=$ef flags='$fl'  base_md5=$(md5sum < "$OUT/base_$tag.bin" 2>/dev/null | cut -c1-12) new_md5=$(md5sum < "$OUT/new_$tag.bin" 2>/dev/null | cut -c1-12)" | tee -a "$RES"
    done
  done
done
echo "SUMMARY IDENTICAL=$ident DIFFERENT=$diff INVALID=$inval" | tee -a "$RES"
