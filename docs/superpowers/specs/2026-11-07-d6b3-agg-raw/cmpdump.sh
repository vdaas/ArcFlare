#!/bin/bash
# D6/B3 agg: (A) flag-off AF_DUMP_IDS identity base(7275381) vs new; (B) agg R=32 vs T0R32 (AF_IMPLICIT_RERANK=0 --rerank-n=32) on the new binary;
# (C) agg R=0 vs T1 (implicit default) on the new binary, id-level mismatch count.
#   BASE=<ann_bench> NEW=<ann_bench> IDX=<sift-b1 dir with mt_sq4u.bin> H5=<sift hdf5> OUT=<dir> bash cmpdump.sh
# AF_DUMP_IDS = ids only (int32 x k x nq = 400000 B); distances are not dumped by ann_bench. Stale/size/rc guard as in 2026-11-07-d6b3-step0-raw/cmpdump.sh.
set -u
: "${BASE:?}" "${NEW:?}" "${IDX:?}" "${H5:?}" "${OUT:?}"
mkdir -p "$OUT"; RES=$OUT/result.txt; : > "$RES"; START=$(date +%s)
run() { local bin=$1 dump=$2 ef=$3 envv=$4; shift 4
  command rm -f "$dump"
  env $envv AF_DUMP_IDS=$dump taskset -c 20 "$bin" "$IDX" "$H5" 10 1 "$ef" 128 8 -1 -1.0 -1.0 1 sq4 "$@" > "$dump.out" 2> "$dump.err"; local rc=$?
  { [ $rc -eq 0 ] || [ $rc -eq 1 ]; } && [ -f "$dump" ] && [ "$(stat -c %Y "$dump")" -ge "$START" ] && [ "$(stat -c %s "$dump")" -eq 400000 ] && echo OK || echo "INVALID(rc=$rc)"; }
rec() { grep -a -o 'recall_annb *= *[0-9.]*' "$1.out" | head -1 | tr -d ' '; }
ident=0; diff=0; inval=0
for ef in 24 64 256; do
  for fl in "" "--hnsw-seed=1" "--hnsw-seed=1 --sq4u=1" "--hnsw-seed=1 --sq4u=1 --pf2hop=1"; do
    tag=$(echo "A-ef$ef-$fl" | tr -c 'a-zA-Z0-9\n' '_')
    # shellcheck disable=SC2086
    rb=$(run "$BASE" "$OUT/base_$tag.bin" "$ef" X=1 $fl); rn=$(run "$NEW" "$OUT/new_$tag.bin" "$ef" X=1 $fl)
    if [ "$rb" != OK ] || [ "$rn" != OK ]; then r="INVALID base=$rb new=$rn"; inval=$((inval+1))
    elif cmp -s "$OUT/base_$tag.bin" "$OUT/new_$tag.bin"; then r=IDENTICAL; ident=$((ident+1)); else r=DIFFERENT; diff=$((diff+1)); fi
    echo "A $r  sift ef=$ef flags='$fl'  base_md5=$(md5sum <"$OUT/base_$tag.bin"|cut -c1-12) new_md5=$(md5sum <"$OUT/new_$tag.bin"|cut -c1-12)" | tee -a "$RES"
  done
done
echo "SUMMARY IDENTICAL=$ident DIFFERENT=$diff INVALID=$inval" | tee -a "$RES"
idsdiff() { python3 -I -c 'import sys,array
a=array.array("i");b=array.array("i")
a.frombytes(open(sys.argv[1],"rb").read());b.frombytes(open(sys.argv[2],"rb").read())
rows=len(a)//10;d=sum(1 for i in range(rows) if sorted(a[i*10:i*10+10])!=sorted(b[i*10:i*10+10]))
print("rows_with_different_idset=%d/%d"%(d,rows))' "$1" "$2"; }
for ef in 24 64 256; do
  F="--hnsw-seed=1 --sq4u=1"
  ra=$(run "$NEW" "$OUT/B_agg_ef$ef.bin" "$ef" X=1 $F --d6b3-agg=1 --rerank-n=32); rt=$(run "$NEW" "$OUT/B_t0r_ef$ef.bin" "$ef" AF_IMPLICIT_RERANK=0 $F --rerank-n=32)
  echo "B agg(R=32) vs T0R32 ef=$ef: $ra/$rt $(cmp -s "$OUT/B_agg_ef$ef.bin" "$OUT/B_t0r_ef$ef.bin" && echo IDENTICAL || echo DIFFERENT) $(idsdiff "$OUT/B_agg_ef$ef.bin" "$OUT/B_t0r_ef$ef.bin") agg:$(rec "$OUT/B_agg_ef$ef.bin") t0r:$(rec "$OUT/B_t0r_ef$ef.bin")" | tee -a "$RES"
  r0=$(run "$NEW" "$OUT/C_agg0_ef$ef.bin" "$ef" X=1 $F --d6b3-agg=1 --rerank-n=0); r1=$(run "$NEW" "$OUT/C_t1_ef$ef.bin" "$ef" X=1 $F)
  echo "C agg(R=0) vs T1 ef=$ef: $r0/$r1 $(cmp -s "$OUT/C_agg0_ef$ef.bin" "$OUT/C_t1_ef$ef.bin" && echo IDENTICAL || echo DIFFERENT) $(idsdiff "$OUT/C_agg0_ef$ef.bin" "$OUT/C_t1_ef$ef.bin") agg0:$(rec "$OUT/C_agg0_ef$ef.bin") t1:$(rec "$OUT/C_t1_ef$ef.bin")" | tee -a "$RES"
  grep -a "D6b3" "$OUT/B_agg_ef$ef.bin.err" "$OUT/C_agg0_ef$ef.bin.err" | cut -c1-200 | tee -a "$RES"
done
