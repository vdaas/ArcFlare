#!/bin/bash
# Recompute commands for the claim table in ../2026-11-06-sq4u.md.  Run from the worktree root:
#   bash docs/superpowers/specs/2026-11-06-sq4u-raw/recompute.sh <id>      (no id: run all; several ids allowed)
# Ids c01.. map 1:1 to the table rows.  Only c24 needs the (read-only) original index directories.
R=docs/superpowers/specs/2026-11-06-sq4u-raw
IDX=/tmp/claude-1000/-home-kpango-go-src-github-com-vdaas-ArcFlare--claude-worktrees-mission-arcflare-annb-top-20261103-110228/3f50d711-90d6-40b8-9085-6fa1c225bd3a/scratchpad/idx
BASE=bb52ea7
c01() { cat $R/cpu-model.txt; }
c02() { cat $R/cpuinfo-avx512-count.txt; }
c03() { grep -h -o "isa=[a-z0-9]*" $R/g0-sift.err $R/g0-fashion.err $R/g1-run1.out $R/g1-run2.out $R/g1-run3.out | sort | uniq -c; }
c04() { echo "sift record: $(( (64+16+15) & ~15 ))  fashion record: $(( (512+16+15) & ~15 ))  fashion sq4u lines: $((512/64))"; }
c05() { grep -o "stride=[0-9]*" $R/g0-sift.err $R/g0-fashion.err; }
c06() { cat $R/sidecar-sizes.txt; echo "formula sift: $((28+128*4+1000000*64))  fashion: $((28+1024*4+60000*512))"; }
c07() { grep -o "sigma_ratio=[0-9.]*" $R/g0-sift.err $R/g0-fashion.err; }
c08() { grep -E "recall@64 of|current SQ4  |sq4u \(" $R/g0-sift.out; }
c09() { grep supplementary $R/g0-sift.out; }
c10() { grep -E "recall@64 of|current SQ4  |sq4u \(" $R/g0-fashion.out; grep supplementary $R/g0-fashion.out; }
c11() { grep -o "N=[0-9]* d_eff=[0-9]* sample=[0-9]* nq=[0-9]*" $R/g0-sift.out $R/g0-fashion.out; }
c12() { grep -h "median" $R/g1-run1.out $R/g1-run2.out $R/g1-run3.out | sed 's/ *runs:.*//'; }
c13() { grep -h "g1 speedup" $R/g1-run1.out $R/g1-run2.out $R/g1-run3.out | sed 's/ (threshold.*//'; }
c14() { grep -h -o "PFAH=[0-9]*" $R/g1-run1.out; grep -h -o "N=[0-9]* evals=[0-9]* reps=[0-9]*" $R/g1-run1.out; }
c15() { grep -h "cpu (start" $R/g1-run1.out $R/g1-run2.out $R/g1-run3.out | sed 's/(start.*samples,/samples,/'; }
c16() { for t in 1 2 3; do echo "run$t before: $(cat $R/g1-run$t.busy-before)  after: $(cat $R/g1-run$t.busy-after)"; done; }
c17() { echo "IDENTICAL=$(grep -c '^IDENTICAL' $R/cmpdump.result) DIFFERENT=$(grep -c '^DIFFERENT' $R/cmpdump.result)"; }
c18() { grep "sift ef=64" $R/cmpdump.result | awk '{print $NF, $(NF-1)}' | sed 's/new_md5=//;s/base_md5=//' | sort -u | wc -l; }
c19() { tail -4 $R/ctest.full | head -3; grep -E "test_sq4u" $R/ctest.full | sed 's/^ *//'; echo "Passed=$(grep -c Passed $R/ctest.full) non-Passed Test lines=$(grep -E 'Test +#' $R/ctest.full | grep -vc Passed)"; }
c20() { git diff $BASE -- src/Index.cpp | grep '^-' | grep -vc '^---'; cat $R/index-cpp-removed-lines.txt; }
c21() { git diff $BASE --numstat -- src include cmd tests | awk '{a+=$1; d+=$2} END {print "added=" a " deleted=" d}'; }
c22() { awk 'NR<=6225 && /^void ArcFlareIndex::[A-Za-z0-9_]+\(/ {l=$0; n=NR} END{print "clearSQ4U at 6225 is inside line " n ": " l}' src/Index.cpp; grep -n '"sq4u_rec_"' src/Index.cpp; grep -n "clearSQ4U();" src/Index.cpp | head -3; git diff $BASE -- src/Index.cpp | grep -c "std::function"; }
c23() { grep -n "const bool sq4u_active" -A1 src/Index.cpp; grep -n "if (sq4u_active) r = hnsw_upper_" src/Index.cpp; }
c24() { for n in sift-b1 fashion-b1; do find $IDX/$n -type f -printf '%p %s %T@\n' | sort | md5sum; cat $R/idx-$n.md5; done; }
c25() { grep -E "^==|recall_id|probe" $R/sanity-uncontrolled.out | sed 's/ over [0-9]* queries.*//'; }
c26() { echo $((180703/100)) $((458953/100)) $((49314/100)) $((100316/100)); }
c27() { sed -n '/^static inline void sq4_32x/,/^}/p' tests/bench_sq4u_gates.cpp | head -4; grep -n "void sq4Dist32x" include/arcflare/Index.hpp; }
c28() { sed -n 1,3p $R/mutation-kernel.txt; }
c30() { cat $R/mutation-registry.txt | sed -n 2,9p; }
c29() { git log --format='%h %G? %s' $BASE..HEAD; }
all="c01 c02 c03 c04 c05 c06 c07 c08 c09 c10 c11 c12 c13 c14 c15 c16 c17 c18 c19 c20 c21 c22 c23 c24 c25 c26 c27 c28 c29 c30"
for id in ${*:-$all}; do echo "### $id"; $id; done
