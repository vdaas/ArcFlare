#!/bin/bash
# Recompute commands for the claim table in ../2026-11-06-sq4u.md.  Run from the worktree root:
#   bash docs/superpowers/specs/2026-11-06-sq4u-raw/recompute.sh <id>      (no id: run all; several ids allowed)
# Ids c01.. map 1:1 to the table rows.  Works in a clean `git archive` extraction (no .git needed); only c24 needs the
# (read-only) original index directories and prints n/a when they are gone.
R=docs/superpowers/specs/2026-11-06-sq4u-raw
IDX=/tmp/claude-1000/-home-kpango-go-src-github-com-vdaas-ArcFlare--claude-worktrees-mission-arcflare-annb-top-20261103-110228/3f50d711-90d6-40b8-9085-6fa1c225bd3a/scratchpad/idx
c01() { cat $R/cpu-model.txt; }
c02() { cat $R/cpuinfo-avx512-count.txt; }
c03() { grep -h -o "isa=[a-z0-9]*" $R/g0-sift.err $R/g0-fashion.err $R/g1-run1.txt $R/g1-run2.txt $R/g1-run3.txt | sort | uniq -c; }
c04() { echo "sift record: $(( (64+16+15) & ~15 ))  fashion record: $(( (512+16+15) & ~15 ))  fashion sq4u lines: $((512/64))"; }
c05() { grep -o "stride=[0-9]*" $R/g0-sift.err $R/g0-fashion.err; }
c06() { cat $R/sidecar-sizes.txt; echo "formula (44+4*d_eff+N*stride) sift: $((44+128*4+1000000*64))  fashion: $((44+1024*4+60000*512))"; }
c07() { grep -o "sigma_ratio=[0-9.]*" $R/g0-sift.err $R/g0-fashion.err; }
c08() { grep -E "recall@64 of|current SQ4  |sq4u \(" $R/g0-sift.txt; }
c09() { grep supplementary $R/g0-sift.txt; }
c10() { grep -E "recall@64 of|current SQ4  |sq4u \(" $R/g0-fashion.txt; grep supplementary $R/g0-fashion.txt; }
c11() { grep -o "N=[0-9]* d_eff=[0-9]* sample=[0-9]* nq=[0-9]*" $R/g0-sift.txt $R/g0-fashion.txt; }
c12() { grep -h "median" $R/g1-run1.txt $R/g1-run2.txt $R/g1-run3.txt | sed 's/ *runs:.*//'; }
c13() { grep -h "g1 speedup" $R/g1-run1.txt $R/g1-run2.txt $R/g1-run3.txt | sed 's/ (threshold.*//'; }
c14() { grep -h -o "PFAH=[0-9]*" $R/g1-run1.txt; grep -h -o "N=[0-9]* evals=[0-9]* reps=[0-9]*" $R/g1-run1.txt; }
c15() { grep -h "cpu (start" $R/g1-run1.txt $R/g1-run2.txt $R/g1-run3.txt; }
c16() { for t in 1 2 3; do echo "run$t before: $(cat $R/g1-run$t.busy-before)  after: $(cat $R/g1-run$t.busy-after)"; done; }
c17() { echo "IDENTICAL=$(grep -c '^IDENTICAL' $R/cmpdump.result) DIFFERENT=$(grep -c '^DIFFERENT' $R/cmpdump.result) INVALID=$(grep -c '^INVALID' $R/cmpdump.result)"; grep SUMMARY $R/cmpdump.result; }
c18() { grep "sift ef=64" $R/cmpdump.result | awk '{print $NF, $(NF-1)}' | sed 's/new_md5=//;s/base_md5=//' | sort -u | wc -l; }
c19() { tail -4 $R/ctest.full | head -3; grep -E "test_sq4u" $R/ctest.full | sed 's/^ *//'; echo "Passed=$(grep -c Passed $R/ctest.full) non-Passed Test lines=$(grep -E 'Test +#' $R/ctest.full | grep -vc Passed)"; }
c20() { grep '^-' $R/index-cpp.diff | grep -vc '^---'; grep '^-' $R/index-cpp.diff | grep -v '^---'; }
c21() { awk '{a+=$1; d+=$2} END {print "added=" a " deleted=" d}' $R/numstat.txt; }
c22() { L=$(grep -n 'clearSQ4U();   //' src/Index.cpp | head -1 | cut -d: -f1); awk -v L=$L 'NR<=L && /^void ArcFlareIndex::[A-Za-z0-9_]+\(/ {l=$0; n=NR} END{print "first clearSQ4U() call at line " L " is inside the function starting at line " n ": " l}' src/Index.cpp; grep -n '"sq4u_rec_"' src/Index.cpp; grep -n "clearSQ4U();" src/Index.cpp | head -3; grep -c "std::function" $R/index-cpp.diff; }
c23() { grep -n "const bool sq4u_active" -A1 src/Index.cpp; grep -n "if (sq4u_active) r = hnsw_upper_" src/Index.cpp; }
c24() { for n in sift-b1 fashion-b1; do if [ -d $IDX/$n ]; then find $IDX/$n -type f -printf '%p %s %T@\n' | sort | md5sum; else echo "n/a (index dir gone)"; fi; cat $R/idx-$n.md5; done; }
c25() { grep -E "^==|recall_id|probe" $R/sanity-uncontrolled.txt | sed 's/ over [0-9]* queries.*//'; }
c26() { grep -o "sq4u_evals=[0-9]* sq4u_beam_evals=[0-9]*" $R/sanity-uncontrolled.txt | awk -F"[= ]" '{printf "total/query=%d beam/query=%d\n", $2/100, $4/100}'; }
c27() { sed -n '/^static inline void sq4_32x/,/^}/p' tests/bench_sq4u_gates.cpp | head -4; grep -n "void sq4Dist32x" include/arcflare/Index.hpp; }
c28() { sed -n 1,3p $R/mutation-kernel.txt; }
c30() { sed -n 2,9p $R/mutation-registry.txt; }
c29() { cat $R/git-log.txt; }
c31() { grep -h sq8Fingerprint $R/g0-sift.txt $R/g0-fashion.txt | sed 's/^g0: //'; }
c32() { cat $R/mutation-beam.txt; }
c33() { cat $R/stale-repro-after-fix.txt; }
c34() { cat $R/ids-differ.txt; }
c35() { cat $R/red2-failures.txt; }
c36() { awk 'NR>2000 && /shared_lock<std::shared_mutex> lock\(graph_->mutex\(\)\)/ {print NR": "$0; exit}' src/Index.cpp; grep -n "const bool sq4u_active" src/Index.cpp; grep -n "sq4u_active is read under the shared lock" src/Index.cpp; }
c37() { echo "files in raw dir: $(ls $R | wc -l)  *.out files: $(ls $R | grep -c '\.out$')"; if git rev-parse >/dev/null 2>&1; then echo "git-ignored raw files: $(git check-ignore $R/* | wc -l)"; else echo "git-ignored raw files: n/a (no .git; verified in the working tree)"; fi; }
c38() { cat $R/mutants3.txt; }
c39() { cat $R/ctest-default.txt; }
c40() { cat $R/ctest-default-red.txt; }
c41() { cat $R/mutant-kill-table.txt; }
c42() { cat $R/e-repro.txt | sed 's/^.*e-repro.sh: 14 行: [0-9]* 中止.*$/(shell abort notice)/'; }
c43() { echo "rows=$(wc -l < $R/mutants-final.tsv)"; cut -f2 $R/mutants-final.tsv | sort | uniq -c; grep -E '^(PRISTINE|save_hdr_n|tomb_count_side)' $R/mutants-final.tsv | cut -f1-2; }
c44() { cut -f1-3 $R/mutants-final.tsv; }
c45() { cat $R/kernel-scalar.txt; grep -E "kernel_scalar" $R/ctest.full | sed 's/^ *//'; }
c46() { cat $R/red3-failures.txt; }
c48() { grep -E "^# |^Committed_AS" $R/abort-repro.txt | sed 's/BIN=[^ ]* //'; grep -E "^[a-z]+-[AB] run" $R/abort-repro.txt | sed -E 's/^([a-z]+-[AB]) run=[0-9]+ rc=([0-9]+) .*ubsan_errors=([0-9]+) result_block=([0-9]+).*/\1 rc=\2 ubsan_errors=\3 result_block=\4/' | sort | uniq -c; }
c49() { cat $R/attempt3-abort-mtimes.txt; cut -c1-200 $R/attempt3-abort-new.err.txt | sed 's#/tmp/[^ ]*/idx#<idx>#'; }
c50() { grep -E "ReserveShadow|asan_static|valgrind" $R/asan-impossible.txt; }
c51() { cat $R/abort-repro-sq4u-probe.txt | sed 's/over [0-9]* queries//'; }
c47() { grep -E "tests passed|test_sq4u" $R/ctest-default.txt | sed 's/^ *//'; }
c52() { cat $R/hash-bench.txt; echo "records words (sift, 64,000,000 B / 8) = $((64000000/8))"; }
c53() { echo "FAIL lines: $(grep -c "FAIL /" $R/red-sidecar-payload.txt)"; grep -o ": [^:]*: bad sidecar accepted" $R/red-sidecar-payload.txt | sed "s/^: //; s/: bad sidecar accepted//"; }
c54() { cat $R/realdata-v3.txt; }
c55() { grep -E '^(load_nohash|load_nofinite|hash_nolo|hash_norec|save_nohash|load_ver2|load_nostride|load_nostep|save_swap_de_st)' $R/mutants-final.tsv | cut -f1-3; }
c57() { echo "FAIL lines: $(grep -c "FAIL /\|FAIL tests/" $R/red-sidecar-fullhash.txt)"; grep -o ': [^:]*: bad sidecar accepted' $R/red-sidecar-fullhash.txt | sed 's/^: //; s/: bad sidecar accepted//' | sed -E 's/hdr byte ([0-9]+) bit [0-9]+/hdr byte \1/' | sort -u | tr '\n' ';'; echo; }
c58() { grep -E '^(hash_nostep|hash_nohdr|hash_nohdrtail|load_ver3)' $R/mutants-final.tsv | cut -f1-3; }
c56() { tail -1 $R/cmpdump.result; echo "IDENTICAL lines: $(grep -c "^IDENTICAL" $R/cmpdump.result)"; }
c59() { python3 -I $R/phase2-analyze_sq4u.py solo $R/phase2-sift-solo.jsonl; }
c60() { python3 -I $R/phase2-analyze_sq4u.py solo $R/phase2-fashion-solo.jsonl; }
c61() { python3 -I $R/phase2-analyze_sq4u.py pairs $R/phase2-sift-solo.jsonl /dev/null; echo "committed pairs file:"; tr -d '\n ' < $R/phase2-pairs.json; echo; }
c62() { python3 -I $R/phase2-analyze_sq4u.py cont $R/phase2-sift-cont.jsonl; }
c63() { python3 -I $R/phase2-analyze_sq4u.py rc $R/phase2-sift-solo.jsonl $R/phase2-fashion-solo.jsonl $R/phase2-sift-cont.jsonl; }
c64() { grep -n 'return (recall >= 0.99) ? 0 : 1;' cmd/sub_bench.hpp; python3 -I -c "
import json,collections
for f in ('sift-solo','fashion-solo','sift-cont'):
    rows=[json.loads(l) for l in open('$R/phase2-'+f+'.jsonl')]
    print(f, 'rc=1 with recall_annb>=0.99:', sum(1 for r in rows if r['rc']==1 and r['recall_id']>=0.99), ' rc=0 with recall_id<0.99:', sum(1 for r in rows if r['rc']==0 and r['recall_id']<0.99), ' rc=1 total', sum(1 for r in rows if r['rc']==1))
"; }
c65() { sed -n 1,20p $R/phase2-contended-calibration.md; }
c66() { cat $R/phase2-smoke-probe.txt; python3 -I -c "
import json
for f in ('sift-solo','fashion-solo','sift-cont'):
    rows=[json.loads(l) for l in open('$R/phase2-'+f+'.jsonl') if '--sq4u=1' in l]
    print(f, 'sq4u runs', len(rows), 'min sq4u_beam_evals', min(r['sq4u_beam_evals'] for r in rows))
"; }
all="c01 c02 c03 c04 c05 c06 c07 c08 c09 c10 c11 c12 c13 c14 c15 c16 c17 c18 c19 c20 c21 c22 c23 c24 c25 c26 c27 c28 c29 c30 c31 c32 c33 c34 c35 c36 c37 c38 c39 c40 c41 c42 c43 c44 c45 c46 c47 c48 c49 c50 c51 c52 c53 c54 c55 c56 c57 c58 c59 c60 c61 c62 c63 c64 c65 c66"
for id in ${*:-$all}; do echo "### $id"; $id; done
