#!/bin/bash
# Regenerates every count quoted in docs/superpowers/specs/2026-11-07-d6b3-agg.md from the raw files in this directory.
cd "$(dirname "$0")" || exit 1
echo "RED CHECK failures: $(grep -ac '^FAIL' red.txt)  (summary line: $(tail -n1 red.txt))"
echo "RED failures per check line:"; grep -ao 'test_d6b3_agg.cpp:[0-9]* [^:]*' red.txt | sort | uniq -c | sort -rn | cut -c1-120
echo "GREEN: $(tail -n1 green.txt)  FAIL lines: $(grep -ac '^FAIL' green.txt)"; grep -a '^T12' green.txt
for r in 1 2 3 4; do echo "mutant run $r: KILLED=$(grep -c KILLED mutants-run$r.tsv) SURVIVED=$(grep -c SURVIVED mutants-run$r.tsv) rows=$(wc -l < mutants-run$r.tsv)"; done
echo "ctest sq4: $(grep -a 'tests passed' ctest-sq4.txt)"
echo "ctest default: $(grep -a 'tests passed' ctest-default.txt)"; sed -n '/did not run/,/Errors while/p' ctest-default.txt | grep -a '^\s*[0-9]'
grep -a SUMMARY cmpdump.result; grep -a '^[BC] ' cmpdump.result | cut -c1-200
