#!/bin/bash
# Mutation runner (scratch copy only; never touches the worktree).
#   run_mutants.sh <pristine-src-root> <work-dir> <tools-dir (mut.py, mymut.py)> <make-jobs> <mutant:tool>...   (tool = mut | my | r | n (nmut.py, round-6 payload-hash mutants);  r = rmut.py, the round-4 reviewer's 15 mutants)
# One rebuild per mutant: pristine files are copied over the lane's tree, the single mutation is applied (exactly-once
# text replacement, see the tools), then test_sq4u / test_sq4u_kernel / test_sq4u_kernel_scalar are built and run.
# Result line (tab separated) appended to <work-dir>/results.tsv:
#   mutant  KILLED|SURVIVED|APPLY_FAIL|BUILD_FAIL  killed-by (test:file:line)  raw first FAIL line (path prefix stripped)
set -u
SRC=$1; W=$2; T=$3; J=$4; shift 4
mkdir -p "$W"
if [ ! -d "$W/src" ]; then mkdir -p "$W/src" && (cd "$SRC" && tar -cf - .) | (cd "$W/src" && tar -xf -); fi
if [ ! -f "$W/build/Makefile" ]; then
  cmake -S "$W/src" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DAF_SQ4=ON -DAF_SQ8=ON > "$W/cfg.log" 2>&1 || { echo "cmake failed" >&2; exit 2; }
fi
FILES="src/Index.cpp include/arcflare/Index.hpp include/arcflare/Sq4u.hpp"
OUT=$W/results.tsv
strip() { sed -e 's#/[^ :]*/tests/#tests/#g'; }
for spec in "$@"; do
  m=${spec%%:*}; tool=${spec##*:}
  for f in $FILES; do command cp "$SRC/$f" "$W/src/$f"; done
  if [ "$m" != PRISTINE ]; then
    py=mut.py; [ "$tool" = my ] && py=mymut.py; [ "$tool" = r ] && py=rmut.py; [ "$tool" = n ] && py=nmut.py
    python3 -I "$T/$py" "$W/src" "$m" > "$W/$m.apply" 2>&1 || { printf '%s\tAPPLY_FAIL\t-\t%s\n' "$m" "$(head -c 200 "$W/$m.apply")" >> "$OUT"; continue; }
  fi
  (cd "$W/build" && timeout 1800 cmake --build . --target test_sq4u test_sq4u_kernel test_sq4u_kernel_scalar -j"$J" > "$W/$m.build" 2>&1) \
    || { printf '%s\tBUILD_FAIL\t-\t%s\n' "$m" "$(grep -m1 'error' "$W/$m.build" | strip | cut -c1-200)" >> "$OUT"; continue; }
  killed=""; first=""
  for t in test_sq4u_kernel test_sq4u_kernel_scalar test_sq4u; do
    (cd "$W/build/tests" && timeout 900 ./$t > "$W/$m.$t.out" 2> "$W/$m.$t.err"); rc=$?
    f1=$(grep -m1 '^FAIL' "$W/$m.$t.out" | strip | cut -c1-230)
    if [ -n "$f1" ] || { [ $rc -ne 0 ] && [ $rc -ne 77 ]; }; then
      [ -z "$f1" ] && f1="(rc=$rc, no FAIL line: $(tail -n 1 "$W/$m.$t.err" | cut -c1-120))"
      loc=$(echo "$f1" | sed -n 's#^FAIL [^ ]*/\([^/ ]*:[0-9]*\) .*#\1#p'); [ -z "$loc" ] && loc="rc=$rc"
      killed="$killed$t:$loc "; [ -z "$first" ] && first=$f1
    fi
  done
  if [ -n "$killed" ]; then printf '%s\tKILLED\t%s\t%s\n' "$m" "${killed% }" "$first" >> "$OUT"
  else printf '%s\tSURVIVED\t-\t-\n' "$m" >> "$OUT"; fi
done
echo "lane done" >> "$OUT"
