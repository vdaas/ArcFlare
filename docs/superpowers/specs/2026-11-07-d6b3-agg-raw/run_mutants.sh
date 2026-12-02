#!/bin/bash
# run_mutants.sh <pristine-git-dir> <work-dir> <make-jobs> <mutant>...   (scratch copy only; never touches the worktree)
# One rebuild per mutant: pristine src/Index.cpp restored, the single mutation applied, test_d6b3_agg built (AF_SQ4=ON AF_SQ8=ON Release) and run.
# Output rows: mutant  KILLED|SURVIVED|APPLY_FAIL|BUILD_FAIL  first-FAIL-line (path prefix stripped)
set -u
SRC=$1; W=$2; J=$3; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
if [ ! -d "$W/src" ]; then
  mkdir -p "$W/src" && git -C "$SRC" archive HEAD | tar -x -C "$W/src"
  cmake -S "$W/src" -B "$W/build" -DCMAKE_BUILD_TYPE=Release -DAF_SQ4=ON -DAF_SQ8=ON > "$W/cfg.log" 2>&1 || { echo "cmake failed" >&2; exit 2; }
fi
OUT="$W/mutants.tsv"; : > "$OUT"
for m in "$@"; do
  git -C "$SRC" show HEAD:src/Index.cpp > "$W/src/src/Index.cpp"
  python3 -I "$HERE/mutants.py" "$W/src" "$m" > "$W/$m.apply" 2>&1 || { printf '%s\tAPPLY_FAIL\t%s\n' "$m" "$(head -c 200 "$W/$m.apply")" >> "$OUT"; continue; }
  (cd "$W/build" && timeout 1800 cmake --build . --target test_d6b3_agg -j"$J" > "$W/$m.build" 2>&1) \
    || { printf '%s\tBUILD_FAIL\t%s\n' "$m" "$(grep -m1 'error' "$W/$m.build" | cut -c1-200)" >> "$OUT"; continue; }
  (cd "$W/build/tests" && timeout 900 ./test_d6b3_agg > "$W/$m.out" 2> "$W/$m.err"); rc=$?
  f1=$(grep -a -m1 '^FAIL' "$W/$m.out" | sed 's#^FAIL [^ ]*/\([^/ ]*\)#FAIL \1#' | cut -c1-230)
  if [ -n "$f1" ] || { [ $rc -ne 0 ] && [ $rc -ne 77 ]; }; then
    [ -z "$f1" ] && f1="(rc=$rc, no FAIL line)"
    printf '%s\tKILLED\t%s\n' "$m" "$f1" >> "$OUT"
  else
    printf '%s\tSURVIVED\trc=%s\n' "$m" "$rc" >> "$OUT"
  fi
done
cat "$OUT"
