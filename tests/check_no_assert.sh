#!/bin/sh
# Guard: tests are built with -DNDEBUG, so assert() checks nothing there. Fail if any test source
# uses assert( (static_assert excluded). Use a CHECK/fail-counter instead, or mark an intentionally
# non-verifying use with an `allow-assert` comment on the same line.
root=${1:?usage: check_no_assert.sh <repo-root>}
files=$(ls "$root"/tests/*.cpp "$root"/sdks/*/tests/*.cpp 2>/dev/null)
[ -n "$files" ] || { echo "check_no_assert: no test sources found under $root" >&2; exit 2; }
# shellcheck disable=SC2086
hits=$(grep -nE '(^|[^A-Za-z0-9_])assert[[:space:]]*\(' $files | grep -v 'allow-assert')
if [ -n "$hits" ]; then
    echo "check_no_assert: assert() used in test sources (compiled away under NDEBUG):" >&2
    echo "$hits" >&2
    exit 1
fi
echo "check_no_assert: OK"
