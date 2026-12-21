## Summary

<!-- Describe what this PR changes and why. -->

## Verification

- [ ] `ctest --test-dir build --output-on-failure` passes
- [ ] `make doctest-selftest` passes (and `make doctest` if docs/SDKs changed)
- [ ] If hot-path code changed, measured before/after Recall & QPS (`python3 scripts/reproduce_bench.py` or `make bench`)
