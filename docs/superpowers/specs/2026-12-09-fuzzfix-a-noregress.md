# Fuzz-found fixes (bugs 4, 5, 6): zero-degradation acceptance rule

Branch `swarm/t-fuzzfix-a-20261209`, base = merge 216e33b (+ the fuzz test commit, library code identical to 216e33b).
Written BEFORE any timing or equivalence measurement. AVX-512 cannot be measured on this host (AVX2 only); nothing below says anything about AVX-512 speed.

## Decision (user, binding)

"Fix these and confirm there is NO performance degradation whatsoever; no degradation is permitted at all."

## Fixes under test

| # | Defect | Fix | Hot-path code touched? |
|---|--------|-----|------------------------|
| 4 | Angular query with fp32 `|q|^2 <= 1e-12` is not normalized, reported distances are wrong (ranking preserved) | Only the compared constant changes at the three normalization sites (`prepare_query_norm_pad` in Index.cpp, `runPdsq8DirectOne` in Index.cpp, `scanTierPrepareNormRot` in ScanTier.cpp): `norm2 > 1e-12f` becomes `norm2 > kQueryNormSqMin` (1e-30f, include/arcflare/QueryNorm.hpp). Emitted instructions are the same; only a rodata constant differs. Residual: a query with `|q|^2 <= 1e-30` (|q| < 1e-15) and the zero query stay unnormalized, as before. | yes, constant value only |
| 5 | `buildSQ4U()` SIGSEGV at D=1 (`stride_for(1)` = 0, encode writes past a 0-byte record); `loadMultiTier` rejects the valid D=1 `mt_srht.bin` header (`Dsz < 2`) | `stride_for` rounds `ceil(d/2)` (identical for every even d, i.e. every d_eff except 1); header check `Dsz < 1` | no (build/load time only) |
| 6 | `load()` -> `fixHoleTombstones()` tombstones every row with norm^2 < 1e-12, i.e. genuine tiny vectors, so `size()` shrinks after save->load | tombstone only rows whose fp16 bits are all +-0 (exact zero row). Angular encoders (`insert`, `insertBatch`, `setRawFlat`) normalize a tiny non-zero vector (double-precision inverse norm in a `noinline, cold` helper) instead of storing zeros/coarse subnormals, so it is no longer indistinguishable from a hole. `insert()` for ordinary vectors keeps its fp16-then-normalize rounding bit for bit; the `insertBatch`/`setRawFlat` fp32 `ns >= 1e-12f` branch is untouched. | no search code; insert/insertBatch/setRawFlat gain one never-taken branch (build/update path, E4) |

Amendment (2026-12-09, before any timing run; only disassembly and unit tests had been looked at): the first draft of this table used an `else [[unlikely]]` branch calling a cold helper for fix 4 and only touched `insertBatch`/`setRawFlat` for fix 6. objdump showed that the cold call changes the frame layout of the 34k-instruction `searchImplFlat` (stack offsets shift everywhere, 881 diff lines), so it fails E1 and was replaced by the constant-only change above. The fuzzer also showed that `insert()` (used as the bootstrap for the first 2000 vectors of every `insertBatch`) flushes tiny Angular vectors to fp16 zeros before normalizing, so it needs the same treatment. The rules below are unchanged.

Kept as before (user-approved): true zero rows are still tombstoned at load. A row whose fp16 encoding underflows to all zeros (|x| below ~3e-8 in every dimension, L2/IP) is indistinguishable from a zero row and is still tombstoned.

## Acceptance rule (fixed before measuring)

For each fix, in order of strength; the first that holds is sufficient, a fix that holds none of them is REJECTED (or re-placed) and the reason recorded.

E1 (strongest). The compiled hot-path code is unchanged: for every search entry function that inlines a touched site, the instruction stream of the new build equals the base build's, after stripping addresses and branch-target addresses, except for the added cold call block(s) placed out of line (verified with objdump on the same compiler/flags/host). Functions untouched by the edit must be byte-identical (`cmp` of the extracted function bytes) when position independent, else instruction-identical. In addition, results (ids + distance float bits) for 10000 queries are bit-identical between base and new builds, for default and champion flags, on sift-128 (L2), nytimes-256 (Angular), fashion-mnist-784 (L2).

E2 (only if E1 fails for a function on the benchmark path). Same-index interleaved A/B solo 1T (`taskset` one pinned core, every timing run under `flock /tmp/arcflare-bench.lock`, champion path `--hnsw-seed=1 --sq4u=1 --pf2hop=1`), datasets sift-128, nytimes-256, fashion-mnist, recall bands 0.90/0.95/0.97/0.99 (one ef per band fixed from the base sweep). Roles per band, rotated start: A = base, A2 = base again (null), B = new. Per band, per-pair ratio B/A and A2/A; PASS iff for every dataset x band the median B/A >= 1.0 AND >= the lower bound of the A/A null (2.5 percentile of the bootstrap median of A2/A over the same pairs); a null whose own median is outside [0.99, 1.01] is rerun, not used. Any band below the null lower bound = FAIL for that fix -> find another placement or REJECT.

E3. Fixes 5 and 6 additionally need (E1 for fix 4 uses the same list: only the functions listed there may differ): no change to any function executed by search (E1 on the same list) and bit-identical results as above. Index files written by base and read by new (and vice versa for non-tiny data) must load to identical `size()` and identical search results.

E4 (insert/insertBatch/setRawFlat only, update path; these functions may differ in E1 but must not slow down). Micro A/B of `insert()` and `insertBatch()` throughput, Angular and L2, base vs new library linked into the same driver, interleaved, one pinned core under flock: PASS iff the median new/base time ratio of each is <= the upper bound of the A/A null (97.5 percentile of the bootstrap median of base/base), i.e. no slowdown beyond noise. `build_index` on 20k-row subsets of nytimes/sift/glove-50 with base and new libraries (1 thread) must write byte-identical index files (if base vs base is itself not byte-identical, report that and compare via results instead).

Correctness (independent of performance): the fuzz repros for 4/5/6 must print FIXED, new focused unit tests (positive and negative cases) pass, full ctest passes, `test_fuzz_oracle` passes with several seed sets after the last edit. Fuzz bugs 1, 2, 3 are out of scope.

## Results (2026-12-09, AVX2 host, AVX-512 not measured)

Base = commit 216e33b library sources; new = HEAD of this branch. Same compiler (clang++), flags (Release, -O3 -march=native), host. Load average on the shared host was 130-220 during the runs.

### E1 / E3: compiled code and results (all satisfied)

- Per-function machine code (`objdump -d -r`, raw bytes + relocation symbols, `.LCPI` indices normalized) of `Index.cpp.o`, `ScanTier.cpp.o`, `SetIndex.cpp.o`:
  - ScanTier.cpp.o: 139/139 functions byte-identical, SetIndex.cpp.o: 105/105.
  - Index.cpp.o: 412 of 418 byte-identical (419 in new, one added cold helper). Differing: `insert`, `insertBatch`, `setRawFlat`, `fixHoleTombstones`, `buildSQ4U`, `loadMultiTier` (all build/update/load time). Every search function (`searchImplFlat` and its clones, `runBatchSq4uInterleaved<*>`, `runBatchPdsq8Interleaved`, `runPdsq8DirectOne`, `scanTierPrepareNormRot`, the scan_tier batch functions) is byte-identical; the only difference for fix 4 is the 4-byte rodata constant 0x2b8cbccc (1e-12f) -> 0x0da24260 (1e-30f) in `.rodata.cst4`.
- Results (ids + distance float bits, 10000 queries, `cmp` of the dump files) from the same champion index loaded by both builds, 5 configs per dataset (default ef 64 / 200, champion `--hnsw-seed --sq4u --pf2hop` ef 22 rn 20 / ef 85 rn 48, scan_tier `scan_reorder=256 n_probe=8`) on sift-128 (L2), nytimes-256 (Angular), fashion-mnist-784 (L2): 15/15 IDENTICAL.
- `build_index` (1 thread, 20k-row subsets of nytimes-256 (10 zero rows), sift-128, glove-50) with base and new library: all 10 files per index byte-identical (control: base vs a second base build also identical, so the build is deterministic).
- Because E1 holds for every search function, no search A/B timing is needed under the rule, and none was run.

### E4: update path (insert / insertBatch), interleaved, one pinned core, flock, 9 triples each (base, base-copy, new)

new/base median ratio of the wall time (lower is faster) vs the A/A null (base-copy/base), bootstrap 95% CI of the median:

| metric D | op | new/base median [CI] | null median [CI] | new <= null upper |
|---|---|---|---|---|
| Angular 128 | insert (1500) | 0.9938 [0.9872, 1.0002] | 0.9940 [0.7446, 1.0187] | yes |
| Angular 128 | insertBatch (1500) | 0.9978 [0.9265, 1.0232] | 0.9901 [0.9470, 1.0043] | yes |
| Angular 256 | insert | 0.9849 [0.9598, 1.0054] | 1.0043 [0.9739, 1.0129] | yes |
| Angular 256 | insertBatch | 1.0038 [0.9765, 1.0087] | 1.0029 [0.9756, 1.1502] | yes |
| L2 128 | insert | 1.0014 [0.9881, 1.3778] | 0.9922 [0.9811, 1.0094] | yes |
| L2 128 | insertBatch | 0.9987 [0.9971, 1.0909] | 0.9939 [0.9778, 1.6092] | yes |

The medians are within +-1.5% and inside the noise band of this host; no claim of a speedup is made. The new code adds one never-taken compare per inserted vector (Angular encoders only).

### Verification commands (after the last edit, HEAD af26158 + this file)

- `cmake --build ff-new --parallel 24` (full tree): exit 0. `ctest -j 8`: 31/31 passed, exit 0 (includes `test_degenerate_inputs` and `test_fuzz_oracle` with 96 seeds).
- `test_fuzz_oracle` with `AF_FUZZ_BASE` 2000 / 20000 / 50000 / 100000, `AF_FUZZ_COUNT=480` each (1920 seeds): failed=0 crashed=0; XFAIL-cases only the pre-existing `sq4u-build-degenerate` (buildSQ4U on an all-identical sample, not part of this task). `AF_FUZZ_STRICT=1 AF_FUZZ_COUNT=0`: exit 0, all four repros FIXED.
- `test_degenerate_inputs` against the base library: fails (segfault at D=1 and 100+ failed checks), so it detects the three defects.
