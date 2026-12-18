# Exact-duplicate vector handling (build-time dedup + id expansion)

Date: 2026-12-09 / base: main 216e33b / branch: swarm/t-dedup-20261209 / status: PRE-REGISTRATION (results appended below, after measuring)

## Decision rule (binding, from the user)

"Apply it and check the benchmarks for regression; it is permitted ONLY IF performance does not drop at all."
If any cell below violates the rule the feature is REJECTED: only this spec with raw numbers is kept (negative result), the
feature is not left enabled by default, and no library code is merged.

## Idea (ideas only, no code copied from KCI-Vec)

Byte-identical train rows (nytimes-256 14.15%, sift-128 1.45%, others ~0%) occupy graph degree because
AlphaRNGPruner never dominates a candidate with d(p,u)=0 (`AlphaRNGPruner.hpp:76,132` skip when threshold <= 0), and
hop budget is spent on d=0 copies. Mechanism under test: build the index on distinct rows only, keep a 1:N
(distinct id -> original ids) map, expand ids at output (truncate to k). Opt-in; default path untouched.

## Step 0 (no library change)

Build the champion sq4u pipeline (`scripts/ci_compare_bench.py`: build_index M=0 -> hnswlib graft hnsw_m=32 efc=400 bfs ->
`arcflare sq4u-build`) on (a) the original hdf5 and (b) a distinct-rows hdf5, with the same binary. A scratch bench
(copy of `cmd/sub_bench.hpp` + post-timing expansion of ids through a CSR map, truncate to k) reports recall_annb vs the
ORIGINAL ground truth. Datasets: nytimes-256-angular, sift-128-euclidean. Gate: if equal-recall QPS (dedup/orig) shows no
gain >= the A/A null upper bound on the dup-heavy dataset (nytimes) in any band, stop and record the negative result.
Expansion cost is outside the timed region in Step 0 (O(k) copies, measured separately if Step 0 passes).

## Pre-registered acceptance protocol (fixed before any timing below)

Arms
- BASE: binary built from main 216e33b, original index, champion flags.
- NEW-off: binary built from the branch, same original index, feature flag off (R1: regression arm, every dataset).
- NEW-on: branch binary, dedup index, feature on (R2: only datasets that contain duplicates: nytimes, sift).
- Step 0 uses BASE + scratch expansion in place of NEW-on.

Cells: dataset x recall_annb band {0.90, 0.95, 0.97, 0.99} x mode {solo (taskset 1 core, per-query 1T), contended
(`--contend=30`, measured 1T on the first allowed core + 30 pinned bg threads, per CONTEXT.md D0)}.
Datasets: R1 = sift-128, nytimes-256, fashion-mnist-784 (no dups) [+ others if time]; R2 = nytimes-256, sift-128.
Contended is run where feasible; any cell not run is reported as NOT RUN (not as pass).

Measurement rules
1. Every timing run is `flock /tmp/arcflare-bench.lock <cmd>` (another agent measures concurrently). Host load recorded
   before each batch. AVX-512 cannot be measured on this host (AVX2 only): all numbers are AVX2-only and same-machine only.
2. Same-index interleaved pairs: for each (cell) run n pairs, order alternating (A,B),(B,A),... Ratio = QPS_new / QPS_base per
   pair. n = 10 pairs per cell (solo and contended). Summary per cell: median of pair ratios (plus min/max).
3. A/A null first: the identical procedure with BASE vs BASE (same binary, same index, same flags, same alternation) gives the
   per-cell null distribution. Null lower bound L(cell) = 2.5th percentile of the median-of-10 ratio obtained by bootstrap
   resampling the A/A pair ratios (>= 2000 resamples); upper bound U(cell) = 97.5th percentile.
4. ef choice per band: R1 uses the same ef on both arms (same index, results must be identical, so recall is identical).
   R2 picks ef_base(b) from the base sweep (nearest to band, recall >= band target) and ef_dedup(b) = smallest ef whose
   recall_annb >= recall_base(ef_base(b)) - 0.0005 (equal-recall pairing); the recall of each arm at the pair is reported.
   An envelope check (log-linear interpolation of QPS at the band recall over the full ef sweep) is reported next to it.
5. recall_annb for a fixed index/query set must be repeatable within +-0.0001; a larger swing is a bug, not noise.

Pass criteria (ALL must hold, else REJECTED)
- P1 (flag-off path is bit-identical): for every R1 dataset, BASE vs NEW-off return identical ids AND identical distance
  bit patterns on the test queries (default flags, hnsw-seed+sq4u+pf2hop champion flags). Unit tests: ctest of the full
  suite passes, plus new tests (duplicate-heavy case returns exactly k results incl. all duplicates when requested; ids
  correct after save/load; negative tests).
- P2 (no regression, R1): for every cell, median(NEW-off/BASE) >= L(cell); and for datasets without duplicates the median
  must be >= 1.0 in every band.
- P3 (no regression, R2): for every cell, median(NEW-on/BASE at equal recall) >= L(cell). Any cell below L rejects.
- P4 (benefit is not required but regression anywhere is fatal): a feature with no gain but no regression is still
  evaluated only against P1-P3; Step 0 is the gate for implementing at all.

Non-goals: no change to the default search path, to AlphaRNGPruner, or to the file format of existing indexes; no fix of
unrelated bugs (the fuzz agent's dup/tightbit/Angular findings are only checked for incidental effect).

---

# RESULTS (appended after measuring; the pre-registration above was committed first, f8610e6)

## Verdict: REJECTED (pre-registered rule violated; not enabled, not merged)

The implementation commit 3c24a6f (header-only `DedupMap`, `build_index --dedup=1`, `arcflare bench --dedup=1`, tests) is
reverted on this branch (c71f99d); only this spec and the raw data remain. nytimes shows a large gain, but sift (1.45%
duplicates) loses at equal recall in every solo band, and the flag-off binary is measurably below the A/A null on fashion-mnist,
so P2 and P3 fail. Whether to ship a dataset-gated opt-in for dup-heavy data (nytimes-like) is the user's call, not made here.

Hardware/caveats: AVX2-only 128-thread host, shared and noisy (load average 35-100 from other agents during runs); AVX-512
NOT measured. Same-machine, same-index relative numbers only. Absolute QPS values in the raw files are not comparable across runs.

## Facts verified

- Duplicate rate (numpy, byte-exact rows, `mk_dedup.py`): nytimes-256 41,031 / 290,000 = 14.149% (248,969 distinct, max group
  239); sift-128 14,538 / 1,000,000 = 1.454% (985,462 distinct, max group 2). Matches the prior read-only pass.
- C++ `DedupMap` output (`build_index --dedup=1`) equals the numpy reference map byte-for-byte on both datasets (offsets and members).

## Step 0 (exploratory, library untouched; BASE binary + scratch post-timing expansion; n=2 per ef, loaded host)

nytimes recall_annb at the same ef is higher on the distinct-row index (e.g. ef 170: 0.9518 -> 0.9563) at roughly equal QPS;
equal-recall envelope ratio dedup/orig 1.14 / 1.11 / 1.16 / 1.45 at 0.90/0.95/0.97/0.99 (noisy, n=2; the 0.99 point is
inflated by one orig outlier, see paired numbers below). sift: ratios 0.96 / 1.18 / 0.98 with non-monotone QPS (the host was
building/loading concurrently): not interpretable, only recall (+0.0002..0.003 at equal ef). Gate passed on nytimes
(gain exceeds the null), so the mechanism was implemented. Raw: `*-raw/s0-*.jsonl`, recall scan `recall-*.jsonl`.

## P1: flag-off path bit-identical (PASS)

BASE (main 216e33b) vs NEW binaries on the original (non-dedup) indices, `dump_results` (id + distance bit pattern, 2000
queries, k=10, default flags and champion flags `--hnsw-seed --sq4u --pf2hop --rerank-n`) and `bench` `AF_DUMP_IDS` (10000
queries, champion flags): 9/9 `cmp` identical (nytimes, sift, fashion-mnist x {default, champ, bench ids}); command: scratchpad
`p1.sh` (exit 0, `P1_FAIL=0`).
Tests: `ctest` on the NEW tree: `100% tests passed, 0 tests failed out of 30` (CTEST_RC=0, includes new `test_dedup_map`: exactly k
results incl. all 30 copies for k=1/10/30/40, ids identical after save/load + reorderForLocality, random-query distance-threshold
recall >= 0.95, expand rejects out-of-map ids, load rejects missing/bad-magic/truncated/flipped-byte/non-permutation/size-mismatch
sidecars, no-dup identity map, +0.0/-0.0 distinct, NaN bits group).

## Measurement protocol as run

`ddrun_multi.sh <solo|cont> <n>` -> `ab.py multi`: per pair iteration one core, four roles A (BASE), A2 (BASE again, the A/A null),
B (NEW-off, original index), C (NEW-on = `--dedup=1`, distinct-row index), start role rotated and direction alternated, every run
`flock -x /tmp/arcflare-bench.lock taskset -c <core> arcflare bench ...` (contended: `taskset -c 0-31 ... --contend=30`).
Flags `--hnsw-seed=1 --sq4u=1 --pf2hop=1 --rerank-n=RN`, positional `10 1 EF 128 24 1 sq4u 0.0 -1 0 -1.0 -1.0`.
n = 12 pairs per cell solo, 6 per cell contended (reduced for time). Null interval L/U = 2.5/97.5 percentile of the median of
resampled A2/A pair ratios (`dd_analyze.py multi`). ef pairing (recall-matched, from the deterministic dense scan `recall-*.jsonl`,
`dd_analyze.py pick`): sift identical ef both arms (22/34/48/85, recall dedup +0.0027/+0.0010/+0.0006/+0.0002 higher, i.e. the
pairing is conservative against dedup); nytimes ef_base -> ef_dedup 46->40, 170->150, 320->280, 960->800 (recall 0.9008->0.9035,
0.9518->0.9525, 0.9700->0.9709, 0.9906->0.9914). fashion has no dup rows: C not run. recall_annb was identical across the repeats
of every cell (recall lists in the raw summaries show a single value per role).

### Solo 1T (median of pair ratios vs BASE; null L from the same cell's A2/A)

| dataset | band | A2/A (null) | null L..U | B NEW-off/BASE | C NEW-on/BASE (equal recall) |
|---|---|---|---|---|---|
| sift | 0.90 | 0.9991 | 0.9954..1.0019 | 0.9997 | **0.9628 BELOW_L** |
| sift | 0.95 | 1.0035 | 1.0007..1.0065 | 1.0027 | **0.9783 BELOW_L** |
| sift | 0.97 | 1.0012 | 0.9970..1.0147 | 0.9990 | **0.9835 BELOW_L** |
| sift | 0.99 | 1.0001 | 0.9990..1.0019 | **0.9973 BELOW_L** | **0.9855 BELOW_L** |
| nytimes | 0.90 | 1.0012 | 0.9996..1.0030 | 1.0041 | 1.0801 |
| nytimes | 0.95 | 0.9981 | 0.9957..1.0007 | 1.0026 | 1.0936 |
| nytimes | 0.97 | 1.0011 | 0.9982..1.0100 | 1.0048 | 1.1152 |
| nytimes | 0.99 | 0.9960 | 0.9931..0.9994 | 1.0063 | 1.2101 |
| fashion | 0.90 | 1.0016 | 0.9986..1.0038 | **0.9943 BELOW_L** | n/a |
| fashion | 0.95 | 0.9993 | 0.9950..1.0043 | **0.9917 BELOW_L** | n/a |
| fashion | 0.97 | 1.0017 | 0.9949..1.0046 | 0.9951 (>=L, <1.0) | n/a |
| fashion | 0.99 | 1.0009 | 0.9980..1.0059 | **0.9950 BELOW_L** | n/a |

Per-cell min/max and per-role raw QPS are in `*-raw/dd-*-solo.jsonl` / `dd_analyze.py multi` (a few pairs contain 1.3-1.5x or
0.5x outliers from host contention; medians are robust to them).

### Contended (31 threads, n=6 pairs per cell, null interval wide at this n)

| dataset | band | A2/A | null L..U | B NEW-off/BASE | C NEW-on/BASE |
|---|---|---|---|---|---|
| sift | 0.90 | 1.0185 | 0.9924..1.0375 | 0.9937 | **0.9913 BELOW_L** |
| sift | 0.95 | 1.0020 | 0.9893..1.0067 | 1.0029 | 0.9912 |
| sift | 0.97 | 1.0072 | 0.9968..1.1348 | 1.0038 | 1.0026 |
| sift | 0.99 | 1.0049 | 0.9925..1.0143 | 1.0010 | 0.9973 |
| nytimes | 0.90 | 1.0053 | 0.9843..1.0551 | 1.0091 | 1.0726 |
| nytimes | 0.95 | 1.0049 | 0.9946..1.0267 | **0.9931 BELOW_L** | 1.0843 |
| nytimes | 0.97 | 1.0010 | 0.9913..1.0024 | 1.0010 | 1.1147 |
| nytimes | 0.99 | 1.0061 | 1.0023..1.0099 | 1.0092 | 1.2221 |

fashion contended: NOT RUN. R1 contended for sift/nytimes covers B above. glove/lastfm/deep-image/mnist: NOT RUN (no extra
datasets in R1; deep-image has 0.049% duplicates, fashion/mnist/glove/lastfm none).

### Layout control (is the fashion flag-off deficit a generic binary-layout effect?)

fashion, bands 0.95 / 0.99, 12 pairs: BASE vs the Step-0 binary (BASE source + an env-gated post-timing block, library
identical): B/A = 1.0039 / 0.9983 (null L 0.9963 / 0.9921, both >= L). So an arbitrary bench edit does not by itself produce
a -0.5% shift; the NEW-off deficit (0.9917..0.9951 on all four fashion bands) is not explained by this control. Cause not
isolated (candidates: the per-query `if (dedup)` branch / `expand` inlined into the timed lambda, or link layout of that exact
edit). It was not chased further because sift flag-on already violates P3.

## Pass criteria evaluation

- P1: PASS.
- P2 (flag-off regression, R1): FAIL. fashion (no duplicates): median < 1.0 in 4/4 bands and below the null L in 3/4; sift 0.99
  below L; nytimes contended 0.95 below L. (Effect size is small, 0.3-0.8%, but the rule is "does not drop at all" and was fixed beforehand.)
- P3 (flag-on, R2): FAIL. sift solo: below L in 4/4 bands (-1.5% to -3.7%); sift contended 0.90 below L, others median < 1.0 or ~1.0.
  nytimes passes all 8 cells (+7% to +22%).
- Decision per the user rule: REJECTED.

## Related finding from the fuzz branch (swarm/t-fuzz-20261209, 87c7089)

Not cherry-picked (the fuzz test exercises insert/remove/rebuild sequences, which DedupMap does not support by design: static,
build-once). A scratch static check (`dd_fuzzcheck.cpp`, fuzz "dup" shape: N=1000 rows drawn from a pool of 1/2/3/62/250 distinct
vectors, Angular and L2, 5 seeds x 20 queries, distance-threshold recall) gave recall 1.000 and zero result shortfall both
without and with dedup in all 10 configurations, i.e. the collapse seen in the fuzz cells did not reproduce on a one-shot
static build and dedup has no incidental effect on it. The "k results short after remove" defect is a remove-path issue and untouched.

## Unverified / not done

- AVX-512 and any non-AVX2 ISA; any host other than this one.
- Contended fashion; datasets glove/lastfm/mnist/deep-image; n=6 contended pairs only (null intervals are wide).
- Root cause of the sift flag-on loss (graph variance of the independently grafted hnswlib index vs real effect) and of the fashion
  flag-off deficit.
- A dataset-gated variant that keeps the library and bench code paths literally unchanged for non-opt-in users (would remove the
  flag-off diff by construction) was not built or measured; sift flag-on loss would remain for sift-like data.
- Python graft step (`scripts/ci_compare_bench.py` hnswlib input) was not made dedup-aware; the measured champion indices were
  built with a distinct-rows hdf5 (`mk_dedup.py`) plus the identical pipeline for both arms.
