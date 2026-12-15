# Fuzz findings BUG 1 (Angular x exact duplicates) and BUG 3 (remove x short results): fixes and acceptance

Branch `swarm/t-fuzzfix-b-20261209`. Acceptance criteria below were fixed **before any timing run**.

## Binding constraint (user decision)

Root-cause fixes are wanted, but **no performance degradation whatsoever** is allowed. A fix ships only if one of:

1. the benchmark-path compiled code is unchanged and benchmark results are bit-identical, or
2. where a hot path must change: solo 1T A/B over datasets x recall bands (0.90 / 0.95 / 0.97 / 0.99) with no band below
   the A/A null lower bound and a median ratio >= 1.0.

If neither holds the fix is not shipped; the root cause and a proposed alternative are reported and a failing/XFAIL repro stays.

## Changes under test

| Fix | Code | Touches |
|---|---|---|
| F1 (BUG 1) | `ArcFlareIndex::insert()`: Angular/Cosine rows are normalized in fp32 and rounded to fp16 once (as `insertBatch()` / `setRawFlat()` already do) instead of fp16-round, normalize, fp16-round. | build path only; stored bits of Angular/Cosine rows inserted through `insert()` (including the first `min(n, 2000)` rows that `insertBatch()` on an empty index routes through `insert()`). L2 / InnerProduct unchanged. |
| F2 (BUG 3) | `searchImplFlat()`: if the beam returned fewer than `k` results and the graph has tombstones, answer with an exact scan of the live rows. | search path; a cold branch after the final rerank. Only reachable with tombstones. |

## Pre-registered acceptance

Common setup for every timing run: `flock /tmp/arcflare-bench.lock taskset -c <one core> ...`, solo 1 thread, A/B/A2
interleaved (A = base, B = fix, A2 = base again; arm order rotated per repetition), the same `(ef, rerank_n)` per band for all
arms, bands fixed from the A arm's calibration sweep (the sweep point whose recall_annb is nearest to 0.90 / 0.95 / 0.97 / 0.99).
R = 10 repetitions per band. Ratio r = QPS_B / QPS_A, null n = QPS_A2 / QPS_A per repetition.

* **V1 compiled code.** Build base (`38136c6`) and fix with identical flags. For `libarcflare.a`, every function except
  `ArcFlareIndex::insert` (F1) and `ArcFlareIndex::searchImplFlat` (F2) must have identical disassembly
  (`objdump -d --no-show-raw-insn`, absolute addresses masked). Any other differing function is a failure.
* **V2 F1 (build path).** (a) L2 build of an ann-benchmarks dataset: `raw_flat` / full index directory bit-identical to base.
  (b) Angular builds: `raw_flat_` differs from base only in rows that went through `insert()` (rows < 2000 of the first batch) -
  counted and reported; rows >= 2000 identical. (c) Because the Angular index is not bit-identical, rule 2 applies: A/B per band
  on Angular datasets (nytimes-256-angular, lastfm-64-dot, glove-25-angular where the local file allows), plus one extra base
  rebuild A' to measure the build-to-build null. recall_annb of B must be >= A - 0.001 at every band point.
* **V3 F2 (search path).** Same index directory, base CLI vs fix CLI. (a) Result ids and distances for every query of the
  dataset are bit-identical (dump and `cmp`) at every band's `(ef, rn)` - the fallback must never trigger on a tombstone-free
  index. (b) Rule 2: A/B per band on sift-128-euclidean and nytimes-256-angular (+ fashion-mnist-784-euclidean as a
  high-dimension regression check when an index is available).
* **Rule 2 formal reading** (the user text is "no band below the A/A null lower bound and median >= 1.0"): per dataset, the null
  lower bound L is the 5th percentile of all A2/A ratios of that dataset (pooled over bands); PASS needs
  (i) every band's median(r) >= L and (ii) the median of all r of the dataset (pooled over bands) >= 1.0.
  A band that is below 1.0 but above L is reported, not hidden.
* **Fail action.** A fix that fails its rule is reverted from the branch; its repro stays XFAIL and the report gives the root
  cause plus an alternative.

## Correctness acceptance (independent of timing)

* `tests/test_fuzz_oracle.cpp`: `angular-dup-roundtrip` and `remove-short-result` repros print FIXED; fuzz seed sets show no
  new hard failures; the known-bug entries for the fixed defects are removed.
* Focused unit tests incl. negative cases (see the commit that adds them).
* Full `ctest` after the last source edit.

## Results

Host: shared, 128 CPUs; every timing run under `flock /tmp/arcflare-bench.lock taskset -c 90`, solo 1 thread, A/B/A2 interleaved,
R = 10 per band, `(ef, rn)` per band fixed from the A arm's sweep (nearest recall_annb to 0.90 / 0.95 / 0.97 / 0.99). Raw
records and scripts: scratchpad `fixb/ab/*.raw.jsonl`, `fixb/ab_f.py` (not committed). Both builds: clang, Release,
`-march=native`, same flags; base = `38136c6`.

### F1 (insert() rounding): ships

* V1: against base, exactly one function differs in `libarcflare.a` (`ArcFlareIndex::insert`; objdump, addresses masked,
  418 / 418 functions compared); `ScanTier.cpp.o` and `SetIndex.cpp.o` are byte-identical.
* V2 (a)/(b)/(c): the planned branch "Angular index is not bit-identical" does not occur. The ArcFlare benchmark pipeline
  (`ci_compare_bench.py`: `build_m = 0` for sq4u / fp16_hs / scantier_res, i.e. every dense Angular dataset) builds with
  `max_edges == 0`, and `insertBatch()` only routes its first rows through `insert()` when `max_edges > 0`. So `insert()` is
  not reached. Measured: base and fix `build_index` + hnswlib graft (+ `sq4u-build`) outputs compared file by file with `cmp`:
  nytimes-256-angular 13/13 files identical (also base vs a second base build: identical, so builds are deterministic),
  lastfm-64-dot 12/12, glove-25-angular 13/13, glove-100-angular (`build_index` step) 10/10. Not covered: a Vamana build
  (`M > 0`) of an Angular dataset; there the first `min(n, 2000)` rows get different (more accurate) bits.
* Timing (informational, rule 1 holds): the binaries differ only in the address layout of the functions after `insert()`
  (`rerankRawExactPool` moves by 0x110). F1-only vs base, default flags: lastfm pooled median B/A 0.9956 (bands 0.9964 /
  0.9937 / 0.9929 / 1.0002), nytimes 0.9970. This is a code-layout effect, not executed code; see the F2 section.

### F2 (live-scan fallback): NOT shipped

* V1: `searchImplFlatCore()` (the old `searchImplFlat()` body) is instruction-identical to base (33536 / 33536 instructions,
  only a mangled name differs); the added code is a wrapper plus a cold loop. The core nevertheless moves in the linked
  binary (0x39a40 to 0xcd010) (the linker places it after the new wrapper; the exact placement rule was not established).
* V3 (a): result ids and distances bit-identical (`cmp` of the dump of all 10 000 test queries, champion config) at all 29
  sweep points of sift-128-euclidean (10), nytimes-256-angular (9), fashion-mnist-784-euclidean (10).
* V3 (b), combined F1+F2 vs base, default flags, R = 10:

| dataset | pooled median B/A | per-band median B/A (0.90 / 0.95 / 0.97 / 0.99) | null 5th pct L | rule 2 |
|---|---|---|---|---|
| sift-128-euclidean | 1.0062 | 1.0019 / 1.0144 / 1.0071 / 1.0065 | 0.9701 | pass |
| nytimes-256-angular | 0.9980 | 1.0010 / 0.9992 / 0.9989 / 0.9954 | 0.9929 | fail (ii) |
| lastfm-64-dot | 0.9924 | 0.9925 / 0.9898 / 0.9881 / 0.9994 | 0.9942 | fail (i) and (ii) |
| fashion-mnist-784-euclidean | 0.9991 | 0.9994 / 1.0010 / 0.9993 / 0.9977 | 0.9870 | fail (ii) |
| glove-25-angular | 1.0046 | 1.0012 / 1.0022 / 0.9997 / 1.0063 | 0.9821 | pass |

  Replicates (same protocol, new random order): lastfm 0.9932, nytimes 0.9984 (the nytimes replicate overlapped with an
  unrelated test build on the host, so its null is wider). F1-only was measured in the same sessions: lastfm 0.9956,
  nytimes 0.9970, i.e. F2 adds nothing measurable on top of the F1 layout effect.
* Layout control (informational, not the registered protocol): both arms rebuilt with `-falign-functions=64`: lastfm F1+F2
  0.9988 (bands 0.9971 / 0.9994 / 1.0007 / 0.9970), F1-only 0.9986; nytimes (noisy, null min 0.77) F1+F2 0.9979, F1-only
  0.9977. The lastfm deficit shrinks from 0.8% to 0.1%, supporting a layout explanation, but pooled medians stay a hair below 1.0.
* Verdict by the registered rule: F2 fails on lastfm (3 of 4 bands below the A/A lower bound) and has a pooled median < 1.0 on
  nytimes, lastfm and fashion. It is therefore not on this branch. The code is kept on branch
  `swarm/t-fuzzfix-b-20261209-f2-unshipped` (commit `f2e15ee`); `test_fuzzfix_b` passes with `AF_FUZZ_STRICT=1` there and fails
  (XFAIL otherwise) here.

### Correctness (fuzz, unit)

* `test_fuzzfix_b`: fails on the base tree (10 failures), passes on the branch; BUG 3 part is XFAIL here, strict mode fails here
  and passes on the side branch.
* `test_fuzz_oracle` repros: `angular-dup-roundtrip` FIXED, `remove-short-result` XFAIL.
