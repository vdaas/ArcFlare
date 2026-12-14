# T-reach: post-build BFS reachability repair (2026-12-09)

Status: REJECTED for the benchmark / default path (see Results). The rules below were pre-registered in commit 4027463,
before any A/B timing; the results were appended afterwards.

Integration note: only the read-only diagnostic `tests/bench_reach_probe.cpp` (commit 083567e), this spec and the raw data
are part of the integration branch. The repair itself (`repairReachability()` / `countUnreached()`, `src/GraphRepair.cpp`, the
`AF_FUZZ_REPAIR` fuzz hook and `bench_reach_repair`) was REJECTED and is NOT in the tree; it lives only on branch
`swarm/t-reach-20261209`. Sections below that mention those names, and `scripts/` / `verify/` in the raw directory, describe
the measured experiment and are kept unchanged as the record of what was run.

Idea source: the `repair_reach` step of KCI-Vec (BFS from the entry over layer 0, add edges from reached to unreached
nodes, never cut BFS-parent edges, <= 8 rounds, report an unreached count). Ideas only; no code is copied.

User decision (binding): the change is permitted ONLY IF performance does not drop at all.

## Pre-registered rules

### R0 - Step 0 (no library change): is there anything to repair on benchmark data?

Indices are built exactly like `scripts/ci_compare_bench.py::benchmark_arcflare` (build_index with M=0, hnswlib graft with
`graft_reorder=bfs`, `sq4u-build` for sq4u datasets), then `tests/bench_reach_probe` is run on them. Seeds used by the
search are the real ones: `entry_points_`, the hnsw upper entry, and the union of the upper-layer descent endpoints of
all test queries (the beam mode of the CI config: sq4u for fashion-mnist / mnist / nytimes / sift / glove-25 / gist,
fp16 + perdim_sq8 for lastfm). glove-100 (scantier) is graph-free and skipped.

STOP rule: if on every dataset (a) the unreached share of live nodes from the seed union is <= 0.1 % and
(b) the share of top-10 ground-truth pairs whose node is unreached is < 1e-4 (the repeat-noise floor of recall on a fixed
index/query set is +-1e-4), then repair cannot change recall by more than the noise floor, so there is nothing to fix on
benchmark data: write the negative-result spec and do not enable anything on the benchmark path.

Note on honesty: the thresholds were fixed after the first three datasets (fashion-mnist, mnist, lastfm) had been
probed and before nytimes, glove-25, sift and gist.

### R1 - Zero-regression rule for anything that touches the benchmark path

For every dataset x recall band (0.90 / 0.95 / 0.97 / 0.99) x mode (solo 1T; contended where feasible):
equal-recall QPS ratio (new/base) must not fall below the A/A-null lower bound AND the median ratio must be >= 1.0 on all
bands; with the flag off, results must be bit-identical to main. Any violating band => REJECTED (only this spec with raw
numbers is kept, feature not enabled by default).

### R2 - Scope of the code that may be added

Only an explicit, opt-in member function (`repairReachability()`, `countUnreached()`), defined in its own translation
unit, never called by any library, CLI or benchmark path. Flag-off identity is therefore checked by: call-site grep,
byte-identical `AF_DUMP_IDS` result ids on the same index (base build vs new build), identical machine code of the
existing library objects (hash of `Index.cpp.o`, `ScanTier.cpp.o`, `SetIndex.cpp.o`), and an interleaved same-index A/A
timing check (base binary vs new binary) under `flock /tmp/arcflare-bench.lock`.

### Measurement protocol (applies to any timing run below)

- every timing run is wrapped in `flock /tmp/arcflare-bench.lock` (another agent measures concurrently);
- same index, interleaved arms, solo 1T pinned with `taskset`, medians and min over repeats;
- an A/A null (same binary vs itself) is measured first and gives the lower bound for the ratio;
- recall on a fixed index/query set must agree within 1e-4 between arms, otherwise it is a bug, not noise;
- AVX-512 cannot be measured on this host (AVX2 only); AVX-512 behaviour is unmeasured.

## Results

Verdict: **REJECTED for the benchmark / default path.** Pre-registered rule R1 fails on every dataset that was timed, and on
gist-960 the repaired index also loses recall (-0.0011 at the 0.90 band) and QPS (median ratio < 1.0 on all four bands, null
medians >= 0.9999). The opt-in API is kept only as an explicit call that nothing in the library, CLI or benchmark path
makes; the flag-off CLI binary is byte-identical to main (see "Flag-off identity").

Host: 128-thread shared AVX2 machine (no AVX-512: AVX-512 behaviour is unmeasured), 1-minute load average about 1.7 when sampled during
the timed runs, solo 1T pinned with `taskset -c 81`, every run under `flock /tmp/arcflare-bench.lock`, clang++ Release `-march=native`.
Raw data: `2026-12-09-reach-repair-raw/` (probe outputs, calibration, per-run QPS/recall, scripts, ctest, mutants).

### Step 0: unreached nodes on the benchmark-path graphs

Indices built like `ci_compare_bench.py` (build_index M=0, hnswlib graft with `graft_reorder=bfs` and the dataset's `hnsw_m` /
`ef_construction`, sq4u-build for sq4u datasets; hnswlib built with 24 threads here, 128 in CI). `bench_reach_probe` seeds:
`entry_points_` + hnsw upper entry + the real upper-layer descent endpoint of every test query (beam mode of the CI config).
glove-100 (scantier, graph-free) skipped. Unreached = live nodes; tombstoned nodes are traversed as the beam does.

| dataset | live | avg deg | zero in-deg | unreached from entry_points_ | unreached from seed union (frac) | top-10 GT pairs unreached | pairs |
|---|---|---|---|---|---|---|---|
| fashion-mnist-784-euclidean | 60000 | 16.53 | 33 | 33 | 33 (0.0550 %) | 1 (1.0e-05) | 100000 |
| mnist-784-euclidean | 60000 | 18.67 | 0 | 0 | 0 (0.0000 %) | 0 | 100000 |
| lastfm-64-dot | 292385 | 13.41 | 212 | 218 | 218 (0.0746 %) | 0 | 500000 |
| nytimes-256-angular | 289522 | 46.68 | 3 | 3 | 3 (0.0010 %) | 0 | 100000 |
| glove-25-angular | 1183514 | 39.45 | 0 | 0 | 0 (0.0000 %) | 0 | 100000 |
| sift-128-euclidean | 1000000 | 33.58 | 0 | 0 | 0 (0.0000 %) | 0 | 100000 |
| gist-960-euclidean | 999980 | 15.89 | 7322 | 7465 | 7464 (0.7464 %) | 2 (2.0e-04) | 10000 |

- the sampled descent endpoints (up to 200 per dataset) each reach the same set as the whole seed union (gist: 992535 vs
  992536), i.e. the unreached nodes are in-degree-0 nodes or tiny islands, not a seed problem.
- build-to-build variation (hnswlib is multi-threaded): fashion-mnist 33 / 32 / 35 unreached for 24 / 8 / 48 build threads,
  mnist 0 / 0 / 0.
- an older sift index built by the bench-simd agent (`/tmp/af-ab2-clean`, not rebuilt by me) also has 0 unreached; the
  glove-25 and lastfm indices there do not load with this build (`SoAGraph corrupt or word count mismatch`), so those two
  were rebuilt.

R0 stop rule (<= 0.1 % unreached and GT exposure < 1e-4 on every dataset) is NOT met: gist-960 has 0.75 % unreached and a GT
exposure of 2e-4 (2 of 10000 top-10 pairs). So R1 was measured on every dataset that has unreached nodes.
The upper bound on what repair can gain in recall is the GT exposure: <= 2e-4 on gist, 1e-5 on fashion-mnist, 0 elsewhere.

### What the repair did (`bench_reach_repair`, one round each)

| dataset | unreached before -> after | edges appended | edges replaced (full rows) |
|---|---|---|---|
| fashion-mnist | 33 -> 0 | 31 | 2 |
| lastfm-64-dot | 218 -> 0 | 8 | 207 |
| nytimes-256-angular | 3 -> 0 | 2 | 1 |
| gist-960 | 7465 -> 0 | 1662 | 5731 |

mnist, sift, glove-25: 0 unreached, so `repairReachability()` returns without touching the graph (test `testHealthy`); the
A/B arms would be byte-identical indices and were not timed.

### R1 A/B: repaired index (B) vs unrepaired index (A), same (ef, rerank_n) per band, plus A/A null (A2)

Bands: the sweep point of `ci_compare_bench.py` whose recall_annb is closest to 0.90 / 0.95 / 0.97 / 0.99 on A. Arms
interleaved in random order per (rep, band); reps = 10 (fashion, lastfm), 5 (nytimes), 6 (gist). Ratio = QPS(B)/QPS(A) per rep,
median over reps; null = QPS(A2)/QPS(A). Recall must match within 1e-4 (the same recall appears in A, A2 and B).

| dataset | band (ef,rn) | B/A median [min,max] | null A2/A median | recall A -> B | rule |
|---|---|---|---|---|---|
| fashion-mnist | 0.90 (12,24) | 0.9997 [0.992,1.016] | 1.0070 | 0.9010 -> 0.9010 | median < 1.0 |
| | 0.95 (16,24) | 0.9983 [0.984,1.019] | 1.0035 | 0.9578 -> 0.9578 | median < 1.0 |
| | 0.97 (20,28) | 1.0018 [0.971,1.027] | 1.0031 | 0.9780 -> 0.9780 | ok |
| | 0.99 (26,32) | 1.0004 [0.971,1.015] | 0.9994 | 0.9893 -> 0.9893 | ok |
| lastfm-64-dot | 0.90 (16) | 0.9985 [0.932,1.531] | 0.9962 | 0.8988 -> 0.8988 | median < 1.0 |
| | 0.95 (28) | 0.9999 [0.980,1.090] | 0.9979 | 0.9502 -> 0.9502 | median < 1.0 |
| | 0.97 (48) | 1.0004 [0.610,1.542] | 0.9998 | 0.9752 -> 0.9752 | ok |
| | 0.99 (96) | 0.9984 [0.676,1.019] | 0.9988 | 0.9904 -> 0.9904 | median < 1.0 |
| nytimes-256-angular | 0.90 (50,32) | 0.9993 [0.994,1.001] | 1.0003 | 0.9049 -> 0.9049 | median < 1.0 |
| | 0.95 (170,48) | 1.0004 [0.999,1.002] | 0.9998 | 0.9515 -> 0.9515 | ok |
| | 0.97 (320,64) | 1.0028 [1.001,1.007] | 1.0028 | 0.9698 -> 0.9698 | ok |
| | 0.99 (960,96) | 1.0000 [0.998,1.003] | 1.0000 | 0.9907 -> 0.9907 | ok |
| gist-960 | 0.90 (104,60) | 0.9981 [0.994,1.002] | 1.0012 | 0.9002 -> 0.8991 | median < 1.0, recall -0.0011 |
| | 0.95 (196,72) | 0.9985 [0.996,1.002] | 0.9999 | 0.9515 -> 0.9513 | median < 1.0, recall -0.0002 |
| | 0.97 (240,80) | 0.9941 [0.991,1.002] | 1.0015 | 0.9626 -> 0.9630 | median < 1.0, recall +0.0004 |
| | 0.99 (700,112) | 0.9967 [0.992,1.004] | 1.0022 | 0.9907 -> 0.9908 | median < 1.0 |

(`ab/analysis.txt` has the unrounded numbers and the best-of-n ratios.) On fashion-mnist, lastfm and nytimes the repaired index
is indistinguishable from the A/A null (identical recall, B/A medians within 0.8 % of the null medians): repair changes
3-215 edges out of 1-14 M and cannot be seen. Under the literal rule "median >= 1.0 on all bands" they still FAIL, because
the null itself spreads +-0.7 % around 1.0 (a pure-noise arm passes all four bands only about 6 % of the time). I report
the rule as written: FAIL.

gist-960 is the only dataset where the repaired index is measurably different: all four band medians are below 1.0 while the
null medians are >= 0.9999, three of four bands move recall by more than 1e-4, and the 0.90 band loses 0.0011 recall.
Control: loading and re-saving the unrepaired gist index (`bench_reach_repair <dir> <dir> 0`) gives recall_annb 0.9002 at
ef=104, equal to A, while the repaired index gives 0.8991, so the loss comes from the repair, not from save/load.
Hypothesis (not tested): the 5731 replaced edges in full rows are useful edges for low-ef search, and the 0.75 % of nodes that
become reachable are almost never ground truth (2e-4), so the trade is negative.

Not measured: contended mode (the verdict is already fixed by the solo result, and contended runs on the shared host would
add noise for the other agent), AVX-512, glove-100 (graph-free), hnswlib graphs built with 128 threads, 1T+31 co-runners.

### Flag-off identity (R2)

`repairReachability()` / `countUnreached()` live in `src/GraphRepair.cpp`; call sites outside tests: none (`grep` over
`*.cpp *.hpp *.h *.py *.go *.rs` outside `build*`, `.claude`: only `src/GraphRepair.cpp`, `include/arcflare/Index.hpp`,
`tests/`). Built from this branch, `arcflare` (CLI), `build_index`, `graft_hnsw_graph` and the library objects `Index.cpp.o`,
`ScanTier.cpp.o`, `SetIndex.cpp.o` are byte-identical to the ones built from main (`cmp` + sha256 in
`verify/identity_sha256.txt`). The CLI never links `GraphRepair.o`. Identical binaries make the planned base-vs-new timing A/A
and `AF_DUMP_IDS` comparison vacuous, so they were not run (deviation from the R2 wording, stronger evidence instead).

### Small-n insertBatch star graphs (fuzz finding, branch swarm/t-fuzz-20261209 commit 87c7089, cherry-picked as 9432738)

`test_fuzz_oracle` with `AF_FUZZ_COUNT=960 AF_FUZZ_NOFLOOR=1` (seeds 1..960, 40 cases per cell), min over all checks. Only the
three `smalln` cells change; the other 21 cells are identical with and without repair.

| cell | recall(wide) min off -> on | unreached max off -> on |
|---|---|---|
| smalln L2 | 0.545 -> 0.626 | 0.881 -> 0.000 |
| smalln Angular | 0.484 -> 0.655 | 0.882 -> 0.000 |
| smalln IP | 0.637 -> 0.753 | 0.860 -> 0.000 |

(`AF_FUZZ_REPAIR=1` calls `repairReachability()` before every check; raw: `fuzz/fuzz960_off.txt`, `fuzz/fuzz960_on.txt`.)
Repair removes the BFS-unreachable share completely but only partly restores recall: reachability from `entry_points_` is not
the main cause of the weak recall of tiny indices that grow by insertBatch (every new node links to the few bootstrap nodes
only). Not a full fix, so no automatic call was added to insertBatch (it would also change incremental insertBatch
throughput, CONTEXT.md D5 budget).

### Verification

- `cmake --build build-new -j16` rc=0, then `ctest -j8 --timeout 600` in `build-new`: 100 % passed, 0 failed out of 31
  (`verify/ctest.txt`; includes `test_reach_repair` and `test_fuzz_oracle`).
- `test_reach_repair`: crafted ring / two-component / zero in-degree / full-row replacement / overflow / tombstone / blocked graphs,
  max_rounds < 1 throws, save/load round trip, RoutingPQ overlay equals a fresh `replaceGraphEdges`. Mutation check
  (`scripts/mut.py`, `verify/mutants.txt`): 9 of 9 mutants killed (parent-edge protection removed, RPQ rebuild skipped, early
  return, tombstones counted, overflow ignored, round check removed, degree cap dropped, tombstoned sources allowed, pass 2
  removed).
- Unverified: SQ4U colocated-neighbor invalidation inside `repairReachability()` mirrors `insertBatch` but no test builds an
  index with an SQ4U store and then repairs it while searching; the A/B above used repaired copies that were saved and reloaded.
