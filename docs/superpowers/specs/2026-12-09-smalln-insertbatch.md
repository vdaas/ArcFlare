# T-smalln: insertBatch on a small multi-tier index (2026-12-09)

Status: **approved by the user (2026-12-09) as an exception to CONTEXT.md D5** ("insertBatch always adds the O(1) overflow
backlink"), with `kSmallNMaxAfter = 2048`; recorded as CONTEXT.md D7. Originally written on branch `swarm/t-smalln-20261209`
while the approval was pending.
The perf gate below was fixed BEFORE any perf measurement.

## Problem

`insertBatch()` on an index with a few nodes leaves most new nodes without edges (fuzz `smalln` cells: recall
0.34..0.46 mean-min, self-retrieval 0.21..0.33, up to 88% of nodes unreachable from the entry points).

## Root cause (E0, observation only, instrumentation not committed)

Phase 2 re-picks `entry_points_` from ALL nodes when `base_id % 65536 < n` (`Index.cpp` insertBatch, right after
`addNode`, edges still empty). With base 4 and n 38 seven of the eight entries are edgeless batch nodes
(`E0 batch base_id=4 n=38 ep_linked=1 ep_batch=7`); Phase 3 `route()` from an edgeless seed returns only the seed,
`cid >= base_id` candidates are dropped, so `new_adj` is empty (`empty_new_adj=11` of 38) and Phase 4 adds neither
forward edges nor backlinks. Evidence over 40 seeds per metric (smalln): unreached > 0 occurs in 12/16/16 seeds
(L2/Angular/IP); 42 of those 44 seeds also had `empty_new_adj > 0` (342/350/267 empty adjacency lists in total), and
no seed had `empty_new_adj > 0` without unreachable nodes. The two exceptions (Angular seed 327, IP seed 407) are a
different mechanism: unreachable nodes appear right after a single `insert()` that follows `remove()`
(`route()` skips tombstoned entry points, BeamSearcher.hpp:140; entry points are not refreshed by `remove()`;
mechanism inferred, not separately proven). They remain after the fix (16 of 450 seeds, all first appear at `insert`).

## Change

`src/SmallN.cpp` / `include/arcflare/SmallN.hpp`: RAII guard `SmallNRepair`, constructed by `insertBatch()` (one
line + one include in `Index.cpp`). If the index is multi-tier, has no `HnswUpper`, `max_edges > 0`, held
`1..64` nodes before the batch and `<= 2048` after it, the destructor calls `rebuildGraphBruteForce(64, n_threads)`
(exact in-cluster neighbours, O(N^2 D), replaces all edges and drops overflow backlinks). Every other call is untouched.
The batch itself (ids, fp16 rows, multi-tier codes) is produced by the unchanged code, so the id contract holds.

## Arms tried (fuzz smalln, 3 metrics, seeds `7 + 8*(metric + 3*j)`, floors off)

40 seeds per metric (`j = 0..39`), per-seed minimum over all checks of the case. Columns per metric (L2 / Angular / IP):
recall(wide) min, self-retrieval min, seeds with unreached > 0. Acceptance: recall >= 0.95, self >= 0.9, unreached 0.

| arm | L2 | Angular | IP |
|---|---|---|---|
| A0 baseline (main) | 0.545 / 0.583 / 12 | 0.484 / 0.458 / 16 | 0.637 / 0.667 / 16 |
| F1 insert() for the whole batch | 0.889 / 0.708 / 3 | 0.871 / 0.833 / 5 | 0.826 / 0.875 / 7 |
| F1+F3 insert() head to 65 nodes, rest batch without entry re-selection | identical to F1 | identical to F1 | identical to F1 |
| F2 repair (rebuildGraphBruteForce) after the batch | 1.000 / 1.000 / 0 | 1.000 / 1.000 / 2 | 1.000 / 1.000 / 1 |
| F2 + retrain (buildMultiTier, K = N/4) | 0.976 / 1.000 / 0 | 0.997 / 1.000 / 2 | 0.950 / 1.000 / 2 |
| F1 + retrain + rebuild | identical to F2+retrain | identical | identical |
| F1 + rebuild | identical to F2 | identical | identical |

Larger set (`j = 40..189`, 150 seeds per metric): A0 0.429 / 0.500 / 45, 0.411 / 0.292 / 53, 0.508 / 0.542 / 42;
F2 1.000 / 1.000 / 8, 1.000 / 1.000 / 6, 1.000 / 1.000 / 2. The remaining F2 unreached seeds (16 of 450 in total)
all first appear at a single `insert()` after `remove()`, not at an insertBatch.

Findings: retraining the routing codebook and clusters is NOT needed and slightly hurts (recall min 0.95..0.997);
the graph, not the codebook, was the defect. F1 alone is insufficient (the insert() graph of a few dozen nodes is
poor). F2 and F1+rebuild give the same numbers; F2 is chosen because it keeps insertBatch's single-lock id
allocation (contiguous ids under concurrent writers) and its exact stored fp16 bits (insert() rounds Angular
vectors twice).

## Perf gate (pre-registered)

1. Benchmark-path machine code unchanged: for every symbol of `Index.cpp.o`, `ScanTier.cpp.o`, `SetIndex.cpp.o`
   the disassembly (relocation-normalised) of the patched build equals the main build, except `insertBatch` itself
   (the guard) and symbols that are new. Search hot functions must be byte-identical.
2. Bench index identical to main on ann-benchmarks datasets: `build_index M=0` + hnswlib graft + sq4u-build
   (`scripts/ci_compare_bench.py` build procedure); the saved index directory (CSR + overflow, all `mt_*.bin`) and the
   `AF_DUMP_IDS` result ids of a fixed query set are byte-equal to a main-built index. The bench build path has
   `has_multi_tier_ == false` during `insertBatch`, so the guard must not engage.
3. Timing (only if (1) or (2) fails or is inconclusive; flock + taskset 1 core, A/A null first, interleaved same-index
   A/B): equal-recall QPS ratio >= A/A null lower bound and median >= 1.0 on every dataset x band.
4. `insertBatch` at size > 64: unchanged (guard not engaged, asserted by test) in time and recall (interleaved
   A/B vs main, A/A null first); the added cost at size <= 64 is reported (O(N^2 D) up to N = 2048).

Any failure: the arm is not shipped.

## Perf gate results (2026-12-09, same host, clang 22.1.8 Release -march=native; host load average 320-520 during timing, flock + taskset 1 core)

1. Machine code (`scratchpad/cmpobj.py`: `objdump -d -r` per function, addresses normalised) main `216e33b` vs patched:
   `Index.cpp.o` 418 functions, 417 identical, 1 differs = `ArcFlareIndex::insertBatch` (the guard); `ScanTier.cpp.o` and
   `SetIndex.cpp.o` byte-equal (`cmp`). No search function changed. PASS.
2. Bench-path index identity (build_index M=0, shared hnswlib file, graft `bfs`, `sq4u-build`; main binaries vs patched
   binaries, plus a second main build as A/A): fashion-mnist-784-euclidean 13 files, lastfm-64-dot 12 files,
   sift-128-euclidean 13 files, all byte-equal (A/A also byte-equal, so the build is deterministic); `AF_DUMP_IDS` of the
   1-thread bench run (sq4u / pdsq8 hs flags) equal (sha256 prefix identical). PASS on these three datasets. Not run:
   glove-100 (scantier_res build), nytimes, gist; the guard needs `has_multi_tier_ == true` during `insertBatch`, which no
   bench build has.
3. Timing not needed (1) and (2) pass.
4. `insertBatch` at size > 64 (not engaged), interleaved main / patched / main again, 9-11 rounds each:
   N0=200 + 500 (D=64, Angular): patched/main 0.998, A/A null range 0.992..1.010; N0=100 + 1000 (D=128): 1.002, null
   0.992..1.013; N0=65 + 60 (D=128): 1.016, null 0.978..1.023. Result ids and recall@10 identical (hash equal). PASS.
   Added cost when engaged (N0 <= 64 before the batch), one call, same protocol:

| N0 + batch | D | metric | main ms | patched ms | recall@10 main -> patched |
|---|---|---|---|---|---|
| 10 + 60 | 128 | L2 | 0.43 | 22.3 | 1.000 -> 1.000 |
| 10 + 500 | 128 | L2 | 2.3 | 239 | 0.106 -> 0.998 |
| 10 + 1990 | 128 | L2 | 8.6 | 1056 | 0.023 -> 0.967 |
| 64 + 1984 | 128 | L2 | 8.9 | 1366 | 0.106 -> 0.964 |
| 10 + 1990 | 960 | L2 | 163 | 8260 | 0.016 -> 0.895 |
| 10 + 1990 | 64 | Angular | 5.2 | 651 | 0.030 -> 0.964 |

The cost is O(N^2 D) and is paid once per call that starts at <= 64 nodes; after that the index is above the gate.
Recall above N ~ 200 was measured only with these random-Gaussian cases (fuzz and the unit test cover N <= ~200).
Known limits: the guard reads `nodeCount()` without a lock (same as the existing bootstrap test in insertBatch);
a batch that would leave more than 2048 nodes, or an index with an HnswUpper, keeps the old behaviour (bug remains).
