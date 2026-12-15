# T3: insert()/insertBatch() speed-up (route() internals, SQ4U candidate beam)

Date 2026-12-09. Branch `swarm-mission/arcflare-upper-layer-graph-20261209-015410-1170062-f1c4b1`. D7 bottom-up policy: a change is kept only if the
target metric improves >= 5 % (insert), nothing else regresses (search QPS within +-1 %, recall not lower), all ctest pass and the default path is
bit-identical; everything else is reverted and recorded here. Machine: Threadripper 3990X (Zen 2, AVX2 only), 1 pinned core (6), `flock -x /tmp/dig5_bench.lock`,
runs where another CPU of the core's L3 complex was busy are dropped, interleaved arms, medians. Baseline "main" = `b97e276` built with the same flags and the same
`tests/bench_insert.cpp`, same 80 % index (`grafted_u`). AVX-512 / NEON: not measured (Actions only, not run).

## 1. Verdict

| # | change | status | evidence |
|---|---|---|---|
| 1 | `BeamSearcher::route()`: thread-local visited bitmap, reused heaps, adjacency prefetch (default path) | **kept**, commit `d28439d` | insert x2.2 sift / x2.1 fashion vs main; ids and `RouteStats` identical to the previous implementation (reference test); grown index byte-identical |
| 2 | opt-in SQ4U candidate beam `setInsertSq4uCandidates(on, ef)` | **kept (opt-in)**, commit `0fe4acd` | insert x14.8 sift / x5.9 fashion, insertBatch x25.7 / x5.2; recall of the grown index **higher**, see section 4 |
| 3 | prefetch next candidate's adjacency in the SQ4U beam | **kept**, commit `7f5786d` | +8.1 % sift insert(), +7.1 % fashion, +6.9 % sift insertBatch over #2; grown index byte-identical |
| 4 | batched + prefetched overflow backlinks (`addOverflowEdges`) | **reverted** | +0.5 % sift / +0.1 % fashion insert(), +2.9 % insertBatch over #3 (< 5 %) |
| 5 | `AlphaRNGPruner::prune` template instead of `std::function` | **not committed** | prune 59 -> 44 us (route mode) and 16.5 -> 12.3 us (SQ4U mode) at fashion = ~2 % of insert; sift prune is 0.3 us |
| 6 | move `resetRawU8()` to batch level, reuse route distances | **not done** | addNode + raw_flat + resetRawU8 = 2.2 us/insert (steady state); signDist re-score 2-4 us/insert: both < 5 % even if free |

## 2. Where insert time goes

Phase timers on an instrumented copy of the tree (not committed), 1 pinned core, steady state (20000 inserts sift / 12000 fashion; the first insert after `load()`
reallocates raw_flat_/edges, ~70 ms once, which inflates short runs), us per `insert()`:

| phase | sift route (main logic) | sift SQ4U beam | fashion route | fashion SQ4U beam |
|---|---|---|---|---|
| candidate generation | 733 (95.7 %) | 79 (70.3 %) | 530 (82.9 %) | 130 (64.8 %) |
| signDist re-score + sort | 2.2 | 4.1 | 3.4 | 7.2 |
| alpha-RNG prune | 0.3 | 0.7 | 59.4 | 16.6 |
| addNode + fp16 row + resetRawU8 | 2.2 | 2.2 | 2.7 | 2.7 |
| setNeighbors | 1.0 | 1.0 | 0.5 | 0.3 |
| backlinks (`addOverflowEdge`) + entry refresh | 21.5 | 20.7 | 12.5 | 15.1 |
| `encodeNewNodeMultiTier` | 5.5 | 4.8 | 31.1 | 29.0 |
| total | 766 | 113 | 640 | 201 |

`route()` at sift: 15 559 sign-distance evaluations, 792 hops, 128 candidates per insert (k = max_edges = 64, k' = 2k). Its per-visit cost was dominated by the
`ankerl::unordered_dense::set` (probe + insert per neighbour, rehash growth, allocation per call) and by cold loads: the first 16 neighbours of each hop were never
prefetched and the next candidate's adjacency was loaded only when it was popped.

## 3. Change 1: route() internals (default path, bit-identical)

Ladder on the sift 80 % index, `bench_insert single --count=1500`, points/s, three interleaved sessions (the absolute level drifts with host load, so compare only inside a session; variants were
selected with a scratch environment switch and every variant produced the identical candidate checksum, 3 repetitions each, spread < 1 %):

| session | variant | pts/s | vs that session's baseline |
|---|---|---|---|
| A | baseline (hash set per call) | 640 | 1.00 |
| A | + prefetch the first 16 neighbours of each hop | 712 | 1.11 |
| A | + thread-local hash set (no allocation per call) | 770 | 1.20 |
| A | thread-local stamp array instead of a hash set | 910 | 1.42 |
| A | stamp array + first-16 prefetch | 990 | 1.55 |
| B | baseline | 603 | 1.00 |
| B | + first-16 prefetch | 676 | 1.12 |
| B | visited bitmap + touched list + first-16 prefetch (kept) | 995 | 1.65 |
| B | + visited tested before tombstone (kept) | 1004 | 1.66 |
| B | + prefetch the adjacency of the next candidate (kept) | 1143 | **1.90** |
| C | all of the above | 1122 | 1.00 |
| C | + thread-local heaps / + overflow-row data prefetch / both (kept) | 1125 / 1148 / 1150 | 1.00 / 1.02 / 1.02 |
| C | + multi-line sign prefetch (fashion rows are 208 B) | 1128 (fashion +0.3 %) | dropped |
| A' | bitmap + first-16 prefetch, prefetching only not-yet-visited neighbours (one extra bitmap probe per prefetch) | 927 vs 985 without the filter | -6 %, dropped |

(In the committed numbers of section 4.2 the change measures x2.21 on sift: those runs use 20000 inserts against a baseline that has the same per-call costs, and a quieter host.)

Equivalence: `tests/test_beam_searcher.cpp` keeps a verbatim copy of the previous `route()` and compares ids and `RouteStats` on random kNN graphs with overflow edges,
3 % tombstones, duplicate / tombstoned / out-of-range entry points, a visit cap, 700 nodes added between calls (bitmap resize) and 4 concurrent threads (mutation-checked:
a destructor that leaves half the bits set fails the new tests, 150 + 100 id/stat mismatches in the sequential tests and 179 per thread in the concurrent one). Grown-index check: `bench_upper_dynamic` single (1500 inserts) and batch (1500) on fashion, saved, `cmp` of `aqindex`,
`mt_sq4u.bin`, `mt_routing_pq_codes.bin`, `mt_meta.bin`, `mt_cids.bin` against the previous build: identical.

## 4. Change 2/3: SQ4U candidate beam (opt-in)

`ArcFlareIndex::setInsertSq4uCandidates(true, ef)` (not persisted, default off). Candidates come from a best-first beam of width `ef` (default `max_edges`) over CSR + overflow
edges with the asymmetric SQ4U distance to the new row (decoded fp16 row, SRHT, optional projection: the same transform `encodeNewNodeMultiTier` uses for its record), seeded by
the upper hierarchy's greedy descent when one is attached, else by the global entry points. Only ids below the pre-insert size are visited. The candidates then go through the
unchanged signDist re-score + alpha-RNG prune. Falls back to `route()` without an SQ4U store / multi-tier codes and for raw inner product (SQ4U is an L2 order).

### 4.1 Graph quality (the grown index gets better, not worse)

Setup as in the native-upper spec 4.2: 80 % index (`grafted_u`, stale hierarchy for all arms), `bench_upper_dynamic batch --n-threads=32 --consolidate` inserts the remaining
200 000 / 12 000 rows, `rebuild()`, saved; `arcflare bench ... sq4u --hnsw-seed=1 --sq4u=1 --pf2hop=1`, recall@10 (annb) vs the original full-train ground truth (deterministic).
`route` = default path, `sq4u E` = beam width E.

sift:

| ef | route | sq4u 32 | sq4u 48 | sq4u 64 | sq4u 96 | sq4u 128 | sq4u 192 |
|---|---|---|---|---|---|---|---|
| 24 | 0.8864 | 0.9152 | 0.9275 | **0.9350** | 0.9334 | 0.9308 | 0.9263 |
| 48 | 0.9499 | 0.9692 | 0.9757 | **0.9796** | 0.9787 | 0.9774 | 0.9754 |
| 96 | 0.9797 | 0.9910 | 0.9935 | **0.9948** | 0.9944 | 0.9943 | 0.9936 |

fashion-mnist (ef 10 / 16 / 24; ef 8 equals 10 at the `ef >= k` floor):

| ef | route | sq4u 32 | sq4u 48 | sq4u 64 | sq4u 96 | sq4u 128 | sq4u 192 |
|---|---|---|---|---|---|---|---|
| 10 | 0.9079 | 0.9240 | 0.9275 | **0.9294** | 0.9290 | 0.9283 | 0.9270 |
| 16 | 0.9694 | 0.9857 | 0.9885 | **0.9902** | 0.9898 | 0.9896 | 0.9886 |
| 24 | 0.9806 | 0.9936 | 0.9949 | **0.9955** | 0.9954 | 0.9955 | 0.9952 |

The optimum is `ef = max_edges` (64) on both datasets (measured; the reason was not isolated). The mechanism behind the quality gain was also not isolated; the observations are:
`insertBatch` re-sorts the candidates by the noisy sign-bit distance and truncates to `max_edges`, which keeps only ~75 % of a node's true 10 nearest neighbours for both candidate sources
(unit test C3: 0.746 route vs 0.747 SQ4U on the batch path, 0.989 vs 1.000 for `insert()` on clustered synthetic data), so the gain does not come from the forward-list truncation alone;
keeping the SQ4U order through the prune changed nothing (section 5). The from-scratch build (`build_index`) still uses `route()`: no SQ4U store exists at that point, so the quality gain is
for grown indexes only.

Search QPS on the same grown indexes (timed, core 5, n = 3 medians, 0 busy rows), equal `ef`:

| ds | ef | route recall / QPS | sq4u 64 recall / QPS | QPS ratio |
|---|---|---|---|---|
| sift | 24 | 0.8864 / 31790 | 0.9350 / 32680 | 1.028 |
| sift | 48 | 0.9499 / 18751 | 0.9796 / 19207 | 1.024 |
| sift | 96 | 0.9797 / 10283 | 0.9948 / 10814 | 1.052 |
| fashion | 10 | 0.9079 / 25384 | 0.9294 / 26451 | 1.042 |
| fashion | 16 | 0.9694 / 19784 | 0.9902 / 20799 | 1.051 |
| fashion | 24 | 0.9806 / 15276 | 0.9955 / 16198 | 1.060 |

At (nearly) equal recall (sq4u 64 swept at more ef values, n = 3):

| ds | route point | sq4u 64 point | QPS ratio |
|---|---|---|---|
| sift | ef 48: 0.9499 / 18751 | ef 28: 0.9492 / 29371 | 1.57 |
| sift | ef 96: 0.9797 / 10283 | ef 48: 0.9796 / 19207 | 1.87 |
| fashion | ef 16: 0.9694 / 19784 | ef 12: 0.9742 / 23768 | 1.20 (recall +0.005) |
| fashion | ef 24: 0.9806 / 15276 | ef 13: 0.9816 / 23061 | 1.51 |

### 4.2 Insert throughput

Command: `python t3_ins.py <ds> out.jsonl 3 <single|batch> <count> main=...,route=<HEAD bench_insert>,sq4u=<HEAD bench_insert --cand=sq4u>` (arms interleaved, 1 thread / `--n-threads=1`, core 6,
CCX-idle gate; 0 of 36 runs dropped). `single` = `insert()` x 20000 (sift) / 12000 (fashion, all remaining rows), `batch` = one `insertBatch` of 20000 / 12000 rows on the 80 % index.
`route` is the default path (change 1 only), `sq4u` is the opt-in path (changes 2 + 3, `ef` = max_edges = 64). Median points/s over n = 3:

| ds | mode | main (b97e276) | route (default, HEAD) | x main | sq4u (opt-in, HEAD) | x main |
|---|---|---|---|---|---|---|
| sift | insert() | 596.3 (595.6-597.1) | 1318.3 (1316.7-1319.1) | **x2.21** | 9572.7 (9549.5-9586.8) | **x16.05** |
| sift | insertBatch | 401.7 (400.7-402.6) | 852.4 (844.0-856.4) | **x2.12** | 11718.4 (11568.9-11729.1) | **x29.17** |
| fashion | insert() | 704.6 (704.3-708.3) | 1462.2 (1459.4-1472.5) | **x2.08** | 4437.9 (4416.3-4451.5) | **x6.30** |
| fashion | insertBatch | 1020.3 (982.5-1025.7) | 1460.5 (1449.1-1460.7) | **x1.43** | 5560.3 (5546.9-5574.7) | **x5.45** |

(Main's absolute numbers differ from the 3000-insert runs of the native-upper spec 4.3 (626 / 1091): the longer runs grow the graph further and amortise the one-off first-insert reallocation.)
Per-commit steps on the same protocol: change 1 alone, 3000 / 1500 inserts: sift insert() 646 -> 1341 (x2.08), fashion 1215 -> 2112 (x1.74), insertBatch x2.13 / x1.43 (commit message of `d28439d`);
change 3 over change 2: +8.1 % / +7.1 % / +6.9 % (section 1). Insert latency (sift, `insert()`, medians of the 3 runs, p50 / p99 / max us): main 1568 / 4359 / 67769, route 695 / 2337 / 69868, SQ4U path 85 / 125 / 66551 (the exclusive graph lock is held
for the candidate search, so p50/p99 are also the stall a concurrent searcher sees; the max is the one-off reallocation of the first insert).

Search parity of the default path (HEAD vs main, same 80 % index, hs_u_pf2 and default beam, core 5, n = 3 medians, 0 busy rows; the search functions are untouched, only `route()`,
which no benchmarked beam calls, and its inline callers changed):

| ds | beam | ef | recall main / HEAD | QPS main | QPS HEAD | HEAD / main |
|---|---|---|---|---|---|---|
| sift | auto | 48 | 0.7812 / 0.7812 | 10079 | 10074 | 1.000 |
| sift | hs_u_pf2 | 48 | 0.7794 / 0.7794 | 30453 | 29955 | 0.984 |
| fashion | auto | 16 | 0.7873 / 0.7873 | 18100 | 18209 | 1.006 |
| fashion | hs_u_pf2 | 16 | 0.7860 / 0.7860 | 32816 | 32925 | 1.003 |

(Recall is low because the index holds 80 % of the rows and the ground truth is the full train set; it is identical across builds. The sift hs_u_pf2 -1.6 % is inside the min-max ranges
of both arms (29348-30232 vs 29458-30498) and had the opposite sign in the earlier run of the first commit (+1.4 %): host noise, not a code effect.)

## 5. Rejected / not done

* **Batched backlinks** (`SoAGraph::addOverflowEdges`: same pushes in the same order, headers and tails of the target rows prefetched 16 / 8 ahead; equality test against the loop):
  sift insert() 9502 -> 9549 (+0.5 %), fashion 4440 -> 4446 (+0.1 %), sift insertBatch 11585 -> 11916 (+2.9 %), default route path +0.1 / +1.0 %. Below 5 %: reverted. The 20 us of
  backlinks per insert at sift is not the cache-miss on the overflow headers.
* **Template prune**: prune avg us at fashion 59.4 -> 43.8 (route mode) and 16.6 -> 12.3 (SQ4U mode), i.e. ~2 % of an insert; sift prune is 0.3-0.7 us. Not committed (patch is a 4-line change
  to `AlphaRNGPruner::prune`, keeping a `std::function` overload for the other callers).
* **`resetRawU8()` at batch level / reuse of route distances**: steady-state addNode + raw row + resetRawU8 is 2.2 us/insert, the signDist re-score 2.2-7.2 us; neither can reach 5 %.
* **Keeping the SQ4U order instead of re-sorting by signDist** (candidates stay in SQ4U order before the prune): fashion recall 0.9904 vs 0.9896 at ef 16 (no change). Not kept.
* **`encodeNewNodeMultiTier`** is 29 us per insert at fashion (14 % in SQ4U mode; K-means assignment 256 x 1024 on a SIMD kernel already): no quick win.
* Amdahl: with the SQ4U beam the candidate generation is still 65-70 % of an insert; the rest (backlinks 7-18 %, encode 4-14 %, prune 8 % at fashion) is each below the 5 % bar alone.

## 6. Risks and open items

* The SQ4U path is **opt-in and L2/angular only**; it needs `buildSQ4U()` (so it cannot speed up `build_index`'s own insertBatch, where no SQ4U store exists yet) and multi-tier codes; otherwise it silently
  uses `route()`. A future step could bootstrap an SQ4U store before the build.
* Recall on the grown index was measured on two datasets after +20 % inserts and `rebuild()`; not measured at 1M-scale growth from a small seed, nor on angular datasets (only the structural
  unit test C5), nor with the native (maintained) hierarchy.
* `route()` now keeps a thread-local bitmap of `graph.size()/8` bytes per calling thread (128 KB per thread at 1M nodes) for the life of the thread.
* The one-off reallocation of raw_flat_/CSR/overflow on the first insert after `load()` (~70 ms at sift 800k) is not addressed.
* AVX-512 / NEON: no SIMD kernel was changed (only prefetches and scalar logic); no Actions run.
