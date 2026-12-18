# T4: concurrent insert (plan / commit), insertBatch phases, writer starvation

Date 2026-12-09. Branch `swarm-mission/arcflare-upper-layer-graph-20261209-015410-1170062-f1c4b1`, baseline of this task `d20528b` (end of T3), main-relative numbers against `b97e276`.
D7 bottom-up policy: a change is kept only if aggregate insert throughput improves >= 5 % at some thread count in {1, 2, 4, 8}, 1-thread insert does not regress by more than 2 %,
search QPS stays within +-1 % (noise), recall is not lower, all ctest pass and the serial result is bit-identical. Machine: AMD Threadripper 3990X (64 cores / 128 threads,
Zen 2, **AVX2 only**), the multi-thread runs use **8 distinct physical cores** (cpus 8-15, two CCXs, SMT siblings idle), every timed run under `flock -x /tmp/dig5_bench.lock` with
`taskset`, interleaved arms, medians of 3 (rows with another busy CPU in the same CCXs are dropped; the host runs other agents' jobs, so `load1` was 3-120 during the runs and
absolute numbers carry +-5-10 % noise, ratios inside one interleaved block carry less). AVX-512 / NEON: no SIMD kernel was touched, not measured, no Actions run.
"main" = `b97e276` built with the same flags and the same `tests/bench_insert.cpp` (only the `setInsertSq4uCandidates` call compiled out), same 80 % index (`grafted_u`).
"head" = `d20528b` built the same way. "final" = this branch.

## 1. Verdict

| # | change | status | evidence |
|---|---|---|---|
| 1 | `insert()` = `insertPlan()` (shared lock: sign encode, route()/SQ4U candidates, signDist re-score, alpha-RNG prune) + `insertCommit()` (exclusive lock); staleness window merged, tombstone / long window / epoch fall back to the in-lock search | **kept**, `ea1754d` | sift 8 threads: route 1274 -> 4862 pts/s, SQ4U candidates 9275 -> 20325; 1 thread unchanged (1354 vs 1356, 9877 vs 9860); fashion grown index byte-identical |
| 2 | `selectEntryPoints()` evaluates `activeCount()` once and prefetches the candidate rows | **kept**, `c3e3f6f` | SQ4U insert 1 thread +13.9 %, 8 threads +34 %; bit-identical (test S4 against a verbatim copy) |
| 3 | `prepareNodeEncoding()` / `applyNodeEncoding()`: multi-tier encoding computed under the shared lock | **kept**, `db1e469` | sift SQ4U 8 threads +11 %, fashion +36 %; 1 thread +0.5 % / +0.2 % |
| 4 | `insertBatch`: parallel encodings before the exclusive section, grouped parallel backlink commit | **kept**, `3faa070` | sift SQ4U batch 2/4/8 threads +8.7 / +25 / +31 %; route batch +0..3.7 % |
| 5 | writers announce themselves (`SoAGraph::lockExclusive`), readers `yieldToWriters()` (<= 1 ms) | **kept**, `a55f672` | 1 inserter + 7 saturated searchers: insert() 2-3 -> ~2000-5000 /s, p99 0.9-1.4 s -> 0.8-1.0 ms (section 5) |
| 6 | `SoAGraph::appendBatchEdges` for batches that are not the tail of the graph | **kept** (inside `ea1754d`) | pre-existing corruption: HEAD segfaults when `insert()` threads run during an `insertBatch` |
| 7 | group commit (one leader commits every queued plan after the reader drain) | **rejected**, not committed | +2.3 % at 4 threads, 0 % at 8 (section 6) |
| 8 | bench: `--n-threads` for `insert()`, `--search-threads`, `--recall`, `--warmup`, `--search-mode=hs` | kept (`bench:` commit) | tooling |
| - | insertBatch pipelining of phases 2/4 with the next batch's phase 3 | not done | phase 3 dominates the route batch; with SQ4U candidates the serial rest is ~7 us of 17 us per node at 8 threads (section 4.4) |

## 2. Design

### 2.1 insert()

```text
insertPlan(vec)                            insertCommit(plan)
  sign encode, fp16 row (no lock)            lockExclusive()
  yieldToWriters(); shared lock              addNode, raw_flat_ row, resetRawU8
    S = graph size                           plan usable?  plan.ok && epoch same && 0 <= new_id - S <= 64
    candidates: route() or SQ4U beam           window empty and no planned neighbour tombstoned -> use plan.pruned
    signDist re-score + sort + alpha-RNG       else merge: planned candidates minus tombstones
    prepareNodeEncoding(row)                        + nodes S..new_id-1 (not tombstoned, with out-edges), re-sort, re-prune
  release                                    not usable -> candidate search in-lock (the previous implementation)
                                             setNeighbors, backlinks, entry refresh, applyNodeEncoding, upper maintenance
```

* Serial execution has an empty window, so the committed graph is **bit-identical** to the single-lock version (test S1 compares the whole graph and every per-node store
  against a commit that discards the plan; fashion `aqindex` and the other 12 index files are byte-identical for 3000 route / SQ4U inserts and for 6000-row batches with 1/4/8 threads, `cmp`).
* **Staleness.** A node committed by another thread between plan and commit is not in the plan. At commit the candidate list is merged with the window `[S, new_id)` (skipping nodes
  without out-edges: an insertBatch that has not committed its edges yet) and re-pruned. That is the same candidate set a serial insert would have seen, except that
  the window nodes are scored by sign distance only and a planned neighbour removed in between is dropped (its occluding effect on other candidates is not undone: bounded, equal to
  `remove()` running right after the insert). A window longer than `kInsertMaxWindow = 64`, a tombstoned planned neighbour *in the pruned list* handled by the merge, or a changed
  `struct_epoch_` (rebuild / reorderForLocality / setRawFlat renumber ids; buildMultiTier / retrainKMeans / rebuildRoutingPQ / buildSQ4U / loadMultiTier change quantizers) discard the
  plan and search in-lock. The window cap bounds the cost of the merge, it is not a correctness protection (a mutation without it passes every test).
* **"Duplicate ids".** `insert()` always allocates a fresh id; there is no caller-supplied id to reject, so "concurrent inserts of the same id" does not exist in this API. The stress
  test inserts *identical vectors* from two threads at once instead (every returned id is unique, every row / sign code / encoding belongs to its id).
* **Lock discipline.** `graph_->mutex()` stays the single lock. `insertPlan` holds it shared (as `insertBatch` phase 3 already did), `insertCommit` exclusive. The exclusive section no
  longer contains the candidate search (the dominant cost), the prune, the sign re-score or the multi-tier encoding computation.
* **glibc starvation.** `std::shared_mutex` is reader-preferring; overlapping readers (concurrent planners, searchers) never leave the moment with no reader that a writer needs.
  Writers take the lock through `lockExclusive()` (announced while waiting), readers call `yieldToWriters()` first and hold off while a writer is announced, for at most 1 ms.

### 2.2 insertBatch

* Phase 1b (new): `prepareNodeEncoding` for every row in parallel under a shared lock. Phase 2 (exclusive) now only appends rows and copies the encodings in (inline encode when `struct_epoch_` moved).
* Phase 4 (exclusive): `addBatchBacklinks`: the reverse edges are binned by owner thread (`(target >> 4) % P`) in batch order and appended per owner, so every overflow row receives its ids in the same
  order as the serial loop (test S5; fashion batch results byte-identical for 1/4/8 threads). Serial for one thread or < 4096 pairs. Hierarchy maintenance stays in phase 4 (T1's rule:
  searchers must never see nodes without out-edges); the stress test runs an `insertBatch` concurrently with inserters, searchers and a remover and asserts every search returns k results.
* **Pre-existing bug fixed on the way.** `appendBatchEdges` assumed the batch is the tail of the CSR. An `insert()` or another `insertBatch()` between phase 2 and phase 4 corrupted the offsets
  (HEAD `d20528b`: a scratch program with 3 `insert()` threads and one `insertBatch` call on a 1500-node index exits with SIGSEGV; the corresponding S3 rounds pass after the fix). The tail case keeps its append path.

## 3. Correctness evidence

No race detector runs on this host (`vm.overcommit_memory=2` breaks TSan's shadow mapping). The oracle is a deterministic invariant
checker run after every stress round, plus deterministic plan -> other writer -> commit tests.

`tests/test_insert_concurrent.cpp` (ctest `test_insert_concurrent`):

| group | what | result |
|---|---|---|
| S1 | 120 serial inserts, planned == discard-the-plan-and-search-in-lock: forward lists, overflow lists, entry points, raw rows, RoutingPQ / SQ4U / centroid stores; route and SQ4U candidates | identical |
| S2 a-e | plan, then (a) insert of an identical vector, (b) remove of a planned neighbour, (c) remove + `rebuild()` + growth past the planned size, (d) 69 inserts, (e) `buildSQ4U()`; then commit | twin linked / tombstone not linked / stale plan discarded / in-lock fallback / stale encoding discarded |
| S3 | 3 configurations (route, SQ4U candidates, SQ4U + native upper) x 50 rounds: 4 inserters (two insert identical vectors), a 200-row `insertBatch` (4 threads, every second round), 2 searchers (SQ4U + hnsw_seed beam), a remover (2 of 3 rounds); after each round the checker walks the graph | see below |
| S4 | `selectEntryPoints` vs a verbatim copy of the old function, 5 graphs x 6 n x 3 seeds | 90 / 90 identical |
| S5 | `addBatchBacklinks` for 2 / 3 / 8 threads vs the serial loop | identical rows |
| S6 | 60 inserts + 6 removes against 6 searchers that never sleep; fails after 20 s | completes in ~40 ms |

Checker (after every S3 round): `size == first_new + ids handed out`, ids contiguous and unique; the fp16 row, the sign code and the multi-tier codes stored under each new id are the ones of the vector
inserted under it (cross-wiring between threads would show here); every new node has 1..2*max_edges+64 distinct forward edges to existing ids, no self loop; every forward edge has its backlink
(overflow or CSR of the target); overflow lists have no duplicates and every entry that comes from a new node is a forward edge of that node; no new node is tombstoned; entry points < size; `raw_flat_`
size; every searcher result had k entries; self-recall of the new vectors >= 0.95 (measured 1.0).

* **Repetitions.** The whole binary (S1-S6; S3 alone is 150 rounds, 7 500 rounds over 50 runs) was run 50 times: `pass=50 fail=0` (`taskset` 8 cpus, one run is 8-20 s; first run before the final `lockExclusive` RAII / phase-3 yield edit: pass=50 fail=0; re-run on the final binary: pass=50 fail=0). Plus `ctest` 32/32 (section 8).
* **Mutation checks** (a protection removed, test rebuilt and run, source restored and compared with `cmp`):

| mutation | result |
|---|---|
| commit under a shared lock instead of the exclusive one | abort in S3 (`per-node store 'raw_flat_' not grown on insert`) |
| window nodes not merged (stale plan used) | S2a fails (twin not linked), both candidate sources |
| tombstone check on the planned neighbours removed | S2b fails (removed neighbour linked, 2 checks per source) |
| epoch check on the plan removed | S2c fails (stale plan applied after ids were renumbered) |
| epoch check on the prepared encoding removed | S2e fails (`encodingMatches`) |
| `appendBatchEdges` tail-only (previous behaviour) | S3 crashes (SIGSEGV), `test_soa_graph` fails |
| `selectEntryPoints` candidate count 200 -> 199 | S4 fails 20 / 90 |
| reversed bin order in `addBatchBacklinks` | S5 fails 3 / 3 |
| `yieldToWriters()` returns immediately | S6 fails (writer starved for 20 s) |
| window cap `kInsertMaxWindow` removed | **no test fails** (cost bound only, see 2.1) |

## 4. Performance

### 4.1 insert() thread scaling (sift-128, 800 000 + inserts, `bench_insert single --n-threads=T`)

pts/s, median of the interleaved runs (3 per cell, 8 for 8 threads; x = vs main at the same thread count). Route = default candidate source, SQ4U = opt-in `setInsertSq4uCandidates`
(`main` has no SQ4U path). `head` = `d20528b`, `c4` = the four commits before the starvation fix, `final` = branch tip. 8000 inserts (route) / 20000 (SQ4U) after 200 untimed warm-up inserts.

| arm | 1 thr | 2 thr | 4 thr | 8 thr |
|---|---|---|---|---|
| main | 622 (x1.00) | 599 (x1.00) | 595 (x1.00) | 592 (x1.00) |
| head_route | 1308 (x2.10) | 1288 (x2.15) | 1322 (x2.22) | 1292 (x2.18) |
| fin_route | 1355 (x2.18) | 2213 (x3.69) | 3532 (x5.93) | 5323 (x9.00) |
| head_sq4u | 9851 (x15.84) | 9694 (x16.17) | 9418 (x15.82) | 9341 (x15.79) |
| c4_sq4u | 11306 (x18.18) | 17792 (x29.68) | 26430 (x44.40) | 25643 (x43.35) |
| fin_sq4u | 11206 (x18.02) | 17772 (x29.65) | 26231 (x44.06) | 30977 (x52.37) |

insert() latency p50 / p99 / max (us, medians of the runs):

| arm | 1 thr | 2 thr | 4 thr | 8 thr |
|---|---|---|---|---|
| main | 1545 / 3844 / 6712 | 2258 / 9869 / 2278779 | 2304 / 33990 / 243536 | 1784 / 105398 / 12950338 |
| head_route | 714 / 2221 / 6105 | 1033 / 4498 / 1200808 | 1030 / 7234 / 2928523 | 758 / 27946 / 6037276 |
| fin_route | 706 / 1729 / 3099 | 879 / 1927 / 3035 | 1102 / 2147 / 3236 | 1460 / 2624 / 4037 |
| head_sq4u | 85 / 126 / 2578 | 172 / 2496 / 3638 | 348 / 3058 / 11056 | 95 / 5859 / 1690666 |
| c4_sq4u | 84 / 123 / 1077 | 102 / 881 / 1074 | 127 / 938 / 1201 | 256 / 1236 / 1683 |
| fin_sq4u | 85 / 125 / 1026 | 102 / 884 / 964 | 128 / 940 / 1238 | 208 / 1083 / 1384 |

Absolute numbers carry the host-noise caveat in the header; in particular the 8-thread SQ4U cells were bimodal (about 20-21 k and 31 k pts/s) between interleaved blocks while other jobs
ran on the machine, for every arm alike; the medians above use all clean rows.

### 4.2 fashion-mnist-784 (D = 784, `encodeNewNodeMultiTier` is 29 us of a 1-thread insert)

6000 (route) / 12000 (SQ4U) inserts.

| arm | 1 thr | 2 thr | 4 thr | 8 thr |
|---|---|---|---|---|
| main | 916 (x1.00) | 932 (x1.00) | 905 (x1.00) | 857 (x1.00) |
| head_route | 1771 (x1.93) | 1898 (x2.04) | 1867 (x2.06) | 1760 (x2.05) |
| fin_route | 1776 (x1.94) | 2488 (x2.67) | 3451 (x3.81) | 4347 (x5.07) |
| head_sq4u | 4516 (x4.93) | 5452 (x5.85) | 5370 (x5.93) | 5082 (x5.93) |
| fin_sq4u | 4535 (x4.95) | 7229 (x7.76) | 10841 (x11.97) | 13091 (x15.28) |

insert() latency p50 / p99 / max (us, medians of the runs):

| arm | 1 thr | 2 thr | 4 thr | 8 thr |
|---|---|---|---|---|
| main | 870 / 4419 / 10379 | 1850 / 6708 / 16008 | 4062 / 11312 / 20977 | 8838 / 20098 / 30729 |
| head_route | 466 / 2073 / 4527 | 929 / 3058 / 8092 | 1982 / 5049 / 10266 | 4307 / 9163 / 14610 |
| fin_route | 467 / 2013 / 4548 | 697 / 2606 / 5408 | 1023 / 3498 / 5369 | 1671 / 4787 / 6568 |
| head_sq4u | 205 / 327 / 2077 | 338 / 1974 / 2154 | 690 / 2406 / 2734 | 1465 / 3381 / 3654 |
| fin_sq4u | 205 / 333 / 1955 | 251 / 1781 / 1901 | 320 / 1894 / 2154 | 514 / 2228 / 2615 |

### 4.3 insertBatch (sift, one 20000-row batch, `--n-threads=T`)

Route candidates (main-relative):

| arm | 1 thr | 2 thr | 4 thr | 8 thr |
|---|---|---|---|---|
| b1_route | 827 (x2.12) | 1601 (x2.14) | 3089 (x2.17) | 5646 (x2.17) |
| head_route | 834 (x2.14) | 1601 (x2.14) | 3048 (x2.14) | 5447 (x2.09) |
| main | 390 (x1.00) | 749 (x1.00) | 1423 (x1.00) | 2604 (x1.00) |

SQ4U candidates (relative to `head` = `d20528b`; `main` has no SQ4U path; `enc` = HEAD before the batch commit):

| arm | 1 thr | 2 thr | 4 thr | 8 thr |
|---|---|---|---|---|
| b1_sq4u | 11947 (x1.01) | 22116 (x1.09) | 39947 (x1.25) | 58434 (x1.31) |
| enc_sq4u | 11839 (x1.00) | 20353 (x1.00) | 32370 (x1.01) | 45303 (x1.01) |
| head_sq4u | 11822 (x1.00) | 20346 (x1.00) | 31925 (x1.00) | 44749 (x1.00) |

### 4.4 Where the time goes (phase timers on an instrumented copy, not committed; sift, SQ4U candidates, microseconds per insert)

| phase | 1 thread, before the `selectEntryPoints` fix | 1 thread, after it | 8 threads, after it |
|---|---|---|---|
| plan (shared lock, parallel) | 77 | 75 | 90 |
| wait for the shared lock (gate) | 0 | 0 | 81 |
| wait for the exclusive lock | 0 | 0 | 134 |
| exclusive: addNode + raw row + resetRawU8 | 6.2 | 2.4 | 3.1 |
| exclusive: window merge / re-prune | 0.1 | 0.1 | 3.0 (86 % of the commits had a non-empty window) |
| exclusive: setNeighbors + backlinks + entry refresh | 23.4 | 9.9 | 12.5 |
| exclusive: encodeNewNodeMultiTier | 5.8 | 4.8 | 5.9 |
| exclusive total | 35.6 | 17.3 | 24.7 |

(Three different instrumented builds on different runs; the 6.2 -> 2.4 us change of the `addNode` row was not isolated. The encoding row is now outside the exclusive section.)

* The entry-point refresh (every `4 * n_entry_points` = 128 inserts at sift) lived **inside the exclusive section**: `selectEntryPoints` called the O(N) `activeCount()` 31 times and drew its 200 random
  candidates one cache miss at a time: 2.3 ms per refresh = 18 us per insert = 17 % of a 1-thread SQ4U insert, and a 2.3 ms stall for every searcher. Now 0.4 ms (microbenchmark, 800k nodes).
* With a global reader-writer lock the aggregate rate is bounded by `1 / (plan / T + exclusive + hand-off)`: readers and the writer exclude each other, so the commit of one thread idles the planners of all
  others. At 8 threads the SQ4U insert is exclusive-bound (25 us at the time of the table, ~19 us after the encoding moved out, against ~75 us of plan / 8 = 9 us parallel). Route candidates plan for ~790 us, so the writer waits ~665 us for the
  readers to drain (T=8 before the fix: gate 142 + exclusive wait 665 + plan 790 + hold 48 us per thread cycle): route scales x3.8 at 8 threads, not x8.
* Group commit (item 7) does not change that: while the leader waits for the readers to drain, the finished planners queue instead of idling, but the wave `plan + T x commit` is the same.

## 5. Mixed insert + search and writer starvation

Sift cannot be used for this measurement: after **every** insert the next search of any kind pays an O(N) lazy rebuild (see section 7: `ensureRawU8` 382 ms, `ensureClusterTables` 382 ms at 800k nodes, under the
shared lock), so one inserter and one searcher on sift run at 1.3 inserts/s and 1.3 searches/s in every arm. The mixed numbers below therefore use a synthetic **angular** index (clustered Gaussians, N = 100 000, D = 100,
max_edges 48, SQ4U + native upper hierarchy; angular data skips the raw-u8 store and the SQ4U + hnsw_seed + pf2hop beam does not use the cluster tables; observed: no per-insert search stall on this index), `mixed_synth` (scratchpad program, not committed): T inserters call
`insert()` (route or SQ4U candidates) while S searchers call `searchBatch` (ef 48, k 10) without sleeping, 6 s, 8 pinned cores, medians of 3.

| inserters + searchers | candidates | build | inserts/s | insert p50 / p99 / max (us) | searches/s | search p99 (us) |
|---|---|---|---|---|---|---|
| 0 + 8 | route | plan/commit, no gate (4 commits) | 0 | 0 / 0 / 0 | 120523 | 97 |
| 0 + 8 | route | final | 0 | 0 / 0 / 0 | 120840 | 98 |
| 0 + 8 | route | HEAD d20528b | 0 | 0 / 0 / 0 | 119602 | 98 |
| 1 + 7 | route | plan/commit, no gate (4 commits) | 2 | 847964 / 1650498 / 1650498 | 106460 | 96 |
| 1 + 7 | route | final | 1942 | 496 / 953 / 1492 | 67140 | 241 |
| 1 + 7 | route | HEAD d20528b | 2 | 404266 / 1356626 / 1356626 | 106657 | 96 |
| 1 + 7 | SQ4U | plan/commit, no gate (4 commits) | 2 | 279292 / 1357936 / 1357936 | 106331 | 96 |
| 1 + 7 | SQ4U | final | 4993 | 166 / 839 / 1817 | 36261 | 999 |
| 1 + 7 | SQ4U | HEAD d20528b | 3 | 137184 / 919158 / 919158 | 105466 | 98 |
| 2 + 6 | SQ4U | plan/commit, no gate (4 commits) | 7 | 244632 / 2187929 / 2187929 | 88162 | 101 |
| 2 + 6 | SQ4U | final | 7497 | 212 / 1029 / 2751 | 22821 | 1154 |
| 2 + 6 | SQ4U | HEAD d20528b | 18 | 64450 / 512796 / 643666 | 89476 | 99 |
| 4 + 4 | route | plan/commit, no gate (4 commits) | 276 | 13045 / 38246 / 170049 | 55149 | 143 |
| 4 + 4 | route | final | 5555 | 668 / 1429 / 3967 | 15399 | 1424 |
| 4 + 4 | route | HEAD d20528b | 307 | 2572 / 402974 / 1613147 | 48422 | 551 |
| 4 + 4 | SQ4U | plan/commit, no gate (4 commits) | 322 | 10945 / 45024 / 190648 | 55406 | 132 |
| 4 + 4 | SQ4U | final | 6755 | 310 / 2552 / 6144 | 6655 | 2081 |
| 4 + 4 | SQ4U | HEAD d20528b | 415 | 1785 / 207297 / 2334749 | 52752 | 195 |
| 8 + 0 | SQ4U | plan/commit, no gate (4 commits) | 20482 | 266 / 1760 / 20996 | 0 | 0 |
| 8 + 0 | SQ4U | final | 24336 | 253 / 989 / 8252 | 0 | 0 |
| 8 + 0 | SQ4U | HEAD d20528b | 8721 | 124 / 12687 / 220480 | 0 | 0 |

* **Search only** (`0 + 8`): 119.6 k (HEAD) / 120.5 k (plan/commit) / 120.8 k (final) searches/s: parity.
* **Starvation (pre-existing, T1 finding 2).** With saturated searchers HEAD's writer waits for a moment with no reader at all: 1 inserter against 7 searchers gets 2-5 inserts/s with p50 0.14-0.4 s
  and max up to 1.4 s; the plan/commit rewrite alone does not change it (the writer is still the one that has to wait). The announce / yield pair turns that into ~5000 inserts/s with p99 below 1 ms, and
  search throughput falls from 105 k to 36 k /s (1 + 7, SQ4U candidates) because the searchers now actually share the lock with a writer that commits ~5000 times a second (a writer-preferring lock trades reader throughput for
  writer latency; the search p99 rises from 0.1 ms to ~1 ms). Search-only throughput is unchanged.
* The trade-off is large when inserters dominate: (4 + 4, SQ4U) searches go 52.8 k -> 6.7 k /s while inserts go 415 -> 6755 /s (search p99 0.2 ms -> 2.1 ms). Whether that is a win depends on the workload mix; `kWriterBackoffUs`
  (1 ms, not tuned) is the knob, and a variant that only holds readers off once a writer has waited a while was not tried.
* The (4 + 4) rows without the announce / yield pair (`c4`) show 276-322 inserts/s with p99 38-45 ms, HEAD 307-415 inserts/s with p99 0.2-0.4 s, final 5.5-6.8 k /s: the same effect with smaller readers.
* **Pure insert at 8 threads on this index** (`8 + 0`): HEAD 8.7 k /s (p99 12.7 ms, max 220 ms), plan/commit 20.5 k, final 24.3 k /s (p99 1.0 ms).

## 6. Rejected

* **Group commit** (leader election on a queue; the leader takes the lock once after the drain and commits every queued plan, waiters sleep on a condition variable). Same build otherwise (`enc` vs `enc + group commit`,
  sift SQ4U, interleaved, n=3, 0 busy rows): 4 threads 26418 -> 27014 (+2.3 %), 8 threads 30189 -> 30148 (-0.1 %); route 4 threads 3534 -> 3560 (+0.7 %), 8 threads 5300 -> 5203 (-1.8 %). Below the 5 % rule; the
  exclusive section, not the lock hand-off, bounds the rate (4.4).
* **Unbounded reader back-off** was not tried: a bounded 1 ms back-off already gives writers the lock, and an unbounded one lets a writer stream starve searchers.

## 7. Findings outside the change (not fixed here)

1. **Every insert invalidates two O(N) lazy stores.** `insert()` calls `resetRawU8()` (raw u8 store, rebuilt by `ensureRawU8`) and `encodeNewNodeMultiTier` calls `invalidateClusterTables()`; the next search that needs them rebuilds
   them under the shared lock: sift 800k, 1 thread: first search after an insert 386 ms for the SQ4U + hnsw_seed beam and for the fp16 beam (raw u8), 773 ms for the default / SQ4U-without-hnsw_seed beams (raw u8 +
   cluster tables), then 0.05-0.14 ms. Insert + search on the integer datasets (sift, fashion) therefore alternate at ~1/0.4 s whatever the lock does; the lock work above only shows up on data
   that skips these stores (angular) or with searches that do not follow inserts. A fix is incremental maintenance (append one row to `raw_s8_` / its norms, append the node to its cluster list) instead of reset.
2. First `insert()` after `load()` reallocates `raw_flat_` / CSR / overflow (~70 ms once): unchanged.
3. `build_index` still uses `insertBatch` with `route()`: no SQ4U store exists at that point (T3 open item).

## 8. Recall, search parity, tests

* **Grown-index recall is unchanged by concurrency.** `bench_insert single --recall-ef=E` maps the returned ids back to train rows and searches the 10 000 test queries (`searchBatch`, beam width E) on the index
  grown by 1 thread (the serial, bit-identical result) and by 8 concurrent threads (3 runs):

| dataset | candidates | threads | ef | nodes | recall@10 (annb) | recall@10 (id) | inserts/s |
|---|---|---|---|---|---|---|---|
| fashion | sq4u | 1 | 10 | 60000 | 0.99084 | 0.99083 | 4392 |
| fashion | sq4u | 8 | 10 | 60000 | 0.99084 | 0.99083 | 13132 |
| fashion | sq4u | 8 | 10 | 60000 | 0.99084 | 0.99083 | 13030 |
| fashion | sq4u | 8 | 10 | 60000 | 0.99084 | 0.99083 | 7918 |
| fashion | route | 1 | 10 | 60000 | 0.97586 | 0.97584 | 1437 |
| fashion | route | 8 | 10 | 60000 | 0.97596 | 0.97594 | 3594 |
| fashion | route | 8 | 10 | 60000 | 0.97596 | 0.97594 | 3599 |
| fashion | route | 8 | 10 | 60000 | 0.97594 | 0.97592 | 3583 |
| sift | sq4u | 1 | 24 | 1000000 | 0.96128 | 0.96045 | 9189 |
| sift | sq4u | 8 | 24 | 1000000 | 0.96130 | 0.96050 | 28772 |
| sift | sq4u | 8 | 24 | 1000000 | 0.96129 | 0.96049 | 28741 |
| sift | sq4u | 8 | 24 | 1000000 | 0.96129 | 0.96050 | 28021 |
| sift | route | 1 | 24 | 820000 | 0.78137 | 0.78021 | 1313 |
| sift | route | 8 | 24 | 820000 | 0.78138 | 0.78022 | 4870 |
| sift | route | 8 | 24 | 820000 | 0.78137 | 0.78021 | 4876 |
| sift | route | 8 | 24 | 820000 | 0.78137 | 0.78021 | 4882 |

  Differences are <= 0.0001 (concurrent graphs differ from the serial one where windows were merged; not isolated further); fashion route 0.97586 serial vs 0.97594-0.97596 concurrent. Measured with the build just before
  the final `lockExclusive` RAII / phase-3 yield edit (neither touches the graph).
* **Search parity of the final build vs `d20528b`** (80 % index, `arcflare bench`, 1 pinned core, interleaved, same flags as T3):

| dataset | beam | ef | recall head / final | QPS head (min-max) | QPS final (min-max) | final / head |
|---|---|---|---|---|---|---|
| fashion | auto | 16 | 0.7873 / 0.7873 | 18247 (17619-18419, n=8) | 18097 (17606-18235, n=8) | 0.992 |
| fashion | hs_u_pf2 | 16 | 0.786 / 0.786 | 33044 (32131-33290, n=8) | 32871 (20082-33197, n=8) | 0.995 |
| sift | auto | 48 | 0.7812 / 0.7812 | 10210 (8165-10328, n=8) | 10202 (9087-10267, n=8) | 0.999 |
| sift | hs_u_pf2 | 48 | 0.7794 / 0.7794 | 30722 (17686-31063, n=8) | 30543 (29756-30965, n=8) | 0.994 |

  Recall is identical; the QPS ratios are inside the min-max ranges of both arms (the same sign flips as in T3's parity table).
* ctest (final tree, clang 22, Release, `build-t0`, AVX2): `cd build-t0 && ctest -j 8 --output-on-failure` -> exit 0, 32 / 32 passed, 0 failed (the 31 of the baseline + `test_insert_concurrent`; no test is skipped by ctest).

## 9. Does anything approach 100x?

No. Main-relative aggregate insert throughput on this machine, 8 physical cores, sift-128 (800k + growth):

* `insert()`, same thread count: route x9.0 (5323 vs 592 pts/s at 8 threads), SQ4U candidates x52 (30977 vs 592; 8-run medians; 4 threads x44). One thread: x2.2 / x18.
* fashion-mnist (D = 784), `insert()` 8 threads: route x5.1 (4347 vs 857), SQ4U candidates x15.3 (13091 vs 857).
* `insertBatch`, 8 threads: route x2.2 over main's own batch (5646 vs 2604), SQ4U candidates x22 (58 434 vs 2604). Against main's single-thread `insert()` (622 pts/s) the SQ4U batch is x94, but that compares
  different APIs and thread counts and is not a like-for-like claim.
* The limit of this design is Amdahl on the global lock. The exclusive section of an SQ4U insert is ~12 us at 1 thread (addNode ~2.4, setNeighbors + backlinks + amortised entry refresh ~10; ~19 us at
  8 threads with the cache-line transfers and window merges) and readers and the writer exclude each other, so even with free planning the rate cannot exceed 1 / 12-19 us = 50-80 k inserts/s, against main's
  592-622 pts/s (x85-135 at most, with 8 cores measured at x52). The route-candidate path is plan-bound (~790 us per insert: 8 threads = ~5.3 k measured, ~10 k at best). More than 8 threads were not run, so nothing
  above 8 threads is claimed.
* The Insert + Search overall claim cannot be made: search throughput is unchanged (parity), and on integer datasets a search after an insert costs 0.4-0.8 s (section 7).

## 10. Risks / open

* The plan's candidate set is a snapshot: under high concurrency (>= 32 inserters) windows beyond 64 fall back to the in-lock search (previous behaviour, no regression, but no gain); not measured above 8 threads.
* Writer-preferring back-off lowers search throughput while inserts run (36 k vs 105 k /s in the 1 + 7 SQ4U case) and raises its p99 to ~1 ms; the 1 ms cap (`kWriterBackoffUs`) is a measured-nothing constant.
* Data-race freedom is argued by the lock discipline and checked by invariants, not by a race detector (TSan cannot run here). `struct_epoch_` is a plain integer read under a shared and written under the exclusive lock
  (`loadMultiTier` bumps it without a lock, as that call is documented as not thread-safe).
* The lazy O(N) stores (section 7) cap mixed workloads on integer data and are untouched.
* AVX-512 / NEON: no SIMD code changed, nothing measured; the new test is ISA independent but was only run on AVX2.
* A tombstoned occluder in the plan can leave a candidate pruned that a serial insert-after-remove would have kept (bounded, see 2.1).
