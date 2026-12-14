# D7 system U: native, mutable HNSW upper layers (2026-12-09)

Branch `swarm-mission/arcflare-upper-layer-graph-*`, base `b97e276` (main). Opt-in only: the default path, the index body format and every
index without a native hierarchy behave exactly as before (the whole `ctest` suite is unchanged and green, see Verification).

## 0. Verdict (adoption rule of CONTEXT.md D7, fixed before measuring)

| criterion | result | verdict |
|---|---|---|
| (1) equal-recall QPS vs graft within +-1 % (parity, hs_u_pf2 arm, n=9 median) | sift native/graft = +0.5 / +0.4 / 0.0 / -0.1 % at recall bands 0.90 / 0.95 / 0.97 / 0.99; fashion = +0.6 / +0.4 / +0.5 % at 0.95 / 0.97 / 0.99 (band 0.90 not interpolable: ef is floored at k=10 and gives recall 0.913; at that point +0.5 %) | **PASS** |
| (2) recall@10 after +20 % insert >= stale graft hierarchy | native-incremental and native-rebuilt are >= stale at all 6 (dataset, ef) points, by +0.0000 .. +0.0006 (sift ef 24: 0.8864 -> 0.8870; fashion ef 10: 0.9079 -> 0.9083); QPS within +-1 % | **PASS, but the margin is tiny**: in this in-distribution 80/20 split the level-0 beam reaches inserted nodes from a stale seed, so the stale hierarchy costs almost nothing |
| (3) insert throughput regression < 5 % (hierarchy maintained vs not) | insert(): sift -2.3 %, fashion -3.5 % vs graft (-2.1 / -2.6 % vs main); insertBatch (1 thread): sift +0.5 %, fashion -1.2 % vs graft | **PASS** (single insert is the closest to the limit: 36 us of maintenance per insert on average = 1/32 promoted x ~1.2 ms) |

**Adopt as opt-in** (`buildNativeUpper()` / `arcflare upper-build`; default path and every index without a native hierarchy are unchanged).
What it buys is structural, not speed: no hnswlib build (graft route = hnswlib build 242 s at sift 1M + parse/map ~1 s; native upper layers
= **5.0 s**, no external library), a hierarchy that is *correct* after insert/remove/rebuild/reorder, and ~1 ms (p99 1.0 ms, max 2.5 ms at sift 1M; not seconds) removal stalls.
Per-query speed is identical to the graft hierarchy (that is what criterion 1 measures). The honest recall benefit of
maintaining the hierarchy is ~0 on an in-distribution 80/20 split and visible only for out-of-distribution inserts (test U4: the stale
hierarchy never seeds inside the inserted region, 0/40 queries and 0/54 self-queries; native 35/40 and 46/54, equal to a rebuild).

**Stretch goal (100x vs main, D7 addendum): not reached; this change does not touch insert or search speed (measured multiples are
x1.00, section 4.5).** The profile shows why and what would: section 4.6.


## 1. Design

### 1.1 Representation

`HnswUpper` keeps its existing read representation (`off[id]` -> offset into `pool`; segment `[nlev][deg_1, nbrs...]...`), so
`descend`, `descendBatch`, the dense view, `remap`, `write` and the SQ4U upper-code copy are unchanged. A **native** hierarchy
(`native == true`, parameters `np = {M, ef_construction, seed}`) is mutated in place under the index's exclusive graph lock:

* a changed neighbour list is **copy-on-write**: the node's segment is re-written at the end of `pool`, `off[id]` is repointed, the
  old segment is counted in `garbage`; `compactPool()` re-packs when `garbage > 4096 && garbage * 2 > pool.size()`;
* `up_ids_` (lazy list of upper ids) makes entry repair and removal O(upper nodes) instead of O(N);
* `n_nodes` counts upper nodes.

*Why not "immutable CSR base + delta overlay".* The base layout already supports one-segment replacement; an overlay would need a
second lookup in every `nbrs()` call on the query path (`descendBatch` / `descendDenseBatch`, which are on the 77 us/query hot
path and must stay bit-identical). Copy-on-write keeps the query path untouched and gives standard HNSW incremental-insertion
quality (measured: incremental == rebuilt self-query reach, test U4).

*Stale-fraction trigger: decided against, replaced by exact maintenance.* The brief suggested "rebuild when overlay > 20 % or
entry tombstoned". With in-place maintenance there is no overlay to go stale. The two real staleness sources are handled
exactly instead: (1) entry removed -> `repairEntry` (best live node by (level, lowest id), O(upper nodes), deterministic, run inside
`remove()`; never an O(N) scan per query), (2) removed upper nodes -> physically unlinked and their in-neighbours re-connected
locally (`removeNode`). A first version relinked the whole hierarchy at 20 % tombstoned nodes; at sift 1M that is a multi-second stall
under the exclusive lock (native build of 31.4 k upper nodes = ~5 s), so it was replaced (numbers in 4.3).

### 1.2 Build, level draw, insertion, selection

* `drawLevel(seed, id, M)`: splitmix64 of `(seed, id)` -> `U in (0,1]`, `level = floor(-ln U / ln M)` (mL = 1/ln M, capped at 16),
  so `P(level >= 1) = 1/M` and the draw is a **pure function of (seed, id)**: build order and insert order do not matter, an
  incremental insert draws exactly the level a from-scratch build would.
* `buildNative`: ascending id order, only drawn-level >= 1 nodes, top-down: greedy ef=1 above the node's level, then per level an
  `ef_construction` best-first search over upper nodes only, diversity (heuristic) selection of <= M neighbours
  (keep c unless a kept s is closer to c than the owner is), back-links with re-selection of a full list. Max degree M at every
  upper level. If no id is drawn (tiny N) the lowest eligible id is promoted to level 1. Ties break on (distance, id).
* Distance: squared L2 between two **fp16 rows of `raw_flat_`** (exact, no SQ4 dependency, so the build works before
  `buildSQ4U`); angular/cosine use `1 - cos` on the stored (normalised) rows, matching the exact rerank. Inner product is rejected.
* Angular/cosine: rows with norm^2 < 1e-12 (zero rows that `insertBatch` stores for zero-norm vectors) are never promoted or
  linked; tombstoned ids are never promoted, never linked (`alive`).
* Deterministic given `(seed, M, ef_construction)` and the ids: verified bit-identical across builds (test U2) and across two
  implementations of the inner loops (sift/fashion sidecar md5 unchanged by the port experiments, section 3).

### 1.3 Maintenance hooks (`src/Index.cpp`)

| call | upper work |
|---|---|
| `insert()` | after the node is fully linked (level-0 edges, backlinks, multi-tier codes): `maintainUpperInsert(id, 1)`; non-promoted nodes (31/32) do nothing |
| `insertBatch()` | `maintainUpperInsert(base_id, n)` at the **end of Phase 4**, inside the same exclusive section that commits the level-0 edges (early-return paths take the lock themselves) |
| `remove()` | `maintainUpperRemove(id)` unless already tombstoned; non-upper ids cost one `isUpper` test |
| `rebuild()` / `reorderForLocality()` | the existing `remap()` path (now preserves `native`/`np`); reorder additionally invalidates the dense view and per-uid codes, which depended on the old ids |
| `buildNativeUpper()` | replaces any hierarchy (graft or native); callable after `buildMultiTier()` and before or after `reorderForLocality()` |

A mutation that changes the hierarchy calls `invalidateUpperCaches()` (dense view + `upper_sq4u_codes_` + `upper_pdsq8_codes_`),
which the next search batch rebuilds lazily (`ensureDense` / `ensureUpperSq4uCodes`: one O(N + n_upper*stride) pass). Cost
consequence: a promoted insert (1/M of inserts) followed by a flag-on search batch pays that pass; non-promoted inserts pay nothing.

### 1.4 Thread safety (what the code does, `src/Index.cpp` line numbers at the time of writing)

* One `std::shared_mutex` (`graph_->mutex()`) guards graph, `raw_flat_`, `entry_points_`; this change puts `hnsw_upper_` and its
  derived caches under the same rule. Readers: `search(query,k)` legacy path (1605), `searchBatch` (1690, 1785), `searchImplFlat`
  (3130-3132, unless the batch caller already holds it). Writers: `insert` (2024), `insertBatch` phases 2 and 4 (2163, 2260), `remove` (2281),
  `buildNativeUpper` (2333), `rebuild`, `reorderForLocality`, `replaceGraphEdges`.
* All native mutation runs inside the writers' exclusive section, so a reader never observes a half-written segment, a repointed
  `off[]`, or a dense view built from an old hierarchy. `ensureDense()` / `ensureUpperSq4uCodes()` run under a *shared* lock through
  `std::call_once`; the once-flags and code arrays are replaced only under the exclusive lock.
* **Finding 1 (bug found and fixed while testing):** `insertBatch` commits level-0 edges of the new nodes in Phase 4, a *separate*
  exclusive section from the Phase 2 allocation. Linking promoted nodes into the hierarchy in Phase 2 let a concurrent flag-on search
  descend onto a node without out-edges and return a single result (observed: `size 1`). Maintenance therefore runs in Phase 4.
* **Finding 2 (pre-existing, not changed):** glibc `std::shared_mutex` is reader-preferring; two searchers that re-enter the lock
  back-to-back starve a writer indefinitely (the concurrency test hung until the searchers slept 100 us between queries). Not a new
  hazard of this change, but it bounds the insert latency a production deployment can promise under saturated search load.

### 1.5 Persistence

`mt_hnsw_upper.bin` stays version 1. A native hierarchy appends an optional 24-byte trailer
`u32 'HNSM' | u32 1 | u32 M | u32 ef_construction | u64 seed`. Compatibility:

* an old (trailer-less / graft) file loads exactly as before, as a non-native hierarchy (test U7);
* a v1 reader that predates the trailer ignores trailing bytes (it never checked EOF), so a native sidecar still loads there as a
  plain hierarchy (checked: the main build `b97e276` runs the `native_u` indexes, section 4.1);
* the new reader rejects a present-but-invalid trailer (truncated, wrong magic/version, `M` or `ef` out of range, trailing garbage) as
  a whole -> `hnsw_seed` falls back to legacy seeding with the existing one-time warning, `load` still succeeds (tests U7).

### 1.6 CLI

`arcflare upper-build <idx_dir> [out_dir] [--m=32] [--efc=200] [--seed=42]` loads the index, calls `buildNativeUpper`, writes only
`mt_hnsw_upper.bin` (so `out_dir` can be a directory of symlinks to a read-only index, like `sq4u-build`). No Python binding (not trivial:
the SDK has no `hnsw_seed` plumbing for `graft_hnsw` yet).

### 1.7 Interaction with native-hnsw (A)

If the sibling mission `native-hnsw` lands, its `buildHnswGraph` calls `replaceGraphEdges`, which clears `hnsw_upper_` (and with it the
`native` flag); it then attaches its own `HnswUpper` via `setHnswUpper`, which is *non-native* here (no `np`, never maintained). A would
have to call `buildNativeUpper()` afterwards (or set `native/np` on the hierarchy it builds, using the same `drawLevel` so levels agree)
to get maintenance. Not implemented here.

## 2. Verification

* New test `tests/test_hnsw_upper_native.cpp` (ctest `test_hnsw_upper_native`), 10 groups: U1 structure (levels, degree <= M, ids < N,
  entry level == maxlevel, level-l links reach level >= l, fraction ~ 1/M, drawn level == stored level), U2 determinism (bit-identical
  rebuild, seed changes the result), U3 descent quality vs an exact-kNN synthetic hierarchy, U4 insert reaches new nodes (insert + insertBatch,
  non-native control sees 0/54 self-queries, incremental reach == from-scratch reach), SQ4U dense view and per-uid codes follow the mutated
  hierarchy, U5 remove (entry repair, 21/78 upper nodes removed: no live node links a tombstone and descent == rebuilt reference 23/40,
  double remove, whole hierarchy removed, `rebuild()` keeps it native and insert still maintains it), U6 reorder (remap, build after reorder,
  insert after reorder), U7 persistence (round trip, params, v1 file without trailer loads as non-native, 6 corrupt-trailer negatives), U8
  flag-off bit-identical (ids + distance bits) with/without a native hierarchy after insert/insertBatch/remove, plus error paths (M=1, efc=0,
  inner product, empty index throw), U9 concurrent search during insert/insertBatch, U10 angular: zero-norm rows and tombstoned ids are
  never promoted or linked (mutation-checked: disabling the zero-norm guard fails U10), cosine descent, insertBatch.
* "Fails on main": the test uses `buildNativeUpper`, `HnswUpper::native`, ... which do not exist on `b97e276`, so it does not build there;
  the behavioural contrast is asserted inside U4 (stale control vs native).
* Full suite (clang 22, Release, `-DARCFLARE_BUILD_TESTS=ON`): `cd build-t0 && ctest -j 8 --output-on-failure` -> exit 0, 30/30 passed,
  0 failed, 0 skipped (run after the last source edit: `ctest -j 8 --output-on-failure` exit 0, 30/30 passed).
* **TSan could not be run** on this host: `vm.overcommit_memory=2` makes TSan's shadow-memory `mmap` fail (clang has no TSan runtime
  installed; g++ -fsanitize=thread builds but aborts at start-up). Concurrency is covered by U9 (2 searchers + insert/insertBatch, SQ4U +
  hnsw_seed path, with the 100 us back-off from Finding 2) and by the lock-discipline analysis in 1.4, not by a race detector.
* Lint/format: the repository has no `.clang-format` / `.clang-tidy`; nothing to run.

## 3. Ports from the sibling native-hnsw (A) work (user decision: port only what helps B, with a test and a measurement)

| # | A idea | decision | evidence |
|---|---|---|---|
| 1 | prefetch of candidate rows + bitset visited set in `searchLayer` | **skipped (reverted)** | implemented and measured: native upper build, sift 1M, pinned core 5, flock, n=3 median: 5.30 s before vs 5.52 s after (noise +-5 %), sidecar bytes identical. D7 adoption rule needs >= +3 %; there is none. 63.8 M distance evaluations / 5 s = 81 ns each: it is evaluation-bound, not stall-bound |
| 2 | angular/cosine: zero-norm guard + alive mask | **adopted** | test U10 (zero rows and tombstones through `buildNativeUpper` and `insertBatch`; fails if the guard is removed). Distance for angular = `1 - cos` on the stored rows (A's formula), L2 otherwise |
| 3 | decode-cache thrash in `selectDiverse`; per-link copy-all-levels churn in `setList` | **measured, skipped** | instrumented build: 63.8 M evals, 6.67 M row decodes (10.5 %) for one sift-1M build, i.e. at most ~8 % of 5 s even if decodes were free (needs an fp16 x fp16 kernel, not a cache); the word-wise `setList` rewrite was part of the experiment in row 1 and gave no measurable gain, so the simple version stays |
| 4 | OpenMP per-node spinlock parallel build | **skipped** | not needed: native upper build of sift 1M = 5.0 s (31 407 upper nodes, 63.8 M evals) vs 242 s for the hnswlib build the graft route needs. A parallel build would also break the "deterministic given seed" property for no benefit at this size |
| 5 | remove()-time stalls: `repairEntry` O(upper nodes); bounded relink | **adopted, and relink replaced** | `repairEntry` scans the lazy `up_ids_` list. The 20 %-threshold relink was a ~5 s stall under the exclusive lock at sift 1M, so it was replaced by per-removal local reconnect (`removeNode`), measured below (4.3) |

## 4. Measurements

Host: AMD Threadripper 3990X (Zen 2, AVX2; AVX-512 / NEON / angular / IP **not measured**), clang 22.1.8 Release `-march=native`. The host is
shared with other agents' jobs; two runs of this section had to be repeated because of it. Every timed run: `taskset -c <core> flock -x /tmp/dig5_bench.lock ...`,
run only while **every other logical CPU of the pinned core's L3 complex (incl. its SMT sibling) was idle** (<=30 % busy, checked over the
whole run from /proc/stat; the first parity runs used the older rule "<= 4 busy cores of 128"), arms interleaved, `n >= 3` medians. Rows that
failed the isolation check are dropped (counts in the raw files). Recall = `recall_annb` from `arcflare bench`.
Raw data and drivers (scratchpad, not committed): `u_bench.py`, `u_main_search.py`, `u_ins.py`, `u_grow.sh`, `u_*analyze.py`, `u-*.jsonl`.

Indexes (from T0): sift-1M / fashion-mnist, `build_index` defaults (max_edges 64, k_clusters 256, alpha 1.2, L2, gorder), hnswlib M=32 efc=500 graft
(`graft_hnsw_graph`), then `arcflare sq4u-build` -> `grafted_u`. `native_u` = the same directory with only `mt_hnsw_upper.bin` replaced by
`arcflare upper-build <grafted_u> <native_u> --m=32 --efc=200 --seed=42` (identical level-0 graph and SQ4U store).
Arm hs_u_pf2 = `arcflare bench <idx> <h5> 10 1 EF 16 8 1 sq4u --hnsw-seed=1 --sq4u=1 --pf2hop=1`.

### 4.1 (a) Parity: native vs graft upper layer, hs_u_pf2, solo 1T, same level-0 graph, n=9

Command: `CORE=5 EFS="24,32,48,64,96" python u_bench.py sift u-par-sift9.jsonl 9 graft=grafted_u,native=native_u` (+ `EFS="16,20"` for the 0.90 band),
`CORE=5 EFS="10,12,16,24,32,48" python u_bench.py fashion u-par-fashion9.jsonl 9 graft=grafted_u,native=native_u`; bands = log-QPS linear interpolation
between adjacent ef points (the method of the B1/SQ4U specs).

sift (QPS median of 9, per-ef paired native/graft ratio median 1.001 .. 1.008):

| recall band | graft QPS | native QPS | native/graft |
|---|---|---|---|
| 0.9 | 54245 | 54497 | 1.0046 (+0.5%) |
| 0.95 | 39382 | 39553 | 1.0043 (+0.4%) |
| 0.97 | 31141 | 31126 | 0.9995 (-0.0%) |
| 0.99 | 18655 | 18637 | 0.9990 (-0.1%) |


fashion-mnist:

| recall band | graft QPS | native QPS | native/graft |
|---|---|---|---|
| 0.9 | None | None | n/a |
| 0.95 | 35189 | 35408 | 1.0062 (+0.6%) |
| 0.97 | 31533 | 31672 | 1.0044 (+0.4%) |
| 0.99 | 23702 | 23831 | 1.0054 (+0.5%) |

(fashion band 0.90: `ef >= k = 10` is the floor and already gives recall 0.9134 / 0.9132; QPS at ef=10: 38362 graft vs 38570 native = +0.5 %.)

The main build `b97e276` loads and runs `native_u` too (it ignores the trailer): hs_u_pf2 on `native_u` gives the same recall as on `grafted_u`
(sift ef 48: 0.9739 vs 0.9737; fashion ef 16: 0.9787 vs 0.9781, no fallback warning, run once each with `b97e276/build/cmd/arcflare bench`), so the sidecar change is backward compatible in the strongest sense.

### 4.2 (b) Staleness: +20 % inserted rows, graft(stale) vs native-incremental vs native-rebuilt

Setup: `build_index` on the **first 80 %** of train (`sift80.h5` / `fashion80.h5` = train[:0.8N], full test/neighbors),
hnswlib+graft (stale arm) or `upper-build` (native arms), then `bench_upper_dynamic <idx80> <full.h5> batch --n-threads=32 [--rebuild-upper] --consolidate --save=<out>`
inserts the remaining 200 000 / 12 000 rows with `insertBatch` (50 000 per call, D5 backlinks), then `rebuild()` (needed: without it the saved grown index has no
RoutingPQ blocks and `--hnsw-seed` silently falls back), then saves. The three arms share the identical level-0 graph and SQ4U store;
only the hierarchy differs: *stale* = graft, never maintained (25 274 nodes, as built on 80 %); *inc* = native, maintained during the inserts
(25 110 -> 31 407 upper nodes); *rebuilt* = `buildNativeUpper()` again after the inserts (31 407). Recall is vs the original full-train ground truth.
Command: `IDX_ROOT=art-grown2/<ds> CORE=5 EFS=... python u_bench.py <ds> out.jsonl 3 stale=stale,inc=inc,rebuilt=rebuilt` (hs_u_pf2 flags), n=3.

sift (ef 24 / 48 / 96) and fashion (ef 10 / 16 / 24):

sift:

| ef | arm | recall@10 (annb) | QPS median | QPS min-max | n | recall vs stale | QPS vs stale |
|---|---|---|---|---|---|---|---|
| 24 | stale | 0.8864 | 31710 | 31604-31790 | 3 | +0.0000 | 1.000 |
| 24 | inc | 0.8870 | 31827 | 31543-32019 | 3 | +0.0006 | 1.004 |
| 24 | rebuilt | 0.8870 | 31563 | 31551-31829 | 3 | +0.0006 | 0.995 |
| 48 | stale | 0.9499 | 18551 | 18523-18733 | 3 | +0.0000 | 1.000 |
| 48 | inc | 0.9500 | 18676 | 18488-18685 | 3 | +0.0001 | 1.007 |
| 48 | rebuilt | 0.9500 | 18668 | 18161-18737 | 3 | +0.0001 | 1.006 |
| 96 | stale | 0.9797 | 10198 | 10049-10235 | 3 | +0.0000 | 1.000 |
| 96 | inc | 0.9797 | 10094 | 8587-10149 | 3 | +0.0000 | 0.990 |
| 96 | rebuilt | 0.9797 | 10203 | 10136-10248 | 3 | +0.0000 | 1.000 |

fashion-mnist:

| ef | arm | recall@10 (annb) | QPS median | QPS min-max | n | recall vs stale | QPS vs stale |
|---|---|---|---|---|---|---|---|
| 10 | stale | 0.9079 | 25545 | 25103-25670 | 3 | +0.0000 | 1.000 |
| 10 | inc | 0.9083 | 25725 | 25100-25788 | 3 | +0.0004 | 1.007 |
| 10 | rebuilt | 0.9083 | 25711 | 24739-25736 | 3 | +0.0004 | 1.006 |
| 16 | stale | 0.9694 | 19895 | 19807-20068 | 3 | +0.0000 | 1.000 |
| 16 | inc | 0.9695 | 19924 | 19789-20006 | 3 | +0.0001 | 1.001 |
| 16 | rebuilt | 0.9695 | 19650 | 19600-20000 | 3 | +0.0001 | 0.988 |
| 24 | stale | 0.9806 | 15523 | 15395-15586 | 3 | +0.0000 | 1.000 |
| 24 | inc | 0.9809 | 15354 | 14698-15647 | 3 | +0.0003 | 0.989 |
| 24 | rebuilt | 0.9809 | 15472 | 15383-15562 | 2 | +0.0003 | 0.997 |

Recall of the grown indexes is lower than a from-scratch build (sift ef 96: 0.9797 vs 0.9937) for all three arms equally: that is the
level-0 quality of `insertBatch` backlinks + `rebuild()` without gorder, outside this task's scope.

### 4.3 (c) Insert throughput, build time, removal stall

Insert throughput, 80 % index, `taskset` one core, `OMP_NUM_THREADS=1`, `--n-threads=1`, points/s over the insert calls only (main = `b97e276` built with the same
flags and the same `tests/bench_insert.cpp`; graft = hierarchy present but not maintained; native = maintained). Command:
`CORE=6 python u_ins.py <ds> out.jsonl 3 <single|batch> <count>` (single: 3000 inserts of `insert()`; batch: one `insertBatch` of 12 000 (fashion) / 20 000 (sift)).

| dataset | mode | arm | points/s median | min-max | n | p50 us/call | p99 us/call | max us/call | vs main |
|---|---|---|---|---|---|---|---|---|---|
| fashion | batch | br_graft | 1031.6 | 1028.6-1036.0 | 3 | 11632713 | 11632713 | 11632713 | x1.003 |
| fashion | batch | br_native | 1019.1 | 1018.2-1021.4 | 3 | 11774816 | 11774816 | 11774816 | x0.991 |
| fashion | batch | main | 1028.2 | 1019.2-1031.4 | 3 | 11671240 | 11671240 | 11671240 | x1.000 |
| fashion | single | br_graft | 1101.6 | 1098.2-1106.0 | 3 | 724 | 3726 | 20771 | x1.010 |
| fashion | single | br_native | 1062.5 | 1053.2-1069.9 | 3 | 757 | 3794 | 21237 | x0.974 |
| fashion | single | main | 1090.5 | 1089.3-1091.4 | 3 | 730 | 3784 | 21044 | x1.000 |
| sift | batch | br_graft | 388.7 | 360.8-395.3 | 3 | 51449463 | 51449463 | 51449463 | x0.997 |
| sift | batch | br_native | 390.7 | 388.3-401.9 | 3 | 51189487 | 51189487 | 51189487 | x1.002 |
| sift | batch | main | 389.9 | 357.0-391.1 | 3 | 51293119 | 51293119 | 51293119 | x1.000 |
| sift | single | br_graft | 627.5 | 621.4-627.8 | 3 | 1493 | 3925 | 68354 | x1.002 |
| sift | single | br_native | 613.1 | 612.7-616.8 | 3 | 1526 | 4002 | 71310 | x0.979 |
| sift | single | main | 626.1 | 625.5-626.7 | 3 | 1492 | 3935 | 71779 | x1.000 |


Upper-layer build time, sift 1M (pinned core 5, flock, n=3): native 5.02 / 5.02 / 4.60 s (before the ports) and 5.07 / 5.09 / 4.82 s (after) for 31 407 upper nodes,
63.8 M distance evaluations; fashion 0.36 s (1 922 nodes). Graft: the hnswlib build the hierarchy is taken from took 242.1 s (sift, 48 threads; 136 s for the 80 % index),
parse + map = ~1 s. Command: `arcflare upper-build art/sift/grafted_u chk/old --m=32 --efc=200 --seed=42`.

Removal stall (`bench_upper_dynamic <idx> <h5> remove --remove=20000 --remove-upper=2000`, sift 1M, 31 407 upper nodes, core 5, CCX-isolated, flock, 3 runs, final code):

| index | non-upper id: p50 | any of 20 000 random ids: p99 / max | upper node (2 000 random): p50 / p99 / max | removing the entry |
|---|---|---|---|---|
| graft (tombstone only, unmaintained) | 0.0 us | 0.1 us / 0.2-4.0 us | 0.0 us / 0.1 us / 0.5-5.2 us | 0.0-0.1 us |
| native (local reconnect) | 0.1 us | 704-705 us / 1.04-1.05 ms | 721-724 us / 1.01-1.03 ms / 2.4-2.5 ms | 0.87-0.88 ms |

The "any id" p99 is the upper-node cost because 1/32 of ids are upper nodes. A full relink would have stalled about as long as the native build, ~5 s (estimate, not separately measured); the cost
of one removal is one pass over the upper nodes' lists (31 k x M compares) plus ~M small selections, independent of how many nodes were removed before
(an earlier run on a busier host gave p50 0.85-0.90 ms, p99 1.4-1.6 ms, max <= 3.8 ms).

### 4.4 Main-relative search, same index, hs_u_pf2 vs default

Command: `ARMS=... CORE=5 EFS=... python u_main_search.py <ds> out.jsonl <n>`; arms: `main_off` = `b97e276` default path (beam auto, no flags) on `grafted_u`;
`main_hs_u_pf2`; `br_hs_u_pf2` (this branch, same index); `br_native_hs_u_pf2` (this branch, `native_u`). sift: n=2 for ef 16/32/64/160, n=3 for ef 24/48/96
(the third pass was cut when the host saturated); fashion n=3.

sift (cells: recall@10 / QPS median (n)):

| ef | br_hs_u_pf2 | br_native_hs_u_pf2 | br_off | main_hs_u_pf2 | main_off |
|---|---|---|---|---|---|
| 16 | 0.8536 / 61415 (n=2) | 0.8536 / 63038 (n=2) | 0.8777 / 14344 (n=2) | 0.8536 / 60666 (n=2) | 0.8777 / 14170 (n=2) |
| 24 | 0.9169 / 49384 (n=3) | 0.9162 / 48038 (n=3) | 0.9283 / 12354 (n=2) | 0.9169 / 49715 (n=3) | 0.9283 / 12352 (n=3) |
| 32 | 0.9472 / 39488 (n=2) | 0.9469 / 41011 (n=2) | 0.9534 / 10916 (n=2) | 0.9472 / 39639 (n=2) | 0.9534 / 10958 (n=2) |
| 48 | 0.9739 / 29680 (n=3) | 0.9737 / 30003 (n=3) | 0.9774 / 9046 (n=2) | 0.9739 / 29444 (n=3) | 0.9774 / 9097 (n=3) |
| 64 | 0.9850 / 21564 (n=2) | 0.9848 / 23337 (n=2) | 0.9866 / 7802 (n=2) | 0.9850 / 23506 (n=2) | 0.9866 / 7787 (n=2) |
| 96 | 0.9937 / 15486 (n=2) | 0.9937 / 14942 (n=1) | 0.9944 / 6053 (n=2) | 0.9937 / 15581 (n=3) | 0.9944 / 6082 (n=3) |
| 160 | 0.9981 / 9881 (n=2) | 0.9980 / 9734 (n=1) | 0.9984 / 4390 (n=2) | 0.9981 / 9885 (n=2) | 0.9984 / 4386 (n=2) |

equal-recall QPS (log-linear interpolation between adjacent ef points), multiple vs main_off and vs main_hs_u_pf2
| band | br_hs_u_pf2 | br_native_hs_u_pf2 | br_off | main_hs_u_pf2 | main_off |
|---|---|---|---|---|---|
| 0.9 | 52344 (x3.925 off, x0.998 hs) | 51538 (x3.864 off, x0.983 hs) | 13431 (x1.007 off, x0.256 hs) | 52429 (x3.931 off, x1.000 hs) | 13338 (x1.000 off, x0.254 hs) |
| 0.95 | 38324 (x3.441 off, x0.997 hs) | 39555 (x3.551 off, x1.029 hs) | 11100 (x0.997 off, x0.289 hs) | 38422 (x3.450 off, x1.000 hs) | 11138 (x1.000 off, x0.290 hs) |
| 0.97 | 30944 (x3.212 off, x1.006 hs) | 31326 (x3.251 off, x1.019 hs) | 9585 (x0.995 off, x0.312 hs) | 30751 (x3.192 off, x1.000 hs) | 9634 (x1.000 off, x0.313 hs) |
| 0.99 | 17828 (x2.550 off, x0.961 hs) | 17985 (x2.572 off, x0.969 hs) | 6985 (x0.999 off, x0.376 hs) | 18559 (x2.654 off, x1.000 hs) | 6992 (x1.000 off, x0.377 hs) |

fashion-mnist:

| ef | br_hs_u_pf2 | br_native_hs_u_pf2 | main_hs_u_pf2 | main_off |
|---|---|---|---|---|
| 10 | 0.9134 / 38690 (n=3) | 0.9132 / 38820 (n=3) | 0.9134 / 37970 (n=3) | 0.9542 / 20155 (n=3) |
| 16 | 0.9787 / 29365 (n=3) | 0.9781 / 30184 (n=3) | 0.9787 / 29842 (n=3) | 0.9807 / 17152 (n=3) |
| 24 | 0.9910 / 23496 (n=3) | 0.9909 / 23406 (n=3) | 0.9910 / 23146 (n=3) | 0.9921 / 14514 (n=3) |

equal-recall QPS (log-linear interpolation between adjacent ef points), multiple vs main_off and vs main_hs_u_pf2
| band | br_hs_u_pf2 | br_native_hs_u_pf2 | main_hs_u_pf2 | main_off |
|---|---|---|---|---|
| 0.9 | n/a | n/a | n/a | n/a |
| 0.95 | 33149 | 33658 | 33175 | n/a |
| 0.97 | 30464 (x1.664 off, x0.989 hs) | 31147 (x1.701 off, x1.011 hs) | 30815 (x1.683 off, x1.000 hs) | 18307 (x1.000 off, x0.594 hs) |
| 0.99 | 23926 (x1.599 off, x1.013 hs) | 23828 (x1.592 off, x1.008 hs) | 23629 (x1.579 off, x1.000 hs) | 14967 (x1.000 off, x0.633 hs) |

No search function is edited by this change (hooks are in insert/insertBatch/remove/reorder/rebuild only; `HnswUpper` gains members); the x0.96-1.03 spreads
at single bands are run-to-run noise of the n=2..3 medians (the n=9 parity runs above give +-0.5 %).

### 4.5 Insert/Search multiples vs main

| metric | main (b97e276) | this branch | multiple |
|---|---|---|---|
| search, hs_u_pf2 vs main default, equal recall (sift) | 1.00 | x3.87 / 3.45 / 3.21 / 2.55 (bands 0.90 / 0.95 / 0.97 / 0.99), same as main's own hs_u_pf2 (this branch / main hs_u_pf2 = x0.96-1.00) | no change vs main's best |
| search, fashion bands 0.97 / 0.99 | 1.00 | x1.66-1.70 / x1.59 (main's own hs_u_pf2: x1.68 / x1.58) | no change vs main's best |
| insert() points/s, 1T | sift 626 / fashion 1091 | 613 (native) / 628 (graft) ; 1063 / 1102 | x0.98 / x0.97 (native); x1.00 / x1.01 (graft) |
| insertBatch points/s, 1T | sift 390 / fashion 1028 | 391 / 1019 | x1.00 / x0.99 |

### 4.6 Where insert time goes (profile) and the Amdahl bound

No `perf`/`valgrind` on this host, so phase timers (`std::chrono`, instrumented copy of this tree, not committed; 1 pinned core; sift 80 % index, native hierarchy):

| phase | insert() (3000 inserts, us/insert) | share | insertBatch (20 000 pts) | share |
|---|---|---|---|---|
| neighbour search `BeamSearcher::route` (+ prune in batch Phase 3) | 2777 | **91.5 %** | 55.5 s (2 775 us/pt) | **99.3 %** |
| addNode + raw_flat + resetRawU8 | 90 | 3.0 % | | |
| prune + setNeighbors | 42 | 1.4 % | (inside Phase 3) | |
| backlinks (`addOverflowEdge`) + entry-point refresh | 43 | 1.4 % | Phase 4 commit 0.12 s | 0.2 % |
| `encodeNewNodeMultiTier` + id map | 39 | 1.3 % | Phase 2 alloc+encode 0.13 s | 0.2 % |
| **upper-layer maintenance (this change)** | **36** (1/32 promoted: ~1.2 ms each) | **1.2 %** | 0.128 s (205 us per promoted node) | **0.23 %** |
| lock acquisition | 0.04 | ~0 | ~0 | ~0 |

(The profiled single-insert run was slower in absolute terms than the clean runs above, 329 vs 613 points/s, because another job touched the core's
complex during it; the shares are what matter. The graft arm of the same profile has route at 93.7 %.)

**Dominant bottleneck: insert = one full sign-bit beam search per point.** `insert()` takes the *exclusive* graph lock before `route()`
(`src/Index.cpp:2024-2060`), so every search is blocked ~1.5 ms per insert; `insertBatch` runs `route()` for all points in parallel under a shared lock (Phase 3).
Search: the 77 us/query split from D6 (setup 9.4, seed 12.3, beam 52.0, rerank 3.0): the beam is the bottleneck; the seed is 16 %, which
bounds any upper-layer change at 1/(1-0.16) = 1.19x even if the seed were free (the measured upper-layer variants here change it by 0 %).

Top 3 candidate changes by expected multiple (none implemented or measured here; Amdahl with route share r = 0.92 (insert) / 0.99 (batch)):

1. **Replace the sign-bit `route()` by the query-path SQ4U/RoutingPQ beam for candidate generation** (then exact-fp16 prune): a query costs 33 us (ef 48) to 64 us (ef 96)
   vs 1500 us per `route()` -> kernel factor ~25-45x; bound `1/((1-r) + r/K)` = **~8.6-10x** for insert() at K=25..45 (cap 1/(1-r) = 12.5x) and ~21-34x for batch at 1T (cap 143x). Risk: graph quality (recall of the grown index) must be re-measured.
2. **Run `route()` for `insert()` under the shared lock and commit under a short exclusive section** (what `insertBatch` already does): removes the 1.5 ms exclusive stall for searchers and lets T threads insert at once;
   the exclusive part is ~8 % (addNode, prune, backlinks, codes, upper) -> bound `1/(0.08 + 0.92/T)` = **5.1x at T=8, 9.2x at T=32, 12.5x at T=infinity** throughput.
3. **Parallelise the sequential Phase 1/2/4 + upper maintenance of `insertBatch`** (per-node `encodeNewNodeMultiTier`, `appendBatchEdges`/backlinks under one lock): 0.7 % of 1T time (0.4 s of 55.9 s), but at 32 threads Phase 3 shrinks to ~1.7 s and the sequential part (0.43 s) would be ~20 % -> up to x1.25 more at T=32; Amdahl cap for batch at T=32 vs 1T is 55.9/(1.73+0.43) = ~26x.

Only (1) x (2)/(3) together can approach 100x, and only as aggregate multi-thread throughput (~10 x ~10); 100x single-thread latency is bounded by Amdahl at ~12x
even with a free `route()`.

## 5. Risks and open issues

* Single `insert()` of a promoted node costs ~1.2 ms (36 us averaged): -2.3 / -3.5 % throughput, close to the 5 % limit; at M=16 (1/16 promoted) it would double.
* `invalidateUpperCaches()` forces an O(N + n_upper x stride) dense-view/code rebuild at the next flag-on search batch after any promoted insert or upper removal
  (an O(N) scan of `off[]` plus a copy of n_upper x stride bytes; not timed); an insert-search ping-pong workload pays it every 32nd insert. An in-place patch of the dense view was not attempted.
* The in-distribution benefit for recall is ~0 (4.2); only OOD inserts show the structural advantage. The adoption rests on parity + maintainability + build cost, not on a recall gain.
* `descend()` of a *non-native* hierarchy still scans all ids when the entry is tombstoned (existing behaviour, deliberately untouched for bit-identity).
* A saved native hierarchy is trusted (`np` is validated, links are range-checked, structure is not re-verified for degree <= M or level monotonicity).
* TSan unavailable (above); angular was tested only structurally (U10), not benchmarked; no AVX-512/NEON measurement.

## 6. Research basis (only sources from `research-A-hierarchy.md`, `research-B-dynamic.md`, `research-C-search.md` that informed a decision here)

* hnswlib `hnswalg.h` (`mult_ = 1/log(M)`, one level draw per element, entry updated when a taller node arrives; research-B S23, research-C #8):
  https://raw.githubusercontent.com/nmslib/hnswlib/master/hnswlib/hnswalg.h  -> level draw, entry handling, diversity selection.
* Malkov & Yashunin, HNSW, arXiv 1603.09320: https://arxiv.org/abs/1603.09320  -> Alg. 1/4 (insertion, heuristic selection) restricted to levels >= 1.
* Munyampirwa et al., "Down with the Hierarchy: The 'H' in HNSW stands for Hubs", arXiv 2412.01940: https://arxiv.org/abs/2412.01940  -> why a stale upper layer
  costs little on in-distribution data (level 0 hubs reach the region), consistent with 4.2; the reason this adoption is argued on maintainability/build cost.
* Xiao et al., MN-RU, arXiv 2407.07871: https://arxiv.org/abs/2407.07871  -> unreachable points after HNSW updates/deletes; motivates re-connecting in-neighbours instead of leaving dead links.
* Weaviate PR 13031 (tombstoned entrypoint repaired inside `Delete()` under a lock): https://github.com/weaviate/weaviate/pull/13031 and
  Qdrant PR 11443 (reseed from live points when entry points are deleted): https://github.com/qdrant/qdrant/pull/11443  -> deterministic entry repair at removal time, not per query.
* Dobson Manohar et al., ParlayANN, arXiv 2305.04359: https://arxiv.org/abs/2305.04359  -> deterministic builds as a design goal (here: pure (seed, id) level draw, ascending insertion order).
* Singh et al., FreshDiskANN, arXiv 2105.09613: https://arxiv.org/abs/2105.09613  -> physical neighbour re-connection on delete (local repair rather than global rebuild).
* Yang & Zhao, Slipstream, arXiv 2606.02992: https://arxiv.org/abs/2606.02992  -> candidate change 1/2 context (insert cost dominated by the search; reuse of recent candidates).

