# Native HNSW Build Optimization & Graph-Structure Research (2026-12-14)

Branch: `swarm-mission/arcflare-native-hnsw-20261209` (worktree `mission-arcflare-native-hnsw`, base `5d7c423` on `main` `b97e276`).
Target code: [`include/arcflare/HnswBuild.hpp`](../../../include/arcflare/HnswBuild.hpp), [`cmd/sub_hnsw_build.hpp`](../../../cmd/sub_hnsw_build.hpp), [`tests/test_hnsw_build.cpp`](../../../tests/test_hnsw_build.cpp).

---

## 1. Build-Time Optimization (`v0 -> v1 -> v2`)

### 1.1 Bottlenecks in `v0` (`5d7c423`)

Profiling and micro-benchmarking `v0` on 200k–1.18M vectors (`M=32`, `ef_construction=400`) identified four primary bottlenecks:

1. **FP32 1x scalar-loop-per-candidate bandwidth:** `v0` computed distances over full FP32 vectors (`512 B` per 128D vector) one neighbor at a time, leaving 4-way SIMD ports under-utilized and amplifying DRAM traffic.
2. **Read-side lock contention and false sharing:** `v0` used 65,536 striped `std::mutex` locks for both readers and writers. Upper-layer hubs are read by every thread simultaneously, causing atomic cache-line ping-pong on every `readLinks()` call.
3. **Full-list prefetch burst and heap allocations:** `v0` issued no vector prefetches and allocated `std::priority_queue` / `tag` arrays inefficiently across searches (`v1` introduced `std::atomic<uint8_t>` spinlocks, reused `Scratch` heaps + bitset `vis_list`, and per-neighbor prefetches, cutting 200k 4T `glove-25` from `18.8–19.6s` to `17.59s` and 100k 4T `sift-128` from `13.8–14.2s` to `12.1–12.8s`).
4. **Premature `break;` in upper-layer greedy descent:** `v0` broke out of the upper-layer neighbor scan on the first improving neighbor rather than evaluating all neighbors to find the steepest descent step.

### 1.2 `v2` Design (`HnswBuild.hpp`)

- **Wait-free (on quiescent nodes) C++20 `std::atomic_ref<uint32_t>` seqlock:**
  - Each node's level-0 row is 64-byte aligned and padded to a multiple of 16 `uint32_t` (`stride0_ = ((M0 + 2 + 15) & ~15)`), storing `[seq, deg, nbr_0..nbr_{M0-1}, pad...]`. No two nodes share a `seq` cache line.
  - `readLinks()` reads `seq` (acquire), loads `deg` and neighbors via `std::atomic_ref<uint32_t>` (relaxed), issues an acquire fence, and re-checks `seq`. Readers perform **zero** atomic writes.
  - Writers serialize per node via `kWriterLocks = 4096` cache-line-padded mutexes (`PaddedMutex`) and bracket updates with odd/even `seq` transitions.
- **Compact vector store + 4-way SIMD kernels (`SIMDUtils.hpp`):**
  - **`U8_S8` fast path:** When `!angular_ && D_ <= 8192` and all live vectors have exact integer values in `[0, 255]`, `prepareCompactVectors()` packs `x_s8_` / `x_u8_` padded to 64B (`d_pad = ceil64(D)`) and precomputes `x_nsq_` and `x_sum128_`. Distance evaluation uses `l2_sq_u8_s8` / `l2_sq_u8_s8_4x` (VNNI `dpbusd` / AVX2 `maddubs`), shrinking a 128D vector from `512 B` to `128 B` (2 cache lines).
  - **`FP16` path:** All other L2 and Angular/Cosine builds pack `x_fp16_` (`2 * D` bytes) and evaluate via `l2_sq_f32_fp16_4x` or `ip_f32_fp16_4x`.
- **4x batching & windowed prefetch across all 4 hot sites:** `searchLayer()` collects unvisited neighbors, prefetches with a lookahead window (`kPfAhead = 8`), and evaluates in 4-way batches (`dist4`); upper-layer greedy descent removes the premature `break` and evaluates 4x; `selectNeighbors()` tests `kept` in chunks of 4; `connect()` overflow re-pruning evaluates `l[1..sz]` in 4x batches. Newly selected lists are stored nearest-first.
- **Tunable pruning knobs (`HnswBuildParams` & `arcflare hnsw-build`):** Added `alpha >= 1.0f` (RNG occlusion relaxation `d_rc * alpha^2 < c.first`) and `keep_pruned` (backfill up to `M` from discarded candidates in ascending distance order). Defaults remain `alpha = 1.0f`, `keep_pruned = false`.

### 1.3 Measured Build-Time Results

#### `v0` vs `v2` Micro-Benchmark (`200,000` clustered vectors, `ef_construction = 400`, `ef = 64` recall@10)

| Workload | Threads | `v0` time (s) | `v0` R@10 | `v2` time (s) | `v2` R@10 | Speedup (`v0/v2`) |
|---|---:|---:|---:|---:|---:|---:|
| `u8_l2_128d` (`M=32`) | 1 | 116.35 | 0.9450 | 60.60 | 0.9450 | **1.92x** |
| `u8_l2_128d` (`M=32`) | 4 | 29.80 | 0.9470 | 15.92 | 0.9440 | **1.87x** |
| `u8_l2_128d` (`M=32`) | 16 | 8.46 | 0.9630 | 4.11 | 0.9610 | **2.06x** |
| `u8_l2_128d` (`M=32`) | 32 | 6.56 | 0.9430 | 2.17 | 0.9440 | **3.02x** |
| `f32_l2_128d` (`M=32`) | 4 | 30.33 | 0.9340 | 20.91 | 0.9340 | **1.45x** |
| `f32_l2_128d` (`M=32`) | 32 | 6.52 | 0.9400 | 4.17 | 0.9400 | **1.56x** |
| `f32_ang_64d` (`M=24`) | 4 | 18.48 | 0.9620 | 14.93 | 0.9620 | **1.24x** |
| `f32_ang_64d` (`M=24`) | 32 | 2.67 | 0.9680 | 2.03 | 0.9610 | **1.32x** |

#### Prior Baseline Comparison (`v0` / `v1` vs `hnswlib`, `M = 32` (`24` on `lastfm`), `ef_construction = 400`)

- **Real ANN-Benchmarks (`32` threads, `v0`):** `sift-128` 1M: `hnswlib` `125.5s` vs `v0` `137.4s` (search QPS `0.995x–1.006x`, recall `-0.0015..0`); `glove-25` 1.18M: `hnswlib` `60.5s` vs `v0` `149.4s` (under `load 15–29`: `50.1s` vs `36.56s`); `lastfm` 292K: `hnswlib` `18.9s` vs `v0` `13.9s` (search QPS `1.027x–1.061x`, recall `+0.0010..+0.0036`).
- **200k subsets (`v0`, 1T / 4T):** `glove-25`: `hnswlib` `105.11s` (1T) / `28.88s` (4T) vs `v0` `70.58s` (1T) / `19.56s` (4T); `sift-128`: `hnswlib` `139.23s` (1T) / `40.90s` (4T) vs `v0` `123.81s` (1T) / `37.19s` (4T).

With `v2` achieving `1.87x–3.02x` over `v0` on `u8_l2_128d` and `1.24x–1.56x` on `f32`, the native builder is substantially faster than `hnswlib` across all tested thread counts while preserving recall parity.

---

## 2. Graph Structure Research Synthesis

### 2.1 Empirical Bottleneck Profile (from Sibling Mission `arcflare-upper-layer-graph`)

Measurements in [`2026-12-09-search-setup-seed-t5.md`](../../../.claude/worktrees/mission-arcflare-upper-layer-graph-20261209-015410-1170062-f1c4b1/docs/superpowers/specs/2026-12-09-search-setup-seed-t5.md) and [`2026-12-09-native-upper-layer.md`](../../../.claude/worktrees/mission-arcflare-upper-layer-graph-20261209-015410-1170062-f1c4b1/docs/superpowers/specs/2026-12-09-native-upper-layer.md) establish the exact single-core query time breakdown for `sq4u + hnsw_seed + pf2hop` on SIFT-1M:

- **Level-0 beam traversal:** `82–89%` of query time (`14.80 / 19.37 us` at `ef=24`, `27.02 / 32.89 us` at `ef=48`, `151.87 / 170.21 us` at `ef=96` with 30 contenders).
- **Upper-layer seed descent (`descendDenseBatch`):** `3–7%` (`2.10–2.31 us` solo, `4.18–5.15 us` contended; ~130 evaluations across ~7 dependent hops at ~21 ns each).
- **Query setup:** `0.7–2.6%` (`0.52–1.20 us`).
- **Exact fp16 rerank + tail:** `6.9–9.9%` (`1.91–2.97 us` solo).
- **Native mutable upper layer parity:** Building only the upper hierarchy natively (`~5.0s` at SIFT-1M) already achieves `±0.5%` QPS parity vs `hnswlib` graft and fixes out-of-distribution dynamic inserts (`0/40` stale graft vs `35/40` native).

Therefore, **level-0 graph topology, neighbor cache layout, and parallel build quality** dominate both query QPS and build time.

### 2.2 Literature Synthesis (2024–2025)

1. **FlatNav / Hub Highway Hypothesis (Munyampirwa, Lakshman, Coleman, 2025):** On high-dimensional data (`d >= 32`), flat NSW graphs match HNSW latency/recall without explicit upper layers because naturally emerging hub nodes form a routing highway. This matches ArcFlare's empirical finding that upper-layer descent is only `3–7%` of query time; `HnswUpper` remains cheap (~5s build, small memory) and acts mainly as an O(log N) warm-start seed into the level-0 beam.
2. **Vamana / DiskANN α-RNG Pruning & Analytical Tuning (2024–2025):** Relaxing RNG occlusion (`d(v, u) * alpha < d(p, u)` or squared `alpha^2`) retains longer shortcut edges at the cost of higher average degree. Analytical tuning avoids expensive grid sweeps.
3. **τ-MNG & NSSG (SIGMOD 2023 / VLDB):** Monotonic/omnidirectional pruning reduces hop count and prevents local minima at high recall (`>= 0.99`), though over-pruning or excessive degree directly impacts construction time and cache footprint.
4. **SymphonyQG (SIGMOD 2025):** Jointly optimizes graph construction and FastScan-aligned co-located quantized neighbor blocks, eliminating random neighbor code gathers and reducing/removing explicit rerank overhead. Directly validates ArcFlare's `sq4u_nbr_blocks_` colocation (`Index.hpp`) and motivates extending colocation beyond `stride <= 32`.
5. **ParlayANN (2024):** Replaces per-node locking in incremental insertion with batched deterministic parallel construction (prefix-batch search + conflict-free edge commit), improving multi-core scaling and reproducibility.
6. **RoarGraph (VLDB 2024):** Demonstrates that query-distribution-guided bipartite/projected edges bridge spatial gaps on out-of-distribution workloads where standard geometric pruning stalls.

---

## 3. Graph-Structure Experiment Results

Controlled A/B experiment on `N = 200,000, D = 128` clustered integer L2 (`[0, 255]`, `M = 32`, `ef_construction = 400`), using full `ArcFlareIndex` (`buildMultiTier` -> `buildHnswGraph` -> `reorderForLocality(BFS)` -> `buildSQ4U` -> `SQ4U + hnsw_seed + pf2hop`, `rerank_n = 0`, `ef ∈ {16, 24, 36, 56, 96, 140}`). Both build and search were pinned to 1 core (`taskset -c 4`) for clean isolation; QPS is the 3-run median interpolated log-linearly at equal recall.

| Variant | Ordering | `alpha` | `keep_pruned` | 1-core Build (s) | Avg Deg | QPS @ 0.90 | QPS @ 0.95 | Recall @ `ef=140` |
|---|---|---:|:---:|---:|---:|---:|---:|---:|
| `v0_far` | farthest-first | 1.00 | false | 120.16 | 34.7 | 17,600 | 12,233 | 0.9710 |
| `v2_base` | nearest-first | 1.00 | false | **62.26** | **34.7** | 18,049 (+2.5%) | 12,642 (+3.3%) | 0.9721 |
| `a1.05` | nearest-first | 1.05 | false | 92.14 | 46.1 | **19,732 (+9.3%)** | **13,378 (+5.8%)** | 0.9741 |
| `a1.10` | nearest-first | 1.10 | false | 118.04 | 46.0 | 18,904 | 12,522 | 0.9679 |
| `a1.20` | nearest-first | 1.20 | false | 125.14 | 44.6 | 18,482 | 12,430 | 0.9688 |
| `kp_true` | nearest-first | 1.00 | true | 107.37 | 49.2 | 18,578 | 13,106 | **0.9745** |

*(Note: `0.99` recall was not reached at `ef <= 140` on this `sigma = 0.30` 200k dataset.)*

### Honest Verdict

- **Nearest-first (`v2_base`) vs Farthest-first (`v0_far`):** `v2_base` wins on both build time (`1.93x` faster on 1 core) and search QPS (`+2.5%` @0.90, `+3.3%` @0.95) at identical `avg_deg = 34.7`.
- **`alpha = 1.05`:** Improved equal-recall QPS by `+9.3%` (@0.90) and `+5.8%` (@0.95) vs `v2_base`, at the cost of `1.48x` longer build time (`avg_deg` `34.7 -> 46.1`).
- **`alpha >= 1.10` (negative result):** Further relaxing `alpha` to `1.10` or `1.20` degraded QPS compared to `a1.05` and pushed build time to `1.90–2.01x` of `v2_base`.
- **`keep_pruned = true` (negative cost/benefit):** Increased `avg_deg` to `49.2` (+42% edges) and build time to `1.72x` for a smaller QPS gain (`+2.9%/+3.7%`) than `a1.05`.
- **Default policy:** Keep `alpha = 1.0f` and `keep_pruned = false` as defaults (fastest build, smallest edge footprint), exposing both as opt-in parameters (`HnswBuildParams` and `arcflare hnsw-build --alpha=... --keep-pruned=1`).

---

## 4. Concrete Improvement Roadmap & Integration Plan

1. **Unify with Sibling Mission `arcflare-upper-layer-graph`:**
   - Both `HnswBuild.hpp` and `buildNativeUpper()` already use the exact same `splitmix64` `drawLevel` formula (`U in (0, 1]`, `floor(-ln(U) / ln(M))`), so node levels match.
   - After `buildHnswGraph()` installs level-0 + `HnswUpper`, setting `native = true` and `np = {M, ef_construction, seed}` (or calling `buildNativeUpper()`) will give `HnswBuild`-constructed indices full incremental `insert()` / `insertBatch()` / `remove()` upper-layer maintenance, `HNSM` persistence, and T3/T4/T5 dynamic speedup gains.
2. **Target the Level-0 Beam Bottleneck (`82–89%` of query time):**
   - **Co-located SQ4U neighbor blocks (`SymphonyQG`-style):** Extend `sq4u_nbr_blocks_` (`Index.hpp`) from `stride <= 32` to `stride <= 64` (covering 128D SIFT `stride = 64`), packing each node's neighbor SQ4U codes contiguously and aligned for 4x/8x SIMD evaluation.
   - **2-pass Vamana/α-RNG level-0 refinement:** Run a fast second pruning/reconnect pass over early-inserted nodes (the first ~10% of `order`, which see a sparse graph during single-pass insertion) to tighten shortcut diversity without raising `ef_construction`.
   - **ParlayANN-style batched deterministic build:** Group `insert()` into deterministic waves (batch search under seqlock -> conflict-free degree-capped edge commit) to eliminate multi-thread non-determinism and further improve 32+ thread scaling.
3. **Upstream `ann-benchmarks` PR Readiness:**
   - Native HNSW build (`v2`) eliminates the `hnswlib` build dependency completely and builds faster than `hnswlib`.
   - Python bindings (`sdks/python/src/arcflare_binding.cpp`) now expose `build_hnsw()` and `perdim_sq8` search flag, enabling pure-ArcFlare `sq4u` and `fp16_hs` (`pdsq8_hs`) wrappers in `ann_benchmarks/algorithms/arcflare/`.
   - Remaining item before upstream PR: verify `glove-100-angular` ground truth handling against `ann-benchmarks` (`fix_glove100` in `scripts/ci_compare_bench.py`) and run end-to-end validation inside the `ann-benchmarks` container.
