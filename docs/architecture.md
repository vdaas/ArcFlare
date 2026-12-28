# ArcFlare Architecture Design

This document explains the current algorithms, data structures, acceleration techniques, and design concepts of ArcFlare, a C++23 ANN library. It is based on the implementation (`include/arcflare/*.hpp`, `src/*.cpp`). For usage see [README.md](../README.md); for design decisions and rejected approaches see [design-decisions.md](design-decisions.md).

## 1. Design Concepts

### 1.1 Name and philosophy

- **Arc**: the graph is the index. Insertion, search, and quality refinement are all graph operations (adding, pruning, and traversing arcs).
- **Flare**: search fans out from a few entry points in SIMD-width waves, then collapses to an exact top-k.

### 1.2 Core principles

| Principle                                                  | Description                                                                                                                                                                                                                                                                      |
| ---------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Graph-centric                                              | A Vamana-style proximity graph with α-RNG pruning, stored as CSR with a maximum degree `max_edges` (default 64).                                                                                                                                                                 |
| Quantized distances while searching, exact only at the end | Beam traversal scores neighbors with low-bit quantization (`SQ4U` / `per-dim SQ8` / `4-bit RoutingPQ`, or opt-in `Uint7` / `RaBitQ1` / `RaBitQ4`). Only the final candidates are re-scored exactly from `fp16` raw vectors (or `int8` `raw_s8_` for integer `[0, 255]` L2 data). |
| Memory bandwidth is the bottleneck                         | Everything pushes toward one cache line (64 B) per node evaluation, contiguous neighbor codes, and prefetching to hide latency.                                                                                                                                                  |
| Shared components, per-workload engines                    | Preprocessing (SRHT, KMeans) and RoutingPQ are shared; the search engine is chosen per data characteristics.                                                                                                                                                                     |
| Default path unchanged, new paths opt-in                   | `hnsw_seed`, `sq4u`, `perdim_sq8`, `scan_reorder`, and `RaBitQ` (`Quantization::RaBitQ1` / `RaBitQ4`) are enabled through `SearchParameters` / `Config`. With the flags off, results do not change.                                                                              |
| Reproducibility                                            | Recall is bit-identical after `reorderForLocality`. ScanTier partition-major batching is bit-identical to query-major.                                                                                                                                                           |

### 1.3 Components

```text
ArcFlare::Index (ArcFlare.hpp / UnifiedIndex.cpp)   unified public wrapper (dense + BinaryIndex + RaBitQ)
 ├─ ArcFlareIndex (Index.hpp / Index.cpp)           dense-vector index (L2 / Angular / Cosine / InnerProduct)
 │   ├─ SoAGraph            graph: sign/mag bits, CSR, cluster ids, RoutingPQ neighbor-code blocks
 │   ├─ SignQuantizer       2-plane sign/magnitude encoding (construction-time beam only)
 │   ├─ SRHT                orthogonal transform (D_rand x Walsh-Hadamard)
 │   ├─ KMeansCentering     coarse quantizer, 2-level centroid routing
 │   ├─ RoutingPQ / AnisoPQ K=16 4-bit PQ (vpshufb FastScan), AVQ training
 │   ├─ Sq4u                metadata-free global-scale 4-bit SQ (v4/v5 PCA)
 │   ├─ Uint7               opt-in per-dim 7-bit [0, 127] affine quantizer (64-dim/instr AVX-512BW)
 │   ├─ RaBitQ              opt-in BlockOrthogonalTransform + Inline1bStore / Ex4bStore / 2-bit FastScan
 │   ├─ HnswUpper           opt-in upper-layer seeding hierarchy
 │   ├─ ScanTier            graph-free LUT16 partition scan
 │   ├─ RuntimeTuning       DatasetProfile, MedoidEntrySelector (E-Means), calibratePrefetch
 │   ├─ raw_flat_ (fp16)    raw vectors for exact re-ranking
 │   └─ SearchContext       per-thread scratch (BeamPool, IntBeamPool, VisitedHashTable, LUTs)
 └─ BinaryIndex (BinaryIndex.hpp / BinaryIndex.cpp) packed 64-bit POPCNT Hamming index

SparseIndex (SparseIndex.hpp / SparseIndex.cpp)   standalone Block-Max uint16_t AVX-512 sparse IP index (AFSP0002)
SetIndex (SetIndex.hpp / SetIndex.cpp)              standalone Jaccard index (independent of the dense index)
```

Source layout: `include/arcflare/` (headers, including `Uint7.hpp`, `SparseIndex.hpp`, `RuntimeTuning.hpp`), `src/UnifiedIndex.cpp` (unified API & auto-config), `src/BinaryIndex.cpp` (packed Hamming), `src/Index*.cpp` (search, construction, dynamic updates, persistence, `IndexUint7.cpp`, `IndexFiltered.cpp`, `IndexRaBitQ.cpp` / `IndexDiskTier.cpp`), `src/SparseIndex.cpp` (Block-Max sparse IP), `src/ScanTier.cpp` (LUT16 scan), `src/SetIndex.cpp`, `src/SmallN.cpp`, `cmd/` (CLI), `tools/` (CLI helpers, HDF5 I/O), `sdks/` (C, Go, Python, Rust, TypeScript).

## 2. Data Structures

### 2.1 SoAGraph

The graph is stored as Structure-of-Arrays so that traversal reads only the fields it needs from contiguous regions and does not pollute the cache with unused data.

| Array                         | Type                     | Content                                                                   |
| ----------------------------- | ------------------------ | ------------------------------------------------------------------------- |
| `sign_mag_data_`              | uint64 `[N x 2 x words]` | sign/magnitude bit planes (construction-time beam)                        |
| `edge_ids_`, `offsets_`       | uint32                   | CSR adjacency                                                             |
| `node_cids_`                  | uint32 `[N]`             | KMeans cluster of each node                                               |
| `rpq_blocks_`, `rpq_offsets_` | uint8 / uint32           | per node, the RoutingPQ codes of its 16 neighbors, transposed by subspace |
| `raw_flat_` (on the index)    | fp16 `[N x D]`           | raw vectors for exact re-computation                                      |

`rpq_blocks_` lays out, per node, 4-bit codes for "16 neighbors x M subspaces" in transposed order, with bf16 fused norms. One vpshufb pass therefore handles all 16 neighbors of a subspace from a single load.

Concurrency uses a `shared_mutex`. Search APIs (`search`, `searchBatch`, `searchBatchFlat`, `size`) take a shared lock; `insert`, `remove`, `rebuild`, and the retraining APIs take an exclusive lock. A per-thread `SearchContext` is borrowed from a pool through RAII and its buffers are reused (zero allocation in steady state).

### 2.2 Quantized stores

| Store                                               | Precision                                                                                                         | Use                                                                                                                                     | Lifetime                                                                                                                             |
| --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `raw_flat_`                                         | fp16                                                                                                              | final exact re-rank, fp16 beam                                                                                                          | always present                                                                                                                       |
| SQ4U (`sq4u_rec_`)                                  | 4-bit, global step                                                                                                | `sq4u` beam and upper-layer descent                                                                                                     | opt-in (`buildSQ4U`), `mt_sq4u.bin`                                                                                                  |
| per-dim SQ8 (`raw_pdsq8_codes_`)                    | 8-bit, per-dimension lo/step                                                                                      | `perdim_sq8` beam for angular fp16 data (VNNI)                                                                                          | lazily built (`once_flag`)                                                                                                           |
| raw uint8 (`raw_s8_`)                               | int8                                                                                                              | exact scoring for integer [0,255] L2 data                                                                                               | lazily built                                                                                                                         |
| RoutingPQ codes                                     | 4-bit x M                                                                                                         | seeding and ScanTier coarse scoring                                                                                                     | `routing_pq_codes_` + SoAGraph blocks                                                                                                |
| sign/mag                                            | 1-bit x 2 planes                                                                                                  | neighbor search during construction                                                                                                     | SoAGraph                                                                                                                             |
| `Uint7` (`uint7_codes_`)                            | 7-bit `[0, 127]` in 64B-aligned `uint8_t`                                                                         | `Quantization::Uint7` beam (`L2`/`Cosine`) via 64-dim/instr AVX-512BW `l2_sq_u7_4x_t`                                                   | opt-in (`Uint7.hpp`, `IndexUint7.cpp`); `UnifiedIndex::load()` rebuilds in memory (`buildUint7()`)                                   |
| RaBitQ (`Inline1bStore` / `Ex4bStore` / `SymArena`) | 1-bit inline (`d_pad/8 + 16 B` `InlineMeta1b`) / 2-bit FastScan (`QuantizerRing`) / ExRaBitQ 1+3 bit (`Ex4bMeta`) | opt-in low-memory / high-intrinsic-D quantization tier (`BlockOrthogonalTransform` `d_pad = 64*k`, `Quantization::RaBitQ1` / `RaBitQ4`) | opt-in (`RaBitQ.hpp`, `IndexRaBitQ.cpp`); `UnifiedIndex::load()` rebuilds `RaBitQ1`/`RaBitQ4` in memory from `arcflare_unified.meta` |

Primary peak-performance search paths use `SQ4U`, `PerDimSQ8`, `RoutingPQ`, `ScanTier`, and `BinaryIndex`; `RaBitQ` (`Quantization::RaBitQ1` / `RaBitQ4`) is provided as an opt-in quantization tier for memory-constrained or high-intrinsic-dimension workloads (`D >= 512`) where PCA compression loses accuracy.

Lazily built stores are guarded by `std::once_flag` and follow `rebuild`, `reorderForLocality`, and `insert` (`AF_INDEX_PER_NODE_STORES`).

## 3. Construction Pipeline

### 3.1 Insertion (`insert` / `insertBatch`)

```text
raw float[D]
  -> SignQuantizer::encode()        L2-normalize -> rotate -> sign bit (x<0) + magnitude bit (|x| > tau*sigma)
  -> BeamSearcher::route()          sign-distance beam finds candidate neighbors
  -> AlphaRNGPruner::prune()        α-RNG prunes to max_edges
  -> SoAGraph::addNode / setNeighbors  (CSR append)  + fp16 append to raw_flat_
```

- `insertBatch` encodes vectors in parallel without locks, allocates nodes under a short exclusive lock, runs the neighbor search in parallel under a shared lock with OpenMP, and commits edges in bulk with `appendBatchEdges`. According to its comment it is 10-20x faster than sequential `insert`.
- Backlinks go to an O(1) overflow area (`addOverflowEdge`) and are folded into the CSR by `consolidateOverflow`. Without them, incrementally inserted points become unreachable.
- `rebuildGraphSelf` refines graph quality after a bulk load (search-based neighbor reselection plus α-RNG). `rebuildGraphBruteForce` rebuilds from exact neighbors. `HnswGraft` imports an hnswlib level-0 graph, and `graftAdjacencyFile` imports an adjacency file from another engine.

### 3.2 α-RNG pruning (AlphaRNGPruner)

A candidate u (at distance d(p,u) from pivot p) is dropped when an already accepted neighbor v satisfies `d(v,u) < (1/alpha_eff) * (d(p,u) - (alpha_eff+1)*tau)`, where `alpha_eff = alpha_base + kappa * tau`. As the quantization noise `tau` grows, `alpha_eff` grows and fewer edges are removed, compensating for edges that noise would otherwise prune incorrectly. With `kappa = 0` this reduces to standard Vamana.

### 3.3 SignQuantizer and signDist (construction only)

- `encode`: normalization, an orthogonal rotation, then a sign plane and a magnitude plane stored word-interleaved. The rotation is needed because non-negative histograms such as SIFT lie in the positive orthant, where raw sign bits carry no information.
- `signDist(p,q) = popcount( XOR(sign_p, sign_q) AND OR(mag_p, mag_q) ) / D`: the fraction of dimensions where signs disagree and the amplitude is significant. It approximates `(1 - cos)/2`.
- SIMD: AVX-512 VPOPCNTDQ (`vpopcntq`), AVX2 (`sad_epu8` plus a lookup table), or a generic `__builtin_popcountll` loop, selected at compile time.
- `calibrateTau` estimates sigma from the mean absolute value of rotated components and sets tau from the 99th percentile of the error on random pairs.
- It is not used at query time; query distances come from the engines in section 4.

### 3.4 Multi-tier construction (`buildMultiTier`)

```text
buildMultiTier():
  d_eff = D rounded up to a power of two
  SRHT rotation of all vectors
  KMeansCentering training (k_clusters; 0 = automatic from N; spherical for angular) -> node_cids
  BAPQ: dimensions sorted by descending variance / SAQ: per-subspace PCA rotation
  RoutingPQ training (default M = min(d_eff/8, 64), K = 16); AnisoPQ (AVQ) training when avq_threshold is set
  per-node code assignment -> SoAGraph::buildRoutingPQ (neighbor-code blocks)
  (optional) buildSQ4U / HnswUpper / reorderForLocality
```

- **SRHT**: `y = (1/sqrt(D)) H D_rand x`. It is orthogonal, so it preserves distances while spreading quantization error evenly across dimensions. The Walsh-Hadamard transform is an O(D log D) butterfly. There are SIMD-specialized paths for small dimensions (the README cites D=128; the code also has AVX2 d32/d64 paths).
- **KMeans**: nearest-centroid search over fp16 centroids (`l2_sq_f32_fp16_4x`) and a 2-level probe (`nearest_2level`: the nearest centroid plus its neighboring centroids, then n_probe selected). `buildCoarseQuantizer` precomputes `cluster_neighbors_`.
- **RoutingPQ**: 16 centroids (4 bits) per subspace. A 16-entry LUT fits in half of one `vpshufb` register, which is why K=16. `rpq_raw_space` (`rebuildRoutingPQ`) skips SRHT/BAPQ/SAQ and quantizes raw-space subspaces, avoiding padding for non-power-of-two dimensions. `residual` mode quantizes the centroid residual.
- **AnisoPQ (AVQ)**: minimizes ScaNN's score-aware loss `Sum ||r_s||^2 + w * (Sum <r_s, x_s>)^2` by coordinate descent. The centroid update is a closed-form (D_sub x D_sub) linear solve (`avq_solve`). With `avq_threshold = NaN` it is bit-identical to plain min-L2 k-means.

### 3.5 Locality reordering (`reorderForLocality`)

Node IDs are permuted so that nodes visited consecutively by the beam are adjacent in memory. Modes: BFS, RCM (Reverse Cuthill-McKee), and GORDER (greedy window co-occurrence). `raw_flat_`, all code stores, `cluster_members_`, `entry_points_`, and `id_to_external_` are permuted consistently. Results are mapped back through `id_to_external_`, so recall stays bit-identical.

### 3.6 Persistence

- `save` / `load`: graph, SignQuantizer, raw vectors, and entry points in one file.
  The file ends with an optional 16-byte trailer (magic `AFIXSUM1` plus a 64-bit digest of all preceding bytes). `load` verifies it when present and refuses a mismatch; files without it load unchanged, so the format version is not bumped. Cost: [design-decisions.md](design-decisions.md#checksum-trailer-cost).
- `saveMultiTier` / `loadMultiTier`: a directory of `mt_*.bin` files (SRHT, KMeans, RoutingPQ codebook/codes/store, `mt_idmap.bin`, `mt_hnsw_upper.bin`, `mt_sq4u.bin`, and others). `mt_hnsw_upper.bin` and `mt_sq4u.bin` are optional; an index without them loads as before. On load, sizes, ranges, and dimensions are validated, and an inconsistent store is discarded (for example, a RoutingPQ with mismatched dimensions is disabled).

### 3.7 Native HNSW construction (`buildHnswGraph`)

`include/arcflare/HnswBuild.hpp` builds the level-0 graph and the upper layers used by `hnsw_seed` from the index's own fp16 vectors, so no external HNSW library is needed. It follows the standard HNSW insertion procedure:

1. Draw each node's top level as `floor(-ln(U) / ln(M))`, with `U` a pure function of `(seed, node id)`.
2. For a new node, descend greedily from the entry point through the layers above its level.
3. On each layer from `min(level, maxlevel)` down to 0, run a beam search of width `ef_construction`, keep up to `M` neighbors with the diversity heuristic (a candidate is kept only if it is closer to the query than to every already kept neighbor), link both ways, and re-prune any neighbor list that overflows (`2*M` at level 0, `M` above).
4. A node taller than the current maximum becomes the entry point.

Nodes are inserted in parallel (OpenMP). Neighbor lists are guarded by striped mutexes and a thread never holds two of them at once, so the scheme cannot deadlock; the entry point is protected by a global mutex. A single-threaded build is deterministic. Distances use float copies of the vectors (unit-normalized for Angular/Cosine); tombstoned nodes and zero vectors under Angular are excluded. The result is installed with `replaceGraphEdges` (which rebuilds the RoutingPQ neighbor blocks and SQ4U colocation) followed by `setHnswUpper`. It must run after `buildMultiTier()` and before `reorderForLocality()`. `insert` / `insertBatch` do not update the upper layers afterwards.

In local single-core A/B runs against hnswlib-grafted graphs (same parameters, same sweeps), sift-128 and glove-25 matched within noise and lastfm was 3-6% faster with equal or slightly higher recall.

## 4. Search Pipeline

### 4.1 Overview

```text
query float[D]
  -> SRHT (into d_eff space)
  -> [A] seeding:     HNSW upper-layer descent (hnsw_seed)  or  KMeans 2-level probe + RoutingPQ coarse scoring
  -> [B] exploration: graph beam (fp16 / pdsq8 / sq4u / rabitq) or ScanTier LUT16 partition scan
  -> [C] re-rank:     exact L2 / IP from raw_flat_ (fp16)
  -> id_to_external_ -> SearchResult{id, distance} (ascending)
```

Supported metrics: L2, Angular, Cosine, InnerProduct. Angular uses normalization plus inner product; MIPS uses `-dot` as the distance.

### 4.2 Seeding

**A1: KMeans + RoutingPQ (default)**

1. The `n_probe` nearest clusters are found by an exhaustive fp16 centroid scan (`nearest_n_fp16`; `adaptive_probe_ratio` can drop distant clusters). If the index has fewer than `n_probe` clusters, or `n_probe <= 1`, the probe set is instead expanded from the nearest centroid through its precomputed neighbor centroids (`nearest_2level` / `cluster_neighbors_`). A negative `n_probe` skips the probe and seeds from the global entry points, ordered by RoutingPQ distance (requires RoutingPQ).
2. Each cluster's `cluster_local_blocks_` (RoutingPQ codes packed 16 at a time) is scored 16 vectors per vpshufb.
3. With `presort_seed_mult` (PSM) set, only the top `ef x PSM` by RPQ score are re-scored and pushed into the frontier.

**A2: HNSW upper-layer descent (`hnsw_seed`, opt-in)**
Using `HnswUpper` (levels >= 1 mapped to ArcFlare IDs), a greedy descent yields a single entry point and the beam starts there. It fully replaces the centroid probe and cluster scan. Descent distances use the active beam store (`fp16`, `per-dim SQ8`, `SQ4U`, or `RaBitQ` via `score1x_inline_1b` / `score4x_inline_1b` when `!is_inner_product_`). The upper layers come either from the native HNSW builder of section 3.7 (`buildHnswGraph`, `arcflare hnsw-build`, Python `build_hnsw`), from native upper-only construction (`buildNativeUpper`, `arcflare upper-build`), or from an hnswlib `saveIndex` file (`graftHnswGraph`, the `graft_hnsw_graph` tool, or Python `graft_hnsw`). The path is active when `hnsw_seed` is set, the index has an `HnswUpper`, the metric is not `InnerProduct`, and the beam is `fp16`, `perdim_sq8`, `SQ4U`, or `RaBitQ` (`RoutingPQ` is not required). Otherwise the index falls back to the default seeding and warns once. Solo 1T QPS gains are +12.3–22.1% on sift and +8.5–13.4% on fashion-mnist for L2 with the SQ4 batch beam.

**A3: E-Means medoid router (`emeans_clusters`, opt-in)** — `QuantizedMedoidRouter` clusters the dataset into `emeans_clusters` medoids (e.g. `256` for `D >= 200`) and selects the closest medoids in one SIMD scan to seed the level-0 beam.

### 4.3 Graph beam

`BeamPool` is a sorted array of capacity `ef`. The top bit of an id (the "checked" bit) marks expanded nodes, so no separate visited set is needed for the frontier, and `cur_` points to the next unexpanded node (O(1) pop). Insertion position lookup (`find_bsearch`) uses AVX-512/AVX2 compare plus popcount for up to 128 entries (`IntBeamPool` uses up to 128 on AVX-512 and up to 64 on AVX2), and a branchless binary search beyond that; the insertion shift is also SIMD. Visited tracking uses an L1D-resident open-addressing `VisitedHashTable`, which falls back to the `ctx.vis` bitset when it reaches `5/8` (62.5%) load.

```text
pop best node p
  term_eps:    stop if dist(p) > (1+eps) * d_k
  no_improve:  stop after ef*2/3 consecutive pops without d_k improving
  for each unvisited neighbor v of p: SIMD distance; insert into BeamPool if below d_k
```

The distance kernel is selected by `beam_mode` and the flags. The default beam (no flags) scores neighbors with exact fp16 distances; for integer-valued L2 data it may use an exact int8 store (`raw_s8_`) instead.

| Engine                          | Distance                                                                                                                                           | Main SIMD                                                           | Notes                                                                                                                                                                                                                                         |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| FP16 beam                       | exact fp16 L2 / IP (`l2_sq_f32_fp16`, `ip_f32_fp16`, 4x/8x)                                                                                        | AVX2 + F16C + FMA                                                   | no approximation during traversal                                                                                                                                                                                                             |
| `perdim_sq8` (pdsq8)            | uint8 codes with per-dimension lo/step against an int8 query (`pdsq8_dot_1x`, 4x, 8x, `_dyn` up to 5120D)                                          | AVX-512 VNNI (`dpbusd`) preferred, separate paths on other ISAs     | angular / spherical IP metric; uses `IntBeamPool` (exact `int32` scoring avoids float precision loss `> 2^24` at 5120D) + `pdsq8_term_stop_i32`; supports `term_eps >= 0` in 1T and Batch, and tombstones/overflow (`HAS_DYN`) in batch interleaved mode (`raw_pdsq8_codes_.size() > 32 MiB`); no per-vector metadata |
| `sq4u`                          | 4-bit nibbles against a half-step integer query: `\|\|q' - step * c\|\|^2 = (step/2)^2 (sum qq^2 + 4S)`, `S = sum c(c-qq)`                         | `dpbusd` / `maddubs`                                                | requested with `beam_mode="sq4u"` (or `sq4u=true` under `auto`); uses `IntBeamPool` (int32 scoring + `ext_s_thr` `term_eps` pruning) and SQ4U PCA int8 tiled pre-projection (including Angular/Cosine via norm-rescaled `q_min`/`q_step`); one record = stride bytes (sift: 64 B = one cache line), no per-vector metadata |
| `Uint7` (`detail::searchUint7`) | 7-bit `[0, 127]` unsigned affine L2^2 (`l2_sq_u7_4x_t`, 64-dim/iter)                                                                               | AVX-512BW (`vpmaddubsw` + `vpmaddwd`), AVX2, SSE2, scalar           | opt-in via `Quantization::Uint7`; supports `L2` and `Cosine` (`normalize_and_pad_query`); uses `IntBeamPool` + L1 `VisitedHashTable` + `term_eps` early stop + exact `FP16` rerank                                                            |
| `RaBitQ` (`BeamMode::RaBitQ`)   | 1-bit inline (`Inline1bStore`, 4-bit query bit-planes), 2-stage ExRaBitQ 1+3 bit (`Ex4bStore`), or transposed co-located FastScan (`RaBitQFS`, `FastScanColocArena`, auto 4b/2b/1b + FP16/FP32 header) under `BlockOrthogonalTransform` | AVX-512 `VPOPCNTDQ` / `VNNI` / `vpshufb`+`vpaddw`, AVX2 `vpshufb`+`sad_epu8` / `maddubs` / `wht64_block_avx2` | opt-in via `Quantization::RaBitQ1` / `RaBitQ4` / `RaBitQFS`; SIMD `prepare_query_fs` LUT build, multi-pop + full-block L1/L2 prefetch, pre-visited `term_eps` cutoff with rerank-pool guard, `G=4` batch interleaving, stack/8x FP16 early-exit rerank |
| `SQ42U` / `SQ2U` (`Sq42u.hpp`)  | Compact 2-bit (`256D -> 64B` coloc) and mixed `4b+2b` (`192D -> 64B` coloc, `384D -> 128B`) with dual intra-tier SRHTs folded into `sq4u_proj_mat_` | AVX-512 VNNI / AVX2 / scalar exact Q10 combined score | opt-in via `AdvancedConfig::sq4u_layout` (`Uniform4b` default, `Compact2b`, `Mixed42b`, `Auto`); `mt_sq4u.bin` v6 (v4/v5 compatible) |

SQ4U in brief: only a global `step` and per-dimension `lo` are stored (no per-vector scale or offset). The distance reduces to integer arithmetic on a quantized query, computed exactly in int32, and the `S4x_kernel` evaluates four records at once to saturate the execution ports. The query is stored with even dimensions first, then odd dimensions, so no nibble interleave is needed. The ranges (`c <= 15`, `|qq| <= 112`) are chosen so `maddubs` partial sums fit in int16.

### 4.4 ScanTier (graph-free LUT16 scan)

Enabled with `scan_reorder > 0`. Instead of walking the graph, it scans partitions (clusters) directly in two stages:

1. Centroid routing selects `n_probe` partitions.
2. The RoutingPQ blocks of each partition are scored with LUT16 (vpshufb). The current top-N boundary distance (eps) is updated dynamically; when all 16 estimates of a block are at least eps, the block is discarded with two instructions (`vcmpps` plus movemask).
3. Survivors are accumulated as 64-bit values (score << 32 | id) and cut to `scan_reorder` entries with `nth_element`.
4. The survivors are re-scored exactly from fp16 raw vectors (with prefetch, in batches of 8), de-duplicated (SOAR), and `partial_sort`ed to k.

Batch search (`searchScanTierBatch`) reorders (partition, query) pairs partition-major so each partition's cache lines are warmed once per chunk. eps is recomputed from the heap state each time and ties are broken by a total (score, id) order, so the reordering does not change results: it is bit-identical to query-major. Per-thread survivors are gathered in `thread_surv`, and eps is tightened band by band. The `rpq_raw_space` plus `residual` configuration (scantier_res) improves scan accuracy through raw-space residual quantization.

### 4.5 Re-rank and finalization

Final candidates are re-scored exactly from `fp16` `raw_flat_` (or exact `int8` `raw_s8_` for integer L2), the best `k` are sorted ascending, and IDs are mapped back through `id_to_external_`. `IntBeamPool` / `BeamPool` decouple candidate retention capacity (`pool_cap = min(max(lp_ef, rerank_n), 1024)`) from expansion limit (`ef`), so `rerank_n > ef` (including `ef <= k`) retains already-scored candidates for exact rerank without extra graph expansions. For `Draw >= 512`, `FP16` early-exit rerank (`l2_sq_f32_fp16_early_exit`, including Angular/Cosine with a `+0.008f` margin) and 1024-entry direct pool rerank (`rerankDirectPoolFp16`/`U8`) with `RerankEarlyStop` (applied for `k <= 32` so large-`k` explicit `rerank_n` is never truncated) cut full-dimension work; `RaBitQ` also applies statistical error-bound rerank pruning and high-D cache-line prefetch (`IndexRaBitQ.cpp`). Affine-invariant query-adaptive early stopping (`QAES`, `AdvancedSearchConfig::adaptive_stop > 0.0f`) shares the `USE_TERM_EPS` template slot with zero-size `EmptyQaes` layout when off so default hot-loop cache-line alignment is unchanged. For OOD builds (`buildOod`, `n_learn >= 1024`), `QuantizedMedoidRouter::buildFromOodQueries` clusters learn queries into query-space centroids with `1/(r+1)` rank-weighted GT voting and 2-level super-centroid CSR routing (`K * d_pad > 128 KiB`) alongside RoarGraph multi-hub edge projection (`alpha_ood^2` pruning, `IndexBuild.cpp`). Returned distances depend on the metric: L2 returns the Euclidean distance (not squared), Angular/Cosine returns the Euclidean distance between the unit-normalized vectors (`sqrt(2 (1 - cos))`), and InnerProduct returns `-dot(q, x)`. `rerank_factor` / `rerank_n`, `term_eps`, and `adaptive_stop` control how many candidates the quantized stage hands to the re-rank and when it stops (`max_visits > 0` estimates `ef` when `ef == 0` and disables the direct fast-path bypass).

## 5. SetIndex (Jaccard)

A standalone index for set search, independent of the dense index ([design-decisions.md](design-decisions.md#setindex-jaccard-ann)).

The unified public API (`include/arcflare/ArcFlare.hpp`, `ArcFlare::Index`) wraps `ArcFlareIndex` for dense metrics (`L2`, `Cosine`, and `InnerProduct` via Bachrach/Neyshabur spherical MIPS transform) and `BinaryIndex` (`binary.afidx`, packed 64-bit POPCNT Hamming kernels) under `Metric::Hamming`, persisting a lightweight `arcflare_unified.meta` (`AFUI`) sidecar alongside the engine files.

- Data: sorted, de-duplicated uint32 sets stored as CSR.
- Distance: `1 - |A ∩ B| / |A ∪ B|`. The intersection size uses an AVX2 8x8 block merge, switching to galloping when the length ratio is large. If either set is empty the distance is 1.0 (ann-benchmarks compatible).
- Graph: kNN graph from NN-descent, pruned with α-RNG (kappa=0, tau=0); defaults `R` 48, `nn_k` 64.
- Search: single-layer beam seeded by the few farthest-first landmarks (of 64) nearest to the query, then an exact Jaccard re-rank.
- 1-bit MinHash signature routing is opt-in (`sig_bits > 0`). It was negative in A/B tests, so the default is off (exact beam).
- Persistence is SETIDX02 (whole-file checksum). `build()` and `load()` cannot run concurrently with search; `search()` calls can run concurrently with each other.

### 5.1 SparseIndex (Weighted Sparse Inner Product)

`SparseIndex` (`include/arcflare/SparseIndex.hpp`, `src/SparseIndex.cpp`) is a standalone Seismic/BMP-style Block-Max SIMD inverted index for weighted sparse inner-product search:

- **Document Clustering**: Documents are reordered during `build()` by their dominant terms `(top1, top2)` so segments (`block_size`, default `4096`) contain topically coherent postings for tighter block-max upper bounds.
- **Quantized Block-Max Accumulation**: Posting weights are quantized to 8-bit `uint8_t` with per-term scale and per-segment `BlockEntry` upper bounds (`block_max_w8`, `block_max`). Query evaluation (`accumBlock16`) accumulates `uint16_t` fixed-point scores in an L1-resident buffer using AVX-512BW (32 postings/iter), AVX2 (16/iter), SSE2 (8/iter), or scalar fallback, then reranks top candidates (`rerank`, default `max(k * 4, 64)`) with exact `float32` sparse inner product (`sparseDotExact` with galloping).
- **Query Pruning**: `query_mass_ratio` retains the largest `|q_i|` terms covering the target L1 mass fraction, and `heap_relax` scales block-max upper-bound pruning (`1.0` = exact bound).
- **Persistence & Concurrency**: Saved to `sparseindex.bin` with `AFSP0002` magic and a 64-bit FNV-1a checksum. `search()` and `searchBatch()` are thread-safe for concurrent readers; `build()` and `load()` are exclusive.

## 6. Acceleration Techniques

| Area                          | Technique                                                                                                                                                                                                                                | Location                                                         |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| Quantization                  | 4-bit (`SQ4U` / `RoutingPQ`), 8-bit (`pdsq8`), or opt-in 1/2/4-bit (`RaBitQ`) during the beam; `fp16`/`int8` exact at the end                                                                                                            | `Sq4u.hpp`, `RaBitQ.hpp`, `Index*.cpp`, `RoutingPQ.hpp`          |
| SIMD instructions             | VNNI `dpbusd`, `maddubs`, vpshufb, `vpopcntq`, FMA, F16C                                                                                                                                                                                 | `SIMDUtils.hpp`, `RoutingPQ.hpp`, `Sq4u.hpp`, `SignDistance.hpp` |
| Compile-time ISA selection    | 4-tier fallback (`AVX-512 -> AVX2 -> SSE2 -> scalar`) via `#if defined(__AVX512*__)` / `__AVX2__` / `__SSE2__`; FMA via `af_fmadd256`/`af_fmadd128` + ARM64 NEON (`__aarch64__` `yield` in `af_cpu_relax()`, `armv8-a+simd` ISA profile) | `SIMDUtils.hpp`, `Uint7.hpp`, `SparseIndex.cpp`, all headers     |
| Conditional gating            | LUT16 scan discards a block with two instructions (`vcmpps` + movemask); `FP16` early-exit rerank (`Draw >= 512`, L2 & Angular) and `RaBitQ` error-bound pruning                                                                         | `ScanTier.cpp`, `IndexRerank.cpp`, `IndexRaBitQ.cpp`             |
| Memory layout                 | one record per cache line, SoA, neighbor codes laid out transposed by subspace, 64 B alignment, dynamic RAM-capped SQ4U neighbor colocation                                                                                              | `SoAGraph.hpp`, `AlignedAlloc.hpp`, `IndexQuant.cpp`             |
| Huge pages                    | `MADV_HUGEPAGE` on allocations of 2 MiB or more (fewer TLB misses)                                                                                                                                                                       | `AlignedAlloc.hpp`                                               |
| Locality                      | `reorderForLocality` (BFS / RCM / GORDER)                                                                                                                                                                                                | `Index.cpp`                                                      |
| Prefetch                      | neighbor lists, records, and partition blocks; `pf2hop` (2 hops ahead when `hnsw_seed` is active)                                                                                                                                        | `Index.cpp`, `ScanTier.cpp`                                      |
| Instruction-level parallelism | 4x / 8x simultaneous evaluation kernels; batches processed several queries at a time (`qchunk`); Angular batch SQ4U int8 pre-projection                                                                                                  | `IndexSearchBatch.cpp`, `IndexQuant.cpp`, `ScanTier.cpp`         |
| Less work per query           | `hnsw_seed` skips the probe, `term_eps`, no-improve stop, PSM, `adaptive_probe_ratio`                                                                                                                                                    | `Index.cpp`                                                      |
| Small resident sets           | L1D-resident open-addressing visited set, sorted-array beam with SIMD insertion                                                                                                                                                          | `SearchContext.hpp`                                              |
| Zero allocation               | reused `SearchContext`, `searchBatchFlat` (writes straight into caller buffers)                                                                                                                                                          | `SearchContext.hpp`, `Index.cpp`                                 |
| Parallelism                   | OpenMP for batch search and construction (builds without OpenMP; pragmas are guarded by `_OPENMP`)                                                                                                                                       | `Index.cpp`, `ScanTier.cpp`, `SetIndex.cpp`                      |
| Compiler directives           | hot kernels are `always_inline`; lazy stores use `once_flag`                                                                                                                                                                             | `.cpp` files                                                     |

### Trade-offs

- Lower bit widths save bandwidth but add quantization error. The number of candidates passed to the exact re-rank (`rerank_*`, `scan_reorder`) is the main knob between recall and QPS.
- A larger `max_edges` raises recall but costs memory and more evaluations per node.
- SQ4U, pdsq8, and ScanTier help under specific conditions (L2 versus angular, dimension, data distribution), so none is the default for everything.

## 7. How to Choose an Engine

| Data characteristics                                | Configuration                                                                                                           |
| --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| L2 / Angular dense, peak QPS (default)              | `Quantization::Auto` (`SQ4U` beam + `hnsw_seed`; PCA-256 for `D > 256`; `PerDimSQ8` for `InnerProduct` with `D <= 256`) |
| Isotropic / high-rank L2 or Cosine                  | `Quantization::Uint7` (7-bit `[0, 127]` AVX-512BW 64-dim/instr + `IntBeamPool` + `VisitedHashTable`)                    |
| OOD / skewed MIPS (`InnerProduct`)                  | `Quantization::PerDimSQ8` + `hnsw_seed` (`m = 32` for high recall)                                                      |
| Memory-constrained or high-intrinsic-D (`D >= 512`) | `Quantization::RaBitQ1` (~4x smaller quantizer codes) or `Quantization::RaBitQ4` (higher recall ceiling)                |
| Packed binary vectors (`Metric::Hamming`)           | `BinaryIndex` (`Metric::Hamming` in `ArcFlare::Index`)                                                                  |
| High-dimensional / partition-scan sweeps            | `ScanTier` (`scan_reorder > 0`) + `rpq_raw` + `residual`                                                                |
| Weighted sparse vectors (Inner Product)             | `SparseIndex` (`Block-Max uint16_t` AVX-512 + dominant-term clustering)                                                 |
| Sets (`Jaccard`)                                    | `SetIndex`                                                                                                              |

For concrete recommended values see [tuning.md](tuning.md) and [configuration.md](configuration.md).

## 8. Safety and Robustness

- Every deserializer (`SoAGraph`, `SignQuantizer`, `loadMultiTier`, `HnswGraft`) checks size computations from header values for overflow and verifies the remaining stream length or file size before allocating. Files containing out-of-range codes or IDs are rejected.
- Mutating APIs take the exclusive lock on `graph_->mutex()` and search APIs take the shared lock. `rebuildGraphSelf` runs parallel `search()` internally, so it locks only its setup and commit phases.
- Boundary conditions such as an empty index or `routing_pq_m > d_eff` are rejected with exceptions.
- The C and Python SDKs keep a `shared_mutex` per index. Python releases the GIL before acquiring `rw_mu_` to avoid lock-order inversion deadlocks.

## 9. Testing and Verification

- `tests/` holds 59 CTest targets (56 unit test targets plus 3 scalar fallback targets: `test_sq4u_kernel_scalar`, `test_phase3_rabitq_scalar`, and `test_filter_kernel_scalar`; plus `test_recall_annb` when HDF5 is found) covering SIMD kernel agreement, graph invariants, persistence (golden on-disk fixtures, checksum trailer, corruption sweeps), bit-identical recall after reorder, ScanTier query-major versus partition-major equality, SQ4U, RaBitQ, SetIndex, and more.
- Verification matrix: 6-tier ISA CI matrix (`AVX-512`, `AVX-512 VNNI`, `AVX2`, `SSE2`, `ARM64 NEON`, `Non-SIMD`), non-OpenMP builds, and Clang/GCC scalar parity checks.
- Benchmarks: the GitHub Actions `benchmark.yml` compares engines on AVX-512 over 9 ANN-Benchmarks datasets x Solo 1T / Batch x recall 0.99 / 0.95 / 0.90 (54 conditions). The CI result is the authority for AVX-512 performance numbers in CI ([design-decisions.md](design-decisions.md#verification--benchmarking-invariants)).
