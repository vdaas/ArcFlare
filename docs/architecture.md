# ArcFlare Architecture Design

This document explains the current algorithms, data structures, acceleration techniques, and design concepts of ArcFlare, a C++23 ANN library. It is based on the implementation (`include/arcflare/*.hpp`, `src/*.cpp`). For usage see [README.md](../README.md); for design decisions and rejected approaches see [design-decisions.md](design-decisions.md).

## 1. Design Concepts

### 1.1 Name and philosophy

- **Arc**: the graph is the index. Insertion, search, and quality refinement are all graph operations (adding, pruning, and traversing arcs).
- **Flare**: search fans out from a few entry points in SIMD-width waves, then collapses to an exact top-k.

### 1.2 Core principles

| Principle                                                  | Description                                                                                                                                                                                                                             |
| ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Graph-centric                                              | A Vamana-style proximity graph with α-RNG pruning, stored as CSR with a maximum degree `max_edges` (default 64).                                                                                                                        |
| Quantized distances while searching, exact only at the end | Beam traversal scores neighbors with low-bit quantization (`SQ4U` / `per-dim SQ8`, or opt-in `RaBitQFS`). Only the final candidates are re-scored exactly from `fp16` raw vectors (or `int8` `raw_s8_` for integer `[0, 255]` L2 data). |
| Memory bandwidth is the bottleneck                         | Everything pushes toward one cache line (64 B) per node evaluation, contiguous neighbor codes, and prefetching to hide latency.                                                                                                         |
| Shared components, per-workload engines                    | Preprocessing (`SRHT`) and the graph are shared; the search engine is chosen per data characteristics.                                                                                                                                  |
| Default path unchanged, new paths opt-in                   | `hnsw_seed`, `sq4u`, `perdim_sq8`, and `RaBitQFS` (`Quantization::RaBitQFS`) are enabled through `SearchParameters` / `Config`. With the flags off, results do not change.                                                              |
| Reproducibility                                            | Recall is bit-identical after `reorderForLocality`.                                                                                                                                                                                     |

### 1.3 Components

```text
ArcFlare::Index (ArcFlare.hpp / UnifiedIndex.cpp)   unified public wrapper (dense + BinaryIndex + RaBitQFS)
 ├─ ArcFlareIndex (Index.hpp / Index.cpp)           dense-vector index (L2 / Angular / Cosine / InnerProduct)
 │   ├─ SoAGraph            graph: sign/mag bits, CSR adjacency
 │   ├─ SignQuantizer       2-plane sign/magnitude encoding (construction-time beam only)
 │   ├─ SRHT                orthogonal transform (D_rand x Walsh-Hadamard)
 │   ├─ QuantizedMedoidRouter  opt-in e-means medoid entry router (`emeans_clusters`)
 │   ├─ Sq4u                metadata-free global-scale 4-bit SQ (v4/v5 PCA)
 │   ├─ RaBitQFS            opt-in BlockOrthogonalTransform + transposed FastScan co-located RaBitQ (4b/2b/1b)
 │   ├─ HnswUpper           opt-in upper-layer seeding hierarchy
 │   ├─ raw_flat_ (fp16)    raw vectors for exact re-ranking
 │   └─ SearchContext       per-thread scratch (BeamPool, IntBeamPool, VisitedHashTable, LUTs)
 └─ BinaryIndex (BinaryIndex.hpp / BinaryIndex.cpp) packed 64-bit POPCNT Hamming index

SparseIndex (SparseIndex.hpp / SparseIndex.cpp)   standalone Block-Max uint16_t AVX-512 sparse IP index (AFSP0002)
SetIndex (SetIndex.hpp / SetIndex.cpp)              standalone Jaccard index (independent of the dense index)
```

Source layout: `include/arcflare/` (headers, including `SparseIndex.hpp`), `src/UnifiedIndex.cpp` (unified API & auto-config), `src/BinaryIndex.cpp` (packed Hamming), `src/StreamHashInternal.hpp` (shared SIMD `StreamHash` / streambufs), `src/Index*.cpp` (search, construction, dynamic updates, persistence, `IndexFiltered.cpp`, `IndexRaBitQ.cpp`), `src/SparseIndex.cpp` (Block-Max sparse IP), `src/SetIndex.cpp`, `src/SmallN.cpp`, `cmd/` (CLI), `tools/` (CLI helpers, HDF5 I/O), `sdks/` (C, Go, Python, Rust, TypeScript).

## 2. Data Structures

### 2.1 SoAGraph

The graph is stored as Structure-of-Arrays so that traversal reads only the fields it needs from contiguous regions and does not pollute the cache with unused data.

| Array                      | Type                     | Content                                            |
| -------------------------- | ------------------------ | -------------------------------------------------- |
| `sign_mag_data_`           | uint64 `[N x 2 x words]` | sign/magnitude bit planes (construction-time beam) |
| `edge_ids_`, `offsets_`    | uint32                   | CSR adjacency                                      |
| `raw_flat_` (on the index) | fp16 `[N x D]`           | raw vectors for exact re-computation               |

Concurrency uses a `shared_mutex`. Search APIs (`search`, `searchBatch`, `searchBatchFlat`, `size`) take a shared lock; `insert`, `update`, `updateBinary`, `remove`, `flush`, `rebuild`, and the retraining APIs take an exclusive lock. A per-thread `SearchContext` is borrowed from a pool through RAII and its buffers are reused (zero allocation in steady state).

### 2.2 Quantized stores

| Store                             | Precision                                                                | Use                                                                                            | Lifetime                                 |
| --------------------------------- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- | ---------------------------------------- |
| `raw_flat_`                       | fp16                                                                     | final exact re-rank, fp16 beam                                                                 | always present                           |
| SQ4U (`sq4u_rec_`)                | 4-bit, global step                                                       | `sq4u` beam and upper-layer descent                                                            | opt-in (`buildSQ4U`), `mt_sq4u.bin`      |
| per-dim SQ8 (`raw_pdsq8_codes_`)  | 8-bit, per-dimension lo/step                                             | `perdim_sq8` beam for angular fp16 data (VNNI)                                                 | lazily built (`once_flag`)               |
| raw uint8 (`raw_s8_`)             | int8                                                                     | exact scoring for integer [0,255] L2 data                                                      | lazily built                             |
| sign/mag                          | 1-bit x 2 planes                                                         | neighbor search during construction                                                            | SoAGraph                                 |
| `RaBitQFS` (`FastScanColocArena`) | Transposed FastScan co-located RaBitQ (auto 4b/2b/1b + FP16/FP32 header) | opt-in quantization tier (`BlockOrthogonalTransform` `d_pad = 64*k`, `Quantization::RaBitQFS`) | opt-in (`RaBitQ.hpp`, `IndexRaBitQ.cpp`) |

Primary peak-performance search paths use `SQ4U`, `PerDimSQ8`, and `BinaryIndex`; `RaBitQFS` (`Quantization::RaBitQFS`) is provided as an opt-in transposed FastScan co-located RaBitQ quantization tier.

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
- `rebuildGraphSelf` refines graph quality after a bulk load (search-based neighbor reselection plus α-RNG). `rebuildGraphBruteForce` rebuilds from exact neighbors.

### 3.2 α-RNG pruning (AlphaRNGPruner)

A candidate u (at distance d(p,u) from pivot p) is dropped when an already accepted neighbor v satisfies `d(v,u) < (1/alpha_eff) * (d(p,u) - (alpha_eff+1)*tau)`, where `alpha_eff = alpha_base + kappa * tau`. As the quantization noise `tau` grows, `alpha_eff` grows and fewer edges are removed, compensating for edges that noise would otherwise prune incorrectly. With `kappa = 0` this reduces to standard Vamana.

### 3.3 SignQuantizer and signDist (construction only)

- `encode`: normalization, an orthogonal rotation, then a sign plane and a magnitude plane stored word-interleaved. The rotation is needed because non-negative histograms such as SIFT lie in the positive orthant, where raw sign bits carry no information.
- `signDist(p,q) = popcount( XOR(sign_p, sign_q) AND OR(mag_p, mag_q) ) / D`: the fraction of dimensions where signs disagree and the amplitude is significant. It approximates `(1 - cos)/2`.
- SIMD: AVX-512 VPOPCNTDQ (`vpopcntq`), AVX2 (`sad_epu8` plus a lookup table), or a generic `__builtin_popcountll` loop, selected at compile time.
- `calibrateTau` estimates sigma from the mean absolute value of rotated components and sets tau from the 99th percentile of the error on random pairs.
- It is not used at query time; query distances come from the engines in section 4.

### 3.4 Multi-tier construction (`buildMultiTier` / `buildMultiTierLight`)

```text
buildMultiTier(): (alias for buildMultiTierLight())
  d_eff = D rounded up to a power of two
  SRHT initialization (seed = 42)
  (optional) buildSQ4U / HnswUpper / reorderForLocality
```

- **SRHT**: `y = (1/sqrt(D)) H D_rand x`. It is orthogonal, so it preserves distances while spreading quantization error evenly across dimensions. The Walsh-Hadamard transform is an O(D log D) butterfly. There are SIMD-specialized paths for small dimensions (the README cites D=128; the code also has AVX2 d32/d64 paths).

### 3.5 Locality reordering (`reorderForLocality`)

Node IDs are permuted so that nodes visited consecutively by the beam are adjacent in memory. Modes: BFS and GORDER (greedy window co-occurrence). `raw_flat_`, all code stores, `entry_points_`, and `id_to_external_` are permuted consistently. Results are mapped back through `id_to_external_`, so recall stays bit-identical.

### 3.6 Persistence

- `save` / `load` (`ArcFlareIndex` and `BinaryIndex`): graph, SignQuantizer, raw vectors, and entry points in one file (`aqindex` / `binary.afidx`), written atomically via temp file + POSIX `fsync` + `rename` followed by directory `fsync`.
  `aqindex` ends with an optional 16-byte trailer (`AFIXSUM1` + 64-bit `StreamHash` digest) and `binary.afidx` ends with an optional 16-byte trailer (`AFBNCSUM` + 64-bit `StreamHash` digest); `save()` always writes the trailer, while `load()` verifies it when present and still loads legacy trailer-free files. Cost: [design-decisions.md](design-decisions.md#checksum-trailer-cost).
- `saveMultiTier` / `loadMultiTier` and `ArcFlare::Index::save` / `load`: `arcflare_unified.meta` (`AFUI` v2 with `AdvancedConfig` extension + checksum; v1 loadable) plus `mt_*.bin` files (`mt_meta.bin`, `mt_srht.bin`, `mt_idmap.bin`, and optional `mt_hnsw_upper.bin`, `mt_sq4u.bin`, `mt_raw_f32.bin` [`AF32`], `mt_medoid_router.bin` [`AFMR`], `mt_rabitqfs.bin` [`RQFS`], `mt_tags.bin` [`AFTG`], `mt_filter_meta.bin` [`AFMF` + 64-bit FNV-1a]). All optional sidecars are validated on load and may be absent without breaking compatibility.
- Dynamic updates & flush: `update()` / `updateBinary()` replace a live vector while preserving its external ID and `MetadataStore` attributes (and `raw_f32_` when enabled); `flush()` / `flush(dir)` consolidate pending dynamic mutations and atomically persist to the bound directory.

### 3.7 Native HNSW construction (`buildHnswGraph`)

`include/arcflare/HnswBuild.hpp` builds the level-0 graph and the upper layers used by `hnsw_seed` from the index's own fp16 vectors, so no external HNSW library is needed. It follows the standard HNSW insertion procedure:

1. Draw each node's top level as `floor(-ln(U) / ln(M))`, with `U` a pure function of `(seed, node id)`.
2. For a new node, descend greedily from the entry point through the layers above its level.
3. On each layer from `min(level, maxlevel)` down to 0, run a beam search of width `ef_construction`, keep up to `M` neighbors with the diversity heuristic (a candidate is kept only if it is closer to the query than to every already kept neighbor), link both ways, and re-prune any neighbor list that overflows (`2*M` at level 0, `M` above).
4. A node taller than the current maximum becomes the entry point.

Nodes are inserted in parallel (OpenMP). Neighbor lists are guarded by striped mutexes and a thread never holds two of them at once, so the scheme cannot deadlock; the entry point is protected by a global mutex. A single-threaded build is deterministic. Distances use float copies of the vectors (unit-normalized for Angular/Cosine); tombstoned nodes and zero vectors under Angular are excluded. The result is installed with `replaceGraphEdges` (which invalidates derived SQ4U/PerDimSQ8 colocation caches) followed by `setHnswUpper`. It must run after `buildMultiTier()` and before `reorderForLocality()`. `insert` / `insertBatch` do not update the upper layers afterwards.

In local single-core A/B runs against hnswlib-grafted graphs (same parameters, same sweeps), sift-128 and glove-25 matched within noise and lastfm was 3-6% faster with equal or slightly higher recall.

## 4. Search Pipeline

### 4.1 Overview

```text
query float[D]
  -> SRHT (into d_eff space)
  -> [A] seeding:     HNSW upper-layer descent (`hnsw_seed`), `QuantizedMedoidRouter` (`emeans_clusters`), or entry-point fallback
  -> [B] exploration: graph beam (`fp16` / `pdsq8` / `sq4u` / `rabitq`)
  -> [C] re-rank:     exact L2 / IP from raw_flat_ (fp16)
  -> id_to_external_ -> SearchResult{id, distance} (ascending)
```

Supported metrics: L2, Angular, Cosine, InnerProduct. Angular uses normalization plus inner product; MIPS uses `-dot` as the distance.

### 4.2 Seeding

**A1: Entry-point fallback (default without `HnswUpper`)**
When `hnsw_seed` is disabled or no `HnswUpper` is present, the beam seeds directly from `entry_points_` (or the first live node if none are valid), scored with the active beam store (`fp16` / `SQ4U`) when available.

**A2: HNSW upper-layer descent (`hnsw_seed`, opt-in)**
Using `HnswUpper` (levels >= 1 mapped to ArcFlare IDs), a greedy descent yields a single entry point and the beam starts there. Descent distances use the active beam store (`fp16`, `per-dim SQ8`, `SQ4U`, or `RaBitQFS` via `upper_fs_codes.scoreNode` when `!is_inner_product_`). The upper layers come either from the native HNSW builder of section 3.7 (`buildHnswGraph`, `arcflare hnsw-build`, Python `build_hnsw`) or from native upper-only construction (`buildNativeUpper`, `arcflare upper-build`). The path is active when `hnsw_seed` is set, the index has an `HnswUpper`, the metric is not `InnerProduct`, and the beam is `fp16`, `perdim_sq8`, `SQ4U`, or `RaBitQFS`. Otherwise the index falls back to entry-point seeding and warns once. Solo 1T QPS gains are +12.3–22.1% on sift and +8.5–13.4% on fashion-mnist for L2 with the SQ4 batch beam.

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

| Engine                          | Distance                                                                                                                                            | Main SIMD                                                                                                                  | Notes                                                                                                                                                                                                                                                                                                                      |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| FP16 beam                       | exact fp16 L2 / IP (`l2_sq_f32_fp16`, `ip_f32_fp16`, 4x/8x)                                                                                         | AVX2 + F16C + FMA                                                                                                          | no approximation during traversal                                                                                                                                                                                                                                                                                          |
| `perdim_sq8` (pdsq8)            | uint8 codes with per-dimension lo/step against an int8 query (`pdsq8_dot_1x`, 4x, 8x, `_dyn` up to 5120D)                                           | AVX-512 VNNI (`dpbusd`) preferred, separate paths on other ISAs                                                            | angular / spherical IP metric; uses `IntBeamPool` (exact `int32` scoring avoids float precision loss `> 2^24` at 5120D) + `pdsq8_term_stop_i32`; supports `term_eps >= 0` in 1T and Batch, and tombstones/overflow (`HAS_DYN`) in batch interleaved mode (`raw_pdsq8_codes_.size() > 32 MiB`); no per-vector metadata      |
| `sq4u`                          | 4-bit nibbles against a half-step integer query: `\|\|q' - step * c\|\|^2 = (step/2)^2 (sum qq^2 + 4S)`, `S = sum c(c-qq)`                          | `dpbusd` / `maddubs`                                                                                                       | requested with `beam_mode="sq4u"` (or `sq4u=true` under `auto`); uses `IntBeamPool` (int32 scoring + `ext_s_thr` `term_eps` pruning) and SQ4U PCA int8 tiled pre-projection (including Angular/Cosine via norm-rescaled `q_min`/`q_step`); one record = stride bytes (sift: 64 B = one cache line), no per-vector metadata |
| `RaBitQFS` (`BeamMode::RaBitQ`) | Transposed co-located FastScan (`RaBitQFS`, `FastScanColocArena`, auto 4b/2b/1b + FP16/FP32 header) under `BlockOrthogonalTransform`                | AVX-512 `VNNI` / `vpshufb`+`vpaddw`, AVX2 `vpshufb`+`sad_epu8` / `maddubs` / `wht64_block_avx2`                            | opt-in via `Quantization::RaBitQFS`; SIMD `prepare_query_fs` LUT build, multi-pop + full-block L1/L2 prefetch, pre-visited `term_eps` cutoff with rerank-pool guard, `G=4` batch interleaving, stack/8x FP16 early-exit rerank                                                                                             |
| `SQ42U` / `SQ2U` (`Sq42u.hpp`)  | Compact 2-bit (`256D -> 64B` coloc) and mixed `4b+2b` (`192D -> 64B` coloc, `384D -> 128B`) with dual intra-tier SRHTs folded into `sq4u_proj_mat_` | 8-wide AVX-512BW/VNNI (`S2u_8x_kernel_vec`, SBV `<= 128B` / VBS `> 128B`) + `MADV_HUGEPAGE`, AVX2 / scalar exact Q10 score | opt-in via `AdvancedConfig::sq4u_layout` (`Uniform4b` default, `Compact2b`, `Mixed42b`, `Auto`); `mt_sq4u.bin` v6 (v4/v5 compatible)                                                                                                                                                                                       |

SQ4U in brief: only a global `step` and per-dimension `lo` are stored (no per-vector scale or offset). The distance reduces to integer arithmetic on a quantized query, computed exactly in int32, and the `S4x_kernel` evaluates four records at once to saturate the execution ports. The query is stored with even dimensions first, then odd dimensions, so no nibble interleave is needed. The ranges (`c <= 15`, `|qq| <= 112`) are chosen so `maddubs` partial sums fit in int16.

### 4.4 Re-rank and finalization

Final candidates are re-scored exactly from `fp16` `raw_flat_` (or opt-in unscaled `fp32_rerank` store with `RawF32Metric` for `L2`/`Cosine`/`InnerProduct`, or exact `int8` `raw_s8_` for integer L2), the best `k` are sorted ascending, and IDs are mapped back through `id_to_external_`. `IntBeamPool` / `BeamPool` decouple candidate retention capacity (`pool_cap = min(max(lp_ef, rerank_n), 1024)`) from expansion limit (`ef`), so `rerank_n > ef` (including `ef <= k`) retains already-scored candidates for exact rerank without extra graph expansions. For `Draw >= 512`, `FP16` early-exit rerank (`l2_sq_f32_fp16_early_exit`, including Angular/Cosine with a `+0.008f` margin) and 1024-entry direct pool rerank (`rerankDirectPoolFp16`/`U8`) with `RerankEarlyStop` (capped at `valid_n <= 96` so large-`k` / `rr=128..512` pools are never truncated) cut full-dimension work; opt-in `PerDimSQ8` neighbor co-location (`pdsq8_nbr_blocks_`, `dmain <= 128`, 8-wide `dpbusd` SBV, `MADV_HUGEPAGE`) accelerates low-`ef` MIPS searches while leaving `dmain > 128` on the non-COLOC path. `RaBitQFS` uses pre-visited `term_eps` cutoff with rerank-pool guard and `FP16` early-exit rerank (`rerank_fs_fp16_early_exit`, `IndexRaBitQ.cpp`). Affine-invariant query-adaptive early stopping (`QAES`, `AdvancedSearchConfig::adaptive_stop > 0.0f`) shares the `USE_TERM_EPS` template slot with zero-size `EmptyQaes` layout when off so default hot-loop cache-line alignment is unchanged. For OOD builds (`buildOod`, `n_learn >= 1024`), `QuantizedMedoidRouter::buildFromOodQueries` clusters learn queries into query-space centroids with `1/(r+1)` rank-weighted GT voting and 2-level super-centroid CSR routing (`K * d_pad > 128 KiB`) alongside RoarGraph multi-hub edge projection (`alpha_ood^2` pruning, `IndexBuild.cpp`). Returned distances depend on the metric: L2 returns the Euclidean distance (not squared), Angular/Cosine returns the Euclidean distance between the unit-normalized vectors (`sqrt(2 (1 - cos))`), and InnerProduct returns `-dot(q, x)`. `rerank_factor` / `rerank_n`, `term_eps`, and `adaptive_stop` control how many candidates the quantized stage hands to the re-rank and when it stops (`max_visits > 0` estimates `ef` when `ef == 0` and disables the direct fast-path bypass).

## 5. SetIndex (Jaccard)

A standalone index for set search, independent of the dense index ([design-decisions.md](design-decisions.md#setindex-jaccard-ann)).

The unified public API (`include/arcflare/ArcFlare.hpp`, `ArcFlare::Index`) wraps `ArcFlareIndex` for dense metrics (`L2`, `Cosine`, and `InnerProduct` via Bachrach/Neyshabur spherical MIPS transform) and `BinaryIndex` (`binary.afidx`, packed 64-bit POPCNT Hamming kernels, `AFBNCSUM` trailer) under `Metric::Hamming`, persisting a lightweight `arcflare_unified.meta` (`AFUI` v2; v1 loadable) sidecar alongside the engine files.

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

| Area                          | Technique                                                                                                                                                                                                                                | Location                                             |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| Quantization                  | 4-bit (`SQ4U`), 8-bit (`pdsq8`), or opt-in transposed FastScan (`RaBitQFS`) during the beam; `fp16`/`int8` exact at the end                                                                                                              | `Sq4u.hpp`, `RaBitQ.hpp`, `Index*.cpp`               |
| SIMD instructions             | VNNI `dpbusd`, `maddubs`, vpshufb, `vpopcntq`, FMA, F16C                                                                                                                                                                                 | `SIMDUtils.hpp`, `Sq4u.hpp`, `SignDistance.hpp`      |
| Compile-time ISA selection    | 4-tier fallback (`AVX-512 -> AVX2 -> SSE2 -> scalar`) via `#if defined(__AVX512*__)` / `__AVX2__` / `__SSE2__`; FMA via `af_fmadd256`/`af_fmadd128` + ARM64 NEON (`__aarch64__` `yield` in `af_cpu_relax()`, `armv8-a+simd` ISA profile) | `SIMDUtils.hpp`, `SparseIndex.cpp`, all headers      |
| Conditional gating            | `FP16` early-exit rerank (`Draw >= 512`, L2 & Angular) and `RaBitQFS` pre-visited `term_eps` cutoff + `FP16` early-exit rerank                                                                                                           | `IndexRerank.cpp`, `IndexRaBitQ.cpp`                 |
| Memory layout                 | one record per cache line, SoA, neighbor codes laid out transposed by subspace, 64 B alignment, dynamic RAM-capped SQ4U neighbor colocation                                                                                              | `SoAGraph.hpp`, `AlignedAlloc.hpp`, `IndexQuant.cpp` |
| Huge pages                    | `MADV_HUGEPAGE` on allocations `>= 1.5 MiB` (`AlignedAlloc.hpp`; COLOC buffers use `>= 4 MiB`, fewer TLB misses)                                                                                                                         | `AlignedAlloc.hpp`                                   |
| Locality                      | `reorderForLocality` (BFS / GORDER)                                                                                                                                                                                                      | `Index.cpp`                                          |
| Prefetch                      | neighbor lists and records; `pf2hop` (2 hops ahead when `hnsw_seed` is active)                                                                                                                                                           | `Index.cpp`                                          |
| Instruction-level parallelism | 4x / 8x simultaneous evaluation kernels; batches processed several queries at a time (`qchunk`); Angular batch SQ4U int8 pre-projection                                                                                                  | `IndexSearchBatch.cpp`, `IndexQuant.cpp`             |
| Less work per query           | `hnsw_seed` / `QuantizedMedoidRouter`, `term_eps`, no-improve stop, `adaptive_stop`                                                                                                                                                      | `Index.cpp`                                          |
| Small resident sets           | L1D-resident open-addressing visited set, sorted-array beam with SIMD insertion                                                                                                                                                          | `SearchContext.hpp`                                  |
| Zero allocation               | reused `SearchContext`, `searchBatchFlat` (writes straight into caller buffers)                                                                                                                                                          | `SearchContext.hpp`, `Index.cpp`                     |
| Parallelism                   | OpenMP for batch search and construction (builds without OpenMP; pragmas are guarded by `_OPENMP`)                                                                                                                                       | `Index.cpp`, `SetIndex.cpp`                          |
| Compiler directives           | hot kernels are `always_inline`; lazy stores use `once_flag`                                                                                                                                                                             | `.cpp` files                                         |

### Trade-offs

- Lower bit widths save bandwidth but add quantization error. The number of candidates passed to the exact re-rank (`rerank_*`) is the main knob between recall and QPS.
- A larger `max_edges` raises recall but costs memory and more evaluations per node.
- `SQ4U`, `pdsq8`, and `RaBitQFS` help under specific conditions (L2 versus angular, dimension, data distribution), so none is the default for everything.

## 7. How to Choose an Engine

| Data characteristics                      | Configuration                                                                                                           |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| L2 / Angular dense, peak QPS (default)    | `Quantization::Auto` (`SQ4U` beam + `hnsw_seed`; PCA-256 for `D > 256`; `PerDimSQ8` for `InnerProduct` with `D <= 256`) |
| OOD / skewed MIPS (`InnerProduct`)        | `Quantization::PerDimSQ8` + `hnsw_seed` (`m = 32` for high recall)                                                      |
| Transposed FastScan co-located RaBitQ     | `Quantization::RaBitQFS` (auto 4b/2b/1b + FP16/FP32 block header)                                                       |
| Packed binary vectors (`Metric::Hamming`) | `BinaryIndex` (`Metric::Hamming` in `ArcFlare::Index`)                                                                  |
| Weighted sparse vectors (Inner Product)   | `SparseIndex` (`Block-Max uint16_t` AVX-512 + dominant-term clustering)                                                 |
| Sets (`Jaccard`)                          | `SetIndex`                                                                                                              |

For concrete recommended values see [tuning.md](tuning.md) and [configuration.md](configuration.md).

## 8. Safety and Robustness

- Every deserializer (`SoAGraph`, `SignQuantizer`, `loadMultiTier`) checks size computations from header values for overflow and verifies the remaining stream length or file size before allocating. Files containing out-of-range codes or IDs are rejected.
- Mutating APIs take the exclusive lock on `graph_->mutex()` and search APIs take the shared lock. `rebuildGraphSelf` runs parallel `search()` internally, so it locks only its setup and commit phases.
- Boundary conditions such as an empty index or mismatched dimensions are rejected with exceptions.
- The C and Python SDKs keep a `shared_mutex` per index. Python releases the GIL before acquiring `rw_mu_` to avoid lock-order inversion deadlocks.

## 9. Testing and Verification

- `tests/` holds 58 CTest targets (54 unit test targets plus 3 scalar fallback targets: `test_sq4u_kernel_scalar`, `test_phase3_rabitq_scalar`, and `test_filter_kernel_scalar`; plus 1 HDF5 target `test_recall_annb` when HDF5 is found) covering SIMD kernel agreement, graph invariants, persistence (golden on-disk fixtures, checksum trailers, atomic flush/update round-trips, corruption sweeps), bit-identical recall after reorder, SQ4U, RaBitQFS, SetIndex, and more.
- Verification matrix: 6-tier ISA CI matrix (`AVX-512`, `AVX-512 VNNI`, `AVX2`, `SSE2`, `ARM64 NEON`, `Non-SIMD`), non-OpenMP builds, and Clang/GCC scalar parity checks.
- Benchmarks: the GitHub Actions `benchmark.yml` compares engines on AVX-512 over 9 ANN-Benchmarks datasets x Solo 1T / Batch x recall 0.99 / 0.95 / 0.90 (54 conditions). The CI result is the authority for AVX-512 performance numbers in CI ([design-decisions.md](design-decisions.md#verification--benchmarking-invariants)).
