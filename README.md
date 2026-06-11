<div align="center">
<img src="./logo.png" width="50%" />
</div>
ArcFlare is a C++ approximate nearest-neighbor (ANN) library for high-dimensional dense
vectors. Its index is a navigable graph constructed with α-RNG pruning, where each node
holds a 2-plane sign/magnitude encoding of its SRHT-rotated vector; beam search traverses
the graph using a popcount sign distance for low-cost routing. A multi-tier ADC pipeline
sits on top: KMeans cluster seeding focuses the beam entry region, K=16 RoutingPQ
batch-scores all neighbors at each beam step via a single AVX2 `vpshufb` instruction,
RaBitQ-style Tier-1 int8 × sign-bit ADC reranks the beam candidates, and a final fp16
exact-L2 pass delivers the precise top-*k*. The combined design targets recall/QPS curves
that outperform NGT-QG and Glass on SIFT-1M, GloVe-100/200, GIST-960, and NYTimes-256.

---

## Name

**Arc** reflects the belief that the graph is the index. Every vector lives at a node;
every relationship between vectors is an arc. Insertion, search, and quality refinement
are all graph operations — pruning arcs that add no navigational value, traversing arcs
that lead toward the answer. The α-RNG pruning rule is a direct expression of this
philosophy: keep only the arcs that no existing neighbor can make redundant.

**Flare** captures how search should feel: an instantaneous burst that fans out from a
handful of entry points, propagates through the graph in SIMD-width waves, and then
contracts sharply to the exact top-*k*. Like a solar flare that releases energy in all
directions before the field lines snap back, beam search radiates wide and then collapses
to a precise answer through fp16 reranking.

**ArcFlare** is the union of those two ideas — a graph built on the principle that
structure matters, and a search built on the principle that speed and precision are not
opposites.

---

## Table of Contents

1. [Name](#name)
2. [Architecture](#architecture)
3. [Algorithms and Data Structures](#algorithms-and-data-structures)
4. [Installation](#installation)
5. [Quick Start](#quick-start)
6. [Configuration Reference](#configuration-reference)

---

## Architecture

### Component Map

```
ArcFlare
├── include/arcflare/
│   ├── Index.h            ← public API (ArcFlareIndex, Property, IndexConfig)
│   ├── SoAGraph.h         ← graph storage: sign bits + CSR + VectorRecord + RoutingPQ codes
│   ├── SignQuantizer.h    ← rotation + 2-plane sign/magnitude encoding
│   ├── SRHT.h             ← Structured Random Hadamard Transform
│   ├── SignDistance.h     ← signDist() popcount formula, 3-tier SIMD
│   ├── AsymDist.h         ← tier-1 ADC (int8 × sign bits), SQ8, sq8_encode_sym
│   ├── AsymDistTable.h    ← ADC state, tier-2 LUT build, residual quantization
│   ├── RoutingPQ.h        ← K=16 4-bit PQ, gpq4_build_lut, vpshufb batch scoring
│   ├── BeamSearcher.h     ← gamma_enq/gamma_term dual-pool beam search
│   ├── AlphaRNGPruner.h   ← α-RNG edge pruning, noise-adaptive kappa
│   ├── SearchContext.h    ← per-thread scratch (BeamPool, visited, ADC, LUT buffers)
│   ├── KMeansCentering.h  ← coarse quantizer, 2-level nearest centroid
│   ├── PCAProjector.h     ← optional dimension reduction before SRHT
│   ├── VectorRecord.h     ← per-node quantized payload (tier1+tier2+norm+centroid_id)
│   ├── SIMDUtils.h        ← l2_sq(), l2_sq_f32_fp16(), fp16/bf16 utilities
│   └── MetricType.h       ← L2 / Angular / Cosine / InnerProduct enum
└── src/
    └── Index.cpp          ← index construction, search, persist, reorder
```

### Insert Pipeline

```
raw float[D]
    │
    ▼
SignQuantizer::encode()
  normalize → Gram-Schmidt rotation → sign bit (x<0) + mag bit (|x|>tau·sigma)
  output: word-interleaved uint64[2·words]
    │
    ▼
BeamSearcher::route()   [sign-distance beam, unique lock]
  candidates ← greedy traversal of SoAGraph via signDist()
    │
    ▼
AlphaRNGPruner::prune()
  drop u if ∃v∈accepted : d(v,u) < (1/alpha_eff)·(d(p,u)-(alpha_eff+1)·tau)
  alpha_eff = alpha_base + kappa·tau
    │
    ▼
SoAGraph::setNeighbors()   [CSR append]
SoAGraph::addNode()        [sign-plane append, VectorRecord slot]
raw_flat_                  [fp16 append]
```

### Multi-Tier Construction (offline, call after all inserts)

```
buildMultiTier()
    │
    ├─ SRHT::apply() on all raw vectors
    ├─ KMeansCentering: cluster all rotated vectors
    ├─ (optional) PCAProjector: reduce dimension
    ├─ train tier-2 PQ codebook (D_eff/M subspaces, 256 centroids each)
    ├─ train RoutingPQ codebook (D_eff/M_routing subspaces, K=16 centroids each)
    │
    └─ for each node:
         tier1 ← SignQuantizer::encode (sign bits, 128-dim)
         tier2 ← PQ nibble codes (4-bit per subspace)
         norm  ← ||x_rot - centroid||₂ → float16
         cid   ← nearest KMeans centroid
         SQ8   ← sq8_encode_sym (int8, optional)
         SoAGraph::buildRoutingPQ: neighbor code blocks for vpshufb
```

### Search Pipeline (Multi-Tier ADC Path)

```
query float[D]
    │
    ▼ SRHT::apply()   [D_rand diagonal × Walsh-Hadamard × 1/√D]
    │
    ▼ KMeansCentering::nearest_2level()
      → n_probe clusters (L1 nearest + L2 neighbors of L1)
    │
    ▼ compute_residual_and_tier1()
      residual = q_rot - centroid
      q_int8  = round(residual × 127/||q_rot||)
      q_sum   = Σ q_int8[i]              ← bias correction term
    │
    ▼ buildGlobalLUT16()   [RoutingPQ uint8 LUT for vpshufb]
      dist_lut=false : LUT[s][c] = <q_sub, centroid_{s,c}>
      dist_lut=true  : LUT[s][c] = ||q_sub - centroid_{s,c}||²  (no norm gather)
    │
    ▼ Seeding
      score cluster members via RoutingPQ → insert top seeds into BeamPool
    │
    ▼ Beam Loop
      ┌──────────────────────────────────────────────────────────────┐
      │ pop best node from BeamPool                                  │
      │ prefetchRoutingPQ(node) → L2 prefetch of neighbor-code block │
      │ gpq4_build_lut / vpshufb batch-score all neighbors (K=16)   │
      │ tier1_adc_fast_d(): int8 query × sign bits (AVX-512 VNNI)   │
      │ gamma_enq check: enqueue if dist ≤ gamma_enq × d_k          │
      │ gamma_term check: stop if best_unvisited > gamma_term × d_k  │
      └──────────────────────────────────────────────────────────────┘
    │
    ▼ fp16 exact rerank
      l2_sq_f32_fp16(query, raw_flat_[id]) for top k×rerank_factor candidates
    │
    ▼ id_to_external_ remap (if reorderForLocality was applied)
    │
    ▼ []SearchResult{id, distance}   sorted ascending by exact L2
```

### Concurrency Model

```
Shared lock  (concurrent)  :  search(), searchBatch(), size()
Unique lock  (exclusive)   :  insert(), remove(), rebuild()
No lock      (caller must  :  save()
              serialize)
SearchContextPool           :  per-thread checkout/return via RAII SearchContextGuard
```

---

## Algorithms and Data Structures

### SRHT — Structured Random Hadamard Transform

**Formula:** `y = (1/√D) · H · D_rand · x`

- **D_rand**: random ±1 diagonal matrix generated from a seed. Each component of `x`
  is independently sign-flipped before the transform, breaking any axis-alignment
  in the input distribution.
- **H**: Walsh-Hadamard transform, computed in O(D log D) butterfly stages.
- **Effect**: SRHT is an orthogonal transform. It makes sign-quantization errors
  nearly uniform across dimensions for any input distribution — including non-negative
  histograms like SIFT.
- **SIMD specialization (D=128)**: AVX-512F and AVX2 implementations unroll all 7 WHT
  butterfly stages with explicit SIMD permutes/blends, avoiding branch overhead and
  keeping all 128 floats in registers for the full transform.

### SignQuantizer — 2-Plane Sign/Magnitude Encoding

Each vector is encoded into two bit planes:

```
encode(x):
  x̂  = x / ||x||₂                    (L2 normalize)
  r   = R · x̂                         (rotate; R = Gram-Schmidt orthogonal matrix)
  for each dimension i:
    plane_A[i] = (r[i] < 0)           (sign bit)
    plane_B[i] = (|r[i]| > tau·sigma) (magnitude bit)
  pack A and B word-interleaved: out[2i]=A_word_i, out[2i+1]=B_word_i
```

**Tau calibration** (`calibrateTau`):
1. Estimate `sigma` from E[|N(0,σ²)|] = σ√(2/π): sample rotated components, compute
   mean absolute value, divide by √(2/π).
2. Set `tau = 0.5` (probe), compute `|signDist(p,q) - δ_true|` for random pairs.
3. Set `tau` to the 99th percentile of the error distribution.

**Why Gram-Schmidt rotation?** For non-negative histograms (e.g. SIFT), without
rotation all vectors lie in the positive orthant and sign bits convey no information.
A random orthogonal rotation distributes energy uniformly, making both planes
informative.

### signDist — 2-Plane Popcount Distance

```
δ(p, q) = popcount(XOR(sign_p, sign_q)  AND  OR(mag_p, mag_q)) / D
```

- `XOR(sign_p, sign_q)`: dimensions where the sign flips between p and q.
- `OR(mag_p, mag_q)`: dimensions where at least one vector has a large component.
- **Interpretation**: fraction of dimensions where the sign disagrees **and** the
  component is significant. Approximates `(1 - cos(θ)) / 2` for unit vectors.

**SIMD paths** (compile-time dispatch):
| ISA | Instruction | Throughput |
|-----|-------------|-----------|
| AVX-512 + VPOPCNTDQ | `vpopcntq` | 64 bits/cycle |
| AVX2 | `_mm256_sad_epu8` + lookup | scalar-corrected |
| Generic | `__builtin_popcountll` loop | portable |

### Tier-1 ADC — Asymmetric Distance Computation

Approximates the inner product between a float32 query and a binary-quantized
database vector using RaBitQ scaling:

```
tier1_adc(q_int8, sign_bits):
  result = Σ_i  q_int8[i] · (2·sign_bit[i] − 1)
         = 2·Σ_{bit=1} q_int8[i]  −  q_sum
```

The `2·sum_pos - q_sum` identity eliminates a sign-flip loop: only positive-bit
positions are summed with `q_int8[i]`, then the bias is subtracted.

**Scaling constant**: `RABITQ_SCALE = √(π/2) ≈ 1.2533`  
Derived from the half-normal expectation `E[|x_i|] = σ√(2/π)`.

**SIMD paths**:
- **AVX-512 VNNI**: `_mm512_maskz_set1_epi8` expands the 128 sign bits into a
  sign-mask vector; two `_mm512_dpbusd_epi32` instructions cover all 128 dimensions
  in one pass.
- **AVX2**: 4-block loop with `_mm256_cvtepi8_epi16` + `_mm256_madd_epi16`.
- **Scalar**: plain loop, portable.

### RoutingPQ — K=16 Global Product Quantizer

K=16 is the key design choice: 4-bit codes give exactly 16 centroids per subspace,
so the per-subspace LUT fits in one 16-byte half of a 256-bit `vpshufb` register.

```
gpq4_score_batch_avx2(codes[32], lut_uint8[2][256]):
  lo_nibbles = codes & 0x0f           // lower nibble of each byte
  hi_nibbles = (codes >> 4) & 0x0f   // upper nibble
  score += _mm256_shuffle_epi8(lut_lo, lo_nibbles)  // 32 lookups in 1 instruction
  score += _mm256_shuffle_epi8(lut_hi, hi_nibbles)
```

One `_mm256_shuffle_epi8` handles **32 simultaneous 4-bit lookups**, giving a
16× throughput advantage over K=256 PQ at each subspace.

**Two LUT modes** (selected per-query via `AF_DIST_LUT`):
- **IP mode**: `LUT[s][c] = ⟨q_sub, centroid_{s,c}⟩`. Beam kernel assembles
  `L2 = ||q||² + ||x||² - 2·IP`; requires a per-neighbor `||x||²` norm read.
- **dist mode**: `LUT[s][c] = ||q_sub − centroid_{s,c}||²`. Beam kernel accumulates
  L2 directly — eliminates the per-neighbor norm gather, reducing L3 cache pressure.

### SoAGraph — Structure-of-Arrays Graph Storage

```
sign_mag_data_  [N × 2 × words_]     uint64  sign/mag bit planes, contiguous
neighbors_csr_  [total_edges]         uint32  CSR neighbor IDs
offsets_csr_    [N+1]                 uint64  CSR row offsets
vrec_flat_      [N × vrec_stride_]    uint8   VectorRecord (tier1+tier2+norm+cid)
rpq_blocks_     [variable]            uint8   RoutingPQ neighbor-code blocks
rpq_offsets_    [N]                   uint32  per-node offset into rpq_blocks_
```

**rpq_blocks_ layout** (per node, ROUTING_PQ_BLOCK = 16):
```
Block 0: codes for neighbors [0..15], packed transposed by subspace for vpshufb.
Block 1: codes for neighbors [16..31], ...
Fused: last 4 bytes of each block hold bf16 norms for IP mode (optional).
```

Transposed subspace packing means the AVX2 vpshufb kernel sees all 16 neighbors
for subspace `s` in a single 16-byte load, maximizing vectorization depth.

### VectorRecord (38 bytes, D=128)

| Field | Bytes | Content |
|-------|-------|---------|
| `tier1[16]` | 16 | 128 sign bits after SRHT rotation |
| `tier2[16]` | 16 | 32 × 4-bit PQ nibble codes |
| `norm_fp16` | 2 | `||x_rot − centroid||₂` as IEEE fp16 |
| `centroid_id` | 4 | KMeans cluster assignment |

`norm_fp16` stores the `||x||²` term for the ADC distance formula
`||q−x||² = ||q||² + ||x||² − 2⟨q,x⟩`. The `||q||²` term is constant per query;
only `||x||²` must be looked up per candidate (or eliminated with `dist_lut=true`).

Variable-dimension indices use `VectorRecordView` / `VectorRecordConstView` with
a runtime `vrec_stride = D_eff/4 + 6`.

### AlphaRNGPruner — Noise-Adaptive α-RNG

Standard Vamana pruning with a tau-adaptive effective alpha:

```
alpha_eff = alpha_base + kappa × tau
threshold(d_pu) = (1/alpha_eff) × (d_pu − (alpha_eff+1) × tau)

prune u if ∃ accepted v : d(v, u) < threshold(d(p, u))
```

- **alpha_base** (≈1.2): base strictness. Higher = sparser graph, higher QPS, lower recall.
- **kappa** (default 1.0): scales `alpha_eff` with quantization noise `tau`. When tau
  is large (sign-distance is noisy), `alpha_eff` grows and the pruning threshold shrinks,
  preserving more edges to compensate.
- **kappa=0**: reduces to standard Vamana pruning (tau-independent).

### BeamSearcher — Dual-Pool Beam Search

```
BeamPool (lp_ef capacity):
  active:    priority queue of (dist, node_id) yet to be expanded
  inactive:  nodes already expanded (for deduplication via visited set)

route(query_bq, k, entry_points):
  insert entry_points into BeamPool
  while active is non-empty:
    u = pop_min(active)
    if dist(u) > gamma_term × d_k: break
    for each neighbor v of u (via SoAGraph CSR):
      if visited(v): skip
      d = signDist(query_bq, getNodeSign(v))
      if d ≤ gamma_enq × d_k: push(v, d)
  return top-k from inactive pool
```

`gamma_enq` and `gamma_term` are independent thresholds. Setting
`gamma_term > gamma_enq` ensures expansion continues past the current k-th best
distance until the frontier is clearly outside the top-k region.

### KMeansCentering — 2-Level Cluster Probe

Coarse quantizer used for warm-start seeding and ADC residual estimation:

```
nearest_2level(query, n_probe):
  level-1: find nearest centroid c* among k_clusters
  level-2: find nearest centroid among {c*, cluster_neighbors_[c*]}
  return top-n_probe centroids by IP/L2
```

`cluster_neighbors_` is precomputed by `buildCoarseQuantizer()` so level-2 lookup
is a single linear scan over a small neighbor list (no full codebook scan).

### reorderForLocality

Permutes node IDs so that beam-walk neighbors are adjacent in memory, maximizing
L1/L2 cache hit rate for neighbor-code loads:

| Mode | Strategy | Best for |
|------|----------|----------|
| `BFS` | Breadth-first from entry points | General-purpose |
| `RCM` | Reverse Cuthill-McKee (degree-ascending BFS, reversed) | Sparse band structure |
| `GORDER` | Greedy window co-occurrence (Coleman NeurIPS 2022) | Maximizing L1/L2 hits |

All auxiliary arrays (`rpq_blocks_`, SQ8 codes, norms, `raw_flat_`, `cluster_members_`,
`entry_points_`, `id_to_external_`) are permuted consistently. Recall is
**bit-identical** after reordering.

---

## Installation

### Requirements

| Dependency | Version | Notes |
|-----------|---------|-------|
| CMake | ≥ 3.16 | |
| GCC | ≥ 11 | or Clang ≥ 14 |
| C++ standard | C++20 | `std::bit_cast`, designated initialisers |
| OpenMP | any | Optional; needed for `searchBatch` parallelism |
| HDF5 | any | Optional; only needed for `ann_bench` |

**CPU requirements**: x86-64 with AVX2. AVX-512F + VNNI are auto-detected at compile
time and used when available. The library falls back to AVX2 or scalar paths.

### Build from Source

```bash
git clone https://github.com/vdaas/ArcFlare.git
cd ArcFlare

cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release

cmake --build build --parallel
```

Compiled artifacts:
- `build/libarcflare.a` — static library
- `build/tests/test_*` — unit tests
- `build/tests/ann_bench` — HDF5 benchmark (if HDF5 found)

### Run Tests

```bash
ctest --test-dir build --output-on-failure
```

### Install System-Wide

```bash
cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local

cmake --build build --parallel
cmake --install build
```

Installs:
- `$PREFIX/lib/libarcflare.a`
- `$PREFIX/include/arcflare/*.h`

### CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `ARCFLARE_BUILD_TESTS` | `ON` | Build test and bench executables |
| `ARCFLARE_MARCH` | *(empty)* | Override `-march` flag (default: `native`) |
| `AF_PROFILE` | `OFF` | Enable per-region diagnostic timers in `search()` |

Example: target AVX2 without AVX-512 (reproducible CI builds):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DARCFLARE_MARCH=x86-64-v3
```

### Embedding in a CMake Project

```cmake
add_subdirectory(arcflare)          # or use FetchContent / install

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE arcflare)
```

---

## Quick Start

### 1 — Basic Insert and Search

```cpp
#include "arcflare/ArcFlare.h"   // umbrella header
using namespace ArcFlare;

// ── Configure ──────────────────────────────────────────────
ArcFlareIndex::Property prop;
prop.dimension      = 128;
prop.metric         = MetricType::L2;
prop.max_edges      = 64;       // max out-degree per node
prop.n_entry_points = 8;        // diverse beam starting points
prop.alpha          = 1.2f;     // α-RNG strictness
prop.gamma_enq      = 0.15f;    // enqueue threshold × d_k
prop.gamma_term     = 0.35f;    // termination threshold × d_k
prop.k_prime_factor = 2.0f;     // internal search width multiplier

// ── Build quantizer ────────────────────────────────────────
SignQuantizer bq;
bq.init(prop.dimension);
bq.setRandomRotation(/*seed=*/42);

// Calibrate tau from a representative sample
std::vector<const float*> ptrs;
for (const auto& v : dataset) ptrs.push_back(v.data());
bq.calibrateTau(ptrs, /*n_sample_pairs=*/10000, prop.metric);

// ── Construct index ────────────────────────────────────────
auto graph = std::make_unique<SoAGraph>(prop.dimension / 64);
ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});

// ── Insert vectors ─────────────────────────────────────────
for (const auto& vec : dataset)
    idx.insert(vec);

// ── Search ─────────────────────────────────────────────────
std::vector<float> query(128, /* ... */);
auto results = idx.search(query, /*k=*/10);

for (const auto& r : results)
    printf("id=%-6u  dist=%.6f\n", r.id, r.distance);
```

### 2 — Full Multi-Tier ADC Pipeline

```cpp
// After inserting all vectors, build the multi-tier ADC structures:
idx.buildMultiTier();

// Reorder node IDs for cache-locality before saving (optional but recommended)
idx.reorderForLocality(ArcFlareIndex::ReorderMode::GORDER);

// Persist the index to disk
idx.save("my_index/aqindex");       // graph + BQ quantizer + entry points
idx.saveMultiTier("my_index");      // SRHT, KMeans, RoutingPQ, SQ8, etc.
```

```cpp
// Load later (graph first, then multi-tier)
ArcFlareIndex idx = ArcFlareIndex::load("my_index/aqindex");
idx.loadMultiTier("my_index");

// ADC beam search with explicit per-call parameters
auto results = idx.search(
    query,
    /*k=*/          10,
    /*gamma_enq=*/  0.20f,
    /*gamma_term=*/ 0.40f,
    /*rerank_factor=*/ 3,   // search 3×k candidates, return top k
    /*max_visits=*/ 500     // hard QPS knob; 0 = unlimited
);
```

### 3 — Batch Search (Parallel via OpenMP)

```cpp
prop.n_search_threads = 16;   // 0 = omp_get_max_threads() at call time

std::vector<std::vector<float>> queries = /* ... */;
auto batch = idx.searchBatch(queries, /*k=*/10);
// batch[i] = top-k results for queries[i]
```

### 4 — Zero-Allocation Steady-State Search

For latency-sensitive tight loops (e.g. serving via CGO), use the injected
`SearchParameters` + `SearchContext` API to avoid per-call heap allocation and
env-var reads:

```cpp
// One context per thread — never share across threads
SearchContext ctx;

SearchParameters params;
params.k             = 10;
params.gamma_enq     = 0.20f;
params.gamma_term    = 0.40f;
params.rerank_factor = 3;
params.max_visits    = 500;
params.n_probe       = 3;       // clusters to probe

// Reuse ctx across calls; idx acquires no lock with this overload
for (const auto& q : queries) {
    auto results = idx.search(q, params, ctx);
    // process results ...
}
```

### 5 — Graph Quality Improvement

`rebuildGraphSelf` re-edges the graph using the ADC search path itself, producing
higher-quality adjacency without external data:

```cpp
// Requires buildMultiTier() to be called first
idx.rebuildGraphSelf(
    /*k_search=*/  40,      // candidates per node
    /*gamma=*/     0.30f,   // beam gamma for self-search
    /*n_threads=*/ 16,
    /*new_alpha=*/ 1.2f,    // < 0 = keep current alpha
    /*new_max_edges=*/ 64   // < 0 = keep current max_edges
);
```

---

## Configuration Reference

### Property Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `dimension` | int | 128 | Input vector dimension. Must be a multiple of 64. |
| `metric` | MetricType | L2 | `L2` (SIFT, GIST), `Angular`/`Cosine` (GloVe, NYTimes), `InnerProduct` |
| `alpha` | float | 1.2 | α-RNG strictness. Higher = sparser graph, higher QPS, lower recall. |
| `kappa` | float | 1.0 | Tau-scaling coefficient. 0 = standard Vamana (no noise adaptation). |
| `gamma_enq` | float | 0.15 | Enqueue threshold. Candidate enqueued if `dist ≤ gamma_enq × d_k`. |
| `gamma_term` | float | 0.35 | Termination threshold. Stops when `best_unvisited > gamma_term × d_k`. |
| `k_prime_factor` | float | 2.0 | `k_prime = k × factor` candidates explored before exact rerank. |
| `n_tau_samples` | int | 10000 | Pairs sampled for `calibrateTau()`. |
| `n_entry_points` | int | 8 | Beam starting points, selected via k-means++ seeding. |
| `max_edges` | int | 64 | Maximum out-degree per node after α-RNG pruning. |
| `n_search_threads` | int | 0 | OpenMP threads for `searchBatch()`. 0 = `omp_get_max_threads()`. |
| `k_clusters` | int | 0 | KMeans clusters. 0 = auto-selected heuristic. |
| `n_cluster_seeds` | int | 32 | Seeds scored per probed cluster (L2 mode). |
| `seeds_per_cluster` | int | 64 | Per-cluster seed cap for Angular mode. 0 = unbounded. |

### AF_* Environment Variables

Environment variables are read once at index construction via `searchConfig()` and
stored in `IndexConfig`. They override structural routing decisions without recompilation.

| Variable | Default | Description |
|----------|---------|-------------|
| `AF_EF` | 0 | Hard cap on BeamPool size. 0 = unlimited. |
| `AF_CQ_PROBE` | 3 | Number of KMeans clusters to probe per query. |
| `AF_SEEDS` | 0 | Override `n_cluster_seeds` at runtime. 0 = use Property value. |
| `AF_SEED_CAP_TOPK` | 0 | Angular: select top-K seeds by IP instead of linear scan. |
| `AF_TERM_EPS` | 0 | Early termination: stop if `d_k` improves by less than this per round. |
| `AF_REFINE_MULT` | 0 | Refine candidate multiplier before exact rerank. |
| `AF_RERANK_N` | 0 | Override rerank candidate count. 0 = use `k × rerank_factor`. |
| `AF_RERANK_SQ8` | 0 | Use SQ8 int8 dot product for the rerank pass. |
| `AF_BATCH_ROUTING` | 1 | Enable K=16 vpshufb batch RoutingPQ (Stage B/C). |
| `AF_DIST_LUT` | 1 | Use distance-mode LUT; eliminates per-neighbor norm reads. |
| `AF_USE_GLOBAL_ROUTING` | 0 | Enable K=256 global PQ routing (Stage A); higher accuracy, 16× LUT build cost. |
| `AF_SQ8` | 0 | Enable symmetric SQ8 int8 routing (single `vpdpbusd` path). |
| `AF_GRAPH_ENTRY` | 0 | Skip KMeans seeding; begin beam directly from `entry_points_`. |
| `AF_VERSIONED_VIS` | 0 | Use versioned uint16 visited array (O(1) reset) instead of bitset. |

### Tuning Guide

**QPS vs Recall tradeoffs:**

```
Higher QPS:
  max_visits (hard cap)           — primary knob; set to 200–1000
  gamma_enq  ↓ (e.g. 0.10)       — narrower enqueue window
  gamma_term ↓ (e.g. 0.20)       — earlier termination
  alpha      ↑ (e.g. 1.4)        — sparser graph, fewer hops
  AF_CQ_PROBE ↓ (e.g. 1)         — fewer cluster probes

Higher Recall:
  max_visits = 0                  — unlimited
  gamma_enq  ↑ (e.g. 0.30)
  gamma_term ↑ (e.g. 0.60)
  rerank_factor ↑ (e.g. 4–8)
  k_prime_factor ↑ (e.g. 4.0)
  AF_CQ_PROBE ↑ (e.g. 5)

Angular datasets (GloVe, NYTimes):
  metric = MetricType::Angular    — enables cosine seeding and L2-normalized inserts
  seeds_per_cluster = 64–128      — cap per-cluster seeding to bound QPS variance
  AF_SEED_CAP_TOPK = 1            — top-K seed selection
```

**Memory:**

```
raw_flat_ = N × D × 2 bytes (fp16)     — dominant for high D
SoAGraph  = N × (2 × words + CSR)      — words = D/64
VectorRecord flat = N × 38 bytes
rpq_blocks_ = N × max_edges × M/2 B   — RoutingPQ neighbor codes
SQ8 codes = N × D_eff bytes (optional)
```

---

## License

See [LICENSE](LICENSE).
