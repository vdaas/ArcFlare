<div align="center">
<img src="./logo.png" width="50%" />
</div>

ArcFlare is a C++ approximate nearest-neighbor (ANN) library for high-dimensional dense
vectors. Its index is a Vamana navigable graph with α-RNG pruning, accelerated by a
three-stage search pipeline: KMeans cluster seeding focuses the entry region,
K=16 RoutingPQ batch-scores seeds via AVX2 `vpshufb`, and an fp16 exact-L2 beam
traverses the graph one hop at a time — evaluating each neighbor's true squared-L2
distance from raw fp16 storage rather than approximations. The combined design targets
recall/QPS curves competitive with HNSW and Vamana on SIFT-1M, GloVe-100/200,
GIST-960, and NYTimes-256.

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
7. [CLI Reference](#cli-reference)

---

## Architecture

### Component Map

```
ArcFlare
├── include/arcflare/
│   ├── Index.hpp           ← public API (ArcFlareIndex, Property, reorder/persistence/SQ4U/ScanTier)
│   ├── SetIndex.hpp        ← standalone Jaccard ANN index (AVX2/AVX-512 merge, MinHash, NN-descent)
│   ├── SoAGraph.hpp        ← graph storage: sign bits + CSR + node_cids + RoutingPQ codes
│   ├── SignQuantizer.hpp   ← rotation + 2-plane sign/magnitude encoding
│   ├── SRHT.hpp            ← Structured Random Hadamard Transform
│   ├── SignDistance.hpp    ← signDist() popcount formula, AVX2/AVX-512 SIMD
│   ├── Sq4u.hpp            ← global-scale 4-bit quantization kernels (SQ4U)
│   ├── AnisoPQ.hpp         ← anisotropic / AVQ PQ utilities
│   ├── RoutingPQ.hpp       ← K=16 4-bit PQ, gpq4_build_lut, vpshufb/AVX-512 FastScan kernels
│   ├── BeamSearcher.hpp    ← sign-distance beam for graph construction
│   ├── AlphaRNGPruner.hpp  ← α-RNG edge pruning, noise-adaptive kappa
│   ├── SearchContext.hpp   ← per-thread scratch (BeamPool, visited, LUT buffers) + SearchParameters
│   ├── KMeansCentering.hpp ← coarse quantizer, centroid routing & SQ8 row quantization
│   ├── PCAProjector.hpp    ← optional dimension reduction before SRHT / SQ4U
│   ├── HnswGraft.hpp       ← hnswlib level-0 graph importer
│   ├── HnswUpper.hpp       ← opt-in upper-layer HNSW seeding hierarchy
│   ├── VectorRecord.hpp    ← IEEE fp16 / bfloat16 conversion helpers
│   ├── SIMDUtils.hpp       ← l2_sq(), ip_f32(), l2_sq_f32_fp16(), fp16 utilities
│   ├── AlignedAlloc.hpp    ← 64-byte aligned allocator with THP MADV_HUGEPAGE hint
│   ├── MetricType.hpp      ← L2 / Angular / Cosine / InnerProduct enum
│   └── unordered_dense.h  ← third-party (ankerl v4.4.0, kept as .h)
├── src/
│   ├── Index.cpp           ← index construction, beam search (FP16/PDSQ8/SQ4U), persistence, reorder
│   ├── ScanTier.cpp        ← LUT16 FastScan partition-scan tier
│   └── SetIndex.cpp        ← Jaccard SetIndex implementation
├── cmd/
│   ├── main.cpp            ← arcflare CLI entry point
│   └── sub_*.hpp           ← CLI subcommands (bench, build, insert, batch-insert, search, info/load, etc.)
├── tools/
│   ├── cli_common.hpp      ← shared parsers, timers, core-pinning, index load/save helpers
│   └── hdf5_io.hpp         ← ANN-Benchmarks HDF5 dataset reader & recall evaluators
└── sdks/
    ├── c/                  ← C API (extern "C"), arcflare_c.h
    ├── go/                 ← CGO wrapper
    ├── python/             ← nanobind extension (`arcflare_ext`)
    └── rust/               ← bindgen wrapper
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
SoAGraph::addNode()        [sign-plane & CSR append]
raw_flat_                  [fp16 append]
```

### Multi-Tier Construction (offline, call after all inserts)

```
buildMultiTier()
    │
    ├─ SRHT::apply() on all raw vectors
    ├─ KMeansCentering: cluster all rotated vectors (assign node_cids)
    ├─ train RoutingPQ codebook (D_eff/M_routing subspaces, K=16 centroids each, with BAPQ/SAQ optional transforms)
    │
    └─ for each node:
         cid   ← nearest KMeans centroid
         codes ← RoutingPQ 4-bit nibble codes
         SoAGraph::buildRoutingPQ: packed neighbor code blocks for vpshufb
         (optional) buildSQ4U(): global-scale 4-bit unsigned scalar quantization (Sq4u.hpp)
```

### Search Pipeline

The primary beam engine evaluates neighbors using **exact** fp16 L2², per-dim SQ8 VNNI (`perdim_sq8`), or meta-less 4-bit `SQ4U` (`sq4u` / `BeamMode::SQ4U`), with optional upper-layer HNSW seeding (`hnsw_seed`) and partition-scan LUT16 (`scan_reorder > 0`). RoutingPQ accelerations seed the frontier efficiently.

```
query float[D]
    │
    ▼ SRHT::apply()   [D_rand diagonal × Walsh-Hadamard × 1/√D]
    │
    ▼ KMeansCentering::nearest_2level()
      → n_probe clusters (L1 nearest + L2 neighbors of L1)
    │
    ▼ Seeding  [presort_seed_mult / PSM]
      for each probed cluster:
        score cluster members via RoutingPQ vpshufb → sort by RPQ score
        keep top (ef × presort_seed_mult) candidates   [PSM pre-filter]
        exact/quantized rescore                         [seed ranking]
      enqueue top seeds into beam frontier (ef capacity)
    │
    ▼ Beam Loop
      ┌────────────────────────────────────────────────────────────────┐
      │ pop best node p from frontier heap                             │
      │ term_eps: if dist(p) > (1+eps)×d_k  → break                   │
      │ no_improve: if no d_k improvement for 2/3×ef pops  → break     │
      │ for each neighbor v of p (via SoAGraph CSR):                  │
      │   if visited(v): skip                                         │
      │   evaluate neighbor distance (fp16 / pdsq8 / sq4u SIMD kernel) │
      │   if dist < d_k or heap not full: insert into beam             │
      └────────────────────────────────────────────────────────────────┘
    │
    ▼ id_to_external_ remap (if reorderForLocality was applied)
    │
    ▼ []SearchResult{id, distance}   sorted ascending by exact L2
```

**Beam acceleration mechanisms:**
- **PSM** (`presort_seed_mult`): RPQ-ranked seed cap before rescore — reduces seeding bandwidth.
- **No-improve early stopping**: stops the beam after `max(1, ef × 2/3)` consecutive pops with no `d_k` improvement.
- **`term_eps`**: stops beam expansion when the popped frontier distance exceeds `(1 + term_eps) × d_k`.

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

Used only during graph **construction** (insert-time beam). Search uses fp16 exact L2.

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

**AVX-512BW 4-block kernel** (`gpq4_batch_ip_avx512_4block`): when probing 4 consecutive
16-neighbor blocks in a single call, AVX-512BW loads two blocks per ZMM register and
processes all 4 blocks with fused shuffle/accumulate. Wall-clock cost ≈ 1 AVX-512BW
call rather than 4 sequential AVX2 calls, yielding ~+36% seeding throughput on Ice Lake.

SIMD dispatch hierarchy:
1. `__AVX512BW__`  → `gpq4_batch_ip_avx512_4block` (4×ZMM, 1 call)
2. `__AVX2__`      → two `gpq4_batch_ip_avx2_2block` calls
3. scalar          → four `gpq4_batch_ip_scalar` calls

**Role in beam / scan search:**
- Score cluster members and partitions using 4-bit `RoutingPQ` FastScan / vpshufb blocks.

RoutingPQ accumulates 4-bit subspace inner products in `LUT` mode (`LUT[s][c] = ||q_sub − centroid_{s,c}||²`), eliminating per-neighbor norm gathers and reducing cache pressure.

### fp16 Beam — Exact-Distance Neighborhood Traversal

When exact fp16 beam traversal is active, each neighbor is scored with true fp16 squared-L2 or inner-product distance via `l2_sq_f32_fp16` / `ip_f32_fp16` (4-lane and 8-lane SIMD kernels).

**No-improve convergence detection**:

```
NO_IMPROVE_LIMIT = max(1, ef × 2/3)

no_improve_cnt++  when d_k does not improve after a pop
break             when no_improve_cnt >= NO_IMPROVE_LIMIT
```

Auto formula `ef × 2/3` is empirically near-optimal across `ef=[40, 200]` on GIST-960 and SIFT-1M.

### SoAGraph — Structure-of-Arrays Graph Storage

```
sign_mag_data_  [N × 2 × words_]     uint64  sign/mag bit planes, contiguous
edge_ids_       [total_edges]         uint32  CSR neighbor IDs
offsets_        [N+1]                 uint32  CSR row offsets
raw_flat_       [N × D]               fp16    raw fp16 vectors (stored on ArcFlareIndex)
rpq_blocks_     [variable]            uint8   RoutingPQ neighbor-code blocks
rpq_offsets_    [N+1]                 uint32  per-node offset into rpq_blocks_
```

**rpq_blocks_ layout** (per node, ROUTING_PQ_BLOCK = 16):
```
Block 0: codes for neighbors [0..15] packed transposed by subspace for vpshufb + 16 × bf16 fused norms.
Block 1: codes for neighbors [16..31], ...
```

Transposed subspace packing means the AVX2/AVX-512 vpshufb kernel sees all 16 neighbors
for subspace `s` in a single load, maximizing vectorization depth.

### AlphaRNGPruner — Noise-Adaptive α-RNG

Standard Vamana pruning with a tau-adaptive effective alpha:

```
alpha_eff = alpha_base + kappa × tau
threshold(d_pu) = (1/alpha_eff) × (d_pu − (alpha_eff+1) × tau)

prune u if ∃ accepted v : d(v, u) < threshold(d(p, u))
```

- **alpha_base** (≈1.2–1.5): base strictness. Higher = sparser graph, higher QPS, lower recall.
- **kappa** (default 1.0): scales `alpha_eff` with quantization noise `tau`. When tau
  is large (sign-distance is noisy), `alpha_eff` grows and the pruning threshold shrinks,
  preserving more edges to compensate.
- **kappa=0**: reduces to standard Vamana pruning (tau-independent).

### BeamSearcher — Sign-Distance Beam (construction only)

Used during `insert()` to find neighbor candidates before α-RNG pruning. Not used
during search — see fp16 Beam above.

```
BeamPool (lp_ef capacity):
  frontier: priority queue of (dist, node_id) yet to be expanded

route(query_bq, k, entry_points):
  insert entry_points into frontier
  while frontier is non-empty:
    u = pop_min(frontier)
    if dist(u) > gamma_term × d_k: break
    for each neighbor v of u (via SoAGraph CSR):
      if visited(v): skip
      d = signDist(query_bq, getNodeSign(v))
      if d ≤ gamma_enq × d_k: push(v, d)
  return top-k from pool
```

### SQ4U — Meta-less Global-Scale 4-Bit Scalar Quantization

ArcFlare implements **SQ4U** (`include/arcflare/Sq4u.hpp`): global-scale unsigned 4-bit scalar quantization without per-vector scale/offset metadata:

```
Encoding (sq4u::encode_all):
  Compute global per-dim lower bound lo[d] and shared step
  q[d] = clamp(round((x[d] − lo[d]) / step), 0, 15) ∈ [0, 15]
  Pack nibble pairs into 16B-aligned strides (stride = 16 | 32 | 64 | 128 B)
```

Distance evaluation uses 4-way interleaved SIMD kernels (`sq4u::detail::S4x_kernel_impl`) accelerated via `_mm512_dpbusd_epi32` (AVX-512VNNI), `_mm512_maddubs_epi16` (AVX-512BW), or `_mm256_maddubs_epi16` (AVX2), with query permutation (`permute_query`) and optional colocation along graph adjacency (`--sq4u=1` / `beam_mode="sq4u"`).

### KMeansCentering — 2-Level Cluster Probe

Coarse quantizer used for warm-start seeding and ADC residual estimation:

```
nearest_2level(query, n_probe):
  level-1: find nearest centroid c* among k_clusters
  level-2: find nearest centroid among {c*, cluster_neighbors_[c*]}
  return top-n_probe centroids by IP/L2
```

`cluster_neighbors_` is precomputed by `buildCoarseQuantizer()` so level-2 lookup
is a single linear scan over a small neighbor list.

### reorderForLocality

Permutes node IDs so that beam-walk neighbors are adjacent in memory, maximizing
L1/L2 cache hit rate for fp16 vector loads:

| Mode | Strategy | Best for |
|------|----------|----------|
| `BFS` | Breadth-first from entry points | General-purpose |
| `RCM` | Reverse Cuthill-McKee (degree-ascending BFS, reversed) | Sparse band structure |
| `GORDER` | Greedy window co-occurrence (Coleman NeurIPS 2022) | Maximizing L1/L2 hits |

All auxiliary arrays (`rpq_blocks_`, `raw_flat_`, `cluster_members_`,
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
| HDF5 | any | Optional; needed for `arcflare` CLI, `build_index`, `bench_set_index`, `test_recall_annb` |

**CPU requirements**: x86-64 with AVX2. AVX-512F + VNNI are auto-detected at compile
time and used when available. The library falls back to AVX2 or scalar paths.

### Build from Source

```bash
git clone https://github.com/vdaas/ArcFlare.git
cd ArcFlare

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

Compiled artifacts:
- `build/libarcflare.a` — static library
- `build/cmd/arcflare` — CLI binary (if HDF5 found)
- `build/tests/test_*` — unit tests
- `build/tests/build_index`, `build/tests/bench_set_index` — HDF5 tools (if HDF5 found)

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
- `$PREFIX/include/arcflare/*.hpp` (C++-only headers)
- `$PREFIX/include/arcflare/unordered_dense.h` (third-party, kept as `.h`)
  (The C API header `$PREFIX/include/arcflare_c.h` and `libarcflare_c.a` are installed when building `sdks/c`.)

### CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `ARCFLARE_BUILD_TESTS` | `ON` | Build test and tool executables |
| `ARCFLARE_BUILD_CLI` | `ON` | Build `arcflare` CLI binary (requires HDF5) |
| `ARCFLARE_MARCH` | *(empty)* | Override `-march` flag (default: `native`) |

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

### 1 — Python SDK

The Python SDK is the primary interface for benchmarking and experimentation.

```python
import arcflare_ext
import numpy as np

# ── Build index ────────────────────────────────────────────────
idx = arcflare_ext.ArcFlare(
    dim=960, alpha=1.5, max_edges=128, angular=False,
    k_clusters=256, n_entry_points=32, n_cluster_seeds=128,
)

X_train = np.load("train.npy").astype(np.float32)  # [N, D]
idx.build(X_train, n_threads=0, batch_size=50000)

# Rebuild graph using brute-force exact neighbors for best quality
idx.rebuild_brute_force(k_neighbors=128, n_threads=0,
                        new_alpha=1.5, new_max_edges=128)

# Build multi-tier structures (SRHT, KMeans, RoutingPQ)
idx.build_multi_tier(n_threads=0)

# Reorder for cache locality, rebuild RoutingPQ with M=128 subspaces
idx.reorder_locality('gorder')
idx.rebuild_routing_pq(128)
idx.save('/path/to/index')

# ── Load and search ────────────────────────────────────────────
idx = arcflare_ext.ArcFlare(
    dim=960, alpha=1.5, max_edges=128, angular=False,
    k_clusters=256, n_entry_points=32, n_cluster_seeds=128,
)
idx.load('/path/to/index')

query = np.random.rand(960).astype(np.float32)
results = idx.search(query, k=10,
    n_probe=24, ef=60, n_cluster_seeds=128,
    presort_seed_mult=24, term_eps=0.3)
# results: int64[10] — neighbor IDs

# ── Batch search ───────────────────────────────────────────────
X_test = np.load("test.npy").astype(np.float32)   # [Q, D]
results = idx.search_batch(X_test, k=10, n_threads=80,
    n_probe=24, ef=60, n_cluster_seeds=128,
    presort_seed_mult=24, term_eps=0.3)
# results: int64[Q, 10]
```

### 2 — C++ Basic Insert and Search

```cpp
#include "arcflare/Index.hpp"
using namespace ArcFlare;

// ── Configure ──────────────────────────────────────────────────
ArcFlareIndex::Property prop;
prop.dimension      = 128;
prop.metric         = MetricType::L2;
prop.max_edges      = 64;
prop.n_entry_points = 8;
prop.alpha          = 1.2f;

// ── Build quantizer ────────────────────────────────────────────
SignQuantizer bq;
bq.init(prop.dimension);
bq.setRandomRotation(/*seed=*/42);
bq.calibrateTau(ptrs, /*n_sample_pairs=*/10000, prop.metric);

// ── Construct index ────────────────────────────────────────────
auto graph = std::make_unique<SoAGraph>(prop.dimension / 64);
ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});

for (const auto& vec : dataset)
    idx.insert(vec);

// ── Basic search (sign-distance, no multi-tier) ────────────────
auto results = idx.search(query, /*k=*/10);
```

### 3 — Full Multi-Tier ADC Pipeline

```cpp
// After inserting all vectors, build the multi-tier ADC structures:
idx.buildMultiTier();
idx.reorderForLocality(ArcFlareIndex::ReorderMode::GORDER);

// Persist the index to disk
idx.save("my_index/aqindex");
idx.saveMultiTier("my_index");
```

```cpp
// Load later
ArcFlareIndex idx = ArcFlareIndex::load("my_index/aqindex");
idx.loadMultiTier("my_index");

// search with explicit per-call parameters
SearchParameters params;
params.k                 = 10;
params.n_probe           = 24;
params.ef                = 60;
params.n_cluster_seeds   = 128;
params.presort_seed_mult = 24;

ArcFlare::SearchContext ctx;
auto results = idx.search(query, params, ctx);
```

### 4 — Batch Search (Parallel via OpenMP)

```cpp
prop.n_search_threads = 16;   // 0 = omp_get_max_threads() at call time

std::vector<std::vector<float>> queries = /* ... */;
auto batch = idx.searchBatch(queries, params, /*n_threads=*/0);
// batch[i] = top-k results for queries[i]
```

### 5 — Zero-Allocation Steady-State Search

For latency-sensitive tight loops (e.g. serving via CGO), use the injected
`SearchParameters` + `SearchContext` API:

```cpp
// One context per thread — never share across threads
SearchContext ctx;

SearchParameters params;
params.k                 = 10;
params.n_probe           = 24;
params.ef                = 60;
params.n_cluster_seeds   = 128;
params.presort_seed_mult = 24;

for (const auto& q : queries) {
    auto results = idx.search(q, params, ctx);
}
```

### 6 — Graph Quality Improvement

For best recall, rebuild the graph using brute-force exact neighbors:

```cpp
// After buildMultiTier() — uses exact L2 neighbors as ground truth
idx.rebuildGraphBruteForce(
    /*k_neighbors=*/   64,
    /*n_threads=*/     16,
    /*new_alpha=*/     1.2f,
    /*new_max_edges=*/ 64
);

// Alternative: re-edge using the ADC search path itself
idx.rebuildGraphSelf(
    /*k_search=*/  40,
    /*gamma=*/     0.30f,
    /*n_threads=*/ 16,
    /*new_alpha=*/ 1.2f,
    /*new_max_edges=*/ 64
);
```

---

## Configuration Reference

### Property Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `dimension` | int | 128 | Input vector dimension (positive integer; rounded up internally where needed). |
| `metric` | MetricType | L2 | `L2` (SIFT, GIST), `Angular`/`Cosine` (GloVe, NYTimes), `InnerProduct` |
| `alpha` | float | 1.2 | α-RNG strictness. Higher = sparser graph, higher QPS, lower recall. |
| `kappa` | float | 1.0 | Tau-scaling coefficient. 0 = standard Vamana (no noise adaptation). |
| `gamma_enq` | float | 0.15 | Construction beam enqueue threshold (insert path only). |
| `gamma_term` | float | 0.35 | Construction beam termination threshold (insert path only). |
| `k_prime_factor` | float | 2.0 | Internal search width multiplier for legacy sign-distance path. |
| `n_entry_points` | int | 8 | Beam starting points, selected via k-means++ seeding. |
| `max_edges` | int | 64 | Maximum out-degree per node after α-RNG pruning. |
| `n_search_threads` | int | 0 | OpenMP threads for `searchBatch()`. 0 = `omp_get_max_threads()`. |
| `k_clusters` | int | 0 | KMeans clusters. 0 = auto-selected heuristic. |
| `n_cluster_seeds` | int | 32 | Default seeds scored per probed cluster. Overridden by `SearchParameters`. |

### SearchParameters — Per-Query Tuning Knobs

All fields in `SearchParameters` can be set per-call. Recommended to sweep only
`n_probe` and `ef`; other fields have well-calibrated defaults.

| Field | Default | Description |
|-------|---------|-------------|
| `k` | 10 | Number of nearest neighbors to return. |
| `ef` | 0 | Beam frontier capacity (0 = auto). Primary QPS/recall tradeoff. |
| `max_visits` | 0 | Hard cap on node expansions. 0 = unlimited. |
| `rerank_factor` | 0 | Fetch `factor×k` candidates, return top-k by exact distance. 0 = disabled. |
| `rerank_n` | 0 | Explicit candidate count for exact reranking (overrides `rerank_factor`). |
| `n_cluster_probe` | 4 | Number of KMeans clusters to probe for beam seeding. |
| `n_probe` | 0 | Total centroid clusters to probe (`0` uses `n_cluster_probe`; `< 0` uses `graph_entry`). |
| `seeds` | 0 | Total initial seed nodes for beam start. 0 = auto. |
| `n_cluster_seeds` | 0 | Clusters/seeds budget. 0 = use Property default. |
| `term_eps` | -1.0 | Early exit tolerance for beam distance. -1 = disabled. |
| `cap_cluster_members` | 0 | Max members scored per probed cluster. 0 = all. |
| `adaptive_probe_ratio` | 0.0 | Trim probed clusters whose centroid distance exceeds `(1 + ratio) × d_0`. |
| `presort_seed_mult` | 0 | RPQ-rank seeds, keep top `ef × psm` before exact rescore. 0 = disabled. |
| `beam_mode` | `"auto"` | Beam engine: `"auto"`, `"fp16"`, or `"sq4u"`. See below. |
| `scan_reorder` | -1 | `> 0` enables ScanTier LUT16 partition scan with candidate cap `scan_reorder`. |
| `hnsw_seed` | `false` | Seed beam from upper-layer HNSW hierarchy instead of centroid probe. |
| `pf2hop` | `false` | Hop-end prefetch when `hnsw_seed` is active. |
| `sq4u` | `false` | Use SQ4U 4-bit quantized ranking in beam and upper layers. |
| `perdim_sq8` | `false` | Use per-dimension SQ8 VNNI beam on angular FP16 indices. |

### Beam & Engine Selection

ArcFlare provides unified search paths tuned by workload:

- **BeamMode (`auto` / `fp16` / `sq4u`)**: `"auto"` selects `SQ4U` when an `mt_sq4u.bin` sidecar is active and not forced to `"fp16"`, otherwise uses `fp16` (or `perdim_sq8` when `perdim_sq8=True` on angular FP16 indices).
- **ScanTier (`scan_reorder > 0`)**: partition-major FastScan LUT16 scan without graph traversal (with optional `residual` RoutingPQ centroid bias).
- **SetIndex**: standalone sparse Jaccard ANN index (`include/arcflare/SetIndex.hpp`, Python `arcflare_ext.SetIndex`).

### Tuning Guide

**Sweep `n_probe × ef` (or `scan_reorder` in ScanTier) first.** All other parameters have well-calibrated defaults.

**Memory footprint (fp16 beam):**

```
raw_flat_       = N × D × 2 bytes (fp16)     exact rerank / fp16 beam
SoAGraph        = N × (2 × words + CSR)      words = ceil(D / 64)
rpq_blocks_     = N × max_edges × M/2 bytes  RoutingPQ neighbor codes
sq4u_rec_       = N × stride bytes           optional, when buildSQ4U() is used
```

**Angular datasets (GloVe, NYTimes, Last.fm):**

```
metric = MetricType::Angular    — enables cosine normalization and angular RoutingPQ
angular = True                  — in Python SDK constructor
```

---

## CLI Reference

The `arcflare` binary exposes a single entry-point with subcommands:

```
arcflare <subcommand> [options]
```

### Subcommands

| Subcommand     | Description |
|----------------|-------------|
| `insert`       | Insert one vector from HDF5 train set |
| `batch-insert` | Bulk-insert all train vectors from HDF5 |
| `search`       | k-NN search for one query vector from HDF5 |
| `update`       | Replace a vector by ID with an HDF5 row |
| `remove`       | Mark a vector as tombstone by ID |
| `build`        | Build multi-tier ADC + optional graph reorder |
| `save`         | Export index files to another directory |
| `load`         | Verify and inspect a saved index |
| `get-object`   | Retrieve a stored vector by ID |
| `info`         | Display index metadata and file sizes |
| `config`       | Show index parameters |
| `bench`        | Run ANN-Benchmarks recall/QPS evaluation |
| `sq4u-build`   | Add the optional SQ4U sidecar (`mt_sq4u.bin`) |

### `arcflare bench`

```
arcflare bench <idx_dir> <hdf5_path>
  [k=10] [n_probe=16] [ef=60] [n_cluster_seeds=128]
  [presort_seed_mult=0] [n_threads=4] [beam_mode=auto]
  [adaptive_probe_ratio=0.0] [scan_reorder=-1]
  [--sq4u=1] [--hnsw-seed=1] [--pf2hop=1] [--perdim-sq8=1] [--contend=N]
```

Evaluates recall and QPS against HDF5 ground-truth neighbors/distances.

### `arcflare build`

```
arcflare build <idx_dir>
  [k_clusters=256] [alpha=1.2] [reorder=gorder] [n_threads=0]

  reorder: gorder | bfs | rcm | none
```

Loads a previously saved graph from `<idx_dir>/aqindex`, builds multi-tier ADC,
optionally reorders for cache locality, and saves back.

### `arcflare search`

```
arcflare search <idx_dir> <hdf5> <row>
  [k=10] [n_probe=16] [ef=60] [beam_mode=auto]

  beam_mode: auto | fp16 | sq4u
```

Outputs `id,dist` pairs to stdout (one per line, ascending distance).

### `arcflare insert` / `arcflare batch-insert`

```
arcflare insert       <idx_dir> <hdf5> <row>
arcflare batch-insert <idx_dir> <hdf5> [max_edges=64] [metric=l2] [n_threads=0] [batch_size=50000]
```

---

## License

See [LICENSE](LICENSE).
