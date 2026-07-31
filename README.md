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
│   ├── Index.hpp           ← public API (ArcFlareIndex, Property, SearchParameters)
│   ├── SoAGraph.hpp        ← graph storage: sign bits + CSR + VectorRecord + RoutingPQ codes
│   ├── SignQuantizer.hpp   ← rotation + 2-plane sign/magnitude encoding
│   ├── SRHT.hpp            ← Structured Random Hadamard Transform
│   ├── SignDistance.hpp    ← signDist() popcount formula, 3-tier SIMD
│   ├── AsymDist.hpp        ← tier-1 ADC (int8 × sign bits), SQ4/SQ8/SQ2 beams, VNNI kernels
│   ├── AsymDistTable.hpp   ← ADC state, tier-2 LUT build, residual quantization
│   ├── RoutingPQ.hpp       ← K=16 4-bit PQ, gpq4_build_lut, vpshufb batch scoring, AVX-512BW 4-block
│   ├── BeamSearcher.hpp    ← sign-distance beam for graph construction
│   ├── AlphaRNGPruner.hpp  ← α-RNG edge pruning, noise-adaptive kappa
│   ├── SearchContext.hpp   ← per-thread scratch (BeamPool, visited, ADC, LUT buffers)
│   │                          + SearchParameters (all per-query tuning knobs)
│   ├── KMeansCentering.hpp ← coarse quantizer, 2-level nearest centroid
│   ├── PCAProjector.hpp    ← optional dimension reduction before SRHT
│   ├── VectorRecord.hpp    ← per-node quantized payload (tier1+tier2+norm+centroid_id)
│   ├── SIMDUtils.hpp       ← l2_sq(), l2_sq_f32_fp16(), fp16/bf16 utilities
│   ├── MetricType.hpp      ← L2 / Angular / Cosine / InnerProduct enum
│   └── unordered_dense.h  ← third-party (ankerl v4.4.0, kept as .h)
├── src/
│   └── Index.cpp          ← index construction, search, persist, reorder
├── cmd/
│   ├── main.cpp           ← arcflare CLI entry point (12 subcommands)
│   ├── sub_build.hpp      ← build: loadMultiTier + reorder + save
│   ├── sub_bench.hpp      ← bench: HDF5 batch recall/QPS benchmark
│   ├── sub_insert.hpp     ← insert: single-vector insert
│   ├── sub_batch_insert.hpp ← batch-insert: bulk vector insert from HDF5
│   ├── sub_search.hpp     ← search: single-query search from HDF5
│   └── common.hpp         ← shared load_index, now_sec/now_us helpers
└── sdks/
    ├── c/         ← C API (extern "C"), arcflare_c.h kept as .h
    ├── go/        ← CGO wrapper
    ├── python/    ← pybind11 extension
    └── rust/      ← bindgen wrapper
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
         tier1 ← sign bits after SRHT rotation (128-dim)
         tier2 ← PQ nibble codes (4-bit per subspace)
         norm  ← ||x_rot − centroid||₂ → float16
         cid   ← nearest KMeans centroid
         SQ8   ← sq8_encode_sym (int8, optional via AF_SQ8)
         SQ4_asym ← sq4_encode_asym: min-max range quantization → unsigned nibbles [0,15]
                    (AF_SQ4=ON; stored as sq4_meta_.min + sq4_meta_.max = range)
         SoAGraph::buildRoutingPQ: neighbor code blocks for vpshufb
```

### Search Pipeline (fp16 Beam — primary path)

The fp16 beam evaluates each neighbor's **exact** fp16 squared-L2 distance at every
hop, replacing PQ approximation with a sub-microsecond vectorized fp16 load. The
RoutingPQ pipeline (below) accelerates seeding and provides a cheap pre-filter
(RPQGM) to skip unlikely neighbors before the fp16 load.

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
        fp16 exact L2² rescore                         [exact seed ranking]
      enqueue top seeds into fp16 beam frontier (ef capacity)
    │
    ▼ fp16 Beam Loop
      ┌────────────────────────────────────────────────────────────────┐
      │ pop best node p from frontier heap                             │
      │ term_eps_fp16: if fp16(p) > (1+eps)×d_k  → skip expansion    │
      │ CRINN: if no d_k improvement for crinn_limit pops  → break    │
      │ for each neighbor v of p (via SoAGraph CSR):                  │
      │   if visited(v): skip                                         │
      │   RPQGM gate: RPQ_est(v) > (1+γ+margin)×d_k → skip fp16     │
      │   l2_sq_f32_fp16(query, raw_flat_[v])  [AVX-512 4×fp16]      │
      │   if dist < d_k or heap not full: push(v, dist)              │
      └────────────────────────────────────────────────────────────────┘
    │
    ▼ id_to_external_ remap (if reorderForLocality was applied)
    │
    ▼ []SearchResult{id, distance}   sorted ascending by exact L2
```

**Three acceleration layers in the beam loop:**
- **PSM** (`presort_seed_mult`): RPQ-ranked seed cap before fp16 rescore — reduces
  seeding bandwidth +17–31% QPS.
- **CRINN** (`crinn_no_improve_limit`): stops the beam after N consecutive pops with
  no d_k improvement — cuts tail iterations +3–23% QPS.
- **RPQGM** (`beam_rpq_gate_margin`): skips fp16 load for neighbors whose RPQ
  estimate exceeds `(1 + γ + margin) × d_k` — +4–8% QPS at ~0.7% recall cost.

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

**Roles in fp16 beam search:**
1. **Seeding**: score cluster members to select initial beam seeds.
2. **RPQGM gate**: per-neighbor pre-filter in the beam loop — skip fp16 if RPQ
   estimate exceeds `(1 + γ + margin) × d_k`.

**LUT mode** (`AF_DIST_LUT=ON`, default): `LUT[s][c] = ||q_sub − centroid_{s,c}||²`.
Beam kernel accumulates L2 directly — eliminates the per-neighbor norm gather,
reducing L3 cache pressure.

### fp16 Beam — Exact-Distance Neighborhood Traversal

The primary search path (enabled by `AF_FP16_BEAM=ON` at build time). Each neighbor
is scored with true fp16 squared-L2 distance via `l2_sq_f32_fp16`, a 4-lane
AVX-512F kernel that loads 4 fp16 neighbor vectors per instruction.

**CRINN convergence detection** (`crinn_no_improve_limit`):

```
NO_IMPROVE_LIMIT = max(1, ef × 2/3)   when crinn_no_improve_limit = 0 (auto)
                 = crinn_no_improve_limit  otherwise

no_improve_cnt++  when d_k does not improve after a pop
break             when no_improve_cnt >= NO_IMPROVE_LIMIT
```

Based on CRINN (arXiv:2508.02091). Auto formula `ef × 2/3` is empirically near-optimal
across ef=[40, 200] on GIST-960 and SIFT-1M.

**RPQGM gate dynamics**: the gate threshold `d_k × (1 + γ + margin)` is tightened
after each 8-neighbor batch flush as d_k improves, so early beam pops see a
conservative gate while late pops see an aggressive one.

### SoAGraph — Structure-of-Arrays Graph Storage

```
sign_mag_data_  [N × 2 × words_]     uint64  sign/mag bit planes, contiguous
neighbors_csr_  [total_edges]         uint32  CSR neighbor IDs
offsets_csr_    [N+1]                 uint64  CSR row offsets
vrec_flat_      [N × vrec_stride_]    uint8   VectorRecord (tier1+tier2+norm+cid)
raw_flat_       [N × D]               fp16    raw fp16 vectors for exact rerank
rpq_blocks_     [variable]            uint8   RoutingPQ neighbor-code blocks
rpq_offsets_    [N]                   uint32  per-node offset into rpq_blocks_
```

**rpq_blocks_ layout** (per node, ROUTING_PQ_BLOCK = 16):
```
Block 0: codes for neighbors [0..15], packed transposed by subspace for vpshufb.
Block 1: codes for neighbors [16..31], ...
```

Transposed subspace packing means the AVX2 vpshufb kernel sees all 16 neighbors
for subspace `s` in a single 16-byte load, maximizing vectorization depth.

### VectorRecord (D=128)

| Field | Bytes | Content |
|-------|-------|---------|
| `tier1[16]` | 16 | 128 sign bits after SRHT rotation |
| `tier2[16]` | 16 | 32 × 4-bit PQ nibble codes |
| `norm_fp16` | 2 | `||x_rot − centroid||₂` as IEEE fp16 |
| `centroid_id` | 4 | KMeans cluster assignment |

Variable-dimension indices use `VectorRecordView` / `VectorRecordConstView` with
a runtime `vrec_stride = D_eff/4 + 6`.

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

### Asymmetric SQ4 — Unsigned Nibble Quantization

ArcFlare uses **asymmetric** scalar quantization for SQ4 codes rather than the conventional
symmetric scheme (range [−7, 7]).

```
Encoding (sq4_encode_asym):
  min_v = min(x[0..D))
  range = max(x[0..D)) − min_v
  for each dimension d:
    nibble = round((x[d] − min_v) / range × 15)  ∈ [0, 15]
  pack two nibbles per byte → D/2 bytes total
  store min_v, inv_scale = 15 / range alongside the code
```

**Why asymmetric?** Symmetric quantization wastes half the range for vectors whose
distribution is skewed or all-positive (e.g. inner-product embeddings). Unsigned nibbles
[0, 15] give ~1 bit extra effective precision for the same storage.

**Distance computation:**

The dot-product between an asymmetric SQ4 code and a float32 query is computed via
a three-stage SIMD pipeline:

```
dot_q_sq4_asym_32x (AVX-512VNNI, best path):
  1. Expand: _af_sq4_nib512 unpacks 32 SQ4 bytes → 64 uint8 nibbles in a ZMM
  2. Quantize query slice → int8 with known scale
  3. Accumulate: _mm512_dpbusd_epi32  (vpdpbusd, unsigned×signed int8 dot)
  dequantize: (acc × inv_scale_q × inv_scale_code) + bias_correction
```

SIMD dispatch:
1. `__AVX512VNNI__` → `dot_q_sq4_asym_32x` (32 bytes / 64 nibbles per call)
2. `__AVX512F__`    → `dot_q_sq4_asym_16x`
3. `__AVX2__`       → `dot_q_sq4_asym_8x`
4. scalar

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

# Recommended: fp16 beam (primary high-recall path)
cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DAF_FP16_BEAM=ON \
      -DAF_SQ8=ON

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
      -DAF_FP16_BEAM=ON \
      -DCMAKE_INSTALL_PREFIX=/usr/local

cmake --build build --parallel
cmake --install build
```

Installs:
- `$PREFIX/lib/libarcflare.a`
- `$PREFIX/include/arcflare/*.hpp` (C++-only headers)
- `$PREFIX/include/arcflare/unordered_dense.h` (third-party, kept as `.h`)
- `$PREFIX/include/arcflare_c.h` (C API; `sdks/c/include/arcflare_c.h`, kept as `.h`)

### CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `ARCFLARE_BUILD_TESTS` | `ON` | Build test and bench executables |
| `ARCFLARE_MARCH` | *(empty)* | Override `-march` flag (default: `native`) |
| `AF_PROFILE` | `OFF` | Enable per-region diagnostic timers in `search()` |
| `AF_FP16_BEAM` | `ON` | fp16 exact-L2 beam search |
| `AF_SQ8` | `OFF` | SQ8 int8 symmetric encoding; enables SQ8 beam path and SQ8-accelerated seeding |
| `AF_BATCH_ROUTING` | `ON` | K=16 vpshufb batch RoutingPQ scoring (disable only for debugging) |
| `AF_DIST_LUT` | `ON` | Accumulate L2² directly in RoutingPQ LUT (no per-neighbor norm read) |
| `AF_SOAR` | `OFF` | SOAR spilled orthogonality-amplified residual multi-assignment seeding |
| `AF_BAPQ` | `OFF` | Variance-sorted RoutingPQ subspace assignment |
| `AF_SAQ` | `OFF` | Per-subspace PCA/OPQ rotation for RoutingPQ |

Example: target AVX2 without AVX-512 (reproducible CI builds):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DAF_FP16_BEAM=ON -DAF_SQ8=ON \
      -DARCFLARE_MARCH=x86-64-v3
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

# Build multi-tier structures (RoutingPQ, SQ8, KMeans)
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
    presort_seed_mult=24, crinn_no_improve_limit=0,
    beam_rpq_gate_margin=0.3, term_eps_fp16=0.3)
# results: int32[10] — neighbor IDs

# ── Batch search ───────────────────────────────────────────────
X_test = np.load("test.npy").astype(np.float32)   # [Q, D]
results = idx.search_batch(X_test, k=10, n_threads=80,
    n_probe=24, ef=60, n_cluster_seeds=128,
    presort_seed_mult=24, crinn_no_improve_limit=0,
    beam_rpq_gate_margin=0.3, term_eps_fp16=0.3)
# results: int32[Q, 10]
```

### 2 — C++ Basic Insert and Search

```cpp
#include "arcflare/ArcFlare.hpp"  // umbrella header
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

// fp16 beam search with explicit per-call parameters
SearchParameters params;
params.k                      = 10;
params.n_probe                = 24;
params.ef                     = 60;
params.n_cluster_seeds        = 128;
params.presort_seed_mult      = 24;
params.crinn_no_improve_limit = 0;     // auto = ef*2/3
params.beam_rpq_gate_margin   = 0.3f;
params.term_eps_fp16          = 0.3f;

auto results = idx.search(query, params, ctx);
```

### 4 — Batch Search (Parallel via OpenMP)

```cpp
prop.n_search_threads = 16;   // 0 = omp_get_max_threads() at call time

std::vector<std::vector<float>> queries = /* ... */;
auto batch = idx.searchBatch(queries, /*k=*/10);
// batch[i] = top-k results for queries[i]
```

### 5 — Zero-Allocation Steady-State Search

For latency-sensitive tight loops (e.g. serving via CGO), use the injected
`SearchParameters` + `SearchContext` API:

```cpp
// One context per thread — never share across threads
SearchContext ctx;

SearchParameters params;
params.k                      = 10;
params.n_probe                = 24;
params.ef                     = 60;
params.n_cluster_seeds        = 128;
params.presort_seed_mult      = 24;
params.crinn_no_improve_limit = 0;
params.beam_rpq_gate_margin   = 0.3f;
params.term_eps_fp16          = 0.3f;

for (const auto& q : queries) {
    auto results = idx.search(q, params, ctx);
}
```

### 6 — Graph Quality Improvement

For best recall, rebuild the graph using brute-force exact neighbors:

```cpp
// After buildMultiTier() — uses exact L2 neighbors as ground truth
idx.rebuildBruteForce(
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
| `dimension` | int | 128 | Input vector dimension. Must be a multiple of 64. |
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
| `n_probe` | 4 | Number of KMeans clusters to probe. Primary recall knob: higher = better recall, lower QPS. |
| `ef` | 0 | fp16 beam frontier capacity (0 = use internal heuristic). Primary QPS/recall tradeoff. |
| `n_cluster_seeds` | 0 | Seeds scored per probed cluster. 0 = use Property value (typically 128). |
| `presort_seed_mult` | 0 | RPQ-rank seeds, keep top `ef × psm` before fp16 rescore. 0 = disabled. Typical: 24. |
| `crinn_no_improve_limit` | -1 | CRINN convergence limit. -1 = auto (`ef × 2/3`). >0 = explicit limit. |
| `beam_rpq_gate_margin` | -1.0 | RPQGM skip gate. -1 = disabled. Typical: 0.3 (ef<80) / 0.2 (ef≥80). |
| `term_eps_fp16` | -1.0 | Skip beam expansion if fp16 dist > `(1+eps)×d_k`. -1 = disabled. Typical: 0.3 (ef<80). |
| `max_visits` | 0 | Hard cap on node expansions. 0 = unlimited. |
| `rerank_factor` | 0 | Fetch `factor×k` candidates, return top-k by exact fp16. 0 = disabled. |
| `pool_extra` | 0 | Extra frontier capacity beyond ef for recovering missed candidates. |
| `beam_mode` | `"auto"` | Beam quantization mode: `"auto"` / `"fp16"` / `"sq8"` / `"sq4"` / `"sq2"`. See below. |

### Beam Mode Selection

ArcFlare supports four beam quantization modes. **Auto** (default) selects the best available
mode based on what is encoded in the index at `buildMultiTier()` time.

| Mode | `beam_mode` | bytes/dim | Metric | Requires | Notes |
|------|-------------|-----------|--------|----------|-------|
| fp16 exact-L2 | `"auto"` / `"fp16"` | 2.0 | L2 + Angular | `AF_FP16_BEAM=ON` (default) | Highest accuracy; optimal up to ~1M vectors at D≤960 |
| SQ8 asymmetric | `"sq8"` | 1.0 | L2 + Angular | `AF_SQ8=ON` at index build | 2× less DRAM vs fp16; needs larger `ef` to match recall |
| SQ4 4-bit | `"sq4"` | 0.5 | L2 + Angular | `AF_SQ4=ON` at index build | 4× less DRAM; useful when bandwidth is the bottleneck |
| SQ2 2-bit | `"sq2"` | 0.25 | L2 + Angular | `AF_SQ2=ON` + `routing_pq_m ≥ 32` | 8× less DRAM; requires high-dim datasets (e.g. GIST-960 M=128) |

**Auto priority:** fp16 > sq8 > sq4 > sq2 (first available wins).
Explicit modes override this — `"sq4"` forces SQ4 even when fp16 data is present.

**When to switch away from fp16:**

```
N ≤ 1M, D ≤ 960   → "auto" (fp16)         best QPS@recall on all tested ANN-benchmark datasets
N > 5M or D > 1000 → benchmark SQ8 first   ~2× less DRAM may improve cache hit rate
tight memory budget → "sq4" or "sq2"        further bandwidth reduction at some recall cost
```

**Build flags that enable each mode** (compile-time; controls what gets encoded into the index):

```cmake
# Default: only fp16 is available
cmake -DCMAKE_BUILD_TYPE=Release ..

# Build with all beam modes encoded (larger index files)
cmake -DAF_SQ8=ON -DAF_SQ4=ON -DAF_SQ2=ON ..
```

**Python example:**

```python
# Use SQ4 beam for a bandwidth-constrained deployment
ids = index.search(query, k=10, beam_mode="sq4")

# Auto: picks fp16 if available, otherwise best encoded alternative
ids = index.search(query, k=10)  # beam_mode="auto" is the default
```

### Compact Python API Format

When using the ann-benchmarks harness or Python SDK directly, the 7-parameter
compact format covers the full Pareto frontier:

```
[np, ef, ncs=128, psm=24, crinn=0, rpqgm=auto, eps=auto]
```

Auto defaults (applied when param is omitted):
- `rpqgm`: 0.3 when ef < 80, else 0.2
- `eps`: 0.3 when ef < 80 (lossless), else -1.0 (off)
- `crinn=0`: C++ auto formula `ef × 2/3`

### Tuning Guide

**Sweep `n_probe × ef` first.** All other parameters have well-calibrated defaults.

Measured Pareto points on GIST-960 (M=128 rebuild, RoutingPQ M=128, 11-rep trimmed
mean, n_threads=8):

| n_probe | ef  | recall | QPS   | Notes |
|---------|-----|--------|-------|-------|
| 16      | 60  | 0.923  | 1663  | lowest recall point |
| 20      | 60  | 0.940  | 1906  | fastest ~0.94 (ncs=96) |
| 24      | 60  | 0.952  | 1621  | **best ef=60 ★** |
| 32      | 80  | 0.965  | 1308  | **best ef=80 ★** |
| 32      | 80  | 0.976  | 858   | rpqgm off, high recall |
| 48      | 128 | 0.990  | 820   | **best recall ≥ 0.99 ★** (crinn=80, rpqgm off) |
| 48      | 128 | 0.981  | 861   | best QPS for ef=128 |

**Fine-tuning parameters (after fixing n_probe and ef):**

```
presort_seed_mult=24   (+17–31% QPS, lossless recall)
crinn=auto             CRINN formula ef×2/3, handles convergence
rpqgm:
  ef < 80 → 0.3        (+5% QPS, ~0.65% recall cost)
  ef ≥ 80 → 0.2        (+6% QPS, ~0.96% recall cost)
  off     → -1.0       baseline, highest recall
term_eps_fp16:
  ef < 80 → 0.3        (+4% QPS, lossless on ef=60)
  ef ≥ 80 → off (-1.0) no benefit at larger ef
```

**Memory footprint (fp16 beam):**

```
raw_flat_       = N × D × 2 bytes (fp16)     dominant for high D
SoAGraph        = N × (2 × words + CSR)      words = D/64
rpq_blocks_     = N × max_edges × M/2 bytes  RoutingPQ neighbor codes
VectorRecord    = N × (D_eff/4 + 6) bytes
SQ8 codes       = N × D_eff bytes            optional, AF_SQ8=ON
```

**Angular datasets (GloVe, NYTimes):**

```
metric = MetricType::Angular    — enables cosine seeding and L2-normalized inserts
seeds_per_cluster = 64–128     — cap per-cluster seeding to bound QPS variance
angular = True                  — in Python SDK constructor
```

---

## CLI Reference

The `arcflare` binary exposes a single entry-point with subcommands:

```
arcflare <subcommand> [options]
```

### Subcommands

| Subcommand     | Status      | Description |
|----------------|-------------|-------------|
| `insert`       | implemented | Insert one vector from HDF5 train set |
| `batch-insert` | implemented | Bulk-insert all train vectors from HDF5 |
| `search`       | implemented | k-NN search for one query vector from HDF5 |
| `build`        | implemented | Build multi-tier ADC + optional graph reorder |
| `bench`        | implemented | Full insert→build→recall benchmark loop |
| `update`       | stub        | Update an existing vector by ID |
| `remove`       | stub        | Remove a vector by ID |
| `save`         | stub        | Save index to disk |
| `load`         | stub        | Load index from disk |
| `get-object`   | stub        | Retrieve a stored vector by ID |
| `info`         | stub        | Print index statistics |
| `config`       | stub        | Show/set runtime configuration |

### `arcflare bench`

```
arcflare bench <hdf5> <out_dir>
  [k_clusters=256] [alpha=1.2] [n_probe=24] [ef=60]
  [n_threads=0] [k=10] [top_n=100] [beam_mode=auto]
  [n_sample=1000] [reorder=gorder]
```

Runs the full pipeline: batch-insert → buildMultiTier → reorderForLocality → recall@k
on `test` vectors. Writes results to `<out_dir>/bench_results.tsv`.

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

  beam_mode: auto | fp16 | sq4 | sq8 | sq2
```

Outputs `id,dist` pairs to stdout (one per line, ascending distance).

### `arcflare insert` / `arcflare batch-insert`

```
arcflare insert      <idx_dir> <hdf5> <row>    [alpha=1.2] [n_threads=1]
arcflare batch-insert <idx_dir> <hdf5>          [alpha=1.2] [n_threads=0]
```

---

## License

See [LICENSE](LICENSE).
