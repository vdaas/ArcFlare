<!-- doctest: template cpp tests/doctest/standalone.cpp.in -->

# Filtered ANN Search

ArcFlare provides **Selectivity-Adaptive Filtered ANN Search** across all dense metrics (`L2`, `Cosine`, `InnerProduct`), `Hamming` binary indexes, and all quantization backends (`SQ4U`, `PerDimSQ8`, `RaBitQFS`, `FP16`) while preserving **0.0% performance regression** and **0 B heap overhead** on unfiltered queries.

## Unified Ergonomics

Filtered search uses the **same `search` / `searchInto` / `searchBatch` methods** as unfiltered search—simply pass a `FilterView` or `Filter` AST in C++, or `filter=` (`arcflare.Filter`), `bitset=`, `mask=`, or `ids=` in Python (`search_filtered*` aliases remain available for compatibility).

## Architecture & Zero-Regression Guarantees

1. **Cold-Split Translation Units**:
   - Filtered scan (`src/FilteredScan.cpp`) and filtered graph traversal (`src/IndexFiltered.cpp`) live in separate `[[gnu::noinline]]` translation units so unfiltered hot loops (`searchImplFlat`, `searchBatchFlat`, `runSq4uDirectOne1TImpl`, `BinaryIndex::searchSingle1T`) remain bit-for-bit untouched.
2. **Lazy Scratch & Optional Sidecar**:
   - `SearchContext::filter_scratch` stays `nullptr` (`0 B` heap) on unfiltered searches.
   - `ArcFlare::Index` metadata (`MetadataStore`) is lazily allocated only when attributes are attached, and persisted as `mt_filter_meta.bin` (`AFMF` v1 + 64-bit FNV-1a checksum) only when non-empty (gated by bit 0 of `UnifiedMetaDisk::reserved[0]`, requiring `0` extra syscalls on unfiltered `load()`; bit 1 = `skip_global_graph`, bit 2 = `defer_build`).
3. **Tombstone Precedence**:
   - Query bitsets are fused with `~tomb_bits_` in a single SIMD pass (`fuseAllowAndNotTomb`, using AVX-512 `VPOPCNTDQ` when available) so deleted IDs can never leak through a filter.

## 3-Regime Selectivity-Adaptive Planner

Given live selectivity $s = |S_{\text{live}}| / N_{\text{live}}$:

| Regime                              | Condition                                               | Strategy                                                                                                                                                                                                                                                                                                                                                                                                                              |
| :---------------------------------- | :------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Regime A (Exact SIMD Scan)**      | $\|S_{\text{live}}\| \le \max(4096, 4k)$ or $s < 1.5\%$ | Bypasses the graph and scores compact passing IDs directly with 4x/8x SIMD FP16 / Hamming kernels.                                                                                                                                                                                                                                                                                                                                    |
| **Regime B (Adaptive 2-Hop Graph)** | $s < 55\%$ (outside Regime A)                           | Dual `IntBeamPool` (`ctx.ilp` nav + passing match pool) with ACORN-1 / PathSeer adaptive 2-hop bridge expansion and deterministic stall fallback (0 underfills).                                                                                                                                                                                                                                                                      |
| **Regime C (Inline Bitset Beam)**   | $s \ge 55\%$ (or `TagSubGraph` 1/2-tag paths)           | 1-hop inline `IntBeamPool` SQ4U beam search (`sq4u_nbr_blocks_` colocation / Multi-Pop DRAM prefetching), L1-resident `VisitedHashTable` with dirty-bitset spill, and 4-way FP16 exact top-$k$ reranking. For `TagSubGraph` (`yfcc-10M`-style 1/2-tag queries), uses 64B-aligned `COLOC` adjacency+SQ4U packing (`STRIDE` 16/32/64/128) and `G=2/4` batch query interleaving (`searchTagSubGraph1Tag` / `searchTagSubGraphFiltered`). |

## C++23 Usage

<!-- doctest: run -->

```cpp
#include "arcflare/ArcFlare.hpp"
#include <cassert>
#include <random>
#include <vector>

constexpr size_t N = 500;
constexpr int D = 32;
std::mt19937_64 rng(42);
std::normal_distribution<float> dist(0.0f, 1.0f);
std::vector<float> data(N * D);
for (auto& x : data) x = dist(rng);

ArcFlare::Config cfg;
cfg.dimension = D;
cfg.metric = ArcFlare::Metric::L2;
ArcFlare::Index idx(cfg);
idx.build(data.data(), N);

ArcFlare::SearchConfig sc;
sc.k = 10;
sc.ef = 64;

// 1. Unified search() with zero-allocation FilterView (Bitset / ID List / Callback)
std::vector<uint64_t> bitset((N + 63) / 64, 0ULL);
for (size_t i = 0; i < N; i += 4) bitset[i >> 6] |= (1ULL << (i & 63));
auto r_bits = idx.search(
    data.data(), ArcFlare::FilterView::fromBitset(bitset.data(), N, ArcFlare::FilterScope::External), sc);
assert(r_bits.size() == 10);

// 2. Unified search() with declarative Boolean AST (Filter + MetadataStore)
for (uint32_t i = 0; i < N; ++i) {
    idx.setAttrInt(i, "tenant", i % 5);
    idx.setAttrDouble(i, "score", i * 0.5);
    idx.setAttrString(i, "env", (i % 2 == 0) ? "prod" : "dev");
}
auto expr = (ArcFlare::Filter::eq("tenant", int64_t{2}) && ArcFlare::Filter::between("score", 20.0, 200.0)) &&
            !ArcFlare::Filter::eq("env", std::string("dev"));
auto r_ast = idx.search(data.data(), expr, sc);
assert(r_ast.size() == 10);
```

## Python, C, Go, Rust & TypeScript

All 5 language bindings support both **zero-copy bitset/ID filters** and **string/numeric attribute `Filter` AST expressions** (`eq`, `ne`, `lt`, `le`, `gt`, `ge`, `between`, `in`, `and`, `or`, `not`):

- **Python**: `idx.set_attrs(i, {"env": "prod", "score": 1.0})` + `idx.search(q, filter=arcflare.Filter.eq("env", "prod"))`, or `idx.search(q, bitset=words)` / `mask=bool_mask` / `ids=allow_ids` and `idx.search_batch(Q, filter=...)` / `bitset=words`.
- **C ABI**: `arcflare_set_attr_str(...)` + `arcflare_filter_eq_str(...)` / `arcflare_query_filter(...)` / `arcflare_query_batch_filter(...)` (free AST handles with `arcflare_filter_free`), or `arcflare_filter_view_bitset(...)` + `arcflare_query_filtered_flat(...)`.
- **Go**: `idx.SetAttrString(i, "env", "prod")` + `idx.QueryWithFilter(q, arcflare.FilterEq("env", "prod"), cfg)` (`Filter` is an immutable value type; no `Close()` needed), or `arcflare.NewBitsetFilter(words, n)` + `idx.QueryFiltered(q, filter, cfg)` / `idx.QueryBatchFiltered(...)`.
- **Rust**: `idx.set_attr_str(i, "env", "prod")` + `idx.query_with_filter(&q, &Filter::eq("env", "prod"), &cfg)` (supports `&`, `|`, `!` operators), or `BitsetFilter::new(&words, n)` + `idx.query_filtered(&q, &bf, &cfg)` / `idx.query_batch_filtered(...)`.
- **TypeScript (Bun)**: `idx.setAttrs(i, { env: "prod", score: 1.0 })` + `idx.search(q, { filter: Filter.eq("env", "prod") })`, or `idx.search(q, { bitset: { words, nBits: n } })` / `idx.searchBatch(...)`.

<!-- doctest: skip partial snippets; runnable projects live in examples/ -->

```python
idx.set_attrs(0, {"env": "prod", "score": 42.0})
expr = arcflare.Filter.eq("env", "prod") & arcflare.Filter.between("score", 10.0, 100.0)
hits = idx.search(query, filter=expr, k=10, ef=64)
```

<!-- doctest: skip partial snippets; runnable projects live in examples/ -->

```go
_ = idx.SetAttrString(0, "env", "prod")
expr := arcflare.FilterEq("env", "prod").And(arcflare.FilterBetween("score", 10.0, 100.0))
hits, err := idx.QueryWithFilter(query, expr, arcflare.DefaultSearchConfig(10, 64))
```

<!-- doctest: skip partial snippets; runnable projects live in examples/ -->

```rust
idx.set_attr_str(0, "env", "prod")?;
let expr = Filter::eq("env", "prod") & Filter::between("score", 10.0, 100.0);
let hits = idx.query_with_filter(&query, &expr, &SearchConfig::new(10, 64))?;
```

## Attribute Types, Operators & Semantics

- **Supported Attribute Types**: `int64`, `float64`/`double`, and `string` (`bool` is not supported; pass `0`/`1` as `int64` or `"true"`/`"false"` as `string`).
- **Operators**: `eq`, `ne`, and `in` work on all attribute types; range operators (`lt`, `le`, `gt`, `ge`, `between`) are numeric-only (`int64` / `double`). Boolean combinators `and`, `or`, `not` compose arbitrarily.
- **Missing Attributes & Empty `MetadataStore`**: Nodes missing a referenced field evaluate to `false` for positive predicates on that field. Querying with a `Filter` AST on an index with no attributes attached throws an error (`MetadataStore` is lazily allocated on the first `setAttr*` / `set_attr*`).
- **ID Space**: `MetadataStore` and all SDK filters (`Filter`, `BitsetFilter`, `mask=`, `ids=`) operate in **External ID** space, preserved across `reorderForLocality()`. `FilterScope::Internal` is an advanced C++/C option for post-reorder slot IDs.
- **Dense vs `Metric::Hamming`**:

| Binding                    | Dense Single (`FilterView`/Bitset & `Filter` AST) | Dense Batch (`FilterView`/Bitset & `Filter` AST) | `Hamming` Single (`FilterView`/Bitset & `Filter` AST) | `Hamming` Batch (`FilterView`/Bitset & `Filter` AST) |
| :------------------------- | :-----------------------------------------------: | :----------------------------------------------: | :---------------------------------------------------: | :--------------------------------------------------: |
| **C++ / C**                |                       Full                        |                       Full                       |                         Full                          |                         Full                         |
| **Python**                 |                       Full                        |            `bitset=` & `filter=` AST             |                         Full                          |              `bitset=` & `filter=` AST               |
| **Go / Rust / TypeScript** |                       Full                        |                       Full                       |                         Full                          |                         Full                         |

## Verified Zen 5 AVX-512 Filtered Benchmarks (`proart`, `ef=128`, `k=10`)

### `MSTuring-10M-clustered` (10M x 100D, L2)

| Selectivity                    | Regime        |  Recall@10 |     1T QPS | MT QPS |
| ------------------------------ | ------------- | ---------: | ---------: | -----: |
| 1-tag `IdList` (`\|S\|=2,000`) | `ExactScan`   | **1.0000** | **70,835** |      — |
| `0.1%` (`\|S\|=10K`)           | `ExactScan`   | **1.0000** |      6,584 | 42,178 |
| `1.0%` (`\|S\|=100K`)          | `ExactScan`   | **0.9950** |        239 |  3,179 |
| `5.0%` (`\|S\|=500K`)          | `TwoHopGraph` |     0.8300 |        509 |  7,338 |
| `10.0%` (`\|S\|=1M`)           | `TwoHopGraph` |     0.8950 |        495 | 10,143 |
| `25.0%` (`\|S\|=2.5M`)         | `TwoHopGraph` | **0.9250** |        631 | 12,429 |
| `50.0%` (`\|S\|=5M`)           | `TwoHopGraph` |     0.8750 |      1,134 | 16,006 |
| `90.0%` (`\|S\|=9M`)           | `InlineGraph` | **0.9000** |  **6,318** | 10,018 |

### `YFCC-Images-1M` (1M x 1280D, L2, PCA 256)

| Selectivity            | Regime        |  Recall@10 |     1T QPS |  MT QPS |
| ---------------------- | ------------- | ---------: | ---------: | ------: |
| Unfiltered (`ef=128`)  | `SQ4U`        |     0.9765 |     19,593 | 177,100 |
| `1.0%` (`\|S\|=10K`)   | `ExactScan`   | **1.0000** |        909 |   9,073 |
| `10.0%` (`\|S\|=100K`) | `TwoHopGraph` | **0.9885** |      1,962 |  17,669 |
| `50.0%` (`\|S\|=500K`) | `TwoHopGraph` | **0.9870** |      2,342 |  15,387 |
| `90.0%` (`\|S\|=900K`) | `InlineGraph` | **0.9790** | **10,306** |  20,814 |

### `yfcc-10M` Big-ANN Filtered Track (10M x 192D `uint8`, 32T Zen 5 AVX-512)

With `TagSubGraph` 64B-aligned `COLOC` adjacency+SQ4U packing, L1 `VisitedHashTable`, and `G=2/4` batch query interleaving (`m=24, ef_construction=200, quantization=sq4u`, `400.4s` build):

- `ef=16`: **363,894 QPS** @ `0.8566` Recall@10
- `ef=32`: **317,485 QPS** @ `0.9139` Recall@10
- `ef=64`: **254,470 QPS** @ `0.9505` Recall@10
- `ef=128`: **194,508 QPS** @ `0.9713` Recall@10
- `ef=256`: **133,664 QPS** @ `0.9825` Recall@10
