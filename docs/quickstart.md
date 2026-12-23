<!-- doctest: template cpp tests/doctest/README.cpp.in -->
<!-- doctest: template c tests/doctest/README.c.in -->
<!-- doctest: template go tests/doctest/README.go.in -->
<!-- doctest: template rust tests/doctest/README.rs.in -->
<!-- doctest: template bash tests/doctest/README.bash.in -->

# Quick Start

All ArcFlare bindings share the same unified `Config` / `SearchConfig` model across dense (`L2`, `Cosine`, `InnerProduct`) and packed binary (`Hamming`) metrics, plus `SetIndex` for sparse Jaccard sets. For selectivity-adaptive filtered search (`FilterView`, string/numeric `Filter` AST, and bitsets), see [Filtered Search](filtering.md). Standalone runnable projects for all 5 languages live in [`examples/`](../examples/README.md).

## Python

<!-- doctest: run -->

```python
import numpy as np
import arcflare

X = np.random.rand(2_000, 128).astype(np.float32)             # float32, uint8, or packed uint8 for "hamming"

index = arcflare.Index(dimension=128, metric="l2", m=24, ef_construction=200)
index.build(X)                                                # default Quantization.AUTO (SQ4U; PerDimSQ8 for IP dim<=256; opt-in rabitq1/rabitq4)

ids = index.search(X[0], k=10, ef=64)                         # int64[10]
batch = index.search_batch(X[:100], k=10, ef=64)              # int64[100, 10], parallel OpenMP

# Zero-overhead prepared-query hot loops (1T & parallel Batch benchmark paths)
out = np.empty(10, dtype=np.int64)
index.set_search_config(k=10, ef=64)
index.prepare_query(X[0], out)
index.run_prepared_query()

batch_out = np.empty((100, 10), dtype=np.int64)
index.prepare_batch_query(X[:100], batch_out)
index.run_batch_query()
index.clear_prepared()

index.save("my_index")
loaded = arcflare.Index.load("my_index")
```

To search packed binary vectors under Hamming distance, pass `metric="hamming"` with `dimension` equal to the **bit count** (divisible by 8):

<!-- doctest: run -->

```python
import numpy as np, arcflare

bits = 256
X_bin = np.random.randint(0, 256, size=(1_000, bits // 8), dtype=np.uint8)
bin_idx = arcflare.Index(dimension=bits, metric="hamming", m=24, ef_construction=200).build(X_bin)
bin_hits = bin_idx.search(X_bin[0], k=10, ef=64)
```

See [`examples/python/`](../examples/python) for OOD adaptation (`build_ood`), `AdvancedConfig`, and dynamic updates.

## C++

<!-- doctest: run -->

```cpp
#include "arcflare/ArcFlare.hpp"

ArcFlare::Config cfg;
cfg.dimension       = 128;
cfg.metric          = ArcFlare::Metric::L2;   // L2, Cosine, InnerProduct, or Hamming (bits % 8 == 0)
cfg.m               = 24;
cfg.ef_construction = 200;

ArcFlare::Index index(cfg);
index.build(flat.data(), dataset.size());

ArcFlare::SearchConfig sc;
sc.k  = 10;
sc.ef = 64;
auto results = index.search(query.data(), sc);
```

Persistence, zero-allocation 1T search, and parallel batch search:

<!-- doctest: run -->

```cpp
index.save("my_index");
auto loaded = ArcFlare::Index::load("my_index");

ArcFlare::SearchContext ctx;                                 // one per thread; reuse across queries
std::vector<uint32_t> out_ids(sc.k);
std::vector<float> out_dists(sc.k);
loaded.searchInto(query.data(), sc, ctx, out_ids.data(), out_dists.data());
auto r = loaded.search(query.data(), sc);

auto batch = loaded.searchBatch(queries.data(), n_queries, sc);
```

See [`examples/cpp/`](../examples/cpp) for `Metric::Hamming`, `searchBatch`, `buildOod`, and `AdvancedConfig` (`searchPreparedInto` / `searchBatchPrepared` provide pre-resolved zero-allocation hot paths).

## C

<!-- doctest: run -->

```c
#include <arcflare_c.h>

ArcFlare_Config cfg = arcflare_config_default(/*dimension=*/32, ARCFLARE_METRIC_L2);
ArcFlare_Index* idx = arcflare_create(&cfg);
if (!idx || arcflare_build_f32(idx, data, (size_t)n) != 0)
    fprintf(stderr, "error: %s\n", arcflare_last_error());

ArcFlare_SearchConfig sc = arcflare_search_config_default(/*k=*/5, /*ef=*/64);
ArcFlare_SearchResult out[5];
if (arcflare_query(idx, query, &sc, out) < 0)
    fprintf(stderr, "error: %s\n", arcflare_last_error());
arcflare_free(idx);
```

`arcflare_query`, `arcflare_query_binary`, and `arcflare_set_search` return the result count `>= 0` on success; batch and `arcflare_query*_flat` functions return `0` on success (all return `-1` on error; see `arcflare_last_error()`). For zero-allocation flat C/Rust paths writing into caller buffers, use `arcflare_query*_flat` (C) or `query_into` / `query_batch_into` (Rust). Link with `libarcflare_c.a`, `-lstdc++`, and your OpenMP runtime.

## Go and Rust

<!-- doctest: run -->

```go
cfg := arcflare.DefaultConfig(32, arcflare.MetricL2)
idx, err := arcflare.New(cfg)
if err != nil { /* ... */ }
defer idx.Close()
err = idx.Build(data)
results, err := idx.Query(query, arcflare.DefaultSearchConfig(10, 64))
```

<!-- doctest: run -->

```rust
use arcflare::{Config, Index, Metric, SearchConfig};

let cfg = Config::new(32, Metric::L2);
let idx = Index::new(&cfg)?;
idx.build(&data)?;
let results = idx.query(&query, &SearchConfig::new(10, 64))?;
```

## Command Line (HDF5 Datasets)

An ANN-Benchmarks HDF5 file contains `train` (`float32 [N, D]`), `test` (`float32 [nq, D]`), `neighbors` (`int32 [nq, k]`), and `distances` (`float32 [nq, k]`).

<!-- doctest: run -->

```bash
# 1. Insert all training vectors; creates idx/aqindex.
build/cmd/arcflare batch-insert idx data.hdf5 64 l2          # args: max_edges metric

# 2. Build RoutingPQ/KMeans, reorder for locality, save into idx/.
build/cmd/arcflare build idx 256 1.2 gorder                  # args: k_clusters alpha reorder

# 3. Measure recall and QPS (k n_probe ef).
build/cmd/arcflare bench idx data.hdf5 10 16 60

# 4. Search a single test row and print "id,distance" lines.
build/cmd/arcflare search idx data.hdf5 0 10 16 60
```

`bench` exits with status `1` when `recall_id < 0.99` (intended for CI gating). Full subcommand list: [CLI Reference](cli.md).

## Jaccard (`SetIndex`)

`SetIndex` indexes sets of `uint32` IDs stored as CSR (`offsets[n+1]` as `uint64`, `items` as `uint32`). Rows may be unsorted and contain duplicates; distance is `1 - |A ∩ B| / |A ∪ B|`.

<!-- doctest: run -->

```python
import numpy as np, arcflare_ext

rows = [np.unique(np.random.randint(0, 500, size=np.random.randint(5, 30))).astype(np.uint32)
        for _ in range(2000)]
offsets = np.zeros(len(rows) + 1, dtype=np.uint64)
offsets[1:] = np.cumsum([len(r) for r in rows])
items = np.concatenate(rows).astype(np.uint32)

idx = arcflare_ext.SetIndex(R=48, nn_k=64, alpha=1.2)
idx.build(offsets, items)                                      # dtypes are strict: wrong dtypes raise
ids = idx.search(rows[7].astype(np.int64), k=5, ef=64)         # query: int64 array of set elements
batch = idx.search_batch(offsets[:11].copy(), items[:int(offsets[10])], k=5, ef=64, n_threads=0)
```

## Search Results and Distance Semantics

Search returns `SearchResult{id, distance, routing_distance}` (C++), IDs (Python), or `{id, distance}` (C, Go, Rust), sorted by ascending distance. IDs are the external insertion index (preserved across `reorderForLocality`). Deleted vectors never appear.

| Metric                 | Returned `distance`                                                                                          | Notes                                                                                                                               |
| ---------------------- | ------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| `L2`                   | Euclidean distance `sqrt(sum((q - x)^2))`                                                                    | Computed from `fp16` stored vectors (small self-distance rounding possible).                                                        |
| `Cosine` / `Angular`   | `sqrt(2 * (1 - cos(q, x)))` in `[0, 2]`                                                                      | Vectors are unit-normalized internally.                                                                                             |
| `InnerProduct`         | `sqrt(2 * (1 - cos([q, 0], x_sph)))` (unified `ArcFlare::Index`) or `-dot(q, x)` (low-level `ArcFlareIndex`) | Unified `ArcFlare::Index` uses the Bachrach/Neyshabur spherical MIPS transform (`dim + 1`), preserving exact `-dot(q, x)` ordering. |
| `Hamming`              | Integer bit distance (`popcount(q ^ x)`)                                                                     | Returned as `uint32` / `float` depending on binding.                                                                                |
| `Jaccard` (`SetIndex`) | `1 -                                                                                                         | A ∩ B                                                                                                                               | /   | A ∪ B | `   | Empty sets return `1.0`. |

Missing results (when live vectors `< k`) are padded with `UINT32_MAX` in flat C++ APIs and `-1` in Python / `BinaryIndex`.
