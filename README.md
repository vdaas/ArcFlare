<!-- Documentation code blocks are verified by scripts/run_doc_code.py (make doctest). -->
<div align="center">
<img src="./logo.png" width="42%" />
</div>

# ArcFlare

[![Benchmark](https://github.com/vdaas/ArcFlare/actions/workflows/benchmark.yml/badge.svg)](https://github.com/vdaas/ArcFlare/actions/workflows/benchmark.yml)
[![AVX-512 SIMD](https://github.com/vdaas/ArcFlare/actions/workflows/avx512-simd-test.yml/badge.svg)](https://github.com/vdaas/ArcFlare/actions/workflows/avx512-simd-test.yml)
[![Doc Tests](https://github.com/vdaas/ArcFlare/actions/workflows/doc-code-test.yml/badge.svg)](https://github.com/vdaas/ArcFlare/actions/workflows/doc-code-test.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

ArcFlare is a C++23 approximate nearest-neighbor (ANN) search library for high-dimensional dense vectors, packed binary vectors, sparse inner-product vectors, and sparse sets. It pairs a Vamana / HNSW proximity graph with cache-line-aligned low-bit quantization (`SQ4U`, `PerDimSQ8`, `RoutingPQ`, and opt-in `Uint7`, `RaBitQ1` / `RaBitQ4`), exact `FP16` re-ranking, partition-scanning (`ScanTier`), native `POPCNT` Hamming search (`BinaryIndex`), Block-Max `uint16_t` sparse search (`SparseIndex`), selectivity-adaptive filtered search (`TagSubGraph`), and 4-tier compile-time SIMD (`AVX-512 -> AVX2 -> SSE2 -> scalar` + ARM64 NEON).

- **Metrics**: `L2`, `Cosine` / `Angular`, `InnerProduct` (MIPS), `Hamming` (packed binary), `SparseIndex` (weighted sparse inner product), and `Jaccard` (`SetIndex`).
- **Zero-Regression Defaults**: Out-of-the-box `m=24, ef_construction=200, Quantization::Auto` match our ANN-Benchmarks and VIBE Pareto optima.
- **Dynamic & Checksummed**: Thread-safe `insert` / `remove`, `AFIXSUM1` persisted checksums, and documented engineering trade-offs in [docs/design-decisions.md](docs/design-decisions.md).
- **Relationship to Vald**: Built independently as a standalone C++23 ANN core by the creator of [Vald](https://github.com/vdaas/vald); embeddable via C/Go/Python/Rust or usable as a future Vald Agent backend without modifying Vald deployments.

```text
query ─▶ [HNSW Upper Descent / KMeans+RoutingPQ] ─▶ [SQ4U / PerDimSQ8 / Uint7 / FP16 / Binary Beam] ─▶ [Exact FP16 Rerank] ─▶ top-k
                                                   ├─ or ScanTier LUT16 partition scan
                                                   ├─ or TagSubGraph COLOC filtered beam
                                                   └─ or SparseIndex (Block-Max uint16_t AVX-512)
```

## 30-Second Quick Start

<!-- doctest: run -->

```python
import numpy as np
import arcflare

X = np.random.rand(2_000, 128).astype(np.float32)

index = arcflare.Index(dimension=128, metric="l2", m=24, ef_construction=200)
index.build(X)
ids = index.search(X[0], k=10, ef=64)          # int64[10]
batch = index.search_batch(X[:64], k=10, ef=64) # int64[64, 10], parallel OpenMP
```

More languages (`C++`, `C`, `Go`, `Rust`, `CLI`, `Hamming`, `SetIndex`): [Quick Start](docs/quickstart.md) and [`examples/`](examples/README.md).

## Language & SDK Matrix

| Target     | Binding / Entry                             | Key Features                                                               |
| ---------- | ------------------------------------------- | -------------------------------------------------------------------------- |
| **C++23**  | [`include/arcflare/`](include/arcflare/)    | Full unified `Index`, `ScanTier`, `SparseIndex`, `SetIndex`, `FilterView`  |
| **Python** | [`sdks/python/`](sdks/python/) (`nanobind`) | Zero-copy NumPy `search` / `search_batch` / `prepare_query` + `FilterView` |
| **C**      | [`sdks/c/`](sdks/c/) (`arcflare_c.h`)       | Stable ABI for FFI consumers, unified `Config` + `FilterView`              |
| **Go**     | [`sdks/go/`](sdks/go/) (`cgo`)              | Idiomatic `Index` / `Config` / `SearchConfig` / `Filter`                   |
| **Rust**   | [`sdks/rust/`](sdks/rust/)                  | Safe wrappers over C ABI (`Config`, `SearchConfig`, `Filter`)              |
| **CLI**    | [`tools/`](tools/) (`arcflare`)             | Index build, search, `arcflare bench`, and graph tools                     |

## Benchmark Highlights (Zen 5 AVX-512)

Evaluated serially on a dedicated low-noise Zen 5 AVX-512 host (`proart`: AMD Ryzen AI MAX+ 395, 16c/32t, 121 GiB RAM, `performance` governor/EPP) across **9 ANN-Benchmarks** (`Recall@10`), **25 VIBE** (`Recall@100`, 1T), and **Big-ANN (NeurIPS'23)** tracks (`Filter`, `Sparse`, `Streaming`; `OOD` `text2image-10M` blocked by unreachable `storage.yandexcloud.net`). Full tables, methodology, competitor notes, and all 37 Pareto SVGs live in **[docs/benchmarks.md](docs/benchmarks.md)**.

| Dataset                              | Suite / Track  | >= 0.90 Recall                                               | >= 0.95 Recall                                         | >= 0.99 Recall                                                |
| ------------------------------------ | -------------- | ------------------------------------------------------------ | ------------------------------------------------------ | ------------------------------------------------------------- |
| `mnist-784-euclidean`                | ANN-B Batch    | **2,932,319** (**14.44x** ScaNN)                             | **2,735,891** (**20.37x** ScaNN)                       | **1,874,004** (**20.39x** ScaNN)                              |
| `fashion-mnist-784-euclidean`        | ANN-B Batch    | **2,582,669** (**12.35x** FAISS-HNSW)                        | **2,582,669** (**13.55x** ScaNN)                       | **1,723,955** (**14.35x** ScaNN)                              |
| `lastfm-64-dot`                      | ANN-B 1T/Batch | **310,274** (**5.37x**) / **5,565,442** (**9.91x**)          | **220,684** (**5.35x**) / **3,809,344** (**8.19x**)    | **92,272** (**4.67x**) / **1,529,479** (**5.30x** FAISS-HNSW) |
| `gist-960-euclidean`                 | ANN-B Batch    | **224,657** (**11.94x** ScaNN)                               | **166,464** (**14.06x** ScaNN)                         | **40,735** (**19.38x** FAISS-HNSW)                            |
| `nytimes-256-angular`                | ANN-B 1T/Batch | **31,015** (**4.12x**) / **625,506** (**8.62x**)             | **15,438** (**3.36x**) / **291,994** (**5.88x** ScaNN) | **4,574** / **69,100** (only >= 0.99)                         |
| `hotpotqa-harrier-640-normalized`    | VIBE 1T (OOD)  | **4,626** (**8.33x** LoRANN)                                 | `-` (`maxR=0.9380`)                                    | `-`                                                           |
| `laion-clip-512-normalized`          | VIBE 1T (OOD)  | **12,280** (**1.45x** DEG-QG)                                | **7,722** (**2.01x** DEG-QG)                           | **3,577** (**1.99x** DEG-QG)                                  |
| `agnews-mxbai-1024-hamming-binary`   | VIBE 1T        | **26,972** (**3.18x** FAISS)                                 | **26,972** (**5.51x** FAISS)                           | **18,464** (**12.68x** FAISS)                                 |
| `llama-128-ip` (OOD)                 | VIBE 1T        | **28,766** (**1.71x** RoarGraph)                             | **24,119** (**2.12x** RoarGraph)                       | **9,828** (**3.27x** LoRANN)                                  |
| `landmark-nomic-768-euclidean-uint8` | VIBE 1T        | **21,571** (**1.17x** LoRANN)                                | **21,571** (**1.57x** LoRANN)                          | **14,421** (**3.02x** LoRANN)                                 |
| `yfcc-10M` (10M Filtered)            | Big-ANN Filter    | **431,054** (`0.9190`, **6.28x** ParlayIVF, **45.3x** FAISS) | **378,893** (`0.9530`, **97.6x** FAISS)                | **134,491** (`0.9936`, only >= 0.99; `bt=270.4s`)             |
| `sparse-1M` (Sparse IP)              | Big-ANN Sparse    | **68,115** (**20.7x** LinScan)                               | **52,881** (**123.2x** spmat)                          | **25,571** (**62.3x** spmat; `15,133` @ `0.999957`, `0.493s`) |
| `msturing-10M-clustered`             | Big-ANN Streaming | **0.998470** mean step-wise Recall@10 (beats `ScaNN 0.9967`) | —                                                      | —                                                             |

|                                           `fashion-mnist-784-euclidean`                                           |                                      `lastfm-64-dot`                                       |
| :---------------------------------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------: |
| ![fashion-mnist-784-euclidean Pareto](docs/benchmarks/ann-benchmarks-zen5-avx512/fashion-mnist-784-euclidean.svg) |   ![lastfm-64-dot Pareto](docs/benchmarks/ann-benchmarks-zen5-avx512/lastfm-64-dot.svg)    |
|                                            `yfcc-10M` (Big-ANN Filter)                                            |                                `sparse-1M` (Big-ANN Sparse)                                |
|             ![yfcc-10M Filter Pareto](docs/benchmarks/bigann-filter-zen5-avx512/yfcc-10M-filter.svg)              | ![sparse-1M Sparse Pareto](docs/benchmarks/bigann-sparse-zen5-avx512/sparse-1M-sparse.svg) |

--> See **[docs/benchmarks.md](docs/benchmarks.md)** for all 9 ANN-Benchmarks, 25 VIBE, and 4 Big-ANN tracks, opt-in `RaBitQ1`/`RaBitQ4` & `Uint7`, CI sweeps, and `make bench`.

## Documentation

| Guide                                                            | Contents                                                                                                                     |
| ---------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| [Quick Start](docs/quickstart.md)                                | Runnable examples for Python, C++, C, Go, Rust, CLI, `Metric::Hamming`, `SetIndex`, and distance semantics                   |
| [Examples](examples/README.md)                                   | Standalone fastest-path sample programs across all 5 languages (dense, binary Hamming, OOD, dynamic updates)                 |
| [Build & Install](docs/build-and-install.md)                     | System requirements, CMake options, installation, `find_package`, and language binding builds                                |
| [Configuration Reference](docs/configuration.md)                 | Option-by-option reference for `Config`, `AdvancedConfig`, `SearchConfig`, `AdvancedSearchConfig`, legacy APIs, and env vars |
| [Tuning & Engines](docs/tuning.md)                               | Engine selection (`SQ4U`, `PerDimSQ8`, `RaBitQ1`/`RaBitQ4`, `ScanTier`), native HNSW graph building, OOD adaptation, and RAM |
| [Filtered Search](docs/filtering.md)                             | Selectivity-adaptive 3-regime filtered ANN search (`FilterView`, Boolean AST, `MetadataStore`, C/Python/Go/Rust APIs)        |
| [CLI & Tools Reference](docs/cli.md)                             | `arcflare` subcommands, `arcflare bench` flags, and standalone tools (`build_index`, `graft_hnsw_graph`, `bench_set_index`)  |
| [Persistence & Concurrency](docs/persistence-and-concurrency.md) | On-disk index layout (`afui`, `aqindex`, `mt_*.bin`, `binary.afidx`), `AFIXSUM1` checksums, and thread-safety model          |
| [Architecture](docs/architecture.md)                             | Internal data structures, SIMD kernels, graph construction, and search pipeline                                              |
| [Design Decisions](docs/design-decisions.md)                     | Retained architectural invariants and measured negative results                                                              |
| [Benchmarks](docs/benchmarks.md)                                 | Zen 5 AVX-512 report (ANN-Benchmarks, 25 VIBE datasets, Big-ANN 4 tracks, `RaBitQ`/`Uint7`, CI sweep, `make bench`)          |
| [Development & Testing](docs/development.md)                     | Repository layout, CTest, SDK tests, and documentation doctests (`make doctest`)                                             |

## License

Apache License 2.0. See [LICENSE](LICENSE).
