<!-- Documentation code blocks are verified by scripts/run_doc_code.py (make doctest). -->
<div align="center">
<img src="./logo.png" width="42%" />
</div>

# ArcFlare

[![Benchmark](https://github.com/vdaas/ArcFlare/actions/workflows/benchmark.yml/badge.svg)](https://github.com/vdaas/ArcFlare/actions/workflows/benchmark.yml)
[![AVX-512 SIMD](https://github.com/vdaas/ArcFlare/actions/workflows/avx512-simd-test.yml/badge.svg)](https://github.com/vdaas/ArcFlare/actions/workflows/avx512-simd-test.yml)
[![Doc Tests](https://github.com/vdaas/ArcFlare/actions/workflows/doc-code-test.yml/badge.svg)](https://github.com/vdaas/ArcFlare/actions/workflows/doc-code-test.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

ArcFlare is a C++23 approximate nearest-neighbor (ANN) search library for high-dimensional dense vectors, packed binary vectors, sparse inner-product vectors, and sparse sets. It combines a Vamana / HNSW-style proximity graph with cache-line-aligned low-bit quantization (`SQ4U`, `PerDimSQ8`, `RoutingPQ`, and opt-in `Uint7`, `RaBitQ1` / `RaBitQ4` for low-memory / high-intrinsic-dimension workloads), exact `FP16` re-ranking, partition-scanning (`ScanTier`), native `POPCNT` Hamming search (`BinaryIndex`), Block-Max `uint16_t` sparse search (`SparseIndex`), and 4-tier compile-time SIMD kernels (`AVX-512 -> AVX2 -> SSE2 -> scalar` + ARM64 NEON).

- **Metrics**: `L2`, `Cosine` / `Angular`, `InnerProduct` (MIPS), `Hamming` (packed binary), `SparseIndex` (weighted sparse inner product), and `Jaccard` (`SetIndex`).
- **Unified API**: Clean `Config` / `AdvancedConfig` and `SearchConfig` / `AdvancedSearchConfig` across **C++**, **Python** (`nanobind`), **C**, **Go** (`cgo`), **Rust**, and the `arcflare` CLI.
- **Zero-Regression Defaults**: Out-of-the-box defaults (`m=24`, `ef_construction=200`, `Quantization::Auto`) match our ANN-Benchmarks and VIBE Pareto optima.
- **Dynamic Updates & Transparency**: Thread-safe `insert` / `remove`, `AFIXSUM1` persisted checksums, and documented negative engineering results in [docs/design-decisions.md](docs/design-decisions.md).
- **Relationship to Vald**: Developed independently as a standalone C++23 ANN core by the creator of [Vald](https://github.com/vdaas/vald); ArcFlare can be embedded standalone via C/Go/Python/Rust or evaluated as a future Vald Agent backend without modifying Vald deployments.

```text
query ─▶ [HNSW Upper Descent / KMeans+RoutingPQ] ─▶ [SQ4U / PerDimSQ8 / Uint7 / FP16 / Binary Beam] ─▶ [Exact FP16 Rerank] ─▶ top-k
                                                   ├─ or ScanTier LUT16 partition scan
                                                   └─ or SparseIndex (Block-Max uint16_t AVX-512)
```

## Benchmarks

Evaluated on a dedicated low-noise Zen 5 AVX-512 host (AMD Ryzen AI MAX+ 395, 16 cores / 32 threads, 64 MiB L3, 121 GiB RAM, `performance` governor/EPP, Linux `7.3.8-zen1`) across **9 ANN-Benchmarks** (`Recall@10`, `epsilon = 1e-3`, 1T & Batch vs `Glass`, `ScaNN`, `FAISS-HNSW`, `Descartes`, `HNSWlib`) and **14 VIBE** (`Recall@100`, 1T vs `Glass`, `ScaNN`, `FAISS`, `Intel SVS`, `RoarGraph`) datasets. Note that `Glass` Batch is omitted in ANN-Benchmarks due to an upstream `ann-benchmarks` adapter bug.

### Top 10 Highlights

| Dataset                              | Suite / Mode     | >= 0.90 Recall                                               | >= 0.95 Recall                                         | >= 0.99 Recall                                           |
| ------------------------------------ | ---------------- | ------------------------------------------------------------ | ------------------------------------------------------ | -------------------------------------------------------- |
| `mnist-784-euclidean`                | ANN-B Batch      | **3,010,088** (**14.83x** ScaNN)                             | **2,800,371** (**20.85x** ScaNN)                       | **1,917,539** (**20.86x** ScaNN)                         |
| `fashion-mnist-784-euclidean`        | ANN-B Batch      | **2,519,900** (**12.05x** FAISS)                             | **2,403,765** (**12.61x** ScaNN)                       | **1,666,278** (**13.87x** ScaNN)                         |
| `gist-960-euclidean`                 | ANN-B Batch      | **222,754** (**11.84x** ScaNN)                               | **155,361** (**13.13x** ScaNN)                         | **33,339** (**15.86x** FAISS)                            |
| `lastfm-64-dot`                      | ANN-B 1T / Batch | **308,101** (**5.33x**) / **5,349,017** (**9.52x**)          | **219,569** (**5.32x**) / **3,712,820** (**7.98x**)    | **94,443** (**4.78x**) / **1,541,345** (**5.34x** FAISS) |
| `nytimes-256-angular`                | ANN-B 1T / Batch | **33,498** (**4.45x**) / **609,831** (**8.40x**)             | **16,587** (**3.61x**) / **292,203** (**5.88x** ScaNN) | **4,374** / **70,246** (only >= 0.99)                    |
| `agnews-mxbai-1024-hamming-binary`   | VIBE 1T          | **25,388** (**2.99x** FAISS)                                 | **25,388** (**5.19x** FAISS)                           | **18,843** (**12.94x** FAISS)                            |
| `yi-128-ip` (OOD)                    | VIBE 1T          | **26,958** (**2.95x** RoarGraph)                             | **18,468** (**6.69x** RoarGraph)                       | **4,631** (only >= 0.99)                                 |
| `agnews-mxbai-1024-euclidean-uint8`  | VIBE 1T          | **15,882** (**5.99x** SVS)                                   | **12,483** (**4.71x** SVS)                             | **6,764** (**3.19x** SVS)                                |
| `landmark-nomic-768-euclidean-uint8` | VIBE 1T          | **20,114** (**4.23x** SVS)                                   | **19,371** (**4.08x** SVS)                             | **13,162** (**2.77x** SVS)                               |
| `yandex-200-cosine` (OOD)            | VIBE 1T          | **14,012** (**1.78x** ScaNN)                                 | **14,012** (**2.47x** ScaNN)                           | **7,609** (**4.59x** RoarGraph)                          |
| `yfcc-10M` (10M Filtered)            | Big-ANN Filter   | **315,900** (`0.9129`, **4.60x** ParlayIVF, **33.2x** FAISS) | **254,365** (**65.5x** FAISS)                          | **106,586** @ 0.9858 (**29.7x** FAISS)                   |

All 23 per-dataset Pareto charts and tables (9 ANN-Benchmarks + 14 VIBE), the `yfcc-10M` Big-ANN Filtered Track comparison ([`yfcc-10M-filter.svg`](docs/benchmarks/bigann-filter-zen5-avx512/yfcc-10M-filter.svg)), opt-in `RaBitQ` (`Quantization::RaBitQ1` / `RaBitQ4`) low-memory / high-intrinsic-dimension benchmarks, CI sweeps, and local ISA benchmarks live in [docs/benchmarks.md](docs/benchmarks.md). Table cells report peak tuned Pareto-optimal configurations (exact per-point parameters are recorded in [`results.json`](docs/benchmarks/ann-benchmarks-zen5-avx512/results.json)), while out-of-the-box defaults are `m=24, ef_construction=200`.

|                                           `fashion-mnist-784-euclidean`                                           |                                         `lastfm-64-dot`                                         |
| :---------------------------------------------------------------------------------------------------------------: | :---------------------------------------------------------------------------------------------: |
| ![fashion-mnist-784-euclidean Pareto](docs/benchmarks/ann-benchmarks-zen5-avx512/fashion-mnist-784-euclidean.svg) |      ![lastfm-64-dot Pareto](docs/benchmarks/ann-benchmarks-zen5-avx512/lastfm-64-dot.svg)      |
|                                                `glove-25-angular`                                                 |                                      `sift-128-euclidean`                                       |
|            ![glove-25-angular Pareto](docs/benchmarks/ann-benchmarks-zen5-avx512/glove-25-angular.svg)            | ![sift-128-euclidean Pareto](docs/benchmarks/ann-benchmarks-zen5-avx512/sift-128-euclidean.svg) |

## Documentation

| Guide                                                            | Contents                                                                                                                                  |
| ---------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| [Quick Start](docs/quickstart.md)                                | Runnable examples for Python, C++, C, Go, Rust, CLI, `Metric::Hamming`, `SetIndex`, and distance semantics                                |
| [Examples](examples/README.md)                                   | Standalone fastest-path sample programs across all 5 languages (dense, binary Hamming, OOD, dynamic updates)                              |
| [Build & Install](docs/build-and-install.md)                     | System requirements, CMake options, installation, `find_package`, and language binding builds                                             |
| [Configuration Reference](docs/configuration.md)                 | Detailed option-by-option reference for `Config`, `AdvancedConfig`, `SearchConfig`, `AdvancedSearchConfig`, legacy APIs, and env vars     |
| [Tuning & Engines](docs/tuning.md)                               | Engine selection (`SQ4U`, `PerDimSQ8`, `RaBitQ1`/`RaBitQ4`, `ScanTier`), native HNSW graph building, OOD adaptation, and memory footprint |
| [Filtered Search](docs/filtering.md)                             | Selectivity-adaptive 3-regime filtered ANN search (`FilterView`, Boolean AST, `MetadataStore`, C/Python/Go/Rust APIs, 0% regression)      |
| [CLI & Tools Reference](docs/cli.md)                             | `arcflare` subcommands, `arcflare bench` flags, and standalone tools (`build_index`, `graft_hnsw_graph`, `bench_set_index`)               |
| [Persistence & Concurrency](docs/persistence-and-concurrency.md) | On-disk index layout (`afui`, `aqindex`, `mt_*.bin`, `binary.afidx`), `AFIXSUM1` checksums, and thread-safety model                       |
| [Architecture](docs/architecture.md)                             | Internal data structures, SIMD kernels, graph construction, and search pipeline                                                           |
| [Design Decisions](docs/design-decisions.md)                     | Retained architectural invariants and measured negative results                                                                           |
| [Benchmarks](docs/benchmarks.md)                                 | Zen 5 AVX-512 report (all 9 ANN-Benchmarks + 14 VIBE charts, opt-in `RaBitQ`), CI sweep, and local ISA benchmark (`make bench`)           |
| [Development & Testing](docs/development.md)                     | Repository layout, CTest, SDK tests, and documentation doctests (`make doctest`)                                                          |

## License

Apache License 2.0. See [LICENSE](LICENSE).
