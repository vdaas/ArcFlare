<!-- Documentation code blocks are verified by scripts/run_doc_code.py (make doctest). -->
<div align="center">
<img src="./logo.png" width="42%" />
</div>

# ArcFlare

ArcFlare is a C++23 approximate nearest-neighbor (ANN) search library for high-dimensional dense vectors, packed binary vectors, and sparse sets. It combines a Vamana / HNSW-style proximity graph with cache-line-aligned low-bit quantization (`SQ4U`, `PerDimSQ8`, `RoutingPQ`), exact `FP16` re-ranking, partition-scanning (`ScanTier`), native `POPCNT` Hamming search (`BinaryIndex`), and `AVX2` / `AVX-512` (VNNI, `vpshufb`, `vpopcntq`) SIMD kernels.

- **Metrics**: `L2`, `Cosine` / `Angular`, `InnerProduct` (MIPS), `Hamming` (packed binary), and `Jaccard` (`SetIndex`).
- **Unified API**: Clean `Config` / `AdvancedConfig` and `SearchConfig` / `AdvancedSearchConfig` across **C++**, **Python** (`nanobind`), **C**, **Go** (`cgo`), **Rust**, and the `arcflare` CLI.
- **Zero-Regression Defaults**: Out-of-the-box defaults (`m=24`, `ef_construction=200`, `Quantization::Auto`) match our ANN-Benchmarks and VIBE Pareto optima.

```text
query ─▶ [HNSW Upper Descent / KMeans+RoutingPQ] ─▶ [SQ4U / PerDimSQ8 / FP16 / Binary Beam] ─▶ [Exact FP16 Rerank] ─▶ top-k
                                                   └─ or ScanTier LUT16 partition scan
```

## Benchmarks

Evaluated with official [ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks) (`--parallelism 1 --count 10 --runs 3`, `Recall@10`, `epsilon = 1e-3`) on a dedicated Zen 5 AVX-512 host (AMD Ryzen AI MAX+ 395, 16 cores / 32 threads, 64 MiB L3, Linux `7.3.8-zen1`). Full methodology, multi-engine CI sweeps, and local ISA benchmarks live in [docs/benchmarks.md](docs/benchmarks.md) and [Zen 5 Report](docs/benchmarks/ann-benchmarks-zen5-avx512/README.md).

| Dataset | Mode | >= 0.90 Recall (ArcFlare / Best) | >= 0.95 Recall (ArcFlare / Best) | >= 0.99 Recall (ArcFlare / Best) |
| --- | --- | --- | --- | --- |
| `fashion-mnist-784-euclidean` | 1T | **98,568** vs 79,009 (**1.25x** Glass) | **98,568** vs 56,995 (**1.73x** Glass) | **65,237** vs 37,059 (**1.76x** Glass) |
| `fashion-mnist-784-euclidean` | Batch | **1,658,877** vs 153,255 (**10.82x** ScaNN) | **1,508,363** vs 153,255 (**9.84x** ScaNN) | **1,315,736** vs 107,631 (**12.23x** ScaNN) |
| `lastfm-64-dot` | 1T | **121,848** vs 100,838 (**1.21x** Glass) | **93,308** vs 67,683 (**1.38x** Glass) | **45,371** vs 29,321 (**1.55x** Glass) |
| `lastfm-64-dot` | Batch | **2,392,643** vs 175,987 (**13.60x** ScaNN) | **1,635,372** vs 159,096 (**10.28x** ScaNN) | **753,347** vs 112,368 (**6.70x** ScaNN) |
| `glove-25-angular` | 1T | **79,592** vs 65,196 (**1.22x** ScaNN) | **56,294** vs 44,916 (**1.25x** ScaNN) | **32,805** vs 18,079 (**1.81x** ScaNN) |
| `glove-25-angular` | Batch | **1,638,080** vs 170,009 (**9.64x** ScaNN) | **1,214,930** vs 161,230 (**7.54x** ScaNN) | **701,318** vs 106,287 (**6.60x** ScaNN) |
| `sift-128-euclidean` | 1T | **50,383** vs 38,072 (**1.32x** Glass) | **46,364** vs 28,567 (**1.62x** Glass) | **15,505** vs 11,526 (**1.35x** Glass) |
| `sift-128-euclidean` | Batch | **976,805** vs 111,005 (**8.80x** ScaNN) | **763,837** vs 97,084 (**7.87x** ScaNN) | **259,247** vs 73,430 (**3.53x** ScaNN) |

| `fashion-mnist-784-euclidean` | `lastfm-64-dot` |
| :---: | :---: |
| ![fashion-mnist-784-euclidean Pareto](docs/benchmarks/ann-benchmarks-zen5-avx512/fashion-mnist-784-euclidean.svg) | ![lastfm-64-dot Pareto](docs/benchmarks/ann-benchmarks-zen5-avx512/lastfm-64-dot.svg) |
| `glove-25-angular` | `sift-128-euclidean` |
| ![glove-25-angular Pareto](docs/benchmarks/ann-benchmarks-zen5-avx512/glove-25-angular.svg) | ![sift-128-euclidean Pareto](docs/benchmarks/ann-benchmarks-zen5-avx512/sift-128-euclidean.svg) |

## Documentation

| Guide | Contents |
| --- | --- |
| [Quick Start](docs/quickstart.md) | Runnable examples for Python, C++, C, Go, Rust, CLI, `Metric::Hamming`, `SetIndex`, and distance semantics |
| [Examples](examples/README.md) | Standalone fastest-path sample programs across all 5 languages (dense, binary Hamming, OOD, dynamic updates) |
| [Build & Install](docs/build-and-install.md) | System requirements, CMake options, installation, `find_package`, and language binding builds |
| [Configuration Reference](docs/configuration.md) | Detailed option-by-option reference for `Config`, `AdvancedConfig`, `SearchConfig`, `AdvancedSearchConfig`, legacy APIs, and env vars |
| [Tuning & Engines](docs/tuning.md) | Engine selection (`SQ4U`, `PerDimSQ8`, `ScanTier`), native HNSW graph building, OOD adaptation, and memory footprint |
| [CLI & Tools Reference](docs/cli.md) | `arcflare` subcommands, `arcflare bench` flags, and standalone tools (`build_index`, `graft_hnsw_graph`, `bench_set_index`) |
| [Persistence & Concurrency](docs/persistence-and-concurrency.md) | On-disk index layout (`afui`, `aqindex`, `mt_*.bin`, `binary.afidx`), `AFIXSUM1` checksums, and thread-safety model |
| [Architecture](docs/architecture.md) | Internal data structures, SIMD kernels, graph construction, and search pipeline |
| [Design Decisions](docs/design-decisions.md) | Retained architectural invariants and measured negative results |
| [Benchmarks](docs/benchmarks.md) | Zen 5 AVX-512 ANN-Benchmarks report, CI multi-engine sweep, and local ISA benchmark (`make bench`) |
| [Development & Testing](docs/development.md) | Repository layout, CTest, SDK tests, and documentation doctests (`make doctest`) |

## License

Apache License 2.0. See [LICENSE](LICENSE).
