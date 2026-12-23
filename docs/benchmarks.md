# Benchmarks

## Dedicated Zen 5 AVX-512 Low-Noise Evaluation

Evaluated on a dedicated **AMD Ryzen AI MAX+ 395** host (Zen 5 AVX-512, 16 cores / 32 threads, 64 MiB L3, 121 GiB RAM, `performance` governor/EPP, Linux `7.3.8-zen1`) across **9 ANN-Benchmarks** (`Recall@10`, `epsilon = 1e-3`, 1T & Batch) and **14 VIBE** (`Recall@100`, 1T) datasets.

### Part A: ANN-Benchmarks (All 9 Datasets)

Compared against `Glass`, `ScaNN`, `FAISS-HNSW`, `Descartes`, and `HNSWlib`. `Glass` Batch is excluded due to an upstream `ann-benchmarks` adapter bug (`glass_batch_broken`).

| Dataset                       | Mode  | >= 0.90 Recall (QPS)         | >= 0.95 Recall (QPS)         | >= 0.99 Recall (QPS)               |
| ----------------------------- | ----- | ---------------------------- | ---------------------------- | ---------------------------------- |
| `fashion-mnist-784-euclidean` | 1T    | **136,601** (2.16x Glass)    | **136,601** (2.44x Glass)    | **104,616** (3.62x Descartes)      |
| `fashion-mnist-784-euclidean` | Batch | **2,519,900** (12.05x FAISS) | **2,403,765** (12.61x ScaNN) | **1,666,278** (13.87x ScaNN)       |
| `mnist-784-euclidean`         | 1T    | **215,564** (2.49x Glass)    | **215,564** (3.90x Glass)    | **143,231** (4.50x Descartes)      |
| `mnist-784-euclidean`         | Batch | **3,010,088** (14.83x ScaNN) | **2,800,371** (20.85x ScaNN) | **1,917,539** (20.86x ScaNN)       |
| `gist-960-euclidean`          | 1T    | **15,885** (4.56x Glass)     | **10,521** (5.39x Glass)     | **2,499** (5.44x FAISS)            |
| `gist-960-euclidean`          | Batch | **222,754** (11.84x ScaNN)   | **155,361** (13.13x ScaNN)   | **33,339** (15.86x FAISS)          |
| `sift-128-euclidean`          | 1T    | **85,685** (2.58x Descartes) | **64,861** (1.95x Descartes) | **31,753** (1.74x Descartes)       |
| `sift-128-euclidean`          | Batch | **1,125,026** (7.05x FAISS)  | **796,318** (6.94x FAISS)    | **322,826** (4.07x ScaNN)          |
| `lastfm-64-dot`               | 1T    | **308,101** (5.33x FAISS)    | **219,569** (5.32x FAISS)    | **94,443** (4.78x FAISS)           |
| `lastfm-64-dot`               | Batch | **5,349,017** (9.52x FAISS)  | **3,712,820** (7.98x FAISS)  | **1,541,345** (5.34x FAISS)        |
| `nytimes-256-angular`         | 1T    | **33,498** (4.45x ScaNN)     | **16,587** (3.61x ScaNN)     | **4,374** (only >= 0.99)           |
| `nytimes-256-angular`         | Batch | **609,831** (8.40x ScaNN)    | **292,203** (5.88x ScaNN)    | **70,246** (only >= 0.99)          |
| `glove-25-angular`            | 1T    | **120,253** (1.81x ScaNN)    | **87,168** (1.91x ScaNN)     | **47,720** (1.55x Descartes)       |
| `glove-25-angular`            | Batch | **2,642,801** (5.54x FAISS)  | **1,809,253** (6.63x FAISS)  | **736,072** (4.85x FAISS)          |
| `glove-100-angular`           | 1T    | **20,997** (1.07x Descartes) | **16,457** (1.59x Descartes) | **3,408** (1.26x ScaNN)            |
| `glove-100-angular`           | Batch | **291,599** (2.73x ScaNN)    | **220,848** (2.83x ScaNN)    | **44,148** (1.40x ScaNN)           |
| `glove-200-angular`           | 1T    | **9,265** (1.60x ScaNN)      | **4,341** (1.48x ScaNN)      | `-` (`maxR=0.9881` vs ScaNN 739)   |
| `glove-200-angular`           | Batch | **127,722** (2.25x ScaNN)    | **64,180** (2.12x ScaNN)     | `-` (`maxR=0.9881` vs ScaNN 8,794) |

See the raw `.json` summary in [`benchmarks/ann-benchmarks-zen5-avx512/results.json`](benchmarks/ann-benchmarks-zen5-avx512/results.json) and the earlier 4-dataset `.hdf5` breakdown in [benchmarks/ann-benchmarks-zen5-avx512/README.md](benchmarks/ann-benchmarks-zen5-avx512/README.md).

|                                        `fashion-mnist-784-euclidean`                                         |                                    `mnist-784-euclidean`                                     |
| :----------------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------: |
| ![fashion-mnist-784-euclidean Pareto](benchmarks/ann-benchmarks-zen5-avx512/fashion-mnist-784-euclidean.svg) | ![mnist-784-euclidean Pareto](benchmarks/ann-benchmarks-zen5-avx512/mnist-784-euclidean.svg) |
|                                             `gist-960-euclidean`                                             |                                     `sift-128-euclidean`                                     |
|          ![gist-960-euclidean Pareto](benchmarks/ann-benchmarks-zen5-avx512/gist-960-euclidean.svg)          |  ![sift-128-euclidean Pareto](benchmarks/ann-benchmarks-zen5-avx512/sift-128-euclidean.svg)  |
|                                               `lastfm-64-dot`                                                |                                    `nytimes-256-angular`                                     |
|               ![lastfm-64-dot Pareto](benchmarks/ann-benchmarks-zen5-avx512/lastfm-64-dot.svg)               | ![nytimes-256-angular Pareto](benchmarks/ann-benchmarks-zen5-avx512/nytimes-256-angular.svg) |
|                                              `glove-25-angular`                                              |                                     `glove-100-angular`                                      |
|            ![glove-25-angular Pareto](benchmarks/ann-benchmarks-zen5-avx512/glove-25-angular.svg)            |   ![glove-100-angular Pareto](benchmarks/ann-benchmarks-zen5-avx512/glove-100-angular.svg)   |
|                                             `glove-200-angular`                                              |                                                                                              |
|           ![glove-200-angular Pareto](benchmarks/ann-benchmarks-zen5-avx512/glove-200-angular.svg)           |                                                                                              |

### Part B: VIBE (All 14 Datasets, 1T)

Compared against `Glass`, `ScaNN`, `FAISS`, `Intel SVS`, and `RoarGraph`.

| Dataset                              | Split | >= 0.90 Recall (QPS)         | >= 0.95 Recall (QPS)         | >= 0.99 Recall (QPS)        |
| ------------------------------------ | ----- | ---------------------------- | ---------------------------- | --------------------------- |
| `agnews-mxbai-1024-euclidean`        | ID    | **13,899** (1.55x Glass)     | **11,062** (1.62x Glass)     | **5,995** (1.35x Glass)     |
| `agnews-mxbai-1024-euclidean-uint8`  | ID    | **15,882** (5.99x SVS)       | **12,483** (4.71x SVS)       | **6,764** (3.19x SVS)       |
| `agnews-mxbai-1024-hamming-binary`   | ID    | **25,388** (2.99x FAISS)     | **25,388** (5.19x FAISS)     | **18,843** (12.94x FAISS)   |
| `glove-200-cosine`                   | ID    | **3,137** (1.01x ScaNN)      | **1,095** (3.06x SVS)        | **514** (only >= 0.99)      |
| `imagenet-align-640-normalized`      | OOD   | **5,829** (0.99x ScaNN)      | **5,829** (1.41x ScaNN)      | **3,954** (2.17x ScaNN)     |
| `imagenet-clip-512-normalized`       | ID    | **19,230** (1.52x Glass)     | **17,208** (1.36x Glass)     | **11,366** (2.07x Glass)    |
| `laion-clip-512-normalized`          | OOD   | **4,404** (1.41x ScaNN)      | **4,404** (2.50x ScaNN)      | **1,797** (2.36x SVS)       |
| `landmark-dino-768-cosine`           | ID    | **13,065** (1.26x Glass)     | **11,205** (1.38x Glass)     | **7,791** (1.65x Glass)     |
| `landmark-nomic-768-euclidean-uint8` | ID    | **20,114** (4.23x SVS)       | **19,371** (4.08x SVS)       | **13,162** (2.77x SVS)      |
| `landmark-nomic-768-normalized`      | ID    | **22,876** (2.06x Glass)     | **18,441** (1.66x Glass)     | **16,622** (1.49x Glass)    |
| `llama-128-ip`                       | OOD   | **28,672** (1.71x RoarGraph) | **16,855** (1.48x RoarGraph) | **5,256** (only >= 0.99)    |
| `yahoo-minilm-384-normalized`        | ID    | **16,467** (1.27x Glass)     | **14,488** (1.38x Glass)     | **9,696** (1.39x Glass)     |
| `yandex-200-cosine`                  | OOD   | **14,012** (1.78x ScaNN)     | **14,012** (2.47x ScaNN)     | **7,609** (4.59x RoarGraph) |
| `yi-128-ip`                          | OOD   | **26,958** (2.95x RoarGraph) | **18,468** (6.69x RoarGraph) | **4,631** (only >= 0.99)    |

|                                          `agnews-mxbai-1024-euclidean`                                           |                                      `agnews-mxbai-1024-euclidean-uint8`                                       |
| :--------------------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------------------: |
|        ![agnews-mxbai-1024-euclidean Pareto](benchmarks/vibe-zen5-avx512/agnews-mxbai-1024-euclidean.svg)        | ![agnews-mxbai-1024-euclidean-uint8 Pareto](benchmarks/vibe-zen5-avx512/agnews-mxbai-1024-euclidean-uint8.svg) |
|                                        `agnews-mxbai-1024-hamming-binary`                                        |                                               `glove-200-cosine`                                               |
|   ![agnews-mxbai-1024-hamming-binary Pareto](benchmarks/vibe-zen5-avx512/agnews-mxbai-1024-hamming-binary.svg)   |                  ![glove-200-cosine Pareto](benchmarks/vibe-zen5-avx512/glove-200-cosine.svg)                  |
|                                         `imagenet-align-640-normalized`                                          |                                         `imagenet-clip-512-normalized`                                         |
|      ![imagenet-align-640-normalized Pareto](benchmarks/vibe-zen5-avx512/imagenet-align-640-normalized.svg)      |      ![imagenet-clip-512-normalized Pareto](benchmarks/vibe-zen5-avx512/imagenet-clip-512-normalized.svg)      |
|                                           `laion-clip-512-normalized`                                            |                                           `landmark-dino-768-cosine`                                           |
|          ![laion-clip-512-normalized Pareto](benchmarks/vibe-zen5-avx512/laion-clip-512-normalized.svg)          |          ![landmark-dino-768-cosine Pareto](benchmarks/vibe-zen5-avx512/landmark-dino-768-cosine.svg)          |
|                                       `landmark-nomic-768-euclidean-uint8`                                       |                                        `landmark-nomic-768-normalized`                                         |
| ![landmark-nomic-768-euclidean-uint8 Pareto](benchmarks/vibe-zen5-avx512/landmark-nomic-768-euclidean-uint8.svg) |     ![landmark-nomic-768-normalized Pareto](benchmarks/vibe-zen5-avx512/landmark-nomic-768-normalized.svg)     |
|                                                  `llama-128-ip`                                                  |                                         `yahoo-minilm-384-normalized`                                          |
|                       ![llama-128-ip Pareto](benchmarks/vibe-zen5-avx512/llama-128-ip.svg)                       |       ![yahoo-minilm-384-normalized Pareto](benchmarks/vibe-zen5-avx512/yahoo-minilm-384-normalized.svg)       |
|                                               `yandex-200-cosine`                                                |                                                  `yi-128-ip`                                                   |
|                  ![yandex-200-cosine Pareto](benchmarks/vibe-zen5-avx512/yandex-200-cosine.svg)                  |                         ![yi-128-ip Pareto](benchmarks/vibe-zen5-avx512/yi-128-ip.svg)                         |

### Opt-In Low-Memory / High-Intrinsic-Dimension Tier (`Quantization::RaBitQ1` / `RaBitQ4`)

`SQ4U` (`Quantization::Auto`) is the peak-performance default (1.5–2x higher QPS on standard workloads). When memory footprint or high-intrinsic-dimension recall ceiling (`D >= 768`) is the primary constraint, `Quantization::RaBitQ1` (~4x lower quant-code memory via `d_pad/8 + 16 B` inline layout) and `Quantization::RaBitQ4` (ExRaBitQ 1+3 bit) can be selected via `Config::quantization` (Zen 5 AVX-512 `VPOPCNTDQ`/`VNNI`, `M=32, ef_construction=200, ef=200`):

| Dataset (`N`, `D`)                         | `SQ4U` (Default)                           | `RaBitQ1` (Low Memory)                               | `RaBitQ4` (High-D Ceiling)                           |
| ------------------------------------------ | ------------------------------------------ | ---------------------------------------------------- | ---------------------------------------------------- |
| `yahoo-minilm-384-normalized` (677K, 384)  | `rec=0.9958`, 1T `9,589`, Batch `97,407`   | `41.3 MB`, `rec=0.9924`, 1T `6,785`, Batch `76,391`  | `175.7 MB`, `rec=0.9966`, 1T `4,029`, Batch `44,039` |
| `landmark-dino-768-cosine` (761K, 768)     | `rec=0.9915`, 1T `10,660`, Batch `100,582` | `81.3 MB`, `rec=0.9931`, 1T `5,015`, Batch `52,361`  | `371.5 MB`, `rec=0.9963`, 1T `3,458`, Batch `32,633` |
| `agnews-mxbai-1024-euclidean` (769K, 1024) | `rec=0.9959`, 1T `10,908`, Batch `101,344` | `105.7 MB`, `rec=0.9957`, 1T `5,058`, Batch `50,651` | `493.1 MB`, `rec=0.9974`, 1T `3,367`, Batch `31,870` |

### `Quantization::Uint7` & `SparseIndex` (Zen 5 AVX-512)

- **`Quantization::Uint7`**: 7-bit `[0, 127]` 64-dim/instr AVX-512BW L2/Cosine quantization reaches **98.45 Gdim/s** kernel throughput on Zen 5, paired with `IntBeamPool` + L1 `VisitedHashTable` beam search and exact `FP16` rerank.
- **`SparseIndex`**: Block-Max `uint16_t` AVX-512 accumulation + dominant-term `(top1, top2)` document clustering + `AFSP0002` persistence achieves **39.2k QPS (1T)** and **306.2k QPS (8T)** on Zen 5.

## CI Multi-Engine Quick Sweep

The `Benchmark` GitHub Actions workflow ([`benchmark.yml`](../.github/workflows/benchmark.yml)) compares eight engines (`ArcFlare`, `Glass`, `NGT-QG`, `ScaNN`, `USearch`, `FAISS-HNSW`, `HNSWlib`, `NMSLIB`) across nine [ANN-Benchmarks](https://ann-benchmarks.com) datasets (`Recall@10` with `epsilon = 1e-3`) in **Solo 1T** (pinned single thread) and **Batch** (4 vCPUs) modes.

Each cell reports ArcFlare's QPS speedup over the fastest competing engine that reached the recall threshold (ArcFlare led in all 54/54 cells):

| Dataset                       | >= 0.99 Solo / Batch | >= 0.95 Solo / Batch | >= 0.90 Solo / Batch |
| ----------------------------- | -------------------- | -------------------- | -------------------- |
| `fashion-mnist-784-euclidean` | 2.34x / 2.26x        | 2.36x / 2.07x        | 2.64x / 2.28x        |
| `mnist-784-euclidean`         | 3.98x / 3.90x        | 4.21x / 4.00x        | 4.70x / 4.41x        |
| `lastfm-64-dot`               | 2.13x / 2.13x        | 1.99x / 1.97x        | 2.28x / 1.82x        |
| `nytimes-256-angular`         | 4.40x / 2.79x        | 2.71x / 2.49x        | 3.80x / 3.54x        |
| `sift-128-euclidean`          | 2.44x / 2.57x        | 1.50x / 1.52x        | 1.20x / 1.25x        |
| `glove-100-angular`           | 8.40x / 5.23x        | 6.60x / 3.91x        | 6.39x / 6.62x        |
| `glove-25-angular`            | 1.81x / 3.17x        | 1.89x / 2.55x        | 1.54x / 2.03x        |
| `gist-960-euclidean`          | 14.41x / 12.35x      | 5.36x / 6.85x        | 4.75x / 6.39x        |
| `kosarak-jaccard`             | 7.12x / 6.61x        | 5.99x / 5.26x        | 5.26x / 4.47x        |

Reproduce via GitHub Actions: `gh workflow run benchmark.yml -f isa=avx512 -f profile=quick`.

## Local ISA Benchmark (`make bench`)

`make bench` runs a self-contained ArcFlare sweep (defaulting to `fashion-mnist-784-euclidean`) with ISA codegen verification via `objdump`:

<!-- doctest: skip runs the ISA benchmark launcher (full Release build, dataset download, long sweep); exercised by the benchmark workflow -->

```bash
make bench
make bench ISA=avx2 BENCH_ARGS='--jobs 4 --data-dir ./data'
python3 scripts/bench_isa.py --isa avx2 --check   # CPU probe only
python3 scripts/bench_isa.py --isa avx2 --dataset fashion-mnist-784-euclidean
```

- **Profiles**: `auto` (default), `avx2` (`haswell`), `avx512` (`icelake-server`), `neon` (`armv8-a+simd`), `non-simd`.
- **Requirements**: Python 3.10+, CMake, Make, C++23 GCC/Clang, HDF5 dev headers, GNU `objdump`, `taskset`, `numpy`, `h5py`, and `hnswlib`.
- **Outputs**: Published atomically to `build-bench-<isa>/results/<run-id>/<dataset>.{json,md}`.

## 10M Scale, Filtered, Streaming & OOD Benchmarks (Zen 5 AVX-512, `proart`)

| Track / Dataset                            | Setting                     |                Recall@10 |                       1T QPS |                          MT QPS | Notes                                         |
| ------------------------------------------ | --------------------------- | -----------------------: | ---------------------------: | ------------------------------: | --------------------------------------------- |
| `MSTuring-10M-clustered` (10M x 100D L2)   | Dense `ef=64`               |                   0.8239 |                   **21,807** |                     **328,714** | Build 244.05s, VmHWM 13.44 GB                 |
| `MSTuring-10M-clustered` (10M x 100D L2)   | Dense `ef=128`              |                   0.8897 |                   **13,406** |                     **181,577** | DRAM Multi-Pop `K=4`                          |
| `MSTuring-10M-clustered` (10M x 100D L2)   | Dense `ef=256`              |               **0.9332** |                    **7,545** |                     **105,051** |                                               |
| `MSTuring-10M-clustered` (10M Filtered)    | 1-tag `IdList` (`\|S\|=2K`) |               **1.0000** |                   **70,835** |                               — | Direct SIMD scan                              |
| `MSTuring-10M-clustered` (10M Filtered)    | Bitset `sel=90%` (`ef=128`) |               **0.9000** |                    **6,318** |                          10,018 | Inline `IntBeamPool` + Multi-Pop              |
| `YFCC-Images-1M` (1M x 1280D L2)           | Dense `ef=64 / 128 / 256`   | 0.9665 / 0.9765 / 0.9810 | **30,320 / 19,593 / 11,993** | **260,599 / 177,100 / 168,826** | PCA 256, Multi-Pop `K=3`                      |
| `yandex-200-cosine` (1M x 200D OOD)        | `SQ4U` `ef=64 / 128 / 256`  | 0.9397 / 0.9668 / 0.9814 |  **25,026 / 14,973 / 8,501** | **131,349 / 192,887 / 121,064** | `buildOod` 22.09s                             |
| `MSTuring` Streaming (`400K + 100K - 80K`) | `insertBatch` (parallel)    |                   0.6650 |                   **10,649** |                     **117,563** | **162,234 vec/s** insert, 42,926 ops/s remove |

## Part C — Big-ANN-Benchmarks Filtered Track (`yfcc-10M`, Zen 5 AVX-512)

Measured on `proart` (AMD Ryzen 9 9950X, 32 threads, Zen 5 AVX-512) using the official `big-ann-benchmarks` NeurIPS'23 `filter` track harness (`yfcc-10M`: 10,000,000 x 192D `uint8` CLIP embeddings, 100,000 1- or 2-tag filtered queries, `k=10`, best of 3 runs). Raw data is stored in [`bigann-filter-zen5-avx512/results.json`](benchmarks/bigann-filter-zen5-avx512/results.json) and plotted by [`generate_filter_chart.py`](benchmarks/bigann-filter-zen5-avx512/generate_filter_chart.py).

| Algorithm   | Best QPS (>= 0.90) | Best QPS (>= 0.95) | Best QPS (>= 0.99) | Max Recall@10 | Build Time |
| ----------- | -----------------: | -----------------: | -----------------: | ------------: | ---------: |
| `ArcFlare`  |        **315,900** |        **254,365** |                  — |        0.9858 |     392.5s |
| `FAISS`     |              9,506 |              3,883 |                  — |    **0.9861** |     636.2s |
| `ParlayIVF` |             68,603 |                  — |                  — |        0.9485 |          — |
| `PyANNS`    |             16,487 |                  — |                  — |        0.9107 |     597.8s |
| `CUFE`      |              6,920 |                  — |                  — |        0.9412 | **314.6s** |

- **#1 Filtered Throughput Across 0.90–0.986 Recall**: `ArcFlare` (`m=24, ef_construction=200, quantization=sq4u`, using compressed `TagIndex` + 64-bit Bloom tag signatures + 2-pass Vamana `TagSubGraph` with 64B-aligned `COLOC` adjacency+SQ4U packing + L1 `VisitedHashTable` + `G=2/4` batch query interleaving + contiguous small-tag SQ4U arena + heavy-tag bitsets + AVX2/AVX-512 sorted intersection) achieves **315,900 QPS** at `>= 0.90` Recall@10 (`0.9129` at `ef=32`, **4.60x** faster than `ParlayIVF` at `68,603 QPS`, **33.2x** faster than `FAISS`, **19.2x** faster than `PyANNS`, and **45.6x** faster than `CUFE`), **254,365 QPS** at `>= 0.95` Recall@10 (`0.9500` at `ef=64`, **65.5x** faster than `FAISS` at `3,883 QPS`), **106,586 QPS** at `0.9858` Recall@10 (`ef=384`, **29.7x** faster than `FAISS` at `0.9861` / `3,592 QPS`), and **362,000 QPS** at `ef=16`, while building **1.62x faster** than `FAISS` (`392.5s` vs `636.2s`).
- `ParlayIVF` (`IVF^2`, static multi-graph builder) places second at `>= 0.90` (`68,603 QPS` at `0.9036`, max `0.9485`), while `FAISS`, `PyANNS`, and `CUFE` use `IVF-SQ8` with binary signatures.

![yfcc-10M Filtered ANN Pareto](benchmarks/bigann-filter-zen5-avx512/yfcc-10M-filter.svg)
