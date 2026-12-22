# Official ANN-Benchmarks — Dedicated Zen 5 AVX-512

> [!NOTE]
> The SVGs and `results.json` in this directory reflect the latest 9-dataset low-noise Zen 5 AVX-512 evaluation. The tables below are from the earlier 4-dataset `.hdf5` archive; see [`../../benchmarks.md`](../../benchmarks.md) for the complete, current 9 ANN-Benchmarks + 14 VIBE tables and all 23 per-dataset Pareto charts.

Full [ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks) evaluation run on a dedicated bare-metal host comparing **ArcFlare** against **Glass**, **ScaNN**, and **HNSWlib** across four standard datasets in both **Single-Query (1T)** and **Batch (All Cores)** modes.

## Environment & Methodology

| Item                 | Specification                                                                                                         |
| -------------------- | --------------------------------------------------------------------------------------------------------------------- |
| CPU                  | AMD RYZEN AI MAX+ 395 w/ Radeon 8060S (Zen 5, 16 cores / 32 threads, 64 MiB L3, AVX-512)                              |
| Memory               | 121 GiB                                                                                                               |
| Kernel               | Linux `7.3.8-zen1`                                                                                                    |
| Harness              | Official `ann-benchmarks` `run.py --parallelism 1 --count 10 --runs 3 --timeout 3600` (with `--batch` for batch mode) |
| Metric               | `Recall@10` with official ANN-Benchmarks epsilon `1e-3` (`dist <= d_10 + 1e-3`), `QPS = 1.0 / best_search_time`       |
| Total Results Parsed | `2,532` `.hdf5` result files (`results.json`)                                                                         |

> [!NOTE]
>
> - **`NGT-qg`**: Excluded after 31/31 parameter configurations failed inside the Docker container with `FlatObjectRepository: cannot reserve the region. size=67108864 errno=12(Cannot allocate memory)`.
> - **`Glass --batch`**: All 198 batch configurations completed and are recorded in `results.json`, but returned `neighbors = [-1, ...]` / `distances = [inf, ...]` (`recall = 0.0`) due to an upstream `ann-benchmarks` `glass` batch bug. Single-Query (`1T`) `glass` completed normally.

## Summary (QPS & ArcFlare Speedup vs Best Competitor)

| Dataset                       | Mode  | >= 0.90 Recall (ArcFlare / Best)          | >= 0.95 Recall (ArcFlare / Best)          | >= 0.99 Recall (ArcFlare / Best)          |
| ----------------------------- | ----- | ----------------------------------------- | ----------------------------------------- | ----------------------------------------- |
| `fashion-mnist-784-euclidean` | 1T    | **98,568** vs 79,009 (`1.25x` Glass)      | **98,568** vs 56,995 (`1.73x` Glass)      | **65,237** vs 37,059 (`1.76x` Glass)      |
| `fashion-mnist-784-euclidean` | Batch | **1,658,877** vs 153,255 (`10.82x` ScaNN) | **1,508,363** vs 153,255 (`9.84x` ScaNN)  | **1,315,736** vs 107,631 (`12.23x` ScaNN) |
| `lastfm-64-dot`               | 1T    | **121,848** vs 100,838 (`1.21x` Glass)    | **93,308** vs 67,683 (`1.38x` Glass)      | **45,371** vs 29,321 (`1.55x` Glass)      |
| `lastfm-64-dot`               | Batch | **2,392,643** vs 175,987 (`13.60x` ScaNN) | **1,635,372** vs 159,096 (`10.28x` ScaNN) | **753,347** vs 112,368 (`6.70x` ScaNN)    |
| `glove-25-angular`            | 1T    | **79,592** vs 65,196 (`1.22x` ScaNN)      | **56,294** vs 44,916 (`1.25x` ScaNN)      | **32,805** vs 18,079 (`1.81x` ScaNN)      |
| `glove-25-angular`            | Batch | **1,638,080** vs 170,009 (`9.64x` ScaNN)  | **1,214,930** vs 161,230 (`7.54x` ScaNN)  | **701,318** vs 106,287 (`6.60x` ScaNN)    |
| `sift-128-euclidean`          | 1T    | **50,383** vs 38,072 (`1.32x` Glass)      | **46,364** vs 28,567 (`1.62x` Glass)      | **15,505** vs 11,526 (`1.35x` Glass)      |
| `sift-128-euclidean`          | Batch | **976,805** vs 111,005 (`8.80x` ScaNN)    | **763,837** vs 97,084 (`7.87x` ScaNN)     | **259,247** vs 73,430 (`3.53x` ScaNN)     |

---

## Per-Dataset Pareto Charts & Breakdown

### `fashion-mnist-784-euclidean` (60,000 train / 10,000 test, 784D)

![fashion-mnist-784-euclidean Pareto](fashion-mnist-784-euclidean.svg)

| Mode  | Threshold |  ArcFlare QPS | Glass QPS | ScaNN QPS | HNSWlib QPS |       Speedup vs Best |
| ----- | --------- | ------------: | --------: | --------: | ----------: | --------------------: |
| 1T    | >= 0.90   |    **98,568** |    79,009 |    38,564 |      20,230 |  **1.25x** (vs Glass) |
| 1T    | >= 0.95   |    **98,568** |    56,995 |    34,759 |      16,640 |  **1.73x** (vs Glass) |
| 1T    | >= 0.99   |    **65,237** |    37,059 |    20,417 |       8,230 |  **1.76x** (vs Glass) |
| Batch | >= 0.90   | **1,658,877** |         — |   153,255 |      87,475 | **10.82x** (vs ScaNN) |
| Batch | >= 0.95   | **1,508,363** |         — |   153,255 |      79,408 |  **9.84x** (vs ScaNN) |
| Batch | >= 0.99   | **1,315,736** |         — |   107,631 |      59,095 | **12.23x** (vs ScaNN) |

### `lastfm-64-dot` (292,385 train / 50,000 test, 65D)

![lastfm-64-dot Pareto](lastfm-64-dot.svg)

| Mode  | Threshold |  ArcFlare QPS | Glass QPS | ScaNN QPS | HNSWlib QPS |       Speedup vs Best |
| ----- | --------- | ------------: | --------: | --------: | ----------: | --------------------: |
| 1T    | >= 0.90   |   **121,848** |   100,838 |    53,118 |      46,228 |  **1.21x** (vs Glass) |
| 1T    | >= 0.95   |    **93,308** |    67,683 |    45,324 |      18,973 |  **1.38x** (vs Glass) |
| 1T    | >= 0.99   |    **45,371** |    29,321 |    21,564 |           — |  **1.55x** (vs Glass) |
| Batch | >= 0.90   | **2,392,643** |         — |   175,987 |     104,195 | **13.60x** (vs ScaNN) |
| Batch | >= 0.95   | **1,635,372** |         — |   159,096 |      86,308 | **10.28x** (vs ScaNN) |
| Batch | >= 0.99   |   **753,347** |         — |   112,368 |           — |  **6.70x** (vs ScaNN) |

### `glove-25-angular` (1,183,514 train / 10,000 test, 25D)

![glove-25-angular Pareto](glove-25-angular.svg)

| Mode  | Threshold |  ArcFlare QPS | Glass QPS | ScaNN QPS | HNSWlib QPS |      Speedup vs Best |
| ----- | --------- | ------------: | --------: | --------: | ----------: | -------------------: |
| 1T    | >= 0.90   |    **79,592** |    50,227 |    65,196 |      15,540 | **1.22x** (vs ScaNN) |
| 1T    | >= 0.95   |    **56,294** |    35,570 |    44,916 |       8,652 | **1.25x** (vs ScaNN) |
| 1T    | >= 0.99   |    **32,805** |    15,486 |    18,079 |       3,876 | **1.81x** (vs ScaNN) |
| Batch | >= 0.90   | **1,638,080** |         — |   170,009 |      83,177 | **9.64x** (vs ScaNN) |
| Batch | >= 0.95   | **1,214,930** |         — |   161,230 |      70,750 | **7.54x** (vs ScaNN) |
| Batch | >= 0.99   |   **701,318** |         — |   106,287 |      58,217 | **6.60x** (vs ScaNN) |

### `sift-128-euclidean` (1,000,000 train / 10,000 test, 128D)

![sift-128-euclidean Pareto](sift-128-euclidean.svg)

| Mode  | Threshold | ArcFlare QPS | Glass QPS | ScaNN QPS | HNSWlib QPS |      Speedup vs Best |
| ----- | --------- | -----------: | --------: | --------: | ----------: | -------------------: |
| 1T    | >= 0.90   |   **50,383** |    38,072 |    20,779 |      15,494 | **1.32x** (vs Glass) |
| 1T    | >= 0.95   |   **46,364** |    28,567 |    14,495 |      10,962 | **1.62x** (vs Glass) |
| 1T    | >= 0.99   |   **15,505** |    11,526 |     7,513 |       5,138 | **1.35x** (vs Glass) |
| Batch | >= 0.90   |  **976,805** |         — |   111,005 |      72,095 | **8.80x** (vs ScaNN) |
| Batch | >= 0.95   |  **763,837** |         — |    97,084 |      64,821 | **7.87x** (vs ScaNN) |
| Batch | >= 0.99   |  **259,247** |         — |    73,430 |      40,048 | **3.53x** (vs ScaNN) |

## Reproducing Charts

<!-- doctest: skip regenerates benchmark SVGs from committed results.json -->

```bash
python3 docs/benchmarks/ann-benchmarks-zen5-avx512/generate_charts.py
```
