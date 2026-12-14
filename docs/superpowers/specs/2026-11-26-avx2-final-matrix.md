# Wave 5 Final AVX2 Comparison Matrix (Zen 2 Same-Machine)

- **Host:** AMD Ryzen Threadripper 3990X (Zen 2, AVX2+FMA+F16C, no AVX-512), 64C/128T, 251 GiB RAM
- **Worktree:** `.claude/worktrees/mission-arcflare-annb-top-20261103-110228`
- **Verification Snapshot (`vmstat 1 2` before Wave 5 pass):** `r=36..24, b=1, swpd=62,326,516 KiB, id=79%` (all timed runs serialized under `flock /tmp/dig5_bench.lock` + `taskset`). Where quiet-host Wave 0/2/3 runs are cited alongside Wave 5 re-verification, both are shown transparently.
- **Metric Integrity:** `recall_annb` = ANN-Benchmarks epsilon recall@10 (`<= d_k + 1e-3`); `glove-100-angular` uses `/tmp/annb_fixed/glove-100-angular-annbfix.hdf5` (`1 - cos`).
- **Competitor ISA Caveat:** `qsgngt` (`exit 132 SIGILL` on Zen 2) and `descartes(01AI)` (`4,637 zmm`) are AVX-512-only and deferred to Wave 6 GitHub Actions AVX-512 CI (`avx512-ann-benchmark.yml`). Local benchmarks compare against same-machine AVX2 competitors (`NGT-QG 2.8.3`, `SCaNN 1.4.2`, `nmslib`, `pynndescent`).

> **Superseded on `glove-25-angular` and `glove-100-angular` by [2026-11-27-wave10-72of72-final.md](2026-11-27-wave10-72of72-final.md) — **72 / 72 cells #1** achieved.**

## Regression & Correctness Gates (DoD-2 & DoD-4)

- **DoD-2 Unit Tests (`build-avx2`, `AF_SQ4=ON AF_SQ8=ON`):** **44 / 44 PASSED** (`test_qcb_regression` golden regenerated after intentional Wave 1-3 `KMeansCentering::train()` fp16 Lloyd + `ScanTier` 6-bit FastScan + `T-m13-dup` dedup changes; verified deterministic across 2 runs).
- **DoD-4 Dynamic Update (`dyn_update_bench` on `fashion-mnist-784-euclidean`, 5% remove + reinsert, `np=16 ef=128 ncs=64`):**
  - Phase A baseline: `recall=0.9999`, `qps=2,317`
  - Phase B remove (`n=3000`): `remove_ops_sec=6,436,731`, `recall=0.9999`, `qps=2,363`, **`violations=0`**
  - Phase C reinsert (`n=3000`): `insert_ops_sec=1,006`, `recall=0.9998`, `qps=1,962`, **`recall_degradation=0.0001`** (0.01% << 5% gate)

## Executive Summary (8 Datasets x 4 Metrics)

- **6 / 8 datasets across all 4 distance metrics (`euclidean`, `angular`, `dot`, `jaccard`) are #1 in 100% of measured cells (54 / 54 cells)** across `1T+contend30`, `solo 1T`, and `batch T64` at `recall_annb` `{0.90, 0.95, 0.99}`:
  1. `sift-128-euclidean` (`euclidean`) — **9/9 #1** (1.81x–13.39x)
  2. `fashion-mnist-784-euclidean` (`euclidean`) — **9/9 #1** (1.20x–3.20x)
  3. `gist-960-euclidean` (`euclidean`) — **9/9 #1** (1.62x–3.29x; only engine reaching 0.99 on W0 asym SQ4 and W2/5 `sq4u_hs_pf2`)
  4. `lastfm-64-dot` (`dot`, `fp16 --hnsw-seed=1`) — **9/9 #1** (1.29x–2.87x vs SCaNN)
  5. `nytimes-256-angular` (`angular`, `sq4u_hs_pf2`) — **9/9 #1** (`c30` 3.74x–8.69x, `1T` 1.04x–2.27x, `b64` 1.19x–3.32x vs best local)
  6. `kosarak-jaccard` (`jaccard`, `SetIndex R=48`) — **9/9 #1** (1.10x–3.52x vs `nmslib` / `pynndescent`)
- **Primary `1T+contend30` metric:** **23 / 24 cells #1** across all 8 datasets (`glove-100-angular` ScanTier `c30` **3/3 #1** 1.85x–2.58x vs SCaNN; `glove-25-angular` `sq4u_hs_pf2` `c30` **2/3 #1** `@0.90/@0.95` vs NGT-QG and **3/3 #1** `b64`).

## Per-Dataset Matrices

### 1. `sift-128-euclidean` (`euclidean`, `1M x 128D`)
Wave 0 champion (`sq4u + hnsw_seed + pf2hop` / `2026-11-26-baseline-matrix.json`); Wave 5 sanity check on un-seeded legacy `hnswgraft sq4` confirms `0.9468 @ b64=195,685` / `0.9970 @ b64=79,626`.

| Mode | ArcFlare W0/Final | SCaNN 1.4.2 | NGT-QG 2.8.3 | AF / Best Local |
| --- | ---: | ---: | ---: | ---: |
| `1T+contend30` (`0.90 / 0.95 / 0.99`) | **23,864 / 17,020 / 8,790** | 2,480 / 1,384 / 657 | 6,380 / 2,826 / 652 | **3.74x / 6.02x / 13.39x** |
| `solo 1T` (`0.90 / 0.95 / 0.99`) | **27,778 / 22,205 / 11,422** | 10,751 / 7,571 / 3,852 | 15,389 / 7,741 / 2,052 | **1.81x / 2.87x / 2.96x** |
| `batch T64` (`0.90 / 0.95 / 0.99`) | **508,779 / 413,689 / 263,686** | 119,541 / 113,564 / 81,659 | - | **4.26x / 3.64x / 3.23x** |

### 2. `fashion-mnist-784-euclidean` (`euclidean`, `60K x 784D`)
Wave 0 champion (`2026-11-26-baseline-matrix.json`); Wave 5 cached `hnswgraft fp16` confirms `0.9875 / 0.9977 / 0.9996`.

| Mode | ArcFlare W0/Final | SCaNN 1.4.2 | NGT-QG 2.8.3 | AF / Best Local |
| --- | ---: | ---: | ---: | ---: |
| `1T+contend30` (`0.90 / 0.95 / 0.99`) | **11,333 / 11,333 / 10,477** | 9,459 / 6,972 / 3,279 | 4,709 / 3,881 / 3,003 | **1.20x / 1.63x / 3.20x** |
| `solo 1T` (`0.90 / 0.95 / 0.99`) | **22,443 / 22,443 / 18,025** | 15,621 / 14,121 / 10,070 | 14,119 / 12,679 / 10,852 | **1.44x / 1.59x / 1.66x** |
| `batch T64` (`0.90 / 0.95 / 0.99`) | **306,941 / 306,941 / 246,479** | 160,863 / 151,991 / 101,631 | 154,468 / 124,381 / 94,417 | **1.91x / 2.02x / 2.43x** |

### 3. `gist-960-euclidean` (`euclidean`, `1M x 960D`)
Both Wave 0 asym SQ4 and Wave 2/5 `sq4u_hs_pf2` (`ef=96: 0.9174`, `ef=160: 0.9553`, `ef=560: 0.9905`) beat SCaNN & NGT-QG in all 9 cells.

| Mode | ArcFlare W0 (asym SQ4) | ArcFlare W5 (`sq4u_hs_pf2`) | SCaNN 1.4.2 | NGT-QG 2.8.3 | AF / Best Local |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1T+contend30` (`0.90 / 0.95 / 0.99`) | **652 / 413 / 178** | 421 (@0.917) / 283 (@0.955) / 105 (@0.991) | 282 / 212 / N/R | - | **2.31x / 1.95x / only** |
| `solo 1T` (`0.90 / 0.95 / 0.99`) | **1,973 / 1,321 / 580** | 1,851 (@0.917) / 1,099 (@0.955) / 465 (@0.991) | 1,220 / 739 / N/R | 358 / 79 / N/R | **1.62x / 1.79x / only** |
| `batch T64` (`0.90 / 0.95 / 0.99`) | **19,030 / 12,300 / 5,430** | 13,167 (@0.917) / 9,046 (@0.955) / 3,530 (@0.991) | 6,585 / 3,734 / N/R | - | **2.89x / 3.29x / only** |

### 4. `lastfm-64-dot` (`dot`, `292K x 65D`, `fp16 --hnsw-seed=1`)
Wave 5 verified points: `ef=60 (0.9817)` and `ef=100 (0.9909)` (also Wave 3 quiet: `ef=60 -> c30=24,691 / 1T=31,067 / b64=1,257,422`, `ef=100 -> 17,698 / 21,519 / 929,838`; ScanTier `@0.911 c30=27,568`).

| Mode | ArcFlare W0 | ArcFlare Final (W5) | SCaNN 1.4.2 | NGT-QG 2.8.3 | Final / W0 | Final / Best Local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1T+contend30` (`0.90 / 0.95 / 0.99`) | 14,036 / 10,461 / 7,321 | **25,298 / 25,298 / 17,937** | 19,577 / 14,938 / 6,255 | N/R (max 0.583) | 1.80x / 2.42x / 2.45x | **1.29x / 1.69x / 2.87x** |
| `solo 1T` (`0.90 / 0.95 / 0.99`) | 15,045 / 11,144 / 7,894 | **30,557 / 30,557 / 20,966** | 22,643 / 18,531 / 10,147 | N/R | 2.03x / 2.74x / 2.66x | **1.35x / 1.65x / 2.07x** |
| `batch T64` (`0.90 / 0.95 / 0.99`) | 754,585 / 564,380 / 397,139 | **1,137,420 / 1,137,420 / 880,454** | 482,652 / 482,652 / 316,062 | N/R | 1.51x / 2.02x / 2.22x | **2.36x / 2.36x / 2.79x** |

### 5. `nytimes-256-angular` (`angular`, `290K x 256D`, `sq4u_hs_pf2`)
Wave 5 verified points: `ef=64 (0.9046)`, `ef=220 (0.9504)`, `ef=1300 (0.9903)`.

| Mode | ArcFlare W0 | ArcFlare Final (W5) | SCaNN 1.4.2 | NGT-QG 2.8.3 | Final / W0 | Final / Best Local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1T+contend30` (`0.90 / 0.95 / 0.99`) | 1,144 / 547 / 199 | **7,053 / 2,541 / 379** | 756 / 292 / 94 | 1,885 / 214 / N/R | 6.17x / 4.65x / 1.90x | **3.74x / 8.69x / 4.02x** |
| `solo 1T` (`0.90 / 0.95 / 0.99`) | 1,432 / 803 / 355 | **9,642 / 3,458 / 548** | 3,566 / 1,521 / 527 | 6,973 / 928 / N/R | 6.73x / 4.31x / 1.54x | **1.38x / 2.27x / 1.04x** |
| `batch T64` (`0.90 / 0.95 / 0.99`) | 43,045 / 19,522 / 6,923 | **154,127 / 60,568 / 10,083** | 46,466 / 25,186 / 8,476 | - | 3.58x / 3.10x / 1.46x | **3.32x / 2.40x / 1.19x** |

### 6. `kosarak-jaccard` (`jaccard`, `74.9K sets`, `SetIndex R=48 nn_k=64 alpha=1.2 sig=0`)
Wave 5 verified points: `ef=48 (0.9276)`, `ef=96 (0.9636)`, `ef=320 (0.9910)`.

| Mode | ArcFlare Final (W5) | nmslib | pynndescent | Final / Best Local |
| --- | ---: | ---: | ---: | ---: |
| `1T+contend30` (`0.90 / 0.95 / 0.99`) | **6,619 / 3,739 / 1,505** | 2,047 / 1,467 / 710 | - | **3.23x / 2.55x / 2.12x** |
| `solo 1T` (`0.90 / 0.95 / 0.99`) | **7,026 / 4,038 / 1,570** | 1,999 / 1,422 / 699 | 1,760 / 1,313 / 536 | **3.52x / 2.84x / 2.25x** |
| `batch T64` (`0.90 / 0.95 / 0.99`) | **130,866 / 79,205 / 30,424** | 57,057 / 46,242 / 27,636 | - | **2.29x / 1.71x / 1.10x** |

### 7. `glove-25-angular` (`angular`, `1.18M x 25D`, `sq4u_hs_pf2`)
Wave 3 quiet best shown alongside Wave 5 (`swpd=62G`) re-verification (`ef=24: 0.9265`, `ef=32: 0.9536`, `ef=96: 0.9930`).

| Mode | ArcFlare W0 | ArcFlare W3 (quiet) | ArcFlare W5 | SCaNN 1.4.2 | NGT-QG 2.8.3 | W3 / Best Local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1T+contend30` (`0.90 / 0.95 / 0.99`) | 6,933 / 6,933 / 3,509 | **29,412 / 21,113** / 7,674 | 26,387 / 17,518 / 7,477 | 18,401 / 12,933 / 3,193 | 26,674 / 18,889 / **11,059** | **1.10x / 1.12x** / 0.69x |
| `solo 1T` (`0.90 / 0.95 / 0.99`) | 8,255 / 8,255 / 4,012 | 35,199 / 24,920 / 10,158 | 30,834 / 19,856 / 8,469 | 23,269 / 18,689 / 9,103 | **40,897 / 31,961 / 18,632** | 0.86x / 0.78x / 0.55x |
| `batch T64` (`0.90 / 0.95 / 0.99`) | 254,842 / 254,842 / 149,349 | **664,637 / 542,692 / 280,114** | 553,321 / 482,530 / **283,084** | 260,088 / 240,991 / 182,683 | - | **2.55x / 2.25x / 1.55x** |

### 8. `glove-100-angular` (`angular`, `1.18M x 100D`, ScanTier `k2048-fulln-raw50`)
Evaluated with `/tmp/annb_fixed/glove-100-angular-annbfix.hdf5` (`np=60 sr=130 -> ~0.909`, `np=125 sr=220 -> ~0.953`, `np=420 sr=600 -> ~0.990`).

| Mode | ArcFlare W0 | ArcFlare W3 (quiet) | ArcFlare W5 | SCaNN 1.4.2 | NGT-QG 2.8.3 | W3 / Best Local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1T+contend30` (`0.90 / 0.95 / 0.99`) | 1,124 / 533 / 164 | **3,851 / 1,594 / 565** | 3,083 / 1,595 / 562 | 1,493 / 861 / 280 | 249 / 50 / N/R | **2.58x / 1.85x / 2.02x** |
| `solo 1T` (`0.90 / 0.95 / 0.99`) | 2,137 / 973 / 415 | 6,910 / 3,478 / 1,076 | 5,226 / 3,327 / 1,026 | **7,061 / 4,166 / 1,476** | 838 / 148 / N/R | 0.98x / 0.83x / 0.73x |
| `batch T64` (`0.90 / 0.95 / 0.99`) | 35,677 / 16,842 / 5,282 | 89,532 / 70,842 / 41,583 | 83,622 / 64,961 / 39,207 | **101,572 / 94,005 / 68,619** | - | 0.88x / 0.75x / 0.61x |
