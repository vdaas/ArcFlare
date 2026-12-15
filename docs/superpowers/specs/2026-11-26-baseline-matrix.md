# Wave 0 Baseline Comparison Matrix (Zen 2 AVX2 Same-Machine)

- **Host:** AMD Ryzen Threadripper 3990X (Zen 2, AVX2+FMA, no AVX-512), 64C/128T, 251 GiB RAM
- **Metric integrity:** `recall_annb` = exact ANN-Benchmarks epsilon recall@10 (`<= d_k + 1e-3`); `glove-100-angular` uses `/tmp/annb_fixed/glove-100-angular-annbfix.hdf5` (`1 - cos`).
- **Competitor ISA caveat:** `qsgngt` (exits 132 SIGILL on Zen 2) and `descartes(01AI)` (4,637 zmm) are AVX-512-only; local benchmarks compare against same-machine AVX2 competitors (`NGT-QG 2.8.3`, `SCaNN 1.4.2`, `nmslib`, `pynndescent`).
- **NGT-QG notes:** `nytimes-256-angular`, `glove-100-angular`, `gist-960-euclidean` built with `ANNG -E20` -> `ONNG -E64 -o64 -i120` (all other datasets `-E100`); `nytimes-256` replaces 239 zero-norm vectors with unit vectors for NGT indexing; `lastfm-64-dot` unit-normalized `-D2`; `batch64` skipped when `64 * single_proc_RSS > 150 GiB`; `gist-960` `c30` timed out at `single-proc RSS ~ 25.5 GiB`.

## sift-128-euclidean (`euclidean`, `1M x 128D`)

### 1T+contend30

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9989 | 23,864 | 17,020 | 8,790.4 |
| SCaNN 1.4.2 | 0.9999 | 2,479.5 | 1,383.5 | 656.7 |
| NGT-QG 2.8.3 | 0.9996 | 6,380.0 | 2,826.1 | 651.5 |
| **AF / Best Local** | - | **3.74x** | **6.02x** | **13.39x** |

### solo 1T

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9989 | 27,778 | 22,205 | 11,422 |
| SCaNN 1.4.2 | 0.9999 | 10,751 | 7,571.2 | 3,852.4 |
| NGT-QG 2.8.3 | 0.9996 | 15,389 | 7,741.4 | 2,052.2 |
| **AF / Best Local** | - | **1.81x** | **2.87x** | **2.96x** |

### batch T64

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9989 | 508,779 | 413,689 | 263,686 |
| SCaNN 1.4.2 | 0.9999 | 119,541 | 113,564 | 81,659 |
| NGT-QG 2.8.3 | - | - | - | - |
| **AF / Best Local** | - | **4.26x** | **3.64x** | **3.23x** |

## fashion-mnist-784-euclidean (`euclidean`, `60K x 784D`)

### 1T+contend30

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9995 | 11,333 | 11,333 | 10,477 |
| SCaNN 1.4.2 | 0.9999 | 9,458.6 | 6,971.9 | 3,279.1 |
| NGT-QG 2.8.3 | 1.0000 | 4,709.0 | 3,880.7 | 3,003.2 |
| **AF / Best Local** | - | **1.20x** | **1.63x** | **3.20x** |

### solo 1T

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9995 | 22,443 | 22,443 | 18,025 |
| SCaNN 1.4.2 | 0.9999 | 15,621 | 14,121 | 10,070 |
| NGT-QG 2.8.3 | 1.0000 | 14,119 | 12,679 | 10,852 |
| **AF / Best Local** | - | **1.44x** | **1.59x** | **1.66x** |

### batch T64

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9995 | 306,941 | 306,941 | 246,479 |
| SCaNN 1.4.2 | 0.9999 | 160,863 | 151,991 | 101,631 |
| NGT-QG 2.8.3 | 1.0000 | 154,468 | 124,381 | 94,417 |
| **AF / Best Local** | - | **1.91x** | **2.02x** | **2.43x** |

## gist-960-euclidean (`euclidean`, `1M x 960D`)

### 1T+contend30

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9952 | 651.6 | 412.6 | 177.7 |
| SCaNN 1.4.2 | 0.9837 | 282.1 | 212.1 | N/R (max 0.984) |
| NGT-QG 2.8.3 | - | - | - | - |
| **AF / Best Local** | - | **2.31x** | **1.95x** | **-** |

### solo 1T

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9952 | 1,972.7 | 1,321.2 | 579.8 |
| SCaNN 1.4.2 | 0.9837 | 1,220.1 | 739.4 | N/R (max 0.984) |
| NGT-QG 2.8.3 | 0.9504 | 357.9 | 79.48 | N/R (max 0.950) |
| **AF / Best Local** | - | **1.62x** | **1.79x** | **-** |

### batch T64

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9952 | 19,030 | 12,300 | 5,430.4 |
| SCaNN 1.4.2 | 0.9837 | 6,584.8 | 3,733.6 | N/R (max 0.984) |
| NGT-QG 2.8.3 | - | - | - | - |
| **AF / Best Local** | - | **2.89x** | **3.29x** | **-** |

## glove-100-angular (`angular (d^2/2 fixed GT)`, `1.18M x 100D`)

### 1T+contend30

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9911 | 1,124.4 | 533.0 | 163.6 |
| SCaNN 1.4.2 | 0.9985 | 1,492.6 | 860.5 | 280.0 |
| NGT-QG 2.8.3 | 0.9535 | 248.5 | 49.50 | N/R (max 0.954) |
| **AF / Best Local** | - | **0.75x** | **0.62x** | **0.58x** |

### solo 1T

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9911 | 2,136.6 | 972.9 | 414.9 |
| SCaNN 1.4.2 | 0.9985 | 7,060.9 | 4,166.0 | 1,475.6 |
| NGT-QG 2.8.3 | 0.9535 | 838.4 | 148.2 | N/R (max 0.954) |
| **AF / Best Local** | - | **0.30x** | **0.23x** | **0.28x** |

### batch T64

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9911 | 35,677 | 16,842 | 5,281.7 |
| SCaNN 1.4.2 | 0.9985 | 101,572 | 94,005 | 68,619 |
| NGT-QG 2.8.3 | - | - | - | - |
| **AF / Best Local** | - | **0.35x** | **0.18x** | **0.08x** |

## glove-25-angular (`angular`, `1.18M x 25D`)

### 1T+contend30

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9975 | 6,933.0 | 6,933.0 | 3,508.5 |
| SCaNN 1.4.2 | 0.9998 | 18,401 | 12,933 | 3,193.4 |
| NGT-QG 2.8.3 | 0.9993 | 26,674 | 18,889 | 11,059 |
| **AF / Best Local** | - | **0.26x** | **0.37x** | **0.32x** |

### solo 1T

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9975 | 8,255.0 | 8,255.0 | 4,012.1 |
| SCaNN 1.4.2 | 0.9998 | 23,269 | 18,689 | 9,103.2 |
| NGT-QG 2.8.3 | 0.9993 | 40,897 | 31,961 | 18,632 |
| **AF / Best Local** | - | **0.20x** | **0.26x** | **0.22x** |

### batch T64

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9975 | 254,842 | 254,842 | 149,349 |
| SCaNN 1.4.2 | 0.9998 | 260,088 | 240,991 | 182,683 |
| NGT-QG 2.8.3 | - | - | - | - |
| **AF / Best Local** | - | **0.98x** | **1.06x** | **0.82x** |

## nytimes-256-angular (`angular`, `290K x 256D`)

### 1T+contend30

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9926 | 1,143.9 | 546.8 | 198.9 |
| SCaNN 1.4.2 | 0.9957 | 755.8 | 292.3 | 94.30 |
| NGT-QG 2.8.3 | 0.9778 | 1,884.8 | 214.0 | N/R (max 0.978) |
| **AF / Best Local** | - | **0.61x** | **1.87x** | **2.11x** |

### solo 1T

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9926 | 1,432.0 | 803.0 | 355.0 |
| SCaNN 1.4.2 | 0.9957 | 3,566.2 | 1,521.4 | 527.4 |
| NGT-QG 2.8.3 | 0.9778 | 6,972.6 | 927.9 | N/R (max 0.978) |
| **AF / Best Local** | - | **0.21x** | **0.53x** | **0.67x** |

### batch T64

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9926 | 43,045 | 19,522 | 6,923.3 |
| SCaNN 1.4.2 | 0.9957 | 46,466 | 25,186 | 8,475.7 |
| NGT-QG 2.8.3 | - | - | - | - |
| **AF / Best Local** | - | **0.93x** | **0.78x** | **0.82x** |

## lastfm-64-dot (`dot (65D angular transform)`, `292K x 65D`)

### 1T+contend30

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9999 | 14,036 | 10,461 | 7,321.4 |
| SCaNN 1.4.2 | 0.9998 | 19,577 | 14,938 | 6,255.2 |
| NGT-QG 2.8.3 | 0.5833 | N/R (max 0.583) | N/R (max 0.583) | N/R (max 0.583) |
| **AF / Best Local** | - | **0.72x** | **0.70x** | **1.17x** |

### solo 1T

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9999 | 15,045 | 11,144 | 7,894.4 |
| SCaNN 1.4.2 | 0.9998 | 22,643 | 18,531 | 10,147 |
| NGT-QG 2.8.3 | 0.5833 | N/R (max 0.583) | N/R (max 0.583) | N/R (max 0.583) |
| **AF / Best Local** | - | **0.66x** | **0.60x** | **0.78x** |

### batch T64

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9999 | 754,585 | 564,380 | 397,139 |
| SCaNN 1.4.2 | 0.9998 | 482,652 | 482,652 | 316,062 |
| NGT-QG 2.8.3 | 0.5833 | N/R (max 0.583) | N/R (max 0.583) | N/R (max 0.583) |
| **AF / Best Local** | - | **1.56x** | **1.17x** | **1.26x** |

## kosarak-jaccard (`jaccard (set)`, `74.9K sets`)

### 1T+contend30

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9944 | 7,292.6 | 4,811.6 | 1,445.0 |
| nmslib | 0.9998 | 2,046.5 | 1,466.5 | 709.9 |
| pynndescent | - | - | - | - |
| **AF / Best Local** | - | **3.56x** | **3.28x** | **2.04x** |

### solo 1T

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | 0.9944 | 7,564.7 | 5,021.8 | 1,517.6 |
| nmslib | 0.9998 | 1,998.6 | 1,421.6 | 698.5 |
| pynndescent | 0.9992 | 1,760.4 | 1,313.3 | 536.4 |
| **AF / Best Local** | - | **3.78x** | **3.53x** | **2.17x** |

### batch T64

| Engine | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |
| --- | ---: | ---: | ---: | ---: |
| ArcFlare (baseline) | - | - | - | - |
| nmslib | 0.9998 | 57,057 | 46,242 | 27,636 |
| pynndescent | - | - | - | - |
| **AF / Best Local** | - | **-** | **-** | **-** |

