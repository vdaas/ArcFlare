# Benchmarks

## Dedicated Zen 5 AVX-512 Low-Noise Evaluation

Evaluated on a dedicated **AMD Ryzen AI MAX+ 395** host (`proart`: Zen 5 AVX-512, 16 cores / 32 threads, 64 MiB L3, 121 GiB RAM, `performance` governor/EPP, Linux `7.3.8-zen1`).

### Methodology & Open-Source Top-5/6 Note

- **Low-Noise Serial Execution**: All benchmarks ran strictly serially under `low_noise.sh setup` / `restore` (CPU governor `performance`, EPP `performance`, isolated single-thread pinned to `core 2` for `1T`, all cores for `Batch`).
- **Competitor Selection**: Each suite evaluates ArcFlare (`m=24, ef_construction=200` defaults unless sweep-tuned) against the **Open-Source Top-5/6** engines for that benchmark category:
  - **Suite A (ANN-Benchmarks, 10 Datasets, `Recall@10`, `epsilon = 1e-3`)**: `ArcFlare`, `Glass`, `ScaNN`, `FAISS-HNSW`, `Descartes`, `HNSWlib`, plus `ArcFlare-SetIndex` on `kosarak-jaccard` (`PyNNDescent` lacks sparse CSR Jaccard support). `Glass` Batch is omitted due to an upstream `ann-benchmarks` adapter bug (`glass_batch_broken`). `NGT-QG` (`qg_ngt`) was blocked by host `vm.overcommit_memory=2` (`errno=12`); `DEGlib` (`deglib==0.3.3`) hit an upstream `ann-benchmarks` adapter incompatibility; `glove-200-angular` (`faiss_hnsw`, `hnswlib`, `descartes`) hit the 2400s per-run timeout.
  - **Suite B (VIBE, 25 Datasets, `Recall@100`, `1T`)**: Evaluated `ArcFlare`, `DEG-QG`, `RiNND-SQ`, `PyNNDescent-SQ`, `LoRANN`, `Glass`, and `PAG` across all 25 datasets; `ArcFlare` completed **25/25** datasets at **`>= 0.99` Recall** with **0 losses at `0.85..0.99`** (median `1.33x`, max `23.01x`; 3 low-recall cells remain at `0.83/0.84` vs `DEG-QG`: `agnews-mxbai-1024-euclidean @0.84` `0.95x`, `inaturalist-resnet-2048-cosine @0.83` `0.93x` / `@0.84` `0.90x`) including all 4 ultra-scale 8.8M–21M datasets inside the 108 GiB cap. For additional reference baselines (`RoarGraph`, `SVS`, `ScaNN`, `FAISS`), records measured on the exact same `proart` environment and datasets are included in [`vibe-zen5-avx512/results.json`](benchmarks/vibe-zen5-avx512/results.json) (tagged `provenance: historical_same_env_proart`).
  - **Suite C (Big-ANN / NeurIPS'23, `Recall@10`)**: All 4 tracks — **Filter** (`yfcc-10M`), **Sparse** (`sparse-1M`), **Streaming** (`msturing-10M-clustered`), and **OOD** (`text2image-10M`, **BLOCKED**: `storage.yandexcloud.net` unreachable from `proart`).

---

## Suite A: ANN-Benchmarks (10 Datasets, 1T & Batch)

Raw merged data: [`benchmarks/ann-benchmarks-zen5-avx512/results.json`](benchmarks/ann-benchmarks-zen5-avx512/results.json). See also the earlier 4-dataset `.hdf5` archive note in [`benchmarks/ann-benchmarks-zen5-avx512/README.md`](benchmarks/ann-benchmarks-zen5-avx512/README.md).

| Dataset                       | Mode  | >= 0.90 Recall (QPS)              | >= 0.95 Recall (QPS)             | >= 0.99 Recall (QPS)               |
| ----------------------------- | ----- | --------------------------------- | -------------------------------- | ---------------------------------- |
| `fashion-mnist-784-euclidean` | 1T    | **198,416** (3.14x Glass)         | **178,749** (3.19x Glass)        | **130,992** (4.53x Descartes)      |
| `fashion-mnist-784-euclidean` | Batch | **2,582,669** (12.35x FAISS-HNSW) | **2,582,669** (13.55x ScaNN)     | **1,723,955** (14.35x ScaNN)       |
| `mnist-784-euclidean`         | 1T    | **215,581** (2.49x Glass)         | **215,581** (3.90x Glass)        | **144,518** (4.54x Descartes)      |
| `mnist-784-euclidean`         | Batch | **2,932,319** (14.44x ScaNN)      | **2,735,891** (20.37x ScaNN)     | **1,874,004** (20.39x ScaNN)       |
| `gist-960-euclidean`          | 1T    | **16,022** (4.59x Glass)          | **11,781** (6.04x Glass)         | **3,046** (6.63x FAISS-HNSW)       |
| `gist-960-euclidean`          | Batch | **224,657** (11.94x ScaNN)        | **166,464** (14.06x ScaNN)       | **43,273** (20.59x FAISS-HNSW)     |
| `sift-128-euclidean`          | 1T    | **88,337** (2.66x Descartes)      | **64,406** (1.94x Descartes)     | **31,540** (1.72x Descartes)       |
| `sift-128-euclidean`          | Batch | **1,120,767** (7.02x FAISS-HNSW)  | **789,883** (6.89x FAISS-HNSW)   | **323,401** (4.08x ScaNN)          |
| `lastfm-64-dot`               | 1T    | **310,274** (5.37x FAISS-HNSW)    | **220,684** (5.35x FAISS-HNSW)   | **94,340** (4.78x FAISS-HNSW)      |
| `lastfm-64-dot`               | Batch | **5,565,442** (9.91x FAISS-HNSW)  | **3,809,344** (8.19x FAISS-HNSW) | **1,529,479** (5.30x FAISS-HNSW)   |
| `nytimes-256-angular`         | 1T    | **33,409** (4.44x ScaNN)          | **15,894** (3.46x ScaNN)         | **4,651** (only >= 0.99)           |
| `nytimes-256-angular`         | Batch | **625,506** (8.62x ScaNN)         | **295,087** (5.94x ScaNN)        | **69,100** (only >= 0.99)          |
| `glove-25-angular`            | 1T    | **128,103** (1.93x ScaNN)         | **93,131** (2.04x ScaNN)         | **51,358** (1.67x Descartes)       |
| `glove-25-angular`            | Batch | **2,651,620** (5.56x FAISS-HNSW)  | **1,855,996** (6.80x FAISS-HNSW) | **804,351** (5.30x FAISS-HNSW)     |
| `glove-100-angular`           | 1T    | **24,911** (1.27x Descartes)      | **16,417** (1.59x Descartes)     | **6,696** (2.47x ScaNN)            |
| `glove-100-angular`           | Batch | **296,787** (2.78x ScaNN)         | **222,552** (2.86x ScaNN)        | **84,780** (2.68x ScaNN)           |
| `glove-200-angular`           | 1T    | **10,918** (1.88x ScaNN)          | **4,987** (1.70x ScaNN)          | **1,344** (1.82x ScaNN)            |
| `glove-200-angular`           | Batch | **129,454** (2.29x ScaNN)         | **64,276** (2.12x ScaNN)         | **16,043** (1.82x ScaNN)           |
| `kosarak-jaccard`             | 1T    | **15,546** (`SetIndex`, only `OK`)| **11,252** (only `OK`)           | **4,388** (`maxR=0.9968`)          |
| `kosarak-jaccard`             | Batch | **341,692** (`SetIndex`, only `OK`)| **257,230** (only `OK`)         | **65,853** (`maxR=0.9968`)         |

|                                        `fashion-mnist-784-euclidean`                                         |                                    `mnist-784-euclidean`                                     |
| :----------------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------: |
| ![fashion-mnist-784-euclidean Pareto](benchmarks/ann-benchmarks-zen5-avx512/fashion-mnist-784-euclidean.svg) | ![mnist-784-euclidean Pareto](benchmarks/ann-benchmarks-zen5-avx512/mnist-784-euclidean.svg) |
|                                             `gist-960-euclidean`                                             |                                     `sift-128-euclidean`                                     |
|          ![gist-960-euclidean Pareto](benchmarks/ann-benchmarks-zen5-avx512/gist-960-euclidean.svg)          |  ![sift-128-euclidean Pareto](benchmarks/ann-benchmarks-zen5-avx512/sift-128-euclidean.svg)  |
|                                               `lastfm-64-dot`                                                |                                    `nytimes-256-angular`                                     |
|               ![lastfm-64-dot Pareto](benchmarks/ann-benchmarks-zen5-avx512/lastfm-64-dot.svg)               | ![nytimes-256-angular Pareto](benchmarks/ann-benchmarks-zen5-avx512/nytimes-256-angular.svg) |
|                                              `glove-25-angular`                                              |                                     `glove-100-angular`                                      |
|            ![glove-25-angular Pareto](benchmarks/ann-benchmarks-zen5-avx512/glove-25-angular.svg)            |   ![glove-100-angular Pareto](benchmarks/ann-benchmarks-zen5-avx512/glove-100-angular.svg)   |
|                                             `glove-200-angular`                                              |                                               `kosarak-jaccard`                                               |
|           ![glove-200-angular Pareto](benchmarks/ann-benchmarks-zen5-avx512/glove-200-angular.svg)           |             ![kosarak-jaccard Pareto](benchmarks/ann-benchmarks-zen5-avx512/kosarak-jaccard.svg)              |

---

## Suite B: VIBE (25 Datasets, 1T)

Compared against `DEG-QG`, `RiNND-SQ`, `PyNNDescent-SQ`, `LoRANN`, `Glass`, and `PAG` (current run), plus historical same-env `proart` results for `RoarGraph`, `SVS`, `ScaNN`, and `FAISS` on the 14 core datasets. Raw merged data: [`benchmarks/vibe-zen5-avx512/results.json`](benchmarks/vibe-zen5-avx512/results.json).

| Dataset                              | Split | >= 0.90 Recall (QPS)         | >= 0.95 Recall (QPS)           | >= 0.99 Recall (QPS)          |
| ------------------------------------ | ----- | ---------------------------- | ------------------------------ | ----------------------------- |
| `agnews-mxbai-1024-euclidean`        | ID    | **18,646** (1.20x DEG-QG)    | **11,968** (1.12x PyNNDescent) | **7,165** (1.21x PyNNDescent) |
| `agnews-mxbai-1024-euclidean-uint8`  | ID    | **17,544** (2.06x LoRANN)    | **13,541** (2.90x LoRANN)      | **7,451** (3.52x SVS)         |
| `agnews-mxbai-1024-hamming-binary`   | ID    | **26,972** (3.18x FAISS)     | **26,972** (5.51x FAISS)       | **18,464** (12.68x FAISS)     |
| `agnews-pplx-1024-cosine-int8`       | ID    | **10,685** (only `OK`)       | **7,106** (only `OK`)          | **2,670** (only `OK`)         |
| `arxiv-nomic-768-normalized`         | ID    | **24,912** (1.59x DEG-QG)    | **15,304** (1.29x DEG-QG)      | **10,160** (1.39x DEG-QG)     |
| `cqadupstack-lemur-2048-ip`          | OOD   | **666** (only >= 0.90)       | **385** (only >= 0.95)         | **105** (`maxR=0.9944`, `fit_ood`)|
| `cqadupstack-muvera-5120-ip`         | OOD   | **444** (2.35x LoRANN)       | **215** (only >= 0.95)         | **63** (`maxR=0.9901`, `fit_ood`)|
| `dpr-jina-768-euclidean-uint8`       | ID    | **5,835** (only `OK`)        | **5,607** (only `OK`)          | **1,614** (`maxR=0.9968`, `M=16`) |
| `dpr-jina-768-hamming-binary`        | ID    | **11,747** (only `OK`)       | **8,573** (only `OK`)          | **2,640** (only `OK`, `M=16`) |
| `dpr-jina-768-normalized`            | ID    | **8,447** (only `OK`)        | **5,460** (only `OK`)          | **2,812** (`maxR=0.9996`, `M=16`) |
| `glove-200-cosine`                   | ID    | **3,744** (1.21x ScaNN)      | **1,576** (2.61x DEG-QG)       | **566** (only >= 0.99)        |
| `gooaq-distilroberta-768-normalized` | ID    | **25,516** (1.004x DEG-QG)   | **17,190** (1.17x DEG-QG)      | **10,948** (1.34x DEG-QG)     |
| `hotpotqa-harrier-640-normalized`    | OOD   | **4,626** (8.33x LoRANN)     | **2,123** (only >= 0.95)       | **982** (`maxR=0.9999`, `fit_ood`) |
| `imagenet-align-640-normalized`      | OOD   | **18,790** (1.24x DEG-QG)    | **14,386** (1.39x DEG-QG)      | **6,596** (1.60x DEG-QG)      |
| `imagenet-clip-512-normalized`       | ID    | **37,537** (1.22x DEG-QG)    | **26,990** (1.26x DEG-QG)      | **20,971** (1.59x DEG-QG)     |
| `inaturalist-resnet-2048-cosine`     | ID    | **17,008** (1.13x DEG-QG)    | **13,583** (1.15x DEG-QG)      | **7,229** (1.24x DEG-QG)      |
| `laion-clip-512-normalized`          | OOD   | **12,280** (1.45x DEG-QG)    | **7,808** (2.03x DEG-QG)       | **3,577** (1.99x DEG-QG)      |
| `landmark-dino-768-cosine`           | ID    | **21,190** (1.42x LoRANN)    | **13,576** (1.17x DEG-QG)      | **8,649** (1.18x DEG-QG)      |
| `landmark-nomic-768-euclidean-uint8` | ID    | **26,003** (1.41x LoRANN)    | **21,571** (1.57x LoRANN)      | **14,421** (3.02x LoRANN)     |
| `landmark-nomic-768-normalized`      | ID    | **37,901** (1.25x DEG-QG)    | **31,493** (1.34x DEG-QG)      | **19,495** (1.17x DEG-QG)     |
| `llama-128-ip`                       | OOD   | **32,799** (1.95x RoarGraph) | **28,123** (2.47x RoarGraph)   | **13,777** (4.58x LoRANN)     |
| `msmarco-qwen-1024-normalized`       | ID    | **13,750** (only `OK`)       | **8,228** (only `OK`)          | **3,930** (`maxR=0.9998`, `M=20`) |
| `yahoo-minilm-384-normalized`        | ID    | **27,114** (1.19x DEG-QG)    | **17,970** (1.10x DEG-QG)      | **11,709** (1.32x DEG-QG)     |
| `yandex-200-cosine`                  | OOD   | **19,364** (1.29x RiNND-SQ)  | **13,402** (1.21x RiNND-SQ)    | **7,189** (1.20x RiNND-SQ)    |
| `yi-128-ip`                          | OOD   | **40,533** (2.74x RiNND-SQ)  | **23,973** (2.36x RiNND-SQ)    | **7,804** (1.62x RiNND-SQ)    |

> **Large-scale VIBE dataset status (25/25 passing and 25/25 `>= 0.99` Recall for ArcFlare)**:
>
> - All 4 ultra-scale datasets completed with `ArcFlare` (`build_threads=32`, inside the 108 GiB container cap), while all evaluated competitors remained `N/A` / `TIMEOUT` / `ERROR`:
>   - `dpr-jina-768-hamming-binary` (20.97M x 96B, `M=16`): build **328.6s**, peak RSS **15.85 GiB**, `maxR=0.9945` (`1,804 QPS`).
>   - `dpr-jina-768-euclidean-uint8` (20.97M x 768 u8, `raw_s8`, `M=16, efc=256`): build **941.0s**, peak RSS **41.80 GiB**, `maxR=0.9968` (`871 QPS`; `@0.99`: `1,614 QPS`).
>   - `dpr-jina-768-normalized` (20.97M x 768 f32, chunked HDF5, `M=16, efc=256`): build **1,919.0s**, peak RSS **42.27 GiB**, `maxR=0.9996` (`882 QPS`; `@0.99`: `2,812 QPS`).
>   - `msmarco-qwen-1024-normalized` (8.84M x 1024 f32, `M=20, efc=200`): build **833.2s**, peak RSS **22.87 GiB**, `maxR=0.9998` (`901 QPS`; `@0.99`: `3,930 QPS`).
> - `cqadupstack-lemur-2048-ip`, `cqadupstack-muvera-5120-ip`, and `hotpotqa-harrier-640-normalized` used `fit_ood` (`has_ood=True` in HDF5) with OOD query-space medoid routing + multi-hub RoarGraph projection; all 3 cleared `>= 0.99` Recall (`0.9944`, `0.9901`, `0.9999`).
> - On `llama-128-ip`, ArcFlare plateaus at `maxR=0.9968` across `M=32`, `M=48`, and `M=48, keep_pruned=1` (FP16 raw-store rerank precision ceiling vs LoRANN's FP32 `rerank=5600` at `0.9985`), while remaining `4.58x` faster at `@0.99` (`13,777` vs `3,008` QPS) and `3.08x` faster at `@0.995` (`9,271` vs `3,008` QPS).

|                                        `agnews-mxbai-1024-euclidean`                                         |                                       `agnews-mxbai-1024-euclidean-uint8`                                        |
| :----------------------------------------------------------------------------------------------------------: | :--------------------------------------------------------------------------------------------------------------: |
|      ![agnews-mxbai-1024-euclidean Pareto](benchmarks/vibe-zen5-avx512/agnews-mxbai-1024-euclidean.svg)      |  ![agnews-mxbai-1024-euclidean-uint8 Pareto](benchmarks/vibe-zen5-avx512/agnews-mxbai-1024-euclidean-uint8.svg)  |
|                                      `agnews-mxbai-1024-hamming-binary`                                      |                                          `agnews-pplx-1024-cosine-int8`                                          |
| ![agnews-mxbai-1024-hamming-binary Pareto](benchmarks/vibe-zen5-avx512/agnews-mxbai-1024-hamming-binary.svg) |       ![agnews-pplx-1024-cosine-int8 Pareto](benchmarks/vibe-zen5-avx512/agnews-pplx-1024-cosine-int8.svg)       |
|                                         `arxiv-nomic-768-normalized`                                         |                                           `cqadupstack-lemur-2048-ip`                                            |
|       ![arxiv-nomic-768-normalized Pareto](benchmarks/vibe-zen5-avx512/arxiv-nomic-768-normalized.svg)       |          ![cqadupstack-lemur-2048-ip Pareto](benchmarks/vibe-zen5-avx512/cqadupstack-lemur-2048-ip.svg)          |
|                                         `cqadupstack-muvera-5120-ip`                                         |                                       `dpr-jina-768-euclidean-uint8`                                        |
|       ![cqadupstack-muvera-5120-ip Pareto](benchmarks/vibe-zen5-avx512/cqadupstack-muvera-5120-ip.svg)       | ![dpr-jina-768-euclidean-uint8 Pareto](benchmarks/vibe-zen5-avx512/dpr-jina-768-euclidean-uint8.svg)       |
|                                         `dpr-jina-768-hamming-binary`                                        |                                         `dpr-jina-768-normalized`                                           |
| ![dpr-jina-768-hamming-binary Pareto](benchmarks/vibe-zen5-avx512/dpr-jina-768-hamming-binary.svg)           |      ![dpr-jina-768-normalized Pareto](benchmarks/vibe-zen5-avx512/dpr-jina-768-normalized.svg)             |
|                                              `glove-200-cosine`                                              |                                       `gooaq-distilroberta-768-normalized`                                  |
|                 ![glove-200-cosine Pareto](benchmarks/vibe-zen5-avx512/glove-200-cosine.svg)                 | ![gooaq-distilroberta-768-normalized Pareto](benchmarks/vibe-zen5-avx512/gooaq-distilroberta-768-normalized.svg) |
|                                        `hotpotqa-harrier-640-normalized`                                     |                                       `imagenet-align-640-normalized`                                       |
| ![hotpotqa-harrier-640-normalized Pareto](benchmarks/vibe-zen5-avx512/hotpotqa-harrier-640-normalized.svg)   |    ![imagenet-align-640-normalized Pareto](benchmarks/vibe-zen5-avx512/imagenet-align-640-normalized.svg)   |
|                                          `imagenet-clip-512-normalized`                                      |                                       `inaturalist-resnet-2048-cosine`                                      |
|       ![imagenet-clip-512-normalized Pareto](benchmarks/vibe-zen5-avx512/imagenet-clip-512-normalized.svg)   |   ![inaturalist-resnet-2048-cosine Pareto](benchmarks/vibe-zen5-avx512/inaturalist-resnet-2048-cosine.svg)|
|                                           `laion-clip-512-normalized`                                        |                                          `landmark-dino-768-cosine`                                         |
|          ![laion-clip-512-normalized Pareto](benchmarks/vibe-zen5-avx512/laion-clip-512-normalized.svg)      |         ![landmark-dino-768-cosine Pareto](benchmarks/vibe-zen5-avx512/landmark-dino-768-cosine.svg)        |
|                                       `landmark-nomic-768-euclidean-uint8`                                   |                                       `landmark-nomic-768-normalized`                                       |
| ![landmark-nomic-768-euclidean-uint8 Pareto](benchmarks/vibe-zen5-avx512/landmark-nomic-768-euclidean-uint8.svg) | ![landmark-nomic-768-normalized Pareto](benchmarks/vibe-zen5-avx512/landmark-nomic-768-normalized.svg) |
|                                                  `llama-128-ip`                                              |                                       `msmarco-qwen-1024-normalized`                                        |
|                       ![llama-128-ip Pareto](benchmarks/vibe-zen5-avx512/llama-128-ip.svg)                   | ![msmarco-qwen-1024-normalized Pareto](benchmarks/vibe-zen5-avx512/msmarco-qwen-1024-normalized.svg)       |
|                                        `yahoo-minilm-384-normalized`                                         |                                               `yandex-200-cosine`                                                |
|      ![yahoo-minilm-384-normalized Pareto](benchmarks/vibe-zen5-avx512/yahoo-minilm-384-normalized.svg)      |                  ![yandex-200-cosine Pareto](benchmarks/vibe-zen5-avx512/yandex-200-cosine.svg)                  |
|                                                 `yi-128-ip`                                                  |                                                                                                                  |
|                        ![yi-128-ip Pareto](benchmarks/vibe-zen5-avx512/yi-128-ip.svg)                        |                                                                                                                  |

---

## Suite C: Big-ANN Benchmarks (NeurIPS'23, All 4 Tracks)

Measured on `proart` (Zen 5 AVX-512, 32 threads) using the official `big-ann-benchmarks` NeurIPS'23 harness. Charts are generated by [`generate_bigann_charts.py`](benchmarks/generate_bigann_charts.py).

### Track 1: Filter (`yfcc-10M`)

10,000,000 x 192D `uint8` CLIP embeddings, 100,000 1- or 2-tag filtered queries (`k=10`). Raw data: [`bigann-filter-zen5-avx512/results.json`](benchmarks/bigann-filter-zen5-avx512/results.json).

| Algorithm   | Best QPS (>= 0.90) | Best QPS (>= 0.95) | Best QPS (>= 0.99) | Max Recall@10 | Build Time |
| ----------- | -----------------: | -----------------: | -----------------: | ------------: | ---------: |
| `ArcFlare`  |        **431,054** |        **378,893** |        **134,491** |    **0.9955** | **270.4s** |
| `ParlayIVF` |             68,603 |                  — |                  — |        0.9485 |          — |
| `PyANNS`    |             16,487 |                  — |                  — |        0.9107 |     597.8s |
| `FAISS`     |              9,506 |              3,883 |                  — |        0.9861 |     636.2s |
| `CUFE`      |              7,283 |                  — |                  — |        0.9412 |     314.6s |

- **#1 Filtered Throughput, Recall & Build Time**: `ArcFlare` (`m=24, ef_construction=200, quantization=sq4u, pca_dim=128, skip_global_graph=True, rr=0`, using `TagSubGraph` 64B-aligned `COLOC` packing + in-place progressive Vamana + `kHeavyTagThresh=32K` packed-arena 2-tag filtering + L1 `VisitedHashTable` + `G=2/4` batch query interleaving) achieves **431,054 QPS** at `>= 0.90` Recall@10 (`0.9190`, `ef=20`, **6.28x** faster than `ParlayIVF`, **26.1x** faster than `PyANNS`, **45.3x** faster than `FAISS`, **59.2x** faster than `CUFE`), **378,893 QPS** at `>= 0.95` (`0.9530`, `ef=32`, **97.6x** faster than `FAISS`), **134,491 QPS** at `>= 0.99` (`0.9936`, `ef=256`, only engine reaching `>= 0.99`), and **`0.9955`** peak Recall@10 (`79,081 QPS`, `ef=512`), cutting peak RSS to **23.78 GiB** and build time to **270.4s** (faster than `CUFE` `314.6s`).

### Track 2: Sparse (`sparse-1M`)

1,000,000 sparse inner-product vectors (`k=10`). Raw data: [`bigann-sparse-zen5-avx512/results.json`](benchmarks/bigann-sparse-zen5-avx512/results.json).

| Algorithm  | Best QPS (>= 0.90) | Best QPS (>= 0.95) | Best QPS (>= 0.99) | Max Recall@10 | Build Time |
| ---------- | -----------------: | -----------------: | -----------------: | ------------: | ---------: |
| `ArcFlare` |         **68,115** |         **52,881** |         **25,571** |    **1.0000** | **0.493s** |
| `LinScan`  |              3,285 |                  — |                  — |        0.9300 |     21.03s |
| `CUFE`     |              2,796 |                  — |                  — |        0.9226 |     27.43s |
| `spmat`    |                570 |                429 |                411 |    **1.0000** |     0.785s |

- **#1 Sparse Throughput & Build Time**: `ArcFlare` (`SparseIndex`, parallel flat-CSR build + segment-linked `QBlkNode` + Block-Max `uint16_t` AVX-512 accumulation + opt-in `inv_keep_mass`) achieves **68,115 QPS** at `>= 0.90` Recall@10 (`ikm=0.85`, **20.7x** faster than `LinScan`, **24.4x** faster than `CUFE`, **119.6x** faster than `spmat`), **52,881 QPS** at `>= 0.95` (`ikm=0.85`, **123.2x** faster than `spmat`), **25,571 QPS** at `>= 0.99` (`ikm=1.0`, **62.3x** faster than `spmat`), **15,133 QPS** at `0.999957` (matching `spmat`'s max `0.999957` at `411 QPS`, **36.9x** faster), and **12,578 QPS** at `0.999986`, building in **0.493s** (`ikm=1.0`, **42.6x** faster than `LinScan`, **1.59x** faster than `spmat`; `0.649s` at `ikm=0.85`).

### Track 3: Streaming (`msturing-10M-clustered`, `clustered_runbook.yaml`)

Dynamic insert / delete + search with exact Faiss step ground truth (`k=10`). Note that the NeurIPS'23 `clustered_runbook.yaml` harness reports mean step-wise Recall@10 (`qps=0.0` in output HDF5s). Raw data: [`bigann-streaming-zen5-avx512/results.json`](benchmarks/bigann-streaming-zen5-avx512/results.json).

| Algorithm  | Max Mean Step-wise Recall@10 | Notes                                                                |
| ---------- | ---------------------------: | -------------------------------------------------------------------- |
| `ArcFlare` |                 **0.998470** | `m=48, efc=256, sq4u, defer_build=True, rb=4M, ef=2048, rr=2048`     |
| `ScaNN`    |                     0.996687 | `tree=700/5000, AH2, reorder=317` (brute force up to 4M)             |
| `PyANNS`   |                       0.8204 | `R32_L100`                                                           |
| `DiskANN`  |                       0.7651 | `R64_L50`                                                            |
| `CUFE`     |                       0.6884 | `R64_L50`                                                            |

### Track 4: OOD (`text2image-10M`)

- **Status**: **BLOCKED** — `storage.yandexcloud.net` is unreachable from `proart` (`ConnectionRefusedError` / timeout) and no cached `text2image-10M` dataset files exist on the host. See [10M Scale & OOD Microbenchmarks](#10m-scale-filtered-streaming--ood-microbenchmarks-zen-5-avx-512-proart) below for `yandex-200-cosine` OOD evaluation on `proart`.

|                               `yfcc-10M` (Filter Track)                               |                           `sparse-1M` (Sparse Track)                           |
| :-----------------------------------------------------------------------------------: | :----------------------------------------------------------------------------: |
|     ![yfcc-10M Filter](benchmarks/bigann-filter-zen5-avx512/yfcc-10M-filter.svg)      | ![sparse-1M Sparse](benchmarks/bigann-sparse-zen5-avx512/sparse-1M-sparse.svg) |
|                      `msturing-10M-clustered` (Streaming Track)                       |                                                                                |
| ![msturing Streaming](benchmarks/bigann-streaming-zen5-avx512/msturing-streaming.svg) |                                                                                |

---

## Opt-In Quantization Tiers (`RaBitQ1` / `RaBitQ4` & `Uint7`) & `SparseIndex`

`SQ4U` (`Quantization::Auto`) is the peak-performance default (1.5–2x higher QPS on standard workloads). When memory footprint or high-intrinsic-dimension recall ceiling (`D >= 768`) is the primary constraint, `Quantization::RaBitQ1` (~4x lower quant-code memory via `d_pad/8 + 16 B` inline layout) and `Quantization::RaBitQ4` (ExRaBitQ 1+3 bit) can be selected via `Config::quantization` (Zen 5 AVX-512 `VPOPCNTDQ`/`VNNI`, `M=32, ef_construction=200, ef=200`):

| Dataset (`N`, `D`)                         | `SQ4U` (Default)                           | `RaBitQ1` (Low Memory)                               | `RaBitQ4` (High-D Ceiling)                           |
| ------------------------------------------ | ------------------------------------------ | ---------------------------------------------------- | ---------------------------------------------------- |
| `yahoo-minilm-384-normalized` (677K, 384)  | `rec=0.9958`, 1T `9,589`, Batch `97,407`   | `41.3 MB`, `rec=0.9924`, 1T `6,785`, Batch `76,391`  | `175.7 MB`, `rec=0.9966`, 1T `4,029`, Batch `44,039` |
| `landmark-dino-768-cosine` (761K, 768)     | `rec=0.9915`, 1T `10,660`, Batch `100,582` | `81.3 MB`, `rec=0.9931`, 1T `5,015`, Batch `52,361`  | `371.5 MB`, `rec=0.9963`, 1T `3,458`, Batch `32,633` |
| `agnews-mxbai-1024-euclidean` (769K, 1024) | `rec=0.9959`, 1T `10,908`, Batch `101,344` | `105.7 MB`, `rec=0.9957`, 1T `5,058`, Batch `50,651` | `493.1 MB`, `rec=0.9974`, 1T `3,367`, Batch `31,870` |

- **`Quantization::Uint7`**: 7-bit `[0, 127]` 64-dim/instr AVX-512BW L2/Cosine quantization reaches **98.45 Gdim/s** kernel throughput on Zen 5, paired with `IntBeamPool` + L1 `VisitedHashTable` beam search and exact `FP16` rerank.
- **`SparseIndex`**: Block-Max `uint16_t` AVX-512 accumulation + dominant-term `(top1, top2)` document clustering + `AFSP0002` persistence achieves **39.2k QPS (1T)** and **306.2k QPS (8T)** on Zen 5.

## 10M Scale, Filtered, Streaming & OOD Microbenchmarks (Zen 5 AVX-512, `proart`)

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
