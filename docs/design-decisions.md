# ArcFlare Design Decisions & Negative Results

Concise record of key architectural decisions, compatibility invariants, and measured negative results retained for maintainers.

## Shipped Design Decisions

### SQ4U & Single-Cache-Line Co-location

- **Decision**: `SQ4U` (`mt_sq4u.bin` v4 full/SRHT, v5 PCA-projected) uses a per-dimension offset `lo_d` and a single global quantization step `s`, eliminating per-vector metadata (`max`/`norm`/`min`/`inv15`) so each node evaluation fits in a single 64-byte cache line for `d_eff <= 128`. Lazy neighbor co-location (`ensureSq4uNbrBlocks`) uses a dynamic RAM-aware cap for `stride == 64` (`min(5.5 GiB, max(2.5 GiB, RAM/4))`, while batch interleaved gates co-location at `<= 2.5 GiB`).
- **Rationale**: Splitting per-vector metadata into a separate array keeps 2 cache-line misses per evaluation and regresses `solo 1T` throughput by ~26% relative to co-located SQ4.

### Opt-In RaBitQ1 / RaBitQ4 Architecture

- **Decision**: `RaBitQ1` (`Inline1bStore`) and `RaBitQ4` (`Ex4bStore`) use `BlockOrthogonalTransform` (`d_pad = ceil(D/64)*64` via 64-dim WHT blocks + Rademacher sign flips + transpose), inline 16B `InlineMeta1b` after `d_pad/8` 1-bit codes (exploiting `f_qbias == -0.5 * f_rescale` with 4-bit query bit-planes on AVX-512 `VPOPCNTDQ` / AVX2 `vpshufb`+`sad_epu8`), and 2-stage 1+3 bit refinement with statistical error-bound pruning (`err_scale = 2.1f`). Kept opt-in (`Quantization::RaBitQ1`/`RaBitQ4`, `BeamMode::RaBitQ`) so `SQ4U` remains the peak-QPS default.

### Cosine / Angular Hot-Path Optimizations

- **Decision**: Enabled Angular/Cosine batch `SQ4U` int8 tiled pre-projection (`can_preproj_sq4u`, rescaling `q_min`/`q_step` by `1 / ||q||`), `FP16` early-exit rerank for `Draw >= 512` (including Angular/Cosine with `+0.008f` margin), 1024-entry direct pool rerank (`RerankEarlyStop`), and external `term_eps` int32 threshold pruning (`ext_s_thr`) in `SQ4U` 1T and batch interleaved beams.

### Native HNSW Upper-Layer Seeding & 2-Hop Prefetch

- **Decision**: `buildHnswGraph` builds level-0 and upper navigation layers natively from ArcFlare's fp16 vectors (`mt_hnsw_upper.bin`), removing any runtime dependency on external HNSW libraries. `hnsw_seed` and `pf2hop` are persisted as optional sidecars without bumping the base index format version.
- **Compatibility**: Indexes saved without `mt_hnsw_upper.bin` or `mt_sq4u.bin` load cleanly via fallback paths.

### Checksum Trailer Cost

- **Decision**: `save()` appends an optional 16-byte trailer (`AFIXSUM1` + 64-bit digest) to the base index file without bumping the format version; `load()` validates the trailer when present and rejects corruption or extra trailing bytes, while loading legacy trailer-free files unchanged.
- **Hashing**: Uses 16 interleaved 32-bit `StreamHash` lanes folded to 64-bit (`src/IndexIO.cpp`) rather than a serial 64-bit chain, enabling SIMD multiplies and keeping overhead on a 142 MB index to `+4.4..+6.3%` load and `0..+9%` save (vs `+9..+26%` for a serial 64-bit chain).
- **Known Boundary**: Truncation at the exact trailer boundary is treated as a legacy trailer-free file (`tests/test_index_checksum.cpp`, `trailer_boundaries`).

### Small-N `insertBatch` Exact Rebuild

- **Decision**: `insertBatch()` preserves O(1) overflow backlinks (`addOverflowEdge`) in general, with an exact layer-0 rebuild (`rebuildGraphBruteForce` in `src/SmallN.cpp`) when all of: `hasMultiTier()`, no `HnswUpper`, `max_edges > 0`, `1 <= pre_size <= 64` (`kSmallNMaxBefore`), and `post_size <= 2048` (`kSmallNMaxAfter`).
- **Rationale**: Small multi-tier indexes left newly batch-inserted nodes unreachable (recall `0.21..0.46`) without an exact small-N rebuild, while the benchmark build path (`has_multi_tier_ == false`) and `size > 64` batches are unaffected.

### Load-Time RoutingPQ Store Reconstruction

- **Decision**: Because `insert()`/`insertBatch()` do not update packed `RoutingPQ` neighbor blocks and `save()` folds overflow edges into CSR, `loadMultiTier()` detects stale/mismatched `RoutingPQ` stores (`n_off != state_.size() + 1`), rebuilds them from verified codes/norms, and logs a single stderr diagnostic without changing search or file formats (`tests/test_rpq_reload.cpp`).

### Angular Normalization & Perf Identity

- **Decision**: `insert()` rounds Angular/Cosine vectors to fp16 once after fp32 normalization (matching `insertBatch()` and `setRawFlat()`). Lowering `kQueryNormSqMin` (`include/arcflare/QueryNorm.hpp`) from `1e-12f` to `1e-30f` was verified by `objdump` function-level diffing to change only one float constant (`0x2b8cbccc` -> `0x0da24260`) with identical instruction streams across all 21 search-path functions.

### SetIndex (Jaccard ANN)

- **Decision**: `SetIndex` (`SETIDX02`) operates independently of dense `Index` using CSR sorted `uint32_t` sets, AVX2 intersection counting + galloping for skewed lengths, NN-descent + alpha-RNG pruning, and farthest-first 64-landmark seeding.

### QuantizedMedoidRouter (`emeans_clusters`)

- **Decision**: Added opt-in e-means medoid entry routing (`emeans_clusters`, `0` = off; `QuantizedMedoidRouter` in `include/arcflare/KMeansCentering.hpp`) integrated into `PerDimSQ8` and `SQ4U` 1T/dynamic search paths with automatic `reorderForLocality` remapping.
- **Rationale**: Setting `emeans_clusters = 256` improved Zen 5 AVX-512 throughput by `+0.6%..+3.7%` across every tested `D >= 200` dataset (`yahoo-384`, `inaturalist-2048`, `gooaq-768`, `glove-100`, `glove-200`) with zero overhead when disabled.

### High-D Compile-Time Templates, Low-`ef` Multi-Pop & Direct Pool

- **Decision**: Specialized compile-time `SQ4U` strides (`192, 256, 320, 384, 512, 1024`) and `PerDimSQ8` main dimensions (`192, 256, 384, 512, 768, 1024, 2048`) for non-saturating `int32` AVX-512 VNNI `dpbusd`, enabled `pf2hop` for `PerDimSQ8`, widened `select_multipop_k` (`ef >= 32 -> base_k`, `24..31 -> 2`), and gated direct-pool reranking on `rr <= 2 * lp_ef` with L2 prefetching.
- **Rationale**: Eliminated the low-`ef` DRAM stall cliff and high-recall `pool_raw` fallback, driving `+10%..+22%` gains on `yahoo-minilm-384`, `arxiv-nomic-768`, `imagenet-clip-512`, and `inaturalist-resnet-2048`.

### RaBitQ Lane-Free FastScan & Fast Search Loop

- **Decision**: Upgraded `rabitq::fastscan_32` with lane-free `vpaddw` accumulation (no `vextracti64x4` / `vpmovzxbw` in the inner loop) and added `VisitedHashTable`, multi-pop traversal, `term_eps`, and `rerank_n < 0` (`skip_rerank`) support inside `IndexRaBitQ.cpp`.

## Negative Results (Rejected Approaches)

Every proposal below was rejected after pre-registered A/B measurements failed the zero-regression gate. Do not re-introduce without a new A/B proof.

| Approach                                                  | Scope                               | Measured Result & Rejection Reason                                                                                                                                                                           |
| --------------------------------------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **SetIndex 1-bit MinHash Routing**                        | `SetIndex` (`sig_bits > 0`)         | Regressed vs exact AVX2 beam in A/B; kept opt-in with `sig_bits = 0` (exact beam) as default.                                                                                                                |
| **ONNG Graft on QCB**                                     | `Index` (`beam_mode=rpq`)           | Failed `+10%` QCB A/B gate; native reconstruct not shipped.                                                                                                                                                  |
| **D6-B3 Aggregated FP16 Rerank on SQ4U**                  | `SQ4U` batch beam                   | Passed only 1/4 recall bands solo and failed contended gate (`pooled 1.0074 < 1.03`; only `+6.5..+7.1%` at `recall=0.99`).                                                                                   |
| **Build-Time Exact-Duplicate Deduplication (`DedupMap`)** | `build()` / search                  | Flag-off regressed `fashion-mnist` (`-0.3..-0.8%`), `sift` (`1.45%` dups) regressed `-1.5..-3.7%` across all 4 bands despite `nytimes +7..22%`. Reverted.                                                    |
| **Post-Build BFS Layer-0 Reachability Repair**            | `build()`                           | Indistinguishable from A/A null on `fashion`/`lastfm`/`nytimes`; regressed `gist-960` (`recall -0.0011`, QPS ratio `< 1.0` across all 4 bands). Only read-only probe `tests/bench_reach_probe.cpp` retained. |
| **F2 Remove Short-Result Exact-Scan Fallback**            | `searchImplFlat()` after `remove()` | Regressed `lastfm` in 3/4 bands below A/A lower bound (linker function-layout sensitivity). Unshipped; short-result checks remain XFAIL in `tests/test_fuzzfix_b.cpp` (`AF_FUZZ_STRICT=1` makes them fatal). |
| **`COLOC` for `stride > 128` or `> 6 GiB` on `glove-200`**| `SQ4U` neighbor co-location         | `st > 128` (`yahoo-384`, `imagenet-512`) regressed `-16..-18%` QPS at 3x RSS; raising `st == 128` cap past `6 GiB` regressed `glove-200` `-1.8..-9.5%` 1T and `-37..-48%` Batch. Kept `st <= 128` and `6 GiB` cap. |
| **`0.3% / 99.7%` `PerDimSQ8` Quantile Clipping**         | `ensureRawPerDimU8()`               | Crushed post-ReLU sparse `inaturalist-2048` `PerDimSQ8` recall to `0.638`. Reverted to exact min/max (keeping `[0, 255]` float clamp).                                                                       |
| **Expanded High-`ef` L2 `VisitedHashTable`**              | `SQ4U` / `PerDimSQ8` beam (`ef=32..160`) | Capacity `16384` spilled L1D and regressed `sift-128` `-3.2%` and `yahoo-384` `PerDimSQ8` `-7.6..-11.8%`. Restored L1-resident caps (`1024` COLOC / `2048` non-COLOC).                                     |
| **DEG Edge Refinement (`deg_refine_iters=1`) & `PCA-128` Prefix Pruning** | Build / high-D `SQ4U`               | `deg_refine_iters=1` regressed recall-vs-QPS across all 4 tested VIBE datasets; `pca_prefix_dim=128` pruned only `2.6..17.0%` on real unit-sphere embeddings (`-20..-30%` QPS). Evaluated and removed (not shipped). |

## Verification & Benchmarking Invariants

- **Zero Performance Regression**: New features or refactors must preserve bit-identical default search paths or prove zero regression under `flock`-serialized, same-index A/B testing (`1T` and `1T+31` contended).
- **ISA Verification Split**: Local AVX2 hosts validate AVX2 correctness and performance; AVX-512 and NEON (`aarch64`) paths must include scalar-parity unit tests verified in CI or on AVX-512 hardware.
