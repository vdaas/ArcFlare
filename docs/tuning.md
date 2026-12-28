# Search Engines, Tuning & Memory

## Search Engines and Prerequisites

All dense engines finish with an exact `FP16` re-rank over `raw_flat_` (except `Hamming`, which computes exact 64-bit `POPCNT` distances directly).

| Engine                                                                     | Selection                                                          | Prerequisites & Behavior                                                                                                                                                                                                                                                        |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **SQ4U beam** (default for `L2`, `Cosine`, and `InnerProduct` `dim > 256`) | `Quantization::Auto` or `SQ4U`                                     | Uses `mt_sq4u.bin` (v4/v5) + `mt_hnsw_upper.bin`. Single-cache-line 4-bit fast-scan beam (`d_eff <= 128`, or PCA-256 `stride = 128 B` when `dim > 256`) with 2-hop prefetch (`pf2hop`). Fastest general-purpose dense engine.                                                   |
| **Per-dimension SQ8 beam** (default for `InnerProduct` `dim <= 256`)       | `Quantization::Auto` (`InnerProduct`, `dim <= 256`) or `PerDimSQ8` | Uses HNSW upper layers; supports `term_eps >= 0` (`pdsq8_term_stop`) in 1T/Batch and tombstones/overflow in batch interleaved mode. Strongest on OOD queries and high-variance `InnerProduct` (compile-time templates up to 2048D, padded to 64, with `pf2hop` prefetch; `Auto` picks `PerDimSQ8` for `InnerProduct` when `dim <= 256`).                               |
| **Uint7 beam** (opt-in 7-bit affine L2/Cosine)                             | `Quantization::Uint7`                                              | Per-dim 7-bit `[0, 127]` quantization in 64B-aligned `uint8_t` (`stride = ceil(D/64)*64`). Uses 64-dim/instr AVX-512BW `l2_sq_u7_4x_t` (with AVX2/SSE2/scalar fallback), `IntBeamPool` + L1 `VisitedHashTable`, `term_eps` early stop, and exact `FP16` rerank (`L2`/`Cosine`). |
| **RaBitQ1 / RaBitQ4** (opt-in low-memory / high-D)                         | `Quantization::RaBitQ1` or `RaBitQ4` (`BeamMode::RaBitQ`)          | Opt-in `BlockOrthogonalTransform` (`d_pad = ceil(D/64)*64`) + `Inline1bStore` (~4x lower quantizer RAM) or ExRaBitQ 1+3 bit `Ex4bStore` (higher recall ceiling on `D >= 512`), with statistical error-bound pruning. Rebuilt in memory on `Index::load()`.                      |
| **FP16 beam (HNSW)**                                                       | `Quantization::FP16` (or `beam_mode = FP16`, `hnsw_seed = true`)   | Uncompressed `FP16` distance evaluations along the graph; no extra quantization store.                                                                                                                                                                                          |
| **Hamming (`BinaryIndex`)**                                                | `Metric::Hamming`                                                  | Packed `uint8_t` bit vectors (`dimension` = bit count divisible by 8). HNSW upper-layer seeding + AVX-512 `VPOPCNTDQ` / AVX2 `POPCNT` graph search.                                                                                                                             |
| **ScanTier**                                                               | `scan_reorder > 0` (`scan_tier = True`)                            | Bypasses graph traversal; scans `RoutingPQ` partitions with dynamic LUT16 cutoff, then exact `FP16` rerank. Useful on very low-dimensional or high-recall `ScanTier` sweeps (`glove-100-angular` with `rebuildRoutingPQ` residual mode).                                        |
| **Legacy FP16 / Basic**                                                    | `ArcFlareIndex` without `hnsw_seed`                                | KMeans 2-level probe + `RoutingPQ` seeding + `FP16` graph beam (or sign-distance beam before `buildMultiTier()`).                                                                                                                                                               |

## HNSW Upper Layers & Custom Reordering

The unified `ArcFlare::Index::build` automatically runs native HNSW construction, locality reordering, and quantization. You can customize `reorder_mode` (`"auto"`, `"bfs"`, `"rcm"`, `"gorder"`, `"none"`) or `m` / `ef_construction` via `Config` / `AdvancedConfig`:

<!-- doctest: run -->

```python
import numpy as np, arcflare

X = np.random.rand(2_000, 128).astype(np.float32)
idx = arcflare.Index(
    dimension=128,
    metric="l2",
    m=32,
    ef_construction=400,
    advanced=arcflare.AdvancedConfig(reorder_mode="bfs"),
).build(X)
ids = idx.search_batch(X[:16], k=10, ef=64)
```

> [!NOTE]
> Incremental `insert` / `insertBinary` updates level-0 edges without rebuilding HNSW upper layers; rebuild after large distribution shifts.

## Out-of-Distribution (OOD) Adaptation

When query vectors follow a different distribution from database vectors, supply sample learn queries and their ground-truth neighbors (`buildOod` in C++ / `build_ood` in Python). ArcFlare injects co-occurrence bridge edges across queries (`ood_k_use`, `ood_max_extra_deg`, `ood_max_total_deg`) and automatically pairs with `PerDimSQ8` or `SQ4U` for high OOD recall. See [`examples/cpp/advanced_ood_dynamic.cpp`](../examples/cpp/advanced_ood_dynamic.cpp) and [`examples/python/advanced_ood_dynamic.py`](../examples/python/advanced_ood_dynamic.py).

## Runtime Auto-Tuning (`RuntimeTuning.hpp`)

`include/arcflare/RuntimeTuning.hpp` provides header-only helpers for inspecting dataset geometry and calibrating search parameters at runtime:

- **`profileDataset()` / `DatasetProfile`**: Samples up to 16,000 vectors to compute `participation_ratio` (intrinsic rank), `rel_contrast_1` (clusterability), and `d16_skew` (per-dimension / 16-dim block variance CV). `DatasetProfile::recommendQuantizer()` selects `PerDimSQ8` for anisotropic data (`d16_skew > 1.0f`) or low-D `InnerProduct`, `Uint7` for isotropic/high-rank datasets (`rel_contrast_1 < 1.30f && participation_ratio > 0.40f`), and `SQ4U` otherwise.
- **`MedoidEntrySelector`**: Runs 5-iteration mini-batch K-Means (`k` clamped to `[16, 64]`), snaps each centroid to its nearest real dataset vector, and stores 64B-aligned medoids for fast 1-scan SIMD entry selection (`selectEntries`).
- **`calibratePrefetch()`**: Benchmarks candidate prefetch distances (`pf_ahead` in `{4, 2, 8}`) and colocation read sizes (`coloc_pf_bytes` in `{256, 64, 128, 512}`) across random offsets to return `PrefetchCalibration`.

## Dataset-Specific Tuning Playbook

1. **General dense (`L2`, `Cosine`)**: Start with `Config{dim, metric, m=24, ef_construction=200}` (`Quantization::Auto`) and sweep only `SearchConfig::ef` (`32..256`).
2. **High-dimensional dense (`dim >= 384`)**: Leave `pca_dim = -1` (auto-projects to `256D` in `SQ4U`) for peak QPS. Opt into `emeans_clusters = 256` for `D >= 200` and `rerank_n = -1` (skip `FP16` rerank direct quantized fast path) when tuning high-QPS sweeps, `Quantization::RaBitQ1` when memory is tight, `Quantization::RaBitQ4` for maximum recall ceiling on high-intrinsic-D (`D >= 512`) vectors, or `Quantization::Uint7` on isotropic `L2`/`Cosine` datasets.
3. **OOD / MIPS (`InnerProduct`)**: Use `Metric::InnerProduct` (`Quantization::Auto` already selects `PerDimSQ8` when `dim <= 256`); for `dim > 256` or extreme recall, explicitly set `Quantization::PerDimSQ8` and `m = 32`.
4. **Packed binary**: Use `Metric::Hamming` with `dimension = bits` (`bits % 8 == 0`), `m = 24`, `ef_construction = 200`.
5. **Latency-critical 1T loops**: Reuse `SearchContext` (`searchInto` in C++) or `prepare_query()` + `run_prepared_query()` (in Python) to avoid per-query allocations.

## Memory Footprint

```text
raw_flat_         N * D * 2 bytes                    fp16 vectors
sign/mag codes    N * 2 * ceil(D / 64) * 8 bytes     construction-time codes (legacy/dynamic path)
CSR graph         4 bytes per edge + 4 * (N + 1)     level-0 adjacency
RoutingPQ blocks  sum_i ceil(deg_i / 16) * ((M + 1) / 2 * 16 + 32) bytes   (when RoutingPQ is built)
RoutingPQ codes   N * M bytes + N * 4 bytes
SQ4U store        N * stride bytes                   stride = 16-byte multiple >= d_eff / 2
SQ4U colocation   total_edges * stride bytes         lazy when stride <= 128 (capped: 1 GiB for stride<=32, min(5.5 GiB, max(2.5 GiB, RAM/4)) for stride==64, 6 GiB default for stride==128; overridable via coloc_ram_cap_bytes / ARCFLARE_COLOC_RAM_CAP_GB)
PerDimSQ8 store   N * d_main bytes                   d_main = ceil(d_active / 64) * 64
Uint7 store       N * stride bytes                   stride = ceil(D / 64) * 64 (64B-aligned uint8_t)
RaBitQ1 store     N * (d_pad / 8 + 16) bytes         d_pad = ceil(D / 64) * 64
RaBitQ4 store     N * (5 * d_pad / 8 + 32) bytes     Inline1bStore + Ex4bStore (1+3 bit)
BinaryIndex       N * (bits / 8) bytes + CSR graph   packed binary storage
```
