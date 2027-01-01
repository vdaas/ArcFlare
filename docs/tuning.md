# Search Engines, Tuning & Memory

## Search Engines and Prerequisites

All dense engines finish with an exact `FP16` re-rank over `raw_flat_` (except `Hamming`, which computes exact 64-bit `POPCNT` distances directly).

| Engine                                                                     | Selection                                                          | Prerequisites & Behavior                                                                                                                                                                                                                                                                                                                 |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **SQ4U beam** (default for `L2`, `Cosine`, and `InnerProduct` `dim > 256`) | `Quantization::Auto` or `SQ4U`                                     | Uses `mt_sq4u.bin` (v4/v5) + `mt_hnsw_upper.bin`. Single-cache-line 4-bit fast-scan beam (`d_eff <= 128`, or PCA-256 `stride = 128 B` when `dim > 256`) with 2-hop prefetch (`pf2hop`). Fastest general-purpose dense engine.                                                                                                            |
| **Per-dimension SQ8 beam** (default for `InnerProduct` `dim <= 256`)       | `Quantization::Auto` (`InnerProduct`, `dim <= 256`) or `PerDimSQ8` | Uses HNSW upper layers; supports `term_eps >= 0` (`pdsq8_term_stop`) in 1T/Batch and tombstones/overflow in batch interleaved mode. Strongest on OOD queries and high-variance `InnerProduct` (compile-time templates up to 2048D, padded to 64, with `pf2hop` prefetch; `Auto` picks `PerDimSQ8` for `InnerProduct` when `dim <= 256`). |
| **SQ42U / SQ2U beam** (opt-in compact/mixed layouts)                       | `AdvancedConfig::sq4u_layout` (`Compact2b`, `Mixed42b`)            | Compact 2-bit (`stride = D/4`) or mixed 4b+2b dual-SRHT layout with exact Q10 combined scoring (`mt_sq4u.bin` v6). Explicit `coloc_ram_cap_bytes` enables stride-gated 8-wide AVX-512 VNNI SBV (`<= 128B`) or VBS + 8-wide pointer-batching (`> 128B`) with `MADV_HUGEPAGE`.                                                             |
| **RaBitQFS beam** (opt-in transposed FastScan RaBitQ)                      | `Quantization::RaBitQFS`                                           | Transposed FastScan co-located arena (`FastScanColocArena`, auto `4b/2b/1b` + FP16/FP32 block headers, `G=4` interleaving, exact `1T == Batch` parity).                                                                                                                                                                                  |
| **FP16 beam (HNSW)**                                                       | `Quantization::FP16` (or `beam_mode = FP16`, `hnsw_seed = true`)   | Uncompressed `FP16` distance evaluations along the graph; no extra quantization store.                                                                                                                                                                                                                                                   |
| **Hamming (`BinaryIndex`)**                                                | `Metric::Hamming`                                                  | Packed `uint8_t` bit vectors (`dimension` = bit count divisible by 8). HNSW upper-layer seeding + AVX-512 `VPOPCNTDQ` / AVX2 `POPCNT` graph search.                                                                                                                                                                                      |
| **Legacy FP16**                                                            | `ArcFlareIndex` without `hnsw_seed`                                | Entry-point seeding + `FP16` graph beam (or sign-distance beam before `buildMultiTier()`).                                                                                                                                                                                                                                               |

## HNSW Upper Layers & Custom Reordering

The unified `ArcFlare::Index::build` automatically runs native HNSW construction, locality reordering, and quantization. You can customize `reorder_mode` (`"auto"`, `"bfs"`, `"gorder"`, `"none"`) or `m` / `ef_construction` via `Config` / `AdvancedConfig`:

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

When query vectors follow a different distribution from database vectors, supply sample learn queries and their ground-truth neighbors (`buildOod` in C++ / `build_ood` in Python). ArcFlare injects co-occurrence bridge edges across queries (fixed internal caps: `k_use = m`, `max_extra_deg = m`, `max_total_deg = max(64, 3 * m)`) and automatically pairs with `PerDimSQ8` or `SQ4U` for high OOD recall. See [`examples/cpp/advanced_ood_dynamic.cpp`](../examples/cpp/advanced_ood_dynamic.cpp) and [`examples/python/advanced_ood_dynamic.py`](../examples/python/advanced_ood_dynamic.py).

## Dataset-Specific Tuning Playbook

1. **General dense (`L2`, `Cosine`)**: Start with `Config{dim, metric, m=24, ef_construction=200}` (`Quantization::Auto`) and sweep only `SearchConfig::ef` (`32..256`).
2. **High-dimensional dense (`dim >= 384`)**: Leave `pca_dim = -1` (auto-projects to `256D` in `SQ4U`) for peak QPS. Opt into `emeans_clusters = 256` for `D >= 200` and `rerank_n = -1` (skip `FP16` rerank direct quantized fast path) when tuning high-QPS sweeps, or `Quantization::RaBitQFS` for opt-in transposed FastScan co-located RaBitQ (auto `4b/2b/1b`).
3. **OOD / MIPS (`InnerProduct`)**: Use `Metric::InnerProduct` (`Quantization::Auto` already selects `PerDimSQ8` when `dim <= 256`); for `dim > 256` or extreme recall, explicitly set `Quantization::PerDimSQ8` and `m = 32`.
4. **Packed binary**: Use `Metric::Hamming` with `dimension = bits` (`bits % 8 == 0`), `m = 24`, `ef_construction = 200`.
5. **Latency-critical 1T loops**: Reuse `SearchContext` (`searchInto` in C++) or `prepare_query()` + `run_prepared_query()` (in Python) to avoid per-query allocations.

## Memory Footprint

```text
raw_flat_         N * D * 2 bytes                    fp16 vectors
sign/mag codes    N * 2 * ceil(D / 64) * 8 bytes     construction-time codes (legacy/dynamic path)
CSR graph         4 bytes per edge + 4 * (N + 1)     level-0 adjacency
SQ4U store        N * stride bytes                   stride = 16-byte multiple >= d_eff / 2
SQ4U colocation   total_edges * stride bytes         default stride <= 64 only; explicit coloc_ram_cap_bytes / ARCFLARE_COLOC_RAM_CAP_GB unlocks SQ4U/Compact2b up to stride <= 512 (MADV_HUGEPAGE >= 4 MiB)
PerDimSQ8 store   N * d_main bytes                   d_main = ceil(d_active / 64) * 64
PerDimSQ8 coloc   total_edges * d_main bytes         opt-in only (0 B when coloc_ram_cap_bytes == 0), gated to d_main <= 128 (MADV_HUGEPAGE >= 4 MiB)
FP32 rerank store N * D * 4 bytes                    opt-in only (0 B when fp32_rerank == false; L2 / Cosine / InnerProduct)
RaBitQFS store    packed FastScan co-located arena   auto 4b/2b/1b blocks + FP16/FP32 headers
BinaryIndex       N * (bits / 8) bytes + CSR graph   packed binary storage
```
