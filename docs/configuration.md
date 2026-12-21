# Configuration Reference

ArcFlare separates **everyday parameters** (`Config`, `SearchConfig`) from **advanced internals** (`AdvancedConfig`, `AdvancedSearchConfig`) whose defaults already match our ANN-Benchmarks and VIBE Pareto optima.

---

## 1. Basic Build Configuration (`Config`)

| Field | Type / Default | Valid Values | Detailed Behavior & Tuning Guidance |
| --- | --- | --- | --- |
| `dimension` | `int` / `128` | `> 0` (recommended `1..65535`; `bits % 8 == 0` for `Hamming`) | For `L2`, `Cosine`, `InnerProduct`: vector element count. For `Metric::Hamming`: **total bit count** (must be divisible by `8`; row stride is `dimension / 8` bytes). |
| `metric` | `Metric` / `L2` | `L2`, `Cosine`, `InnerProduct`, `Hamming` | `L2`: Euclidean. `Cosine`: unit-normalized Angular. `InnerProduct`: MIPS via automatic Bachrach/Neyshabur spherical transform (`dim + 1`). `Hamming`: native packed binary `POPCNT` index. |
| `m` | `int` / `24` | `>= 2` (recommended `8..64`) | HNSW upper/level-0 base degree (`m0 = 2 * m` when `m0 == 0`). `16` builds fastest for lower recall targets; `24` is the balanced default; `32` improves high-recall (`>= 0.98`) dense/OOD graphs. |
| `ef_construction` | `int` / `200` | `>= 1` (recommended `100..400`) | Beam width during graph construction. `200` is optimal across almost all ANN-Benchmarks and VIBE datasets; `100..150` speeds up build at slight recall cost; `300..400` helps extreme `0.99+` recall. |
| `quantization` | `Quantization` / `Auto` | `Auto`, `SQ4U`, `PerDimSQ8`, `FP16`, `RaBitQ1`, `RaBitQ4` | `Auto` selects `PerDimSQ8` for `Metric::InnerProduct` when `dimension <= 256`, `SQ4U` for all other dense metrics (`L2`, `Cosine`, `InnerProduct` with `dimension > 256`), and native packed binary for `Hamming`. Choose `PerDimSQ8` for OOD/skewed `InnerProduct`, `FP16` to avoid extra quantization stores, `RaBitQ1` for ~4x lower quantizer RAM, or `RaBitQ4` for high-intrinsic-D (`D >= 512`) recall ceiling. |

---

## 2. Basic Search Configuration (`SearchConfig`)

| Field | Type / Default | Valid Values | Detailed Behavior & Tuning Guidance |
| --- | --- | --- | --- |
| `k` | `int` / `10` | `>= 1` | Number of nearest neighbors to return per query. |
| `ef` | `int` / `0` | `0` or `>= k` | Search beam width. `0` resolves to `max(64, k)`. **Primary recall/QPS knob**: lower `ef` (`32..64`) for maximum QPS, raise `ef` (`120..320`) for higher recall (`0.95..0.99+`). |
| `n_threads` | `int` / `0` | `>= 0` | OpenMP thread count for `searchBatch` / `searchBinaryBatch`. `0` uses all available hardware threads (`omp_get_max_threads()`). Ignored by 1T `search` / `searchInto`. |

---

## 3. Advanced Build Configuration (`AdvancedConfig`)

Rarely modified; defaults reflect VIBE / ANN-Benchmarks sweeps.

| Field | Default | Detailed Behavior |
| --- | --- | --- |
| `alpha` | `1.0f` | HNSW diversity pruning multiplier (`alpha >= 1.0`). Higher values (`1.05..1.15`) prune more aggressively and can boost QPS on high-degree `Cosine`/`InnerProduct` graphs at a slight recall cost. |
| `m0` | `0` | Explicit level-0 maximum degree. `0` resolves to `2 * m`. |
| `upper_m` | `16` | Maximum degree on HNSW upper layers (`level >= 1`). `0` resolves to `m`. Keeping upper layers compact (`16`) speeds up greedy descent. |
| `keep_pruned` | `false` | Backfill pruned candidates during HNSW neighbor selection to preserve connectivity on sparse or clustered distributions. |
| `pca_dim` | `-1` | Target dimension for `SQ4U` PCA projection (`-1` = auto: `0` when `dim <= 256`, `256` when `dim > 256`; `0` disables PCA). Reduces memory and speeds up `SQ4U` on `384D..1024D` embeddings (`yahoo-minilm-384`, `fashion-mnist-784`). |
| `reorder` | `true` | Permutes internal node IDs after graph build for cache locality (`GORDER` for dense, `BFS` for `Hamming` when `reorder_mode = Auto`). Does not change recall or external IDs. |
| `reorder_mode` | `Auto` | Explicit locality reordering algorithm: `Auto` (`Gorder` for dense, `BFS` for `Hamming`), `None`, `BFS`, `RCM`, or `Gorder`. |
| `seed` | `42` | Deterministic RNG seed for HNSW level generation and quantization sampling (single-threaded build is deterministic for a fixed seed). |
| `n_threads` | `0` | Build thread count (`0` = all available OpenMP threads). |
| `batch_size` | `50000` | Staging batch size used when inserting vectors into the dense engine before graph construction. |
| `k_clusters` | `32` | Coarse KMeans cluster count (auto-capped to `N / 16` for small datasets) used if cluster-probe fallback is invoked. |
| `n_entry_points` | `8` | Global entry point count for base-graph fallback when `HnswUpper` is unavailable. |
| `n_cluster_seeds` | `32` | Default seeds scored per probed cluster when falling back to KMeans + RoutingPQ seeding. |
| `ood_k_use` | `0` | Number of ground-truth neighbors per learn query used during `buildOod` (`0` resolves to `m`). |
| `ood_max_extra_deg` | `0` | Maximum extra cross-distribution bridge edges added per node during `buildOod` (`0` resolves to `m`). |
| `ood_max_total_deg` | `0` | Hard cap on total node degree after OOD bridge injection (`0` resolves to `max(64, 3 * m)`). |

---

## 4. Advanced Search Configuration (`AdvancedSearchConfig`)

| Field | Default | Detailed Behavior |
| --- | --- | --- |
| `rerank_n` | `0` | Exact `FP16` rerank candidate pool size. `0` auto-selects `ef` for `SQ4U`/`FP16`/`RaBitQ1`/`RaBitQ4` (with `BeamMode::RaBitQ` selected automatically for `RaBitQ1`/`RaBitQ4`) and `min(ef, k <= 32 ? max(k * 2, 24) : max(k, 128))` for `PerDimSQ8`. Increasing `rerank_n` improves precision on high-compression quantized beams. |
| `term_eps` | `-1.0f` | Early frontier termination threshold: stops expanding once best frontier distance exceeds `(1 + term_eps) * d_k`. `-1.0f` disables early exit. Values like `0.02..0.05` trade minor recall for extra QPS on `InnerProduct`/`Cosine`. |
| `hnsw_seed` | `true` | Descend native HNSW upper layers to obtain the beam entry point (skips KMeans probe and RoutingPQ scoring). |
| `pf2hop` | `true` | Prefetch two graph hops ahead during `SQ4U` beam expansion (effective when `hnsw_seed` is active). |
| `n_probe` | `1` | Coarse cluster probe count when falling back to legacy KMeans + RoutingPQ seeding. |
| `max_visits` | `0` | Legacy auto-`ef` estimator (`max(4 * k_beam, max_visits)` if `ef == 0`). `0` = auto (does not impose a hard visit cap during search). |
| `rerank_factor` | `0` | Legacy multiplier (`rerank_factor * k` candidates for rerank when `rerank_n == 0`). |
| `n_cluster_probe` | `0` | Initial centroid lookup cluster count for legacy 2-level probe (`0` = engine default `4`). |
| `n_cluster_seeds` | `0` | Legacy per-cluster seed override (`0` = use `Config::advanced.n_cluster_seeds`). |
| `cap_cluster_members` | `0` | Cap on members scored per probed cluster (`0` = all). |
| `adaptive_probe_ratio` | `0.0f` | Drops probed clusters whose centroid distance exceeds `(1 + ratio)` times the nearest cluster (`0.0f` = disabled). |
| `presort_seed_mult` | `0` | In legacy `FP16` beam, pre-filters to top `ef * presort_seed_mult` seeds by RoutingPQ score (`0` = disabled). |
| `scan_reorder` | `-1` | `> 0` activates `ScanTier` partition scan with this candidate cap instead of graph beam search (requires RoutingPQ + FP16 vectors). |

---

## 5. Environment Variables

| Variable | Effect |
| --- | --- |
| `AF_SCAN_QBITS` | Bit width (`4..8`) of the quantized LUT in `ScanTier`. Default `6` (`5` for residual `RoutingPQ`). |
| `AF_SCAN_GLOBAL` | `0`/`1` forces the global batch `ScanTier` scheduler off/on (AVX2 + OpenMP with `>= 4` threads and `>= 256` queries). |
| `AF_DUMP_IDS` | `arcflare bench` only: path to dump result IDs (`int32`, `-1` padded). |
