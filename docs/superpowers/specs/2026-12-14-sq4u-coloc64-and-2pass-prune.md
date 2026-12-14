# SQ4U `stride <= 64` Colocation & 2-Pass Level-0 Pruning A/B Study (2026-12-14)

Branch: `swarm-mission/arcflare-native-hnsw-20261209` (worktree `mission-arcflare-native-hnsw`, base `ccc4a62` on `main` `b97e276`).
Target files evaluated: [`src/Index.cpp`](../../../src/Index.cpp), [`include/arcflare/HnswBuild.hpp`](../../../include/arcflare/HnswBuild.hpp), [`tests/test_sq4u.cpp`](../../../tests/test_sq4u.cpp).

---

## 1. Experiment A: `sq4u_nbr_blocks_` Co-location at `stride == 64`

### 1.1 Existing State Audit

Inspecting [`src/Index.cpp`](../../../src/Index.cpp) established:
- `ensureSq4uNbrBlocks()` already enables `sq4u_nbr_blocks_` up to `max_stride = 64` (2,560 MiB cap), and single-query `searchImplFlat()` already activates `sq4u_coloc_active` (`sq4u_score_coloc_sbv_lp<64, ...>`) for `stride == 64`.
- `searchBatch()` intentionally restricts `ensureSq4uNbrBlocks()` and `coloc_ok` to `sq4u_stride_ <= 32`.

### 1.2 Benchmark Setup

- **Hardware:** AMD Ryzen Threadripper 3990X (Zen 2, AVX2), 251 GiB RAM.
- **Dataset:** `u8_l2_128d` clustered integer L2 (`D = 128`, `sq4u_stride_ = 64`, `sigma = 0.24`, `scale = 18.0`, `nq = 2000`, `K = 10`).
- **Index:** `buildHnswGraph` (`M = 32`, `ef_construction = 400`, `32` threads) -> `reorderForLocality(BFS)` -> `buildSQ4U()` (`SQ4U + hnsw_seed + pf2hop`, `rerank_n = 0`).
- **Pinning:** Build ran on 32 threads unpinned; 1T `search()` and 1T `searchBatchFlat()` were pinned to CPU 4 (`sched_setaffinity`); 8T and 32T `searchBatchFlat()` ran unpinned. All QPS values are 3-run medians.

### 1.3 Single-Query `search()` (1T Pinned): `coloc=ON` vs `coloc=OFF` & Prefetch Tuning

| Scale | RSS (`sq4u_nbr_blocks_`) | Mode | `ef=24` QPS | `ef=48` QPS | `ef=96` QPS | `ef=140` QPS | `ef=220` QPS |
|---|---:|---|---:|---:|---:|---:|---:|
| `N=200k` | 423 MB (`520 -> 943 MB`) | `coloc=OFF` | 43,573 | 23,775 | 12,125 | 8,806 | 6,143 |
| `N=200k` | 423 MB | `coloc=ON` (baseline) | 43,245 | **28,000 (+17.8%)** | **13,836 (+14.1%)** | **9,804 (+11.3%)** | **6,471 (+5.3%)** |
| `N=200k` | 423 MB | `coloc=ON` (`ni+8` pf) | 42,853 | 27,361 | 13,586 | 9,686 | 6,429 |
| `N=1M` | 2,319 MB (`2618 -> 4937 MB`) | `coloc=OFF` | 29,967 | 17,329 | 9,061 | 6,356 | 4,130 |
| `N=1M` | 2,319 MB | `coloc=ON` (baseline) | **41,797 (+39.5%)** | **24,150 (+39.4%)** | **12,120 (+33.8%)** | **8,441 (+32.8%)** | **5,376 (+30.2%)** |
| `N=1M` | 2,319 MB | `coloc=ON` (`ni+8` pf) | 41,413 | 23,910 | 11,929 | 8,314 | 5,269 |

- Recall@10 matched identically between `coloc=ON` and `coloc=OFF` (`0.5388..0.9725` at `200k`, `0.3794..0.8997` at `1M`).
- Changing `STREAM_PF` in `sq4u_score_coloc_sbv_lp` from `ni + 16 < u_cnt` to `ni + 8 < u_cnt` regressed solo 1T QPS by `~1–1.5%` (redundant prefetching with `pf2hop`). Reverted.

### 1.4 Batch `searchBatchFlat()`: `coloc=OFF` (Baseline `<= 32` Guard) vs `coloc=ON` (`<= 64`)

| Scale | Threads | Mode | `ef=24` QPS | `ef=48` QPS | `ef=96` QPS |
|---|---|---|---:|---:|---:|
| `N=200k` | 1T | `coloc=OFF` (baseline) | **52,939** | **28,817** | **14,160** |
| `N=200k` | 1T | `coloc=ON` (`<= 64`) | 41,994 (-20.7%) | 23,762 (-17.5%) | 11,764 (-16.9%) |
| `N=200k` | 8T | `coloc=OFF` (baseline) | **413,295** | **224,075** | **109,753** |
| `N=200k` | 8T | `coloc=ON` (`<= 64`) | 257,559 (-37.7%) | 143,161 (-36.1%) | 73,215 (-33.3%) |
| `N=200k` | 32T | `coloc=OFF` (baseline) | **1,332,154** | **900,965** | **421,752** |
| `N=200k` | 32T | `coloc=ON` (`<= 64`) | 551,827 (-58.6%) | 232,073 (-74.2%) | 113,027 (-73.2%) |
| `N=1M` | 1T | `coloc=OFF` (baseline) | 33,138 | 18,804 | 9,774 |
| `N=1M` | 1T | `coloc=ON` (`<= 64`) | **37,788 (+14.0%)** | **21,285 (+13.2%)** | **10,664 (+9.1%)** |
| `N=1M` | 8T | `coloc=OFF` (baseline) | **223,367** | **129,581** | **68,495** |
| `N=1M` | 8T | `coloc=ON` (`<= 64`) | 197,649 (-11.5%) | 127,693 (-1.5%) | 66,731 (-2.6%) |
| `N=1M` | 32T | `coloc=OFF` (baseline) | **904,882** | **423,184** | **202,170** |
| `N=1M` | 32T | `coloc=ON` (`<= 64`) | 368,313 (-59.3%) | 177,420 (-58.1%) | 93,043 (-54.0%) |

**Verdict (Negative for `searchBatch` `stride=64`):** In `runBatchSq4uInterleaved`, `COLOC=true` prefetches all `u_cnt * 64` bytes in Stage A and scores all neighbors before `visited` filtering in Stage B. At `stride=64`, this saturates DRAM bandwidth on `8T/32T` (crashing `32T` QPS by `54–74%`). The existing `sq4u_stride_ <= 32` guard in `searchBatch()` is optimal and is preserved unchanged. Added `testColoc64Equivalence` to [`tests/test_sq4u.cpp`](../../../tests/test_sq4u.cpp) to lock down `stride == 64` colocation correctness.

### 1.5 Follow-up: Visited-Filtered Colocated Gather in `runBatchSq4uInterleaved` (`stride == 64`)

Tested whether filtering `visited` in Stage A first and then gathering ONLY unvisited neighbor blocks from `sq4u_nbr_blocks_` (`u_blk + ni * STRIDE`) via `sq4u_score_unvis_lp<64>` (`coloc64_batch_visfilt`) avoids the DRAM bandwidth crash on `searchBatchFlat()`:

| Scale | Threads | `coloc=OFF` (`ef=24/48/96` QPS) | `coloc64_batch_visfilt` (`ef=24/48/96` QPS) | Delta |
|---|---|---:|---:|---:|
| `N=200k` | 1T | **53,621 / 29,516 / 14,506** | 45,866 / 25,541 / 13,175 | -14.5% / -13.5% / -9.2% |
| `N=200k` | 8T | **406,138 / 222,398 / 112,048** | 265,616 / 146,338 / 79,049 | -34.6% / -34.2% / -29.5% |
| `N=200k` | 32T | **1,303,541 / 926,450 / 439,436** | 755,603 / 308,603 / 152,353 | -42.0% / -66.7% / -65.3% |
| `N=1M` | 1T | 33,601 / 19,028 / 9,802 | **37,831 / 21,253 / 10,815** | +12.6% / +11.7% / +10.3% |
| `N=1M` | 8T | **242,599 / 133,729 / 70,302** | 210,956 / 125,599 / 65,863 | -13.0% / -6.1% / -6.3% |
| `N=1M` | 32T | **950,660 / 434,817 / 197,489** | 392,481 / 195,974 / 105,681 | -58.7% / -54.9% / -46.5% |

**Verdict (Negative):** Even after `visited` filtering, `sq4u_nbr_blocks_` (`2,319 MB` at `N=1M`, `423 MB` at `N=200k`) is ~35x larger than `sq4u_rec_` (`64 MB` at `N=1M`, `12.8 MB` at `N=200k`), which fits largely inside Zen 2's shared L3 across CCXs. Reading from `sq4u_nbr_blocks_` under `8T/32T` batch concurrency thrashes L3 and saturates DRAM, regressing `32T` by `46.5–66.7%`. Reverted `src/Index.cpp` cleanly to `ccc4a62`.

---

## 2. Experiment B: 2-Pass Level-0 Pruning Refinement (`HnswBuild.hpp`)

### 2.1 Tested Design

Evaluated adding an optional post-build level-0 refinement pass over the earliest `refine_fraction` of `order` (`searchLayerRefine` seeding from upper-layer descent + `self_id`'s existing neighbors while excluding `self_id` from `top`, followed by `selectNeighbors` + bidirectional seqlock edge updates with duplicate guard).

### 2.2 Pareto Results (`N = 200,000, D = 128`, `u8_l2_128d`, `M = 32`, `32T` build, `1T` pinned + `8T` batch)

| Variant | Build (s) | Avg Deg | `1T` Q@0.90 | `1T` Q@0.95 | `maxR` (`ef=220`) | `8T` Q@0.90 | `8T` Q@0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1p_efc400_a1.00` (baseline) | **2.58** | 34.65 | **12,693** | **8,589** | **0.9735** | **99,953** | **68,976** |
| `1p_efc400_a1.05` (alpha baseline) | 3.63 | 46.10 | **13,056** | **8,627** | 0.9728 | **100,798** | 68,936 |
| `1p_efc200_a1.00` | **1.77** | 32.16 | 12,288 | 8,193 | 0.9710 | 98,321 | 66,684 |
| `2p_early15_M` (`efc=400, frac=0.15, ef=200, M`) | 2.85 | 33.21 | 12,092 | 8,119 | 0.9715 | 98,632 | 67,126 |
| `2p_early15_M0` (`efc=400, frac=0.15, ef=200, M0`) | 2.87 | 33.88 | 12,275 | 8,243 | 0.9721 | 100,022 | 68,173 |
| `2p_early25_M0_a1.05` | 3.35 | 42.67 | 12,103 | 8,117 | 0.9724 | 94,561 | 64,853 |
| `2p_full_efc200_a1.00_M0` | 3.71 | 29.04 | 9,876 | — | 0.9338 | 79,003 | — |
| `2p_full_efc200_a1.05_M0` | 5.71 | 51.60 | 8,833 | — | 0.9261 | 71,786 | — |
| `2p_full_efc200_a1.05_M` | 4.13 | 38.40 | 8,321 | — | 0.9211 | 69,611 | — |
| `2p_full_efc400_a1.05_M0` | 6.58 | 51.68 | 10,736 | 6,064 | 0.9508 | 86,445 | 52,442 |

**Verdict (Negative — strictly Pareto-dominated):** Every tested 2-pass configuration was both slower to build and lower QPS/recall than 1-pass `1p_efc400_a1.00` (`2.58s`) and `1p_efc400_a1.05` (`3.63s`). Overwriting a node's full level-0 list in Pass 2 discards accumulated incoming reverse edges (dropping `avg_deg` to `29.04` and capping `maxR` at `0.9338` on full-pass `a=1.00`), and even early-node refinement (`15%`) lost `-3.3%` to `-4.0%` 1T QPS while adding `+0.29s` build overhead. Reverted `HnswBuild.hpp` cleanly to `ccc4a62`.

---

## 3. `HnswUpper` Integration (`HnswBuild.hpp` + Mutable Upper Hierarchy)

Merged `swarm-mission/arcflare-upper-layer-graph-20261209-015410-1170062-f1c4b1` (`ed660c1`) into `swarm-mission/arcflare-native-hnsw-20261209` and unified [`include/arcflare/HnswBuild.hpp`](../../../include/arcflare/HnswBuild.hpp) with mutable `HnswUpper`:
- **Shared level draw:** Removed duplicate `hnsw_splitmix64()` in `HnswBuild.hpp`; `HnswBuilder::build()` now calls `HnswUpper::drawLevel(seed_, id, M_)` directly.
- **Mutable native upper metadata:** `HnswBuilder::upper()` sets `u.n_nodes` and populates `u.native = true; u.np = {M, ef_construction, seed}` when `np.valid()`.
- **Persistence & dynamic maintenance:** `buildHnswGraph()`-constructed indices now persist `HNSM` trailers in `mt_hnsw_upper.bin` and automatically maintain `HnswUpper` across `insert()`, `insertBatch()`, and `remove()` (verified by `H8` in [`tests/test_hnsw_build.cpp`](../../../tests/test_hnsw_build.cpp), including entry-node removal and post-mutation `SQ4U` / `FP16` `hnsw_seed` search).
