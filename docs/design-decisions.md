# ArcFlare Design Decisions & Negative Results

Concise record of key architectural decisions, compatibility invariants, and measured negative results retained for maintainers.

## Shipped Design Decisions

### SQ4U & Single-Cache-Line Co-location

- **Decision**: `SQ4U` (`mt_sq4u.bin` v4) uses a per-dimension offset `lo_d` and a single global quantization step `s`, eliminating per-vector metadata (`max`/`norm`/`min`/`inv15`) so each node evaluation fits in a single 64-byte cache line for `d_eff <= 128`.
- **Rationale**: Splitting per-vector metadata into a separate array keeps 2 cache-line misses per evaluation and regresses `solo 1T` throughput by ~26% relative to co-located SQ4.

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

## Negative Results (Rejected Approaches)

Every proposal below was rejected after pre-registered A/B measurements failed the zero-regression gate. Do not re-introduce without a new A/B proof.

| Approach | Scope | Measured Result & Rejection Reason |
|---|---|---|
| **SetIndex 1-bit MinHash Routing** | `SetIndex` (`sig_bits > 0`) | Regressed vs exact AVX2 beam in A/B; kept opt-in with `sig_bits = 0` (exact beam) as default. |
| **ONNG Graft on QCB** | `Index` (`beam_mode=rpq`) | Failed `+10%` QCB A/B gate; native reconstruct not shipped. |
| **D6-B3 Aggregated FP16 Rerank on SQ4U** | `SQ4U` batch beam | Passed only 1/4 recall bands solo and failed contended gate (`pooled 1.0074 < 1.03`; only `+6.5..+7.1%` at `recall=0.99`). |
| **Build-Time Exact-Duplicate Deduplication (`DedupMap`)** | `build()` / search | Flag-off regressed `fashion-mnist` (`-0.3..-0.8%`), `sift` (`1.45%` dups) regressed `-1.5..-3.7%` across all 4 bands despite `nytimes +7..22%`. Reverted. |
| **Post-Build BFS Layer-0 Reachability Repair** | `build()` | Indistinguishable from A/A null on `fashion`/`lastfm`/`nytimes`; regressed `gist-960` (`recall -0.0011`, QPS ratio `< 1.0` across all 4 bands). Only read-only probe `tests/bench_reach_probe.cpp` retained. |
| **F2 Remove Short-Result Exact-Scan Fallback** | `searchImplFlat()` after `remove()` | Regressed `lastfm` in 3/4 bands below A/A lower bound (linker function-layout sensitivity). Unshipped; short-result checks remain XFAIL in `tests/test_fuzzfix_b.cpp` (`AF_FUZZ_STRICT=1` makes them fatal). |

## Verification & Benchmarking Invariants

- **Zero Performance Regression**: New features or refactors must preserve bit-identical default search paths or prove zero regression under `flock`-serialized, same-index A/B testing (`1T` and `1T+31` contended).
- **ISA Verification Split**: Local AVX2 hosts validate AVX2 correctness and performance; AVX-512 and NEON (`aarch64`) paths must include scalar-parity unit tests verified in CI or on AVX-512 hardware.
