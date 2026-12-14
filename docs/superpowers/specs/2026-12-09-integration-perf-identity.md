# Integration branch swarm/integration-20261209: perf-identity check against the base

Base = 216e33b (origin/main, merge of PR #5). New = the integration branch (all approved branches combined, see CONTEXT.md
D7 to D13). Same compiler (clang++), flags (Release, `-O3 -march=native`) and host for both builds. The host is AVX2 only;
AVX-512 and ARM were not measured. No timing was run: the rule below is machine-code and result identity.

## Rule

Every search function must be instruction-identical to the base, except for the single float constant of fuzz fix 4
(`kQueryNormSqMin`, `include/arcflare/QueryNorm.hpp`, 1e-12f to 1e-30f, user-approved). Results (ids and distance float bits)
must be bit-identical. Build, update, save and load functions may differ.

## Compiled code (per function, `objdump -drC`)

Method: both `libarcflare.a` object files disassembled per function; addresses and branch-target addresses stripped; clang
constant-pool labels (`.LCPIn_m`) resolved to the constant's bytes (their numbering shifts when functions are added); string
labels, `.omp_outlined.N` numbering and placeholder call targets normalized (the real target is on the relocation line).

- `SetIndex.cpp.o`: byte-identical (105 / 105 functions).
- `ScanTier.cpp.o`: 138 of 139 functions identical. The one difference is `scanTierPrepareNormRot`, constant only.
- `Index.cpp.o`: 418 functions in the base, 437 in the new build.
  - Instruction differences (8): `insert`, `insertBatch`, `setRawFlat`, `fixHoleTombstones`, `buildSQ4U`, `load`, `loadMultiTier`,
    `save` (all build, update, load or save time).
  - Constant-only differences (20): `searchImplFlat`, `runPdsq8DirectOne`, `runBatchPdsq8Interleaved<2>`, `<4>`, and the 16
    instantiations `runBatchSq4uInterleaved<{2,4}, {16,32,64,128}, {false,true}>`. In each one relocation line differs: the
    constant `ccbc8c2b` (float 1.0e-12) becomes `6042a20d` (float 1.0e-30). The instruction text is the same.
  - Together with `scanTierPrepareNormRot` these are the 21 search-path functions that differ, by that one constant.
  - Added: the checksum helpers (`HashingInBuf`/`HashingOutBuf`/`StreamHash`), `store_tiny_angular_row`, `std::filesystem::exists`
    and `path` (D12), and `.omp_outlined` clones whose numbering moved. Removed: four `.omp_outlined.N` clones that were renamed.
  - 18 further functions differ only in string-literal numbering or a `.rodata` offset (error-message users such as
    `rebuildGraphSelf`, `retrainKMeans`, `saveRoutingPQ`).

## Results (ids and distance float bits)

`dumpres` (a small driver with the same load path as `arcflare bench`) was built once against the base library and once
against the new library, and both loaded the same champion indices (`/tmp/reach-idx/{sift-128-euclidean, nytimes-256-angular,
fashion-mnist-784-euclidean}`, written by the base code). For every test query (10 000) it writes k = 10 (id, distance bits)
pairs; the files were compared with `cmp`.

Configs per dataset (8): default ef 64, default ef 200, champion (`hnsw_seed`, `sq4u`, `pf2hop`) ef 22 / rerank_n 20 and
ef 85 / rerank_n 48, scan_tier (`scan_reorder=256`, `n_probe=8`), plus `searchBatchFlat` (8 threads) for default ef 64,
champion ef 85 and scan_tier. Result: 24 of 24 identical, 100 000 valid ids in each file. No dump run printed the "RoutingPQ store
stale ... rebuilt" line of D12 (the indices are fresh).

## `build_index` (1 thread, first 20 000 train rows of each dataset, two graph settings)

`ci` = `M=0` (benchmark path, graph comes from the hnswlib graft), `full` = `M=64`, gorder. Control: base against a second
base build, identical in every case (builds are deterministic).

| dataset | ci (M=0) | full (M=64) |
|---|---|---|
| sift-128 (L2) | identical except the checksum trailer | identical except the checksum trailer |
| fashion-mnist-784 (L2) | identical except the checksum trailer | identical except the checksum trailer |
| nytimes-256 (Angular) | identical except the checksum trailer | differs (expected, see below) |

"Except the checksum trailer": `aqindex` of the new build is the base file plus the 16-byte `AFIXSUM1` trailer (D8), every
other file is byte-identical. Totals: 50 files byte-identical, 5 `aqindex` files with only the extra trailer, 8 files different.

The 8 different files are all in nytimes `full`. In a Vamana build of an Angular dataset the first `min(n, 2000)` rows go
through `insert()`, whose rounding F1 changed (single fp32 rounding instead of double rounding; user-approved, see
`2026-12-09-fuzzfix-b-acceptance.md`, "Not covered: a Vamana build (M > 0) of an Angular dataset"). Measured here: of the 20 000
`raw_flat_` rows, 1998 differ and all the rest is identical, and the part of `aqindex` before `raw_flat_` is identical; the graph
and PQ files differ as a consequence. The benchmark path (`M=0`) is not affected.

## Not covered

AVX-512 / ARM code, search timing (not needed under the identity rule), full-size (1M) `build_index` output (20 000-row subsets
were used for determinism), Angular `M > 0` benchmark builds.
