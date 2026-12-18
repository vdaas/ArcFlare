<!-- Documentation code blocks are executed by scripts/run_doc_code.py (make doctest). Every fenced block needs a doctest marker (run or skip with a reason); use text fences for output and diagrams. -->
<!-- doctest: template cpp tests/doctest/README.cpp.in -->
<!-- doctest: template c tests/doctest/README.c.in -->
<!-- doctest: template go tests/doctest/README.go.in -->
<!-- doctest: template rust tests/doctest/README.rs.in -->
<!-- doctest: template cmake tests/doctest/README.cmake.in -->
<!-- doctest: template bash tests/doctest/README.bash.in -->
<div align="center">
<img src="./logo.png" width="50%" />
</div>

# ArcFlare

ArcFlare is a C++20 approximate nearest-neighbor (ANN) library for high-dimensional dense vectors, with a separate index for Jaccard similarity over sets. The dense index is a Vamana-style proximity graph (α-RNG pruning) that is searched with low-bit quantized distances (4-bit SQ4U, per-dimension 8-bit SQ8, 4-bit RoutingPQ) and finished with an exact fp16 re-rank. A second search mode, ScanTier, skips the graph and scans quantized partitions directly. Hot kernels use AVX2 and AVX-512 (VNNI, `vpshufb`, `vpopcntq`) and are selected at compile time.

- Metrics: L2, Angular/Cosine, InnerProduct (dense); Jaccard (`SetIndex`).
- Interfaces: C++ headers, `arcflare` CLI, Python (nanobind), C, Go (cgo), Rust.
- Platform: Linux, x86-64. AVX2 is the intended baseline; AVX-512 paths are used when compiled in (see [Requirements](#requirements)).
- License: Apache-2.0.

For a detailed description of the algorithms and data structures see [ArchitectureDesign.md](ArchitectureDesign.md).

## Contents

1. [Benchmarks](#benchmarks)
2. [How it works](#how-it-works)
3. [Requirements](#requirements)
4. [Build and install](#build-and-install)
5. [Quick start](#quick-start)
6. [Search results and distances](#search-results-and-distances)
7. [Configuration reference](#configuration-reference)
8. [Search engines and their prerequisites](#search-engines-and-their-prerequisites)
9. [Tuning guide](#tuning-guide)
10. [CLI reference](#cli-reference)
11. [Persistence and index layout](#persistence-and-index-layout)
12. [Concurrency model](#concurrency-model)
13. [Repository layout](#repository-layout)
14. [Testing](#testing)
15. [License](#license)

---

## Benchmarks

### Official ANN-Benchmarks (Dedicated Zen 5 AVX-512)

Official [ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks) (`run.py --parallelism 1 --count 10 --runs 3 --timeout 3600`, `Recall@10` with `epsilon = 1e-3`) evaluated on a dedicated bare-metal **AMD Ryzen AI MAX+ 395** host (Zen 5 AVX-512, 16 cores / 32 threads, 64 MiB L3, 121 GiB RAM, Linux `7.3.8-zen1`, commit `e83fbb5`; `2,532` `.hdf5` result files parsed in [results.json](docs/benchmarks/ann-benchmarks-zen5-avx512/results.json), full details in [benchmark report](docs/benchmarks/ann-benchmarks-zen5-avx512/README.md)).

> [!NOTE]
> - **Modes**: **1T** is single-query (`1` thread); **Batch** runs `--batch` across all cores.
> - **`NGT-qg`**: Excluded after 31/31 configurations failed inside Docker with `FlatObjectRepository: cannot reserve the region. size=67108864 errno=12(Cannot allocate memory)`.
> - **`Glass --batch`**: Returned `[-1]` / `[inf]` (`recall = 0.0`) across all 198 configs due to an upstream `ann-benchmarks` `glass` batch issue; `1T` `Glass` completed normally.

| Dataset | Mode | >= 0.90 Recall (ArcFlare / Best) | >= 0.95 Recall (ArcFlare / Best) | >= 0.99 Recall (ArcFlare / Best) |
| --- | --- | --- | --- | --- |
| `fashion-mnist-784-euclidean` | 1T | **98,568** vs 79,009 (**1.25x** Glass) | **98,568** vs 56,995 (**1.73x** Glass) | **65,237** vs 37,059 (**1.76x** Glass) |
| `fashion-mnist-784-euclidean` | Batch | **1,658,877** vs 153,255 (**10.82x** ScaNN) | **1,508,363** vs 153,255 (**9.84x** ScaNN) | **1,315,736** vs 107,631 (**12.23x** ScaNN) |
| `lastfm-64-dot` | 1T | **121,848** vs 100,838 (**1.21x** Glass) | **93,308** vs 67,683 (**1.38x** Glass) | **45,371** vs 29,321 (**1.55x** Glass) |
| `lastfm-64-dot` | Batch | **2,392,643** vs 175,987 (**13.60x** ScaNN) | **1,635,372** vs 159,096 (**10.28x** ScaNN) | **753,347** vs 112,368 (**6.70x** ScaNN) |
| `glove-25-angular` | 1T | **79,592** vs 65,196 (**1.22x** ScaNN) | **56,294** vs 44,916 (**1.25x** ScaNN) | **32,805** vs 18,079 (**1.81x** ScaNN) |
| `glove-25-angular` | Batch | **1,638,080** vs 170,009 (**9.64x** ScaNN) | **1,214,930** vs 161,230 (**7.54x** ScaNN) | **701,318** vs 106,287 (**6.60x** ScaNN) |
| `sift-128-euclidean` | 1T | **50,383** vs 38,072 (**1.32x** Glass) | **46,364** vs 28,567 (**1.62x** Glass) | **15,505** vs 11,526 (**1.35x** Glass) |
| `sift-128-euclidean` | Batch | **976,805** vs 111,005 (**8.80x** ScaNN) | **763,837** vs 97,084 (**7.87x** ScaNN) | **259,247** vs 73,430 (**3.53x** ScaNN) |

#### Per-Dataset Pareto Curves (1T & Batch)

![fashion-mnist-784-euclidean Pareto](docs/benchmarks/ann-benchmarks-zen5-avx512/fashion-mnist-784-euclidean.svg)

![lastfm-64-dot Pareto](docs/benchmarks/ann-benchmarks-zen5-avx512/lastfm-64-dot.svg)

![glove-25-angular Pareto](docs/benchmarks/ann-benchmarks-zen5-avx512/glove-25-angular.svg)

![sift-128-euclidean Pareto](docs/benchmarks/ann-benchmarks-zen5-avx512/sift-128-euclidean.svg)

### CI Multi-Engine Quick Sweep

The numbers below come from the `Benchmark` GitHub Actions workflow ([`.github/workflows/benchmark.yml`](.github/workflows/benchmark.yml)), run with `isa=avx512` and `profile=quick` on commit `3792fee` ([run 47955936330](https://github.com/vdaas/ArcFlare/actions/runs/47955936330)). Eight engines are compared on nine [ANN-Benchmarks](https://ann-benchmarks.com) datasets: ArcFlare, Glass, NGT-QG, ScaNN, USearch, FAISS-HNSW, HNSWlib, and NMSLIB (Jaccard only).

- Metric: `recall_annb` (a result counts if its distance is `<= d_k + 1e-3`, the ANN-Benchmarks epsilon definition), k = 10.
- Modes: **Solo 1T** is one query thread pinned to one core; **Batch** uses all vCPUs of the runner (4).
- Each cell is the QPS ratio of ArcFlare to the best competing engine that reached the recall threshold. ArcFlare was fastest in all 54 cells (9 datasets x 2 modes x 3 thresholds).

| Dataset | >= 0.99 Solo / Batch | >= 0.95 Solo / Batch | >= 0.90 Solo / Batch |
|---|---|---|---|
| fashion-mnist-784-euclidean | 2.34x / 2.26x | 2.36x / 2.07x | 2.64x / 2.28x |
| mnist-784-euclidean | 3.98x / 3.90x | 4.21x / 4.00x | 4.70x / 4.41x |
| lastfm-64-dot | 2.13x / 2.13x | 1.99x / 1.97x | 2.28x / 1.82x |
| nytimes-256-angular | 4.40x / 2.79x | 2.71x / 2.49x | 3.80x / 3.54x |
| sift-128-euclidean | 2.44x / 2.57x | 1.50x / 1.52x | 1.20x / 1.25x |
| glove-100-angular | 8.40x / 5.23x | 6.60x / 3.91x | 6.39x / 6.62x |
| glove-25-angular | 1.81x / 3.17x | 1.89x / 2.55x | 1.54x / 2.03x |
| gist-960-euclidean | 14.41x / 12.35x | 5.36x / 6.85x | 4.75x / 6.39x |
| kosarak-jaccard | 7.12x / 6.61x | 5.99x / 5.26x | 5.26x / 4.47x |

Read these results with the following in mind:

- **Shared CI hardware.** The jobs ran on GitHub-hosted runners with 4 vCPUs. Different jobs landed on different CPU models (for example Intel Xeon 6975P-C and AMD EPYC 9V45 / 9V74), so absolute QPS varies between jobs and engines of the same dataset can run on different CPUs. Treat the ratios as indicative; repeat the run on a dedicated machine before drawing fine-grained conclusions.
- **Per-dataset ArcFlare configuration.** [`scripts/ci_compare_bench.py`](scripts/ci_compare_bench.py) defines the configuration and parameter sweep per dataset: `sq4u` (SQ4U beam with HNSW upper-layer seeding) on fashion-mnist, mnist, nytimes, sift, glove-25, and gist; `fp16_hs` (fp16 beam with per-dimension SQ8 and HNSW seeding) on lastfm; `scantier_res` (ScanTier with residual RoutingPQ) on glove-100; and `SetIndex` on kosarak.
- **Graph source.** The `sq4u` and `fp16_hs` configurations search an HNSW-style graph (level 0 plus upper layers). The table above was produced with graphs built by hnswlib and imported into ArcFlare. ArcFlare can now build the same kind of graph itself (`arcflare hnsw-build`, see [Search engines](#search-engines-and-their-prerequisites)), and the CI script uses it by default (`hnsw_source` = `native`; set `hnsw_source` to `hnswlib` to import an hnswlib graph instead). In local single-core A/B runs on sift-128, glove-25 and lastfm, the native graph matched the imported one: QPS within run-to-run noise (one lastfm series was 3-6% faster) and recall between -0.0015 and +0.0036. The table has not been regenerated with native graphs yet. Build times are not part of the QPS ranking; the native build took 137 s versus 126 s for hnswlib on sift-128 and 149 s versus 61 s on glove-25 (32 threads).
- The `quick` profile sweeps a small number of operating points per engine; `full` sweeps more.

To reproduce the multi-engine comparison: `gh workflow run benchmark.yml -f isa=avx512 -f profile=quick` (inputs `datasets`, `engines`, and `runner` are also available).

### Local ISA benchmark

`make bench` runs the existing **ArcFlare-only quick sweep**, defaulting to
`fashion-mnist-784-euclidean`. It uses the same launcher that CI can call directly:

<!-- doctest: skip runs the ISA benchmark launcher (full Release build, dataset download, long sweep); exercised by the benchmark workflow -->
```bash
make bench
make bench ISA=avx2 BENCH_ARGS='--jobs 4 --data-dir ./data'
python3 scripts/bench_isa.py --isa avx2 --check   # CPU probe only
python3 scripts/bench_isa.py --isa avx2 --dataset fashion-mnist-784-euclidean
```

`BENCH_ARGS` is a list of trusted shell words that Make expands directly in the
recipe. Quote arguments as you would in a shell; do not pass untrusted input.

Profiles are `auto` (default), `avx2` (`haswell`), `avx512` (`icelake-server`),
`neon` (`armv8-a+simd`), and `non-simd`. The launcher checks Linux CPU flags
across the reported CPUs, including the target's prerequisites beyond AVX2 or
AVX-512 alone. `auto` chooses AVX-512, then AVX2, then non-SIMD on x86-64;
on AArch64 it chooses NEON if ASIMD and FP are present, otherwise non-SIMD if
FP is present. An explicit profile never falls back. `--check` only probes the
host: **0** means available, **77** means unavailable (CI can retry on another
host), and other nonzero statuses are errors. A normal run fails if the requested
profile is unavailable or the build, codegen check, driver, or report validation fails.

The benchmark builds in `build-bench-<resolved-isa>/` and checks the actual
`libarcflare.a` with `objdump` before running the driver: YMM without any
AVX-512 instructions for AVX2, ZMM for AVX-512, and vector arithmetic for NEON.
These are checks of emitted code, not per-query kernel traces. `non-simd` uses
`x86-64 -mno-avx` or `armv8-a+nosimd` and disables both loop and SLP
auto-vectorization. The AArch64 non-SIMD check rejects ASIMD instructions but
allows scalar FP; x86-64 SSE register/ABI use is still allowed. These settings do
not alter the regular CMake build. The launcher targets native Linux x86-64 and
little-endian AArch64 only; the NEON profile enables the compiler to vectorize,
not a separate set of hand-written NEON kernels.

**Requirements:** For `--check`, only Python 3.10+ and Linux `/proc/cpuinfo`.
For the benchmark, also install CMake, Make, a C++20 GCC or Clang toolchain,
HDF5 development files, native GNU `objdump` (binutils), and `taskset` (util-linux).
OpenMP is recommended for parallel runs. Install `numpy` and `h5py` for the
Python interpreter in `PATH`, plus `hnswlib` for datasets that build an HNSW graft
(including the default dataset), e.g. `python3 -m pip install numpy h5py hnswlib`
in a virtual environment. No extra environment variables are required.

The driver downloads a missing dataset from ANN-Benchmarks to
`.cache/bench-isa/data/` by default; use `--data-dir` to point at an existing
HDF5 cache or choose another download location. `--dataset` accepts the names
in `scripts/ci_compare_bench.py`; `--jobs` controls build parallelism (default 4),
not benchmark threads. Scratch indices are rebuilt for each run and discarded.
On success the launcher prints the paths to `<dataset>.json` and `<dataset>.md`
in `build-bench-<resolved-isa>/results/<unique-run>/`. Both reports become visible
together through a single directory rename. Failures before the rename publish
nothing; prior successful runs are kept. Compare recall and QPS on the same
host, with the same dataset and CPU allocation.

---

## How it works

```text
 build                                                  search
 -----                                                  ------
 raw vectors                                            query
   |  SignQuantizer + sign-distance beam                  |  SRHT rotation
   |  alpha-RNG pruning  -> CSR graph (SoAGraph)          |
   v                                                      v
 buildMultiTier():                                      seeding: KMeans probe + RoutingPQ
   SRHT -> KMeans -> RoutingPQ (K=16, 4-bit)            or HNSW upper-layer descent (opt-in)
   packed neighbor-code blocks                            |
   (optional) SQ4U store, HNSW upper layers, reorder      v
                                                        beam over the graph (fp16 / SQ8 / SQ4U)
                                                        or ScanTier partition scan (LUT16)
                                                          |
                                                          v
                                                        exact fp16 re-rank -> top-k
```

1. **Graph construction.** Vectors are inserted one at a time (`insert`) or in parallel batches (`insertBatch`). Candidate neighbors come from a sign-distance beam over 2-bit sign/magnitude codes; α-RNG pruning, with an α that grows with the quantization noise, selects up to `max_edges` neighbors. Graph quality can be improved afterwards with `rebuildGraphBruteForce` or `rebuildGraphSelf`. Alternatively `buildHnswGraph` replaces the graph with a natively built HNSW graph (level 0 plus the upper layers used by `hnsw_seed`), or the graph can be imported from hnswlib.
2. **Multi-tier structures.** `buildMultiTier()` rotates all vectors with a structured random Hadamard transform (SRHT), trains a KMeans coarse quantizer and a 4-bit RoutingPQ codebook (16 centroids per subspace, so a subspace lookup table fits one `vpshufb` register), and packs each node's neighbor codes into 16-wide blocks.
3. **Search.** A query is rotated, seeded (KMeans probe plus RoutingPQ scoring, or an HNSW upper-layer descent), expanded over the graph with a quantized or fp16 distance kernel, and the best candidates are re-scored exactly from the fp16 vectors. With `scan_reorder > 0` the graph is bypassed and quantized partitions are scanned instead.
4. **Locality.** `reorderForLocality` (BFS, RCM, or GORDER) permutes node IDs so neighbors are close in memory. It does not change results.

Components: [`SoAGraph`](include/arcflare/SoAGraph.hpp) (graph storage), [`SignQuantizer`](include/arcflare/SignQuantizer.hpp) and [`SignDistance`](include/arcflare/SignDistance.hpp) (construction-time distance), [`AlphaRNGPruner`](include/arcflare/AlphaRNGPruner.hpp), [`SRHT`](include/arcflare/SRHT.hpp), [`KMeansCentering`](include/arcflare/KMeansCentering.hpp), [`RoutingPQ`](include/arcflare/RoutingPQ.hpp) and [`AnisoPQ`](include/arcflare/AnisoPQ.hpp), [`Sq4u`](include/arcflare/Sq4u.hpp), [`HnswUpper`](include/arcflare/HnswUpper.hpp) and [`HnswGraft`](include/arcflare/HnswGraft.hpp), [`SetIndex`](include/arcflare/SetIndex.hpp), and the `src/ScanTier.cpp` scan tier.

---

## Requirements

| Dependency | Requirement | Notes |
|---|---|---|
| OS | Linux | The CLI uses `sched_getaffinity`; huge-page hints and thread pinning are Linux-specific. |
| CPU | x86-64 | AVX2 is the intended baseline. AVX-512 (F, BW, VL, VNNI, VBMI, VPOPCNTDQ) is used when the compiler targets it. Without AVX2 the code compiles to scalar paths (covered by a test that builds with `-mno-avx2`). Other architectures are not tested. |
| Compiler | C++20 (`CMAKE_CXX_STANDARD 20`) | Developed with GCC and Clang (checked with GCC 15 and Clang 22). Older compilers are not tested. |
| CMake | >= 3.16 | |
| OpenMP | Optional | Parallel build and `searchBatch`. Without it everything runs single-threaded. |
| HDF5 (C) | Optional | Required for the `arcflare` CLI, `build_index`, `bench_set_index`, and `test_recall_annb`. |

`-march=native` is added for Release builds unless you set `ARCFLARE_MARCH`. A binary built with `native` runs only on CPUs that support the same instruction sets.

---

## Build and install

<!-- doctest: skip clones the repository itself over the network; the checkout under test already exists -->
```bash
git clone https://github.com/vdaas/ArcFlare.git
cd ArcFlare
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Artifacts: `build/libarcflare.a`, `build/cmd/arcflare` (CLI, needs HDF5), `build/tests/test_*`, and the tools `build/tests/build_index`, `build/tests/bench_set_index`, `build/tests/graft_hnsw_graph` (HDF5 where noted above).

### CMake options

| Option | Default | Description |
|---|---|---|
| `ARCFLARE_BUILD_TESTS` | `ON` | Build the tests and tools. |
| `ARCFLARE_BUILD_CLI` | `ON` | Build the `arcflare` CLI (skipped with a warning when HDF5 is missing). |
| `ARCFLARE_MARCH` | empty | Value for `-march=`. Empty means `native`. Example: `-DARCFLARE_MARCH=x86-64-v3` for an AVX2 build without AVX-512. |
| `ARCFLARE_ENABLE_LTO` | `OFF` | Enable LTO/ThinLTO (`-flto=thin` on Clang, `-flto=auto -ffat-lto-objects` on GCC) for Release/RelWithDebInfo builds. |
| `ARCFLARE_PREFER_512` | `OFF` | Prefer 512-bit vector width (`-mprefer-vector-width=512`) on AVX-512 targets for Release/RelWithDebInfo builds. |

### Install

<!-- doctest: skip long Release build of every test and tool plus an install into /usr/local; covered by the AVX-512 SIMD Kernel Tests workflow -->
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build build --parallel
cmake --install build
```

Installs `lib/libarcflare.a`, `bin/arcflare` (when built), `include/arcflare/*.hpp` (plus the bundled `unordered_dense.h`), and CMake package config files in `lib/cmake/ArcFlare/` (`ArcFlareConfig.cmake`, `ArcFlareConfigVersion.cmake`, `ArcFlareTargets.cmake`), so `find_package(ArcFlare)` is available and exports `arcflare::arcflare`.

### Use from CMake

<!-- doctest: run -->
```cmake
set(ARCFLARE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ARCFLARE_BUILD_CLI   OFF CACHE BOOL "" FORCE)
add_subdirectory(arcflare)                 # e.g. a git submodule

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE arcflare)   # propagates include path, C++20, OpenMP
```

### Language bindings

| Binding | Directory | Build |
|---|---|---|
| Python (`arcflare` + `arcflare_ext`) | [`sdks/python`](sdks/python) | `pip install ./sdks/python` (needs Python >= 3.9, `numpy`, `nanobind >= 3.1.0`, `scikit-build-core >= 1.2.0`). |
| C | [`sdks/c`](sdks/c) | `cmake -S sdks/c -B build-c && cmake --build build-c` produces `libarcflare_c.a`; header `sdks/c/include/arcflare_c.h`. |
| Go (cgo) | [`sdks/go/arcflare`](sdks/go/arcflare) | `make -C sdks/go/arcflare test` builds the C library and runs `go test`. Module path `github.com/vdaas/arcflare-go`. |
| Rust | [`sdks/rust`](sdks/rust) | `cargo test` in `sdks/rust`; `arcflare-sys` builds the C library with CMake. |

All bindings (Python, C++, C, Go, Rust) expose the unified `Config` / `AdvancedConfig` and `SearchConfig` / `AdvancedSearchConfig` API across `L2`, `Cosine`, `InnerProduct`, and `Hamming` (plus runnable samples under [`examples/`](examples)).

---

## Quick start

### Command line (HDF5 datasets in ANN-Benchmarks layout)

An ANN-Benchmarks file contains `train` (float32 `[N, D]`), `test` (float32 `[nq, D]`), `neighbors` (int32 `[nq, k]`), and `distances` (float32 `[nq, k]`).

<!-- doctest: run -->
```bash
# 1. Insert all training vectors; creates idx/aqindex.
build/cmd/arcflare batch-insert idx data.hdf5 64 l2          # args: max_edges metric

# 2. Build RoutingPQ/KMeans, reorder for locality, save into idx/.
build/cmd/arcflare build idx 256 1.2 gorder                  # args: k_clusters alpha reorder

# 3. Measure recall and QPS (k n_probe ef).
build/cmd/arcflare bench idx data.hdf5 10 16 60

# 4. Search a single test row and print "id,distance" lines.
build/cmd/arcflare search idx data.hdf5 0 10 16 60
```

`bench` exits with status 1 when `recall_id < 0.99`; this is intentional and not an error. The full list of subcommands is in the [CLI reference](#cli-reference).

### Python

<!-- doctest: run -->
```python
import numpy as np
import arcflare

X = np.random.rand(2_000, 128).astype(np.float32)             # float32, uint8, or packed uint8 for "hamming"

index = arcflare.Index(dimension=128, metric="l2", m=24, ef_construction=200)
index.build(X)                                                # fastest default pipeline: HNSW + Gorder + SQ4U

ids = index.search(X[0], k=10, ef=64)                         # int64[10]
batch = index.search_batch(X[:100], k=10, ef=64)              # int64[100, 10], parallel OpenMP

# Zero-overhead prepared-query hot loop (1T benchmark path)
out = np.empty(10, dtype=np.int64)
index.set_search_config(k=10, ef=64)
index.prepare_query(X[0], out)
index.run_prepared_query()

index.save("my_index")
loaded = arcflare.Index.load("my_index")
```

To search packed binary vectors under Hamming distance, pass `metric="hamming"` with `dimension` equal to the **bit count** (a multiple of 8):

<!-- doctest: run -->
```python
import numpy as np, arcflare

bits = 256
X_bin = np.random.randint(0, 256, size=(1_000, bits // 8), dtype=np.uint8)
bin_idx = arcflare.Index(dimension=bits, metric="hamming", m=24, ef_construction=200).build(X_bin)
bin_hits = bin_idx.search(X_bin[0], k=10, ef=64)
```

See [`examples/python/`](examples/python) for OOD adaptation (`build_ood`), `AdvancedConfig`, and dynamic updates.

### C++

<!-- doctest: run -->
```cpp
#include "arcflare/ArcFlare.hpp"

ArcFlare::Config cfg;
cfg.dimension       = 128;
cfg.metric          = ArcFlare::Metric::L2;   // L2, Cosine, InnerProduct, or Hamming (bits % 8 == 0)
cfg.m               = 24;
cfg.ef_construction = 200;

ArcFlare::Index index(cfg);
index.build(flat.data(), dataset.size());

ArcFlare::SearchConfig sc;
sc.k  = 10;
sc.ef = 64;
auto results = index.search(query.data(), sc);
```

Persistence, zero-allocation 1T search, and parallel batch search:

<!-- doctest: run -->
```cpp
index.save("my_index");
auto loaded = ArcFlare::Index::load("my_index");

ArcFlare::SearchContext ctx;                                 // one per thread; reuse across queries
std::vector<uint32_t> out_ids(sc.k);
std::vector<float> out_dists(sc.k);
loaded.searchInto(query.data(), sc, ctx, out_ids.data(), out_dists.data());
auto r = loaded.search(query.data(), sc);

auto batch = loaded.rawDense()->searchBatch(queries, loaded.resolveSearchParameters(sc), /*n_threads=*/0);
```

See [`examples/cpp/`](examples/cpp) for `Metric::Hamming`, `searchBatch`, `buildOod`, and `AdvancedConfig`.

### C

<!-- doctest: run -->
```c
#include <arcflare_c.h>

ArcFlare_Config cfg = arcflare_config_default(/*dimension=*/32, ARCFLARE_METRIC_L2);
ArcFlare_Index* idx = arcflare_create(&cfg);
if (!idx || arcflare_build_f32(idx, data, (size_t)n) != 0)
    fprintf(stderr, "error: %s\n", arcflare_last_error());

ArcFlare_SearchConfig sc = arcflare_search_config_default(/*k=*/5, /*ef=*/64);
ArcFlare_SearchResult out[5];
if (arcflare_query(idx, query, &sc, out) < 0)
    fprintf(stderr, "error: %s\n", arcflare_last_error());
arcflare_free(idx);
```

All functions return `0` (or result count `>= 0` for `arcflare_query*`) on success and `-1` on error (see `arcflare_last_error()`). Link with `libarcflare_c.a`, `-lstdc++`, and your OpenMP runtime.

### Go and Rust

<!-- doctest: run -->
```go
cfg := arcflare.DefaultConfig(32, arcflare.MetricL2)
idx, err := arcflare.NewWithConfig(cfg)
if err != nil { /* ... */ }
defer idx.Close()
err = idx.Build(data)
results, err := idx.Query(query, arcflare.DefaultSearchConfig(10, 64))
```

<!-- doctest: run -->
```rust
use arcflare::{Config, Index, Metric, SearchConfig};

let cfg = Config::new(32, Metric::L2);
let idx = Index::create(&cfg)?;
idx.build(&data)?;
let results = idx.query(&query, &SearchConfig::new(10, 64))?;
```

### Jaccard (`SetIndex`)

`SetIndex` indexes sets of `uint32` ids stored as CSR (`offsets[n+1]` as `uint64`, `items` as `uint32`). Rows may be unsorted and contain duplicates. The distance is `1 - |A ∩ B| / |A ∪ B|`.

<!-- doctest: run -->
```python
import numpy as np, arcflare_ext

rows = [np.unique(np.random.randint(0, 500, size=np.random.randint(5, 30))).astype(np.uint32)
        for _ in range(2000)]
offsets = np.zeros(len(rows) + 1, dtype=np.uint64)
offsets[1:] = np.cumsum([len(r) for r in rows])
items = np.concatenate(rows).astype(np.uint32)

idx = arcflare_ext.SetIndex(R=48, nn_k=64, alpha=1.2)
idx.build(offsets, items)                                      # dtypes are strict: wrong dtypes raise
ids = idx.search(rows[7].astype(np.int64), k=5, ef=64)         # query: int64 array of set elements
batch = idx.search_batch(offsets[:11].copy(), items[:int(offsets[10])], k=5, ef=64, n_threads=0)
```

---

## Search results and distances

Search returns `SearchResult{id, distance, routing_distance}` (C++), ids only (Python), or `{id, distance}` (C, Go, Rust), sorted by ascending distance. IDs are the insertion index of the vector, including after `reorderForLocality` (the internal permutation is undone through `id_to_external_`). Removed vectors never appear in results.

The returned `distance` depends on the metric and is computed from the fp16-stored vectors, so it carries fp16 rounding error (a vector queried against itself returns a small non-zero value):

| Metric | `distance` |
|---|---|
| `L2` | Euclidean distance (the square root is taken; values are not squared) |
| `Angular` / `Cosine` (treated identically) | Euclidean distance between the unit-normalized vectors, `sqrt(2 * (1 - cos))`, in `[0, 2]` |
| `InnerProduct` | `-dot(q, x)` |

Missing results (fewer than `k` live vectors) are padded with id `UINT32_MAX` in the flat APIs and `-1` in the Python batch API.

---

## Configuration reference

ArcFlare separates **basic parameters** (`Config`, `SearchConfig`) that users tune routinely from **advanced internals** (`AdvancedConfig`, `AdvancedSearchConfig`) whose defaults already match our ANN-Benchmarks and VIBE Pareto optima.

### Basic Build Configuration (`Config`)

| Field | Default | Description |
|---|---|---|
| `dimension` | 128 | Vector dimension (`float32`/`uint8`), or **bit count** (divisible by 8) for `Metric::Hamming`. |
| `metric` | `L2` | `L2`, `Cosine`, `InnerProduct` (MIPS), or `Hamming`. |
| `m` | 24 | HNSW graph degree (`16` for fastest build/low recall, `24–32` for balanced/high recall). |
| `ef_construction` | 200 | Construction beam width (`200` is optimal for most datasets). |
| `quantization` | `Auto` | `Auto` (`SQ4U` for dense, packed binary for `Hamming`), `SQ4U`, `PerDimSQ8` (recommended for OOD/IP), or `FP16`. |

### Basic Search Configuration (`SearchConfig`)

| Field | Default | Description |
|---|---|---|
| `k` | 10 | Number of nearest neighbors to return. |
| `ef` | 0 | Search beam width (`0` = `max(64, k)`). Primary recall/QPS knob. |
| `n_threads` | 0 | OpenMP threads for batch search (`0` = all cores). |

### Advanced Configuration (`AdvancedConfig` / `AdvancedSearchConfig`)

Rarely modified; defaults are tuned across ANN-Benchmarks and VIBE:
- **Build (`AdvancedConfig`)**: `alpha` (`1.0`, try `1.1` on high-degree cosine/IP), `m0` (`0` -> `2*m`), `upper_m` (`16`), `keep_pruned` (`false`), `pca_dim` (`-1` auto: `0` if `dim <= 256` else `256`), `reorder` (`true` Gorder/BFS), `seed` (`42`), `n_threads` (`0`), `batch_size` (`50000`), `k_clusters` (`32`), `n_entry_points` (`8`), `n_cluster_seeds` (`32`), and OOD bridge controls (`ood_k_use`, `ood_max_extra_deg`, `ood_max_total_deg`).
- **Search (`AdvancedSearchConfig`)**: `rerank_n` (`0` auto), `term_eps` (`-1.0` disabled; e.g. `0.02–0.05` for early exit on IP/cosine), `hnsw_seed` (`true`), `pf2hop` (`true` on SQ4U), plus low-level `ArcFlareIndex` fallback knobs.

### Low-level `ArcFlareIndex::Property` (expert / legacy API)

| Field | Default | Description |
|---|---|---|
| `dimension` | 128 | Input dimension (1 to 65535). |
| `metric` | `L2` | `L2`, `Angular`, `Cosine` (same as Angular), or `InnerProduct`. |
| `alpha` | 1.2 | α-RNG pruning strictness. Higher gives a sparser graph, higher QPS, lower recall. |
| `kappa` | 1.0 | Scales α with the quantization noise τ (`alpha_eff = alpha + kappa * tau`). 0 gives standard Vamana pruning. |
| `gamma_enq`, `gamma_term` | 0.15, 0.35 | Construction-time beam enqueue and termination thresholds (relative to the current k-th distance). |
| `k_prime_factor` | 2.0 | Candidate multiplier for the basic sign-distance search path. |
| `n_tau_samples` | 10000 | Kept for the serialized layout of `Property`. |
| `n_entry_points` | 8 | Number of graph entry points, chosen to be spread out (k-means++-style, 200 candidates per pick). |
| `max_edges` | 64 | Maximum number of forward edges kept per node by α-RNG pruning. Reverse links added by `insert`/`insertBatch` go to an overflow area and are merged into the CSR without re-pruning, so the final out-degree can be higher: in a 20,000-vector test built with `batch-insert` the mean degree was about twice `max_edges`. `rebuildGraphSelf` and `rebuildGraphBruteForce` re-derive each list from at most `max_edges` candidates. |
| `n_search_threads` | 0 | Thread count for `searchBatch` when `n_threads <= 0`. 0 means `omp_get_max_threads()`. |
| `k_clusters` | 0 | KMeans clusters. 0 selects `max(256, min(N / 1000, 4000000))` at `buildMultiTier()`. |
| `n_cluster_seeds` | 32 | Default seeds scored per probed cluster; overridden by `SearchParameters::n_cluster_seeds`. |

The Python constructor takes `dim, alpha=1.2, max_edges=64, angular=False, k_clusters=256, n_entry_points=8, n_cluster_seeds=32`. Note that its `k_clusters` default is 256, not the automatic 0.

### `SearchParameters` (per call)

| Field | Default | Description |
|---|---|---|
| `k` | 10 | Number of neighbors to return. |
| `ef` | 0 | Beam width. 0 selects `max(16 * k_beam, 128)`, where `k_beam = k * rerank_factor` when `rerank_factor > 1`, else `k`. With `max_visits > 0` the default is `max(4 * k_beam, max_visits)`. The value is raised to at least `k`. |
| `max_visits` | 0 | When > 0, estimates `ef` as `max(4 * k_beam, max_visits)` if `ef == 0` and disables the direct fast-path beam bypass; `0` = auto (not a hard stop cap during search). |
| `rerank_factor` | 0 | When > 1, the beam collects `rerank_factor * k` candidates and the exact re-rank returns the best `k`. |
| `rerank_n` | 0 | Explicit candidate count for the exact re-rank; overrides `rerank_factor`. |
| `n_cluster_probe` | 4 | Cluster count used for the initial centroid lookup. |
| `n_probe` | 0 | Clusters to probe for seeding. `> 0`: the nearest `n_probe` clusters by an exhaustive centroid scan (if the index has fewer clusters, the probe set is expanded from the nearest centroid's neighbors). `0`: automatic (L2: 3). `< 0`: skip the probe and seed from the global entry points (requires RoutingPQ). In ScanTier mode, `n_probe <= 0` means 16 and the value is capped at the cluster count. |
| `n_cluster_seeds` | 0 | Seeds per probed cluster; 0 uses `Property::n_cluster_seeds`. |
| `term_eps` | -1 | When `>= 0`, stop expanding once the best frontier distance exceeds `(1 + term_eps) * d_k`. -1 disables it. |
| `cap_cluster_members` | 0 | Cap on members scored per probed cluster (0 = all). |
| `adaptive_probe_ratio` | 0 | When > 0, drop probed clusters whose centroid distance exceeds `(1 + ratio)` times the nearest one. |
| `presort_seed_mult` | 0 | When > 0 (fp16 beam), keep the top `ef * presort_seed_mult` seeds by RoutingPQ score before the exact re-score. |
| `beam_mode` | `Auto` | `Auto`, `FP16`, or `SQ4U`. See [Search engines](#search-engines-and-their-prerequisites). |
| `scan_reorder` | -1 | `> 0` enables ScanTier with this candidate cap (needs RoutingPQ and fp16 vectors). |
| `hnsw_seed` | false | Seed the beam by descending the HNSW upper layers (built with `hnsw-build` or grafted). |
| `pf2hop` | false | Prefetch two hops ahead (only effective with `hnsw_seed`). |
| `sq4u` | false | Request the SQ4U beam under `Auto` (same as `beam_mode = SQ4U`). |
| `perdim_sq8` | false | Per-dimension SQ8 beam (angular only). |

In every case the search is always bounded by `ef`; a larger `ef` and a larger `n_probe` trade QPS for recall.

### Environment variables

| Variable | Effect |
|---|---|
| `AF_SCAN_QBITS` | Bit width (4 to 8) of the quantized LUT in ScanTier. Default 6 (5 for residual RoutingPQ). Lower values are faster and coarser. |
| `AF_SCAN_GLOBAL` | `0`/`1` forces the global batch ScanTier scheduler off/on. Default: on when `n_probe > 0`. It is used only in AVX2 + OpenMP builds with at least 4 threads and 256 queries in the batch. |
| `AF_DUMP_IDS` | `arcflare bench` only: path to which all result ids are written (int32, -1 padded). |

---

## Search engines and their prerequisites

All engines finish with an exact fp16 re-rank over `raw_flat_`. Which one runs depends on the parameters and on what the index contains.

| Engine | How to select | Needs |
|---|---|---|
| **fp16 beam** (default) | no flags | `buildMultiTier()` and the fp16 vectors (stored by `insert`/`save`). Seeded by the KMeans probe + RoutingPQ. For integer-valued L2 data an exact int8 store is built lazily and used for the beam. |
| **fp16 beam with HNSW seeding** | `beam_mode = FP16` **and** `hnsw_seed = true` | HNSW upper layers (`mt_hnsw_upper.bin`, from `hnsw-build`, `upper-build`, or a graft) and a non-`InnerProduct` metric (`RoutingPQ` is not required). With `beam_mode = Auto`, `hnsw_seed` alone does not activate (only `sq4u` or `perdim_sq8` requests do); a warning is printed once and the default seeding runs. |
| **SQ4U beam** | `beam_mode = SQ4U` (or `sq4u = true` with `Auto`) **and** `hnsw_seed = true` | An SQ4U store (`buildSQ4U()` / `arcflare sq4u-build`, persisted as `mt_sq4u.bin`), HNSW upper layers (`mt_hnsw_upper.bin`, from `hnsw-build`, `upper-build`, or a graft), and a non-`InnerProduct` metric (`RoutingPQ` is not required). If a prerequisite is missing, the engine warns once on stderr and the default beam runs. |
| **Per-dimension SQ8 beam** | `perdim_sq8 = true`, `beam_mode = FP16`, and `hnsw_seed = true` | Angular metric, `term_eps < 0`, HNSW upper layers, and a graph with no tombstones or overflow edges. For the fast paths the code dimension must be a multiple of 64 and at most 256 (a single trailing zero-padded dimension is handled). |
| **ScanTier** | `scan_reorder > 0` (Python: `scan_tier=True`) | RoutingPQ and fp16 vectors. Partition scan with a dynamic cutoff, then exact re-rank. Works with any metric; `rebuildRoutingPQ(m, avq, raw_space, residual)` can retrain the codebook in raw space or on centroid residuals for higher accuracy. |
| **Basic path** | `search(query, k)` before `buildMultiTier()` | Sign-distance beam over the construction-time codes, then fp16 re-rank. |

`beam_mode = Auto` requests SQ4U only when `sq4u = true` is also given; otherwise it uses the fp16 beam. An SQ4U request takes effect only when its prerequisites above are met.

### Where HNSW upper layers come from

The upper layers used by `hnsw_seed` (and the level-0 graph they sit on) can be built by ArcFlare itself or imported.

**Native build (no external library).** `buildHnswGraph` (`arcflare/HnswBuild.hpp`) runs the standard HNSW insertion procedure over the index's own fp16 vectors: geometric level draw (`mL = 1/ln(M)`), greedy descent, an `ef_construction` beam search per layer, diversity-based neighbor selection, and re-pruning of full lists. Level 0 keeps up to `2*M` links and upper layers up to `M`. Nodes are inserted in parallel; a single-threaded build is deterministic for a given seed. It supports L2 and Angular/Cosine, skips tombstoned nodes and (for Angular) zero vectors, and must run after `buildMultiTier()` and before `reorderForLocality()`.

- C++: `ArcFlare::buildHnswGraph(idx, HnswBuildParams{M, ef_construction, seed, n_threads})`.
- CLI: `arcflare hnsw-build <idx_dir> [M=32] [ef_construction=200] [reorder=none] [n_threads=0] [seed=42] [--alpha=1.0] [--keep-pruned=1] [--m0=0] [--upper-m=0]` (or `arcflare upper-build <idx_dir> [out_dir=<idx_dir>] [--m=32] [--efc=200] [--seed=42]` to build only `mt_hnsw_upper.bin` on an existing graph).
- Python: `idx.build_hnsw(M=32, ef_construction=200, n_threads=0, seed=42)`.

<!-- doctest: run -->
```python
import arcflare_ext
idx = arcflare_ext.ArcFlare(dim=128, max_edges=0, k_clusters=256)   # max_edges=0: skip the Vamana edges
idx.build(X)                                                        # insert + build_multi_tier
idx.build_hnsw(M=32, ef_construction=400)                           # replaces edges, adds upper layers
idx.reorder_locality("bfs")
idx.build_sq4u()
ids = idx.search_batch(X[:16], k=10, n_probe=1, ef=64, hnsw_seed=True, sq4u=True, beam_mode="sq4u")
```

`insert` / `insertBatch` do not update the upper layers; build them after the data is loaded, and rebuild after large changes.

**Import from hnswlib.** An hnswlib index written with `saveIndex` can be imported instead:

- C++: `ArcFlare::graftHnswGraph(idx, "index.bin")` (declared in `arcflare/HnswGraft.hpp`) and `graftAdjacencyFile` for a plain adjacency dump (`[uint64 N][uint32 deg, uint32 neighbors...]` per row).
- Tool: `build/tests/graft_hnsw_graph <idx_dir> <hnswlib_bin> <out_idx_dir> [reorder]`, where `reorder` is `none` (default), `bfs`, `rcm`, or `gorder`.
- Python: `idx.graft_hnsw(path)`.

Both paths replace the graph edges and rebuild the RoutingPQ neighbor blocks. Build the index first, then build or graft, then (optionally) `sq4u-build`. An imported hnswlib index must contain the same vectors in the same order as the ArcFlare index (labels map to row ids).

---

## Tuning guide

1. Sweep `n_probe` and `ef` first (or `scan_reorder` and `n_probe` in ScanTier). Keep the other parameters at their defaults until you need more.
2. `term_eps` (for example 0.2 to 0.4) and `presort_seed_mult` reduce work per query at some recall cost.
3. Build quality matters: `rebuildGraphBruteForce` gives the best graph but is O(N^2) distance work; `rebuildGraphSelf` is cheaper.
4. Call `reorderForLocality(GORDER)` before saving. It never changes results and usually improves speed on large indexes.
5. Angular datasets: construct with `MetricType::Angular` (Python: `angular=True`). Vectors are normalized internally.
6. Use one `SearchContext` per thread, or `searchBatch`/`searchBatchFlat`, to avoid per-query allocation.

### Memory footprint

```text
raw_flat_         N * D * 2 bytes                    fp16 vectors
sign/mag codes    N * 2 * ceil(D / 64) * 8 bytes     construction-time codes
CSR graph         4 bytes per edge + 4 * (N + 1)     degrees can exceed max_edges (see Property::max_edges)
RoutingPQ blocks  sum_i ceil(deg_i / 16) * ((M + 1) / 2 * 16 + 32) bytes   M = RoutingPQ subspaces
RoutingPQ codes   N * M bytes + N * 4 bytes
SQ4U store        N * stride bytes                   optional; stride = 16-byte multiple >= d_eff / 2
```

Example, a 20,000-vector random Gaussian set with D = 128, `max_edges = 64`, and M = 16, built with `arcflare batch-insert` and `build`, produced a 16.3 MB `aqindex` and a 27.9 MB `mt_routing_pq_store.bin`. The RoutingPQ store is the largest component because every node stores codes for each neighbor, and the mean degree there was about twice `max_edges` (9.1 blocks of 16 per node).

---

## CLI reference

```text
arcflare <subcommand> [args...]
```

Run a subcommand without arguments to print its usage. `idx_dir` is a directory containing `aqindex` and the `mt_*.bin` files.

| Subcommand | Usage | Description |
|---|---|---|
| `batch-insert` | `<idx_dir> <hdf5> [max_edges=64] [metric=l2] [n_threads=0] [batch_size=50000]` | Insert every `train` vector; creates `<idx_dir>/aqindex` if it does not exist. `metric` is `l2` or `angular`/`cosine`. |
| `insert` | `<idx_dir> <hdf5> <row>` | Insert `train[row]` and save the graph. |
| `build` | `<idx_dir> [k_clusters=256] [alpha=1.2] [reorder=gorder] [n_threads=0]` | Load `aqindex`, build the multi-tier structures, optionally reorder (`gorder`, `bfs`, `rcm`, `none`), and save. **Remaps internal IDs**; IDs from `get-object`, `remove`, or `update` before a `build` are invalidated. |
| `search` | `<idx_dir> <hdf5> <row> [k=10] [n_probe=16] [ef=60] [beam_mode=auto]` | Search `test[row]`; prints `id,distance` per line. |
| `bench` | see below | Recall and QPS against the HDF5 ground truth. |
| `hnsw-build` | `<idx_dir> [M=32] [ef_construction=200] [reorder=none] [n_threads=0] [seed=42] [--alpha=1.0] [--keep-pruned=1] [--m0=0] [--upper-m=0]` | Build a native HNSW graph (level 0 plus the `hnsw_seed` upper layers) from the stored vectors, optionally reorder, and save in place. Replaces the graph edges, so run it before `sq4u-build`. Reordering remaps IDs. |
| `upper-build` | `<idx_dir> [out_dir=<idx_dir>] [--m=32] [--efc=200] [--seed=42]` | Build native HNSW upper layers from an existing index and write only `<out_dir>/mt_hnsw_upper.bin`. |
| `sq4u-build` | `<idx_dir> [out_dir=<idx_dir>] [--pca-dim=N]` | Build the optional SQ4U store and write `mt_sq4u.bin`. |
| `update` | `<idx_dir> <id> <hdf5> <row>` | Replace a vector by id with `train[row]`. |
| `remove` | `<idx_dir> <id>` | Mark a vector as a tombstone. |
| `get-object` | `<idx_dir> <id>` | Print a stored vector. |
| `save` | `<src_idx_dir> <dst_dir>` | Copy the index files to another directory. |
| `load` | `<idx_dir>` | Load and summarize an index. |
| `info` | `<idx_dir>` | Show metadata and file sizes. |
| `config` | `<idx_dir>` | Show the index parameters. |

### `arcflare bench`

```text
arcflare bench <idx_dir> <hdf5_path>
  [k=10] [n_probe=16] [ef=60] [n_cluster_seeds=128] [presort_seed_mult=0] [n_threads=4]
  [beam_mode=auto] [adaptive_probe_ratio=0.0] [scan_reorder=-1]
  [rpq_m_retrain=0] [avq_threshold=-1] [term_eps=-1.0]
  [--cap-members=N] [--hnsw-seed=1] [--pf2hop=1] [--sq4u=1] [--perdim-sq8=1]
  [--rerank-factor=N] [--rerank-n=N] [--rpq-raw=1] [--rpq-res=1] [--retrain-k=N]
  [--save-dir=DIR] [--contend=N] [--batch=0|1]
```

Positional arguments are in the order shown; `--key=value` flags may appear anywhere. It prints `recall@k`, `agg_QPS`, `P50(us)`, `P99(us)`, and `recall_id` / `recall_annb`, and exits with status 1 when `recall_id < 0.99`.

- `--hnsw-seed`, `--pf2hop`, `--sq4u`, `--perdim-sq8`, `--cap-members`, `--rerank-*` set the corresponding `SearchParameters` fields.
- `--rpq-raw=1` / `--rpq-res=1` retrain RoutingPQ in raw space / on residuals before measuring; `rpq_m_retrain` sets the subspace count and `avq_threshold > 0` selects anisotropic training. `--retrain-k=N` retrains KMeans with N clusters. `--save-dir=DIR` saves the retrained index.
- `--contend=N` pins the measured thread to one core and runs N pinned background threads on the same queries (forces `n_threads=1`).

### Tools in `build/tests`

| Tool | Usage |
|---|---|
| `build_index` | `<hdf5_path> <out_dir> [max_edges=64] [k_clusters=256] [alpha=1.2] [metric=l2] [reorder=gorder] [rebuild_k=0] [n_threads=0] [batch_size=50000] [n_entry_points=32] [n_cluster_seeds=128]`. Builds a complete multi-tier index from an HDF5 file in one step. |
| `graft_hnsw_graph` | `<idx_dir> <hnswlib_bin_or_.adj> <out_idx_dir> [reorder]`. See [Where HNSW upper layers come from](#where-hnsw-upper-layers-come-from). |
| `bench_set_index` | Recall and QPS of `SetIndex` on a sparse Jaccard HDF5 file (for example kosarak-jaccard). |

---

## Persistence and index layout

```text
my_index/
  aqindex                        graph, sign quantizer, fp16 vectors, entry points (save / load)
  mt_meta.bin                    metric code, d_eff, meta version, RoutingPQ subspace count
  mt_srht.bin, mt_kmeans.bin     SRHT rotation, KMeans centroids
  mt_cids.bin                    cluster id per node
  mt_routing_pq_codebook.bin     RoutingPQ codebook
  mt_routing_pq_codes.bin        per-node RoutingPQ codes and norms
  mt_routing_pq_store.bin        packed neighbor-code blocks
  mt_idmap.bin                   internal -> external id map (only after reorder)
  bapq_perm.bin                  dimension permutation (BAPQ)
  saq_rots.bin                   per-subspace rotations (absent for raw-space RoutingPQ)
  mt_rpq_meta.bin                present for raw-space RoutingPQ
  mt_rpq_res.bin                 present for residual RoutingPQ
  mt_hnsw_upper.bin              optional: HNSW upper layers (native or grafted)
  mt_sq4u.bin                    optional: SQ4U store
```

Load the base graph first (`ArcFlareIndex::load(dir + "/aqindex")`), then `loadMultiTier(dir)`. Loading validates sizes, ranges, and cross-file consistency; a store that fails validation is discarded (for example a RoutingPQ with mismatched dimensions) and the corresponding engine is unavailable. The optional files may be absent; an index without them loads normally. `save()` itself does not synchronize concurrent writers: do not call it while inserting, removing, or rebuilding.

The `aqindex` file ends with a 16-byte integrity trailer (magic `AFIXSUM1` plus a 64-bit digest of every preceding byte). `load()` refuses a file whose digest does not match, whose trailer is cut short, or that has stray bytes after the body. Files written before the trailer existed have none and load unchanged without verification, and older readers ignore the trailer. A truncation exactly at the trailer boundary is indistinguishable from such an older file.

---

## Concurrency model

| Operation | Locking |
|---|---|
| `search`, `searchBatch`, `searchBatchFlat`, `size` | shared lock; any number of concurrent readers |
| `insert`, `insertBatch` (commit phase), `remove`, `rebuild`, `rebuildGraphBruteForce`, `rebuildRoutingPQ`, `retrainKMeans`, `reorderForLocality`, `replaceGraphEdges`, `setRawFlat` | exclusive lock; block readers |
| `save` | not locked; the caller serializes it against writers |

`rebuildGraphSelf` runs searches internally, so it takes the exclusive lock only for its setup and commit phases. `SearchContext` objects are not thread-safe: use one per thread (`searchBatch` does this for you). The C and Python bindings add a per-index reader-writer lock; the Python binding releases the GIL while waiting for it. `SetIndex::search` is safe to call concurrently with other searches; `build`, `load`, and searches must not overlap.

---

## Repository layout

```text
include/arcflare/   public headers (header-only components and the Index / SetIndex APIs)
src/                Index.cpp, IndexBuild.cpp, IndexDiskTier.cpp, IndexDynamic.cpp, IndexIO.cpp, IndexQuant.cpp, IndexRaBitQ.cpp, IndexRerank.cpp, IndexSearchBatch.cpp, ScanTier.cpp, SetIndex.cpp, SmallN.cpp (plus IndexInternal.hpp, IndexSearchInternal.hpp)
cmd/                arcflare CLI (main.cpp, sub_*.hpp)
tools/              cli_common.hpp (shared CLI helpers), hdf5_io.hpp (dataset reader and recall evaluation)
tests/              CTest cases and the build_index / bench_set_index / graft_hnsw_graph tools (HnswBuild.hpp is exercised by test_hnsw_build)
sdks/               c, go, python, rust bindings
scripts/            CI benchmark driver and report merger, documentation code-block runner (run_doc_code.py)
.github/workflows/  benchmark, SIMD test, documentation code test, and container workflows
ArchitectureDesign.md   algorithms and design notes
CONTEXT.md              design decisions and invariants (history)
```

---

## Testing

<!-- doctest: skip runs the whole CTest suite (long Release build of every test); covered by the AVX-512 SIMD Kernel Tests workflow -->
```bash
ctest --test-dir build --output-on-failure
python3 -m unittest discover -s scripts -p test_bench_isa.py
```

The CTest suite covers the SIMD kernels, graph invariants, persistence (including golden on-disk fixtures in `tests/data/`, regenerated only deliberately with `gen_golden_fixtures`, and corruption sweeps) and reorder equivalence (recall is bit-identical after `reorderForLocality`), ScanTier batch order independence, SQ4U, and `SetIndex`. A scalar fallback of the SQ4U kernel is built with `-mno-avx2` and tested separately. The `AVX-512 SIMD Kernel Tests` workflow builds with `-march=icelake-server` and with `-march=haswell` and runs the suite; the AVX-512 job runs natively when the runner supports every required feature and otherwise under Intel SDE (the SDE download must be pinned in `.github/workflows/avx512-simd-test.yml` before that job can run). Each SDK has its own tests (`sdks/c`, `sdks/go/arcflare`, `sdks/python/tests`, `sdks/rust/arcflare/tests`).

The fenced code blocks of this README, `ArchitectureDesign.md`, `CONTEXT.md`, and `docs/` are tests too: `make doctest` (`scripts/run_doc_code.py`, workflow `Documentation Code Tests`) builds the library, C SDK, and Python module on demand and runs the blocks of every language against them. A `<!-- doctest: run -->` marker before a block executes it; `<!-- doctest: skip <reason> -->` skips it with a stated reason; `text` fences (output, diagrams) need no marker; an unmarked block fails the run. Fixtures that complete a fragment (includes, `main()`, sample data) live in `tests/doctest/`, and `tests/doctest/skip_baseline.json` caps the number of skipped blocks per language. `make doctest-selftest` checks the runner itself, including deliberately broken blocks.

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
