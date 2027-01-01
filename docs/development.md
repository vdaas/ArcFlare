# Development and Testing

## Repository Layout

```text
include/arcflare/   Public C++ headers (unified ArcFlare.hpp, Index.hpp, BinaryIndex.hpp, SetIndex.hpp, SparseIndex.hpp, Filter.hpp, SIMD kernels)
src/                Core library implementation (Index*.cpp, UnifiedIndex.cpp, BinaryIndex.cpp, SetIndex.cpp, SparseIndex.cpp, IndexFiltered.cpp, FilteredScan.cpp, SmallN.cpp)
cmd/                arcflare CLI (main.cpp, sub_*.hpp)
tools/              CLI and HDF5 dataset / recall evaluation helpers
tests/              CTest unit/integration/fuzz/fixture tests and standalone tools
sdks/               C, Go, Python (nanobind), Rust, and TypeScript (Bun FFI) bindings + SDK test suites
examples/           Standalone runnable examples across all 6 languages
scripts/            Benchmark runners, chart generators, and doctest runner (run_doc_code.py)
docs/               Detailed documentation, benchmarks, architecture, and design decisions
.github/workflows/  CI workflows (SIMD tests, benchmarks, doctests, Docker builds)
```

## Running Tests

<!-- doctest: skip runs the whole CTest suite (long Release build of every test); covered by the AVX-512 SIMD Kernel Tests workflow -->

```bash
ctest --test-dir build --output-on-failure
python3 -m unittest discover -s scripts -p test_bench_isa.py
```

- **C++ CTest**: Covers SIMD kernels (AVX2, AVX-512, and `-mno-avx2` scalar parity), graph invariants, `AFIXSUM1`/`AFBNCSUM`/`AFUI` v2 & sidecar checksum persistence, atomic `flush`/`update` round-trips (`test_persistence_flush_update`), golden fixtures (`tests/data/`), `reorderForLocality` bit-identical recall, `SQ4U`, `BinaryIndex`, `SetIndex`, and unified `ArcFlare::Index`.
- **SDK Tests**:
  - C: `cmake -S sdks/c -B sdks/c/_build -DARCFLARE_C_BUILD_TESTS=ON && cmake --build sdks/c/_build && ctest --test-dir sdks/c/_build --output-on-failure`
  - Go: `make -C sdks/go/arcflare test`
  - Rust: `cargo test` inside `sdks/rust`
  - Python: `pytest sdks/python/tests`
  - TypeScript: `cmake --build sdks/c/build --target arcflare_c_shared && (cd sdks/typescript && bun test)`

## Documentation Code Tests (`make doctest`)

All runnable code blocks matching `*.md`, `docs/**/*.md`, and `sdks/**/*.md` (`examples/README.md` is not scanned) are executed against real compiled binaries and bindings by [`scripts/run_doc_code.py`](../scripts/run_doc_code.py):

- `make doctest`: builds `libarcflare.a`, C SDK, and Python extension on demand and runs every `<!-- doctest: run -->` block.
- `make doctest-selftest`: runs [`tests/doctest/test_run_doc_code.py`](../tests/doctest/test_run_doc_code.py) including negative syntax/failure tests.
- Every non-`text` fenced block must carry `<!-- doctest: run -->` or `<!-- doctest: skip <reason> -->`, and skip counts are ratcheted by [`tests/doctest/skip_baseline.json`](../tests/doctest/skip_baseline.json).
