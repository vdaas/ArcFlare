<!-- doctest: template cmake tests/doctest/README.cmake.in -->

# Build and Install

## Requirements

| Dependency   | Requirement                     | Notes                                                                                                                                            |
| ------------ | ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| **OS**       | Linux                           | Uses `sched_getaffinity` for thread pinning and huge-page hints in the CLI.                                                                      |
| **CPU**      | x86-64 (or AArch64)             | AVX2 is the baseline; AVX-512 (`F`, `BW`, `VL`, `VNNI`, `VBMI`, `VPOPCNTDQ`) is enabled when targeted. Scalar fallback exists (`-mno-avx2`).     |
| **Compiler** | C++23 (`CMAKE_CXX_STANDARD 23`) | Tested with Clang 22/23 and GCC 15/16.                                                                                                           |
| **CMake**    | `>= 3.20`                       |                                                                                                                                                  |
| **OpenMP**   | Optional (recommended)          | Enables parallel `build` and `searchBatch`.                                                                                                      |
| **HDF5 (C)** | Optional                        | Enables `.h5`/`.hdf5` in `arcflare` CLI (`-DARCFLARE_CLI_ENABLE_HDF5=ON`) and HDF5 tools (`build_index`, `bench_set_index`, `test_recall_annb`). |

`-march=native` is used for `Release` builds unless `ARCFLARE_MARCH` is set.

## Build from Source

<!-- doctest: skip clones the repository itself over the network; the checkout under test already exists -->

```bash
git clone https://github.com/vdaas/ArcFlare.git
cd ArcFlare
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Build outputs: `build/libarcflare.a`, `build/cmd/arcflare` (CLI), `build/tests/test_*`, and tools (`build_index`, `bench_set_index`).

## CMake Options

| Option                     | Default          | Description                                                                                                              |
| -------------------------- | ---------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `ARCFLARE_BUILD_TESTS`     | `ON` (top-level) | Build the CTest suite and benchmark/index CLI tools (`OFF` when consumed via `add_subdirectory()`).                      |
| `ARCFLARE_BUILD_CLI`       | `ON` (top-level) | Build the `arcflare` CLI (`OFF` via `add_subdirectory()`). Builds even without HDF5 (`.fvecs`/`.bvecs`/`.csv`/`.jsonl`). |
| `ARCFLARE_CLI_ENABLE_HDF5` | `ON`             | Enable `.h5`/`.hdf5` input and `arcflare bench` when HDF5 is available.                                                  |
| `ARCFLARE_MARCH`           | empty            | Override `-march=` (empty = `native`). Use `-DARCFLARE_MARCH=x86-64-v3` for portable AVX2 builds without AVX-512.        |
| `ARCFLARE_ENABLE_LTO`      | `OFF`            | Enable ThinLTO (`-flto=thin` on Clang) / LTO (`-flto=auto -ffat-lto-objects` on GCC) for `Release`/`RelWithDebInfo`.     |
| `ARCFLARE_PREFER_512`      | `OFF`            | Pass `-mprefer-vector-width=512` on AVX-512 targets for `Release`/`RelWithDebInfo`.                                      |

## System Install

<!-- doctest: skip long Release build of every test and tool plus an install into /usr/local; covered by the AVX-512 SIMD Kernel Tests workflow -->

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local
cmake --build build --parallel
cmake --install build
```

Installs `lib/libarcflare.a`, `bin/arcflare`, `include/arcflare/*.hpp`, and CMake package config files in `lib/cmake/ArcFlare/` exporting `arcflare::arcflare`.

## Use from CMake

<!-- doctest: run -->

```cmake
set(ARCFLARE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ARCFLARE_BUILD_CLI   OFF CACHE BOOL "" FORCE)
add_subdirectory(arcflare)                 # e.g. a git submodule

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE arcflare)   # propagates include path, C++23, OpenMP
```

## Language Bindings

| Binding                                  | Directory                                 | Build Command & Prerequisites                                                                                                                                           |
| ---------------------------------------- | ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Python** (`arcflare` + `arcflare_ext`) | [`sdks/python`](../sdks/python)           | `pip install ./sdks/python` (Python >= 3.9, `numpy`, `nanobind >= 3.1.0`, `scikit-build-core >= 1.2.0`).                                                                |
| **C**                                    | [`sdks/c`](../sdks/c)                     | `cmake -S sdks/c -B build-c && cmake --build build-c` -> `libarcflare_c.a`, header [`sdks/c/include/arcflare_c.h`](../sdks/c/include/arcflare_c.h).                     |
| **Go** (`cgo`)                           | [`sdks/go/arcflare`](../sdks/go/arcflare) | `make -C sdks/go/arcflare test` builds the C library and runs `go test` (`github.com/vdaas/arcflare-go`).                                                               |
| **Rust**                                 | [`sdks/rust`](../sdks/rust)               | `cargo test` in `sdks/rust` (`arcflare-sys` builds the C library via CMake and links LLVM `libomp` `-lomp`).                                                            |
| **TypeScript** (`bun:ffi`)               | [`sdks/typescript`](../sdks/typescript)   | `cmake --build sdks/c/build --target arcflare_c_shared` builds `libarcflare_c.so`; `(cd sdks/typescript && bun test)` runs the Bun test suite.                          |
| **WebAssembly** (`@vdaas/arcflare-wasm`) | [`sdks/wasm`](../sdks/wasm)               | `(cd sdks/wasm && ./scripts/build.sh)` via Emscripten (or `nix shell nixpkgs#emscripten`); builds SIMD128 single-thread + pthreads dual targets and runs `node --test`. |
