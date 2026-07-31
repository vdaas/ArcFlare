# ArcFlare CLI (`arcflare` バイナリ) 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `cmd/` ディレクトリに単一バイナリ `arcflare` を追加し、12サブコマンド（insert / batch-insert / search / update / remove / build / save / load / get-object / info / config / bench）をCLIから実行できるようにする。

**Architecture:** ヘッダーonly サブコマンドモジュール方式。各サブコマンドは `cmd/sub_*.hpp` に `run_*()` 関数として実装し、`cmd/main.cpp` がディスパッチする。共有ロジック（タイミング、インデックスロード、メトリクス解析）は `cmd/common.hpp` に集約。HDF5ユーティリティは `tests/hdf5_io.h` から `tools/hdf5_io.h` に移動し両者から共有。

**Tech Stack:** C++20, CMake 3.16+, HDF5 C library, OpenMP (optional)

## Global Constraints

- C++20 必須 (`target_compile_features cxx_std_20`)
- エラー出力は `fprintf(stderr, "[tag] ...")` 形式で統一（例外なし）
- 成功時 exit(0)、失敗時 exit(1)
- インデックスのグラフファイルパスは `<idx_dir>/aqindex` 固定
- HDF5 入力のみ対応（fvecs/raw float 不要）
- `fp16_to_float` は `include/arcflare/VectorRecord.h` から利用

---

## ファイルマップ

| パス | 操作 | 役割 |
|---|---|---|
| `tools/hdf5_io.h` | 新規作成（tests/ から移動） | HDF5読み込み・recall計算 |
| `tests/hdf5_io.h` | 修正 | `../tools/hdf5_io.h` へのリダイレクト |
| `tests/ann_bench.cpp` | 修正 | `cmd/sub_bench.hpp` の薄いラッパーへ |
| `tests/build_index.cpp` | 修正 | `cmd/common.hpp` の `now_sec()` を使用 |
| `CMakeLists.txt` | 修正 | `add_subdirectory(cmd)` 追加 |
| `cmd/CMakeLists.txt` | 新規作成 | `arcflare` バイナリのビルドルール |
| `cmd/main.cpp` | 新規作成 | サブコマンドディスパッチ |
| `cmd/common.hpp` | 新規作成 | `now_sec()`, `now_us()`, `load_index()`, `parse_metric()`, `ensure_dir()` |
| `cmd/sub_bench.hpp` | 新規作成 | `run_bench()` |
| `cmd/sub_batch_insert.hpp` | 新規作成 | `run_batch_insert()` |
| `cmd/sub_build.hpp` | 新規作成 | `run_build()` |
| `cmd/sub_insert.hpp` | 新規作成 | `run_insert()` |
| `cmd/sub_search.hpp` | 新規作成 | `run_search()` |
| `cmd/sub_update.hpp` | 新規作成 | `run_update()` |
| `cmd/sub_remove.hpp` | 新規作成 | `run_remove()` |
| `cmd/sub_get_object.hpp` | 新規作成 | `run_get_object()` |
| `cmd/sub_info.hpp` | 新規作成 | `run_info()` |
| `cmd/sub_config.hpp` | 新規作成 | `run_config()` |
| `cmd/sub_save.hpp` | 新規作成 | `run_save()` |
| `cmd/sub_load.hpp` | 新規作成 | `run_load()` |

---

## Task 1: tools/hdf5_io.h の移動と tests/ 更新

**Files:**
- 新規作成: `tools/hdf5_io.h`
- 修正: `tests/hdf5_io.h`

**Interfaces:**
- Produces: `H5FloatDataset`, `H5IntDataset`, `h5_read_float()`, `h5_read_int()`, `compute_recall_k()` — 場所が `tools/hdf5_io.h` に移動（内容は変わらず）

- [ ] **Step 1: tools/hdf5_io.h を作成（tests/hdf5_io.h の内容をコピー）**

`tools/` ディレクトリを作成し、`tests/hdf5_io.h` をコピーする:
```bash
mkdir -p tools
cp tests/hdf5_io.h tools/hdf5_io.h
```

- [ ] **Step 2: tests/hdf5_io.h をリダイレクトに書き換える**

`tests/hdf5_io.h` の内容を以下に置き換える:
```cpp
#pragma once
#include "../tools/hdf5_io.h"
```

- [ ] **Step 3: ビルドが通ることを確認**

```bash
cmake --build build -j$(nproc) --target build_index ann_bench 2>&1 | tail -5
```

Expected: `[100%] Built target ann_bench` (エラーなし)

- [ ] **Step 4: コミット**

```bash
git add tools/hdf5_io.h tests/hdf5_io.h
git commit -m "refactor: move hdf5_io.h to tools/ for sharing between cmd/ and tests/"
```

---

## Task 2: cmd/ スキャフォールディング（CMakeLists.txt + main.cpp + common.hpp）

**Files:**
- 新規作成: `cmd/CMakeLists.txt`
- 新規作成: `cmd/common.hpp`
- 新規作成: `cmd/main.cpp`
- 修正: `CMakeLists.txt`（ルート）

**Interfaces:**
- Produces:
  - `now_sec() -> double` (common.hpp)
  - `now_us() -> double` (common.hpp)
  - `parse_metric(const std::string&) -> ArcFlare::MetricType` (common.hpp)
  - `load_index(const std::string& idx_dir) -> ArcFlare::ArcFlareIndex` (common.hpp)
  - `ensure_dir(const std::string& path) -> void` (common.hpp)
  - `arcflare` バイナリ（usage のみ、全サブコマンド stub）

- [ ] **Step 1: cmd/CMakeLists.txt を作成**

```cmake
cmake_minimum_required(VERSION 3.16)

find_package(HDF5 QUIET COMPONENTS C)
if(NOT HDF5_FOUND)
    find_library(HDF5_C_LIB NAMES hdf5 hdf5_serial hdf5-serial)
    if(HDF5_C_LIB)
        set(HDF5_C_LIBRARIES ${HDF5_C_LIB})
        set(HDF5_INCLUDE_DIRS "/usr/include" "/usr/include/hdf5/serial")
        set(HDF5_FOUND TRUE)
    endif()
endif()

if(NOT HDF5_FOUND)
    message(WARNING "HDF5 not found -- skipping arcflare CLI")
    return()
endif()

add_executable(arcflare_cli main.cpp)
set_target_properties(arcflare_cli PROPERTIES OUTPUT_NAME arcflare)
target_include_directories(arcflare_cli PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/tools"
    ${HDF5_INCLUDE_DIRS}
)
target_link_libraries(arcflare_cli PRIVATE arcflare ${HDF5_C_LIBRARIES})
target_compile_features(arcflare_cli PRIVATE cxx_std_20)
if(OpenMP_CXX_FOUND)
    target_link_libraries(arcflare_cli PRIVATE OpenMP::OpenMP_CXX)
endif()
install(TARGETS arcflare_cli RUNTIME DESTINATION bin)
```

- [ ] **Step 2: ルートの CMakeLists.txt に add_subdirectory(cmd) を追加**

`if(ARCFLARE_BUILD_TESTS)` ブロックの直後、`install()` ルールの前に追加:
```cmake
add_subdirectory(cmd)
```

- [ ] **Step 3: cmd/common.hpp を作成**

```cpp
#pragma once
#include "arcflare/Index.h"
#include "hdf5_io.h"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

inline double now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

inline double now_us() {
    using namespace std::chrono;
    return duration<double, std::micro>(steady_clock::now().time_since_epoch()).count();
}

inline ArcFlare::MetricType parse_metric(const std::string& s) {
    if (s == "angular" || s == "cosine")
        return ArcFlare::MetricType::Angular;
    return ArcFlare::MetricType::L2;
}

// Load graph from idx_dir/aqindex.
// Attempts loadMultiTier silently; continues if multi-tier files are absent.
inline ArcFlare::ArcFlareIndex load_index(const std::string& idx_dir) {
    auto idx = ArcFlare::ArcFlareIndex::load(idx_dir + "/aqindex");
    try { idx.loadMultiTier(idx_dir); } catch (...) {}
    return idx;
}

inline void ensure_dir(const std::string& path) {
    std::filesystem::create_directories(path);
}
```

- [ ] **Step 4: cmd/main.cpp を作成（全 run_*() は stub として前方宣言）**

```cpp
// cmd/main.cpp — arcflare CLI entry point
#include "common.hpp"
#include <cstdio>
#include <string_view>

// Forward-declare all subcommand entry points.
// Each is implemented in its own sub_*.hpp header included by this TU.
int run_insert(int argc, char** argv);
int run_batch_insert(int argc, char** argv);
int run_search(int argc, char** argv);
int run_update(int argc, char** argv);
int run_remove(int argc, char** argv);
int run_build(int argc, char** argv);
int run_save(int argc, char** argv);
int run_load(int argc, char** argv);
int run_get_object(int argc, char** argv);
int run_info(int argc, char** argv);
int run_config(int argc, char** argv);
int run_bench(int argc, char** argv);

// Stub implementations — replaced in later tasks
static int _stub(const char* name) {
    fprintf(stderr, "[Error] subcommand '%s' not yet implemented\n", name);
    return 1;
}
int run_insert(int, char** a)       { return _stub(a[0]); }
int run_batch_insert(int, char** a) { return _stub(a[0]); }
int run_search(int, char** a)       { return _stub(a[0]); }
int run_update(int, char** a)       { return _stub(a[0]); }
int run_remove(int, char** a)       { return _stub(a[0]); }
int run_build(int, char** a)        { return _stub(a[0]); }
int run_save(int, char** a)         { return _stub(a[0]); }
int run_load(int, char** a)         { return _stub(a[0]); }
int run_get_object(int, char** a)   { return _stub(a[0]); }
int run_info(int, char** a)         { return _stub(a[0]); }
int run_config(int, char** a)       { return _stub(a[0]); }
int run_bench(int, char** a)        { return _stub(a[0]); }

static void usage(const char* prog) {
    fprintf(stderr,
        "Usage: %s <subcommand> [args...]\n\n"
        "Subcommands:\n"
        "  insert        Insert one vector from HDF5 into an index\n"
        "  batch-insert  Insert all train vectors from HDF5 into an index\n"
        "  search        Search k-NN for one query vector from HDF5\n"
        "  update        Replace a vector by ID with an HDF5 row\n"
        "  remove        Remove a vector by ID\n"
        "  build         Build multi-tier ADC structures\n"
        "  save          Export index files to another directory\n"
        "  load          Verify and inspect a saved index\n"
        "  get-object    Retrieve a stored vector by ID\n"
        "  info          Show index metadata\n"
        "  config        Show build-time flags and index parameters\n"
        "  bench         Run ANN-Benchmarks recall/QPS evaluation\n"
        "\nRun '%s <subcommand>' with no args for per-command usage.\n",
        prog, prog);
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(argv[0]); return 1; }
    const std::string_view cmd = argv[1];
    if (cmd == "insert")       return run_insert(argc-1, argv+1);
    if (cmd == "batch-insert") return run_batch_insert(argc-1, argv+1);
    if (cmd == "search")       return run_search(argc-1, argv+1);
    if (cmd == "update")       return run_update(argc-1, argv+1);
    if (cmd == "remove")       return run_remove(argc-1, argv+1);
    if (cmd == "build")        return run_build(argc-1, argv+1);
    if (cmd == "save")         return run_save(argc-1, argv+1);
    if (cmd == "load")         return run_load(argc-1, argv+1);
    if (cmd == "get-object")   return run_get_object(argc-1, argv+1);
    if (cmd == "info")         return run_info(argc-1, argv+1);
    if (cmd == "config")       return run_config(argc-1, argv+1);
    if (cmd == "bench")        return run_bench(argc-1, argv+1);
    fprintf(stderr, "[Error] Unknown subcommand: %s\n", argv[1]);
    usage(argv[0]);
    return 1;
}
```

- [ ] **Step 5: CMake を再構成してビルド確認**

```bash
cmake -S . -B build 2>&1 | grep -E "Warning|Error|arcflare"
cmake --build build -j$(nproc) --target arcflare_cli 2>&1 | tail -5
```

Expected: `[100%] Linking CXX executable arcflare`

- [ ] **Step 6: バイナリの動作確認**

```bash
./build/cmd/arcflare 2>&1 | head -5
```

Expected: `Usage: ./build/cmd/arcflare <subcommand> [args...]`

- [ ] **Step 7: コミット**

```bash
git add cmd/ CMakeLists.txt
git commit -m "feat: scaffold arcflare CLI with stub subcommands and CMake integration"
```

---

## Task 3: sub_bench.hpp + ann_bench.cpp のリファクタ

**Files:**
- 新規作成: `cmd/sub_bench.hpp`
- 修正: `tests/ann_bench.cpp`
- 修正: `cmd/main.cpp`（stub を削除し `#include "sub_bench.hpp"` を追加）

**Interfaces:**
- Consumes: `now_us()` (common.hpp), `H5FloatDataset`, `H5IntDataset`, `h5_read_float()`, `h5_read_int()`, `compute_recall_k()` (hdf5_io.h), `ArcFlare::ArcFlareIndex::load()`, `ArcFlare::SearchParameters`, `ArcFlare::SearchContext`, `ArcFlare::BeamMode`
- Produces: `run_bench(int argc, char** argv) -> int`

- [ ] **Step 1: cmd/sub_bench.hpp を作成**

`tests/ann_bench.cpp` の `main()` ロジックを `run_bench()` に切り出す:

```cpp
#pragma once
// cmd/sub_bench.hpp — arcflare bench subcommand
#include "common.hpp"
#include "arcflare/SearchContext.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

inline int run_bench(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <hdf5_path>"
            " [k=10] [n_probe=16] [ef=60] [n_cluster_seeds=128]"
            " [presort_seed_mult=0] [crinn_no_improve_limit=-1]"
            " [beam_rpq_gate_margin=-1.0] [term_eps_fp16=-1.0]"
            " [n_threads=4] [beam_mode=auto]"
            " [adaptive_probe_ratio=0.0] [seed_rpq_gate=-1.0]"
            " [fp16_early_exit_factor=-1.0] [finger_gate_factor=-1.0]\n",
            argv[0]);
        return 1;
    }

    const char* idx_dir   = argv[1];
    const char* hdf5_path = argv[2];
    int   k                    = (argc > 3)  ? std::stoi(argv[3])  : 10;
    int   n_probe              = (argc > 4)  ? std::stoi(argv[4])  : 16;
    int   ef                   = (argc > 5)  ? std::stoi(argv[5])  : 60;
    int   n_cluster_seeds      = (argc > 6)  ? std::stoi(argv[6])  : 128;
    int   presort_seed_mult    = (argc > 7)  ? std::stoi(argv[7])  : 0;
    int   crinn                = (argc > 8)  ? std::stoi(argv[8])  : -1;
    float beam_rpq_gate_margin = (argc > 9)  ? std::stof(argv[9])  : -1.0f;
    float term_eps_fp16        = (argc > 10) ? std::stof(argv[10]) : -1.0f;
    int   n_threads            = (argc > 11) ? std::stoi(argv[11]) : 4;
    std::string beam_mode_str  = (argc > 12) ? argv[12] : "auto";
    float adaptive_probe_ratio    = (argc > 13) ? std::stof(argv[13]) : 0.0f;
    float seed_rpq_gate           = (argc > 14) ? std::stof(argv[14]) : -1.0f;
    float fp16_early_exit_factor  = (argc > 15) ? std::stof(argv[15]) : -1.0f;
    float finger_gate_factor      = (argc > 16) ? std::stof(argv[16]) : -1.0f;
    bool  wsb                     = (argc > 17) && std::string(argv[17]) == "1";

    fprintf(stderr, "[Load] ArcFlareIndex from: %s\n", idx_dir);
    ArcFlare::ArcFlareIndex idx =
        ArcFlare::ArcFlareIndex::load(std::string(idx_dir) + "/aqindex");
    idx.loadMultiTier(idx_dir);

    ArcFlare::SearchParameters params;
    params.k = k;
    if (n_probe > 0)          params.n_probe          = n_probe;
    if (ef > 0)               params.ef               = ef;
    if (n_cluster_seeds > 0)  params.n_cluster_seeds  = n_cluster_seeds;
    params.presort_seed_mult      = presort_seed_mult;
    params.crinn_no_improve_limit = crinn;
    params.beam_rpq_gate_margin   = beam_rpq_gate_margin;
    params.term_eps_fp16          = term_eps_fp16;
    if      (beam_mode_str == "fp16") params.beam_mode = ArcFlare::BeamMode::FP16;
    else if (beam_mode_str == "sq8")  params.beam_mode = ArcFlare::BeamMode::SQ8;
    else if (beam_mode_str == "sq4")  params.beam_mode = ArcFlare::BeamMode::SQ4;
    else if (beam_mode_str == "sq2")  params.beam_mode = ArcFlare::BeamMode::SQ2;
    if (adaptive_probe_ratio > 0.0f)    params.adaptive_probe_ratio   = adaptive_probe_ratio;
    if (seed_rpq_gate >= 0.0f)          params.seed_rpq_gate          = seed_rpq_gate;
    if (fp16_early_exit_factor >= 0.0f) params.fp16_early_exit_factor = fp16_early_exit_factor;
    if (finger_gate_factor >= 0.0f)     params.finger_gate_factor     = finger_gate_factor;
    if (wsb)                            params.weighted_seed_budget   = true;

    const int D_eff = idx.dEff();

    fprintf(stderr, "[Load] HDF5 from: %s\n", hdf5_path);
    H5FloatDataset test_ds = h5_read_float(hdf5_path, "test");
    H5IntDataset   gt_ds   = h5_read_int(hdf5_path, "neighbors");
    const int nq = test_ds.n_rows;
    const int D  = test_ds.n_cols;
    fprintf(stderr,
        "  nq=%d  D=%d  D_eff=%d  k=%d  n_probe=%d  ef=%d"
        "  ncs=%d  psm=%d  crinn=%d  rpqgm=%.2f  eps=%.2f  beam=%s"
        "  apr=%.2f  srg=%.2f  feef=%.2f  fgf=%.2f  threads=%d\n",
        nq, D, D_eff, k, n_probe, ef, n_cluster_seeds, presort_seed_mult,
        crinn, beam_rpq_gate_margin, term_eps_fp16, beam_mode_str.c_str(),
        adaptive_probe_ratio, seed_rpq_gate,
        fp16_early_exit_factor, finger_gate_factor, n_threads);

    std::vector<std::vector<float>> queries(nq, std::vector<float>(D_eff, 0.f));
    for (int qi = 0; qi < nq; ++qi) {
        const float* src = test_ds.data.data() + (size_t)qi * D;
        std::copy(src, src + D, queries[qi].begin());
    }

    const int WARMUP = std::min(200, nq);
    {
        ArcFlare::SearchContext warm_ctx;
        for (int qi = 0; qi < WARMUP; ++qi)
            idx.search(queries[qi % nq], params, warm_ctx);
    }

    std::vector<std::vector<int>> results(nq);
    std::vector<double> latencies(nq, 0.0);
    std::atomic<int> next_qi{0};
    std::vector<std::thread> threads;
    threads.reserve(n_threads);

    const double t_start = now_us();
    for (int t = 0; t < n_threads; ++t) {
        threads.emplace_back([&]() {
            ArcFlare::SearchContext ctx;
            for (;;) {
                int qi = next_qi.fetch_add(1, std::memory_order_relaxed);
                if (qi >= nq) break;
                const double t0 = now_us();
                auto sr = idx.search(queries[qi], params, ctx);
                const double t1 = now_us();
                latencies[qi] = t1 - t0;
                results[qi].resize(sr.size());
                for (int i = 0; i < (int)sr.size(); ++i)
                    results[qi][i] = (int)sr[i].id;
            }
        });
    }
    for (auto& th : threads) th.join();
    const double elapsed_s = (now_us() - t_start) / 1e6;

    const double qps    = nq / elapsed_s;
    const double recall = compute_recall_k(gt_ds, results, k);
    std::vector<double> lats = latencies;
    std::sort(lats.begin(), lats.end());
    const double p50 = lats[(size_t)(nq * 0.50)];
    const double p99 = lats[(size_t)(nq * 0.99)];

    printf("=== ANN-Benchmarks Result ===\n");
    printf("Index   : %s\n", idx_dir);
    printf("Dataset : %s  nq=%d  D=%d  D_eff=%d\n", hdf5_path, nq, D, D_eff);
    printf("Config  : k=%d  n_probe=%d  ef=%d  ncs=%d  psm=%d"
           "  crinn=%d  rpqgm=%.2f  eps=%.2f  threads=%d\n",
           k, n_probe, ef, n_cluster_seeds, presort_seed_mult,
           crinn, beam_rpq_gate_margin, term_eps_fp16, n_threads);
    printf("recall@%d  = %.4f%s\n", k, recall,
           recall >= 0.99 ? "  *** >=0.99 ***" : "");
    printf("agg_QPS   = %.0f\n", qps);
    printf("P50(us)   = %.1f\n", p50);
    printf("P99(us)   = %.1f\n", p99);

    return (recall >= 0.99) ? 0 : 1;
}
```

- [ ] **Step 2: tests/ann_bench.cpp を薄いラッパーに書き換える**

```cpp
#include "../cmd/sub_bench.hpp"
int main(int argc, char** argv) { return run_bench(argc, argv); }
```

- [ ] **Step 3: cmd/main.cpp を更新（bench stub を削除し #include を追加）**

`cmd/main.cpp` の先頭に追加し、stub 定義を削除:
```cpp
#include "sub_bench.hpp"
```

`main.cpp` の stub 定義（`int run_bench(int, char** a) { return _stub(a[0]); }`）を削除。

- [ ] **Step 4: ビルド確認**

```bash
cmake --build build -j$(nproc) --target ann_bench arcflare_cli 2>&1 | tail -5
```

Expected: `[100%] Built target arcflare_cli` (エラーなし)

- [ ] **Step 5: arcflare bench が usage を出すことを確認**

```bash
./build/cmd/arcflare bench 2>&1 | head -3
```

Expected: `Usage: bench <idx_dir> <hdf5_path> ...`

- [ ] **Step 6: コミット**

```bash
git add cmd/sub_bench.hpp cmd/main.cpp tests/ann_bench.cpp
git commit -m "feat: implement bench subcommand; refactor ann_bench.cpp as thin wrapper"
```

---

## Task 4: sub_batch_insert.hpp + sub_build.hpp + build_index.cpp 更新

**Files:**
- 新規作成: `cmd/sub_batch_insert.hpp`
- 新規作成: `cmd/sub_build.hpp`
- 修正: `tests/build_index.cpp`（`now_sec()` を common.hpp から使用）
- 修正: `cmd/main.cpp`

**Interfaces:**
- Consumes: `now_sec()`, `parse_metric()`, `ensure_dir()` (common.hpp), `h5_read_float()` (hdf5_io.h), `ArcFlare::ArcFlareIndex`, `ArcFlare::SoAGraph`, `ArcFlare::SignQuantizer`
- Produces:
  - `run_batch_insert(int argc, char** argv) -> int`
  - `run_build(int argc, char** argv) -> int`

- [ ] **Step 1: cmd/sub_batch_insert.hpp を作成**

```cpp
#pragma once
// cmd/sub_batch_insert.hpp — arcflare batch-insert subcommand
#include "common.hpp"
#include "arcflare/SoAGraph.h"
#include "arcflare/SignQuantizer.h"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

inline int run_batch_insert(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <hdf5>"
            " [max_edges=64] [metric=l2] [n_threads=0] [batch_size=50000]\n"
            "  Creates a new index if <idx_dir>/aqindex does not exist.\n",
            argv[0]);
        return 1;
    }

    const char* idx_dir    = argv[1];
    const char* hdf5_path  = argv[2];
    int   max_edges   = (argc > 3) ? std::stoi(argv[3]) : 64;
    std::string metric_str = (argc > 4) ? argv[4] : "l2";
    int   n_threads   = (argc > 5) ? std::stoi(argv[5]) : 0;
    int   batch_size  = (argc > 6) ? std::stoi(argv[6]) : 50000;

#ifdef _OPENMP
    if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
    n_threads = 1;
#endif

    double t0 = now_sec();
    fprintf(stderr, "[Load] reading train split from %s...\n", hdf5_path);
    H5FloatDataset train = h5_read_float(hdf5_path, "train");
    const int N = train.n_rows, D = train.n_cols;
    fprintf(stderr, "  N=%d  D=%d  (%.2fs)\n", N, D, now_sec() - t0);

    const std::string graph_path = std::string(idx_dir) + "/aqindex";
    const bool exists = std::filesystem::exists(graph_path);

    ArcFlare::ArcFlareIndex idx = [&]() -> ArcFlare::ArcFlareIndex {
        if (exists) {
            fprintf(stderr, "[Load] existing index from %s (appending)\n", graph_path.c_str());
            return ArcFlare::ArcFlareIndex::load(graph_path);
        }
        fprintf(stderr, "[New] creating index  max_edges=%d  metric=%s\n",
                max_edges, metric_str.c_str());
        ArcFlare::ArcFlareIndex::Property prop;
        prop.dimension      = D;
        prop.metric         = parse_metric(metric_str);
        prop.max_edges      = max_edges;
        prop.n_entry_points = 32;
        prop.alpha          = 1.2f;

        ArcFlare::SignQuantizer bq;
        bq.init(D);
        bq.setRandomRotation(42);
        std::vector<const float*> ptrs;
        ptrs.reserve(N);
        for (int i = 0; i < N; ++i)
            ptrs.push_back(train.data.data() + (size_t)i * D);
        fprintf(stderr, "[Calibrate] tau on %d samples...\n", std::min(N, 50000));
        bq.calibrateTau(ptrs, std::min(N, 50000), prop.metric);

        auto graph = std::make_unique<ArcFlare::SoAGraph>(D / 64);
        return ArcFlare::ArcFlareIndex(prop, std::move(bq), std::move(graph), {}, {});
    }();

    fprintf(stderr, "[Insert] %d vectors  batch=%d  threads=%d...\n",
            N, batch_size, n_threads);
    t0 = now_sec();
    for (int b = 0; b < N; b += batch_size) {
        int bn = std::min(batch_size, N - b);
        idx.insertBatch(train.data.data() + (size_t)b * D, bn, n_threads);
        fprintf(stderr, "  %d / %d  (%.1fs)\n", b + bn, N, now_sec() - t0);
    }
    fprintf(stderr, "  Insert done in %.2fs\n", now_sec() - t0);

    ensure_dir(idx_dir);
    fprintf(stderr, "[Save] graph -> %s\n", graph_path.c_str());
    t0 = now_sec();
    idx.save(graph_path);
    fprintf(stderr, "  Save done in %.2fs  size=%zu\n", now_sec() - t0, idx.size());
    return 0;
}
```

- [ ] **Step 2: cmd/sub_build.hpp を作成**

```cpp
#pragma once
// cmd/sub_build.hpp — arcflare build subcommand
#include "common.hpp"
#include <cstdio>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

inline int run_build(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: %s <idx_dir>"
            " [k_clusters=256] [alpha=1.2] [reorder=gorder] [n_threads=0]\n"
            "  reorder: gorder | bfs | rcm | none\n"
            "  Loads graph from <idx_dir>/aqindex, builds multi-tier ADC,\n"
            "  optionally reorders for cache locality, saves both.\n",
            argv[0]);
        return 1;
    }

    const char* idx_dir = argv[1];
    int   k_clusters    = (argc > 2) ? std::stoi(argv[2]) : 256;
    float alpha         = (argc > 3) ? std::stof(argv[3]) : 1.2f;
    std::string reorder_str = (argc > 4) ? argv[4] : "gorder";
    int   n_threads     = (argc > 5) ? std::stoi(argv[5]) : 0;

#ifdef _OPENMP
    if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
    n_threads = 1;
#endif

    fprintf(stderr, "[Load] graph from %s/aqindex...\n", idx_dir);
    ArcFlare::ArcFlareIndex idx =
        ArcFlare::ArcFlareIndex::load(std::string(idx_dir) + "/aqindex");

    if (k_clusters > 0) idx.prop().k_clusters = k_clusters;
    idx.prop().alpha = alpha;

    fprintf(stderr, "[buildMultiTier] k_clusters=%d  alpha=%.2f  threads=%d...\n",
            idx.prop().k_clusters, idx.prop().alpha, n_threads);
    double t0 = now_sec();
    idx.buildMultiTier();
    fprintf(stderr, "  buildMultiTier done in %.2fs\n", now_sec() - t0);

    if (reorder_str != "none") {
        ArcFlare::ArcFlareIndex::ReorderMode rmode =
            ArcFlare::ArcFlareIndex::ReorderMode::GORDER;
        if (reorder_str == "bfs") rmode = ArcFlare::ArcFlareIndex::ReorderMode::BFS;
        else if (reorder_str == "rcm") rmode = ArcFlare::ArcFlareIndex::ReorderMode::RCM;
        fprintf(stderr, "[reorderForLocality] mode=%s...\n", reorder_str.c_str());
        t0 = now_sec();
        idx.reorderForLocality(rmode);
        fprintf(stderr, "  reorder done in %.2fs\n", now_sec() - t0);
    }

    fprintf(stderr, "[Save] graph + multi-tier -> %s\n", idx_dir);
    t0 = now_sec();
    idx.save(std::string(idx_dir) + "/aqindex");
    idx.saveMultiTier(idx_dir);
    fprintf(stderr, "  Save done in %.2fs\n", now_sec() - t0);
    return 0;
}
```

- [ ] **Step 3: tests/build_index.cpp から now_sec() の重複定義を削除し common.hpp を使用**

`tests/build_index.cpp` の先頭付近を修正:
```cpp
// 削除する行:
// static double now_sec() { ... }

// 追加する行（#include "hdf5_io.h" の直後）:
#include "../cmd/common.hpp"
```

`#include "hdf5_io.h"` はそのまま残す（tools/ への redirect が機能する）。

- [ ] **Step 4: cmd/main.cpp を更新**

```cpp
#include "sub_batch_insert.hpp"
#include "sub_build.hpp"
```

対応する stub 定義を削除。

- [ ] **Step 5: ビルド確認**

```bash
cmake --build build -j$(nproc) --target build_index arcflare_cli 2>&1 | tail -5
```

Expected: `[100%] Built target arcflare_cli`

- [ ] **Step 6: arcflare batch-insert / build が usage を出すことを確認**

```bash
./build/cmd/arcflare batch-insert 2>&1 | head -3
./build/cmd/arcflare build 2>&1 | head -3
```

- [ ] **Step 7: コミット**

```bash
git add cmd/sub_batch_insert.hpp cmd/sub_build.hpp cmd/main.cpp tests/build_index.cpp
git commit -m "feat: implement batch-insert and build subcommands; deduplicate now_sec()"
```

---

## Task 5: sub_insert.hpp + sub_search.hpp

**Files:**
- 新規作成: `cmd/sub_insert.hpp`
- 新規作成: `cmd/sub_search.hpp`
- 修正: `cmd/main.cpp`

**Interfaces:**
- Consumes: `load_index()`, `now_sec()` (common.hpp), `h5_read_float()` (hdf5_io.h), `ArcFlare::ArcFlareIndex::insert()`, `ArcFlare::ArcFlareIndex::search()`, `ArcFlare::SearchParameters`, `ArcFlare::SearchContext`, `ArcFlare::BeamMode`
- Produces:
  - `run_insert(int argc, char** argv) -> int`
  - `run_search(int argc, char** argv) -> int`

- [ ] **Step 1: cmd/sub_insert.hpp を作成**

```cpp
#pragma once
// cmd/sub_insert.hpp — arcflare insert subcommand (single vector)
#include "common.hpp"
#include <cstdio>
#include <string>
#include <vector>

inline int run_insert(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <hdf5> <row>\n"
            "  Loads existing index from <idx_dir>/aqindex,\n"
            "  inserts train[<row>] from HDF5, saves graph.\n",
            argv[0]);
        return 1;
    }

    const char* idx_dir   = argv[1];
    const char* hdf5_path = argv[2];
    const int   row       = std::stoi(argv[3]);

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = ArcFlare::ArcFlareIndex::load(std::string(idx_dir) + "/aqindex");

    fprintf(stderr, "[Load] HDF5 train[%d] from %s...\n", row, hdf5_path);
    H5FloatDataset train = h5_read_float(hdf5_path, "train");
    if (row < 0 || row >= train.n_rows) {
        fprintf(stderr, "[Error] row %d out of range [0, %d)\n", row, train.n_rows);
        return 1;
    }

    std::vector<float> vec(train.row(row), train.row(row) + train.n_cols);
    const double t0 = now_sec();
    const uint32_t new_id = idx.insert(vec);
    fprintf(stderr, "[Insert] assigned id=%u  (%.3fs)\n", new_id, now_sec() - t0);

    const std::string graph_path = std::string(idx_dir) + "/aqindex";
    idx.save(graph_path);
    fprintf(stderr, "[Save] -> %s  size=%zu\n", graph_path.c_str(), idx.size());
    return 0;
}
```

- [ ] **Step 2: cmd/sub_search.hpp を作成**

```cpp
#pragma once
// cmd/sub_search.hpp — arcflare search subcommand (single query)
#include "common.hpp"
#include "arcflare/SearchContext.h"
#include <cstdio>
#include <string>
#include <vector>

inline int run_search(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <hdf5> <row>"
            " [k=10] [n_probe=16] [ef=60] [beam_mode=auto]\n"
            "  Searches k-NN for test[<row>] from HDF5.\n"
            "  Outputs: id distance (one result per line, ascending distance)\n",
            argv[0]);
        return 1;
    }

    const char* idx_dir   = argv[1];
    const char* hdf5_path = argv[2];
    const int   row       = std::stoi(argv[3]);
    int   k               = (argc > 4) ? std::stoi(argv[4]) : 10;
    int   n_probe         = (argc > 5) ? std::stoi(argv[5]) : 16;
    int   ef              = (argc > 6) ? std::stoi(argv[6]) : 60;
    std::string beam_mode_str = (argc > 7) ? argv[7] : "auto";

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = load_index(idx_dir);

    fprintf(stderr, "[Load] HDF5 test[%d] from %s...\n", row, hdf5_path);
    H5FloatDataset test_ds = h5_read_float(hdf5_path, "test");
    if (row < 0 || row >= test_ds.n_rows) {
        fprintf(stderr, "[Error] row %d out of range [0, %d)\n", row, test_ds.n_rows);
        return 1;
    }

    ArcFlare::SearchParameters params;
    params.k = k;
    if (n_probe > 0) params.n_probe = n_probe;
    if (ef > 0)      params.ef      = ef;
    if      (beam_mode_str == "fp16") params.beam_mode = ArcFlare::BeamMode::FP16;
    else if (beam_mode_str == "sq4")  params.beam_mode = ArcFlare::BeamMode::SQ4;
    else if (beam_mode_str == "sq8")  params.beam_mode = ArcFlare::BeamMode::SQ8;
    else if (beam_mode_str == "sq2")  params.beam_mode = ArcFlare::BeamMode::SQ2;

    const int D = test_ds.n_cols;
    std::vector<float> query(test_ds.row(row), test_ds.row(row) + D);

    const double t0 = now_us();
    ArcFlare::SearchContext ctx;
    auto results = idx.search(query, params, ctx);
    const double elapsed_us = now_us() - t0;

    fprintf(stderr, "[Search] k=%d  n_probe=%d  ef=%d  beam=%s  %.1fus\n",
            k, n_probe, ef, beam_mode_str.c_str(), elapsed_us);

    // stdout: id distance
    for (const auto& r : results)
        printf("%u %.6f\n", r.id, r.distance);

    return 0;
}
```

- [ ] **Step 3: cmd/main.cpp を更新**

```cpp
#include "sub_insert.hpp"
#include "sub_search.hpp"
```

対応する stub 定義を削除。

- [ ] **Step 4: ビルド確認**

```bash
cmake --build build -j$(nproc) --target arcflare_cli 2>&1 | tail -3
```

- [ ] **Step 5: usage 確認**

```bash
./build/cmd/arcflare insert 2>&1 | head -3
./build/cmd/arcflare search 2>&1 | head -3
```

- [ ] **Step 6: コミット**

```bash
git add cmd/sub_insert.hpp cmd/sub_search.hpp cmd/main.cpp
git commit -m "feat: implement insert and search subcommands"
```

---

## Task 6: sub_update.hpp + sub_remove.hpp

**Files:**
- 新規作成: `cmd/sub_update.hpp`
- 新規作成: `cmd/sub_remove.hpp`
- 修正: `cmd/main.cpp`

**Interfaces:**
- Consumes: `load_index()`, `now_sec()` (common.hpp), `h5_read_float()` (hdf5_io.h), `ArcFlare::ArcFlareIndex::remove()`, `ArcFlare::ArcFlareIndex::insert()`
- Produces:
  - `run_update(int argc, char** argv) -> int`
  - `run_remove(int argc, char** argv) -> int`

- [ ] **Step 1: cmd/sub_remove.hpp を作成**

```cpp
#pragma once
// cmd/sub_remove.hpp — arcflare remove subcommand
#include "common.hpp"
#include <cstdio>
#include <string>

inline int run_remove(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <id>\n"
            "  Marks vector <id> as tombstone.\n"
            "  Call 'arcflare build' to compact tombstones.\n",
            argv[0]);
        return 1;
    }

    const char*    idx_dir = argv[1];
    const uint32_t id      = (uint32_t)std::stoul(argv[2]);

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = ArcFlare::ArcFlareIndex::load(std::string(idx_dir) + "/aqindex");

    if (id >= (uint32_t)idx.size()) {
        fprintf(stderr, "[Error] id=%u out of range (size=%zu)\n", id, idx.size());
        return 1;
    }

    idx.remove(id);
    fprintf(stderr, "[Remove] id=%u marked as tombstone\n", id);

    const std::string graph_path = std::string(idx_dir) + "/aqindex";
    idx.save(graph_path);
    fprintf(stderr, "[Save] -> %s\n", graph_path.c_str());
    return 0;
}
```

- [ ] **Step 2: cmd/sub_update.hpp を作成**

```cpp
#pragma once
// cmd/sub_update.hpp — arcflare update subcommand
#include "common.hpp"
#include <cstdio>
#include <string>
#include <vector>

inline int run_update(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <id> <hdf5> <row>\n"
            "  Removes vector <id> and inserts train[<row>] from HDF5.\n"
            "  Returns the new ID on success.\n",
            argv[0]);
        return 1;
    }

    const char*    idx_dir   = argv[1];
    const uint32_t old_id    = (uint32_t)std::stoul(argv[2]);
    const char*    hdf5_path = argv[3];
    const int      row       = std::stoi(argv[4]);

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = ArcFlare::ArcFlareIndex::load(std::string(idx_dir) + "/aqindex");

    if (old_id >= (uint32_t)idx.size()) {
        fprintf(stderr, "[Error] id=%u out of range (size=%zu)\n", old_id, idx.size());
        return 1;
    }

    fprintf(stderr, "[Load] HDF5 train[%d] from %s...\n", row, hdf5_path);
    H5FloatDataset train = h5_read_float(hdf5_path, "train");
    if (row < 0 || row >= train.n_rows) {
        fprintf(stderr, "[Error] row %d out of range [0, %d)\n", row, train.n_rows);
        return 1;
    }

    idx.remove(old_id);
    fprintf(stderr, "[Remove] id=%u\n", old_id);

    std::vector<float> vec(train.row(row), train.row(row) + train.n_cols);
    const double t0 = now_sec();
    const uint32_t new_id = idx.insert(vec);
    fprintf(stderr, "[Insert] new_id=%u  (%.3fs)\n", new_id, now_sec() - t0);

    const std::string graph_path = std::string(idx_dir) + "/aqindex";
    idx.save(graph_path);
    fprintf(stderr, "[Save] -> %s  size=%zu\n", graph_path.c_str(), idx.size());
    return 0;
}
```

- [ ] **Step 3: cmd/main.cpp を更新**

```cpp
#include "sub_update.hpp"
#include "sub_remove.hpp"
```

対応する stub 定義を削除。

- [ ] **Step 4: ビルド確認**

```bash
cmake --build build -j$(nproc) --target arcflare_cli 2>&1 | tail -3
```

- [ ] **Step 5: コミット**

```bash
git add cmd/sub_update.hpp cmd/sub_remove.hpp cmd/main.cpp
git commit -m "feat: implement update and remove subcommands"
```

---

## Task 7: sub_get_object.hpp + sub_info.hpp

**Files:**
- 新規作成: `cmd/sub_get_object.hpp`
- 新規作成: `cmd/sub_info.hpp`
- 修正: `cmd/main.cpp`

**Interfaces:**
- Consumes: `load_index()` (common.hpp), `ArcFlare::ArcFlareIndex::rawFlat()`, `ArcFlare::ArcFlareIndex::dim()`, `ArcFlare::ArcFlareIndex::size()`, `ArcFlare::ArcFlareIndex::prop()`, `ArcFlare::ArcFlareIndex::hasMultiTier()`, `ArcFlare::ArcFlareIndex::isAngular()`, `fp16_to_float()` (VectorRecord.h)
- Produces:
  - `run_get_object(int argc, char** argv) -> int`
  - `run_info(int argc, char** argv) -> int`

- [ ] **Step 1: cmd/sub_get_object.hpp を作成**

```cpp
#pragma once
// cmd/sub_get_object.hpp — arcflare get-object subcommand
#include "common.hpp"
#include "arcflare/VectorRecord.h"
#include <cstdio>
#include <string>

inline int run_get_object(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <id>\n"
            "  Outputs the fp32 vector stored at internal ID <id>.\n"
            "  Format: comma-separated floats, one line.\n",
            argv[0]);
        return 1;
    }

    const char*    idx_dir = argv[1];
    const uint32_t id      = (uint32_t)std::stoul(argv[2]);

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = load_index(idx_dir);

    const int D = idx.dim();
    const uint16_t* flat = idx.rawFlat();

    if (!flat) {
        fprintf(stderr, "[Error] raw_flat_ is empty (index has no stored vectors)\n");
        return 1;
    }
    if (id >= (uint32_t)idx.size()) {
        fprintf(stderr, "[Error] id=%u out of range (size=%zu)\n", id, idx.size());
        return 1;
    }

    const uint16_t* vec = flat + (size_t)id * D;
    for (int j = 0; j < D; ++j)
        printf("%.6f%c", fp16_to_float(vec[j]), (j + 1 < D) ? ',' : '\n');

    return 0;
}
```

- [ ] **Step 2: cmd/sub_info.hpp を作成**

```cpp
#pragma once
// cmd/sub_info.hpp — arcflare info subcommand
#include "common.hpp"
#include <cstdio>
#include <filesystem>
#include <string>

inline int run_info(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <idx_dir>\n", argv[0]);
        return 1;
    }

    const char* idx_dir = argv[1];
    const std::string graph_path = std::string(idx_dir) + "/aqindex";

    if (!std::filesystem::exists(graph_path)) {
        fprintf(stderr, "[Error] %s not found\n", graph_path.c_str());
        return 1;
    }

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = load_index(idx_dir);
    const auto& prop = idx.prop();

    printf("=== ArcFlare Index Info ===\n");
    printf("Path        : %s\n", idx_dir);
    printf("N (size)    : %zu\n", idx.size());
    printf("Dimension   : %d\n", idx.dim());
    printf("Metric      : %s\n", idx.isAngular() ? "angular" : "l2");
    printf("max_edges   : %d\n", prop.max_edges);
    printf("n_entry_pts : %d\n", prop.n_entry_points);
    printf("k_clusters  : %d\n", prop.k_clusters);
    printf("alpha       : %.3f\n", prop.alpha);
    printf("multi_tier  : %s\n", idx.hasMultiTier() ? "yes" : "no");

    // File sizes
    namespace fs = std::filesystem;
    auto show_size = [](const std::string& p) {
        if (fs::exists(p))
            printf("  %-30s  %.1f MB\n", p.c_str(),
                   (double)fs::file_size(p) / (1024.0 * 1024.0));
    };
    printf("Files:\n");
    show_size(graph_path);
    for (const auto& entry : fs::directory_iterator(idx_dir)) {
        const std::string ep = entry.path().string();
        if (ep != graph_path && fs::is_regular_file(ep))
            show_size(ep);
    }

    return 0;
}
```

- [ ] **Step 3: cmd/main.cpp を更新**

```cpp
#include "sub_get_object.hpp"
#include "sub_info.hpp"
```

対応する stub 定義を削除。

- [ ] **Step 4: ビルド確認**

```bash
cmake --build build -j$(nproc) --target arcflare_cli 2>&1 | tail -3
```

- [ ] **Step 5: コミット**

```bash
git add cmd/sub_get_object.hpp cmd/sub_info.hpp cmd/main.cpp
git commit -m "feat: implement get-object and info subcommands"
```

---

## Task 8: sub_config.hpp + sub_save.hpp + sub_load.hpp

**Files:**
- 新規作成: `cmd/sub_config.hpp`
- 新規作成: `cmd/sub_save.hpp`
- 新規作成: `cmd/sub_load.hpp`
- 修正: `cmd/main.cpp`（全 stub 削除）

**Interfaces:**
- Consumes: `load_index()` (common.hpp), `ArcFlare::ArcFlareIndex::prop()`, `ArcFlare::ArcFlareIndex::hasMultiTier()`, `ArcFlare::ArcFlareIndex::hasRoutingPQ()`, `std::filesystem::copy`
- Produces:
  - `run_config(int argc, char** argv) -> int`
  - `run_save(int argc, char** argv) -> int`
  - `run_load(int argc, char** argv) -> int`

- [ ] **Step 1: cmd/sub_config.hpp を作成**

```cpp
#pragma once
// cmd/sub_config.hpp — arcflare config subcommand
#include "common.hpp"
#include <cstdio>
#include <string>

inline int run_config(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <idx_dir>\n", argv[0]);
        return 1;
    }

    const char* idx_dir = argv[1];

    printf("=== ArcFlare Build-time Flags ===\n");
#ifdef AF_BATCH_ROUTING
    printf("  AF_BATCH_ROUTING    = ON\n");
#else
    printf("  AF_BATCH_ROUTING    = OFF\n");
#endif
#ifdef AF_DIST_LUT
    printf("  AF_DIST_LUT         = ON\n");
#else
    printf("  AF_DIST_LUT         = OFF\n");
#endif
#ifdef AF_FP16_BEAM
    printf("  AF_FP16_BEAM        = ON\n");
#else
    printf("  AF_FP16_BEAM        = OFF\n");
#endif
#ifdef AF_SQ4
    printf("  AF_SQ4              = ON\n");
#else
    printf("  AF_SQ4              = OFF\n");
#endif
#ifdef AF_SQ8
    printf("  AF_SQ8              = ON\n");
#else
    printf("  AF_SQ8              = OFF\n");
#endif
#ifdef AF_SQ2
    printf("  AF_SQ2              = ON\n");
#else
    printf("  AF_SQ2              = OFF\n");
#endif
#ifdef AF_BAPQ
    printf("  AF_BAPQ             = ON\n");
#else
    printf("  AF_BAPQ             = OFF\n");
#endif
#ifdef AF_SAQ
    printf("  AF_SAQ              = ON\n");
#else
    printf("  AF_SAQ              = OFF\n");
#endif

    if (std::filesystem::exists(std::string(idx_dir) + "/aqindex")) {
        auto idx = load_index(idx_dir);
        const auto& prop = idx.prop();
        printf("\n=== Index Parameters (%s) ===\n", idx_dir);
        printf("  dimension       = %d\n", prop.dimension);
        printf("  metric          = %s\n", idx.isAngular() ? "angular" : "l2");
        printf("  max_edges       = %d\n", prop.max_edges);
        printf("  n_entry_points  = %d\n", prop.n_entry_points);
        printf("  alpha           = %.3f\n", prop.alpha);
        printf("  kappa           = %.3f\n", prop.kappa);
        printf("  gamma_enq       = %.3f\n", prop.gamma_enq);
        printf("  gamma_term      = %.3f\n", prop.gamma_term);
        printf("  k_prime_factor  = %.3f\n", prop.k_prime_factor);
        printf("  k_clusters      = %d\n", prop.k_clusters);
        printf("  n_cluster_seeds = %d\n", prop.n_cluster_seeds);
        printf("  seeds_per_cluster = %d\n", prop.seeds_per_cluster);
        printf("  multi_tier      = %s\n", idx.hasMultiTier() ? "yes" : "no");
        printf("  routing_pq_m    = %d\n", idx.routingPQM());
    }

    return 0;
}
```

- [ ] **Step 2: cmd/sub_save.hpp を作成**

```cpp
#pragma once
// cmd/sub_save.hpp — arcflare save subcommand
#include "common.hpp"
#include <cstdio>
#include <filesystem>
#include <string>

inline int run_save(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
            "Usage: %s <src_idx_dir> <dst_dir>\n"
            "  Copies all index files from <src_idx_dir> to <dst_dir>.\n",
            argv[0]);
        return 1;
    }

    namespace fs = std::filesystem;
    const std::string src = argv[1];
    const std::string dst = argv[2];

    if (!fs::exists(src)) {
        fprintf(stderr, "[Error] source directory not found: %s\n", src.c_str());
        return 1;
    }

    ensure_dir(dst);
    fprintf(stderr, "[Save] copying %s -> %s\n", src.c_str(), dst.c_str());
    fs::copy(src, dst,
             fs::copy_options::recursive | fs::copy_options::overwrite_existing);

    int count = 0;
    for (const auto& e : fs::directory_iterator(dst))
        if (fs::is_regular_file(e)) ++count;
    fprintf(stderr, "[Save] done  %d file(s) copied\n", count);
    return 0;
}
```

- [ ] **Step 3: cmd/sub_load.hpp を作成**

```cpp
#pragma once
// cmd/sub_load.hpp — arcflare load subcommand (verify + inspect)
#include "common.hpp"
#include <cstdio>
#include <string>

inline int run_load(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: %s <idx_dir>\n"
            "  Loads and verifies the index at <idx_dir>.\n"
            "  Reports graph size, whether multi-tier was loaded, and basic stats.\n",
            argv[0]);
        return 1;
    }

    const char* idx_dir = argv[1];
    const std::string graph_path = std::string(idx_dir) + "/aqindex";

    if (!std::filesystem::exists(graph_path)) {
        fprintf(stderr, "[Error] %s not found\n", graph_path.c_str());
        return 1;
    }

    fprintf(stderr, "[Load] graph from %s...\n", graph_path.c_str());
    double t0 = now_sec();
    ArcFlare::ArcFlareIndex idx = ArcFlare::ArcFlareIndex::load(graph_path);
    fprintf(stderr, "  graph loaded  N=%zu  D=%d  (%.2fs)\n",
            idx.size(), idx.dim(), now_sec() - t0);

    bool mt_ok = false;
    t0 = now_sec();
    try {
        idx.loadMultiTier(idx_dir);
        mt_ok = true;
        fprintf(stderr, "  multi-tier loaded  routing_pq_m=%d  (%.2fs)\n",
                idx.routingPQM(), now_sec() - t0);
    } catch (const std::exception& e) {
        fprintf(stderr, "  multi-tier not found (%s)\n", e.what());
    }

    printf("[OK] index loaded\n");
    printf("  N=%zu  D=%d  metric=%s  multi_tier=%s\n",
           idx.size(), idx.dim(),
           idx.isAngular() ? "angular" : "l2",
           mt_ok ? "yes" : "no");
    return 0;
}
```

- [ ] **Step 4: cmd/main.cpp を最終更新（全 stub + _stub ヘルパーを削除）**

全ての `#include "sub_*.hpp"` を追加し、`_stub()` 関数と全 stub 定義を削除した最終版:

```cpp
// cmd/main.cpp — arcflare CLI entry point
#include "sub_batch_insert.hpp"
#include "sub_bench.hpp"
#include "sub_build.hpp"
#include "sub_config.hpp"
#include "sub_get_object.hpp"
#include "sub_info.hpp"
#include "sub_insert.hpp"
#include "sub_load.hpp"
#include "sub_remove.hpp"
#include "sub_save.hpp"
#include "sub_search.hpp"
#include "sub_update.hpp"
#include <cstdio>
#include <string_view>

static void usage(const char* prog) {
    fprintf(stderr,
        "Usage: %s <subcommand> [args...]\n\n"
        "Subcommands:\n"
        "  insert        Insert one vector from HDF5 into an index\n"
        "  batch-insert  Insert all train vectors from HDF5 into an index\n"
        "  search        Search k-NN for one query vector from HDF5\n"
        "  update        Replace a vector by ID with an HDF5 row\n"
        "  remove        Remove a vector by ID\n"
        "  build         Build multi-tier ADC structures\n"
        "  save          Export index files to another directory\n"
        "  load          Verify and inspect a saved index\n"
        "  get-object    Retrieve a stored vector by ID\n"
        "  info          Show index metadata\n"
        "  config        Show build-time flags and index parameters\n"
        "  bench         Run ANN-Benchmarks recall/QPS evaluation\n"
        "\nRun '%s <subcommand>' with no args for per-command usage.\n",
        prog, prog);
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(argv[0]); return 1; }
    const std::string_view cmd = argv[1];
    if (cmd == "insert")       return run_insert(argc-1, argv+1);
    if (cmd == "batch-insert") return run_batch_insert(argc-1, argv+1);
    if (cmd == "search")       return run_search(argc-1, argv+1);
    if (cmd == "update")       return run_update(argc-1, argv+1);
    if (cmd == "remove")       return run_remove(argc-1, argv+1);
    if (cmd == "build")        return run_build(argc-1, argv+1);
    if (cmd == "save")         return run_save(argc-1, argv+1);
    if (cmd == "load")         return run_load(argc-1, argv+1);
    if (cmd == "get-object")   return run_get_object(argc-1, argv+1);
    if (cmd == "info")         return run_info(argc-1, argv+1);
    if (cmd == "config")       return run_config(argc-1, argv+1);
    if (cmd == "bench")        return run_bench(argc-1, argv+1);
    fprintf(stderr, "[Error] Unknown subcommand: %s\n", argv[1]);
    usage(argv[0]);
    return 1;
}
```

- [ ] **Step 5: フルビルド確認**

```bash
cmake --build build -j$(nproc) 2>&1 | tail -5
```

Expected: 全ターゲットが `[100%]` でビルド完了、エラーなし。

- [ ] **Step 6: 全サブコマンドの usage 確認**

```bash
for cmd in insert batch-insert search update remove build save load get-object info config bench; do
    echo "--- $cmd ---"
    ./build/cmd/arcflare $cmd 2>&1 | head -2
done
```

Expected: 各サブコマンドで `Usage: <cmd> ...` が出力される。

- [ ] **Step 7: config サブコマンドの動作確認（インデックスなしでも AF_* フラグが表示される）**

```bash
./build/cmd/arcflare config /nonexistent 2>/dev/null
```

Expected: `AF_BATCH_ROUTING = ON` などのフラグ一覧が表示される。

- [ ] **Step 8: コミット**

```bash
git add cmd/sub_config.hpp cmd/sub_save.hpp cmd/sub_load.hpp cmd/main.cpp
git commit -m "feat: implement config, save, load subcommands; complete arcflare CLI"
```

---

## Task 9: 統合ビルド検証とスモークテスト

**Files:** なし（コード変更なし）

**Goal:** 全ターゲットのクリーンビルドが通り、バイナリが期待通りに動作することを確認する。

- [ ] **Step 1: クリーンビルド**

```bash
cmake --build build --clean-first -j$(nproc) 2>&1 | grep -E "Error|error:|warning:" | grep -v "^--" | head -20
```

Expected: エラーなし（warning は既存のものに限る）

- [ ] **Step 2: テスト群が引き続きビルド・実行される確認**

```bash
cmake --build build -j$(nproc) --target build_index ann_bench test_index 2>&1 | tail -5
./build/tests/test_index 2>&1 | tail -3
```

Expected: test_index が PASS

- [ ] **Step 3: arcflare バイナリが引数なしで usage を出す確認**

```bash
./build/cmd/arcflare 2>&1
```

Expected:
```
Usage: ./build/cmd/arcflare <subcommand> [args...]
...
Subcommands:
  insert        ...
```

- [ ] **Step 4: 不明なサブコマンドがエラーを出す確認**

```bash
./build/cmd/arcflare unknown-cmd 2>&1; echo "exit=$?"
```

Expected: `[Error] Unknown subcommand: unknown-cmd` + `exit=1`

- [ ] **Step 5: 最終コミット**

```bash
git add -A
git status
git commit -m "feat: complete arcflare CLI with 12 subcommands (cmd/ directory)"
```

---

## スペックカバレッジ確認

| 仕様要件 | 実装タスク |
|---|---|
| `tools/hdf5_io.h` 移動 | Task 1 |
| `tests/hdf5_io.h` リダイレクト | Task 1 |
| `tests/ann_bench.cpp` 薄いラッパー化 | Task 3 |
| `tests/build_index.cpp` common.hpp 使用 | Task 4 |
| `cmd/CMakeLists.txt` + root への追加 | Task 2 |
| `cmd/common.hpp` 共有ユーティリティ | Task 2 |
| `arcflare insert` | Task 5 |
| `arcflare batch-insert` | Task 4 |
| `arcflare search` | Task 5 |
| `arcflare update` | Task 6 |
| `arcflare remove` | Task 6 |
| `arcflare build` | Task 4 |
| `arcflare save` | Task 8 |
| `arcflare load` | Task 8 |
| `arcflare get-object` | Task 7 |
| `arcflare info` | Task 7 |
| `arcflare config` | Task 8 |
| `arcflare bench` | Task 3 |
| 統合ビルド確認 | Task 9 |
