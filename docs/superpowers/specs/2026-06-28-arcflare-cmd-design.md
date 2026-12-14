# ArcFlare CLI (`cmd/`) 設計仕様

<!-- doctest: skip-file historical CLI design snapshot (2026-06-28); fragments depend on CLI sources and HDF5 datasets, current usage is covered in README.md -->

Date: 2026-06-28

## 概要

ArcFlareに `cmd/` ディレクトリを追加し、単一バイナリ `arcflare` として12のサブコマンドをCLIから実行できるようにする。
既存の `tests/build_index.cpp` / `tests/ann_bench.cpp` のロジックは共通ヘッダに切り出し、
`cmd/` と `tests/` の両方から再利用する（コード重複なし）。

---

## ディレクトリ構造

```text
cmd/
├── CMakeLists.txt
├── main.cpp               # サブコマンドディスパッチ + global usage
├── common.hpp             # 共通: タイミング、HDF5ロードラッパー、usage印字
├── sub_insert.hpp         # run_insert()
├── sub_batch_insert.hpp   # run_batch_insert()
├── sub_search.hpp         # run_search()
├── sub_update.hpp         # run_update()
├── sub_remove.hpp         # run_remove()
├── sub_build.hpp          # run_build()
├── sub_save.hpp           # run_save()
├── sub_load.hpp           # run_load()
├── sub_get_object.hpp     # run_get_object()
├── sub_info.hpp           # run_info()
├── sub_config.hpp         # run_config()
└── sub_bench.hpp          # run_bench()

tools/
└── hdf5_io.h              # tests/hdf5_io.h から移動（cmd/ と tests/ で共有）
```

**tests/ のリファクタ:**
```text
tests/
├── hdf5_io.h        # → #pragma once\n#include "../tools/hdf5_io.h" の1行リダイレクト
├── build_index.cpp  # → #include "../cmd/sub_build.hpp"\nint main(...){return run_build(...);}
└── ann_bench.cpp    # → #include "../cmd/sub_bench.hpp"\nint main(...){return run_bench(...);}
```

---

## サブコマンド一覧

| サブコマンド   | 対応API                        | 説明 |
|--------------|-------------------------------|------|
| `insert`      | `insert()`                    | HDF5の指定行1件をインデックスに挿入 |
| `batch-insert`| `insertBatch()`               | HDF5の "train" を一括挿入（なければ新規作成） |
| `search`      | `search()`                    | HDF5の指定行1件でk-NN検索、結果をstdout |
| `update`      | `remove()` + `insert()`       | 指定IDをHDF5の指定行で置換 |
| `remove`      | `remove()`                    | 指定IDのベクトルを削除 |
| `build`       | `buildMultiTier()`            | マルチティアADC構造を構築 |
| `save`        | ファイルコピー                  | インデックスファイルを別ディレクトリへエクスポート |
| `load`        | `load()` + `loadMultiTier()`  | ロード可否の検証・保存済み内容の確認 |
| `get-object`  | `rawFlat()` + fp16→float32変換 | 指定IDのベクトルをstdoutに出力 |
| `info`        | メタデータ読み取り              | N, D, metric, max_edges, multi-tier有無, ファイルサイズ等 |
| `config`      | コンパイルフラグ + `prop_()`    | AF_* フラグとインデックスパラメータを表示 |
| `bench`       | `searchBatch()` + recall計算  | recall/QPS/P50/P99を評価（ann_bench 相当） |

---

## 引数仕様

```text
arcflare insert       <idx_dir> <hdf5> <row> [max_edges=64] [metric=l2]
arcflare batch-insert <idx_dir> <hdf5> [max_edges=64] [metric=l2] [n_threads=0] [batch_size=50000]
arcflare search       <idx_dir> <hdf5> <row> [k=10] [n_probe=16] [ef=60] [beam_mode=auto]
arcflare update       <idx_dir> <id> <hdf5> <row>
arcflare remove       <idx_dir> <id>
arcflare build        <idx_dir> [k_clusters=256] [alpha=1.2] [reorder=gorder] [n_threads=0]
arcflare save         <src_idx_dir> <dst_dir>
arcflare load         <idx_dir>
arcflare get-object   <idx_dir> <id>
arcflare info         <idx_dir>
arcflare config       <idx_dir>
arcflare bench        <idx_dir> <hdf5> [k=10] [n_probe=16] [ef=60] [beam_mode=auto] [n_threads=4]
                                [n_cluster_seeds=128] [presort_seed_mult=0] [crinn=-1]
                                [beam_rpq_gate_margin=-1.0] [term_eps_fp16=-1.0]
                                [adaptive_probe_ratio=0.0] [seed_rpq_gate=-1.0]
                                [fp16_early_exit_factor=-1.0] [finger_gate_factor=-1.0]
```

---

## ディスパッチ方式

```text
arcflare batch-insert <idx_dir> <hdf5> ...
→ main.cpp: argv[1]="batch-insert" → run_batch_insert(argc-1, argv+1)
   → sub_batch_insert.hpp: argv[0]="batch-insert", argv[1]=<idx_dir>, argv[2]=<hdf5>, ...
```

`argc-1, argv+1` をサブコマンド関数に渡すことで、各 `run_*()` は `argv[0]` がサブコマンド名、
`argv[1]` 以降が引数という統一インターフェースを持つ。

---

## CMake変更点

### ルート `CMakeLists.txt`
```cmake
# tests の後に追加
add_subdirectory(cmd)
```

### 新規 `cmd/CMakeLists.txt`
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

---

## 典型的なワークフロー

```sh
# インデックス構築
arcflare batch-insert /tmp/myidx data.hdf5 max_edges=64 metric=l2 n_threads=8
arcflare build /tmp/myidx k_clusters=256 alpha=1.2 n_threads=8

# 本番環境へエクスポート
arcflare save /tmp/myidx /deploy/myidx

# 動作確認
arcflare info /deploy/myidx
arcflare load /deploy/myidx
arcflare bench /deploy/myidx data.hdf5 k=10 n_probe=16 ef=60 n_threads=4

# 検索
arcflare search /deploy/myidx data.hdf5 0 k=10
arcflare get-object /deploy/myidx 42
```

---

## `get-object` 実装方針

`rawFlat()` が返す fp16パック配列から指定IDのベクトルを復元して出力する:

```cpp
const uint16_t* flat = idx.rawFlat();  // nullptr if not set
// flat[id * D .. (id+1)*D - 1] が fp16 エンコードされたベクトル
for (int j = 0; j < D; ++j)
    printf("%.6f%c", fp16_to_float(flat[id*D + j]), j+1<D ? ',' : '\n');
```

---

## エラーハンドリング方針

- 引数不足: usage を stderr に出力し exit(1)
- ファイル不存在: `fprintf(stderr, "[Error] ...")` + exit(1)
- 既存スタイル (`fprintf(stderr, "[tag] ...")`) に統一し、例外は使わない

---

## 入力フォーマット

HDF5のみ対応（ANN-Benchmarks標準形式）:
- `"train"` dataset: インデックス構築用ベクトル
- `"test"` dataset: クエリベクトル
- `"neighbors"` dataset: ground truth（bench のみ使用）
- `"distances"` dataset: ground truth距離（bench のみ使用）
