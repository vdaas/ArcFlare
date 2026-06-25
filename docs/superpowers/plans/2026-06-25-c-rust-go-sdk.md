# ArcFlare C / Rust / Go SDK 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** C ABI 薄膜層を基盤として、Rust (Builder pattern) と Go (Functional Option) の ANN インデックス SDK を実装する。

**Architecture:** `arcflare_c.h` で opaque pointer C ABI を定義し `libarcflare_c.a` として静的ビルド。Rust は `bindgen` で FFI を自動生成し safe wrapper を追加。Go は `cgo` で C API を呼び出す。`search_batch` は 1 回の FFI 呼び出しで全クエリを渡し、OpenMP が並列化を担当。

**Tech Stack:** C++20 (libarcflare), C ABI (arcflare_c.h/.cpp), CMake 3.16+, OpenMP, Rust 1.70+ (bindgen 0.69, cmake crate 0.1, thiserror), Go 1.21+ (cgo)

## Global Constraints

- コンパイルフラグ: `-O3 -DNDEBUG -march=native -fopenmp` 必須
- C++ 標準: C++20
- リンク方式: 静的リンク (`libarcflare_c.a` を各 SDK バイナリに埋め込む)
- `search_batch` の並列化は OpenMP に委ねる（goroutine/Rayon 分割禁止）
- `ArcFlare_SearchResult` メモリレイアウト: `{ uint32_t id; float distance; }` 固定
- フィーチャーフラグ `AF_BATCH_ROUTING=ON`, `AF_DIST_LUT=ON` は必ず有効化
- `arcflare_build_from_data` は Python SDK の `build()` ロジックに準拠 (sdks/python/src/arcflare_binding.cpp:69-109 参照)
- `ArcFlare_Index` 内部は `pre_bq_` (build 前) と `impl_` (build 後) の 2 フェーズ設計

---

## ファイルマップ

| ファイル | 役割 |
|---|---|
| `sdks/c/include/arcflare_c.h` | C ABI 公開ヘッダー (全 API 宣言) |
| `sdks/c/src/arcflare_c.cpp` | C++ → C ラッパー実装 |
| `sdks/c/tests/test_c_api.cpp` | C ABI スモークテスト |
| `sdks/c/CMakeLists.txt` | libarcflare_c.a ビルド定義 |
| `sdks/rust/Cargo.toml` | Rust workspace 定義 |
| `sdks/rust/arcflare-sys/Cargo.toml` | sys crate メタデータ |
| `sdks/rust/arcflare-sys/build.rs` | cmake + bindgen 自動化 |
| `sdks/rust/arcflare-sys/src/lib.rs` | bindgen 生成 FFI を include |
| `sdks/rust/arcflare/Cargo.toml` | safe crate メタデータ |
| `sdks/rust/arcflare/src/lib.rs` | pub use + SearchResult |
| `sdks/rust/arcflare/src/error.rs` | ArcflareError enum |
| `sdks/rust/arcflare/src/params.rs` | SearchParamsBuilder |
| `sdks/rust/arcflare/src/index.rs` | Index 実装 |
| `sdks/rust/arcflare/tests/integration.rs` | Rust 統合テスト |
| `sdks/go/arcflare/go.mod` | Go モジュール定義 |
| `sdks/go/arcflare/Makefile` | cmake → libarcflare_c.a ビルド |
| `sdks/go/arcflare/cgo.go` | cgo ディレクティブのみ |
| `sdks/go/arcflare/arcflare.go` | 型定義 + Functional Option + Index 実装 |
| `sdks/go/arcflare/arcflare_test.go` | Go 統合テスト |

---

### Task 1: C ABI ヘッダー + CMake ビルド定義

**Files:**
- Create: `sdks/c/include/arcflare_c.h`
- Create: `sdks/c/CMakeLists.txt`

**Interfaces:**
- Produces: `ArcFlare_Index*`, `ArcFlare_SearchResult`, `ArcFlare_SearchParams`, 全 API 関数シグネチャ, `arcflare_dim()`

- [ ] **Step 1: ヘッダーを作成する**

`sdks/c/include/arcflare_c.h`:
```c
#pragma once
#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include <stdint.h>

typedef struct ArcFlare_Index ArcFlare_Index;

typedef struct {
    uint32_t id;
    float    distance;
} ArcFlare_SearchResult;

typedef struct {
    int   k;
    int   ef;
    int   max_visits;
    float gamma_enq;
    float gamma_term;
    float k_prime_factor;
    int   rerank_factor;
    int   rerank_n;
    int   rerank_sq8;
    int   n_cluster_probe;
    int   n_probe;
    int   seeds;
    int   n_cluster_seeds;
    int   seeds_per_cluster;
    int   cap_cluster_members;
    int   pool_extra;
    float term_eps;
    float term_eps_fp16;
    float adaptive_ef_threshold;
    int   adaptive_ef_extended;
    int   angular_expand_n;
} ArcFlare_SearchParams;

ArcFlare_SearchParams arcflare_params_default(void);

ArcFlare_Index* arcflare_new(int dim, float alpha, int max_edges,
                              int angular, int k_clusters,
                              int n_entry_points, int n_cluster_seeds);
void            arcflare_free(ArcFlare_Index* idx);

int arcflare_build_from_data(ArcFlare_Index* idx,
                              const float* data, int n,
                              int n_threads, int batch_size);
int arcflare_insert_batch(ArcFlare_Index* idx,
                           const float* data, int n, int n_threads);
int arcflare_insert(ArcFlare_Index* idx, const float* vec, uint32_t* id_out);
int arcflare_build_multi_tier(ArcFlare_Index* idx, int routing_pq_m);
int arcflare_build_sq4sq2_only(ArcFlare_Index* idx);
int arcflare_encode_new_node(ArcFlare_Index* idx, uint32_t new_id);

int arcflare_save(ArcFlare_Index* idx, const char* dir);
int arcflare_load(ArcFlare_Index** out, const char* dir);

int arcflare_search(ArcFlare_Index* idx,
                     const float* query,
                     const ArcFlare_SearchParams* params,
                     ArcFlare_SearchResult* results_out, int k);
int arcflare_search_batch(ArcFlare_Index* idx,
                           const float* queries, int nq,
                           const ArcFlare_SearchParams* params,
                           ArcFlare_SearchResult* results_out,
                           int k, int n_threads);

int    arcflare_remove(ArcFlare_Index* idx, uint32_t id);
int    arcflare_rebuild(ArcFlare_Index* idx);
int    arcflare_rebuild_brute_force(ArcFlare_Index* idx, int k_neighbors,
                                     int n_threads, float new_alpha,
                                     int new_max_edges, int k_cross, int n_check);
int    arcflare_rebuild_self(ArcFlare_Index* idx, int k_search, float gamma,
                              int n_threads, float new_alpha, int new_max_edges);
int    arcflare_rebuild_multi_tier(ArcFlare_Index* idx, int k_clusters,
                                    int routing_pq_m, int n_threads);
int    arcflare_rebuild_routing_pq(ArcFlare_Index* idx, int routing_pq_m);
int    arcflare_reorder_locality(ArcFlare_Index* idx, const char* mode);
int    arcflare_compact_tombstones(ArcFlare_Index* idx);
size_t arcflare_size(const ArcFlare_Index* idx);
int    arcflare_dim(const ArcFlare_Index* idx);

const char* arcflare_last_error(void);

#ifdef __cplusplus
}
#endif
```

- [ ] **Step 2: CMakeLists.txt を作成する**

`sdks/c/CMakeLists.txt`:
```cmake
cmake_minimum_required(VERSION 3.16)
project(arcflare_c LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(ARCFLARE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

find_package(OpenMP QUIET)

add_library(arcflare_c STATIC
  src/arcflare_c.cpp
  "${ARCFLARE_ROOT}/src/Index.cpp"
)

target_include_directories(arcflare_c PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${ARCFLARE_ROOT}/include"
)

target_compile_options(arcflare_c PRIVATE
  -O3 -DNDEBUG -march=native -Wall -Wextra
)

target_compile_definitions(arcflare_c PRIVATE
  AF_BATCH_ROUTING AF_DIST_LUT AF_FP16_BEAM
)

if(OpenMP_CXX_FOUND)
  target_link_libraries(arcflare_c PUBLIC OpenMP::OpenMP_CXX)
endif()

# テスト
option(ARCFLARE_C_BUILD_TESTS "Build C API tests" ON)
if(ARCFLARE_C_BUILD_TESTS)
  add_executable(test_c_api tests/test_c_api.cpp)
  target_link_libraries(test_c_api PRIVATE arcflare_c)
  target_include_directories(test_c_api PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_options(test_c_api PRIVATE -O2 -march=native)
endif()

install(TARGETS arcflare_c ARCHIVE DESTINATION lib)
install(FILES include/arcflare_c.h DESTINATION include)
```

- [ ] **Step 3: ヘッダーのコンパイル確認**

```bash
mkdir -p /home/kpango/go/src/github.com/vdaas/ArcFlare/sdks/c/src
mkdir -p /home/kpango/go/src/github.com/vdaas/ArcFlare/sdks/c/tests
cd /home/kpango/go/src/github.com/vdaas/ArcFlare/sdks/c
cmake -S . -B _build -DCMAKE_BUILD_TYPE=Release -DARCFLARE_C_BUILD_TESTS=OFF 2>&1 | tail -5
```

期待出力: `-- Build files have been written to: .../sdks/c/_build`

- [ ] **Step 4: コミット**

```bash
git add sdks/c/include/arcflare_c.h sdks/c/CMakeLists.txt
git commit -m "feat(sdk/c): add C ABI header and CMake build definition"
```

---

### Task 2: C ABI コア実装 (new / build / search / save / load)

**Files:**
- Create: `sdks/c/src/arcflare_c.cpp`

**Interfaces:**
- Consumes: `sdks/c/include/arcflare_c.h`, `include/arcflare/Index.h`, `include/arcflare/SignQuantizer.h`, `include/arcflare/SoAGraph.h`, `include/arcflare/MetricType.h`
- Produces: `arcflare_params_default`, `arcflare_new`, `arcflare_free`, `arcflare_build_from_data`, `arcflare_insert_batch`, `arcflare_insert`, `arcflare_build_multi_tier`, `arcflare_build_sq4sq2_only`, `arcflare_encode_new_node`, `arcflare_save`, `arcflare_load`, `arcflare_search`, `arcflare_search_batch`, `arcflare_dim`, `arcflare_last_error`

- [ ] **Step 1: arcflare_c.cpp を作成する**

`sdks/c/src/arcflare_c.cpp`:
```cpp
#include "arcflare_c.h"
#include "arcflare/Index.h"
#include "arcflare/SignQuantizer.h"
#include "arcflare/SoAGraph.h"
#include "arcflare/SearchContext.h"
#include "arcflare/MetricType.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <filesystem>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ─── スレッドローカルエラー文字列 ────────────────────────────────────────────
thread_local static std::string tl_last_error;
static void set_error(const std::exception& e) noexcept {
    try { tl_last_error = e.what(); } catch (...) {}
}
static void set_error(const char* msg) noexcept {
    try { tl_last_error = msg; } catch (...) {}
}

const char* arcflare_last_error(void) {
    return tl_last_error.c_str();
}

// ─── 内部構造体 ────────────────────────────────────────────────────────────────
// 2フェーズ設計:
//   Phase 1 (arcflare_new後): pre_bq_ が有効, impl_ は nullptr
//   Phase 2 (arcflare_build_from_data後): pre_bq_ は消費済み, impl_ が有効
//   arcflare_load後: pre_bq_ は nullptr, impl_ が有効 (Phase 2と同様)
struct ArcFlare_Index {
    ArcFlare::ArcFlareIndex::Property    prop_;
    std::unique_ptr<ArcFlare::SignQuantizer> pre_bq_;  // build 前のみ
    std::unique_ptr<ArcFlare::ArcFlareIndex> impl_;
    int dim_ = 0;
};

// ─── SearchParameters 変換ヘルパー ────────────────────────────────────────────
static ArcFlare::SearchParameters to_cpp(const ArcFlare_SearchParams& p) {
    ArcFlare::SearchParameters sp;
    sp.k                    = p.k;
    sp.ef                   = p.ef;
    sp.max_visits           = p.max_visits;
    sp.gamma_enq            = p.gamma_enq;
    sp.gamma_term           = p.gamma_term;
    sp.k_prime_factor       = p.k_prime_factor;
    sp.rerank_factor        = p.rerank_factor;
    sp.rerank_n             = p.rerank_n;
    sp.rerank_sq8           = p.rerank_sq8;
    sp.n_cluster_probe      = p.n_cluster_probe;
    sp.n_probe              = p.n_probe;
    sp.seeds                = p.seeds;
    sp.n_cluster_seeds      = p.n_cluster_seeds;
    sp.seeds_per_cluster    = p.seeds_per_cluster;
    sp.cap_cluster_members  = p.cap_cluster_members;
    sp.pool_extra           = p.pool_extra;
    sp.term_eps             = p.term_eps;
    sp.term_eps_fp16        = p.term_eps_fp16;
    sp.adaptive_ef_threshold = p.adaptive_ef_threshold;
    sp.adaptive_ef_extended = p.adaptive_ef_extended;
    sp.angular_expand_n     = p.angular_expand_n;
    return sp;
}

// ─── API 実装 ─────────────────────────────────────────────────────────────────

ArcFlare_SearchParams arcflare_params_default(void) {
    ArcFlare_SearchParams p{};
    p.k                      = 10;
    p.ef                     = 0;
    p.max_visits             = 0;
    p.gamma_enq              = 0.2f;
    p.gamma_term             = 0.4f;
    p.k_prime_factor         = -1.0f;
    p.rerank_factor          = 0;
    p.rerank_n               = 0;
    p.rerank_sq8             = 0;
    p.n_cluster_probe        = 4;
    p.n_probe                = 0;
    p.seeds                  = 0;
    p.n_cluster_seeds        = 0;
    p.seeds_per_cluster      = 0;
    p.cap_cluster_members    = 0;
    p.pool_extra             = 0;
    p.term_eps               = -1.0f;
    p.term_eps_fp16          = -1.0f;
    p.adaptive_ef_threshold  = -1.0f;
    p.adaptive_ef_extended   = 0;
    p.angular_expand_n       = 0;
    return p;
}

ArcFlare_Index* arcflare_new(int dim, float alpha, int max_edges,
                              int angular, int k_clusters,
                              int n_entry_points, int n_cluster_seeds) {
    try {
        auto* h = new ArcFlare_Index;
        h->dim_                  = dim;
        h->prop_.dimension       = dim;
        h->prop_.alpha           = alpha;
        h->prop_.max_edges       = max_edges;
        h->prop_.k_clusters      = k_clusters;
        h->prop_.n_entry_points  = n_entry_points;
        h->prop_.n_cluster_seeds = n_cluster_seeds;
        h->prop_.gamma_enq       = 0.15f;
        h->prop_.gamma_term      = 0.35f;
        h->prop_.k_prime_factor  = 2.0f;
        h->prop_.metric = angular ? ArcFlare::MetricType::Angular
                                  : ArcFlare::MetricType::L2;
        h->pre_bq_ = std::make_unique<ArcFlare::SignQuantizer>();
        h->pre_bq_->init(dim);
        h->pre_bq_->setRandomRotation(42);
        return h;
    } catch (const std::exception& e) { set_error(e); return nullptr; }
}

void arcflare_free(ArcFlare_Index* h) { delete h; }

int arcflare_dim(const ArcFlare_Index* h) {
    if (!h) return 0;
    return h->dim_;
}

// Python SDK の build() に準拠: calibrateTau → ArcFlareIndex 構築 → insertBatch
// 参照: sdks/python/src/arcflare_binding.cpp:69-109
int arcflare_build_from_data(ArcFlare_Index* h, const float* data, int n,
                              int n_threads, int batch_size) {
    if (!h) { set_error("null index"); return -1; }
    if (h->impl_) { set_error("already built; use insert_batch for incremental inserts"); return -1; }
    if (!h->pre_bq_) { set_error("SignQuantizer not initialized"); return -1; }
    try {
        // calibrateTau: 最初の min(n, 50000) サンプルで実行
        {
            int ns = std::min(n, 50000);
            std::vector<const float*> ptrs(static_cast<size_t>(ns));
            for (int i = 0; i < ns; ++i)
                ptrs[static_cast<size_t>(i)] = data + static_cast<size_t>(i) * h->dim_;
            h->pre_bq_->calibrateTau(ptrs, ns, h->prop_.metric);
        }
        auto graph = std::make_unique<ArcFlare::SoAGraph>((h->dim_ + 63) / 64);
        h->impl_ = std::make_unique<ArcFlare::ArcFlareIndex>(
            h->prop_, std::move(*h->pre_bq_), std::move(graph),
            std::vector<uint32_t>{}, std::vector<uint16_t>{});
        h->pre_bq_.reset();  // 消費済み

#ifdef _OPENMP
        if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
        n_threads = 1;
#endif
        if (batch_size <= 0) batch_size = n;
        for (int b = 0; b < n; b += batch_size) {
            int bn = std::min(batch_size, n - b);
            h->impl_->insertBatch(
                data + static_cast<size_t>(b) * h->dim_, bn, n_threads);
        }
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_insert_batch(ArcFlare_Index* h, const float* data, int n, int n_threads) {
    if (!h || !h->impl_) { set_error("index not built; call arcflare_build_from_data first"); return -1; }
    try {
#ifdef _OPENMP
        if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
        n_threads = 1;
#endif
        h->impl_->insertBatch(data, n, n_threads);
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_insert(ArcFlare_Index* h, const float* vec, uint32_t* id_out) {
    if (!h || !h->impl_) { set_error("index not built"); return -1; }
    try {
        std::vector<float> v(vec, vec + h->dim_);
        uint32_t id = h->impl_->insert(v);
        if (id_out) *id_out = id;
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_build_multi_tier(ArcFlare_Index* h, int routing_pq_m) {
    if (!h || !h->impl_) { set_error("index not built"); return -1; }
    try {
        if (routing_pq_m > 0) h->impl_->setRoutingPQM(routing_pq_m);
        h->impl_->buildMultiTier();
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_build_sq4sq2_only(ArcFlare_Index* h) {
    if (!h || !h->impl_) { set_error("index not built"); return -1; }
    try { h->impl_->buildSQ4SQ2Only(); return 0; }
    catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_encode_new_node(ArcFlare_Index* h, uint32_t new_id) {
    if (!h || !h->impl_) { set_error("index not built"); return -1; }
    try { h->impl_->encodeNewNodeMultiTier(new_id); return 0; }
    catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_save(ArcFlare_Index* h, const char* dir) {
    if (!h || !h->impl_) { set_error("index not built"); return -1; }
    try {
        fs::create_directories(dir);
        h->impl_->save(std::string(dir) + "/aqindex");
        h->impl_->saveMultiTier(dir);
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_load(ArcFlare_Index** out, const char* dir) {
    if (!out || !dir) { set_error("null argument"); return -1; }
    try {
        std::string d(dir);
        auto* h = new ArcFlare_Index;
        h->impl_ = std::make_unique<ArcFlare::ArcFlareIndex>(
            ArcFlare::ArcFlareIndex::load(d + "/aqindex"));
        h->impl_->loadMultiTier(d);
        h->dim_ = h->impl_->dim();
        *out = h;
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_search(ArcFlare_Index* h, const float* query,
                     const ArcFlare_SearchParams* params,
                     ArcFlare_SearchResult* results_out, int k) {
    if (!h || !h->impl_) { set_error("index not loaded"); return -1; }
    try {
        std::vector<float> qvec(query, query + h->dim_);
        ArcFlare::SearchParameters sp = to_cpp(*params);
        sp.k = k;
        ArcFlare::SearchContext ctx;
        auto res = h->impl_->search(qvec, sp, ctx);
        const float inf = std::numeric_limits<float>::infinity();
        for (int i = 0; i < k; ++i) {
            if (i < (int)res.size()) {
                results_out[i] = {res[static_cast<size_t>(i)].id, res[static_cast<size_t>(i)].distance};
            } else {
                results_out[i] = {UINT32_MAX, inf};
            }
        }
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_search_batch(ArcFlare_Index* h, const float* queries, int nq,
                           const ArcFlare_SearchParams* params,
                           ArcFlare_SearchResult* results_out, int k, int n_threads) {
    if (!h || !h->impl_) { set_error("index not loaded"); return -1; }
    try {
        ArcFlare::SearchParameters sp = to_cpp(*params);
        sp.k = k;
        const int d = h->dim_;
        const float inf = std::numeric_limits<float>::infinity();

#ifdef _OPENMP
        if (n_threads > 0) omp_set_num_threads(n_threads);
        #pragma omp parallel
        {
            ArcFlare::SearchContext ctx;
            #pragma omp for schedule(dynamic, 4)
            for (int qi = 0; qi < nq; ++qi) {
                std::vector<float> qvec(queries + static_cast<size_t>(qi) * d,
                                        queries + static_cast<size_t>(qi) * d + d);
                auto res = h->impl_->search(qvec, sp, ctx);
                ArcFlare_SearchResult* row = results_out + static_cast<size_t>(qi) * k;
                for (int i = 0; i < k; ++i) {
                    row[i] = (i < (int)res.size())
                              ? ArcFlare_SearchResult{res[static_cast<size_t>(i)].id, res[static_cast<size_t>(i)].distance}
                              : ArcFlare_SearchResult{UINT32_MAX, inf};
                }
            }
        }
#else
        (void)n_threads;
        ArcFlare::SearchContext ctx;
        for (int qi = 0; qi < nq; ++qi) {
            std::vector<float> qvec(queries + static_cast<size_t>(qi) * d,
                                    queries + static_cast<size_t>(qi) * d + d);
            auto res = h->impl_->search(qvec, sp, ctx);
            ArcFlare_SearchResult* row = results_out + static_cast<size_t>(qi) * k;
            for (int i = 0; i < k; ++i) {
                row[i] = (i < (int)res.size())
                          ? ArcFlare_SearchResult{res[static_cast<size_t>(i)].id, res[static_cast<size_t>(i)].distance}
                          : ArcFlare_SearchResult{UINT32_MAX, inf};
            }
        }
#endif
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

size_t arcflare_size(const ArcFlare_Index* h) {
    if (!h || !h->impl_) return 0;
    return h->impl_->size();
}
```

- [ ] **Step 2: ビルドが通ることを確認する**

```bash
cd /home/kpango/go/src/github.com/vdaas/ArcFlare/sdks/c
cmake -S . -B _build -DCMAKE_BUILD_TYPE=Release -DARCFLARE_C_BUILD_TESTS=OFF
cmake --build _build -j$(nproc) 2>&1 | tail -10
ls _build/libarcflare_c.a
```

期待出力: `_build/libarcflare_c.a` が存在する

- [ ] **Step 3: コミット**

```bash
git add sdks/c/src/arcflare_c.cpp
git commit -m "feat(sdk/c): implement core C ABI (new/build/search/save/load)"
```

---

### Task 3: C ABI グラフ管理関数 + スモークテスト

**Files:**
- Modify: `sdks/c/src/arcflare_c.cpp` (末尾に追記)
- Create: `sdks/c/tests/test_c_api.cpp`

**Interfaces:**
- Consumes: Task 2 の `arcflare_c.cpp`
- Produces: `arcflare_remove`, `arcflare_rebuild`, `arcflare_rebuild_brute_force`, `arcflare_rebuild_self`, `arcflare_rebuild_multi_tier`, `arcflare_rebuild_routing_pq`, `arcflare_reorder_locality`, `arcflare_compact_tombstones`

- [ ] **Step 1: グラフ管理関数を arcflare_c.cpp に追記する**

`sdks/c/src/arcflare_c.cpp` の末尾に追記:
```cpp
int arcflare_remove(ArcFlare_Index* h, uint32_t id) {
    if (!h || !h->impl_) { set_error("index not built"); return -1; }
    try { h->impl_->remove(id); return 0; }
    catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_rebuild(ArcFlare_Index* h) {
    if (!h || !h->impl_) { set_error("index not built"); return -1; }
    try { h->impl_->rebuild(); return 0; }
    catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_rebuild_brute_force(ArcFlare_Index* h, int k_neighbors, int n_threads,
                                  float new_alpha, int new_max_edges,
                                  int k_cross, int n_check) {
    if (!h || !h->impl_) { set_error("index not built"); return -1; }
    try {
        h->impl_->rebuildGraphBruteForce(k_neighbors, n_threads, new_alpha,
                                          new_max_edges, k_cross, n_check);
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_rebuild_self(ArcFlare_Index* h, int k_search, float gamma,
                           int n_threads, float new_alpha, int new_max_edges) {
    if (!h || !h->impl_) { set_error("index not built"); return -1; }
    try {
        h->impl_->rebuildGraphSelf(k_search, gamma, n_threads, new_alpha, new_max_edges);
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_rebuild_multi_tier(ArcFlare_Index* h, int k_clusters,
                                 int routing_pq_m, int n_threads) {
    if (!h || !h->impl_) { set_error("index not built"); return -1; }
    try {
        (void)n_threads;
        if (k_clusters > 0) h->impl_->prop().k_clusters = k_clusters;
        if (routing_pq_m > 0) h->impl_->setRoutingPQM(routing_pq_m);
        h->impl_->buildMultiTier();
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_rebuild_routing_pq(ArcFlare_Index* h, int routing_pq_m) {
    if (!h || !h->impl_) { set_error("index not loaded"); return -1; }
    try { h->impl_->rebuildRoutingPQ(routing_pq_m); return 0; }
    catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_reorder_locality(ArcFlare_Index* h, const char* mode) {
    if (!h || !h->impl_) { set_error("index not built"); return -1; }
    try {
        ArcFlare::ArcFlareIndex::ReorderMode m = ArcFlare::ArcFlareIndex::ReorderMode::GORDER;
        if (mode) {
            std::string s(mode);
            if (s == "bfs") m = ArcFlare::ArcFlareIndex::ReorderMode::BFS;
            else if (s == "rcm") m = ArcFlare::ArcFlareIndex::ReorderMode::RCM;
        }
        h->impl_->reorderForLocality(m);
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_compact_tombstones(ArcFlare_Index* h) {
    if (!h || !h->impl_) { set_error("index not built"); return -1; }
    try { h->impl_->rebuild(); return 0; }
    catch (const std::exception& e) { set_error(e); return -1; }
}
```

- [ ] **Step 2: スモークテストを作成する**

`sdks/c/tests/test_c_api.cpp`:
```cpp
#include "arcflare_c.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static std::vector<float> make_data(int n, int dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> data(static_cast<size_t>(n) * dim);
    for (auto& v : data) v = dist(rng);
    return data;
}

int main() {
    const int DIM = 32, N = 1000, K = 10;
    auto data = make_data(N, DIM, 42);

    // ── new + build_from_data + build_multi_tier ─────────────────────────────
    ArcFlare_Index* idx = arcflare_new(DIM, 1.2f, 32, 0, 64, 4, 16);
    assert(idx != nullptr && "arcflare_new failed");

    assert(arcflare_build_from_data(idx, data.data(), N, 1, 0) == 0);
    assert(arcflare_build_multi_tier(idx, 0) == 0);
    assert(arcflare_size(idx) == static_cast<size_t>(N));
    assert(arcflare_dim(idx) == DIM);

    // ── search (query = data[0]) ─────────────────────────────────────────────
    ArcFlare_SearchParams params = arcflare_params_default();
    params.k = K;
    std::vector<ArcFlare_SearchResult> results(K);
    assert(arcflare_search(idx, data.data(), &params, results.data(), K) == 0);
    assert(results[0].id == 0 && "exact match should be top-1");
    assert(results[0].distance < 1e-3f);

    // ── search_batch ─────────────────────────────────────────────────────────
    const int NQ = 5;
    std::vector<ArcFlare_SearchResult> batch_results(static_cast<size_t>(NQ) * K);
    assert(arcflare_search_batch(idx, data.data(), NQ, &params,
                                  batch_results.data(), K, 1) == 0);
    for (int qi = 0; qi < NQ; ++qi)
        assert(batch_results[static_cast<size_t>(qi) * K].id == static_cast<uint32_t>(qi));

    // ── save / load ──────────────────────────────────────────────────────────
    assert(arcflare_save(idx, "/tmp/arcflare_c_test") == 0);
    arcflare_free(idx);

    ArcFlare_Index* idx2 = nullptr;
    assert(arcflare_load(&idx2, "/tmp/arcflare_c_test") == 0);
    assert(idx2 != nullptr);
    assert(arcflare_size(idx2) == static_cast<size_t>(N));
    assert(arcflare_dim(idx2) == DIM);

    std::vector<ArcFlare_SearchResult> results2(K);
    assert(arcflare_search(idx2, data.data(), &params, results2.data(), K) == 0);
    assert(results2[0].id == 0);

    // ── remove + compact_tombstones ──────────────────────────────────────────
    assert(arcflare_remove(idx2, 999) == 0);
    assert(arcflare_compact_tombstones(idx2) == 0);
    assert(arcflare_size(idx2) == static_cast<size_t>(N - 1));

    arcflare_free(idx2);
    printf("All C API tests passed!\n");
    return 0;
}
```

- [ ] **Step 3: テストをビルドして実行する**

```bash
cd /home/kpango/go/src/github.com/vdaas/ArcFlare/sdks/c
cmake -S . -B _build -DCMAKE_BUILD_TYPE=Release -DARCFLARE_C_BUILD_TESTS=ON
cmake --build _build -j$(nproc)
./_build/test_c_api
```

期待出力: `All C API tests passed!`

- [ ] **Step 4: コミット**

```bash
git add sdks/c/src/arcflare_c.cpp sdks/c/tests/test_c_api.cpp
git commit -m "feat(sdk/c): add graph management functions and smoke test"
```

---

### Task 4: Rust arcflare-sys crate (bindgen FFI)

**Files:**
- Create: `sdks/rust/Cargo.toml`
- Create: `sdks/rust/arcflare-sys/Cargo.toml`
- Create: `sdks/rust/arcflare-sys/build.rs`
- Create: `sdks/rust/arcflare-sys/src/lib.rs`

**Interfaces:**
- Consumes: `sdks/c/include/arcflare_c.h`, `sdks/c/_build/libarcflare_c.a`
- Produces: Rust の `arcflare_sys::ArcFlare_Index`, `arcflare_sys::ArcFlare_SearchParams`, `arcflare_sys::ArcFlare_SearchResult`, 全 C 関数の unsafe extern

- [ ] **Step 1: Rust workspace を作成する**

`sdks/rust/Cargo.toml`:
```toml
[workspace]
members = [
    "arcflare-sys",
    "arcflare",
]
resolver = "2"
```

- [ ] **Step 2: arcflare-sys の Cargo.toml を作成する**

`sdks/rust/arcflare-sys/Cargo.toml`:
```toml
[package]
name = "arcflare-sys"
version = "0.1.0"
edition = "2021"
build = "build.rs"
links = "arcflare_c"

[build-dependencies]
cmake = "0.1"
bindgen = "0.69"
```

- [ ] **Step 3: build.rs を作成する**

`sdks/rust/arcflare-sys/build.rs`:
```rust
use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let c_sdk = manifest.join("../../c");

    // 1. cmake で libarcflare_c.a をビルド
    let dst = cmake::Config::new(&c_sdk)
        .define("CMAKE_BUILD_TYPE", "Release")
        .define("ARCFLARE_C_BUILD_TESTS", "OFF")
        .build_target("arcflare_c")
        .build();

    // cmake の出力ディレクトリに libarcflare_c.a が生成される
    println!(
        "cargo:rustc-link-search=native={}/build",
        dst.display()
    );
    println!("cargo:rustc-link-lib=static=arcflare_c");
    println!("cargo:rustc-link-lib=stdc++");
    // OpenMP (Linux: gomp, macOS: omp)
    if cfg!(target_os = "macos") {
        println!("cargo:rustc-link-lib=omp");
    } else {
        println!("cargo:rustc-link-lib=gomp");
    }

    // 2. bindgen で bindings.rs を生成
    let bindings = bindgen::Builder::default()
        .header(
            c_sdk
                .join("include/arcflare_c.h")
                .to_str()
                .unwrap(),
        )
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("Unable to generate bindings");

    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    bindings
        .write_to_file(out.join("bindings.rs"))
        .expect("Couldn't write bindings");

    // ヘッダー変更時に再ビルドするよう通知
    println!(
        "cargo:rerun-if-changed={}",
        c_sdk.join("include/arcflare_c.h").display()
    );
}
```

- [ ] **Step 4: src/lib.rs を作成する**

`sdks/rust/arcflare-sys/src/lib.rs`:
```rust
#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(dead_code)]
#![allow(clippy::all)]

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
```

- [ ] **Step 5: ビルドが通ることを確認する**

```bash
cd /home/kpango/go/src/github.com/vdaas/ArcFlare/sdks/rust
cargo build -p arcflare-sys --release 2>&1 | tail -10
```

期待出力: `Compiling arcflare-sys v0.1.0` ... `Finished`

- [ ] **Step 6: コミット**

```bash
git add sdks/rust/
git commit -m "feat(sdk/rust): add arcflare-sys crate with bindgen FFI"
```

---

### Task 5: Rust arcflare crate — Error / SearchParams Builder / Index

**Files:**
- Create: `sdks/rust/arcflare/Cargo.toml`
- Create: `sdks/rust/arcflare/src/lib.rs`
- Create: `sdks/rust/arcflare/src/error.rs`
- Create: `sdks/rust/arcflare/src/params.rs`
- Create: `sdks/rust/arcflare/src/index.rs`

**Interfaces:**
- Consumes: `arcflare-sys` の全 extern 関数
- Produces: `arcflare::{Index, SearchResult, SearchParams, SearchParamsBuilder, Error}`

- [ ] **Step 1: Cargo.toml を作成する**

`sdks/rust/arcflare/Cargo.toml`:
```toml
[package]
name = "arcflare"
version = "0.1.0"
edition = "2021"

[dependencies]
arcflare-sys = { path = "../arcflare-sys" }
thiserror = "1"

[dev-dependencies]
rand = "0.8"
```

- [ ] **Step 2: src/error.rs を作成する**

`sdks/rust/arcflare/src/error.rs`:
```rust
use std::ffi::CStr;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("ArcFlare C error: {0}")]
    C(String),
    #[error("null pointer returned")]
    NullPointer,
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn last_error() -> Error {
    let msg = unsafe {
        let ptr = arcflare_sys::arcflare_last_error();
        if ptr.is_null() {
            "unknown error".to_owned()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    Error::C(msg)
}
```

- [ ] **Step 3: src/params.rs を作成する**

`sdks/rust/arcflare/src/params.rs`:
```rust
use arcflare_sys::ArcFlare_SearchParams;

pub struct SearchParams(pub(crate) ArcFlare_SearchParams);

pub struct SearchParamsBuilder(ArcFlare_SearchParams);

impl SearchParamsBuilder {
    pub fn new() -> Self {
        let inner = unsafe { arcflare_sys::arcflare_params_default() };
        Self(inner)
    }

    pub fn k(mut self, v: i32) -> Self                  { self.0.k = v; self }
    pub fn ef(mut self, v: i32) -> Self                 { self.0.ef = v; self }
    pub fn max_visits(mut self, v: i32) -> Self         { self.0.max_visits = v; self }
    pub fn gamma_enq(mut self, v: f32) -> Self          { self.0.gamma_enq = v; self }
    pub fn gamma_term(mut self, v: f32) -> Self         { self.0.gamma_term = v; self }
    pub fn k_prime_factor(mut self, v: f32) -> Self     { self.0.k_prime_factor = v; self }
    pub fn rerank_factor(mut self, v: i32) -> Self      { self.0.rerank_factor = v; self }
    pub fn rerank_n(mut self, v: i32) -> Self           { self.0.rerank_n = v; self }
    pub fn rerank_sq8(mut self, v: i32) -> Self         { self.0.rerank_sq8 = v; self }
    pub fn n_cluster_probe(mut self, v: i32) -> Self    { self.0.n_cluster_probe = v; self }
    pub fn n_probe(mut self, v: i32) -> Self            { self.0.n_probe = v; self }
    pub fn seeds(mut self, v: i32) -> Self              { self.0.seeds = v; self }
    pub fn n_cluster_seeds(mut self, v: i32) -> Self    { self.0.n_cluster_seeds = v; self }
    pub fn seeds_per_cluster(mut self, v: i32) -> Self  { self.0.seeds_per_cluster = v; self }
    pub fn cap_cluster_members(mut self, v: i32) -> Self { self.0.cap_cluster_members = v; self }
    pub fn pool_extra(mut self, v: i32) -> Self         { self.0.pool_extra = v; self }
    pub fn term_eps(mut self, v: f32) -> Self           { self.0.term_eps = v; self }
    pub fn term_eps_fp16(mut self, v: f32) -> Self      { self.0.term_eps_fp16 = v; self }
    pub fn adaptive_ef_threshold(mut self, v: f32) -> Self { self.0.adaptive_ef_threshold = v; self }
    pub fn adaptive_ef_extended(mut self, v: i32) -> Self  { self.0.adaptive_ef_extended = v; self }
    pub fn angular_expand_n(mut self, v: i32) -> Self   { self.0.angular_expand_n = v; self }

    pub fn build(self) -> SearchParams { SearchParams(self.0) }
}

impl Default for SearchParamsBuilder {
    fn default() -> Self { Self::new() }
}
```

- [ ] **Step 4: src/index.rs を作成する**

`sdks/rust/arcflare/src/index.rs`:
```rust
use crate::error::{last_error, Error, Result};
use crate::params::SearchParams;
use arcflare_sys::*;
use std::ffi::CString;

#[derive(Debug, Clone, Copy)]
pub struct SearchResult {
    pub id: u32,
    pub distance: f32,
}

pub struct Index {
    ptr: *mut ArcFlare_Index,
    dim: usize,
}

unsafe impl Send for Index {}
unsafe impl Sync for Index {}

impl Index {
    pub fn new(
        dim: i32, alpha: f32, max_edges: i32, angular: bool,
        k_clusters: i32, n_entry_points: i32, n_cluster_seeds: i32,
    ) -> Result<Self> {
        let ptr = unsafe {
            arcflare_new(dim, alpha, max_edges, angular as i32,
                         k_clusters, n_entry_points, n_cluster_seeds)
        };
        if ptr.is_null() { return Err(last_error()); }
        Ok(Self { ptr, dim: dim as usize })
    }

    pub fn build_from_data(
        &self, data: &[f32], n: i32, n_threads: i32, batch_size: i32,
    ) -> Result<()> {
        let rc = unsafe {
            arcflare_build_from_data(self.ptr, data.as_ptr(), n, n_threads, batch_size)
        };
        if rc != 0 { return Err(last_error()); }
        Ok(())
    }

    pub fn insert_batch(&self, data: &[f32], n: i32, n_threads: i32) -> Result<()> {
        let rc = unsafe { arcflare_insert_batch(self.ptr, data.as_ptr(), n, n_threads) };
        if rc != 0 { return Err(last_error()); }
        Ok(())
    }

    pub fn insert(&self, vec: &[f32]) -> Result<u32> {
        if vec.len() != self.dim {
            return Err(Error::DimensionMismatch { expected: self.dim, got: vec.len() });
        }
        let mut id = 0u32;
        let rc = unsafe { arcflare_insert(self.ptr, vec.as_ptr(), &mut id) };
        if rc != 0 { return Err(last_error()); }
        Ok(id)
    }

    pub fn build_multi_tier(&self, routing_pq_m: i32) -> Result<()> {
        let rc = unsafe { arcflare_build_multi_tier(self.ptr, routing_pq_m) };
        if rc != 0 { return Err(last_error()); }
        Ok(())
    }

    pub fn build_sq4sq2_only(&self) -> Result<()> {
        let rc = unsafe { arcflare_build_sq4sq2_only(self.ptr) };
        if rc != 0 { return Err(last_error()); }
        Ok(())
    }

    pub fn encode_new_node(&self, new_id: u32) -> Result<()> {
        let rc = unsafe { arcflare_encode_new_node(self.ptr, new_id) };
        if rc != 0 { return Err(last_error()); }
        Ok(())
    }

    pub fn save(&self, dir: &str) -> Result<()> {
        let cdir = CString::new(dir).unwrap();
        let rc = unsafe { arcflare_save(self.ptr, cdir.as_ptr()) };
        if rc != 0 { return Err(last_error()); }
        Ok(())
    }

    pub fn load(dir: &str) -> Result<Self> {
        let cdir = CString::new(dir).unwrap();
        let mut ptr: *mut ArcFlare_Index = std::ptr::null_mut();
        let rc = unsafe { arcflare_load(&mut ptr, cdir.as_ptr()) };
        if rc != 0 { return Err(last_error()); }
        if ptr.is_null() { return Err(Error::NullPointer); }
        let dim = unsafe { arcflare_dim(ptr) } as usize;
        Ok(Self { ptr, dim })
    }

    pub fn search(&self, query: &[f32], params: &SearchParams) -> Result<Vec<SearchResult>> {
        let k = params.0.k as usize;
        let mut buf = vec![ArcFlare_SearchResult { id: 0, distance: 0.0 }; k];
        let rc = unsafe {
            arcflare_search(self.ptr, query.as_ptr(), &params.0, buf.as_mut_ptr(), k as i32)
        };
        if rc != 0 { return Err(last_error()); }
        Ok(buf.into_iter().map(|r| SearchResult { id: r.id, distance: r.distance }).collect())
    }

    pub fn search_batch(
        &self, queries: &[f32], nq: i32, n_threads: i32, params: &SearchParams,
    ) -> Result<Vec<SearchResult>> {
        let k = params.0.k as usize;
        let mut buf = vec![ArcFlare_SearchResult { id: 0, distance: 0.0 }; nq as usize * k];
        let rc = unsafe {
            arcflare_search_batch(
                self.ptr, queries.as_ptr(), nq, &params.0,
                buf.as_mut_ptr(), k as i32, n_threads,
            )
        };
        if rc != 0 { return Err(last_error()); }
        Ok(buf.into_iter().map(|r| SearchResult { id: r.id, distance: r.distance }).collect())
    }

    pub fn search_batch_into(
        &self, queries: &[f32], nq: i32, n_threads: i32,
        params: &SearchParams, out: &mut Vec<SearchResult>,
    ) -> Result<()> {
        let k = params.0.k as usize;
        let mut buf = vec![ArcFlare_SearchResult { id: 0, distance: 0.0 }; nq as usize * k];
        let rc = unsafe {
            arcflare_search_batch(
                self.ptr, queries.as_ptr(), nq, &params.0,
                buf.as_mut_ptr(), k as i32, n_threads,
            )
        };
        if rc != 0 { return Err(last_error()); }
        out.clear();
        out.extend(buf.into_iter().map(|r| SearchResult { id: r.id, distance: r.distance }));
        Ok(())
    }

    pub fn remove(&self, id: u32) -> Result<()> {
        let rc = unsafe { arcflare_remove(self.ptr, id) };
        if rc != 0 { return Err(last_error()); }
        Ok(())
    }

    pub fn rebuild(&self) -> Result<()> {
        let rc = unsafe { arcflare_rebuild(self.ptr) };
        if rc != 0 { return Err(last_error()); }
        Ok(())
    }

    pub fn rebuild_brute_force(
        &self, k_neighbors: i32, n_threads: i32, new_alpha: f32,
        new_max_edges: i32, k_cross: i32, n_check: i32,
    ) -> Result<()> {
        let rc = unsafe {
            arcflare_rebuild_brute_force(
                self.ptr, k_neighbors, n_threads, new_alpha, new_max_edges, k_cross, n_check,
            )
        };
        if rc != 0 { return Err(last_error()); }
        Ok(())
    }

    pub fn rebuild_self(
        &self, k_search: i32, gamma: f32, n_threads: i32,
        new_alpha: f32, new_max_edges: i32,
    ) -> Result<()> {
        let rc = unsafe {
            arcflare_rebuild_self(self.ptr, k_search, gamma, n_threads, new_alpha, new_max_edges)
        };
        if rc != 0 { return Err(last_error()); }
        Ok(())
    }

    pub fn rebuild_multi_tier(&self, k_clusters: i32, routing_pq_m: i32, n_threads: i32) -> Result<()> {
        let rc = unsafe { arcflare_rebuild_multi_tier(self.ptr, k_clusters, routing_pq_m, n_threads) };
        if rc != 0 { return Err(last_error()); }
        Ok(())
    }

    pub fn rebuild_routing_pq(&self, routing_pq_m: i32) -> Result<()> {
        let rc = unsafe { arcflare_rebuild_routing_pq(self.ptr, routing_pq_m) };
        if rc != 0 { return Err(last_error()); }
        Ok(())
    }

    pub fn reorder_locality(&self, mode: &str) -> Result<()> {
        let cmode = CString::new(mode).unwrap();
        let rc = unsafe { arcflare_reorder_locality(self.ptr, cmode.as_ptr()) };
        if rc != 0 { return Err(last_error()); }
        Ok(())
    }

    pub fn compact_tombstones(&self) -> Result<()> {
        let rc = unsafe { arcflare_compact_tombstones(self.ptr) };
        if rc != 0 { return Err(last_error()); }
        Ok(())
    }

    pub fn size(&self) -> usize {
        unsafe { arcflare_size(self.ptr) }
    }
}

impl Drop for Index {
    fn drop(&mut self) {
        unsafe { arcflare_free(self.ptr) };
    }
}
```

- [ ] **Step 5: src/lib.rs を作成する**

`sdks/rust/arcflare/src/lib.rs`:
```rust
pub mod error;
pub mod index;
pub mod params;

pub use error::{Error, Result};
pub use index::{Index, SearchResult};
pub use params::{SearchParams, SearchParamsBuilder};
```

- [ ] **Step 6: ビルドが通ることを確認する**

```bash
cd /home/kpango/go/src/github.com/vdaas/ArcFlare/sdks/rust
cargo build -p arcflare --release 2>&1 | tail -10
```

期待出力: `Finished release [optimized] target(s)`

- [ ] **Step 7: コミット**

```bash
git add sdks/rust/arcflare/
git commit -m "feat(sdk/rust): add safe arcflare crate with Builder pattern"
```

---

### Task 6: Rust 統合テスト

**Files:**
- Create: `sdks/rust/arcflare/tests/integration.rs`

**Interfaces:**
- Consumes: `arcflare::{Index, SearchParamsBuilder}`

- [ ] **Step 1: 統合テストを作成する**

`sdks/rust/arcflare/tests/integration.rs`:
```rust
use arcflare::{Index, SearchParamsBuilder};
use rand::{rngs::StdRng, Rng, SeedableRng};

fn make_data(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n * dim).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect()
}

#[test]
fn test_build_search_save_load() {
    const DIM: i32 = 32;
    const N: usize = 1000;
    const K: i32 = 10;

    let data = make_data(N, DIM as usize, 42);

    let idx = Index::new(DIM, 1.2, 32, false, 64, 4, 16).unwrap();
    idx.build_from_data(&data, N as i32, 1, 0).unwrap();
    idx.build_multi_tier(0).unwrap();

    assert_eq!(idx.size(), N);

    let params = SearchParamsBuilder::new().k(K).build();
    let results = idx.search(&data[..DIM as usize], &params).unwrap();

    assert_eq!(results.len(), K as usize);
    assert_eq!(results[0].id, 0, "exact match should be top-1");
    assert!(results[0].distance < 1e-3);

    // save / load
    let dir = format!("/tmp/arcflare_rust_test_{}", std::process::id());
    idx.save(&dir).unwrap();

    let idx2 = Index::load(&dir).unwrap();
    assert_eq!(idx2.size(), N);

    let results2 = idx2.search(&data[..DIM as usize], &params).unwrap();
    assert_eq!(results2[0].id, results[0].id);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn test_search_batch() {
    const DIM: i32 = 32;
    const N: usize = 500;
    const NQ: i32 = 5;
    const K: i32 = 10;

    let data = make_data(N, DIM as usize, 1);
    let idx = Index::new(DIM, 1.2, 32, false, 64, 4, 16).unwrap();
    idx.build_from_data(&data, N as i32, 1, 0).unwrap();
    idx.build_multi_tier(0).unwrap();

    let params = SearchParamsBuilder::new().k(K).build();
    let results = idx.search_batch(&data[..NQ as usize * DIM as usize], NQ, 1, &params).unwrap();

    assert_eq!(results.len(), NQ as usize * K as usize);
    for qi in 0..NQ as usize {
        assert_eq!(results[qi * K as usize].id, qi as u32);
    }
}

#[test]
fn test_search_batch_into() {
    const DIM: i32 = 32;
    const N: usize = 200;
    const NQ: i32 = 3;
    const K: i32 = 5;

    let data = make_data(N, DIM as usize, 7);
    let idx = Index::new(DIM, 1.2, 32, false, 64, 4, 16).unwrap();
    idx.build_from_data(&data, N as i32, 1, 0).unwrap();
    idx.build_multi_tier(0).unwrap();

    let params = SearchParamsBuilder::new().k(K).build();
    let mut out = Vec::new();
    idx.search_batch_into(&data[..NQ as usize * DIM as usize], NQ, 1, &params, &mut out).unwrap();
    assert_eq!(out.len(), NQ as usize * K as usize);
}

#[test]
fn test_remove_and_compact() {
    const DIM: i32 = 32;
    const N: usize = 300;

    let data = make_data(N, DIM as usize, 99);
    let idx = Index::new(DIM, 1.2, 32, false, 64, 4, 16).unwrap();
    idx.build_from_data(&data, N as i32, 1, 0).unwrap();
    idx.build_multi_tier(0).unwrap();

    idx.remove(0).unwrap();
    idx.compact_tombstones().unwrap();
    assert_eq!(idx.size(), N - 1);
}
```

- [ ] **Step 2: テストを実行する**

```bash
cd /home/kpango/go/src/github.com/vdaas/ArcFlare/sdks/rust
cargo test -p arcflare 2>&1 | tail -20
```

期待出力:
```
test test_build_search_save_load ... ok
test test_search_batch ... ok
test test_search_batch_into ... ok
test test_remove_and_compact ... ok
test result: ok. 4 passed; 0 failed
```

- [ ] **Step 3: コミット**

```bash
git add sdks/rust/arcflare/tests/
git commit -m "test(sdk/rust): add integration tests for arcflare crate"
```

---

### Task 7: Go SDK (cgo + Functional Option + 全 Index API)

**Files:**
- Create: `sdks/go/arcflare/go.mod`
- Create: `sdks/go/arcflare/Makefile`
- Create: `sdks/go/arcflare/cgo.go`
- Create: `sdks/go/arcflare/arcflare.go`

**Interfaces:**
- Consumes: `sdks/c/include/arcflare_c.h`, `sdks/c/_build/libarcflare_c.a` (Makefile でビルド)
- Produces: `arcflare.{Index, SearchResult, SearchOption, IndexOption, With*}` 関数群

- [ ] **Step 1: go.mod を作成する**

`sdks/go/arcflare/go.mod`:
```
module github.com/vdaas/arcflare-go

go 1.21
```

- [ ] **Step 2: Makefile を作成する**

`sdks/go/arcflare/Makefile`:
```makefile
ARCFLARE_ROOT := $(abspath ../../..)
C_SDK_ROOT    := $(abspath ../../c)
BUILD_DIR     := $(abspath _cbuild)
LIB_DIR       := $(abspath lib)

.PHONY: build test clean

$(LIB_DIR)/libarcflare_c.a:
	@mkdir -p $(LIB_DIR)
	cmake -S $(C_SDK_ROOT) -B $(BUILD_DIR) \
	      -DCMAKE_BUILD_TYPE=Release \
	      -DARCFLARE_C_BUILD_TESTS=OFF
	cmake --build $(BUILD_DIR) --target arcflare_c -j$$(nproc)
	cp $(BUILD_DIR)/libarcflare_c.a $(LIB_DIR)/

build: $(LIB_DIR)/libarcflare_c.a
	go build ./...

test: $(LIB_DIR)/libarcflare_c.a
	go test -v ./...

clean:
	rm -rf $(BUILD_DIR) $(LIB_DIR)
```

- [ ] **Step 3: lib ディレクトリを作成して libarcflare_c.a をビルドする**

```bash
cd /home/kpango/go/src/github.com/vdaas/ArcFlare/sdks/go/arcflare
mkdir -p lib
make lib/libarcflare_c.a
ls lib/libarcflare_c.a
```

期待出力: `lib/libarcflare_c.a` が存在する

- [ ] **Step 4: cgo.go を作成する**

`sdks/go/arcflare/cgo.go`:
```go
package arcflare

/*
#cgo CFLAGS:  -I${SRCDIR}/../../c/include
#cgo LDFLAGS: -L${SRCDIR}/lib -larcflare_c -lstdc++ -lm -fopenmp
#include "arcflare_c.h"
#include <stdlib.h>
*/
import "C"
```

- [ ] **Step 5: arcflare.go を作成する**

`sdks/go/arcflare/arcflare.go`:
```go
package arcflare

import (
	"fmt"
	"runtime"
	"unsafe"
)

// SearchResult は検索結果の1件。
type SearchResult struct {
	ID       uint32
	Distance float32
}

// searchParams は C の ArcFlare_SearchParams に対応する内部型。
type searchParams struct {
	K                   int
	EF                  int
	MaxVisits           int
	GammaEnq            float32
	GammaTerm           float32
	KPrimeFactor        float32
	RerankFactor        int
	RerankN             int
	RerankSQ8           int
	NClusterProbe       int
	NProbe              int
	Seeds               int
	NClusterSeeds       int
	SeedsPerCluster     int
	CapClusterMembers   int
	PoolExtra           int
	TermEps             float32
	TermEpsFP16         float32
	AdaptiveEFThreshold float32
	AdaptiveEFExtended  int
	AngularExpandN      int
	NThreads            int
}

func defaultSearchParams() searchParams {
	return searchParams{
		K: 10, GammaEnq: 0.2, GammaTerm: 0.4,
		KPrimeFactor: -1.0, NClusterProbe: 4,
		TermEps: -1.0, TermEpsFP16: -1.0, AdaptiveEFThreshold: -1.0,
	}
}

func (p *searchParams) toCParams() C.ArcFlare_SearchParams {
	return C.ArcFlare_SearchParams{
		k:                     C.int(p.K),
		ef:                    C.int(p.EF),
		max_visits:            C.int(p.MaxVisits),
		gamma_enq:             C.float(p.GammaEnq),
		gamma_term:            C.float(p.GammaTerm),
		k_prime_factor:        C.float(p.KPrimeFactor),
		rerank_factor:         C.int(p.RerankFactor),
		rerank_n:              C.int(p.RerankN),
		rerank_sq8:            C.int(p.RerankSQ8),
		n_cluster_probe:       C.int(p.NClusterProbe),
		n_probe:               C.int(p.NProbe),
		seeds:                 C.int(p.Seeds),
		n_cluster_seeds:       C.int(p.NClusterSeeds),
		seeds_per_cluster:     C.int(p.SeedsPerCluster),
		cap_cluster_members:   C.int(p.CapClusterMembers),
		pool_extra:            C.int(p.PoolExtra),
		term_eps:              C.float(p.TermEps),
		term_eps_fp16:         C.float(p.TermEpsFP16),
		adaptive_ef_threshold: C.float(p.AdaptiveEFThreshold),
		adaptive_ef_extended:  C.int(p.AdaptiveEFExtended),
		angular_expand_n:      C.int(p.AngularExpandN),
	}
}

// SearchOption は検索パラメータを変更する関数型。
type SearchOption func(*searchParams)

func WithK(k int) SearchOption                { return func(o *searchParams) { o.K = k } }
func WithEF(ef int) SearchOption              { return func(o *searchParams) { o.EF = ef } }
func WithMaxVisits(v int) SearchOption        { return func(o *searchParams) { o.MaxVisits = v } }
func WithGammaEnq(v float32) SearchOption     { return func(o *searchParams) { o.GammaEnq = v } }
func WithGammaTerm(v float32) SearchOption    { return func(o *searchParams) { o.GammaTerm = v } }
func WithKPrimeFactor(v float32) SearchOption { return func(o *searchParams) { o.KPrimeFactor = v } }
func WithRerankFactor(v int) SearchOption     { return func(o *searchParams) { o.RerankFactor = v } }
func WithRerankN(v int) SearchOption          { return func(o *searchParams) { o.RerankN = v } }
func WithRerankSQ8(v int) SearchOption        { return func(o *searchParams) { o.RerankSQ8 = v } }
func WithNClusterProbe(v int) SearchOption    { return func(o *searchParams) { o.NClusterProbe = v } }
func WithNProbe(v int) SearchOption           { return func(o *searchParams) { o.NProbe = v } }
func WithSeeds(v int) SearchOption            { return func(o *searchParams) { o.Seeds = v } }
func WithNClusterSeeds(v int) SearchOption    { return func(o *searchParams) { o.NClusterSeeds = v } }
func WithSeedsPerCluster(v int) SearchOption  { return func(o *searchParams) { o.SeedsPerCluster = v } }
func WithCapClusterMembers(v int) SearchOption { return func(o *searchParams) { o.CapClusterMembers = v } }
func WithPoolExtra(v int) SearchOption        { return func(o *searchParams) { o.PoolExtra = v } }
func WithTermEps(v float32) SearchOption      { return func(o *searchParams) { o.TermEps = v } }
func WithTermEpsFP16(v float32) SearchOption  { return func(o *searchParams) { o.TermEpsFP16 = v } }
func WithAdaptiveEFThreshold(v float32) SearchOption { return func(o *searchParams) { o.AdaptiveEFThreshold = v } }
func WithAdaptiveEFExtended(v int) SearchOption      { return func(o *searchParams) { o.AdaptiveEFExtended = v } }
func WithAngularExpandN(v int) SearchOption   { return func(o *searchParams) { o.AngularExpandN = v } }
func WithNThreads(v int) SearchOption         { return func(o *searchParams) { o.NThreads = v } }

// IndexOption はインデックス構築パラメータを変更する関数型。
type IndexOption func(*indexConfig)

type indexConfig struct {
	Dim, MaxEdges, KClusters, NEntryPoints, NClusterSeeds int
	Alpha                                                  float32
	Angular                                                bool
}

func defaultIndexConfig() indexConfig {
	return indexConfig{
		Dim: 128, Alpha: 1.2, MaxEdges: 64,
		KClusters: 256, NEntryPoints: 8, NClusterSeeds: 32,
	}
}

func WithDim(v int) IndexOption            { return func(o *indexConfig) { o.Dim = v } }
func WithAlpha(v float32) IndexOption      { return func(o *indexConfig) { o.Alpha = v } }
func WithMaxEdges(v int) IndexOption       { return func(o *indexConfig) { o.MaxEdges = v } }
func WithAngular(v bool) IndexOption       { return func(o *indexConfig) { o.Angular = v } }
func WithKClusters(v int) IndexOption      { return func(o *indexConfig) { o.KClusters = v } }
func WithNEntryPoints(v int) IndexOption   { return func(o *indexConfig) { o.NEntryPoints = v } }
func WithNClusterSeedsIdx(v int) IndexOption { return func(o *indexConfig) { o.NClusterSeeds = v } }

// BuildOption はビルドパラメータを変更する関数型。
type BuildOption func(*buildConfig)

type buildConfig struct{ NThreads, BatchSize int }

func WithBuildNThreads(v int) BuildOption { return func(o *buildConfig) { o.NThreads = v } }
func WithBatchSize(v int) BuildOption     { return func(o *buildConfig) { o.BatchSize = v } }

// Index は ArcFlare インデックスのハンドル。
type Index struct {
	ptr unsafe.Pointer
	dim int
}

func lastError() error {
	return fmt.Errorf("arcflare: %s", C.GoString(C.arcflare_last_error()))
}

// New は新しいインデックスを作成する。
func New(opts ...IndexOption) (*Index, error) {
	cfg := defaultIndexConfig()
	for _, o := range opts {
		o(&cfg)
	}
	angular := 0
	if cfg.Angular {
		angular = 1
	}
	ptr := C.arcflare_new(
		C.int(cfg.Dim), C.float(cfg.Alpha), C.int(cfg.MaxEdges),
		C.int(angular), C.int(cfg.KClusters),
		C.int(cfg.NEntryPoints), C.int(cfg.NClusterSeeds),
	)
	if ptr == nil {
		return nil, lastError()
	}
	idx := &Index{ptr: unsafe.Pointer(ptr), dim: cfg.Dim}
	runtime.SetFinalizer(idx, (*Index).Close)
	return idx, nil
}

// BuildFromData は tau 較正 + バッチ挿入を行う。buildMultiTier の前に呼ぶこと。
func (idx *Index) BuildFromData(data []float32, n int, opts ...BuildOption) error {
	cfg := buildConfig{}
	for _, o := range opts {
		o(&cfg)
	}
	rc := C.arcflare_build_from_data(
		(*C.ArcFlare_Index)(idx.ptr),
		(*C.float)(unsafe.Pointer(&data[0])),
		C.int(n), C.int(cfg.NThreads), C.int(cfg.BatchSize),
	)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// InsertBatch はインクリメンタルなバッチ挿入を行う (BuildFromData 後に使用)。
func (idx *Index) InsertBatch(data []float32, n int, opts ...BuildOption) error {
	cfg := buildConfig{}
	for _, o := range opts {
		o(&cfg)
	}
	rc := C.arcflare_insert_batch(
		(*C.ArcFlare_Index)(idx.ptr),
		(*C.float)(unsafe.Pointer(&data[0])),
		C.int(n), C.int(cfg.NThreads),
	)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// Insert は単一ベクトルを挿入し、割り当てられたノード ID を返す。
func (idx *Index) Insert(vec []float32) (uint32, error) {
	var id C.uint32_t
	rc := C.arcflare_insert(
		(*C.ArcFlare_Index)(idx.ptr),
		(*C.float)(unsafe.Pointer(&vec[0])),
		&id,
	)
	if rc != 0 {
		return 0, lastError()
	}
	return uint32(id), nil
}

// BuildMultiTier は多層 ADC インデックスを構築する。
func (idx *Index) BuildMultiTier(routingPQM ...int) error {
	m := 0
	if len(routingPQM) > 0 {
		m = routingPQM[0]
	}
	rc := C.arcflare_build_multi_tier((*C.ArcFlare_Index)(idx.ptr), C.int(m))
	if rc != 0 {
		return lastError()
	}
	return nil
}

// BuildSQ4SQ2Only は SQ4/SQ2 量子化のみを構築する。
func (idx *Index) BuildSQ4SQ2Only() error {
	rc := C.arcflare_build_sq4sq2_only((*C.ArcFlare_Index)(idx.ptr))
	if rc != 0 {
		return lastError()
	}
	return nil
}

// EncodeNewNode は新規ノードを多層コードにエンコードする。
func (idx *Index) EncodeNewNode(newID uint32) error {
	rc := C.arcflare_encode_new_node((*C.ArcFlare_Index)(idx.ptr), C.uint32_t(newID))
	if rc != 0 {
		return lastError()
	}
	return nil
}

// Save はインデックスを dir に保存する。
func (idx *Index) Save(dir string) error {
	cdir := C.CString(dir)
	defer C.free(unsafe.Pointer(cdir))
	if rc := C.arcflare_save((*C.ArcFlare_Index)(idx.ptr), cdir); rc != 0 {
		return lastError()
	}
	return nil
}

// Load は dir からインデックスをロードする。
func Load(dir string) (*Index, error) {
	cdir := C.CString(dir)
	defer C.free(unsafe.Pointer(cdir))
	var ptr *C.ArcFlare_Index
	if rc := C.arcflare_load(&ptr, cdir); rc != 0 {
		return nil, lastError()
	}
	if ptr == nil {
		return nil, fmt.Errorf("arcflare: load returned null pointer")
	}
	dim := int(C.arcflare_dim(ptr))
	idx := &Index{ptr: unsafe.Pointer(ptr), dim: dim}
	runtime.SetFinalizer(idx, (*Index).Close)
	return idx, nil
}

// Search は単一クエリを検索する。結果は k 件。
func (idx *Index) Search(query []float32, opts ...SearchOption) ([]SearchResult, error) {
	params := defaultSearchParams()
	for _, o := range opts {
		o(&params)
	}
	cparams := params.toCParams()
	k := params.K
	buf := make([]C.ArcFlare_SearchResult, k)
	rc := C.arcflare_search(
		(*C.ArcFlare_Index)(idx.ptr),
		(*C.float)(unsafe.Pointer(&query[0])),
		&cparams, &buf[0], C.int(k),
	)
	if rc != 0 {
		return nil, lastError()
	}
	out := make([]SearchResult, k)
	for i, r := range buf {
		out[i] = SearchResult{ID: uint32(r.id), Distance: float32(r.distance)}
	}
	return out, nil
}

// SearchBatch は nq クエリをバッチ検索する (1 回の cgo 呼び出し, OpenMP 並列)。
// WithNThreads(n) で OpenMP スレッド数を指定できる。
func (idx *Index) SearchBatch(queries []float32, nq int, opts ...SearchOption) ([]SearchResult, error) {
	params := defaultSearchParams()
	for _, o := range opts {
		o(&params)
	}
	cparams := params.toCParams()
	k := params.K
	buf := make([]C.ArcFlare_SearchResult, nq*k)
	rc := C.arcflare_search_batch(
		(*C.ArcFlare_Index)(idx.ptr),
		(*C.float)(unsafe.Pointer(&queries[0])),
		C.int(nq), &cparams, &buf[0], C.int(k), C.int(params.NThreads),
	)
	if rc != 0 {
		return nil, lastError()
	}
	out := make([]SearchResult, nq*k)
	for i, r := range buf {
		out[i] = SearchResult{ID: uint32(r.id), Distance: float32(r.distance)}
	}
	return out, nil
}

// Remove はノードをトゥームストーンとしてマークする。
func (idx *Index) Remove(id uint32) error {
	if rc := C.arcflare_remove((*C.ArcFlare_Index)(idx.ptr), C.uint32_t(id)); rc != 0 {
		return lastError()
	}
	return nil
}

// Rebuild はトゥームストーンを圧縮し、グラフを再コンパクト化する。
func (idx *Index) Rebuild() error {
	if rc := C.arcflare_rebuild((*C.ArcFlare_Index)(idx.ptr)); rc != 0 {
		return lastError()
	}
	return nil
}

// RebuildBruteForce はブルートフォースでグラフを再構築する。
func (idx *Index) RebuildBruteForce(kNeighbors, nThreads int, newAlpha float32, newMaxEdges, kCross, nCheck int) error {
	rc := C.arcflare_rebuild_brute_force(
		(*C.ArcFlare_Index)(idx.ptr),
		C.int(kNeighbors), C.int(nThreads), C.float(newAlpha),
		C.int(newMaxEdges), C.int(kCross), C.int(nCheck),
	)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// RebuildSelf は ADC self-search でグラフを再構築する。
func (idx *Index) RebuildSelf(kSearch int, gamma float32, nThreads int, newAlpha float32, newMaxEdges int) error {
	rc := C.arcflare_rebuild_self(
		(*C.ArcFlare_Index)(idx.ptr),
		C.int(kSearch), C.float(gamma), C.int(nThreads),
		C.float(newAlpha), C.int(newMaxEdges),
	)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// RebuildMultiTier は多層インデックスを再構築する。
func (idx *Index) RebuildMultiTier(kClusters, routingPQM, nThreads int) error {
	rc := C.arcflare_rebuild_multi_tier(
		(*C.ArcFlare_Index)(idx.ptr),
		C.int(kClusters), C.int(routingPQM), C.int(nThreads),
	)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// RebuildRoutingPQ は RoutingPQ コードブックを再訓練する。
func (idx *Index) RebuildRoutingPQ(routingPQM int) error {
	if rc := C.arcflare_rebuild_routing_pq((*C.ArcFlare_Index)(idx.ptr), C.int(routingPQM)); rc != 0 {
		return lastError()
	}
	return nil
}

// ReorderLocality はノード ID をキャッシュ局所性最適化のために再配置する。
// mode: "bfs" | "rcm" | "gorder"
func (idx *Index) ReorderLocality(mode string) error {
	cmode := C.CString(mode)
	defer C.free(unsafe.Pointer(cmode))
	if rc := C.arcflare_reorder_locality((*C.ArcFlare_Index)(idx.ptr), cmode); rc != 0 {
		return lastError()
	}
	return nil
}

// CompactTombstones はトゥームストーンノードを圧縮する (Rebuild の別名)。
func (idx *Index) CompactTombstones() error {
	if rc := C.arcflare_compact_tombstones((*C.ArcFlare_Index)(idx.ptr)); rc != 0 {
		return lastError()
	}
	return nil
}

// Size はインデックス内のベクトル数を返す。
func (idx *Index) Size() int {
	return int(C.arcflare_size((*C.ArcFlare_Index)(idx.ptr)))
}

// Close はインデックスを解放する。
func (idx *Index) Close() {
	if idx.ptr != nil {
		C.arcflare_free((*C.ArcFlare_Index)(idx.ptr))
		idx.ptr = nil
	}
}
```

- [ ] **Step 6: go build が通ることを確認する**

```bash
cd /home/kpango/go/src/github.com/vdaas/ArcFlare/sdks/go/arcflare
make build 2>&1 | tail -5
```

期待出力: エラーなし

- [ ] **Step 7: コミット**

```bash
git add sdks/go/
git commit -m "feat(sdk/go): add Go SDK with cgo and Functional Option pattern"
```

---

### Task 8: Go 統合テスト

**Files:**
- Create: `sdks/go/arcflare/arcflare_test.go`

**Interfaces:**
- Consumes: `arcflare.{Index, Load, New, With*}` 関数群

- [ ] **Step 1: テストを作成する**

`sdks/go/arcflare/arcflare_test.go`:
```go
package arcflare_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/vdaas/arcflare-go"
)

func makeData(n, dim int, seed int64) []float32 {
	rng := rand.New(rand.NewSource(seed))
	data := make([]float32, n*dim)
	for i := range data {
		data[i] = float32(rng.NormFloat64())
	}
	return data
}

func TestBuildSearchSaveLoad(t *testing.T) {
	const (
		dim = 32
		n   = 1000
		k   = 10
	)
	data := makeData(n, dim, 42)

	idx, err := arcflare.New(
		arcflare.WithDim(dim),
		arcflare.WithAlpha(1.2),
		arcflare.WithMaxEdges(32),
		arcflare.WithKClusters(64),
	)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer idx.Close()

	if err := idx.BuildFromData(data, n, arcflare.WithBuildNThreads(1)); err != nil {
		t.Fatalf("BuildFromData: %v", err)
	}
	if err := idx.BuildMultiTier(); err != nil {
		t.Fatalf("BuildMultiTier: %v", err)
	}
	if got := idx.Size(); got != n {
		t.Errorf("Size() = %d, want %d", got, n)
	}

	// query = data[0]: 最近傍は自分自身
	results, err := idx.Search(data[:dim], arcflare.WithK(k))
	if err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(results) != k {
		t.Errorf("len(results) = %d, want %d", len(results), k)
	}
	if results[0].ID != 0 {
		t.Errorf("top result ID = %d, want 0", results[0].ID)
	}
	if results[0].Distance > 1e-3 {
		t.Errorf("distance = %f, want < 1e-3", results[0].Distance)
	}

	// save / load
	dir := t.TempDir()
	if err := idx.Save(dir); err != nil {
		t.Fatalf("Save: %v", err)
	}

	idx2, err := arcflare.Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer idx2.Close()

	if idx2.Size() != n {
		t.Errorf("Size after load = %d, want %d", idx2.Size(), n)
	}
	results2, err := idx2.Search(data[:dim], arcflare.WithK(k))
	if err != nil {
		t.Fatalf("Search after Load: %v", err)
	}
	if results2[0].ID != results[0].ID {
		t.Errorf("ID mismatch after load: %d != %d", results2[0].ID, results[0].ID)
	}
}

func TestSearchBatch(t *testing.T) {
	const (
		dim = 32
		n   = 500
		nq  = 5
		k   = 10
	)
	data := makeData(n, dim, 1)

	idx, _ := arcflare.New(arcflare.WithDim(dim), arcflare.WithKClusters(64))
	defer idx.Close()
	idx.BuildFromData(data, n)
	idx.BuildMultiTier()

	// query = data[0..nq-1]: それぞれ自分自身が最近傍
	results, err := idx.SearchBatch(data[:nq*dim], nq,
		arcflare.WithK(k),
		arcflare.WithNThreads(1),
	)
	if err != nil {
		t.Fatalf("SearchBatch: %v", err)
	}
	if len(results) != nq*k {
		t.Errorf("len(results) = %d, want %d", len(results), nq*k)
	}
	for qi := 0; qi < nq; qi++ {
		if got := results[qi*k].ID; got != uint32(qi) {
			t.Errorf("query[%d] top ID = %d, want %d", qi, got, qi)
		}
	}
}

func TestRemoveAndCompact(t *testing.T) {
	const (dim = 32; n = 300)
	data := makeData(n, dim, 99)

	idx, _ := arcflare.New(arcflare.WithDim(dim), arcflare.WithKClusters(64))
	defer idx.Close()
	idx.BuildFromData(data, n)
	idx.BuildMultiTier()

	if err := idx.Remove(0); err != nil {
		t.Fatalf("Remove: %v", err)
	}
	if err := idx.CompactTombstones(); err != nil {
		t.Fatalf("CompactTombstones: %v", err)
	}
	if got := idx.Size(); got != n-1 {
		t.Errorf("Size after remove = %d, want %d", got, n-1)
	}
}

func TestSearchParams(t *testing.T) {
	// WithK/WithGammaEnq 等が正しくデフォルト値に上書きされることを確認
	const (dim = 32; n = 200; k = 5)
	data := makeData(n, dim, 7)
	idx, _ := arcflare.New(arcflare.WithDim(dim), arcflare.WithKClusters(64))
	defer idx.Close()
	idx.BuildFromData(data, n)
	idx.BuildMultiTier()

	results, err := idx.Search(data[:dim],
		arcflare.WithK(k),
		arcflare.WithGammaEnq(0.15),
		arcflare.WithGammaTerm(0.35),
	)
	if err != nil {
		t.Fatalf("Search with custom params: %v", err)
	}
	if len(results) != k {
		t.Errorf("len(results) = %d, want %d", len(results), k)
	}
	if math.IsInf(float64(results[0].Distance), 1) {
		t.Error("top distance is Inf; search may have failed silently")
	}
}
```

- [ ] **Step 2: テストを実行する**

```bash
cd /home/kpango/go/src/github.com/vdaas/ArcFlare/sdks/go/arcflare
make test 2>&1 | tail -20
```

期待出力:
```
--- PASS: TestBuildSearchSaveLoad
--- PASS: TestSearchBatch
--- PASS: TestRemoveAndCompact
--- PASS: TestSearchParams
PASS
```

- [ ] **Step 3: コミット**

```bash
git add sdks/go/arcflare/arcflare_test.go
git commit -m "test(sdk/go): add integration tests for Go SDK"
```
