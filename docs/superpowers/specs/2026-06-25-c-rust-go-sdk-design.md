# ArcFlare C / Rust / Go SDK 設計仕様書

<!-- doctest: skip-file historical design snapshot (2026-06-25, pseudo-API with Japanese comments); the shipped SDK API is exercised by the README blocks and the SDK test suites -->

Date: 2026-06-25

## 概要

ArcFlare の既存 Python SDK (nanobind) に加え、C・Rust・Go の 3 言語 SDK を追加する。
設計原則は「パフォーマンス劣化ゼロ」で、FFI オーバーヘッドを検索時間に対して 0.1% 以下に抑える。

## アーキテクチャ

```text
libarcflare (C++20, -O3 -march=native)  ← 既存コア
     │
     ▼
sdks/c/  arcflare_c.h / arcflare_c.cpp  ← C ABI 薄膜層 (唯一の変更点)
     │
     ├── sdks/rust/arcflare-sys/         ← bindgen 自動生成 unsafe FFI
     │         ▼
     │   sdks/rust/arcflare/             ← safe wrapper (Builder pattern)
     │
     └── sdks/go/arcflare/              ← cgo + Functional Option
```

### 選定理由

- Go の `cgo` は C のみ呼び出せるため C ABI 層は必須
- C ABI 層を共有することで C++ API 変更時の修正箇所が 1 つに集約される
- 静的リンクにより PLT 間接参照を排除し、インライン展開を最大化
- `search_batch` は 1 回の FFI 呼び出しで nq クエリを渡し OpenMP に並列化を委ねる

### パフォーマンス試算

| 操作 | C++コア | FFI オーバーヘッド | 影響率 |
|---|---|---|---|
| `search()` | ~100 µs | C: 0 ns / Rust: ~1 ns / Go(cgo): ~100 ns | < 0.1% |
| `search_batch(nq=1000)` | ~100 ms | Go cgo: 100 ns (1 回) | < 0.0001% |

## ディレクトリ構造

```text
sdks/
├── c/
│   ├── include/arcflare_c.h      ← C ABI ヘッダー (opaque pointer)
│   ├── src/arcflare_c.cpp        ← C++ → C ラッパー実装
│   └── CMakeLists.txt
├── rust/
│   ├── arcflare-sys/             ← unsafe FFI crate (bindgen 自動生成)
│   │   ├── Cargo.toml
│   │   ├── build.rs
│   │   └── src/lib.rs
│   └── arcflare/                 ← safe Rust crate (Builder pattern)
│       ├── Cargo.toml
│       └── src/lib.rs
└── go/
    └── arcflare/
        ├── arcflare.go           ← Functional Option wrapper
        ├── arcflare_cgo.go       ← cgo 宣言のみ
        ├── go.mod
        └── Makefile              ← cmake → libarcflare_c.a ビルド
```

## C ABI 設計 (`sdks/c/include/arcflare_c.h`)

### 設計方針

- opaque pointer `ArcFlare_Index*` で C++ クラスを完全隠蔽
- 返り値は `int`（0 = 成功、負 = エラーコード）
- `arcflare_last_error()` でスレッドローカルエラー文字列を取得
- `search` / `search_batch` は呼び出し元所有の `ArcFlare_SearchResult*` バッファへ書き込む（ゼロアロケーション）
- `ArcFlare_SearchParams` はデフォルト値を `arcflare_params_default()` で取得

### データ型

```c
typedef struct ArcFlare_Index ArcFlare_Index;

typedef struct {
    uint32_t id;
    float    distance;
} ArcFlare_SearchResult;

typedef struct {
    int   k;                      // 返すNN数 (default: 10)
    int   ef;                     // beam width; 0 = auto
    int   max_visits;             // 展開ノード上限; 0 = 無制限
    float gamma_enq;              // enqueue 閾値 (default: 0.2)
    float gamma_term;             // 終了閾値 (default: 0.4)
    float k_prime_factor;         // over-fetch 倍率; -1 = 無効
    int   rerank_factor;          // fp16 rerank 倍率; 0 = 無効
    int   rerank_n;               // rerank 候補数; 0 = rerank_factor から計算
    int   rerank_sq8;             // SQ8 rerank 候補数; 0 = 無効
    int   n_cluster_probe;        // probe クラスタ数 (default: 4)
    int   n_probe;                // 総 probe 数; 0 = n_cluster_probe を使用
    int   seeds;                  // 初期 seed 数; 0 = auto
    int   n_cluster_seeds;        // seed クラスタ数; 0 = auto
    int   seeds_per_cluster;      // クラスタあたり seed 数; 0 = auto
    int   cap_cluster_members;    // クラスタスキャン上限; 0 = 全件
    int   pool_extra;             // beam pool 追加容量
    float term_eps;               // float rerank 早期終了閾値; -1 = 無効
    float term_eps_fp16;          // fp16 rerank 早期終了閾値; -1 = 無効
    float adaptive_ef_threshold;  // adaptive ef 発動閾値; -1 = 無効
    int   adaptive_ef_extended;   // 拡張後の ef 値; 0 = 無効
    int   angular_expand_n;       // Angular beam 後展開数; 0 = auto
} ArcFlare_SearchParams;
```

### API 一覧

```c
// パラメータ
ArcFlare_SearchParams arcflare_params_default(void);

// ライフサイクル
ArcFlare_Index* arcflare_new(int dim, float alpha, int max_edges,
                              int angular, int k_clusters,
                              int n_entry_points, int n_cluster_seeds);
void            arcflare_free(ArcFlare_Index* idx);

// 構築
int arcflare_insert_batch(ArcFlare_Index* idx,
                           const float* data, int n, int n_threads);
int arcflare_build_multi_tier(ArcFlare_Index* idx, int routing_pq_m);
int arcflare_build_sq4sq2_only(ArcFlare_Index* idx);
int arcflare_encode_new_node(ArcFlare_Index* idx, uint32_t new_id);

// 永続化
int arcflare_save(ArcFlare_Index* idx, const char* dir);
int arcflare_load(ArcFlare_Index** out, const char* dir);

// 検索 (results_out は呼び出し元が k 要素分確保すること)
int arcflare_search(ArcFlare_Index* idx,
                     const float* query,
                     const ArcFlare_SearchParams* params,
                     ArcFlare_SearchResult* results_out,
                     int k);
int arcflare_search_batch(ArcFlare_Index* idx,
                           const float* queries, int nq,
                           const ArcFlare_SearchParams* params,
                           ArcFlare_SearchResult* results_out,  // nq*k 要素
                           int k, int n_threads);

// グラフ管理
int    arcflare_insert(ArcFlare_Index* idx, const float* vec, uint32_t* id_out);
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

// エラー
const char* arcflare_last_error(void);
```

## Rust SDK 設計

### `arcflare-sys` crate

`build.rs` が以下を自動実行:
1. `cmake` crate で `sdks/c` を `-O3 -march=native` でビルドし `libarcflare_c.a` を生成
2. `bindgen` で `arcflare_c.h` から `bindings.rs` を自動生成
3. `cargo:rustc-link-lib=static=arcflare_c` 等のリンク指示を出力

`cargo build` 1 コマンドで完結。手書き FFI コードなし。

### `arcflare` crate（safe wrapper）

**Builder pattern** で SearchParams を構築:

```rust
// インデックス構築
let idx = Index::builder()
    .dim(128)
    .alpha(1.2)
    .max_edges(64)
    .angular(false)
    .k_clusters(256)
    .build()?;

idx.insert_batch(&data, n_threads)?;
idx.build_multi_tier(0)?;
idx.save("./myindex")?;

// ロード
let idx = Index::load("./myindex")?;

// 単一検索
let results = idx.search(
    &query,
    SearchParams::builder().k(10).gamma_enq(0.2).ef(100).build(),
)?;

// バッチ検索 (1 回の FFI 呼び出し → OpenMP が並列化)
let results = idx.search_batch(
    &queries, nq, n_threads,
    SearchParams::builder().k(10).build(),
)?;

// ゼロアロケーション版 (呼び出し元がバッファを所有)
let mut buf = vec![SearchResult::default(); nq * k];
idx.search_batch_into(&queries, nq, n_threads, &params, &mut buf)?;
```

**安全性の保証:**
- `Index` は `Send + Sync` (C++ コアが内部ミューテックスを保持)
- `search_batch_into` で `&mut [SearchResult]` バッファを受け取るゼロアロケーション版を提供
- エラーは `arcflare::Error` (C エラーコード + スレッドローカルメッセージ) で返す

## Go SDK 設計

### Functional Option パターン

```go
// インデックス構築
idx, err := arcflare.New(
    arcflare.WithDim(128),
    arcflare.WithAlpha(1.2),
    arcflare.WithMaxEdges(64),
    arcflare.WithKClusters(256),
)

if err := idx.InsertBatch(data, arcflare.WithNThreads(8)); err != nil { ... }
if err := idx.BuildMultiTier(); err != nil { ... }
if err := idx.Save("./myindex"); err != nil { ... }

// ロード
idx, err = arcflare.Load("./myindex")

// 単一検索
results, err := idx.Search(query,
    arcflare.WithK(10),
    arcflare.WithGammaEnq(0.2),
    arcflare.WithEF(100),
)

// バッチ検索 (1 回の cgo 呼び出し → OpenMP が並列化)
results, err := idx.SearchBatch(queries, nq,
    arcflare.WithK(10),
    arcflare.WithNThreads(8),
    arcflare.WithGammaEnq(0.2),
)
```

### cgo 実装の要点

```go
// arcflare_cgo.go
/*
#cgo CFLAGS:  -I${SRCDIR}/../c/include
#cgo LDFLAGS: -L${SRCDIR}/lib -larcflare_c -lstdc++ -lm -fopenmp
#include "arcflare_c.h"
*/
import "C"
import "unsafe"

func (idx *Index) Search(query []float32, opts ...SearchOption) ([]SearchResult, error) {
    params := defaultParams()
    for _, o := range opts { o(&params) }
    results := make([]SearchResult, params.k)
    cparams := toCParams(params)
    rc := C.arcflare_search(
        idx.ptr,
        (*C.float)(unsafe.Pointer(&query[0])),   // ゼロコピー
        &cparams,
        (*C.ArcFlare_SearchResult)(unsafe.Pointer(&results[0])),
        C.int(params.k),
    )
    if rc != 0 { return nil, lastError() }
    return results, nil
}
```

**パフォーマンス上の注意点:**
- `query []float32` → `*C.float` は `unsafe.Pointer` 経由でゼロコピー
- `SearchBatch` は nq クエリを **1 回の cgo 呼び出し** で C++ に渡す (goroutine で分割しない)
- `SearchResult` は `C.ArcFlare_SearchResult` と同一メモリレイアウト（`uint32 + float32`）

## ビルドシステム

### C レイヤー (`sdks/c/CMakeLists.txt`)

- `libarcflare_c.a` は `arcflare_c.cpp` + `src/Index.cpp` を `-O3 -DNDEBUG -march=native` でビルド
- 親 `CMakeLists.txt` の全フィーチャーフラグ（`AF_BATCH_ROUTING`, `AF_DIST_LUT` 等）を継承
- OpenMP が利用可能な場合は自動リンク

### Rust (`build.rs`)

```bash
cargo build --release
  → cmake でlibarcflare_c.a をビルド
  → bindgen でbindings.rs を生成
  → rustc がstaticリンク
```

### Go (`Makefile`)

```makefile
lib/libarcflare_c.a:
    cmake -S ../../c -B _build -DCMAKE_BUILD_TYPE=Release
    cmake --build _build -j$(nproc)
    cp _build/libarcflare_c.a lib/

build: lib/libarcflare_c.a
    go build ./...
```

## コンパイルフラグ統一方針

全 SDK で以下を統一適用:
- `-O3 -DNDEBUG -march=native` (最大最適化)
- `-fopenmp` (OpenMP 並列化)
- `AF_BATCH_ROUTING=ON`, `AF_DIST_LUT=ON` (主要パフォーマンスパス)
- `AF_FP16_BEAM=ON` (fp16 beam モード)

## 未対応事項

- Windows サポート（MSVC / clang-cl）: 現時点では Linux/macOS のみ
- `wasm32` / `no_std` Rust ターゲット: SIMD 依存のため対象外
- Go モジュールの外部公開パス（`github.com/vdaas/arcflare-go` 等）: リポジトリ方針に従う
