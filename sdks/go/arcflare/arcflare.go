package arcflare

/*
#cgo CFLAGS:  -I${SRCDIR}/../../c/include
#cgo LDFLAGS: -L${SRCDIR}/lib -larcflare_c -lstdc++ -lm -lomp
// NOTE: -lomp requires LLVM libomp (Arch Linux, Clang builds).
// For GCC builds use -lgomp. Override via CGO_LDFLAGS environment variable.
#include "arcflare_c.h"
#include <stdlib.h>
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"
)

// ErrClosed は Close 後に操作が呼ばれた場合に返される。
var ErrClosed = errors.New("arcflare: index is closed")

// SearchResult は検索結果の1件。
type SearchResult struct {
	ID       uint32
	Distance float32
}

// searchParams は C の ArcFlare_SearchParams に対応する内部型。
type searchParams struct {
	K                 int
	EF                int
	MaxVisits         int
	RerankFactor      int
	RerankN           int
	NClusterProbe     int
	NProbe            int
	Seeds             int
	NClusterSeeds     int
	TermEps           float32
	CapClusterMembers int
	NThreads          int
}

func defaultSearchParams() searchParams {
	return searchParams{
		K:             10,
		NClusterProbe: 4,
		TermEps:       -1.0,
	}
}

func (p *searchParams) toCParams() C.ArcFlare_SearchParams {
	return C.ArcFlare_SearchParams{
		k:                   C.int(p.K),
		ef:                  C.int(p.EF),
		max_visits:          C.int(p.MaxVisits),
		rerank_factor:       C.int(p.RerankFactor),
		rerank_n:            C.int(p.RerankN),
		n_cluster_probe:     C.int(p.NClusterProbe),
		n_probe:             C.int(p.NProbe),
		seeds:               C.int(p.Seeds),
		n_cluster_seeds:     C.int(p.NClusterSeeds),
		term_eps:            C.float(p.TermEps),
		cap_cluster_members: C.int(p.CapClusterMembers),
		scan_reorder:        -1, // disabled; matches arcflare_params_default()'s canonical
		// default. Go SDK doesn't expose scan_tier yet -- keep this explicit rather than
		// relying on Go's implicit zero-value for unlisted keyed-literal fields.
	}
}

// SearchOption は検索パラメータを変更する関数型。
type SearchOption func(*searchParams)

func WithK(k int) SearchOption             { return func(o *searchParams) { o.K = k } }
func WithEF(ef int) SearchOption           { return func(o *searchParams) { o.EF = ef } }
func WithMaxVisits(v int) SearchOption     { return func(o *searchParams) { o.MaxVisits = v } }
func WithRerankFactor(v int) SearchOption  { return func(o *searchParams) { o.RerankFactor = v } }
func WithRerankN(v int) SearchOption       { return func(o *searchParams) { o.RerankN = v } }
func WithNClusterProbe(v int) SearchOption { return func(o *searchParams) { o.NClusterProbe = v } }
func WithNProbe(v int) SearchOption        { return func(o *searchParams) { o.NProbe = v } }
func WithSeeds(v int) SearchOption         { return func(o *searchParams) { o.Seeds = v } }
func WithNClusterSeeds(v int) SearchOption { return func(o *searchParams) { o.NClusterSeeds = v } }
func WithTermEps(v float32) SearchOption   { return func(o *searchParams) { o.TermEps = v } }
func WithCapClusterMembers(v int) SearchOption {
	return func(o *searchParams) { o.CapClusterMembers = v }
}
func WithNThreads(v int) SearchOption { return func(o *searchParams) { o.NThreads = v } }

// IndexOption はインデックス構築パラメータを変更する関数型。
type IndexOption func(*indexConfig)

type indexConfig struct {
	Dim           int
	MaxEdges      int
	KClusters     int
	NEntryPoints  int
	NClusterSeeds int
	Alpha         float32
	Angular       bool
}

func defaultIndexConfig() indexConfig {
	return indexConfig{
		Dim:           128,
		Alpha:         1.2,
		MaxEdges:      64,
		KClusters:     256,
		NEntryPoints:  8,
		NClusterSeeds: 32,
	}
}

func WithDim(v int) IndexOption              { return func(o *indexConfig) { o.Dim = v } }
func WithAlpha(v float32) IndexOption        { return func(o *indexConfig) { o.Alpha = v } }
func WithMaxEdges(v int) IndexOption         { return func(o *indexConfig) { o.MaxEdges = v } }
func WithAngular(v bool) IndexOption         { return func(o *indexConfig) { o.Angular = v } }
func WithKClusters(v int) IndexOption        { return func(o *indexConfig) { o.KClusters = v } }
func WithNEntryPoints(v int) IndexOption     { return func(o *indexConfig) { o.NEntryPoints = v } }
func WithNClusterSeedsIdx(v int) IndexOption { return func(o *indexConfig) { o.NClusterSeeds = v } }

// BuildOption はビルドパラメータを変更する関数型。
type BuildOption func(*buildConfig)

type buildConfig struct {
	NThreads  int
	BatchSize int
}

func WithBuildNThreads(v int) BuildOption { return func(o *buildConfig) { o.NThreads = v } }
func WithBatchSize(v int) BuildOption     { return func(o *buildConfig) { o.BatchSize = v } }

// Index は ArcFlare インデックスのハンドル。
type Index struct {
	ptr  unsafe.Pointer
	dim  int
	once sync.Once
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
	if cfg.Dim <= 0 || cfg.Dim > math.MaxInt32 {
		return nil, fmt.Errorf("arcflare: dim must be in (0, %d], got %d", math.MaxInt32, cfg.Dim)
	}
	angular := C.int(0)
	if cfg.Angular {
		angular = C.int(1)
	}
	ptr := C.arcflare_new(
		C.int(cfg.Dim), C.float(cfg.Alpha), C.int(cfg.MaxEdges),
		angular, C.int(cfg.KClusters),
		C.int(cfg.NEntryPoints), C.int(cfg.NClusterSeeds),
	)
	if ptr == nil {
		return nil, lastError()
	}
	idx := &Index{ptr: unsafe.Pointer(ptr), dim: cfg.Dim}
	runtime.SetFinalizer(idx, (*Index).Close)
	return idx, nil
}

// BuildFromData は tau 較正 + バッチ挿入を行う。BuildMultiTier の前に呼ぶこと。
func (idx *Index) BuildFromData(data []float32, n int, opts ...BuildOption) error {
	if idx.ptr == nil {
		return ErrClosed
	}
	if len(data) == 0 || n <= 0 {
		return nil
	}
	if n > math.MaxInt32 || idx.dim <= 0 || n > math.MaxInt/idx.dim || len(data) < n*idx.dim {
		return fmt.Errorf("arcflare: invalid data length %d for n=%d dim=%d", len(data), n, idx.dim)
	}
	cfg := buildConfig{}
	for _, o := range opts {
		o(&cfg)
	}
	if cfg.NThreads < 0 || cfg.NThreads > math.MaxInt32 || cfg.BatchSize < 0 || cfg.BatchSize > math.MaxInt32 {
		return fmt.Errorf("arcflare: build config out of int32 range")
	}
	rc := C.arcflare_build_from_data(
		(*C.ArcFlare_Index)(idx.ptr),
		(*C.float)(unsafe.Pointer(&data[0])),
		C.int(n), C.int(cfg.NThreads), C.int(cfg.BatchSize),
	)
	runtime.KeepAlive(idx)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// InsertBatch はインクリメンタルなバッチ挿入を行う (BuildFromData 後に使用)。
func (idx *Index) InsertBatch(data []float32, n int, opts ...BuildOption) error {
	if idx.ptr == nil {
		return ErrClosed
	}
	if len(data) == 0 || n <= 0 {
		return nil
	}
	if n > math.MaxInt32 || idx.dim <= 0 || n > math.MaxInt/idx.dim || len(data) < n*idx.dim {
		return fmt.Errorf("arcflare: invalid data length %d for n=%d dim=%d", len(data), n, idx.dim)
	}
	cfg := buildConfig{}
	for _, o := range opts {
		o(&cfg)
	}
	if cfg.NThreads < 0 || cfg.NThreads > math.MaxInt32 {
		return fmt.Errorf("arcflare: n_threads out of int32 range")
	}
	rc := C.arcflare_insert_batch(
		(*C.ArcFlare_Index)(idx.ptr),
		(*C.float)(unsafe.Pointer(&data[0])),
		C.int(n), C.int(cfg.NThreads),
	)
	runtime.KeepAlive(idx)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// Insert は単一ベクトルを挿入し、割り当てられたノード ID を返す。
func (idx *Index) Insert(vec []float32) (uint32, error) {
	if idx.ptr == nil {
		return 0, ErrClosed
	}
	if len(vec) == 0 {
		return 0, fmt.Errorf("arcflare: empty vector")
	}
	if len(vec) != idx.dim {
		return 0, fmt.Errorf("arcflare: vector length %d != dim %d", len(vec), idx.dim)
	}
	var id C.uint32_t
	rc := C.arcflare_insert(
		(*C.ArcFlare_Index)(idx.ptr),
		(*C.float)(unsafe.Pointer(&vec[0])),
		&id,
	)
	runtime.KeepAlive(idx)
	if rc != 0 {
		return 0, lastError()
	}
	return uint32(id), nil
}

// BuildMultiTier は多層 ADC インデックスを構築する。
// routingPQM=0 は自動選択。
func (idx *Index) BuildMultiTier(routingPQM int) error {
	if idx.ptr == nil {
		return ErrClosed
	}
	rc := C.arcflare_build_multi_tier((*C.ArcFlare_Index)(idx.ptr), C.int(routingPQM))
	runtime.KeepAlive(idx)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// EncodeNewNode は新規ノードを多層コードにエンコードする。
func (idx *Index) EncodeNewNode(newID uint32) error {
	if idx.ptr == nil {
		return ErrClosed
	}
	rc := C.arcflare_encode_new_node((*C.ArcFlare_Index)(idx.ptr), C.uint32_t(newID))
	runtime.KeepAlive(idx)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// Save はインデックスを dir に保存する。
func (idx *Index) Save(dir string) error {
	if idx.ptr == nil {
		return ErrClosed
	}
	cdir := C.CString(dir)
	defer C.free(unsafe.Pointer(cdir))
	rc := C.arcflare_save((*C.ArcFlare_Index)(idx.ptr), cdir)
	runtime.KeepAlive(idx)
	if rc != 0 {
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

// Search は単一クエリを検索する。
func (idx *Index) Search(query []float32, opts ...SearchOption) ([]SearchResult, error) {
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if len(query) != idx.dim {
		return nil, fmt.Errorf("arcflare: query length %d != dim %d", len(query), idx.dim)
	}
	params := defaultSearchParams()
	for _, o := range opts {
		o(&params)
	}
	if params.K <= 0 || params.K > math.MaxInt32 {
		return nil, fmt.Errorf("arcflare: k must be in [1, MaxInt32], got %d", params.K)
	}
	cparams := params.toCParams()
	k := params.K
	buf := make([]C.ArcFlare_SearchResult, k)
	rc := C.arcflare_search(
		(*C.ArcFlare_Index)(idx.ptr),
		(*C.float)(unsafe.Pointer(&query[0])),
		&cparams, &buf[0], C.int(k),
	)
	runtime.KeepAlive(idx)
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
// queries は nq * dim の連続した float32 スライス。
// 返り値は nq*k 件の結果 (query i の結果は [i*k : (i+1)*k])。
func (idx *Index) SearchBatch(queries []float32, nq int, opts ...SearchOption) ([]SearchResult, error) {
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if nq < 0 || nq > math.MaxInt32 {
		return nil, fmt.Errorf("arcflare: nq must be in [0, MaxInt32], got %d", nq)
	}
	if len(queries) == 0 || nq == 0 {
		return nil, nil
	}
	if idx.dim <= 0 || nq > math.MaxInt/idx.dim || len(queries) != nq*idx.dim {
		return nil, fmt.Errorf("arcflare: invalid queries length %d for nq=%d dim=%d", len(queries), nq, idx.dim)
	}
	params := defaultSearchParams()
	for _, o := range opts {
		o(&params)
	}
	if params.K <= 0 || params.K > math.MaxInt32 {
		return nil, fmt.Errorf("arcflare: k must be in [1, MaxInt32], got %d", params.K)
	}
	if params.NThreads < 0 || params.NThreads > math.MaxInt32 {
		return nil, fmt.Errorf("arcflare: n_threads out of int32 range")
	}
	cparams := params.toCParams()
	k := params.K
	if nq > math.MaxInt/k {
		return nil, fmt.Errorf("arcflare: nq*k overflow")
	}
	buf := make([]C.ArcFlare_SearchResult, nq*k)
	rc := C.arcflare_search_batch(
		(*C.ArcFlare_Index)(idx.ptr),
		(*C.float)(unsafe.Pointer(&queries[0])),
		C.int(nq), &cparams, &buf[0], C.int(k), C.int(params.NThreads),
	)
	runtime.KeepAlive(idx)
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
	if idx.ptr == nil {
		return ErrClosed
	}
	rc := C.arcflare_remove((*C.ArcFlare_Index)(idx.ptr), C.uint32_t(id))
	runtime.KeepAlive(idx)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// Rebuild はトゥームストーンを圧縮し、グラフを再コンパクト化する。
func (idx *Index) Rebuild() error {
	if idx.ptr == nil {
		return ErrClosed
	}
	rc := C.arcflare_rebuild((*C.ArcFlare_Index)(idx.ptr))
	runtime.KeepAlive(idx)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// RebuildBruteForce はブルートフォースでグラフを再構築する。
func (idx *Index) RebuildBruteForce(kNeighbors, nThreads int, newAlpha float32, newMaxEdges, kCross, nCheck int) error {
	if idx.ptr == nil {
		return ErrClosed
	}
	rc := C.arcflare_rebuild_brute_force(
		(*C.ArcFlare_Index)(idx.ptr),
		C.int(kNeighbors), C.int(nThreads), C.float(newAlpha),
		C.int(newMaxEdges), C.int(kCross), C.int(nCheck),
	)
	runtime.KeepAlive(idx)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// RebuildSelf は ADC self-search でグラフを再構築する。
func (idx *Index) RebuildSelf(kSearch int, gamma float32, nThreads int, newAlpha float32, newMaxEdges int) error {
	if idx.ptr == nil {
		return ErrClosed
	}
	rc := C.arcflare_rebuild_self(
		(*C.ArcFlare_Index)(idx.ptr),
		C.int(kSearch), C.float(gamma), C.int(nThreads),
		C.float(newAlpha), C.int(newMaxEdges),
	)
	runtime.KeepAlive(idx)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// RebuildMultiTier は多層インデックスを再構築する。
func (idx *Index) RebuildMultiTier(kClusters, routingPQM, nThreads int) error {
	if idx.ptr == nil {
		return ErrClosed
	}
	rc := C.arcflare_rebuild_multi_tier(
		(*C.ArcFlare_Index)(idx.ptr),
		C.int(kClusters), C.int(routingPQM), C.int(nThreads),
	)
	runtime.KeepAlive(idx)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// RebuildRoutingPQ は RoutingPQ コードブックを再訓練する。
func (idx *Index) RebuildRoutingPQ(routingPQM int) error {
	if idx.ptr == nil {
		return ErrClosed
	}
	rc := C.arcflare_rebuild_routing_pq((*C.ArcFlare_Index)(idx.ptr), C.int(routingPQM))
	runtime.KeepAlive(idx)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// ReorderLocality はノード ID をキャッシュ局所性最適化のために再配置する。
// mode: "bfs" | "rcm" | "gorder"
func (idx *Index) ReorderLocality(mode string) error {
	if idx.ptr == nil {
		return ErrClosed
	}
	cmode := C.CString(mode)
	defer C.free(unsafe.Pointer(cmode))
	rc := C.arcflare_reorder_locality((*C.ArcFlare_Index)(idx.ptr), cmode)
	runtime.KeepAlive(idx)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// CompactTombstones はトゥームストーンノードを圧縮する。
func (idx *Index) CompactTombstones() error {
	if idx.ptr == nil {
		return ErrClosed
	}
	rc := C.arcflare_compact_tombstones((*C.ArcFlare_Index)(idx.ptr))
	runtime.KeepAlive(idx)
	if rc != 0 {
		return lastError()
	}
	return nil
}

// Size はインデックス内のベクトル数を返す。
func (idx *Index) Size() int {
	if idx.ptr == nil {
		return 0
	}
	sz := int(C.arcflare_size((*C.ArcFlare_Index)(idx.ptr)))
	runtime.KeepAlive(idx)
	return sz
}

// Dim はインデックスの次元数を返す。
func (idx *Index) Dim() int {
	return idx.dim
}

// Close はインデックスを解放する。SetFinalizer でも呼ばれる。
// Close を呼び出した後は、他のメソッドを呼び出さないこと。
// Close と他のメソッドの並走は undefined behavior となる。
func (idx *Index) Close() {
	idx.once.Do(func() {
		C.arcflare_free((*C.ArcFlare_Index)(idx.ptr))
		idx.ptr = nil
	})
}
