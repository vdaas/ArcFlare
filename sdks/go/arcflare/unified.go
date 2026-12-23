package arcflare

/*
#include "arcflare_c.h"
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"math"
	"runtime"
	"unsafe"
)

// Metric selects the distance metric used for index construction and search.
type Metric int32

const (
	MetricL2           Metric = C.ARCFLARE_METRIC_L2
	MetricCosine       Metric = C.ARCFLARE_METRIC_COSINE
	MetricInnerProduct Metric = C.ARCFLARE_METRIC_INNER_PRODUCT
	MetricHamming      Metric = C.ARCFLARE_METRIC_HAMMING
)

// Quantization selects the navigation quantizer.
type Quantization int32

const (
	// QuantAuto selects SQ4U for dense metrics (PerDimSQ8 for IP when dim<=256) and packed binary for Hamming.
	QuantAuto Quantization = C.ARCFLARE_QUANT_AUTO
	// QuantSQ4U selects 4-bit symmetric scalar quantization + fast-scan (peak QPS default).
	QuantSQ4U Quantization = C.ARCFLARE_QUANT_SQ4U
	// QuantPerDimSQ8 selects per-dimension 8-bit quantization (strong on OOD / high-dim IP).
	QuantPerDimSQ8 Quantization = C.ARCFLARE_QUANT_PERDIM_SQ8
	// QuantFP16 selects uncompressed FP16 beam traversal.
	QuantFP16 Quantization = C.ARCFLARE_QUANT_FP16
	// QuantRaBitQ1 selects opt-in 1-bit inline RaBitQ (~4x lower quantizer RAM).
	QuantRaBitQ1 Quantization = C.ARCFLARE_QUANT_RABITQ1
	// QuantRaBitQ4 selects opt-in ExRaBitQ (1+3 bit) full-dim quantization (high-intrinsic-D / max recall).
	QuantRaBitQ4 Quantization = C.ARCFLARE_QUANT_RABITQ4
	// QuantUint7 selects opt-in 7-bit unsigned affine quantization (L2 / Cosine).
	QuantUint7 Quantization = C.ARCFLARE_QUANT_UINT7
)

// ReorderMode selects the locality reordering algorithm applied after graph construction.
type ReorderMode int32

const (
	ReorderAuto   ReorderMode = C.ARCFLARE_REORDER_AUTO
	ReorderNone   ReorderMode = C.ARCFLARE_REORDER_NONE
	ReorderBFS    ReorderMode = C.ARCFLARE_REORDER_BFS
	ReorderRCM    ReorderMode = C.ARCFLARE_REORDER_RCM
	ReorderGorder ReorderMode = C.ARCFLARE_REORDER_GORDER
)

// AdvancedConfig holds rarely tuned build-time parameters.
type AdvancedConfig struct {
	Alpha          float32
	M0             int
	UpperM         int
	KeepPruned     bool
	PCADim         int
	Reorder        bool
	ReorderMode    ReorderMode
	Seed           uint64
	NThreads       int
	BatchSize      int
	KClusters      int
	NEntryPoints   int
	NClusterSeeds  int
	OODKUse        int
	OODMaxExtraDeg int
	OODMaxTotalDeg int
}

// DefaultAdvancedConfig returns recommended defaults for AdvancedConfig.
func DefaultAdvancedConfig() AdvancedConfig {
	return AdvancedConfig{
		Alpha:         1.0,
		M0:            0,
		UpperM:        16,
		KeepPruned:    false,
		PCADim:        -1,
		Reorder:       true,
		ReorderMode:   ReorderAuto,
		Seed:          42,
		NThreads:      0,
		BatchSize:     50000,
		KClusters:     32,
		NEntryPoints:  8,
		NClusterSeeds: 32,
	}
}

// Config holds primary index construction settings.
// For MetricHamming, Dimension is the number of bits (must be divisible by 8).
type Config struct {
	Dimension      int
	Metric         Metric
	M              int
	EfConstruction int
	Quantization   Quantization
	Advanced       AdvancedConfig
}

// DefaultConfig returns a Config with optimal out-of-the-box defaults.
func DefaultConfig(dimension int, metric Metric) Config {
	return Config{
		Dimension:      dimension,
		Metric:         metric,
		M:              24,
		EfConstruction: 200,
		Quantization:   QuantAuto,
		Advanced:       DefaultAdvancedConfig(),
	}
}

// AdvancedSearchConfig holds rarely tuned per-query parameters.
type AdvancedSearchConfig struct {
	RerankN            int
	TermEps            float32
	HNSWSeed           bool
	PF2Hop             bool
	NProbe             int
	MaxVisits          int
	RerankFactor       int
	NClusterProbe      int
	NClusterSeeds      int
	CapClusterMembers  int
	AdaptiveProbeRatio float32
	PresortSeedMult    int
	ScanReorder        int
}

// DefaultAdvancedSearchConfig returns recommended defaults for AdvancedSearchConfig.
func DefaultAdvancedSearchConfig() AdvancedSearchConfig {
	return AdvancedSearchConfig{
		TermEps:     -1.0,
		HNSWSeed:    true,
		PF2Hop:      true,
		NProbe:      1,
		ScanReorder: -1,
	}
}

// SearchConfig holds primary per-query parameters.
type SearchConfig struct {
	K        int
	EF       int
	NThreads int
	Advanced AdvancedSearchConfig
}

// DefaultSearchConfig returns a SearchConfig for top-k search.
func DefaultSearchConfig(k, ef int) SearchConfig {
	return SearchConfig{
		K:        k,
		EF:       ef,
		Advanced: DefaultAdvancedSearchConfig(),
	}
}

func boolToCInt(b bool) C.int {
	if b {
		return 1
	}
	return 0
}

func (c Config) toC() C.ArcFlare_Config {
	var cc C.ArcFlare_Config
	cc.dimension = C.int(c.Dimension)
	cc.metric = C.ArcFlare_Metric(c.Metric)
	cc.m = C.int(c.M)
	cc.ef_construction = C.int(c.EfConstruction)
	cc.quantization = C.ArcFlare_Quantization(c.Quantization)
	cc.advanced.alpha = C.float(c.Advanced.Alpha)
	cc.advanced.m0 = C.int(c.Advanced.M0)
	cc.advanced.upper_m = C.int(c.Advanced.UpperM)
	cc.advanced.keep_pruned = boolToCInt(c.Advanced.KeepPruned)
	cc.advanced.pca_dim = C.int(c.Advanced.PCADim)
	cc.advanced.reorder = boolToCInt(c.Advanced.Reorder)
	cc.advanced.reorder_mode = C.ArcFlare_ReorderMode(c.Advanced.ReorderMode)
	cc.advanced.seed = C.uint64_t(c.Advanced.Seed)
	cc.advanced.n_threads = C.int(c.Advanced.NThreads)
	cc.advanced.batch_size = C.int(c.Advanced.BatchSize)
	cc.advanced.k_clusters = C.int(c.Advanced.KClusters)
	cc.advanced.n_entry_points = C.int(c.Advanced.NEntryPoints)
	cc.advanced.n_cluster_seeds = C.int(c.Advanced.NClusterSeeds)
	cc.advanced.ood_k_use = C.int(c.Advanced.OODKUse)
	cc.advanced.ood_max_extra_deg = C.int(c.Advanced.OODMaxExtraDeg)
	cc.advanced.ood_max_total_deg = C.int(c.Advanced.OODMaxTotalDeg)
	return cc
}

func (s SearchConfig) toC() C.ArcFlare_SearchConfig {
	var cs C.ArcFlare_SearchConfig
	cs.k = C.int(s.K)
	cs.ef = C.int(s.EF)
	cs.n_threads = C.int(s.NThreads)
	cs.advanced.rerank_n = C.int(s.Advanced.RerankN)
	cs.advanced.term_eps = C.float(s.Advanced.TermEps)
	cs.advanced.hnsw_seed = boolToCInt(s.Advanced.HNSWSeed)
	cs.advanced.pf2hop = boolToCInt(s.Advanced.PF2Hop)
	cs.advanced.n_probe = C.int(s.Advanced.NProbe)
	cs.advanced.max_visits = C.int(s.Advanced.MaxVisits)
	cs.advanced.rerank_factor = C.int(s.Advanced.RerankFactor)
	cs.advanced.n_cluster_probe = C.int(s.Advanced.NClusterProbe)
	cs.advanced.n_cluster_seeds = C.int(s.Advanced.NClusterSeeds)
	cs.advanced.cap_cluster_members = C.int(s.Advanced.CapClusterMembers)
	cs.advanced.adaptive_probe_ratio = C.float(s.Advanced.AdaptiveProbeRatio)
	cs.advanced.presort_seed_mult = C.int(s.Advanced.PresortSeedMult)
	cs.advanced.scan_reorder = C.int(s.Advanced.ScanReorder)
	return cs
}

// New creates a unified Index from Config.
func New(cfg Config) (*Index, error) {
	if cfg.Dimension <= 0 || cfg.Dimension > math.MaxInt32 {
		return nil, fmt.Errorf("%w: invalid dimension %d", ErrInvalidArg, cfg.Dimension)
	}
	cc := cfg.toC()
	ptr := C.arcflare_create(&cc)
	if ptr == nil {
		return nil, lastError()
	}
	idx := &Index{ptr: unsafe.Pointer(ptr), dim: cfg.Dimension, metric: cfg.Metric}
	runtime.SetFinalizer(idx, func(i *Index) { _ = i.Close() })
	return idx, nil
}

// Load loads a unified Index previously saved by Save.
func Load(dir string) (*Index, error) {
	cdir := C.CString(dir)
	defer C.free(unsafe.Pointer(cdir))
	var ptr *C.ArcFlare_Index
	if C.arcflare_load(&ptr, cdir) != 0 {
		return nil, lastError()
	}
	idx := &Index{ptr: unsafe.Pointer(ptr), dim: int(C.arcflare_dim(ptr)), metric: Metric(C.arcflare_metric(ptr))}
	runtime.SetFinalizer(idx, func(i *Index) { _ = i.Close() })
	return idx, nil
}

// Build builds a dense index from row-major float32 vectors [n * dim].
func (idx *Index) Build(data []float32) error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	if len(data) == 0 {
		return nil
	}
	if len(data)%idx.dim != 0 {
		return fmt.Errorf("arcflare: data length %d is not a multiple of dim %d", len(data), idx.dim)
	}
	n := len(data) / idx.dim
	if C.arcflare_build_f32((*C.ArcFlare_Index)(idx.ptr), (*C.float)(unsafe.Pointer(&data[0])), C.size_t(n)) != 0 {
		return lastError()
	}
	return nil
}

// BuildUint8 builds a dense index from row-major uint8 vectors [n * dim].
func (idx *Index) BuildUint8(data []uint8) error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	if idx.metric == MetricHamming {
		return fmt.Errorf("%w: use BuildBinary for MetricHamming", ErrInvalidArg)
	}
	if len(data) == 0 {
		return nil
	}
	if len(data)%idx.dim != 0 {
		return fmt.Errorf("arcflare: data length %d is not a multiple of dim %d", len(data), idx.dim)
	}
	n := len(data) / idx.dim
	if C.arcflare_build_u8((*C.ArcFlare_Index)(idx.ptr), (*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(n)) != 0 {
		return lastError()
	}
	return nil
}

// BuildBinary builds a Hamming index from packed binary bytes [n * (dim/8)].
func (idx *Index) BuildBinary(data []byte) error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	if len(data) == 0 {
		return nil
	}
	rowBytes := idx.dim / 8
	if rowBytes <= 0 || len(data)%rowBytes != 0 {
		return fmt.Errorf("arcflare: binary data length %d is not a multiple of %d bytes", len(data), rowBytes)
	}
	n := len(data) / rowBytes
	if C.arcflare_build_binary((*C.ArcFlare_Index)(idx.ptr), (*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(n)) != 0 {
		return lastError()
	}
	return nil
}

// BuildOOD builds an OOD-adapted dense index using learn queries and neighbor IDs.
func (idx *Index) BuildOOD(data []float32, learn []float32, learnNbrs []int32, kNbrs int) error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	if len(data) == 0 || len(data)%idx.dim != 0 {
		return fmt.Errorf("arcflare: invalid data length %d for dim %d", len(data), idx.dim)
	}
	n := len(data) / idx.dim
	nLearn := 0
	var learnPtr *C.float
	var nbrsPtr *C.int32_t
	if len(learn) > 0 && len(learnNbrs) > 0 && kNbrs > 0 {
		if len(learn)%idx.dim != 0 {
			return fmt.Errorf("arcflare: invalid learn length %d for dim %d", len(learn), idx.dim)
		}
		nLearn = len(learn) / idx.dim
		if len(learnNbrs) < nLearn*kNbrs {
			return fmt.Errorf("arcflare: learnNbrs length %d < %d", len(learnNbrs), nLearn*kNbrs)
		}
		learnPtr = (*C.float)(unsafe.Pointer(&learn[0]))
		nbrsPtr = (*C.int32_t)(unsafe.Pointer(&learnNbrs[0]))
	}
	if C.arcflare_build_ood_f32((*C.ArcFlare_Index)(idx.ptr), (*C.float)(unsafe.Pointer(&data[0])), C.size_t(n), learnPtr, C.size_t(nLearn), nbrsPtr, C.int(kNbrs)) != 0 {
		return lastError()
	}
	return nil
}

// BuildOODUint8 builds an OOD-adapted dense index from row-major uint8 vectors [n * dim].
func (idx *Index) BuildOODUint8(data []uint8, learn []float32, learnNbrs []int32, kNbrs int) error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	if len(data) == 0 || len(data)%idx.dim != 0 {
		return fmt.Errorf("arcflare: invalid data length %d for dim %d", len(data), idx.dim)
	}
	n := len(data) / idx.dim
	nLearn := 0
	var learnPtr *C.float
	var nbrsPtr *C.int32_t
	if len(learn) > 0 && len(learnNbrs) > 0 && kNbrs > 0 {
		if len(learn)%idx.dim != 0 {
			return fmt.Errorf("arcflare: invalid learn length %d for dim %d", len(learn), idx.dim)
		}
		nLearn = len(learn) / idx.dim
		if len(learnNbrs) < nLearn*kNbrs {
			return fmt.Errorf("arcflare: learnNbrs length %d < %d", len(learnNbrs), nLearn*kNbrs)
		}
		learnPtr = (*C.float)(unsafe.Pointer(&learn[0]))
		nbrsPtr = (*C.int32_t)(unsafe.Pointer(&learnNbrs[0]))
	}
	if C.arcflare_build_ood_u8((*C.ArcFlare_Index)(idx.ptr), (*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(n), learnPtr, C.size_t(nLearn), nbrsPtr, C.int(kNbrs)) != 0 {
		return lastError()
	}
	return nil
}

// BitsetFilter configures a bitset-based ID allowlist (or denylist when Invert is true).
type BitsetFilter struct {
	Words  []uint64
	NBits  int
	Invert bool
}

// NewBitsetFilter constructs a BitsetFilter over external IDs [0, nBits).
func NewBitsetFilter(words []uint64, nBits int) BitsetFilter {
	return BitsetFilter{Words: words, NBits: nBits}
}

func (f BitsetFilter) toC(pinner *runtime.Pinner) C.ArcFlare_FilterView {
	var bitsPtr *C.uint64_t
	useBits := C.size_t(0)
	if len(f.Words) > 0 {
		pinner.Pin(&f.Words[0])
		bitsPtr = (*C.uint64_t)(unsafe.Pointer(&f.Words[0]))
		maxBits := len(f.Words) * 64
		if f.NBits > 0 && f.NBits <= maxBits {
			useBits = C.size_t(f.NBits)
		} else {
			useBits = C.size_t(maxBits)
		}
	}
	return C.arcflare_filter_view_bitset(bitsPtr, useBits, C.ARCFLARE_FILTER_EXTERNAL, boolToCInt(f.Invert))
}

// Query searches a single float32 vector using SearchConfig.
func (idx *Index) Query(q []float32, cfg SearchConfig) ([]SearchResult, error) {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if len(q) < idx.dim {
		return nil, fmt.Errorf("%w: query length %d < dim %d", ErrInvalidArg, len(q), idx.dim)
	}
	if cfg.K <= 0 {
		cfg.K = 10
	}
	cs := cfg.toC()
	out := make([]C.ArcFlare_SearchResult, cfg.K)
	got := int(C.arcflare_query((*C.ArcFlare_Index)(idx.ptr), (*C.float)(unsafe.Pointer(&q[0])), &cs, &out[0]))
	if got < 0 {
		return nil, lastError()
	}
	res := make([]SearchResult, got)
	for i := 0; i < got; i++ {
		res[i] = SearchResult{ID: uint32(out[i].id), Distance: float32(out[i].distance)}
	}
	return res, nil
}

// QueryFiltered searches a single float32 vector filtered by BitsetFilter and returns top-k results.
func (idx *Index) QueryFiltered(q []float32, filter BitsetFilter, cfg SearchConfig) ([]SearchResult, error) {
	defer runtime.KeepAlive(idx)
	defer runtime.KeepAlive(filter.Words)
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if len(q) < idx.dim {
		return nil, fmt.Errorf("%w: query length %d < dim %d", ErrInvalidArg, len(q), idx.dim)
	}
	if cfg.K <= 0 {
		cfg.K = 10
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	fv := filter.toC(&pinner)
	cs := cfg.toC()
	ids := make([]C.uint32_t, cfg.K)
	dists := make([]C.float, cfg.K)
	if C.arcflare_query_filtered_flat((*C.ArcFlare_Index)(idx.ptr), (*C.float)(unsafe.Pointer(&q[0])), &fv, &cs,
		&ids[0], &dists[0]) != 0 {
		return nil, lastError()
	}
	res := make([]SearchResult, 0, cfg.K)
	for i := 0; i < cfg.K; i++ {
		id := uint32(ids[i])
		if id == math.MaxUint32 {
			break
		}
		res = append(res, SearchResult{ID: id, Distance: float32(dists[i])})
	}
	return res, nil
}

// QueryBatchFiltered searches nq float32 queries in parallel with a shared BitsetFilter.
func (idx *Index) QueryBatchFiltered(queries []float32, nq int, filter BitsetFilter, cfg SearchConfig) ([][]SearchResult, error) {
	defer runtime.KeepAlive(idx)
	defer runtime.KeepAlive(filter.Words)
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if nq <= 0 {
		return nil, nil
	}
	if len(queries) < nq*idx.dim {
		return nil, fmt.Errorf("%w: queries length %d < %d", ErrInvalidArg, len(queries), nq*idx.dim)
	}
	if cfg.K <= 0 {
		cfg.K = 10
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	fv := filter.toC(&pinner)
	cs := cfg.toC()
	ids := make([]C.uint32_t, nq*cfg.K)
	dists := make([]C.float, nq*cfg.K)
	if C.arcflare_query_batch_filtered_flat((*C.ArcFlare_Index)(idx.ptr), (*C.float)(unsafe.Pointer(&queries[0])), C.size_t(nq), &fv, 1, &cs,
		&ids[0], &dists[0]) != 0 {
		return nil, lastError()
	}
	backing := make([]SearchResult, 0, nq*cfg.K)
	res := make([][]SearchResult, nq)
	for i := 0; i < nq; i++ {
		start := len(backing)
		base := i * cfg.K
		for j := 0; j < cfg.K; j++ {
			id := uint32(ids[base+j])
			if id == math.MaxUint32 {
				break
			}
			backing = append(backing, SearchResult{ID: id, Distance: float32(dists[base+j])})
		}
		res[i] = backing[start:len(backing):len(backing)]
	}
	return res, nil
}

// QueryBatch searches nq float32 queries in parallel using SearchConfig.
func (idx *Index) QueryBatch(queries []float32, nq int, cfg SearchConfig) ([][]SearchResult, error) {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if nq <= 0 {
		return nil, nil
	}
	if len(queries) < nq*idx.dim {
		return nil, fmt.Errorf("%w: queries length %d < %d", ErrInvalidArg, len(queries), nq*idx.dim)
	}
	if cfg.K <= 0 {
		cfg.K = 10
	}
	cs := cfg.toC()
	out := make([]C.ArcFlare_SearchResult, nq*cfg.K)
	if C.arcflare_query_batch((*C.ArcFlare_Index)(idx.ptr), (*C.float)(unsafe.Pointer(&queries[0])), C.size_t(nq), &cs, &out[0]) != 0 {
		return nil, lastError()
	}
	backing := make([]SearchResult, 0, nq*cfg.K)
	res := make([][]SearchResult, nq)
	for i := 0; i < nq; i++ {
		start := len(backing)
		base := i * cfg.K
		for j := 0; j < cfg.K; j++ {
			id := uint32(out[base+j].id)
			if id == math.MaxUint32 {
				break
			}
			backing = append(backing, SearchResult{ID: id, Distance: float32(out[base+j].distance)})
		}
		res[i] = backing[start:len(backing):len(backing)]
	}
	return res, nil
}

// QueryBinary searches a single packed binary query under Hamming distance.
func (idx *Index) QueryBinary(q []byte, cfg SearchConfig) ([]SearchResult, error) {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if len(q) < idx.dim/8 {
		return nil, fmt.Errorf("%w: binary query length %d < %d", ErrInvalidArg, len(q), idx.dim/8)
	}
	if cfg.K <= 0 {
		cfg.K = 10
	}
	cs := cfg.toC()
	out := make([]C.ArcFlare_SearchResult, cfg.K)
	got := int(C.arcflare_query_binary((*C.ArcFlare_Index)(idx.ptr), (*C.uint8_t)(unsafe.Pointer(&q[0])), &cs, &out[0]))
	if got < 0 {
		return nil, lastError()
	}
	res := make([]SearchResult, got)
	for i := 0; i < got; i++ {
		res[i] = SearchResult{ID: uint32(out[i].id), Distance: float32(out[i].distance)}
	}
	return res, nil
}

// QueryBinaryBatch searches nq packed binary queries in parallel.
func (idx *Index) QueryBinaryBatch(queries []byte, nq int, cfg SearchConfig) ([][]SearchResult, error) {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if nq <= 0 {
		return nil, nil
	}
	rowBytes := idx.dim / 8
	if len(queries) < nq*rowBytes {
		return nil, fmt.Errorf("%w: binary queries length %d < %d", ErrInvalidArg, len(queries), nq*rowBytes)
	}
	if cfg.K <= 0 {
		cfg.K = 10
	}
	cs := cfg.toC()
	out := make([]C.ArcFlare_SearchResult, nq*cfg.K)
	if C.arcflare_query_binary_batch((*C.ArcFlare_Index)(idx.ptr), (*C.uint8_t)(unsafe.Pointer(&queries[0])), C.size_t(nq), &cs, &out[0]) != 0 {
		return nil, lastError()
	}
	backing := make([]SearchResult, 0, nq*cfg.K)
	res := make([][]SearchResult, nq)
	for i := 0; i < nq; i++ {
		start := len(backing)
		base := i * cfg.K
		for j := 0; j < cfg.K; j++ {
			id := uint32(out[base+j].id)
			if id == math.MaxUint32 {
				break
			}
			backing = append(backing, SearchResult{ID: id, Distance: float32(out[base+j].distance)})
		}
		res[i] = backing[start:len(backing):len(backing)]
	}
	return res, nil
}

// QueryBinaryFiltered searches a single packed binary query filtered by BitsetFilter.
func (idx *Index) QueryBinaryFiltered(q []byte, filter BitsetFilter, cfg SearchConfig) ([]SearchResult, error) {
	defer runtime.KeepAlive(idx)
	defer runtime.KeepAlive(filter.Words)
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if len(q) < idx.dim/8 {
		return nil, fmt.Errorf("%w: binary query length %d < %d", ErrInvalidArg, len(q), idx.dim/8)
	}
	if cfg.K <= 0 {
		cfg.K = 10
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	fv := filter.toC(&pinner)
	cs := cfg.toC()
	ids := make([]C.int64_t, cfg.K)
	dists := make([]C.uint32_t, cfg.K)
	if C.arcflare_query_binary_filtered_flat((*C.ArcFlare_Index)(idx.ptr), (*C.uint8_t)(unsafe.Pointer(&q[0])), &fv, &cs,
		&ids[0], &dists[0]) != 0 {
		return nil, lastError()
	}
	res := make([]SearchResult, 0, cfg.K)
	for i := 0; i < cfg.K; i++ {
		if ids[i] < 0 {
			break
		}
		res = append(res, SearchResult{ID: uint32(ids[i]), Distance: float32(dists[i])})
	}
	return res, nil
}

// QueryBinaryBatchFiltered searches nq packed binary queries in parallel with a shared BitsetFilter.
func (idx *Index) QueryBinaryBatchFiltered(queries []byte, nq int, filter BitsetFilter, cfg SearchConfig) ([][]SearchResult, error) {
	defer runtime.KeepAlive(idx)
	defer runtime.KeepAlive(filter.Words)
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if nq <= 0 {
		return nil, nil
	}
	rowBytes := idx.dim / 8
	if len(queries) < nq*rowBytes {
		return nil, fmt.Errorf("%w: binary queries length %d < %d", ErrInvalidArg, len(queries), nq*rowBytes)
	}
	if cfg.K <= 0 {
		cfg.K = 10
	}
	var pinner runtime.Pinner
	defer pinner.Unpin()
	fv := filter.toC(&pinner)
	cs := cfg.toC()
	ids := make([]C.int64_t, nq*cfg.K)
	dists := make([]C.uint32_t, nq*cfg.K)
	if C.arcflare_query_binary_batch_filtered_flat((*C.ArcFlare_Index)(idx.ptr), (*C.uint8_t)(unsafe.Pointer(&queries[0])), C.size_t(nq), &fv, 1, &cs,
		&ids[0], &dists[0]) != 0 {
		return nil, lastError()
	}
	backing := make([]SearchResult, 0, nq*cfg.K)
	res := make([][]SearchResult, nq)
	for i := 0; i < nq; i++ {
		start := len(backing)
		base := i * cfg.K
		for j := 0; j < cfg.K; j++ {
			if ids[base+j] < 0 {
				break
			}
			backing = append(backing, SearchResult{ID: uint32(ids[base+j]), Distance: float32(dists[base+j])})
		}
		res[i] = backing[start:len(backing):len(backing)]
	}
	return res, nil
}

// InsertBinary dynamically inserts a packed binary vector into a Hamming index.
func (idx *Index) InsertBinary(vec []byte) (uint32, error) {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return 0, ErrClosed
	}
	if len(vec) < idx.dim/8 {
		return 0, fmt.Errorf("%w: binary vec length %d < %d", ErrInvalidArg, len(vec), idx.dim/8)
	}
	var id C.uint32_t
	if C.arcflare_insert_binary((*C.ArcFlare_Index)(idx.ptr), (*C.uint8_t)(unsafe.Pointer(&vec[0])), &id) != 0 {
		return 0, lastError()
	}
	return uint32(id), nil
}

// Save saves a unified Index to dir.
func (idx *Index) Save(dir string) error {
	defer runtime.KeepAlive(idx)
	if idx.ptr == nil {
		return ErrClosed
	}
	cdir := C.CString(dir)
	defer C.free(unsafe.Pointer(cdir))
	if C.arcflare_save((*C.ArcFlare_Index)(idx.ptr), cdir) != 0 {
		return lastError()
	}
	return nil
}
