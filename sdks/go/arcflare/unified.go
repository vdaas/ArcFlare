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
	QuantAuto      Quantization = C.ARCFLARE_QUANT_AUTO
	QuantSQ4U      Quantization = C.ARCFLARE_QUANT_SQ4U
	QuantPerDimSQ8 Quantization = C.ARCFLARE_QUANT_PERDIM_SQ8
	QuantFP16      Quantization = C.ARCFLARE_QUANT_FP16
)

// AdvancedConfig holds rarely tuned build-time parameters.
type AdvancedConfig struct {
	Alpha           float32
	M0              int
	UpperM          int
	KeepPruned      bool
	PCADim          int
	Reorder         bool
	Seed            uint64
	NThreads        int
	BatchSize       int
	KClusters       int
	NEntryPoints    int
	NClusterSeeds   int
	OODKUse         int
	OODMaxExtraDeg  int
	OODMaxTotalDeg  int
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

// NewWithConfig creates a unified Index from Config.
func NewWithConfig(cfg Config) (*Index, error) {
	if cfg.Dimension <= 0 || cfg.Dimension > math.MaxInt32 {
		return nil, fmt.Errorf("arcflare: invalid dimension %d", cfg.Dimension)
	}
	cc := cfg.toC()
	ptr := C.arcflare_create(&cc)
	if ptr == nil {
		return nil, lastError()
	}
	idx := &Index{ptr: unsafe.Pointer(ptr), dim: cfg.Dimension}
	runtime.SetFinalizer(idx, (*Index).Close)
	return idx, nil
}

// LoadUnified loads a unified Index previously saved by SaveUnified.
func LoadUnified(dir string) (*Index, error) {
	cdir := C.CString(dir)
	defer C.free(unsafe.Pointer(cdir))
	var ptr *C.ArcFlare_Index
	if C.arcflare_load_unified(&ptr, cdir) != 0 {
		return nil, lastError()
	}
	idx := &Index{ptr: unsafe.Pointer(ptr), dim: int(C.arcflare_dim(ptr))}
	runtime.SetFinalizer(idx, (*Index).Close)
	return idx, nil
}

// Build builds a dense index from row-major float32 vectors [n * dim].
func (idx *Index) Build(data []float32) error {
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
	if C.arcflare_build_u8((*C.ArcFlare_Index)(idx.ptr), (*C.uint8_t)(unsafe.Pointer(&data[0])), C.size_t(n)) != 0 {
		return lastError()
	}
	return nil
}

// BuildBinary builds a Hamming index from packed binary bytes [n * (dim/8)].
func (idx *Index) BuildBinary(data []byte) error {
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
		nLearn = len(learn) / idx.dim
		learnPtr = (*C.float)(unsafe.Pointer(&learn[0]))
		nbrsPtr = (*C.int32_t)(unsafe.Pointer(&learnNbrs[0]))
	}
	if C.arcflare_build_ood_f32((*C.ArcFlare_Index)(idx.ptr), (*C.float)(unsafe.Pointer(&data[0])), C.size_t(n), learnPtr, C.size_t(nLearn), nbrsPtr, C.int(kNbrs)) != 0 {
		return lastError()
	}
	return nil
}

// Query searches a single float32 vector using SearchConfig.
func (idx *Index) Query(q []float32, cfg SearchConfig) ([]SearchResult, error) {
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if len(q) < idx.dim {
		return nil, fmt.Errorf("arcflare: query length %d < dim %d", len(q), idx.dim)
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

// QueryBatch searches nq float32 queries in parallel using SearchConfig.
func (idx *Index) QueryBatch(queries []float32, nq int, cfg SearchConfig) ([][]SearchResult, error) {
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if nq <= 0 {
		return nil, nil
	}
	if cfg.K <= 0 {
		cfg.K = 10
	}
	cs := cfg.toC()
	out := make([]C.ArcFlare_SearchResult, nq*cfg.K)
	if C.arcflare_query_batch((*C.ArcFlare_Index)(idx.ptr), (*C.float)(unsafe.Pointer(&queries[0])), C.size_t(nq), &cs, &out[0]) != 0 {
		return nil, lastError()
	}
	res := make([][]SearchResult, nq)
	for i := 0; i < nq; i++ {
		row := make([]SearchResult, 0, cfg.K)
		base := i * cfg.K
		for j := 0; j < cfg.K; j++ {
			id := uint32(out[base+j].id)
			if id == math.MaxUint32 {
				break
			}
			row = append(row, SearchResult{ID: id, Distance: float32(out[base+j].distance)})
		}
		res[i] = row
	}
	return res, nil
}

// QueryBinary searches a single packed binary query under Hamming distance.
func (idx *Index) QueryBinary(q []byte, cfg SearchConfig) ([]SearchResult, error) {
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if len(q) < idx.dim/8 {
		return nil, fmt.Errorf("arcflare: binary query length %d < %d", len(q), idx.dim/8)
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
	if idx.ptr == nil {
		return nil, ErrClosed
	}
	if nq <= 0 {
		return nil, nil
	}
	if cfg.K <= 0 {
		cfg.K = 10
	}
	cs := cfg.toC()
	out := make([]C.ArcFlare_SearchResult, nq*cfg.K)
	if C.arcflare_query_binary_batch((*C.ArcFlare_Index)(idx.ptr), (*C.uint8_t)(unsafe.Pointer(&queries[0])), C.size_t(nq), &cs, &out[0]) != 0 {
		return nil, lastError()
	}
	res := make([][]SearchResult, nq)
	for i := 0; i < nq; i++ {
		row := make([]SearchResult, 0, cfg.K)
		base := i * cfg.K
		for j := 0; j < cfg.K; j++ {
			id := uint32(out[base+j].id)
			if id == math.MaxUint32 {
				break
			}
			row = append(row, SearchResult{ID: id, Distance: float32(out[base+j].distance)})
		}
		res[i] = row
	}
	return res, nil
}

// InsertBinary dynamically inserts a packed binary vector into a Hamming index.
func (idx *Index) InsertBinary(vec []byte) (uint32, error) {
	if idx.ptr == nil {
		return 0, ErrClosed
	}
	if len(vec) < idx.dim/8 {
		return 0, fmt.Errorf("arcflare: binary vec length %d < %d", len(vec), idx.dim/8)
	}
	var id C.uint32_t
	if C.arcflare_insert_binary((*C.ArcFlare_Index)(idx.ptr), (*C.uint8_t)(unsafe.Pointer(&vec[0])), &id) != 0 {
		return 0, lastError()
	}
	return uint32(id), nil
}

// SaveUnified saves a unified Index to dir.
func (idx *Index) SaveUnified(dir string) error {
	if idx.ptr == nil {
		return ErrClosed
	}
	cdir := C.CString(dir)
	defer C.free(unsafe.Pointer(cdir))
	if C.arcflare_save_unified((*C.ArcFlare_Index)(idx.ptr), cdir) != 0 {
		return lastError()
	}
	return nil
}
