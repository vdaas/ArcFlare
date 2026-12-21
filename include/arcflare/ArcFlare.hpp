// include/arcflare/ArcFlare.hpp
// Public, unified ArcFlare C++ API.
//
// Separates everyday user configuration (Config, SearchConfig) from rarely tuned
// internal parameters (AdvancedConfig, AdvancedSearchConfig) while keeping zero
// runtime overhead on the hot path.
//
// Supported metrics:
//   - Metric::L2           : Euclidean distance (float32 or uint8 vectors)
//   - Metric::Cosine       : Cosine / Angular distance (float32 vectors)
//   - Metric::InnerProduct : Maximum Inner Product Search (MIPS via spherical transform)
//   - Metric::Hamming      : Binary Hamming distance (`dimension` is in bits, multiple of 8)
#pragma once

#include "arcflare/BinaryIndex.hpp"
#include "arcflare/Index.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ArcFlare {

enum class Metric : int {
    L2 = 0,
    Cosine = 1,
    InnerProduct = 2,
    Hamming = 3,
};

enum class Quantization : int {
    Auto = 0,      // SQ4U for dense (PerDimSQ8 for InnerProduct when dim <= 256), packed binary for Hamming
    SQ4U = 1,      // 4-bit symmetric scalar quantization + fast-scan + FP16 rerank (peak QPS default)
    PerDimSQ8 = 2, // Per-dimension 8-bit quantization (strong on OOD / high-dim IP)
    FP16 = 3,      // Uncompressed FP16 beam (no extra quantization store)
    RaBitQ1 = 4,   // Opt-in 1-bit inline RaBitQ + statistical error-bound pruning (~4x lower quantizer RAM)
    RaBitQ4 = 5,   // Opt-in ExRaBitQ (1+3 bit) 2-stage full-dim quantization (high-intrinsic-D / max recall)
};

enum class ReorderMode : int {
    Auto = 0,   // Gorder for dense and binary
    None = 1,   // Skip locality reordering
    BFS = 2,    // Breadth-first locality reordering
    RCM = 3,    // Reverse Cuthill-McKee reordering
    Gorder = 4, // Gorder graph reordering
};

// Rarely tuned build-time parameters (defaults match VIBE / ANN-Benchmarks optima).
struct AdvancedConfig {
    float alpha = 1.0f;                           // HNSW heuristic pruning multiplier
    int m0 = 0;                                   // Level-0 max degree (0 = 2 * m)
    int upper_m = 16;                             // Upper-layer max degree (0 = m)
    bool keep_pruned = false;                     // Backfill pruned candidates during HNSW build
    int pca_dim = -1;                             // SQ4U PCA target dim (-1 = auto: 0 if dim<=256 else 256, 0 = off)
    bool reorder = true;                          // Locality reordering toggle
    ReorderMode reorder_mode = ReorderMode::Auto; // Specific locality reordering algorithm
    uint64_t seed = 42;                           // Deterministic RNG seed
    int n_threads = 0;                            // Build threads (0 = all available OpenMP threads)
    int batch_size = 50000;                       // Staging batch size for dense insertBatch
    int k_clusters = 32;                          // Coarse cluster count (auto-capped to N/16)
    int n_entry_points = 8;                       // Entry points for base graph fallback
    int n_cluster_seeds = 32;                     // Cluster seeds for base graph fallback
    int ood_k_use = 0;                            // OOD co-occurrence neighbors per learn query (0 = m)
    int ood_max_extra_deg = 0;                    // Max extra OOD degree per node (0 = m)
    int ood_max_total_deg = 0;                    // Max total degree after OOD injection (0 = max(64, 3*m))
};

// Primary user configuration for index construction.
struct Config {
    int dimension = 128; // Element count (or bits divisible by 8 for Hamming)
    Metric metric = Metric::L2;
    int m = 24;                // HNSW graph degree
    int ef_construction = 200; // HNSW construction beam width
    Quantization quantization = Quantization::Auto;
    AdvancedConfig advanced{};
};

// Rarely tuned per-query parameters.
struct AdvancedSearchConfig {
    int rerank_n = 0; // Rerank pool size (0 = auto: ef for SQ4U/FP16/RaBitQ; min(ef, k<=32 ? max(k*2,24) : max(k,128))
                      // for PerDimSQ8)
    float term_eps = -1.0f;            // Early termination epsilon (-1.0 = disabled)
    bool hnsw_seed = true;             // Descend HNSW upper layers to seed beam
    bool pf2hop = true;                // 2-hop prefetching (auto-applied on SQ4U)
    int n_probe = 1;                   // Probe count when falling back to cluster seeding
    int max_visits = 0;                // Legacy auto-ef estimator when ef == 0 (0 = auto)
    int rerank_factor = 0;             // Legacy rerank pool multiplier (rerank_factor * k when rerank_n == 0)
    int n_cluster_probe = 0;           // Initial centroid lookup cluster count for legacy 2-level probe (0 = default 4)
    int n_cluster_seeds = 0;           // Legacy per-cluster seed override (0 = use AdvancedConfig::n_cluster_seeds)
    int cap_cluster_members = 0;       // Cap on members scored per probed cluster (0 = all)
    float adaptive_probe_ratio = 0.0f; // Drop probed clusters exceeding (1 + ratio) * min_centroid_dist (0 = off)
    int presort_seed_mult = 0;         // Pre-filter to top ef * mult RoutingPQ seeds in legacy FP16 beam (0 = off)
    int scan_reorder = -1;             // > 0 activates ScanTier partition scan with this candidate cap
};

// Primary per-query configuration.
struct SearchConfig {
    int k = 10;        // Number of nearest neighbors to return
    int ef = 0;        // Search beam width (0 = auto: max(64, k))
    int n_threads = 0; // Batch query OpenMP threads (0 = all cores)
    AdvancedSearchConfig advanced{};
};

// Unified ArcFlare index supporting dense (L2, Cosine, InnerProduct) and binary (Hamming) data.
class Index {
public:
    explicit Index(const Config& cfg);
    ~Index() = default;

    Index(Index&&) noexcept = default;
    Index& operator=(Index&&) noexcept = default;
    Index(const Index&) = delete;
    Index& operator=(const Index&) = delete;

    // ── Bulk build (fastest out-of-the-box pipelines) ─────────────────────────
    // Float32 build for Metric::L2, Metric::Cosine, or Metric::InnerProduct.
    void build(const float* data, size_t n);

    // Uint8 build for Metric::L2, Cosine, InnerProduct, or Hamming (dispatches to buildBinary).
    void buildUint8(const uint8_t* data, size_t n);

    // Packed binary build for Metric::Hamming (row stride = dimension / 8 bytes).
    void buildBinary(const uint8_t* data, size_t n);

    // OOD-adapted build using sample query vectors [n_learn x dim] and their
    // ground-truth neighbor IDs [n_learn x k_nbrs].
    void buildOod(const float* data, size_t n, const float* learn_data, size_t n_learn, const int32_t* learn_nbrs,
                  int k_nbrs);

    // Memory-efficient uint8 OOD-adapted build (avoids expanding full base dataset to float32).
    void buildOodUint8(const uint8_t* data, size_t n, const float* learn_data, size_t n_learn,
                       const int32_t* learn_nbrs, int k_nbrs);

    // ── Dynamic updates ───────────────────────────────────────────────────────
    uint32_t insert(const float* vec);
    uint32_t insertBinary(const uint8_t* vec);
    bool remove(uint32_t id);

    // ── Search ────────────────────────────────────────────────────────────────
    std::vector<SearchResult> search(const float* query, const SearchConfig& cfg = {}) const;
    std::vector<SearchResult> searchBinary(const uint8_t* query, const SearchConfig& cfg = {}) const;

    // Zero-allocation single-query dense search (fastest 1T path; out_dists may be nullptr).
    void searchInto(const float* query, const SearchConfig& cfg, SearchContext& ctx, uint32_t* out_ids,
                    float* out_dists = nullptr) const;

    // Pre-resolved SearchParameters zero-allocation 1T dense search (out_dists may be nullptr).
    void searchPreparedInto(const float* query, const SearchParameters& sp, SearchContext& ctx, uint32_t* out_ids,
                            float* out_dists = nullptr) const;

    // Parallel batch dense search (writes nq * cfg.k entries; out_dists may be nullptr).
    void searchBatch(const float* queries, size_t nq, const SearchConfig& cfg, uint32_t* out_ids,
                     float* out_dists = nullptr) const;

    // Convenience parallel batch dense search returning per-query SearchResult vectors.
    std::vector<std::vector<SearchResult>> searchBatch(const float* queries, size_t nq,
                                                       const SearchConfig& cfg = {}) const;

    // Pre-resolved SearchParameters parallel batch dense search (writes nq * sp.k entries).
    void searchBatchPrepared(const float* queries, size_t nq, const SearchParameters& sp, int n_threads,
                             uint32_t* out_ids, float* out_dists = nullptr) const;

    // Zero-allocation single-query and batch binary Hamming search.
    // out_ids receives int64_t external IDs (-1 padded if live < k); out_dists may be nullptr.
    void searchBinaryInto(const uint8_t* query, const SearchConfig& cfg, int64_t* out_ids,
                          uint32_t* out_dists = nullptr) const;
    void searchBinaryBatch(const uint8_t* queries, size_t nq, const SearchConfig& cfg, int64_t* out_ids,
                           uint32_t* out_dists = nullptr) const;
    std::vector<std::vector<SearchResult>> searchBinaryBatch(const uint8_t* queries, size_t nq,
                                                             const SearchConfig& cfg = {}) const;

    // Resolve SearchConfig into low-level SearchParameters for raw/prepared paths.
    SearchParameters resolveSearchParameters(const SearchConfig& cfg) const noexcept;

    // ── Persistence ───────────────────────────────────────────────────────────
    void save(const std::string& dir) const;
    static Index load(const std::string& dir);

    // ── Inspection & expert escape hatches ────────────────────────────────────
    size_t size() const noexcept;
    int dimension() const noexcept { return cfg_.dimension; }
    Metric metric() const noexcept { return cfg_.metric; }
    Quantization resolvedQuantization() const noexcept { return resolved_quant_; }
    int resolvedPcaDim() const noexcept { return resolved_pca_dim_; }
    const Config& config() const noexcept { return cfg_; }
    bool isBinary() const noexcept { return cfg_.metric == Metric::Hamming; }
    int internalDim() const noexcept { return internal_dim_; }
    float ipMaxNorm() const noexcept { return ip_max_norm_; }

    ArcFlareIndex* rawDense() noexcept { return dense_.get(); }
    const ArcFlareIndex* rawDense() const noexcept { return dense_.get(); }
    BinaryIndex* rawBinary() noexcept { return binary_.get(); }
    const BinaryIndex* rawBinary() const noexcept { return binary_.get(); }

private:
    Index() = default;

    Config cfg_{};
    Quantization resolved_quant_ = Quantization::SQ4U;
    int resolved_pca_dim_ = 0;
    int internal_dim_ = 0;
    float ip_max_norm_ = 1.0f;
    std::unique_ptr<ArcFlareIndex> dense_;
    std::unique_ptr<BinaryIndex> binary_;

    void initEngine(size_t n_hint);
    void ingestFloat32(const float* data, size_t n);
    void ingestUint8(const uint8_t* data, size_t n);
    void buildGraphAndFinalize(const float* learn_data, size_t n_learn, const int32_t* learn_nbrs, int k_nbrs);
    void finalizeDenseBuild(const float* pca_learn_data, size_t n_learn);
    int resolvePcaDim(int dim) const noexcept;
};

} // namespace ArcFlare
