// include/arcflare/Index.hpp
// ArcFlare approximate nearest-neighbor index.
//
// Architecture overview
// ---------------------
// Graph construction (insert path):
//   insert(vec) → SignQuantizer::encode → beam search for candidate neighbors
//   → AlphaRNGPruner prunes to max_edges → SoAGraph CSR append (unique lock).
//
// Multi-tier construction (offline, call after all inserts):
//   buildMultiTier() — initializes SRHT rotation state for multi-tier sidecars
//   (HnswUpper / SQ4U / RaBitQFS / QuantizedMedoidRouter).
//   Persisted with saveMultiTier().
//
// Search flow (multi-tier path):
//   1. Optional HNSW upper-layer descent (`hnsw_seed`) or QuantizedMedoidRouter
//   2. fp16 / perdim_sq8 / SQ4U / RaBitQFS beam search
//   3. raw_flat_ (fp16) / optional raw_f32_ exact rerank + external ID remap
//
// Search flow (basic path, no multi-tier):
//   sign-distance beam search → fp16 exact rerank.
//
// Persistence:
//   save() / load() : graph + BQ quantizer + entry points (single binary file)
//   saveMultiTier() / loadMultiTier() : multi-tier state (SRHT, id map,
//     optional HnswUpper, SQ4U, raw_f32, medoid router, RaBitQFS, tags) in a directory.
//   Both paths must be consistent — load the graph before loadMultiTier().
#pragma once

#include "arcflare/AlphaRNGPruner.hpp"
#include "arcflare/HnswUpper.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/BeamSearcher.hpp"
#include "arcflare/SoAGraph.hpp"
#include "arcflare/unordered_dense.h"
#include "arcflare/SRHT.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/Sq4u.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/Filter.hpp"
#include "arcflare/MetricType.hpp"
#include "arcflare/SIMDUtils.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include "arcflare/AlignedAlloc.hpp"
#include <vector>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#define AF_SQ4U_INDEX 1 // compile-time feature marker for SQ4U index support

namespace ArcFlare {

class ArcFlareIndex {
public:
    // Build-time parameters that are fixed for the lifetime of an index.
    // Stored verbatim in the save() binary and restored by load().
    struct Property {
        int dimension = 128; // input vector dimension
        // α-RNG pruning threshold. Prune candidate edge (p→u) if any existing
        // neighbor v satisfies d(v,u) < (1/alpha)·d(p,u). Higher alpha = more
        // aggressive pruning = lower degree = higher QPS but lower recall.
        float alpha = 1.2f;
        // Effective alpha multiplier applied against tau in AlphaRNGPruner.
        // kappa > 1 loosens the pruning condition near the magnitude boundary,
        // preserving edges that sign-distance would otherwise incorrectly prune.
        float kappa = 1.0f;
        // Beam enqueue threshold. A candidate is added to the beam queue if its
        // estimated distance is ≤ gamma_enq × d_k (current k-th best distance).
        // Lower = narrower beam, fewer nodes evaluated, lower recall.
        float gamma_enq = 0.15f;
        // Beam termination threshold. Search stops when the best un-expanded node
        // has distance > gamma_term × d_k. gamma_term > gamma_enq ensures expansion
        // continues until the frontier is clearly outside the top-k region.
        float gamma_term = 0.35f;
        // Internal search width multiplier. Beam searches for k_prime = k × k_prime_factor
        // candidates before final exact reranking. Larger factor → higher recall at
        // the cost of more fp16 rerank comparisons.
        float k_prime_factor = 2.0f;
        // Number of vector pairs sampled for SignQuantizer::calibrateTau() (kept for raw Property serialization
        // layout).
        int n_tau_samples = 10000;
        // Number of diverse entry points for the beam search. Selected via k-means++
        // style seeding over the entire graph so they cover distinct regions of the space.
        int n_entry_points = 8;
        // Maximum out-degree per node after α-RNG pruning. The graph allocates CSR
        // adjacency up to this limit. Larger max_edges → better recall, more memory.
        int max_edges = 64;
        // OpenMP thread count for searchBatch(). 0 = omp_get_max_threads() at call time.
        int n_search_threads = 0;
        // Retained for raw Property serialization layout compatibility (unused).
        int k_clusters = 0;
        // Retained for raw Property serialization layout compatibility (unused).
        int n_cluster_seeds = 32;
        ArcFlare::MetricType metric = ArcFlare::MetricType::L2;
    };

    // Return top-k results sorted by ascending exact distance (fp16 rerank).
    // Thread-safe: acquires shared lock. Uses the multi-tier beam path if has_multi_tier_,
    // otherwise falls back to sign-distance beam + fp16 exact rerank.
    std::vector<SearchResult> search(const std::vector<float>& query, int k) const;

    // Injected-params batch search. Forwards the caller's full SearchParameters.
    // n_threads <= 0 uses omp_get_max_threads().
    std::vector<std::vector<SearchResult>> searchBatch(const std::vector<std::vector<float>>& queries,
                                                       const SearchParameters& params, int n_threads) const;

    // Zero-alloc flat batch search: writes params.k (id, dist) pairs per query directly into caller buffers.
    void searchBatchFlat(const float* queries, int nq, int dim, const SearchParameters& params, int n_threads,
                         uint32_t* out_ids, float* out_dists) const;

    // Zero-alloc single-query flat search: writes params.k (id, dist) pairs into caller buffers.
    void searchFlat(const float* query, int dim, const SearchParameters& params, SearchContext& ctx, uint32_t* out_ids,
                    float* out_dists) const;

    // Cold-split filtered search (zero regression on unfiltered hot paths).
    void searchFiltered(const float* query, int dim, const FilterView& filter, const SearchParameters& params,
                        SearchContext& ctx, uint32_t* out_ids, float* out_dists) const;
    void searchFilteredLocked(const float* query, int dim, const FilterView& filter, const SearchParameters& params,
                              SearchContext& ctx, uint32_t* out_ids, float* out_dists) const;
    void searchBatchFiltered(const float* queries, int nq, int dim, const FilterView* filters, size_t n_filters,
                             const SearchParameters& params, int n_threads, uint32_t* out_ids, float* out_dists) const;

    // CSR tag index for high-throughput multi-tag filtered ANN search (0 B overhead when unused).
    void buildTagIndex(const uint64_t* doc_indptr, const uint32_t* doc_tags, size_t n_docs, size_t n_tags);
    void searchBatchFilteredTags(const float* queries, int nq, int dim, const uint64_t* q_indptr,
                                 const uint32_t* q_tags, const SearchParameters& params, int n_threads,
                                 uint32_t* out_ids, float* out_dists) const;
    void searchFilteredTagsLocked(const float* query, int dim, const uint32_t* q_tags, size_t n_qtags,
                                  const SearchParameters& params, SearchContext& ctx, uint32_t* out_ids,
                                  float* out_dists) const;

    // Cold-split Regime A SIMD filtered linear scan (implemented in src/FilteredScan.cpp).
    void filteredExactScanImpl(const float* query, int dim, const uint32_t* ids, size_t n_ids, int k_out,
                               uint32_t* out_ids, float* out_dists) const;

    // Warm up lazy search caches (raw_u8, sq4u blocks/upper, pdsq8, cluster tables) for params.
    void warmupSearchCaches(const SearchParameters& params) const;

    // Encode vec with SignQuantizer, beam-search for neighbor candidates, prune with
    // AlphaRNGPruner, append the new node to the CSR graph. Returns the 0-based node
    // ID assigned to vec. Acquires a unique lock; blocks concurrent search calls.
    uint32_t insert(const std::vector<float>& vec);

    // Fast parallel batch insertion. Encodes all n vectors in parallel (no lock), then
    // allocates nodes under a brief exclusive lock, runs parallel beam search under a
    // shared lock (multiple OMP threads concurrently), and commits all edges via
    // appendBatchEdges (O(n*max_edges), no existing-edge copies). 10-20x faster than
    // n sequential insert() calls for large n. Call rebuildGraphSelf() after bulk load
    // for best graph quality. flat: row-major [n × dim] float array. n_threads=0 uses
    // omp_get_max_threads().
    void insertBatch(const float* flat, int n, int n_threads = 0);

    // Opt-in (default off: insert()/insertBatch() stay bit-identical). When on and the index has an SQ4U store
    // plus multi-tier codes, insert()/insertBatch() take their neighbour candidates from an SQ4U best-first beam over
    // the existing graph (seeded by the upper hierarchy when present) instead of BeamSearcher::route(); the candidates
    // are then re-scored/pruned exactly as before. ef = beam width = number of candidates (0 = max_edges).
    // Falls back to route() when the SQ4U store or multi-tier codes are missing and for raw inner product. Not
    // persisted.
    void setInsertSq4uCandidates(bool on, int ef = 0) {
        insert_sq4u_cand_ = on;
        insert_sq4u_ef_ = ef;
    }

    // Mark node id as a tombstone. The node remains in the graph until the next
    // rebuild() call, which compacts all tombstoned nodes.
    void remove(uint32_t id);
    bool removeByExternalId(uint32_t ext_id);
    uint32_t externalIdOf(uint32_t internal_id) const;

    // Remove all tombstoned nodes, compact the CSR graph, and re-select entry points.
    // Acquires a unique lock. Invalidates any node IDs above the first tombstone.
    void rebuild();
    // Encode a newly inserted node into multi-tier code structures.
    void encodeNewNodeMultiTier(uint32_t new_id);
    // encodeNewNodeMultiTier() = prepareNodeEncoding() (read-only: SQ4U record of one fp16 row) +
    // applyNodeEncoding() (grows and writes the per-node stores, exclusive lock). The prepared value stays
    // valid until a quantizer is rebuilt (struct_epoch_).
    struct NodeEncoding {
        bool valid = false, has_sq4u = false;
        std::vector<uint8_t> sq4u;
    };
    void prepareNodeEncoding(const uint16_t* row, NodeEncoding& enc) const;
    void prepareNodeEncodingFloat(const float* v, NodeEncoding& enc) const;
    void applyNodeEncoding(uint32_t new_id, const NodeEncoding& enc, bool invalidate_caches = true);

    // setInsertSq4uCandidates(): ids < limit nearest (SQ4U distance, ascending) to the stored fp16 row `row_id`.
    // Returns false when the SQ4U path cannot serve the request (caller uses route()). Read-only on the index.
    bool sq4uInsertCandidates(uint32_t row_id, uint32_t limit, int ef, std::vector<uint32_t>& out) const;
    // Same, for a query row (fp16, dim() elements, already normalised for angular) that is not stored in raw_flat_ yet.
    bool sq4uInsertCandidatesRow(const uint16_t* row, uint32_t limit, int ef, std::vector<uint32_t>& out,
                                 std::vector<float>* out_dists = nullptr) const;
    // Bumped (under the exclusive lock) by every operation that renumbers or replaces node ids (rebuild,
    // reorderForLocality, setRawFlat) or changes a quantizer (buildMultiTier,
    // buildSQ4U, loadMultiTier). insert() runs its candidate search under a shared lock and commits under a separate
    // exclusive section; a plan made under another epoch is discarded.
    uint64_t struct_epoch_ = 0;
    // insert() = insertPlan() (shared lock: encode, candidate search, prune against the current graph) + insertCommit()
    // (exclusive lock). Split so tests can interleave other writers between the two phases deterministically.
    struct InsertPlan {
        std::vector<uint64_t> bq;  // 2-plane sign code
        std::vector<uint16_t> row; // fp16 row stored in raw_flat_ (normalised for angular/cosine)
        std::vector<float> fvec;   // raw float copy when is_u8 is true (avoids raw_flat_ promotion)
        bool is_u8 = false;
        bool ok = false;                               // candidate search ran (graph had > 1 node and entry points)
        uint32_t size = 0;                             // graph size the search saw
        uint64_t epoch = 0;                            // struct_epoch_ the search saw
        std::vector<std::pair<uint32_t, float>> cands; // signDist-sorted candidates
        std::vector<uint32_t> pruned;                  // alpha-RNG pruned neighbour list for `cands`
        NodeEncoding enc; // multi-tier codes of `row` (valid only when `enc_epoch` is current)
        uint64_t enc_epoch = 0;
    };
    static constexpr uint32_t kInsertMaxWindow =
        64; // nodes committed between plan and commit that are merged into the candidates
    void addBatchBacklinks(uint32_t base_id, const std::vector<std::vector<uint32_t>>& adj, int n_threads);
    void insertPlan(const std::vector<float>& vec, InsertPlan& plan) const;
    uint32_t insertCommit(InsertPlan& plan);
    uint32_t insertCommitLocked(InsertPlan& plan, const uint32_t* forced_ext_id);
    void enableFastDynamic(bool on = true) noexcept { fast_dynamic_ = on; }
    void reserveRaw(size_t n_vectors);
    // Streaming raw-only float32 ingest helpers (used by Index::beginBuild/appendBuildChunk/finalizeBuild).
    // When normalize_unit is false, stores raw FP16 values un-normalized (used for deferred IP spherical transform).
    void appendRawBuildChunk(const float* data, size_t n, int src_dim, bool normalize_unit, int n_threads = 0);
    void finalizeRawSphericalIP(float max_norm, int n_threads = 0);
    void finalizeRawBuild();
    void setMaxEdges(int max_edges) noexcept { prop_.max_edges = max_edges; }
    void enablePagedDynamic(int max_deg = 0);
    void enableSlotReuse(bool on = true);
    void update(uint32_t ext_id, const std::vector<float>& vec);
    bool updateByExternalId(uint32_t ext_id, const std::vector<float>& vec, const float* raw_f32_vec = nullptr,
                            int raw_f32_dim = 0);
    void flush();

    // Opt-in transposed FastScan co-located RaBitQFS quantization tier (0 = auto bits/dim).
    void buildRaBitQFS(int bits = 0, int d_fs = 0, size_t ram_cap_bytes = 0, bool use_int8_proj = true);
    bool hasRaBitQFS() const noexcept;
    bool hasRaBitQFSNodeCountMismatch() const noexcept;
    std::vector<SearchResult> searchRaBitQ(const std::vector<float>& query, const SearchParameters& params,
                                           SearchContext& ctx) const;
    void searchBatchRaBitQ(const float* queries, int nq, int dim, const SearchParameters& params, int n_threads,
                           uint32_t* out_ids, float* out_dists) const;

    size_t size() const;

    // Total graph node-id space including tombstoned nodes (== graph_->size()).
    // size() returns only ACTIVE nodes; adjacency-shaped arrays (replaceGraphEdges,
    // id_to_external_) are sized by nodeCount().
    size_t nodeCount() const;
    // True when `id` exists in the node space and is not a tombstone.
    bool isNodeAlive(uint32_t id) const { return graph_ && id < graph_->size() && !graph_->isTombstone(id); }

    // Serialize graph, BQ quantizer, raw vectors, and entry points to a single binary
    // file. Not thread-safe: must be called without concurrent insert/remove/rebuild.
    void save(const std::string& path) const;
    // Deserialize a graph written by save(). Returns a fully constructed index.
    static ArcFlareIndex load(const std::string& path);

    // Injected form: executes entirely from the provided SearchParameters and context.
    // No env-var reads, no lock acquisition — caller is responsible for both.
    std::vector<SearchResult> search(const std::vector<float>& query, const SearchParameters& params,
                                     SearchContext& ctx) const;

    // Initialize multi-tier state (SRHT rotation) for the current graph + raw_flat_ store.
    // Call after all inserts are complete, before save()/saveMultiTier().
    void buildMultiTier();
    void buildMultiTierLight();

    // SQ4U (opt-in, see sq4u_rec_): when pca_dim==0, train a global codebook on a deterministic <=100k live-row
    // sample of SRHT-rotated raw_flat_ and encode every live row. When pca_dim>0 (power-of-2 in [16, D]), fit
    // PCA on a deterministic <=32768 sample of raw_flat_ and compose M = SRHT(pca_dim)*P_topk, encoding into
    // stride_for(pca_dim) bytes/record (ver=5 mt_sq4u.bin). Takes the graph unique lock.
    void buildSQ4U(int pca_dim = 0, const float* pca_train_data = nullptr, size_t pca_train_n = 0);
    // Writes ONLY the optional sidecar <dir>/mt_sq4u.bin (also called by saveMultiTier()). No-op without a store.
    void saveSQ4U(const std::string& dir) const;
    // 64-bit hash of the raw_flat_ store binding an mt_sq4u.bin sidecar to the node order/content it was built from.
    uint64_t rawFingerprint() const;

    // Persist all multi-tier state to dir/ as mt_*.bin files.
    // Must be called after buildMultiTier(); may be called after reorderForLocality().
    void saveMultiTier(const std::string& dir) const;
    // Load multi-tier state from dir/. The base graph (load()) must already be loaded.
    void loadMultiTier(const std::string& dir, bool lazy_rpq_store = false);
    void saveRawF32(const std::string& dir) const;
    void loadRawF32(const std::string& dir);
    void saveMedoidRouter(const std::string& dir) const;
    void loadMedoidRouter(const std::string& dir);
    void saveRaBitQFS(const std::string& dir) const;
    void loadRaBitQFS(const std::string& dir);
    void saveTagIndex(const std::string& dir) const;
    void loadTagIndex(const std::string& dir);
    void releaseSignMag();
    void releaseRedundantRawFp16();
    void ensureRawFp16() const;
    inline size_t rawNodeCount() const {
        const size_t D = static_cast<size_t>(prop_.dimension);
        if (!raw_flat_.empty()) return (D > 0) ? (raw_flat_.size() / D) : 0;
        if (has_raw_u8_ && raw_u8_dpad_ > 0) {
            return std::min(raw_u8_nsq_.size(), raw_s8_.size() / static_cast<size_t>(raw_u8_dpad_));
        }
        return 0;
    }
    bool hasRawStore() const { return !raw_flat_.empty() || has_raw_u8_; }

    bool hasMultiTier() const { return has_multi_tier_; }
    // True when the index metric is angular/cosine; affects seeding strategy.
    bool isAngular() const { return is_angular_; }
    // True when the index metric is raw InnerProduct (MIPS, distance = -dot(q, x)).
    bool isInnerProduct() const { return is_inner_product_; }
    // SRHT padded dimension (power-of-2 >= prop_.dimension; 0 -> raw dimension prop_.dimension).
    int dEff() const { return d_eff_ > 0 ? d_eff_ : prop_.dimension; }

    // Read-only view of the raw fp16 flat store [N × D]. Elements are IEEE 754 fp16;
    // decode per-component with fp16_to_float. Used by standalone benchmarks.
    // Returns nullptr when raw_flat_ is empty (index not yet constructed).
    const uint16_t* rawFlat() const { return raw_flat_.empty() ? nullptr : raw_flat_.data(); }
    // Replace raw_flat_ from a float32 source [n × d] (row-major, C-contiguous).
    void setRawFlat(const float* data, int n, int d);
    // Opt-in unscaled FP32 rerank store [n × d] (static build; 0 B when unused).
    enum class RawF32Metric : uint8_t { None = 0, InnerProduct = 1, Cosine = 2, L2 = 3 };
    void setRawF32(const float* data, size_t n, int d, RawF32Metric metric = RawF32Metric::InnerProduct);
    void appendRawF32Row(uint32_t new_id, const float* vec, int dim, RawF32Metric metric);
    bool hasRawF32() const noexcept {
        return !raw_f32_.empty() && raw_f32_dim_ > 0 && raw_f32_metric_ != RawF32Metric::None;
    }
    // Populate raw_s8_ + raw_u8_nsq_ directly from uint8 [n × d] (L2 only, no raw_flat_ allocation).
    void setRawU8(const uint8_t* data, size_t n, int d, int n_threads = 0);
    bool hasRawU8() const noexcept { return has_raw_u8_; }
    bool hasRawU8Only() const noexcept { return raw_flat_.empty() && has_raw_u8_; }
    int rawU8Dpad() const noexcept { return raw_u8_dpad_; }
    const int8_t* rawS8Data() const noexcept { return raw_s8_.empty() ? nullptr : raw_s8_.data(); }
    const int32_t* rawU8NsqData() const noexcept { return raw_u8_nsq_.empty() ? nullptr : raw_u8_nsq_.data(); }
    // Saves aqindex even when sign_mag_data_ was released (buildUint8/beginBuild) without permanently keeping it.
    void saveCompatible(const std::string& path);
    // Returns the internal→external ID mapping set by reorderForLocality().
    // id_to_external_[internal_id] == original_data_index.
    // Empty when no reorder was applied (internal ID == external ID).
    const std::vector<uint32_t>& idToExternal() const { return id_to_external_; }
    // Input vector dimension (prop_.dimension).
    int dim() const { return prop_.dimension; }
    // Read/write access to the property bag; use prop().k_clusters = N before
    // calling buildMultiTier() to rebuild with a different cluster count.
    Property& prop() { return prop_; }

    // Permute node IDs to improve walk cache-locality. Simultaneously remaps: CSR
    // adjacency, SQ4U records, raw_flat_, optional sidecars, entry_points_, and id_to_external_.
    // Recall is bit-identical after reordering — only the memory access pattern changes.
    // Call before saveMultiTier() so the persisted layout is already locality-optimal.
    //   BFS    : breadth-first from entry points. Simple and effective baseline.
    //   GORDER : greedy window-based neighbor co-occurrence order (Coleman NeurIPS 2022).
    //            Maximizes the number of shared-neighbor pairs within a sliding window,
    //            which maximizes L1/L2 hit rate for the beam's neighbor-code loads.
    enum class ReorderMode { BFS, GORDER };
    void reorderForLocality(ReorderMode mode = ReorderMode::BFS);

    // Rebuild graph edges using the index's own beam search for candidate generation.
    // For each node, search() produces k_search candidates which are then α-RNG pruned
    // and written as the node's new adjacency list. `gamma` is retained for ABI compatibility.
    // Requires has_multi_tier_ == true.
    // new_alpha < 0 : keep prop_.alpha unchanged.
    // new_max_edges < 0: keep prop_.max_edges unchanged.
    void rebuildGraphSelf(int k_search = 40, float gamma = 0.30f, int n_threads = 16, float new_alpha = -1.0f,
                          int new_max_edges = -1);

    // Rebuild graph edges using brute-force intra-cluster scoring (raw fp16)
    // plus cross-cluster edges. Requires has_multi_tier_ == true.
    void rebuildGraphBruteForce(int k_neighbors = 64, int n_threads = 16, float new_alpha = -1.0f,
                                int new_max_edges = -1, int k_cross = 0, int n_check = 0);

    // Scan raw_flat_ for zero-norm entries and set tombstones on those nodes.
    // Repairs indices built by older code that failed to call remove() on deleted entries.
    // Returns the number of newly tombstoned nodes (0 if the index is healthy).
    int fixHoleTombstones();

    // Bulk-replace the graph adjacency with an external neighbor list keyed by
    // ArcFlare internal node id. adj.size() must equal graph_->size().
    // Invalidates derived overlays (e.g. SQ4U colocation); node stores, SRHT, and id_to_external_
    // are left untouched.
    void replaceGraphEdges(const std::vector<std::vector<uint32_t>>& adj);

    // OOD-aware bipartite co-occurrence edge injection (call after buildHnswGraph and before reorderForLocality).
    // Preserves HnswUpper while enriching level-0 edges for OOD query hubs.
    void injectOodEdges(const int32_t* learn_nbrs, size_t n_learn, int k_nbrs, int k_use = 24, int max_extra_deg = 24,
                        int max_total_deg = 96);
    void injectOodBridgeEdges(const float* learn_data, const int32_t* learn_nbrs, size_t n_learn, int k_nbrs,
                              int ef_bridge = 24, int max_extra_deg = 0, int max_total_deg = 0);

    // Optional HNSW upper layers in ArcFlare internal ids (see HnswUpper.hpp). Attach AFTER the
    // final graph/id layout. Persisted by
    // saveMultiTier() as the optional sidecar mt_hnsw_upper.bin; replaceGraphEdges/rebuildGraph* drop it,
    // reorderForLocality remaps it. Used only when SearchParameters::hnsw_seed is set.
    bool hasHnswUpper() const { return !hnsw_upper_.empty(); }
    // Opt-in SQ4U store present (buildSQ4U() / mt_sq4u.bin). Used by SearchParameters::sq4u.
    bool hasSQ4U() const { return has_sq4u_ && sq4u_stride_ > 0 && !sq4u_rec_.empty(); }

    void setColocRamCapBytes(size_t bytes) noexcept { coloc_ram_cap_bytes_ = bytes; }
    size_t colocRamCapBytes() const noexcept { return coloc_ram_cap_bytes_; }
    void buildMedoidRouter(int k_clusters);
    void buildOodQueryRouter(const float* learn_data, size_t n_learn, const int32_t* learn_nbrs, int k_nbrs,
                             int k_clusters = 256, int seeds_per_cluster = 4);
    bool hasMedoidRouter() const noexcept { return !medoid_router_.empty(); }
    const HnswUpper& hnswUpper() const { return hnsw_upper_; }
    // Native upper layers built from this index's own fp16 vectors, levels drawn
    // with P(level>=1)=1/M, ef_construction beam + diversity selection, deterministic given the params. Replaces
    // any existing hierarchy and returns the number of upper nodes. Call after
    // buildMultiTier()/graph build, before or after reorderForLocality(). A native hierarchy is then maintained
    // by insert()/insertBatch() (promoted nodes are linked in) and remove() (an upper node is unlinked and its
    // in-neighbours re-connected locally; the entry is repaired deterministically). Throws on an empty/IP-metric index
    // or invalid params.
    size_t buildNativeUpper(const HnswUpper::NativeParams& p = {});
    // Writes ONLY <dir>/mt_hnsw_upper.bin (saveMultiTier() writes it too). No-op/removal if there is no hierarchy.
    void saveHnswUpper(const std::string& dir) const;
    void setHnswUpper(HnswUpper&& u) {
        hnsw_upper_ = std::move(u);
        hnsw_upper_.invalidateDense();
        upper_has_tombstones_ = false;
        if (!hnsw_upper_.native && graph_ && graph_->hasTombstones()) {
            for (uint32_t id = 0; id < hnsw_upper_.off.size(); ++id) {
                if (hnsw_upper_.off[id] != HnswUpper::kNone && graph_->isTombstone(id)) {
                    upper_has_tombstones_ = true;
                    break;
                }
            }
        }
        upper_sq4u_once_ = std::make_unique<std::once_flag>();
        upper_sq4u_codes_.clear();
        upper_pdsq8_once_ = std::make_unique<std::once_flag>();
        upper_pdsq8_codes_.clear();
    }

private:
    // Native HnswUpper maintenance; all require the exclusive graph lock and are no-ops unless hnsw_upper_.native.
    void maintainUpperInsert(uint32_t first_id, uint32_t count);
    void maintainUpperRemove(uint32_t id);
    void invalidateUpperCaches();

    std::vector<SearchResult> searchImpl(const std::vector<float>& query, const SearchParameters& params,
                                         SearchContext& ctx, bool acquire_graph_lock) const;
    struct PreQuantU8 {
        const uint8_t* ptr;
        int32_t nsq;
        int32_t sum128;
        int dpad_eff;
    };
    void searchImplFlat(const float* query, int qdim, const SearchParameters& params, SearchContext& ctx,
                        bool acquire_graph_lock, uint32_t* flat_ids, float* flat_dists,
                        const float* preproj_sq4u = nullptr, const PreQuantU8* pre_qu8 = nullptr) const;
    void searchImplFlatSlow(const float* query, int qdim, const SearchParameters& params, SearchContext& ctx,
                            bool want_sq4u, uint32_t* flat_ids, float* flat_dists, const float* preproj_sq4u,
                            const PreQuantU8* pre_qu8) const;
    struct DirectCand {
        float dist;
        uint32_t id;
    };
    size_t rerankDirectPoolU8(const uint32_t* ids_buf, size_t valid_n, const uint8_t* q_u8_ptr, int32_t q_u8_nsq,
                              int32_t q_u8_sum128, int u8_dpad_eff, DirectCand* cands, int k_out) const;
    size_t rerankDirectPoolFp16(const uint32_t* ids_buf, size_t valid_n, const float* q_ptr, int Draw, int Draw_rr,
                                DirectCand* cands, int k_out) const;
    void finalizeInterleavedSlot(const float* q_ptr, int Draw, const SearchParameters& params, SearchContext& ctx,
                                 bool use_fp16_beam, bool q_u8_ok, int32_t q_u8_nsq, int32_t q_u8_sum128,
                                 uint32_t* flat_ids, float* flat_dists, int q_u8_dpad_eff = -1,
                                 const uint8_t* q_u8_override = nullptr, bool use_ilp = false) const;
    void rerankRawExactPool(const float* q_ptr, int Draw, int k_out, std::vector<std::pair<float, uint32_t>>& results,
                            const uint8_t* q_u8, bool q_u8_ok, int32_t q_u8_nsq, int32_t q_u8_sum128, int u8_dpad_eff,
                            std::vector<SearchResult>& final_results, bool pre_sorted = false) const;
    template <int G, int STRIDE, bool COLOC, bool HAS_DYN = false, bool USE_TERM_EPS = false>
    void runBatchSq4uInterleaved(const float* queries, int nq, int dim, const SearchParameters& params, int nt,
                                 uint32_t* out_ids, float* out_dists, bool can_preproj_sq4u) const;
    template <int G, bool USE_TERM_EPS = false>
    void runBatchSq4uInterleavedDyn(const float* queries, int nq, int dim, const SearchParameters& params, int nt,
                                    uint32_t* out_ids, float* out_dists, bool can_preproj_sq4u) const;
    void searchBatchExactFlat(const float* queries, int nq, int dim, const SearchParameters& params, int n_threads,
                              uint32_t* out_ids, float* out_dists) const;
    template <int G, bool HAS_DYN = false, int PD_DMAIN_T = 0, bool USE_TERM_EPS = false>
    void runBatchPdsq8Interleaved(const float* queries, int nq, int dim, const SearchParameters& params, int nt,
                                  uint32_t* out_ids, float* out_dists) const;
    bool runPdsq8DirectOne(const float* query, int dim, const SearchParameters& params, SearchContext& ctx,
                           uint32_t* flat_ids, float* flat_dists) const;
    void searchRaBitQImpl(const float* query, int qdim, const SearchParameters& params, SearchContext& ctx,
                          bool acquire_lock, uint32_t* flat_ids, float* flat_dists) const;
    template <int STRIDE, bool COLOC, bool USE_TERM_EPS = false>
    bool runSq4uDirectOne1TImpl(const float* query, int dim, const SearchParameters& params, SearchContext& ctx,
                                uint32_t* flat_ids, float* flat_dists, const float* preproj_sq4u = nullptr,
                                const PreQuantU8* pre_qu8 = nullptr) const;
    bool runSq4uDirectOne1T(const float* query, int dim, const SearchParameters& params, SearchContext& ctx,
                            uint32_t* flat_ids, float* flat_dists, const float* preproj_sq4u = nullptr,
                            const PreQuantU8* pre_qu8 = nullptr) const;
    template <int STRIDE, bool COLOC, class TestPassFn>
    void searchFilteredSq4uImpl(const float* query, int dim, int regime, size_t s_live, double sel,
                                const SearchParameters& params, SearchContext& ctx, FilteredSearchScratch& scratch,
                                const TestPassFn& test_pass, bool on_the_fly_bitmask, const uint64_t* allow,
                                bool map_ext, uint32_t* out_ids, float* out_dists, const uint32_t* seed_ids = nullptr,
                                size_t n_seed_ids = 0, const uint64_t* pf_sig_base = nullptr) const;
    void runBatchPdsq8Direct(const float* queries, int nq, int dim, const SearchParameters& params, int nt,
                             uint32_t* out_ids, float* out_dists) const;

    // Exact raw uint8 shifted-int8 store (for integer [0, 255] L2 datasets, e.g. MNIST/FMNIST).
    void ensureRawU8() const;
    mutable std::unique_ptr<std::once_flag> raw_u8_once_{std::make_unique<std::once_flag>()};
    mutable bool has_raw_u8_ = false;
    mutable int raw_u8_dpad_ = 0;
    mutable std::vector<int8_t, AlignedAlloc<int8_t, 64>> raw_s8_;
    mutable std::vector<int32_t, AlignedAlloc<int32_t, 64>> raw_u8_nsq_;
    mutable std::vector<uint32_t> raw_u8_perm_;
    // Per-dim zero-metadata SQ8 (uint8[d_main]) store for angular FP16 datasets (e.g. lastfm-64-dot).
    void ensureRawPerDimU8() const;
    mutable std::unique_ptr<std::once_flag> raw_pdsq8_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> raw_pdsq8_codes_;
    mutable std::vector<float> raw_pdsq8_lo_;
    mutable std::vector<float> raw_pdsq8_step_;
    mutable std::vector<float> raw_pdsq8_inv_step_;
    mutable int raw_pdsq8_dmain_ = 0;
    inline void resetRawPerDimU8() const {
        raw_pdsq8_once_ = std::make_unique<std::once_flag>();
        freeVecMem(raw_pdsq8_codes_);
        freeVecMem(raw_pdsq8_lo_);
        freeVecMem(raw_pdsq8_step_);
        freeVecMem(raw_pdsq8_inv_step_);
        raw_pdsq8_dmain_ = 0;
        upper_pdsq8_once_ = std::make_unique<std::once_flag>();
        freeVecMem(upper_pdsq8_codes_);
    }

    // insert()/insertBatch(), exclusive lock held, raw_flat_ already holds rows [first, first+count): appends those
    // rows to the raw u8 store when it is built and every row is integer in [0, 255] (same perm and padding as
    // ensureRawU8), else resetRawU8() so the next search rebuilds it lazily. Keeps a search after an insert O(1)
    // instead of O(N).
    template <typename Vec> static inline void freeVecMem(Vec& v) { Vec().swap(v); }
    void appendRawU8(size_t first, size_t count);
    void appendRawU8FromFloat(size_t first, size_t count, const float* flat);
    void appendRawPerDimU8FromFloat(size_t first, size_t count, const float* flat);

    inline void resetRawU8() const {
        raw_u8_once_ = std::make_unique<std::once_flag>();
        has_raw_u8_ = false;
        raw_u8_dpad_ = 0;
        freeVecMem(raw_s8_);
        freeVecMem(raw_u8_nsq_);
        freeVecMem(raw_u8_perm_);
        resetSq4uProjI8();
        resetRawPerDimU8();
    }

    inline void resetSq4uProjI8() const {
        sq4u_proj_i8_once_ = std::make_unique<std::once_flag>();
        freeVecMem(sq4u_proj_i8_);
        freeVecMem(sq4u_proj_i8_tiled_);
        freeVecMem(sq4u_proj_row_scale_);
        freeVecMem(sq4u_proj_row_bias_);
        sq4u_proj_col_once_ = std::make_unique<std::once_flag>();
        freeVecMem(sq4u_proj_col_f32_);
        sq4u_proj_cpad_ = 0;
        sq4u_proj_uses_u8_perm_ = false;
    }

    inline void invalidateClusterTables() const {
        sq4u_nbr_once_ = std::make_unique<std::once_flag>();
        freeVecMem(sq4u_nbr_blocks_);
        pdsq8_nbr_once_ = std::make_unique<std::once_flag>();
        freeVecMem(pdsq8_nbr_blocks_);
        upper_sq4u_once_ = std::make_unique<std::once_flag>();
        freeVecMem(upper_sq4u_codes_);
        upper_pdsq8_once_ = std::make_unique<std::once_flag>();
        upper_pdsq8_codes_.clear();
        if (!raw_flat_.empty() || !has_raw_u8_) {
            resetRawU8();
        } else {
            // Keep raw_s8_/raw_u8_nsq_ intact when they are the sole raw vector store.
            resetSq4uProjI8();
            resetRawPerDimU8();
        }
    }

    // Concurrency model:
    //   graph_->mutex() (std::shared_mutex) guards: graph_, raw_flat_, entry_points_
    //   Shared lock held by: search(), searchBatch(), size(), insert()'s candidate search (snapshot phase)
    //   Unique lock held by: insert()'s commit, remove(), rebuild()
    //   No lock: save() — caller must ensure no concurrent mutations

    // Build-time invariant parameters. Read by both insert and search paths.
    Property prop_;
    // 2-plane sign/magnitude quantizer. Encodes every inserted vector into Tier-1 bits.
    SignQuantizer bq_;
    // Structure-of-arrays graph: sign bit planes + CSR adjacency (+ optional paged adjacency / overflow).
    std::unique_ptr<SoAGraph> graph_;
    // α-Relative Neighborhood Graph pruner used by insert() to cap out-degree at max_edges.
    AlphaRNGPruner pruner_;
    // Beam searcher configured with gamma_enq and gamma_term thresholds from prop_.
    BeamSearcher searcher_;
    // k-means++-style diverse set of entry nodes for the beam search. Covers distinct
    // spatial regions so each search begins near the answer's neighborhood.
    std::vector<uint32_t> entry_points_;
    // Flat fp16-packed exact vectors [N × D] for final squared-L2 reranking.
    // Indexed as raw_flat_[node_id * D .. (node_id+1)*D - 1].
    mutable std::vector<uint16_t, AlignedAlloc<uint16_t, 64>> raw_flat_;
    // Opt-in unscaled FP32 exact rerank store [N × raw_f32_dim_] (empty when unused).
    mutable std::vector<float, AlignedAlloc<float, 64>> raw_f32_;
    int raw_f32_dim_ = 0;
    RawF32Metric raw_f32_metric_ = RawF32Metric::None;
    // Internal→insertion-order ID map set by reorderForLocality(). Empty = identity
    // (no reorder applied). Serialized with save() so loaded indices still report
    // the original insertion IDs in search results.
    std::vector<uint32_t> id_to_external_;

    // Per-thread search scratch pool. unique_ptr keeps ArcFlareIndex movable
    // (SearchContextPool is non-copyable/movable). mutable: search() is const but
    // borrows from the pool. Internally mutex-guarded.
    mutable std::unique_ptr<SearchContextPool> ctx_pool_ = std::make_unique<SearchContextPool>();

    // ---- Multi-tier state ----
    // All fields below are empty/false until loadMultiTier() (or buildMultiTier()) is called.
    bool has_multi_tier_ = false;
    bool is_angular_ = false;       // true when metric is Angular/Cosine
    bool is_inner_product_ = false; // true when metric is raw InnerProduct (MIPS)
    int d_eff_ = 0;                 // post-padding dimension; 0 = prop_.dimension
    // SRHT rotation applied to every query and to all stored vectors at buildMultiTier time.
    // Ensures input isotropy before quantization.
    std::unique_ptr<SRHT> srht_;
    HnswUpper hnsw_upper_; // Optional HNSW upper-layer seeding hierarchy (empty = absent)

    // SQ4U (opt-in; see Sq4u.hpp): meta-less global-scale 4-bit codes, sq4u_stride_ B/record.
    // Registered in AF_INDEX_PER_NODE_STORES, so rebuild()/reorderForLocality()/insert follow it.
    // Invalidated by buildMultiTier(); persisted as the optional mt_sq4u.bin.
    // Never built automatically on load.
    bool has_sq4u_ = false;
    int sq4u_stride_ = 0;
    int sq4u_dim_ = 0;
    bool has_sq4u_proj_ = false;
    float sq4u_step_ = 0.f;
    std::vector<float> sq4u_lo_;
    std::vector<float, AlignedAlloc<float, 64>> sq4u_proj_mat_;
    mutable std::unique_ptr<std::once_flag> sq4u_proj_i8_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<int8_t, AlignedAlloc<int8_t, 64>> sq4u_proj_i8_;
    mutable std::vector<int8_t, AlignedAlloc<int8_t, 64>> sq4u_proj_i8_tiled_;
    mutable std::vector<float> sq4u_proj_row_scale_;
    mutable std::vector<float> sq4u_proj_row_bias_;
    mutable std::unique_ptr<std::once_flag> sq4u_proj_col_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<float, AlignedAlloc<float, 64>> sq4u_proj_col_f32_;
    mutable int sq4u_proj_cpad_ = 0;
    mutable bool sq4u_proj_uses_u8_perm_ = false;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> sq4u_rec_;
    const uint8_t* sq4uAt(uint32_t id) const { return sq4u_rec_.data() + (size_t)id * sq4u_stride_; }
    void ensureSq4uProjI8() const;
    void ensureSq4uProjColF32() const;
    void sq4uProjectQuery(const float* q_in, float* out, const uint8_t* q_u8_exact = nullptr,
                          int q_u8_dpad_eff = -1) const;
    void sq4uProjectQueryBatch(const float* q_batch, int B, int qdim, float* out_batch, uint8_t* out_qu8 = nullptr,
                               uint8_t* out_qu8_ok = nullptr, int32_t* out_qu8_nsq = nullptr,
                               int32_t* out_qu8_sum128 = nullptr, int* out_qu8_dpad_eff = nullptr) const;
    void clearSQ4U() {
        has_sq4u_ = false;
        sq4u_stride_ = 0;
        sq4u_dim_ = 0;
        has_sq4u_proj_ = false;
        sq4u_step_ = 0.f;
        freeVecMem(sq4u_lo_);
        freeVecMem(sq4u_proj_mat_);
        freeVecMem(sq4u_rec_);
        resetSq4uProjI8();
        sq4u_nbr_once_ = std::make_unique<std::once_flag>();
        freeVecMem(sq4u_nbr_blocks_);
        pdsq8_nbr_once_ = std::make_unique<std::once_flag>();
        freeVecMem(pdsq8_nbr_blocks_);
        upper_sq4u_once_ = std::make_unique<std::once_flag>();
        freeVecMem(upper_sq4u_codes_);
    }
    // Co-located SQ4U neighbor blocks [edge_total * sq4u_stride_] for L1/L2 sequential beam scan.
    void ensureSq4uNbrBlocks() const;
    mutable std::unique_ptr<std::once_flag> sq4u_nbr_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> sq4u_nbr_blocks_;
    // Opt-in co-located PerDimSQ8 neighbor blocks [edge_total * raw_pdsq8_dmain_] for SBV sequential beam scan.
    void ensurePdsq8NbrBlocks() const;
    mutable std::unique_ptr<std::once_flag> pdsq8_nbr_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> pdsq8_nbr_blocks_;
    // Compact L2-resident code tables for HNSW upper-layer nodes [n_upper * stride].
    void ensureUpperSq4uCodes() const;
    void ensureUpperPdsq8Codes() const;
    mutable std::unique_ptr<std::once_flag> upper_sq4u_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> upper_sq4u_codes_;
    mutable std::unique_ptr<std::once_flag> upper_pdsq8_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> upper_pdsq8_codes_;
    bool upper_has_tombstones_{false};

    float sq4uDist1Base(const uint8_t* base, uint32_t id, const int8_t* qperm, int32_t qq2) const {
        return sq4u::dist_from_S(sq4u::S_kernel(base + static_cast<size_t>(id) * sq4u_stride_, qperm, sq4u_stride_),
                                 qq2, sq4u_step_);
    }
    float sq4uDist1(uint32_t id, const int8_t* qperm, int32_t qq2) const {
        return sq4uDist1Base(sq4u_rec_.data(), id, qperm, qq2);
    }
    // 4-way interleaved kernel over n ids with scalar tail, parameterized by record table base.
    void sq4uDistNBase(const uint8_t* base, const uint32_t* ids, int n, const int8_t* qperm, int32_t qq2,
                       float* out) const {
        int k = 0;
        const size_t st = static_cast<size_t>(sq4u_stride_);
#if defined(__AVX2__)
        const float h = sq4u_step_ * 0.5f;
        const __m128 vh2 = _mm_set1_ps(h * h);
        const __m128i vqq2 = _mm_set1_epi32(qq2);
        for (; k + 4 <= n; k += 4) {
            alignas(16) int32_t s4[4];
            sq4u::S4x_kernel(base + static_cast<size_t>(ids[k]) * st, base + static_cast<size_t>(ids[k + 1]) * st,
                             base + static_cast<size_t>(ids[k + 2]) * st, base + static_cast<size_t>(ids[k + 3]) * st,
                             qperm, sq4u_stride_, s4);
            const __m128i vs = _mm_load_si128(reinterpret_cast<const __m128i*>(s4));
            const __m128i arg = _mm_add_epi32(vqq2, _mm_slli_epi32(vs, 2));
            _mm_storeu_ps(out + k, _mm_mul_ps(vh2, _mm_cvtepi32_ps(arg)));
        }
#else
        for (; k + 4 <= n; k += 4) {
            int32_t s4[4];
            sq4u::S4x_kernel(base + static_cast<size_t>(ids[k]) * st, base + static_cast<size_t>(ids[k + 1]) * st,
                             base + static_cast<size_t>(ids[k + 2]) * st, base + static_cast<size_t>(ids[k + 3]) * st,
                             qperm, sq4u_stride_, s4);
            for (int j = 0; j < 4; ++j) out[k + j] = sq4u::dist_from_S(s4[j], qq2, sq4u_step_);
        }
#endif
        for (; k < n; ++k) out[k] = sq4uDist1Base(base, ids[k], qperm, qq2);
    }
    void sq4uDistN(const uint32_t* ids, int n, const int8_t* qperm, int32_t qq2, float* out) const {
        sq4uDistNBase(sq4u_rec_.data(), ids, n, qperm, qq2, out);
    }

    bool insert_sq4u_cand_ = false;
    int insert_sq4u_ef_ = 0;
    bool fast_dynamic_ = false;
    struct PagedDynState {
        bool slot_reuse = false;
        uint32_t next_ext_id = 0;
        mutable EpochManager epoch_mgr;
        std::atomic<uint32_t> node_count{0};
        std::atomic<const uint8_t*> sq4u_ptr{nullptr};
        std::atomic<const uint16_t*> raw_ptr{nullptr};
        std::atomic<const uint32_t*> slot_to_ext_ptr{nullptr};
        mutable std::mutex write_mtx;
        std::vector<uint32_t> free_slots;
        ankerl::unordered_dense::map<uint32_t, uint32_t> ext_to_slot;
        std::vector<uint32_t> slot_to_ext;
    };
    mutable std::unique_ptr<PagedDynState> paged_state_;
    struct Phase3State;
    mutable std::shared_ptr<Phase3State> p3_state_;
    size_t coloc_ram_cap_bytes_ = 0;
    QuantizedMedoidRouter medoid_router_;

    void pagedEnsureCapacity(size_t needed_nodes);
    uint32_t insertPagedCommit(InsertPlan& plan, uint32_t* fixed_ext_id = nullptr, bool already_locked = false);
    void removePaged(uint32_t id);
    template <class AliveFn, class PrefetchRowFn, class Dist1Fn, class DistNFn, class PrefetchAdjFn, class ExpandFn>
    bool sq4uInsertCandidatesImpl(const HnswUpper* upper, const uint16_t* row, uint32_t limit, int ef, AliveFn&& alive,
                                  PrefetchRowFn&& prefetch_row, Dist1Fn&& d1, DistNFn&& dN,
                                  PrefetchAdjFn&& prefetch_adj, ExpandFn&& expand, std::vector<uint32_t>& out,
                                  std::vector<float>* out_dists) const;
    bool sq4uInsertCandidatesPaged(const uint16_t* row, uint32_t limit, int ef, std::vector<uint32_t>& out,
                                   std::vector<float>* out_dists = nullptr) const;
    void searchPagedImpl(const float* query, int qdim, const SearchParameters& params, SearchContext& ctx,
                         uint32_t* flat_ids, float* flat_dists) const;

public:
    // Direct constructor used by load() and unit tests.
    // raw_flat must be fp16-packed [N × D], matching the layout of raw_flat_.
    ArcFlareIndex(Property prop, SignQuantizer bq, std::unique_ptr<SoAGraph> graph, std::vector<uint32_t> eps,
                  std::vector<uint16_t> raw_flat);

private:
    // Choose n diverse entry points from the graph using a k-means++-style
    // greedy farthest-first selection (by sign distance). Deterministic given seed.
    void prepareSq4uQueryFloat(const float* q_f32, std::vector<int8_t, AlignedAlloc<int8_t, 64>>& qbuf,
                               int32_t& qq2) const;
    void prepareSq4uQueryFp16(const uint16_t* row_fp16, std::vector<int8_t, AlignedAlloc<int8_t, 64>>& qbuf,
                              int32_t& qq2) const;
    float evalExactStoreDist(const float* q_ptr, uint32_t id, const uint16_t* raw_override = nullptr) const noexcept;
    template <class FirstLiveNbrFn, class IsTombFn>
    void repairEntryPointsOnRemove(uint32_t removed_id, FirstLiveNbrFn&& first_live_nbr, IsTombFn&& is_tomb);
    template <class ReadDimFn> void appendRawU8Impl(size_t first, size_t count, ReadDimFn&& read_dim);
    template <class ReadDimFn> void appendRawPerDimU8Impl(size_t first, size_t count, ReadDimFn&& read_dim);
    int resolveSearchThreads(int n_threads) const noexcept;
    float evalRawS8Float(uint32_t id, const float* q_ptr) const;
    float rawDistRowNode(const uint16_t* row, uint32_t id) const;
    float rawDistNodes(uint32_t v, uint32_t u) const;
    void appendRawPerDimU8(size_t first, size_t count);

    static std::vector<uint32_t> selectEntryPoints(const SoAGraph& graph, int n, uint32_t seed = 42);
    void syncRaBitQAfterReorder();
    void ensureExtToInternal() const;
    uint32_t next_external_id_ = 0;
    mutable std::vector<uint32_t> ext_to_internal_;
    mutable std::unique_ptr<std::mutex> ext_to_internal_mtx_{std::make_unique<std::mutex>()};

    struct TagIndexExt;
    struct TagIndex {
        size_t n_docs = 0;
        size_t n_tags = 0;
        std::vector<uint64_t> tag_off_;
        std::vector<uint32_t> tag_ids_;
        std::vector<uint32_t> doc_tag_off_;
        std::vector<uint32_t> doc_tags_;
        std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> node_tag_sig_;
        std::shared_ptr<TagIndexExt> ext_;

        static constexpr uint64_t tagSig(uint32_t tag) noexcept {
            uint64_t h1 = static_cast<uint64_t>(tag) * 0x9e3779b97f4a7c15ULL;
            uint64_t h2 = static_cast<uint64_t>(tag) * 0xbf58476d1ce4e5b9ULL;
            return (1ULL << ((h1 >> 58) & 63u)) | (1ULL << ((h2 >> 58) & 63u));
        }

        bool nodeHasTag(uint32_t iid, uint32_t tag, uint64_t sig) const noexcept {
            if ((node_tag_sig_[iid] & sig) != sig) return false;
            const uint32_t lo = doc_tag_off_[iid];
            const uint32_t hi = doc_tag_off_[iid + 1];
            for (uint32_t p = lo; p < hi; ++p) {
                if (doc_tags_[p] == tag) return true;
            }
            return false;
        }

        bool nodeHasAllTags(uint32_t iid, const uint32_t* tags, size_t nt, uint64_t qsig) const noexcept {
            if ((node_tag_sig_[iid] & qsig) != qsig) return false;
            const uint32_t lo = doc_tag_off_[iid];
            const uint32_t hi = doc_tag_off_[iid + 1];
            if (hi - lo < nt) return false;
            for (size_t i = 0; i < nt; ++i) {
                const uint32_t t = tags[i];
                bool found = false;
                for (uint32_t p = lo; p < hi; ++p) {
                    if (doc_tags_[p] == t) {
                        found = true;
                        break;
                    }
                }
                if (!found) return false;
            }
            return true;
        }

        struct TagSubGraph {
            uint32_t n = 0;
            uint32_t M = 0;
            uint32_t stride = 0;
            uint32_t entry = 0;
            const uint32_t* gids = nullptr;
            std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> adj;
        };
        std::vector<int32_t> tag_to_sub_;
        std::vector<TagSubGraph> subgraphs_;
    };
    std::unique_ptr<TagIndex> tag_index_;

    void buildTagSubGraphs(TagIndex& ti);
    void populateTagIndexExtBase(const TagIndex& ti, TagIndexExt& ext, bool can_sq4u) const;
    void appendRawF32RowLocked(uint32_t new_id, const float* vec, int dim, RawF32Metric metric);
    template <int STRIDE>
    void searchTagSubGraph1Tag(const TagIndex::TagSubGraph& sg, const float* query, int dim,
                               const SearchParameters& params, SearchContext& ctx, uint32_t* out_ids,
                               float* out_dists) const;
    template <int STRIDE, class TestPassFn>
    void searchTagSubGraphFiltered(const TagIndex::TagSubGraph& sg, const float* query, int dim,
                                   const SearchParameters& params, SearchContext& ctx, const TestPassFn& test_pass,
                                   const uint32_t* local_seeds, size_t n_local_seeds, const uint64_t* pf_sig_base,
                                   uint32_t* out_ids, float* out_dists) const;
};

} // namespace ArcFlare
