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
//   buildMultiTier() — SRHT rotation → KMeans cluster quantizer (k_clusters) →
//   4-bit RoutingPQ (K=16) codebook training → node centroid & code assignment →
//   SoAGraph packed neighbor-code blocks (with optional HnswUpper / SQ4U sidecars).
//   Persisted with saveMultiTier().
//
// Search flow (multi-tier path):
//   1. Optional HNSW upper-layer descent (`hnsw_seed`) or KMeans cluster probe
//   2. RoutingPQ / fp16 / perdim_sq8 / SQ4U beam search or ScanTier LUT16 scan
//   3. raw_flat_ (fp16) exact squared-L2 / IP rerank + external ID remap
//
// Search flow (basic path, no multi-tier):
//   sign-distance beam search → fp16 exact rerank.
//
// Persistence:
//   save() / load() : graph + BQ quantizer + entry points (single binary file)
//   saveMultiTier() / loadMultiTier() : all multi-tier state (SRHT, KMeans,
//     RoutingPQ codebook + per-node codes, HnswUpper, SQ4U) in a directory.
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
#include "arcflare/RoutingPQ.hpp"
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
        // KMeans cluster count for coarse quantizer. 0 = auto (select_k heuristic based
        // on N). >0 overrides the heuristic. Affects seeding quality vs build time.
        int k_clusters = 0;
        // Per-cluster seeding budget for beam warm-start (L2 mode): score up to this many
        // members of each probed cluster via RoutingPQ and enqueue as initial beam seeds.
        // Larger value → tighter initial d_k estimate, better recall, more seeding cost.
        int n_cluster_seeds = 32;
        ArcFlare::MetricType metric = ArcFlare::MetricType::L2;
    };

    // Return top-k results sorted by ascending exact distance (fp16 rerank).
    // Thread-safe: acquires shared lock. Uses the multi-tier beam path if has_multi_tier_,
    // otherwise falls back to sign-distance beam + fp16 exact rerank.
    std::vector<SearchResult> search(const std::vector<float>& query, int k) const;

    // Injected-params batch search. Forwards the caller's full SearchParameters, so
    // params.scan_reorder > 0 (+ hasRoutingPQ() + non-empty raw_flat_) reaches
    // searchScanTierBatch()'s partition-major batching; otherwise runs per-query search().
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
    // encodeNewNodeMultiTier() = prepareNodeEncoding() (read-only: centroid id, RoutingPQ codes, SQ4U record of one
    // fp16 row) + applyNodeEncoding() (grows and writes the per-node stores, exclusive lock). The prepared value stays
    // valid until a quantizer is rebuilt (struct_epoch_).
    struct NodeEncoding {
        bool valid = false, has_rpq = false, has_sq4u = false;
        uint32_t cid = 0;
        std::vector<uint8_t> rpq;
        float rpq_nsq = 0.f;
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
    // reorderForLocality, setRawFlat) or changes a quantizer (buildMultiTier, retrainKMeans, rebuildRoutingPQ,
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

    // Opt-in RaBitQ quantization tier (1-bit inline / 2-bit FastScan / 4-bit ExRaBitQ 1+3),
    // SymphonyQG dynamic updates, statistical error-bound pruning, and QuantizerRing.
    void buildRaBitQ(int bits = 2);  // Build RaBitQ store (bits in {1, 2, 4})
    bool hasRaBitQ() const noexcept; // True if a RaBitQ store is built and ready
    // Build transposed FastScan co-located RaBitQFS store (0 = auto bits/dim).
    void buildRaBitQFS(int bits = 0, int d_fs = 0, size_t ram_cap_bytes = 0, bool use_int8_proj = true);
    bool hasRaBitQFS() const noexcept;
    void enableSymphonyDynamic(bool on = true);   // Enable SymphonyQG dynamic mutable blocks (2-bit)
    void enableErrorBoundPruning(bool on = true); // Toggle distance error-bound rerank pruning
    void setRaBitQErrorScale(
        float c_err) noexcept;              // Error scale (default 2.1f; <= 0 uses deterministic Cauchy-Schwarz)
    void enableRaBitQColoc(bool on = true); // Co-locate 1-bit RaBitQ codes with level-0 CSR adjacency
    void migrateQuantizerPage(uint32_t page_id, const std::vector<float>& new_centroid);
    uint32_t quantizerPageGen(uint32_t page_id) const noexcept;
    std::vector<SearchResult> searchRaBitQ(const std::vector<float>& query, const SearchParameters& params,
                                           SearchContext& ctx) const;
    void searchBatchRaBitQ(const float* queries, int nq, int dim, const SearchParameters& params, int n_threads,
                           uint32_t* out_ids, float* out_dists) const;

    // Hybrid NVMe disk-backed exact rerank (mmap/MADV_WILLNEED)
    void enableMmapRawStore(const std::string& path); // Attach memory-mapped raw vector file for rerank
    bool hasDiskRawStore() const noexcept { return disk_raw_store_ != nullptr; }
    std::vector<SearchResult> searchDiskRerank(const std::vector<float>& query, const SearchParameters& params,
                                               SearchContext& ctx) const;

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

    // Build multi-tier structures from the current graph + raw_flat_ store.
    // SRHT rotation → KMeans → RoutingPQ (K=16).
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
    // When lazy_rpq_store is true and HNSW/SQ4U sidecars exist, RoutingPQ/cids buffers are
    // deferred until an RPQ/cluster-seeding/ScanTier/save/rebuild operation actually needs them.
    void loadMultiTier(const std::string& dir, bool lazy_rpq_store = false);
    inline void ensureRpqLoaded() const {
        if (rpq_deferred_) [[unlikely]]
            loadRpqDeferred();
    }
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
    // RoutingPQ subspace count (K=16, 4-bit). Legacy indices (meta_version < 4) store 0 -> infer dEff()/8.
    int routingPQM() const {
        return routing_pq_m_ > 0 ? routing_pq_m_ : (has_routing_pq_ ? std::max(1, dEff() / 8) : 0);
    }
    void setRoutingPQM(int m) {
        if (m < 0) throw std::invalid_argument("ArcFlareIndex::setRoutingPQM: m must be >= 0");
        routing_pq_m_ = m;
    }
    int routingPQDSub() const {
        if (routing_pq_d_sub_ > 0) return routing_pq_d_sub_;
        const int m = routingPQM();
        return (m > 0 && d_eff_ > 0) ? std::max(1, d_eff_ / m) : 8;
    }

    // ---- K=16 RoutingPQ for batch vpshufb routing ----
    // True when the K=16 RoutingPQ codebook is built and per-node codes are stored in
    // the SoAGraph contiguous neighbor-code store. Both are required for the vpshufb
    // batch scoring kernel. Built by buildMultiTier(); persisted by saveMultiTier().
    bool hasRoutingPQ() const { return has_routing_pq_ && graph_ && graph_->hasRoutingPQ(); }

    // Read-only view of the raw fp16 flat store [N × D]. Elements are IEEE 754 fp16;
    // decode per-component with fp16_to_float. Used by standalone benchmarks.
    // Returns nullptr when raw_flat_ is empty (index not yet constructed).
    const uint16_t* rawFlat() const { return raw_flat_.empty() ? nullptr : raw_flat_.data(); }
    // Replace raw_flat_ from a float32 source [n × d] (row-major, C-contiguous).
    void setRawFlat(const float* data, int n, int d);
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
    // adjacency, RoutingPQ neighbor-code store, per-node RoutingPQ codes and
    // norms, SQ4U records, raw_flat_, cluster_members_, entry_points_, and id_to_external_.
    // Recall is bit-identical after reordering — only the memory access pattern changes.
    // Call before saveMultiTier() so the persisted layout is already locality-optimal.
    //   BFS    : breadth-first from entry points. Simple and effective baseline.
    //   RCM    : reverse Cuthill-McKee (degree-ascending BFS, then reversed). Minimizes
    //            CSR bandwidth — optimal when beam hops follow a sparse band structure.
    //   GORDER : greedy window-based neighbor co-occurrence order (Coleman NeurIPS 2022).
    //            Maximizes the number of shared-neighbor pairs within a sliding window,
    //            which maximizes L1/L2 hit rate for the beam's neighbor-code loads.
    enum class ReorderMode { BFS, RCM, GORDER };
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

    // Re-train RoutingPQ codebook and re-encode all nodes with a new routing_pq_m.
    // KMeans and graph edges are unchanged. Applies BAPQ+SAQ consistently
    // (matching buildMultiTier) and recomputes SAQ for the new m.
    // Requires has_multi_tier_ == true. Pass 0 to keep current routing_pq_m_.
    // avq_threshold: NaN (default) = min-L2 codebook (historical). Finite T (e.g. 0.2)
    // = ScaNN score-aware anisotropic quantization (η=(d-1)T²/(1-T²), d=routingPQM*D_sub).
    // raw_space = true: skip SRHT/BAPQ/SAQ and encode padded raw vectors directly (D_sub = ceil(D/M)).
    void rebuildRoutingPQ(int new_routing_pq_m = 0, float avq_threshold = std::numeric_limits<float>::quiet_NaN(),
                          bool raw_space = false, bool residual = false);
    // Re-train KMeans centroids (spherical when is_angular_) and reassign live centroid IDs.
    void retrainKMeans(int new_k_clusters);

    // Bulk-replace the graph adjacency with an external neighbor list keyed by
    // ArcFlare internal node id. adj.size() must equal graph_->size().
    // Rebuilds edge-derived overlays (RoutingPQ packed neighbor blocks if active,
    // plus SQ4U colocation if active); node stores, KMeans/SRHT, and id_to_external_
    // are left untouched. Requires has_multi_tier_ == true to rebuild RPQ overlays.
    void replaceGraphEdges(const std::vector<std::vector<uint32_t>>& adj);

    // OOD-aware bipartite co-occurrence edge injection (call after buildHnswGraph and before reorderForLocality).
    // Preserves HnswUpper while enriching level-0 edges for OOD query hubs.
    void injectOodEdges(const int32_t* learn_nbrs, size_t n_learn, int k_nbrs, int k_use = 24, int max_extra_deg = 24,
                        int max_total_deg = 96);
    void injectOodBridgeEdges(const float* learn_data, const int32_t* learn_nbrs, size_t n_learn, int k_nbrs,
                              int ef_bridge = 24, int max_extra_deg = 0, int max_total_deg = 0);

    // Optional HNSW upper layers in ArcFlare internal ids (see HnswUpper.hpp). Attach AFTER the
    // final graph/id layout (graft_hnsw sets it right after replaceGraphEdges). Persisted by
    // saveMultiTier() as the optional sidecar mt_hnsw_upper.bin; replaceGraphEdges/rebuildGraph* drop it,
    // reorderForLocality remaps it. Used only when SearchParameters::hnsw_seed is set.
    bool hasHnswUpper() const { return !hnsw_upper_.empty(); }
    // SQ4U store present (opt-in; buildSQ4U() / mt_sq4u.bin). Used by SearchParameters::sq4u.
    bool hasSQ4U() const { return has_sq4u_ && sq4u_stride_ > 0 && !sq4u_rec_.empty(); }

    // Opt-in UINT7 per-dim affine quantization ([0, 127] in 64B-aligned uint8_t, stride % 64 == 0).
    void buildUint7();
    bool hasUint7() const noexcept { return has_uint7_ && uint7_stride_ > 0 && !uint7_codes_.empty(); }
    void setColocRamCapBytes(size_t bytes) noexcept { coloc_ram_cap_bytes_ = bytes; }
    size_t colocRamCapBytes() const noexcept { return coloc_ram_cap_bytes_; }
    void buildMedoidRouter(int k_clusters);
    void buildOodQueryRouter(const float* learn_data, size_t n_learn, const int32_t* learn_nbrs, int k_nbrs,
                             int k_clusters = 256, int seeds_per_cluster = 4);
    bool hasMedoidRouter() const noexcept { return !medoid_router_.empty(); }
    float evalUint7(const uint8_t* q_u7, uint32_t id) const noexcept;
    void searchUint7(const float* query, int dim, const SearchParameters& params, SearchContext& ctx, uint32_t* out_ids,
                     float* out_dists) const;
    void searchBatchUint7(const float* queries, int nq, int dim, const SearchParameters& params, int n_threads,
                          uint32_t* out_ids, float* out_dists) const;
    const HnswUpper& hnswUpper() const { return hnsw_upper_; }
    // Native upper layers built from this index's own fp16 vectors (no hnswlib), levels drawn
    // with P(level>=1)=1/M, ef_construction beam + diversity selection, deterministic given the params. Replaces
    // any existing hierarchy (graft or native) and returns the number of upper nodes. Call after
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

    // Partition-scan search mode. Defined in src/ScanTier.cpp.
    // Requires hasRoutingPQ() (dist-LUT + cluster_local_blocks_) and non-empty raw_flat_.
    // Dispatched from search() when params.scan_reorder > 0.
    // Implemented as the 3-phase composition of scanTierPrepare/scanTierScanPartition
    // (looped over ctx.probe_clusters)/scanTierFinalize below -- kept as its own entry point
    // since it is still used when batching isn't (e.g. single-query search() overloads, CLI).
    std::vector<SearchResult> searchScanTier(const std::vector<float>& query, const SearchParameters& params,
                                             SearchContext& ctx) const;

    // Per-query scan_tier setup.
    // Normalizes/pads/SRHT-rotates the query, selects+adaptive-trims the top-n_probe
    // partitions into ctx.probe_clusters, builds the dist-mode LUT16 (ctx.batch_lut/batch_ip),
    // and resets ctx.scored (the survivor heap) for a fresh query. Caller must have called
    // ensureClusterTables() and verified kmeans_/cluster_local_blocks_ are non-empty.
    void scanTierPrepare(const std::vector<float>& query, const SearchParameters& params, SearchContext& ctx) const;
    void scanTierPrepare(const float* query, int qdim, const SearchParameters& params, SearchContext& ctx) const;
    void scanTierPrepareNormRot(const float* query, int qdim, SearchContext& ctx) const;
    void scanTierPreparePostRoute(const SearchParameters& params, SearchContext& ctx) const;

    // Scans partition `cid`'s primary (cluster_local_blocks_[cid])
    // members, admitting survivors into ctx.scored via the dynamic-eps bounded max-heap
    // (capacity params.scan_reorder). Requires scanTierPrepare() to have already built
    // ctx.batch_lut/ctx.scored for this query. May be called for any subset/order of
    // partitions across any number of calls for the same query -- the (score,id) total-order
    // tie-break guarantees the final ctx.scored content is a pure function of the
    // SET of (query, partition) pairs scanned, independent of call order (required for
    // searchScanTierBatch's partition-major reordering below to stay bit-identical to the
    // per-query call order).
    void scanTierScanPartition(uint32_t cid, const SearchParameters& params, SearchContext& ctx) const;
    template <bool Prefetch>
    void scanTierScanPartitionImpl(uint32_t cid, const SearchParameters& params, SearchContext& ctx) const;
    void scanTierScanPartition2Q(uint32_t cid, const SearchParameters& params, SearchContext& ctx0,
                                 SearchContext& ctx1) const;
    void scanTierScanPartition4Q(uint32_t cid, const SearchParameters& params, SearchContext& ctx0, SearchContext& ctx1,
                                 SearchContext& ctx2, SearchContext& ctx3) const;

    // Finalizes a query after all its partitions have been scanned via
    // scanTierScanPartition -- id-sorts survivors, fp16-exact-reranks them
    // (SEED_PFAH-prefetched, 8x/4x/1x batched), partial_sort(k), and converts to
    // SearchResult (honoring id_to_external_). Consumes ctx.scored (left in an unspecified
    // but valid state; the next scanTierPrepare() call clears it before reuse).
    std::vector<SearchResult> scanTierFinalize(const SearchParameters& params, SearchContext& ctx) const;
    size_t scanTierFinalizeImpl(const SearchParameters& params, SearchContext& ctx) const;
    void scanTierFinalizeFlat(const SearchParameters& params, SearchContext& ctx, uint32_t* out_ids,
                              float* out_dists) const;

    // Partition-major batch scan_tier over a
    // chunk of `nq_chunk` queries (qs[0..nq_chunk) must each point to a contiguous prop_.
    // dimension()-length float buffer; ctxs/out must each have size >= nq_chunk). AVX2 builds
    // reorder the (query, partition) work so each touched partition is scanned once per
    // probing query consecutively (nearest-probe-rank-first order) instead of query-major,
    // trading per-query prepare/finalize interleaving for better LUT16/routing-PQ block
    // locality across queries sharing a cluster. Non-AVX2 builds fall back to nq_chunk
    // sequential single-query pipelines (scanTierPrepare -> scanTierScanPartition* ->
    // scanTierFinalize), not batched -- see the .cpp for why that tradeoff was accepted.
    // `ctxs` are expected to be thread-persistent (capacity preserved across calls, one per
    // OpenMP worker thread) -- see ArcFlareIndex::searchBatch(queries, params, n_threads).
    void searchScanTierBatch(const std::vector<const float*>& qs, int nq_chunk, const SearchParameters& params,
                             std::vector<SearchContext>& ctxs, std::vector<std::vector<SearchResult>>& out) const;
    void searchScanTierBatchGlobal(const std::vector<std::vector<float>>& queries, const SearchParameters& params,
                                   int n_threads, std::vector<std::vector<SearchResult>>& out) const;
    void searchScanTierBatchGlobalFlat(const float* queries, int nq, int dim, const SearchParameters& params,
                                       int n_threads, uint32_t* out_ids, float* out_dists) const;
    void searchScanTierBatchGlobalImpl(const float* flat_qs, int qdim, const std::vector<std::vector<float>>* vec_qs,
                                       int nq, const SearchParameters& params, int n_threads, uint32_t* out_ids,
                                       float* out_dists, std::vector<std::vector<SearchResult>>* out_vecs) const;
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
        sq4u_proj_cpad_ = 0;
        sq4u_proj_uses_u8_perm_ = false;
    }

    // Build cluster_members_ / cluster_neighbors_ / cluster_local_blocks_ exactly once
    // via cluster_members_once_. Called by both search() and searchScanTier().
    // Defined in src/ScanTier.cpp.
    void ensureClusterTables() const;
    void ensureClusterNeighbors(uint32_t K, int Dim) const;
    void ensureClusterLocalBlocks(uint32_t K) const;
    // Build 32-vector FastScan packed blocks lazily for ScanTier (AVX2+). Defined in src/ScanTier.cpp.
    void ensureScanBlocks32() const;
    // applyNodeEncoding(): puts node `new_id` (centroid `cid`) into the built cluster tables at its sorted position and
    // repacks the tail of its local blocks, which is exactly what ensureClusterTables() would produce, instead of
    // dropping the tables (an O(N) rebuild on the next search). Falls back to dropping them when something removed a
    // node since they were built. Defined in src/ScanTier.cpp.
    void extendClusterTables(uint32_t new_id, uint32_t cid);
    inline void invalidateClusterTables() const {
        cluster_members_once_ = std::make_unique<std::once_flag>();
        cluster_members_.clear();
        cluster_neighbors_.clear();
        cluster_local_blocks_.clear();
        scan_blocks32_once_ = std::make_unique<std::once_flag>();
        freeVecMem(scan_flat_blocks32_);
        scan_flat_off32_.clear();
        scan_flat_n32_.clear();
        sq4u_nbr_once_ = std::make_unique<std::once_flag>();
        freeVecMem(sq4u_nbr_blocks_);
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
        clearRpqRawCentroidCaches();
    }

    // Build the per-query uint8 batch LUT for the K=16 RoutingPQ from a prepared normalized/rotated query.
    // Returns ||q_rot||² for IP-mode L2² formula. If ip_out != nullptr, also writes the M×16 float table.
    float buildGlobalLUT16FromPrepared(const float* q_norm_padded, const float* q_rot, RoutingPQLUT& lut,
                                       SearchContext& ctx, float* ip_out = nullptr, bool dist_lut = false,
                                       bool negate_ip = false, int max_q = 255) const;

    // Concurrency model:
    //   graph_->mutex() (std::shared_mutex) guards: graph_, raw_flat_, entry_points_
    //   Shared lock held by: search(), searchBatch(), size(), insert()'s candidate search (snapshot phase)
    //   Unique lock held by: insert()'s commit, remove(), rebuild()
    //   No lock: save() — caller must ensure no concurrent mutations

    // Build-time invariant parameters. Read by both insert and search paths.
    Property prop_;
    // 2-plane sign/magnitude quantizer. Encodes every inserted vector into Tier-1 bits.
    SignQuantizer bq_;
    // Structure-of-arrays graph: sign bit planes + CSR adjacency + node_cids
    // + RoutingPQ contiguous neighbor-code blocks for cache-efficient batch scoring.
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
    // Coarse quantizer: k_clusters centroids in SRHT-rotated space. Provides n_probe
    // nearest clusters whose members seed the beam search.
    std::unique_ptr<KMeansCentering> kmeans_;

    // ---- K=16 RoutingPQ for batch vpshufb routing ----
    // K=16 is the exact size that fits in a single vpshufb shuffle table (16-entry lookup),
    // making per-neighbor scoring a single SIMD instruction per subspace.
    // Per-node 4-bit codes and reconstructed norms live in the SoAGraph contiguous
    // neighbor-code store, laid out by graph_->buildRoutingPQ() for sequential access
    // during the beam inner loop.
    bool has_routing_pq_ = false;
    // Number of subspaces for K=16 routing PQ (0 = auto during buildMultiTier).
    int routing_pq_m_ = 0;
    bool rpq_raw_space_ = false;
    bool rpq_residual_ = false;
    int routing_pq_d_sub_ = 0;
    // [K][D] cluster centroids in padded raw space (D = routingPQM * routing_pq_d_sub_)
    // when rpq_residual_ is enabled; persisted in mt_rpq_res.bin.
    std::vector<float> rpq_raw_centroids_;
    mutable std::vector<uint16_t> rpq_raw_centroids_fp16_;
    mutable std::vector<int8_t, AlignedAlloc<int8_t, 64>> rpq_raw_c_s8_;
    mutable std::vector<float> rpq_raw_c_scale_;
    mutable std::vector<int32_t> rpq_raw_c_sum128_;
    mutable int rpq_raw_c_dpad_ = 0;
    inline void clearRpqRawCentroidCaches() const {
        rpq_raw_centroids_fp16_.clear();
        rpq_raw_c_s8_.clear();
        rpq_raw_c_scale_.clear();
        rpq_raw_c_sum128_.clear();
        rpq_raw_c_dpad_ = 0;
    }
    // [routing_pq_m_][16][D_sub] row-major codebook (SRHT-rotated space).
    std::vector<float> routing_pq_codebook_;
    // [routing_pq_m_][D_sub][16] transposed for fast per-query LUT build.
    std::vector<float> routing_pq_codebook_T_;
    // [N × routing_pq_m_] per-node 4-bit codes used for single-node scoring in seed selection.
    // (Batch scoring in the beam loop uses the SoAGraph contiguous store instead.)
    std::vector<uint8_t> routing_pq_codes_;
    // [N] ||x_rpq||² per node (reconstructed from K=16 codes). Used with IP LUT mode to
    // assemble L2 = q_norm_sq + node_norm_sq - 2·IP; not needed in dist_lut mode.
    std::vector<float> routing_pq_norm_sq_;
    // BAPQ: d_eff_ indices sorted by descending per-dim variance. Applied to RoutingPQ
    // training and encoding so high-variance dimensions get their own dedicated subspaces.
    std::vector<int> bapq_perm_;
    // SAQ: per-subspace OPQ rotation matrices stored transposed (R^T).
    // Size = M_rpq × D_sub_rpq × D_sub_rpq. Apply as y = R_s^T × x per subspace.
    std::vector<float> saq_rots_;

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
    mutable int sq4u_proj_cpad_ = 0;
    mutable bool sq4u_proj_uses_u8_perm_ = false;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> sq4u_rec_;
    const uint8_t* sq4uAt(uint32_t id) const { return sq4u_rec_.data() + (size_t)id * sq4u_stride_; }
    void ensureSq4uProjI8() const;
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
        upper_sq4u_once_ = std::make_unique<std::once_flag>();
        freeVecMem(upper_sq4u_codes_);
        clearRpqRawCentroidCaches();
    }
    // Co-located SQ4U neighbor blocks [edge_total * sq4u_stride_] for L1/L2 sequential beam scan.
    void ensureSq4uNbrBlocks() const;
    mutable std::unique_ptr<std::once_flag> sq4u_nbr_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> sq4u_nbr_blocks_;
    // Compact L2-resident code tables for HNSW upper-layer nodes [n_upper * stride].
    void ensureUpperSq4uCodes() const;
    void ensureUpperPdsq8Codes() const;
    mutable std::unique_ptr<std::once_flag> upper_sq4u_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> upper_sq4u_codes_;
    mutable std::unique_ptr<std::once_flag> upper_pdsq8_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> upper_pdsq8_codes_;
    bool upper_has_tombstones_{false};

    // Opt-in UINT7 per-dim affine store ([0, 127] in 64B-aligned uint8_t, stride % 64 == 0).
    bool has_uint7_ = false;
    int uint7_stride_ = 0;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> uint7_codes_;
    std::vector<float> uint7_min_;
    std::vector<float> uint7_scale_;
    std::vector<float> uint7_inv_scale_;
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

    __attribute__((always_inline)) inline float routingPQSumTable(uint32_t node_id, const float* table) const {
        const int M_PQ = routingPQM();
        const uint8_t* codes = routing_pq_codes_.data() + static_cast<size_t>(node_id) * M_PQ;
        float acc = 0.f;
#if defined(__AVX2__)
        {
            int s = 0;
            const __m256i vstep =
                _mm256_mullo_epi32(_mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0), _mm256_set1_epi32(ROUTING_PQ_K));
            __m256 vacc = _mm256_setzero_ps();
            for (; s + 8 <= M_PQ; s += 8) {
                __m256i vbase = _mm256_add_epi32(_mm256_set1_epi32(s * ROUTING_PQ_K), vstep);
                __m256i vidx = _mm256_add_epi32(
                    vbase, _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + s))));
                vacc = _mm256_add_ps(vacc, _mm256_i32gather_ps(table, vidx, 4));
            }
            acc = hsum_ps_avx2(vacc);
            {
                const __m128i vstep4 = _mm_mullo_epi32(_mm_set_epi32(3, 2, 1, 0), _mm_set1_epi32(ROUTING_PQ_K));
                for (; s + 4 <= M_PQ; s += 4) {
                    __m128i vbase = _mm_add_epi32(_mm_set1_epi32(s * ROUTING_PQ_K), vstep4);
                    int raw4;
                    std::memcpy(&raw4, codes + s, 4);
                    __m128i vidx = _mm_add_epi32(vbase, _mm_cvtepu8_epi32(_mm_cvtsi32_si128(raw4)));
                    acc += hsum_ps_sse(_mm_i32gather_ps(table, vidx, 4));
                }
            }
            for (; s < M_PQ; ++s) acc += table[static_cast<size_t>(s) * ROUTING_PQ_K + codes[s]];
        }
#else
        for (int s = 0; s < M_PQ; ++s) acc += table[static_cast<size_t>(s) * ROUTING_PQ_K + codes[s]];
#endif
        return acc;
    }

    // Approximate squared-L2 via single-node K=16 RoutingPQ scoring (IP LUT mode).
    float routingPQDist(uint32_t node_id, const float* ip_table, float q_norm_sq) const {
        const float ip = routingPQSumTable(node_id, ip_table);
        if (is_inner_product_) [[unlikely]]
            return -ip;
        return q_norm_sq + routing_pq_norm_sq_[node_id] - 2.0f * ip;
    }

    // Approximate squared-L2 via single-node K=16 RoutingPQ scoring (dist LUT mode).
    float routingPQDistL2(uint32_t node_id, const float* dist_table) const {
        return routingPQSumTable(node_id, dist_table);
    }

    // Inverted cluster lists and cluster adjacency, built lazily on the first search call
    // via std::call_once. Held behind unique_ptr so ArcFlareIndex stays movable
    // (std::once_flag is neither copyable nor movable).
    mutable std::unique_ptr<std::once_flag> cluster_members_once_{std::make_unique<std::once_flag>()};
    // cluster_members_[c] = sorted list of node IDs assigned to cluster c. Used by the
    // cluster seeding step to enumerate candidate beam seeds for each probed cluster.
    mutable std::vector<std::vector<uint32_t>> cluster_members_;
    // graph_->tombstoneGen() when cluster_members_ was built (members exclude tombstoned nodes).
    mutable uint64_t cluster_tables_tomb_gen_ = 0;
    // cluster_neighbors_[c] = nearby cluster IDs for cluster c (precomputed inter-cluster
    // graph). Enables 2-level KMeans probe: check clusters adjacent to the top match.
    mutable std::vector<std::vector<uint32_t>> cluster_neighbors_;
    // cluster_local_blocks_[c] = routing PQ codes of cluster c's members packed in
    // gpq4_pack_block format: ceil(|members|/16) contiguous blocks of ((M+1)/2)*16 bytes.
    // Built alongside cluster_members_ when has_routing_pq_ is true.
    // Enables 16-at-a-time vpshufb batch scoring in seeding (vs scalar random access).
    mutable std::vector<std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>> cluster_local_blocks_;

    // 32-vector FastScan flat hugepage-aligned arena built lazily for ScanTier (AVX2+).
    mutable std::unique_ptr<std::once_flag> scan_blocks32_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> scan_flat_blocks32_;
    mutable std::vector<size_t> scan_flat_off32_;
    mutable std::vector<int> scan_flat_n32_;

    // Cold deferred-RPQ state (placed at end so hot search fields keep original cache-line layout).
    mutable std::string mt_dir_;
    mutable bool rpq_deferred_ = false;
    mutable int rpq_deferred_m_ = 0;
    mutable std::unique_ptr<std::once_flag> rpq_load_once_ = std::make_unique<std::once_flag>();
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
    mutable std::shared_ptr<class DiskRawStore> disk_raw_store_;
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
    void loadRpqDeferred() const;
    bool loadRpqCodesAndStore(const std::string& dir, int M_cb, bool cb_ok);
    void prepareSq4uQueryFloat(const float* q_f32, std::vector<int8_t, AlignedAlloc<int8_t, 64>>& qbuf,
                               int32_t& qq2) const;
    void prepareSq4uQueryFp16(const uint16_t* row_fp16, std::vector<int8_t, AlignedAlloc<int8_t, 64>>& qbuf,
                              int32_t& qq2) const;
    float evalExactStoreDist(const float* q_ptr, uint32_t id, const uint16_t* raw_override = nullptr) const noexcept;
    template <class FirstLiveNbrFn, class IsTombFn>
    void repairEntryPointsOnRemove(uint32_t removed_id, FirstLiveNbrFn&& first_live_nbr, IsTombFn&& is_tomb);
    template <class ReadDimFn> void appendRawU8Impl(size_t first, size_t count, ReadDimFn&& read_dim);
    template <class ReadDimFn> void appendRawPerDimU8Impl(size_t first, size_t count, ReadDimFn&& read_dim);
    std::vector<float, AlignedAlloc<float, 64>> rotateAllRowsSrht(size_t N, int D, int dE) const;
    int resolveSearchThreads(int n_threads) const noexcept;
    bool needsRpqLoad(const SearchParameters& params) const noexcept;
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
