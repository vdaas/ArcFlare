// include/arcflare/Index.h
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
//   optional PCA projection → 4-bit RoutingPQ (K=16) codebook training →
//   encode every node: sign bits (Tier-1), PQ nibble codes (Tier-2), SQ8 int8.
//   Must be done before ADC search. Persisted with saveMultiTier().
//
// Search flow (multi-tier ADC path):
//   1. SRHT-rotate query
//   2. KMeans.nearest_2level → identify n_probe closest clusters
//   3. RoutingPQ coarse seeding: score cluster members, enqueue top seeds
//   4. BeamSearcher: iterate beam — score each neighbor's RoutingPQ code via
//      vpshufb batch LUT; advance until gamma_term budget exhausted
//   5. Tier-1 ADC rerank: int8 query × sign bits for beam top candidates
//   6. raw_flat_ (fp16) exact squared-L2 rerank for final top-k
//
// Search flow (basic path, no multi-tier):
//   sign-distance beam search → fp16 exact rerank. No SRHT / KMeans seeding.
//
// Persistence:
//   save() / load() : graph + BQ quantizer + entry points (single binary file)
//   saveMultiTier() / loadMultiTier() : all ADC-path state (SRHT, KMeans, PCA,
//     RoutingPQ codebook + per-node codes, SQ8 codes, etc.) in a directory.
//   Both paths must be consistent — load the graph before loadMultiTier().
#pragma once

#include "arcflare/AlphaRNGPruner.hpp"
#include "arcflare/HnswUpper.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/BeamSearcher.hpp"
#include "arcflare/SoAGraph.hpp"
#include "arcflare/SRHT.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/PCAProjector.hpp"
#include "arcflare/AsymDist.hpp"
#include "arcflare/Sq4u.hpp"
#define AF_SQ4U_INDEX 1   // feature marker for tests (RED/GREEN gating)
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/MetricType.hpp"

#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include "arcflare/AlignedAlloc.hpp"
#include <vector>
#if defined(__AVX512F__) || defined(__AVX2__)
#  include <immintrin.h>
#endif

namespace ArcFlare {

// Structural search-topology flags, resolved once at index construction from the AF_*
// environment variables via searchConfig(). Unlike the per-query budget knobs in
// SearchConfig (ef, gamma, rerank_factor), these describe WHICH routing pipeline to
// run and never vary between queries. Stored as a member to avoid re-reading the
// process-global singleton on every search call.
// IndexConfig: formerly held runtime-resolved bool flags from SearchConfig.
// All code-path routing flags are now compile-time preprocessor macros:
//   AF_USE_GLOBAL_ROUTING, AF_BATCH_ROUTING (default ON), AF_DIST_LUT (default ON),
//   AF_SQ8, AF_GRAPH_ENTRY, AF_VERSIONED_VIS, AF_BQ_BEAM, AF_FP16_BEAM, AF_PACKED.
// Struct retained as an empty placeholder for binary-compatibility (cfg_ member still exists).
struct IndexConfig {};

class ArcFlareIndex {
public:
    // Build-time parameters that are fixed for the lifetime of an index.
    // Stored verbatim in the save() binary and restored by load().
    struct Property {
        int    dimension        = 128;   // input vector dimension
        // α-RNG pruning threshold. Prune candidate edge (p→u) if any existing
        // neighbor v satisfies d(v,u) < (1/alpha)·d(p,u). Higher alpha = more
        // aggressive pruning = lower degree = higher QPS but lower recall.
        float  alpha            = 1.2f;
        // Effective alpha multiplier applied against tau in AlphaRNGPruner.
        // kappa > 1 loosens the pruning condition near the magnitude boundary,
        // preserving edges that sign-distance would otherwise incorrectly prune.
        float  kappa            = 1.0f;
        // Beam enqueue threshold. A candidate is added to the beam queue if its
        // estimated distance is ≤ gamma_enq × d_k (current k-th best distance).
        // Lower = narrower beam, fewer nodes evaluated, lower recall.
        float  gamma_enq        = 0.15f;
        // Beam termination threshold. Search stops when the best un-expanded node
        // has distance > gamma_term × d_k. gamma_term > gamma_enq ensures expansion
        // continues until the frontier is clearly outside the top-k region.
        float  gamma_term       = 0.35f;
        // Internal search width multiplier. Beam searches for k_prime = k × k_prime_factor
        // candidates before final exact reranking. Larger factor → higher recall at
        // the cost of more fp16 rerank comparisons.
        float  k_prime_factor   = 2.0f;
        // Number of vector pairs sampled for SignQuantizer::calibrateTau(). Larger
        // sample gives a more accurate 99th-percentile tau estimate.
        int    n_tau_samples    = 10000;
        // Number of diverse entry points for the beam search. Selected via k-means++
        // style seeding over the entire graph so they cover distinct regions of the space.
        int    n_entry_points   = 8;
        // Maximum out-degree per node after α-RNG pruning. The graph allocates CSR
        // adjacency up to this limit. Larger max_edges → better recall, more memory.
        int    max_edges        = 64;
        // OpenMP thread count for searchBatch(). 0 = omp_get_max_threads() at call time.
        int    n_search_threads = 0;
        // KMeans cluster count for coarse quantizer. 0 = auto (select_k heuristic based
        // on N). >0 overrides the heuristic. Affects seeding quality vs build time.
        int    k_clusters       = 0;
        // Per-cluster seeding budget for beam warm-start (L2 mode): score up to this many
        // members of each probed cluster via RoutingPQ and enqueue as initial beam seeds.
        // Larger value → tighter initial d_k estimate, better recall, more seeding cost.
        int    n_cluster_seeds  = 32;
        ArcFlare::MetricType metric = ArcFlare::MetricType::L2;
        // Angular only: max seeds scored/enqueued per probed cluster. For GloVe-style
        // data a single cluster can hold ~20k nodes; scanning all floods the beam and
        // pins QPS without proportional recall gain. This cap keeps seeding cost bounded
        // while n_probe controls coverage breadth. 0 = unbounded (scan all members).
        // L2 mode uses n_cluster_seeds instead and is unaffected by this field.
        // Placed last so the serialized Property layout is backward-compatible with
        // older index files that omit this field (load() defaults it to 64).
        int    seeds_per_cluster = 64;
    };

    // Return top-k results sorted by ascending exact distance (fp16 rerank).
    // Thread-safe: acquires shared lock. Uses the ADC beam path if has_multi_tier_,
    // otherwise falls back to sign-distance beam + fp16 exact rerank.
    std::vector<SearchResult> search(const std::vector<float>& query, int k) const;

    // Search over a batch of queries in parallel. Returns one result vector per query,
    // in the same order as the input. Uses OpenMP with prop_.n_search_threads threads
    // (0 = omp_get_max_threads() at call time). Thread-safe: each worker acquires a
    // shared lock independently.
    //
    // NOTE (scantier-partition-major-batch-impl F2): this overload goes through
    // buildLegacyParams(), which never sets SearchParameters::scan_reorder -- so it can
    // NEVER dispatch to searchScanTier()/searchScanTierBatch() regardless of index config.
    // It is kept exactly as-is (existing callers/behavior must not change). Use the
    // (queries, SearchParameters, n_threads) overload below to reach the scan_tier batch
    // path.
    std::vector<std::vector<SearchResult>> searchBatch(
        const std::vector<std::vector<float>>& queries, int k) const;

    // Injected-params batch search (scantier-partition-major-batch-impl Step 3a). Unlike the
    // (queries, k) overload above, this forwards the caller's full SearchParameters, so
    // params.scan_reorder > 0 (+ hasRoutingPQ() + non-empty raw_flat_ -- the same scan-mode
    // condition search() itself uses) actually reaches searchScanTierBatch()'s partition-major
    // batching; otherwise every query runs through the ordinary per-query search(query, params,
    // ctx) beam path exactly as before (identical to a plain OpenMP dynamic-scheduled loop).
    // n_threads <= 0 uses omp_get_max_threads(). This is the entry point both the Python
    // (search_batch) and C (arcflare_search_batch) SDK bindings call into.
    std::vector<std::vector<SearchResult>> searchBatch(
        const std::vector<std::vector<float>>& queries,
        const SearchParameters& params, int n_threads) const;

    // Zero-alloc flat batch search: writes params.k (id, dist) pairs per query directly into caller buffers.
    void searchBatchFlat(const float* queries, int nq, int dim,
                         const SearchParameters& params, int n_threads,
                         uint32_t* out_ids, float* out_dists) const;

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

    // Mark node id as a tombstone. The node remains in the graph until the next
    // rebuild() call, which compacts all tombstoned nodes.
    void remove(uint32_t id);

    // Remove all tombstoned nodes, compact the CSR graph, and re-select entry points.
    // Acquires a unique lock. Invalidates any node IDs above the first tombstone.
    void rebuild();
    // Encode a newly inserted node into multi-tier code structures.
    void encodeNewNodeMultiTier(uint32_t new_id);


    size_t size() const;

    // Total graph node-id space including tombstoned nodes (== graph_->size()).
    // size() returns only ACTIVE nodes; adjacency-shaped arrays (replaceGraphEdges,
    // id_to_external_) are sized by nodeCount().
    size_t nodeCount() const;

    // Serialize graph, BQ quantizer, raw vectors, and entry points to a single binary
    // file. Not thread-safe: must be called without concurrent insert/remove/rebuild.
    void save(const std::string& path) const;
    // Deserialize a graph written by save(). Returns a fully constructed index.
    static ArcFlareIndex load(const std::string& path);

    // ---- Multi-tier ADC path ----

    // ADC beam search. Requires has_multi_tier_ == true.
    // gamma_enq / gamma_term : per-call overrides of the beam thresholds in prop_.
    // rerank_factor = 0 or 1 : use standard beam width k.
    // rerank_factor > 1      : search k × rerank_factor candidates internally, return top k.
    //                          Higher factor improves recall at the cost of more fp16 comparisons.
    // rerank_factor < 0      : skip fp16 exact rerank; return top-k by approx ADC distance only.
    // max_visits > 0         : hard cap on beam nodes popped — primary QPS knob.
    //                          0 = unlimited (baseline; terminates purely by gamma_term).
    std::vector<SearchResult> search(
        const std::vector<float>& query, int k,
        float gamma_enq, float gamma_term,
        int rerank_factor = 0, int max_visits = 0) const;

    // Injected form: executes entirely from the provided SearchParameters and context.
    // No env-var reads, no lock acquisition — caller is responsible for both.
    // The delegating overloads above build SearchParameters from searchConfig()/members
    // and obtain a context from ctx_pool_ before forwarding here.
    std::vector<SearchResult> search(const std::vector<float>& query,
                                       const SearchParameters& params,
                                       SearchContext& ctx) const;

    // ---- Round-5C: software-prefetch depth auto-tuner (Glass Optimize() analog) ----
    // Calibrate per-index SW-prefetch depths (po = node-ahead, pl = cachelines/vec) by
    // measuring QPS over `cal_queries` on a grid, then adopt the fastest config per axis
    // ONLY when it beats the all-default depths by opt.min_gain (else keep the default).
    // Coordinate descent: axes are optimized one at a time (beam → seed → sq8 → sq2 →
    // scan → beam_pl) so the grid stays linear, not combinatorial.
    //
    // Purely a performance hint: prefetch never changes which components are read, so
    // recall / result bits are identical for every config. Stores the winner into the
    // `mutable` prefetch_tune_ member (no index-format change) and returns diagnostics.
    // `base` supplies k / ef / n_probe / beam_mode for the calibration workload.
    // Thread-affecting state is per-query, so calibration runs single-threaded here.
    PrefetchTuneResult optimizePrefetch(
        const std::vector<std::vector<float>>& cal_queries,
        const SearchParameters& base,
        const PrefetchTuneOptions& opt = {}) const;

    // Deterministic selection core (no clock): given an ascending `grid` of candidate
    // depths and their measured QPS (parallel arrays), return the index of the adopted
    // value. Adopts argmax(qps) subject to qps ≥ qps[default_idx]·(1+min_gain); otherwise
    // returns default_idx. Tie-break: smaller grid value (→ smaller index). Exposed for
    // unit testing the argmax/gate/tie-break logic without timing.
    static int selectPrefetchDepth(const std::vector<int>& grid,
                                   const std::vector<double>& qps,
                                   int default_idx, float min_gain);

    // Deterministic stability contract: adopt the coordinate-descent config only if every
    // run in `runs` is identical, else return all-default. `active` is set iff the adopted
    // config has a non-default depth. Exposed for unit-testing the "unstable → all-default"
    // contract without timing.
    static PrefetchTune selectStableConfig(const std::vector<PrefetchTune>& runs,
                                           bool& stable_out);

    // Current tuned depths (active=false until optimizePrefetch() adopts a config).
    const PrefetchTune& prefetchTune() const { return prefetch_tune_; }
    // Manually set / clear tuned depths (e.g. from an advisory sidecar). mutable member.
    void setPrefetchTune(const PrefetchTune& t) const { prefetch_tune_ = t; }
    void clearPrefetchTune() const { prefetch_tune_ = PrefetchTune{}; }

    // Build all multi-tier ADC structures from the current graph + raw_flat_ store.
    // SRHT rotation → KMeans → tier-2 PQ (K=256) + RoutingPQ (K=16) + SQ8 encoding.
    // Call after all inserts are complete, before save()/saveMultiTier().
    void buildMultiTier();

    // Build SQ4/SQ2 codes only, reconstructing xrot from existing SQ8 codes.
    // Use after loadMultiTier() to add sq4.bin/sq2.bin to an existing index that
    // was built without AF_SQ4/AF_SQ2. Requires hasSQ8(). Faster than full rebuild.
    void buildSQ4SQ2Only();

    // SQ4U (opt-in, see sq4u_rec_): when pca_dim==0, train a global codebook on a deterministic <=100k live-row
    // sample of xrot (recovered from SQ8) and encode every live row. When pca_dim>0 (power-of-2 in [16, D]), fit
    // PCA on a deterministic <=32768 sample of raw_flat_ and compose M = SRHT(pca_dim)*P_topk, encoding into
    // stride_for(pca_dim) bytes/record (ver=5 mt_sq4u.bin). Takes the graph unique lock.
    void buildSQ4U(int pca_dim = 0);
    // Writes ONLY the optional sidecar <dir>/mt_sq4u.bin (also called by saveMultiTier()). No-op without a store.
    void saveSQ4U(const std::string& dir) const;
    // 64-bit hash of the SQ8 store (codes in id order + per-node max) binding a sidecar to the node order/content it
    // was built from. O(N*d) read of the store (sift-1M: ~128 MB), computed at save and at load.
    uint64_t sq8Fingerprint() const;

    // Persist all multi-tier state to dir/ as mt_*.bin files.
    // Must be called after buildMultiTier(); may be called after reorderForLocality().
    void saveMultiTier(const std::string& dir) const;
    // Load multi-tier state from dir/. The base graph (load()) must already be loaded.
    void loadMultiTier(const std::string& dir);

    bool hasMultiTier()  const { return has_multi_tier_; }
    // True when the index metric is angular/cosine; affects seeding strategy.
    bool isAngular()      const { return is_angular_; }
    // True when the index metric is raw InnerProduct (MIPS, distance = -dot(q, x)).
    bool isInnerProduct() const { return is_inner_product_; }
    // Effective dimension after optional PCA reduction (0 → raw dimension prop_.dimension).
    int  dEff()          const { return d_eff_ > 0 ? d_eff_ : prop_.dimension; }
    // Tier-2 PQ subspace count (used for AsymDistTable tier-2 scoring).
    int  mPQ()           const { return m_pq_; }
    // RoutingPQ subspace count (K=16, 4-bit). Decoupled from tier-2 m_pq_ so routing
    // granularity can be tuned independently. Finer M (larger value) = smaller D_sub =
    // more vpshufb iterations per neighbor but more accurate distance estimate.
    // Falls back to m_pq_ for indices built without an explicit routing_pq_m_ field.
    int  routingPQM()    const { return routing_pq_m_ > 0 ? routing_pq_m_ : m_pq_; }
    void setRoutingPQM(int m) { routing_pq_m_ = m; }
    int  routingPQDSub() const {
        if (routing_pq_d_sub_ > 0) return routing_pq_d_sub_;
        const int m = routingPQM();
        return (m > 0 && d_eff_ > 0) ? (d_eff_ / m) : 8;
    }
    // RoutingPQ sub-vector dimension: dEff() / routingPQM(). Falls back to 8 if M=0.
    int  gpq4DSub()      const { int m = routingPQM(); return m > 0 ? dEff() / m : 8; }

    // ---- Stage A: global PQ routing tier (K=256) ----
    // One PQ codebook trained over all SRHT-rotated vectors (no per-cluster residual).
    // A single per-query LUT can score any node without cluster membership.
    // More accurate than RoutingPQ (K=16) but LUT build cost is 16× higher.
    bool hasGlobalPQ() const { return has_global_pq_; }

    // Build one global PQ LUT from a raw (unrotated, unnormalized) query.
    // SRHT-rotates the query internally, then fills lut[mPQ() × 256] with per-subspace
    // inner products. Returns ||q_rot||² (= ||q||², SRHT is orthogonal), which is needed
    // by globalPQDist() to assemble L2 = ||q||² + ||x_pq||² - 2·IP.
    // lut must be pre-allocated to mPQ() × 256 floats. Requires hasGlobalPQ().
    float buildGlobalLUT(const std::vector<float>& query, float* lut,
                         SearchContext& ctx) const;

    // Approximate squared-L2 from the query to node_id via its K=256 global PQ code.
    // Uses the LUT and q_norm_sq from the most recent buildGlobalLUT() call.
    // One LUT scores any node — no per-cluster LUT rebuild needed. Requires hasGlobalPQ().
    float globalPQDist(uint32_t node_id, const float* lut, float q_norm_sq) const;

    // ---- Stage B/C: K=16 RoutingPQ for batch vpshufb routing ----
    // True when the K=16 RoutingPQ codebook is built and per-node codes are stored in
    // the SoAGraph contiguous neighbor-code store. Both are required for the vpshufb
    // batch scoring kernel. Built by buildMultiTier(); persisted by saveMultiTier().
    bool hasRoutingPQ() const { return has_routing_pq_ && graph_ && graph_->hasRoutingPQ(); }
    // B3 Phase 1: true when the per-vector RaBitQ x_over_x0 sidecar (mt_rabitq_x0.bin) is loaded.
    bool hasRabitqX0() const { return has_rabitq_x0_ && !rabitq_x0_.empty(); }

    // Build the per-query uint8 batch LUT for the K=16 RoutingPQ.
    // SRHT-rotates the raw query, fills lut (interleaved vpshufb planes), and returns
    // ||q_rot||². If ip_out != nullptr, also writes the M×16 float IP table (used by
    // routingPQDist() for single-node scoring during seed selection).
    // dist_lut = false (default): LUT holds <q_sub, centroid> in IP form.
    //   Beam kernel assembles L2 = ||q||² + ||x||² - 2·IP per neighbor (norm gather needed).
    // dist_lut = true: LUT holds ||q_sub - centroid||² (distance form).
    //   Beam kernel accumulates L2 directly — no per-neighbor norm read, fewer cache misses.
    // Requires hasRoutingPQ(). lut is filled in place; ctx provides scratch space.
    float buildGlobalLUT16(const float* query, int qdim,
                           RoutingPQLUT& lut,
                           SearchContext& ctx,
                           float* ip_out = nullptr,
                           bool dist_lut = false) const;
    float buildGlobalLUT16(const std::vector<float>& query,
                           RoutingPQLUT& lut,
                           SearchContext& ctx,
                           float* ip_out = nullptr,
                           bool dist_lut = false) const {
        return buildGlobalLUT16(query.data(), static_cast<int>(query.size()), lut, ctx, ip_out, dist_lut);
    }
    float buildGlobalLUT16FromPrepared(const float* q_norm_padded,
                                       const float* q_rot,
                                       RoutingPQLUT& lut,
                                       SearchContext& ctx,
                                       float* ip_out = nullptr,
                                       bool dist_lut = false,
                                       bool negate_ip = false,
                                       int max_q = 255) const;

    // Read-only view of the raw fp16 flat store [N × D]. Elements are IEEE 754 fp16;
    // decode per-component with fp16_to_float. Used by standalone benchmarks.
    // Returns nullptr when raw_flat_ is empty (index not yet constructed).
    const uint16_t* rawFlat() const { return raw_flat_.empty() ? nullptr : raw_flat_.data(); }
    // Replace raw_flat_ from a float32 source [n × d] (row-major, C-contiguous).
    // Enables fp16 beam, feef, and FINGER gate even when the index was built without
    // AF_FP16_BEAM=ON (e.g. add raw vectors after loading a SQ4-only index).
    void setRawFlat(const float* data, int n, int d);
    // Returns the internal→external ID mapping set by reorderForLocality().
    // id_to_external_[internal_id] == original_data_index.
    // Empty when no reorder was applied (internal ID == external ID).
    const std::vector<uint32_t>& idToExternal() const { return id_to_external_; }
    // Input vector dimension (prop_.dimension).
    int dim() const { return prop_.dimension; }
    // Read/write access to the property bag; use prop().k_clusters = N before
    // calling buildMultiTier() to rebuild with a different cluster count.
    Property& prop() { return prop_; }

    // Diagnostic: read-only access to the KMeans quantizer. Returns nullptr when no
    // multi-tier state is loaded. Use to validate centroid assignment offline.
    const KMeansCentering* kmeansForDiag() const { return kmeans_.get(); }
    // Diagnostic: zero-pad q (length q_dim) to prop_.dimension, apply the index SRHT,
    // and write the rotated result into out[dEff()]. Mirrors the search rotation path.
    // out must be pre-allocated to dEff() floats.
    void rotateForDiag(const float* q, int q_dim, float* out) const;
    // Diagnostic: read-only access to the SoAGraph. Does not acquire any lock.
    const SoAGraph* graphForDiag() const { return graph_.get(); }

    // Diagnostic: compute mean |neighbor_id - node_id| over all CSR edges as a proxy
    // for graph ID-locality. Large mean gap → RoutingPQ neighbor-code blocks are
    // scattered in memory (reorderForLocality may help). Small gap → already cache-local.
    // Returns {mean_gap, mean_degree}.
    std::pair<double,double> graphLocalityStats() const;

    // Permute node IDs to improve walk cache-locality. Simultaneously remaps: CSR
    // adjacency, RoutingPQ neighbor-code store, per-node RoutingPQ/SQ8/global PQ codes
    // and norms, raw_flat_, cluster_members_, entry_points_, and id_to_external_.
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

    // Rebuild graph edges using the index's own ADC search for candidate generation.
    // For each node, search(node_vec, k_search, gamma, gamma) produces candidates; those
    // candidates are then α-RNG pruned and written as the node's new adjacency list.
    // Requires has_multi_tier_ == true (ADC search path must be available).
    // new_alpha < 0 : keep prop_.alpha unchanged.
    // new_max_edges < 0: keep prop_.max_edges unchanged.
    // At gamma=0.30, k_search=40, n_threads=16: ~30 s on SIFT-1M (N=1M, D=128).
    void rebuildGraphSelf(int   k_search   = 40,
                          float gamma      = 0.30f,
                          int   n_threads  = 16,
                          float new_alpha  = -1.0f,
                          int   new_max_edges = -1);

    // Rebuild graph edges using brute-force intra-cluster ADC for in-cluster edges,
    // plus entry-point seeded beam search for cross-cluster edges.
    // Unlike rebuildGraphSelf(), this does NOT depend on existing graph quality:
    // intra-cluster pairs are scored directly with tier-2 ADC (O(cluster_size^2)).
    // Requires has_multi_tier_ == true.
    void rebuildGraphBruteForce(int   k_neighbors  = 64,
                                int   n_threads    = 16,
                                float new_alpha    = -1.0f,
                                int   new_max_edges = -1,
                                int   k_cross       = 0,
                                int   n_check       = 0);

    // Scan raw_flat_ for zero-norm entries and set tombstones on those nodes.
    // Repairs indices built by older code that failed to call remove() on deleted entries.
    // Returns the number of newly tombstoned nodes (0 if the index is healthy).
    int fixHoleTombstones();

    // Re-train RoutingPQ codebook and re-encode all nodes with a new routing_pq_m.
    // KMeans, tier-2 PQ, SQ8, and graph edges are unchanged. Applies BAPQ+SAQ
    // consistently (matching buildMultiTier) and recomputes SAQ for the new m.
    // Requires has_multi_tier_ == true. Pass 0 to keep current routing_pq_m_.
    // avq_threshold: NaN (default) = min-L2 codebook (historical). Finite T (e.g. 0.2)
    // = ScaNN score-aware anisotropic quantization (η=(d-1)T²/(1-T²), d=routingPQM*D_sub).
    // raw_space = true: skip SRHT/BAPQ/SAQ and encode padded raw vectors directly (D_sub = ceil(D/M)).
    void rebuildRoutingPQ(int new_routing_pq_m = 0,
                          float avq_threshold = std::numeric_limits<float>::quiet_NaN(),
                          bool raw_space = false,
                          bool residual = false);
    // Re-train KMeans centroids (spherical when is_angular_) and reassign live centroid IDs.
    void retrainKMeans(int new_k_clusters);

    // Experimental: bulk-replace the entire graph adjacency with an external
    // neighbor list (e.g. grafted from an hnswlib level-0 graph), keyed by
    // ArcFlare internal node id. adj.size() must equal graph_->size().
    // Rebuilds all edge-derived overlays: FINGER edge_lens (from raw_flat_),
    // RoutingPQ packed neighbor blocks (if has_routing_pq_), and SymphonyQG
    // co-located neighbor codes. Node sign/magnitude data, VectorRecords, SQ
    // codes, KMeans/PCA/SRHT, and id_to_external_ are left untouched.
    // Requires has_multi_tier_ == true so the RPQ overlay can be rebuilt.
    void replaceGraphEdges(const std::vector<std::vector<uint32_t>>& adj);

    // B1: optional HNSW upper layers in ArcFlare internal ids (see HnswUpper.hpp). Attach AFTER the
    // final graph/id layout (graft_hnsw sets it right after replaceGraphEdges). Persisted by
    // saveMultiTier() as the optional sidecar mt_hnsw_upper.bin; replaceGraphEdges/rebuildGraph* drop it,
    // reorderForLocality remaps it. Used only when SearchParameters::hnsw_seed is set.
    bool hasHnswUpper() const { return !hnsw_upper_.empty(); }
    // SQ4U store present (opt-in; buildSQ4U() / mt_sq4u.bin). Used by SearchParameters::sq4u.
    bool hasSQ4U() const { return has_sq4u_ && sq4u_stride_ > 0 && !sq4u_rec_.empty(); }
    const HnswUpper& hnswUpper() const { return hnsw_upper_; }
    void setHnswUpper(HnswUpper&& u) {
        hnsw_upper_ = std::move(u);
        hnsw_upper_.invalidateDense();
        upper_sq4u_once_ = std::make_unique<std::once_flag>();
        upper_sq4u_codes_.clear();
        upper_pdsq8_once_ = std::make_unique<std::once_flag>();
        upper_pdsq8_codes_.clear();
    }

    // WS-A SOAR coverage (lightweight, no full rebuild): assign every live node a SECONDARY
    // cluster and enable has_soar_ so scan_tier/seeding also scan a node's secondary partition
    // (≈2× coverage per probe). orthogonal=false → plain 2nd-nearest centroid to the SRHT-rotated
    // vector (spill). orthogonal=true → ScaNN SOAR: 2nd centroid minimizing the residual component
    // orthogonal to the primary residual r1 = x − c1 (better complementary coverage).
    // Invalidates the cluster tables so the next search rebuilds primary+secondary blocks.
    // Defined in src/ScanTier.cpp.
    void enableSoarSecondary(bool orthogonal = false);
    void setSoarEnabled(bool on) {
        has_soar_ = on && !secondary_cid_.empty();
        invalidateClusterTables();
    }

private:
    // Assemble a SearchParameters from searchConfig() and per-index member values.
    // Called by the delegating search overloads and rebuildGraphSelf.
    SearchParameters buildLegacyParams(int k, float gamma_enq, float gamma_term,
                                       int rerank_factor, int max_visits) const;

    // WS-A / A3: partition-scan search mode. Defined in src/ScanTier.cpp.
    // Requires hasRoutingPQ() (dist-LUT + cluster_local_blocks_) and non-empty raw_flat_.
    // Dispatched from search() when params.scan_reorder > 0.
    // Implemented as the 3-phase composition of scanTierPrepare/scanTierScanPartition
    // (looped over ctx.probe_clusters)/scanTierFinalize below (scantier-partition-major-
    // batch-impl Step 1 refactor) -- kept as its own entry point (rather than inlining the
    // composition at every call site) since it is still the only path used when scan_reorder
    // is enabled but batching isn't (e.g. the single-query search() overloads, the CLI).
    std::vector<SearchResult> searchScanTier(const std::vector<float>& query,
                                             const SearchParameters& params,
                                             SearchContext& ctx) const;

    // Step 1 refactor (scantier-partition-major-batch-impl): per-query scan_tier setup.
    // Normalizes/pads/SRHT-rotates the query, selects+adaptive-trims the top-n_probe
    // partitions into ctx.probe_clusters (honoring AF_SCANTIER_REVERSE_PROBE for order-
    // independence testing), builds the dist-mode LUT16 (ctx.batch_lut/batch_ip), and resets
    // ctx.scored (the survivor heap) for a fresh query. Caller must have already called
    // ensureClusterTables() and verified kmeans_/cluster_local_blocks_ are non-empty.
    void scanTierPrepare(const std::vector<float>& query, const SearchParameters& params,
                         SearchContext& ctx) const;
    void scanTierPrepare(const float* query, int qdim, const SearchParameters& params,
                         SearchContext& ctx) const;
    void scanTierPrepareNormRot(const std::vector<float>& query, SearchContext& ctx) const;
    void scanTierPrepareNormRot(const float* query, int qdim, SearchContext& ctx) const;
    void scanTierPreparePostRoute(const SearchParameters& params, SearchContext& ctx) const;

    // Step 1 refactor: scans partition `cid`'s primary (cluster_local_blocks_[cid]) then,
    // if SOAR secondary tables exist, its secondary (cluster_secondary_local_blocks_[cid])
    // members, admitting survivors into ctx.scored via the dynamic-eps bounded max-heap
    // (capacity params.scan_reorder). Requires scanTierPrepare() to have already built
    // ctx.batch_lut/ctx.scored for this query. May be called for any subset/order of
    // partitions across any number of calls for the same query -- the (score,id) full-order
    // tie-break (F1/Step0) guarantees the final ctx.scored content is a pure function of the
    // SET of (query, partition) pairs scanned, independent of call order (required for
    // searchScanTierBatch's partition-major reordering below to stay bit-identical to the
    // per-query call order).
    void scanTierScanPartition(uint32_t cid, const SearchParameters& params,
                               SearchContext& ctx) const;
    void scanTierScanPartitionImpl(uint32_t cid, const SearchParameters& params,
                                   SearchContext& ctx, int pf_mode) const;
    void scanTierScanPartition2Q(uint32_t cid, const SearchParameters& params,
                                 SearchContext& ctx0, SearchContext& ctx1) const;
    void scanTierScanPartition4Q(uint32_t cid, const SearchParameters& params,
                                 SearchContext& ctx0, SearchContext& ctx1,
                                 SearchContext& ctx2, SearchContext& ctx3) const;

    // Step 1 refactor: finalizes a query after all its partitions have been scanned via
    // scanTierScanPartition -- id-sorts survivors (F1/Step0), fp16-exact-reranks them
    // (SEED_PFAH-prefetched, 8x/4x/1x batched), SOAR-dedups, partial_sort(k), and converts to
    // SearchResult (honoring id_to_external_). Consumes ctx.scored (left in an unspecified
    // but valid state; the next scanTierPrepare() call clears it before reuse).
    std::vector<SearchResult> scanTierFinalize(const SearchParameters& params,
                                               SearchContext& ctx) const;
    size_t scanTierFinalizeImpl(const SearchParameters& params,
                                SearchContext& ctx) const;
    void scanTierFinalizeFlat(const SearchParameters& params,
                              SearchContext& ctx,
                              uint32_t* out_ids,
                              float* out_dists) const;

    // Step 2 (scantier-partition-major-batch-impl): partition-major batch scan_tier over a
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
    void searchScanTierBatch(const std::vector<const float*>& qs, int nq_chunk,
                             const SearchParameters& params,
                             std::vector<SearchContext>& ctxs,
                             std::vector<std::vector<SearchResult>>& out) const;
    void searchScanTierBatchGlobal(const std::vector<std::vector<float>>& queries,
                                   const SearchParameters& params,
                                   int n_threads,
                                   std::vector<std::vector<SearchResult>>& out) const;
    void searchScanTierBatchGlobalFlat(const float* queries, int nq, int dim,
                                       const SearchParameters& params,
                                       int n_threads,
                                       uint32_t* out_ids,
                                       float* out_dists) const;
    void searchScanTierBatchGlobalImpl(const float* flat_qs, int qdim,
                                       const std::vector<std::vector<float>>* vec_qs,
                                       int nq,
                                       const SearchParameters& params,
                                       int n_threads,
                                       uint32_t* out_ids,
                                       float* out_dists,
                                       std::vector<std::vector<SearchResult>>* out_vecs) const;
    std::vector<SearchResult> searchImpl(const std::vector<float>& query,
                                         const SearchParameters& params,
                                         SearchContext& ctx,
                                         bool acquire_graph_lock) const;
    void searchImplFlat(const float* query, int qdim,
                        const SearchParameters& params,
                        SearchContext& ctx,
                        bool acquire_graph_lock,
                        uint32_t* flat_ids,
                        float* flat_dists,
                        const float* preproj_sq4u = nullptr) const;
    void finalizeInterleavedSlot(const float* q_ptr, int Draw,
                                 const SearchParameters& params,
                                 SearchContext& ctx,
                                 bool use_fp16_beam,
                                 bool q_u8_ok, int32_t q_u8_nsq, int32_t q_u8_sum128,
                                 uint32_t* flat_ids, float* flat_dists,
                                 int q_u8_dpad_eff = -1) const;
    void rerankRawExactPool(const float* q_ptr, int Draw, int k_out,
                            std::vector<std::pair<float, uint32_t>>& results,
                            const uint8_t* q_u8, bool q_u8_ok, int32_t q_u8_nsq,
                            int32_t q_u8_sum128, int u8_dpad_eff,
                            std::vector<SearchResult>& final_results) const;
    template <int G, int STRIDE, bool COLOC, bool IP_MODE>
    void runBatchSq4uInterleaved(const float* queries, int nq, int dim,
                                 const SearchParameters& params, int nt,
                                 uint32_t* out_ids, float* out_dists,
                                 bool can_preproj_sq4u) const;
    template <int G>
    void runBatchPdsq8Interleaved(const float* queries, int nq, int dim,
                                  const SearchParameters& params, int nt,
                                  uint32_t* out_ids, float* out_dists) const;
    bool runPdsq8DirectOne(const float* query, int dim,
                           const SearchParameters& params,
                           SearchContext& ctx,
                           uint32_t* flat_ids, float* flat_dists) const;
    void runBatchPdsq8Direct(const float* queries, int nq, int dim,
                             const SearchParameters& params, int nt,
                             uint32_t* out_ids, float* out_dists) const;

    // Exact variance-sorted runtime view of raw_flat_ for progressive early-exit FP16 rerank.
    void ensureRawVarSorted() const;
    mutable std::unique_ptr<std::once_flag> raw_vperm_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint32_t>           raw_vperm_;
    mutable std::vector<uint16_t>           raw_vflat_;
    inline void resetRawVarSorted() const {
        raw_vperm_once_ = std::make_unique<std::once_flag>();
        raw_vperm_.clear();
        raw_vflat_.clear();
    }

    // Exact raw uint8 shifted-int8 store (for integer [0, 255] L2 datasets, e.g. MNIST/FMNIST).
    void ensureRawU8() const;
    mutable std::unique_ptr<std::once_flag>                  raw_u8_once_{std::make_unique<std::once_flag>()};
    mutable bool                                             has_raw_u8_ = false;
    mutable int                                              raw_u8_dpad_ = 0;
    mutable std::vector<int8_t, AlignedAlloc<int8_t, 64>>    raw_s8_;
    mutable std::vector<int32_t>                             raw_u8_nsq_;
    mutable std::vector<uint32_t>                            raw_u8_perm_;
    // Per-dim zero-metadata SQ8 (uint8[d_main]) store for angular FP16 datasets (e.g. lastfm-64-dot).
    void ensureRawPerDimU8() const;
    void ensurePdsq8NbrBlocks() const;
    mutable std::unique_ptr<std::once_flag>                  raw_pdsq8_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>  raw_pdsq8_codes_;
    mutable std::vector<float>                               raw_pdsq8_lo_;
    mutable std::vector<float>                               raw_pdsq8_step_;
    mutable int                                              raw_pdsq8_dmain_ = 0;
    mutable std::unique_ptr<std::once_flag>                  pdsq8_nbr_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>  pdsq8_nbr_blocks_;
    inline void resetRawPerDimU8() const {
        raw_pdsq8_once_ = std::make_unique<std::once_flag>();
        raw_pdsq8_codes_.clear();
        raw_pdsq8_lo_.clear();
        raw_pdsq8_step_.clear();
        raw_pdsq8_dmain_ = 0;
        pdsq8_nbr_once_ = std::make_unique<std::once_flag>();
        pdsq8_nbr_blocks_.clear();
        upper_pdsq8_once_ = std::make_unique<std::once_flag>();
        upper_pdsq8_codes_.clear();
    }

    inline void resetRawU8() const {
        raw_u8_once_ = std::make_unique<std::once_flag>();
        has_raw_u8_ = false;
        raw_u8_dpad_ = 0;
        raw_s8_.clear();
        raw_u8_nsq_.clear();
        raw_u8_perm_.clear();
        sq4u_proj_i8_once_ = std::make_unique<std::once_flag>();
        sq4u_proj_i8_.clear();
        sq4u_proj_row_scale_.clear();
        sq4u_proj_row_sum_.clear();
        sq4u_proj_cpad_ = 0;
        sq4u_proj_uses_u8_perm_ = false;
        resetRawPerDimU8();
    }

    // Build cluster_members_ / cluster_neighbors_ / cluster_local_blocks_ (and SOAR
    // secondary tables) exactly once via cluster_members_once_. Called by both search()
    // and searchScanTier() so either entry point triggers the same one-time init.
    // Defined in src/ScanTier.cpp.
    void ensureClusterTables() const;
    // Build 32-vector FastScan packed blocks lazily for ScanTier (AVX2+). Defined in src/ScanTier.cpp.
    void ensureScanBlocks32() const;
    inline void invalidateClusterTables() const {
        cluster_members_once_ = std::make_unique<std::once_flag>();
        cluster_members_.clear();
        cluster_neighbors_.clear();
        cluster_local_blocks_.clear();
        cluster_secondary_local_blocks_.clear();
        secondary_cluster_members_.clear();
        scan_blocks32_once_ = std::make_unique<std::once_flag>();
        scan_flat_blocks32_.clear();
        scan_flat_off32_.clear();
        scan_flat_n32_.clear();
        scan_sec_flat_blocks32_.clear();
        scan_sec_flat_off32_.clear();
        scan_sec_flat_n32_.clear();
        sq4u_nbr_once_ = std::make_unique<std::once_flag>();
        sq4u_nbr_blocks_.clear();
        upper_sq4u_once_ = std::make_unique<std::once_flag>();
        upper_sq4u_codes_.clear();
        upper_pdsq8_once_ = std::make_unique<std::once_flag>();
        upper_pdsq8_codes_.clear();
        resetRawVarSorted();
        resetRawU8();
        clearRpqRawCentroidCaches();
    }

    // Concurrency model:
    //   graph_->mutex() (std::shared_mutex) guards: graph_, raw_flat_, entry_points_
    //   Shared lock held by: search(), searchBatch(), size()
    //   Unique lock held by: insert(), remove(), rebuild()
    //   No lock: save() — caller must ensure no concurrent mutations

    // Build-time invariant parameters. Read by both insert and search paths.
    Property                        prop_;
    // 2-plane sign/magnitude quantizer. Encodes every inserted vector into Tier-1 bits.
    SignQuantizer                   bq_;
    // Structure-of-arrays graph: sign bit planes + CSR adjacency + VectorRecord flat store
    // + RoutingPQ contiguous neighbor-code blocks for cache-efficient batch scoring.
    std::unique_ptr<SoAGraph>       graph_;
    // α-Relative Neighborhood Graph pruner used by insert() to cap out-degree at max_edges.
    AlphaRNGPruner                  pruner_;
    // Beam searcher configured with gamma_enq and gamma_term thresholds from prop_.
    BeamSearcher                    searcher_;
    // k-means++-style diverse set of entry nodes for the beam search. Covers distinct
    // spatial regions so each search begins near the answer's neighborhood.
    std::vector<uint32_t>           entry_points_;
    // Flat fp16-packed exact vectors [N × D] for final squared-L2 reranking.
    // Indexed as raw_flat_[node_id * D .. (node_id+1)*D - 1].
    std::vector<uint16_t, AlignedAlloc<uint16_t, 64>> raw_flat_;
    // Internal→insertion-order ID map set by reorderForLocality(). Empty = identity
    // (no reorder applied). Serialized with save() so loaded indices still report
    // the original insertion IDs in search results.
    std::vector<uint32_t>           id_to_external_;

    // Per-thread search scratch pool. unique_ptr keeps ArcFlareIndex movable
    // (SearchContextPool is non-copyable/movable). mutable: search() is const but
    // borrows from the pool. Internally mutex-guarded.
    mutable std::unique_ptr<SearchContextPool> ctx_pool_ =
        std::make_unique<SearchContextPool>();

    // Seeding cap applied inside search() during rebuildGraphSelf(). Prevents angular
    // cluster seeding from flooding the beam when clusters have O(10k) members.
    // Set before the rebuild parallel loop, reset to 0 after. mutable: search is const.
    mutable int                               rebuild_max_seeds_ = 0;

    // Round-5C tuned SW-prefetch depths. active=false → every prefetch site uses its
    // constexpr default (exact pre-5C behaviour). Set by optimizePrefetch()/setPrefetchTune().
    // mutable: search() is const but reads tuned depths; not persisted (no format change).
    mutable PrefetchTune                      prefetch_tune_{};

    // ---- Multi-tier ADC state ----
    // All fields below are empty/false until loadMultiTier() (or buildMultiTier()) is called.
    bool                            has_multi_tier_ = false;
    bool                            is_angular_ = false;         // true when metric is Angular/Cosine
    bool                            is_inner_product_ = false;   // true when metric is raw InnerProduct (MIPS)
    int                             d_eff_      = 0;        // post-PCA dimension; 0 = prop_.dimension
    int                             m_pq_       = 16;       // tier-2 PQ subspace count
    // SRHT rotation applied to every query and to all stored vectors at buildMultiTier time.
    // Ensures input isotropy before sign quantization (key for non-uniform distributions).
    std::unique_ptr<SRHT>           srht_;
    // Coarse quantizer: k_clusters centroids in SRHT-rotated space. Provides n_probe
    // nearest clusters whose members seed the beam search.
    std::unique_ptr<KMeansCentering> kmeans_;
    // Optional PCA projection applied after SRHT to reduce d_eff_ < prop_.dimension.
    std::unique_ptr<PCAProjector>   pca_;
    // Tier-2 PQ codebook in two layouts:
    //   tier2_codebook_   : [M][K_256][D_sub] row-major (original, used for encoding)
    //   tier2_codebook_T_ : [M][D_sub][K_256] transposed (fast per-query LUT build via GEMM-style loop)
    std::vector<float>              tier2_codebook_;
    std::vector<float>              tier2_codebook_T_;
    // Entry points into the KMeans cluster graph for multi-level probe acceleration.
    std::vector<uint32_t>           coarse_entry_points_;

    // ---- Stage A: K=256 global PQ routing tier ----
    bool                 has_global_pq_ = false;
    // [M_PQ][256][D_sub] row-major — trained on SRHT-rotated vectors. K=256 yields higher
    // accuracy than K=16 but LUT build requires 256× more inner products.
    std::vector<float>   global_pq_codebook_;
    // [M_PQ][D_sub][256] transposed — enables contiguous SIMD loads during LUT construction.
    std::vector<float>   global_pq_codebook_T_;
    // [N × M_PQ] per-node K=256 PQ codes (one byte per subspace, code ∈ [0,255]).
    std::vector<uint8_t> global_codes_;
    // [N] ||x_pq||² per node (reconstructed from global PQ codes). Used to assemble
    // approximate L2 = q_norm_sq + node_norm_sq - 2·LUT_sum.
    std::vector<float>   global_pq_norm_sq_;

    // ---- Stage B/C: K=16 RoutingPQ for batch vpshufb routing ----
    // K=16 is the exact size that fits in a single vpshufb shuffle table (16-entry lookup),
    // making per-neighbor scoring a single SIMD instruction per subspace. This is why the
    // K=256 global PQ above cannot be used with the batch vpshufb kernel.
    // Per-node 4-bit codes and reconstructed norms live in the SoAGraph contiguous
    // neighbor-code store, laid out by graph_->buildRoutingPQ() for sequential access
    // during the beam inner loop.
    bool                 has_routing_pq_ = false;
    // Number of subspaces for K=16 routing PQ. Decoupled from m_pq_ (tier-2) so routing
    // granularity can be tuned independently of the tier-2 ADC accuracy.
    // 0 = inherit m_pq_ (backward-compatible with indices built without this field).
    int                  routing_pq_m_ = 0;
    bool                 rpq_raw_space_ = false;
    bool                 rpq_residual_ = false;
    int                  routing_pq_d_sub_ = 0;
    // [K][D] cluster centroids in padded raw space (D = routingPQM * routing_pq_d_sub_)
    // when rpq_residual_ is enabled; persisted in mt_rpq_res.bin.
    std::vector<float>   rpq_raw_centroids_;
    mutable std::vector<uint16_t> rpq_raw_centroids_fp16_;
    mutable std::vector<int8_t, AlignedAlloc<int8_t, 64>> rpq_raw_c_s8_;
    mutable std::vector<float>    rpq_raw_c_scale_;
    mutable std::vector<int32_t>  rpq_raw_c_sum128_;
    mutable int                   rpq_raw_c_dpad_ = 0;
    inline void clearRpqRawCentroidCaches() const {
        rpq_raw_centroids_fp16_.clear();
        rpq_raw_c_s8_.clear();
        rpq_raw_c_scale_.clear();
        rpq_raw_c_sum128_.clear();
        rpq_raw_c_dpad_ = 0;
    }
    // [routing_pq_m_][16][D_sub] row-major codebook (SRHT-rotated space).
    std::vector<float>   routing_pq_codebook_;
    // [routing_pq_m_][D_sub][16] transposed for fast per-query LUT build.
    std::vector<float>   routing_pq_codebook_T_;
    // [N × routing_pq_m_] per-node 4-bit codes used for single-node scoring in seed selection.
    // (Batch scoring in the beam loop uses the SoAGraph contiguous store instead.)
    std::vector<uint8_t> routing_pq_codes_;
    // [N] ||x_rpq||² per node (reconstructed from K=16 codes). Used with IP LUT mode to
    // assemble L2 = q_norm_sq + node_norm_sq - 2·IP; not needed in dist_lut mode.
    std::vector<float>   routing_pq_norm_sq_;
    // BAPQ: d_eff_ indices sorted by descending per-dim variance. Applied to RoutingPQ
    // training and encoding so high-variance dimensions get their own dedicated subspaces.
    // Empty when AF_BAPQ is off or index was loaded from a pre-BAPQ save.
    std::vector<int>     bapq_perm_;
    // SAQ: per-subspace OPQ rotation matrices stored transposed (R^T).
    // Size = M_rpq × D_sub_rpq × D_sub_rpq. Apply as y = R_s^T × x per subspace.
    // Empty when AF_SAQ is off or index loaded from a pre-SAQ save.
    std::vector<float>   saq_rots_;
    // [K_clusters × routing_pq_m_ × 16] precomputed IP(centroid_sub_s[c], rpq_codebook_sub_s[k])
    // in RoutingPQ input space (after BAPQ+SAQ). Populated by rebuildCentroidRPQSpace().
    // At seeding time for probe cluster c (dist_lut mode):
    //   dist_adj[s*16+k] = dist_global[s*16+k] + 2 * centroid_rpq_ip_[c * M * 16 + s * 16 + k]
    // Approximates ||(q_rot - centroid) - cb||² retaining only the k-dependent cross-term.
    std::vector<float>   centroid_rpq_ip_;

    // ---- SQ8: symmetric int8 in-loop routing distance ----
    // Each node stores a symmetric int8 encoding of its SRHT-rotated vector (D bytes,
    // stride padded to a multiple of 64 for AVX-512 VNNI alignment). Routing is a single
    // signed int8 dot product per neighbor (one vpdpbusd pass), which is faster than
    // the RoutingPQ IP + norm gather at the cost of slightly coarser distance estimates.
    // Built at buildMultiTier time; persisted in mt_sq8.bin.
    bool                 has_sq8_ = false;
    int                  sq8_dim_align_ = 0;  // D padded to a multiple of 64 (code stride in bytes)
    std::vector<int8_t, AlignedAlloc<int8_t, 64>> sq8_codes_;          // [N × sq8_dim_align_] symmetric int8 codes
    std::vector<float>   sq8_max_;            // [N] per-node max|x_rot| scale (for dequantization)
    std::vector<float>   sq8_norm_;           // [N] per-node ||x_rot||² for L2 assembly
    bool hasSQ8() const { return has_sq8_ && !sq8_codes_.empty(); }

    // SQ4: 4-bit nibble-packed quantisation (interleaved layout).
    // byte[i] = (code[2i] & 0xF) | ((code[2i+1] & 0xF) << 4).
    // sq4_stride_ = ((d_eff_+1)/2 + 15) & ~15  (16-byte aligned).
    // Built at buildMultiTier when AF_SQ4=1; persisted in sq4.bin.
    bool                 has_sq4_ = false;
    int                  sq4_stride_ = 0;   // code bytes per node (16B multiple)
    // max=range, norm=||x_dec||², min=offset, inv15=max/15 (precomputed; 16 bytes/node, SIMD-aligned)
    struct SQ4Meta { float max, norm, min, inv15; };
    // One record per node: [codes: sq4_stride_ B][SQ4Meta: 16 B], record stride the 16B-aligned minimum
    // (sift: 80 B; 64B rounding to 128 B measured slower contended: footprint) in a 64B-aligned buffer, so a neighbor evaluation touches one contiguous region instead of
    // two independent random cache lines. Only the in-memory layout; sq4.bin is unchanged.
    size_t               sq4_rstride_ = 0;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> sq4_rec_;
    static size_t sq4RecStrideFor(int code_stride) {
        return ((size_t)code_stride + sizeof(SQ4Meta) + 15) & ~(size_t)15;
    }
    bool hasSQ4() const { return has_sq4_ && !sq4_rec_.empty(); }
    const uint8_t* sq4CodesAt(uint32_t id) const { return sq4_rec_.data() + (size_t)id * sq4_rstride_; }
    uint8_t*       sq4CodesAt(uint32_t id)       { return sq4_rec_.data() + (size_t)id * sq4_rstride_; }
    const SQ4Meta& sq4MetaAt(uint32_t id) const {
        return *reinterpret_cast<const SQ4Meta*>(sq4CodesAt(id) + sq4_stride_);
    }
    SQ4Meta&       sq4MetaAt(uint32_t id) {
        return *reinterpret_cast<SQ4Meta*>(sq4CodesAt(id) + sq4_stride_);
    }
    size_t         sq4RecordStride() const { return sq4_rstride_; }
    size_t         sq4NodeCount() const { return sq4_rstride_ ? sq4_rec_.size() / sq4_rstride_ : 0; }
    // Allocate n zeroed records for code stride `code_stride`.
    void sq4Alloc(size_t n, int code_stride) {
        sq4_stride_ = code_stride;
        sq4_rstride_ = sq4RecStrideFor(code_stride);
        sq4_rec_.assign(n * sq4_rstride_, uint8_t(0));
    }
    // Gather W nodes' meta fields (same values the old SoA gather read; scalar loads from the records).
    template <int W>
    void sq4GatherMeta(const uint32_t* ids, float (&inv15)[W], float (&norm)[W], float (&mn)[W]) const {
        for (int k = 0; k < W; ++k) {
            const SQ4Meta& m = sq4MetaAt(ids[k]);
            inv15[k] = m.inv15; norm[k] = m.norm; mn[k] = m.min;
        }
    }

    // SQ2: 2-bit nibble-packed quantisation (4 codes per byte, LSB-first layout).
    // byte[i] = code[4i]|(code[4i+1]<<2)|(code[4i+2]<<4)|(code[4i+3]<<6).
    // Asymmetric min-max: decode(k) = min + k*(range/3), k ∈ {0,1,2,3}.
    // sq2_stride_ = ((d_eff_+3)/4 + 15) & ~15  (16-byte aligned).
    // Built at buildMultiTier when AF_SQ2=1; persisted in sq2.bin.
    bool                 has_sq2_ = false;
    int                  sq2_stride_ = 0;
    std::vector<uint8_t> sq2_codes_;
    // min=offset, range=mx-mn, norm=||x_dec||², inv3=range/3 (precomputed)
    struct SQ2Meta { float min, range, norm, inv3; };
    std::vector<SQ2Meta> sq2_meta_;
    bool hasSQ2() const { return has_sq2_ && !sq2_codes_.empty(); }

    // B3 Phase 1: per-vector RaBitQ scale x_over_x0 = ‖r_x‖/x₀ (x₀ = ⟨ō,o⟩), one fp16 per node.
    // Additive sidecar mt_rabitq_x0.bin (meta_version 5). Empty ⇒ tier-1 ADC falls back to the
    // constant √(π/2) path (old-index bit-identical). Node-indexed (NOT centroid-indexed).
    bool                 has_rabitq_x0_ = false;
    std::vector<float>   rabitq_x0_;

    HnswUpper            hnsw_upper_;   // B1 optional seeding hierarchy (empty = absent)

    // SQ4U (D6/B2 stage 2, opt-in; see Sq4u.hpp): meta-less global-scale SQ4, sq4u_stride_ B/record (sift: 64 = one
    // line). Own stride (not sq4_stride_): sq4.bin loading can drop the sq4 store while this one stays valid.
    // Registered in AF_INDEX_PER_NODE_STORES, so rebuild()/reorderForLocality()/insert follow it. Invalidated by
    // buildMultiTier() (codebook was trained on the previous encoding); persisted as the optional mt_sq4u.bin.
    // Never built automatically on load.
    bool                 has_sq4u_ = false;
    int                  sq4u_stride_ = 0;
    int                  sq4u_dim_ = 0;
    bool                 has_sq4u_proj_ = false;
    float                sq4u_step_ = 0.f;
    std::vector<float>   sq4u_lo_;
    std::vector<float, AlignedAlloc<float, 64>> sq4u_proj_mat_;
    mutable std::unique_ptr<std::once_flag>                  sq4u_proj_i8_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<int8_t, AlignedAlloc<int8_t, 64>>    sq4u_proj_i8_;
    mutable std::vector<float>                               sq4u_proj_row_scale_;
    mutable std::vector<int32_t>                             sq4u_proj_row_sum_;
    mutable int                                              sq4u_proj_cpad_ = 0;
    mutable bool                                             sq4u_proj_uses_u8_perm_ = false;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> sq4u_rec_;
    const uint8_t* sq4uAt(uint32_t id) const { return sq4u_rec_.data() + (size_t)id * sq4u_stride_; }
    int sq4uDim() const { return (has_sq4u_proj_ && sq4u_dim_ > 0) ? sq4u_dim_ : dEff(); }
    void ensureSq4uProjI8() const;
    void sq4uProjectQuery(const float* q_in, float* out, const uint8_t* q_u8_exact = nullptr,
                          int q_u8_dpad_eff = -1) const;
    void sq4uProjectQueryBatch(const float* q_batch, int B, int qdim, float* out_batch,
                               uint8_t* out_qu8 = nullptr, uint8_t* out_qu8_ok = nullptr,
                               int32_t* out_qu8_nsq = nullptr, int32_t* out_qu8_sum128 = nullptr,
                               int* out_qu8_dpad_eff = nullptr) const;
    void clearSQ4U() {
        has_sq4u_ = false; sq4u_stride_ = 0; sq4u_dim_ = 0; has_sq4u_proj_ = false; sq4u_step_ = 0.f;
        sq4u_lo_.clear(); sq4u_proj_mat_.clear(); sq4u_rec_.clear();
        sq4u_proj_i8_once_ = std::make_unique<std::once_flag>();
        sq4u_proj_i8_.clear(); sq4u_proj_row_scale_.clear(); sq4u_proj_row_sum_.clear();
        sq4u_proj_cpad_ = 0;
        sq4u_proj_uses_u8_perm_ = false;
        sq4u_nbr_once_ = std::make_unique<std::once_flag>();
        sq4u_nbr_blocks_.clear();
        upper_sq4u_once_ = std::make_unique<std::once_flag>();
        upper_sq4u_codes_.clear();
        clearRpqRawCentroidCaches();
    }
    // Part 7C-1: co-located SQ4U neighbor blocks [edge_total * sq4u_stride_] for L1/L2 sequential beam scan.
    void ensureSq4uNbrBlocks() const;
    mutable std::unique_ptr<std::once_flag>                  sq4u_nbr_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>  sq4u_nbr_blocks_;
    // Compact L2-resident code tables for HNSW upper-layer nodes [n_upper * stride].
    void ensureUpperSq4uCodes() const;
    void ensureUpperPdsq8Codes() const;
    mutable std::unique_ptr<std::once_flag>                  upper_sq4u_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>  upper_sq4u_codes_;
    mutable std::unique_ptr<std::once_flag>                  upper_pdsq8_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>  upper_pdsq8_codes_;
    float sq4uDist1Base(const uint8_t* base, uint32_t id, const int8_t* qperm, int32_t qq2) const {
        return sq4u::dist_from_S(sq4u::S_kernel(base + static_cast<size_t>(id) * sq4u_stride_, qperm, sq4u_stride_), qq2, sq4u_step_);
    }
    float sq4uDist1IpBase(const uint8_t* base, uint32_t id, const int8_t* qperm, float bias, float scale) const {
        return sq4u::dist_ip_from_S(sq4u::S_ip_kernel(base + static_cast<size_t>(id) * sq4u_stride_, qperm, sq4u_stride_), bias, scale);
    }
    float sq4uDist1(uint32_t id, const int8_t* qperm, int32_t qq2) const {
        return sq4uDist1Base(sq4u_rec_.data(), id, qperm, qq2);
    }
    float sq4uDist1Ip(uint32_t id, const int8_t* qperm, float bias, float scale) const {
        return sq4uDist1IpBase(sq4u_rec_.data(), id, qperm, bias, scale);
    }
    // 4-way interleaved kernel over n ids with scalar tail, parameterized by record table base.
    void sq4uDistNBase(const uint8_t* base, const uint32_t* ids, int n, const int8_t* qperm, int32_t qq2, float* out) const {
        int k = 0;
        const size_t st = static_cast<size_t>(sq4u_stride_);
#if defined(__AVX2__)
        const float h = sq4u_step_ * 0.5f;
        const __m128 vh2 = _mm_set1_ps(h * h);
        const __m128i vqq2 = _mm_set1_epi32(qq2);
        for (; k + 4 <= n; k += 4) {
            alignas(16) int32_t s4[4];
            sq4u::S4x_kernel(base + static_cast<size_t>(ids[k])     * st,
                             base + static_cast<size_t>(ids[k + 1]) * st,
                             base + static_cast<size_t>(ids[k + 2]) * st,
                             base + static_cast<size_t>(ids[k + 3]) * st,
                             qperm, sq4u_stride_, s4);
            const __m128i vs  = _mm_load_si128(reinterpret_cast<const __m128i*>(s4));
            const __m128i arg = _mm_add_epi32(vqq2, _mm_slli_epi32(vs, 2));
            _mm_storeu_ps(out + k, _mm_mul_ps(vh2, _mm_cvtepi32_ps(arg)));
        }
#else
        for (; k + 4 <= n; k += 4) {
            int32_t s4[4];
            sq4u::S4x_kernel(base + static_cast<size_t>(ids[k])     * st,
                             base + static_cast<size_t>(ids[k + 1]) * st,
                             base + static_cast<size_t>(ids[k + 2]) * st,
                             base + static_cast<size_t>(ids[k + 3]) * st,
                             qperm, sq4u_stride_, s4);
            for (int j = 0; j < 4; ++j) out[k + j] = sq4u::dist_from_S(s4[j], qq2, sq4u_step_);
        }
#endif
        for (; k < n; ++k) out[k] = sq4uDist1Base(base, ids[k], qperm, qq2);
    }
    void sq4uDistNIpBase(const uint8_t* base, const uint32_t* ids, int n, const int8_t* qperm, float bias, float scale, float* out) const {
        int k = 0;
        const size_t st = static_cast<size_t>(sq4u_stride_);
#if defined(__AVX2__)
        const __m128 vbias  = _mm_set1_ps(bias);
        const __m128 vscale = _mm_set1_ps(scale);
        for (; k + 4 <= n; k += 4) {
            alignas(16) int32_t s4[4];
            sq4u::S4x_ip_kernel(base + static_cast<size_t>(ids[k])     * st,
                                base + static_cast<size_t>(ids[k + 1]) * st,
                                base + static_cast<size_t>(ids[k + 2]) * st,
                                base + static_cast<size_t>(ids[k + 3]) * st,
                                qperm, sq4u_stride_, s4);
            const __m128 vs = _mm_cvtepi32_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(s4)));
            _mm_storeu_ps(out + k, _mm_add_ps(vbias, _mm_mul_ps(vscale, vs)));
        }
#else
        for (; k + 4 <= n; k += 4) {
            int32_t s4[4];
            sq4u::S4x_ip_kernel(base + static_cast<size_t>(ids[k])     * st,
                                base + static_cast<size_t>(ids[k + 1]) * st,
                                base + static_cast<size_t>(ids[k + 2]) * st,
                                base + static_cast<size_t>(ids[k + 3]) * st,
                                qperm, sq4u_stride_, s4);
            for (int j = 0; j < 4; ++j) out[k + j] = sq4u::dist_ip_from_S(s4[j], bias, scale);
        }
#endif
        for (; k < n; ++k) out[k] = sq4uDist1IpBase(base, ids[k], qperm, bias, scale);
    }
    void sq4uDistN(const uint32_t* ids, int n, const int8_t* qperm, int32_t qq2, float* out) const {
        sq4uDistNBase(sq4u_rec_.data(), ids, n, qperm, qq2, out);
    }
    void sq4uDistNIp(const uint32_t* ids, int n, const int8_t* qperm, float bias, float scale, float* out) const {
        sq4uDistNIpBase(sq4u_rec_.data(), ids, n, qperm, bias, scale, out);
    }

    // Populate centroid_rpq_ip_ — currently a no-op; see implementation for why residual seeding
    // requires a residual-trained codebook. Called after buildMultiTier and loadMultiTier.
    void rebuildCentroidRPQSpace();

    // Post-hoc edge_lens computation from raw_flat_ without graph rebuild.
    // Computes d(x_i, x_j)² for each edge (i→j) using fp16 raw vectors.
    // Called from loadMultiTier when edge_lens.bin sidecar is absent.
    void computeEdgeLensFromRaw();

    // Approximate squared-L2 from a symmetric int8-encoded query to node_id.
    // Computes: ||q||² + ||x||² - 2 · dot(q_i8, x_i8) · max_q · max_x / 127².
    // q_i8 is the int8 encoding of q_rot; max_q is its per-vector scale; q_nsq = ||q_rot||².
    float sq8Dist(uint32_t node_id, const int8_t* q_i8, float max_q, float q_nsq) const {
        const int8_t* xc = sq8_codes_.data() + (size_t)node_id * sq8_dim_align_;
        int32_t dot = dot_s8_s8(q_i8, xc, sq8_dim_align_);
        float scale = max_q * sq8_max_[node_id] * (1.0f / (127.0f * 127.0f));
        if (is_inner_product_) [[unlikely]] return -((float)dot * scale);
        return q_nsq + sq8_norm_[node_id] - 2.0f * (float)dot * scale;
    }

    // Approximate squared-L2 from int8-encoded query to 8 nodes simultaneously.
    void sq8Dist8x(const uint32_t ids[8], const int8_t* q_i8,
                   float max_q, float q_nsq, float dists[8]) const {
        const int8_t* xc[8];
        for (int k = 0; k < 8; ++k) {
            xc[k] = sq8_codes_.data() + (size_t)ids[k] * sq8_dim_align_;
            __builtin_prefetch(&sq8_max_[ids[k]], 0, 1);
            __builtin_prefetch(&sq8_norm_[ids[k]], 0, 1);
        }
        int32_t dots[8] = {};
        dot_s8_s8_8x(q_i8, xc, sq8_dim_align_, dots);
        if (is_inner_product_) [[unlikely]] {
            const float inv127_2 = max_q * (1.0f / (127.0f * 127.0f));
            for (int k = 0; k < 8; ++k) dists[k] = -((float)dots[k] * sq8_max_[ids[k]] * inv127_2);
            return;
        }
#if defined(__AVX2__) && defined(__FMA__)
        {
            __m256i vid   = _mm256_loadu_si256((const __m256i*)ids);
            __m256 vmax   = _mm256_i32gather_ps(sq8_max_.data(),  vid, 4);
            __m256 vnorm  = _mm256_i32gather_ps(sq8_norm_.data(), vid, 4);
            __m256 vdots  = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)dots));
            __m256 base   = _mm256_add_ps(_mm256_set1_ps(q_nsq), vnorm);
            __m256 s2vmax = _mm256_mul_ps(_mm256_set1_ps(2.f * max_q * (1.f/(127.f*127.f))), vmax);
            _mm256_storeu_ps(dists, _mm256_fnmadd_ps(s2vmax, vdots, base));
        }
#else
        for (int k = 0; k < 8; ++k) {
            float scale = max_q * sq8_max_[ids[k]] * (1.0f / (127.0f * 127.0f));
            dists[k] = q_nsq + sq8_norm_[ids[k]] - 2.0f * (float)dots[k] * scale;
        }
#endif
    }

    // 16-way batch SQ8: uses dot_s8_s8_16x (AVX512VNNI: 16 acc zmm; AVX2: 2×8-way).
    void sq8Dist16x(const uint32_t ids[16], const int8_t* q_i8,
                    float max_q, float q_nsq, float dists[16]) const {
        const int8_t* xc[16];
        for (int k = 0; k < 16; ++k) {
            xc[k] = sq8_codes_.data() + (size_t)ids[k] * sq8_dim_align_;
            __builtin_prefetch(&sq8_max_[ids[k]], 0, 1);
            __builtin_prefetch(&sq8_norm_[ids[k]], 0, 1);
        }
        int32_t dots[16] = {};
        dot_s8_s8_16x(q_i8, xc, sq8_dim_align_, dots);
        if (is_inner_product_) [[unlikely]] {
            const float inv127_2 = max_q * (1.0f / (127.0f * 127.0f));
            for (int k = 0; k < 16; ++k) dists[k] = -((float)dots[k] * sq8_max_[ids[k]] * inv127_2);
            return;
        }
#if defined(__AVX512F__)
        {
            __m512i vid   = _mm512_loadu_si512(ids);
            __m512 vmax   = _mm512_i32gather_ps(vid, sq8_max_.data(), 4);
            __m512 vnorm  = _mm512_i32gather_ps(vid, sq8_norm_.data(), 4);
            __m512 vdots  = _mm512_cvtepi32_ps(_mm512_loadu_si512(dots));
            __m512 base   = _mm512_add_ps(_mm512_set1_ps(q_nsq), vnorm);
            __m512 s2vmax = _mm512_mul_ps(_mm512_set1_ps(2.f * max_q * (1.f/(127.f*127.f))), vmax);
            _mm512_storeu_ps(dists, _mm512_fnmadd_ps(s2vmax, vdots, base));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (int b = 0; b < 2; ++b) {
            __m256i vid   = _mm256_loadu_si256((const __m256i*)(ids  + b*8));
            __m256 vmax   = _mm256_i32gather_ps(sq8_max_.data(),  vid, 4);
            __m256 vnorm  = _mm256_i32gather_ps(sq8_norm_.data(), vid, 4);
            __m256 vdots  = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(dots + b*8)));
            __m256 base   = _mm256_add_ps(_mm256_set1_ps(q_nsq), vnorm);
            __m256 s2vmax = _mm256_mul_ps(_mm256_set1_ps(2.f * max_q * (1.f/(127.f*127.f))), vmax);
            _mm256_storeu_ps(dists + b*8, _mm256_fnmadd_ps(s2vmax, vdots, base));
        }
#else
        for (int k = 0; k < 16; ++k) {
            float scale = max_q * sq8_max_[ids[k]] * (1.0f / (127.0f * 127.0f));
            dists[k] = q_nsq + sq8_norm_[ids[k]] - 2.0f * (float)dots[k] * scale;
        }
#endif
    }

    // 32-way batch SQ8: 2×sq8Dist16x (acc+ssy = 2 zmm/vector ×32 = 64 zmm needed,
    // exceeds the 32 physical zmm; native 32x is impossible).
    // Halves flush count vs 16x: M=96 6→3 flushes, M=128 8→4 flushes.
    void sq8Dist32x(const uint32_t ids[32], const int8_t* q_i8,
                    float max_q, float q_nsq, float dists[32]) const {
        sq8Dist16x(ids,      q_i8, max_q, q_nsq, dists);
        sq8Dist16x(ids + 16, q_i8, max_q, q_nsq, dists + 16);
    }

    // Approximate squared-L2 from int8-encoded query to a SQ4-quantised node.
    // q_sum = Σ q_i8[d] (precomputed); sq4_min_[node_id] and sq4_max_[node_id]=range used.
    float sq4Dist(uint32_t node_id, const int8_t* q_i8, float max_q, float q_norm_sq,
                  int32_t q_sum) const {
        const uint8_t* xc = sq4CodesAt(node_id);
        const SQ4Meta& m = sq4MetaAt(node_id);
        int32_t dot_u = dot_q_sq4_asym(q_i8, xc, d_eff_);
        float scale = max_q / 127.f;
        float x_contrib = m.inv15 * (float)dot_u + m.min * (float)q_sum;
        if (is_inner_product_) [[unlikely]] return -(x_contrib * scale);
        return q_norm_sq + m.norm - 2.f * x_contrib * scale;
    }

    // Approximate squared-L2 from int8-encoded query to a SQ2-quantised node (asymmetric).
    // x_contrib = inv3 * dot_u + min * q_sum;  dist = q_norm_sq + norm - 2*x_contrib*scale
    float sq2Dist(uint32_t node_id, const int8_t* q_i8, float max_q, float q_norm_sq,
                  int32_t q_sum) const {
        const uint8_t* xc = sq2_codes_.data() + (size_t)node_id * sq2_stride_;
        const SQ2Meta& m = sq2_meta_[node_id];
        int32_t dot_u = dot_q_sq2_asym(q_i8, xc, d_eff_);
        const float scale = max_q / 127.f;
        float x_contrib = m.inv3 * (float)dot_u + m.min * (float)q_sum;
        return q_norm_sq + m.norm - 2.f * x_contrib * scale;
    }

    // 8-way batch SQ4 distance (asymmetric). Uses dot_q_sq4_asym_8x.
    void sq4Dist8x(const uint32_t ids[8], const int8_t* q_i8,
                   float max_q, float q_norm_sq, int32_t q_sum, float dists[8]) const {
        const uint8_t* xcs[8];
        for (int k = 0; k < 8; ++k)
            xcs[k] = sq4CodesAt(ids[k]);
        int32_t dots[8] = {};
        dot_q_sq4_asym_8x(q_i8, q_sum, xcs, d_eff_, dots);
        const float scale = max_q / 127.f;
        if (is_inner_product_) [[unlikely]] {
            for (int k = 0; k < 8; ++k) {
                const SQ4Meta& m = sq4MetaAt(ids[k]);
                dists[k] = -((m.inv15 * (float)dots[k] + m.min * (float)q_sum) * scale);
            }
            return;
        }
#if defined(__AVX2__) && defined(__FMA__)
        {
            float g_inv[8], g_nrm[8], g_min[8];
            sq4GatherMeta<8>(ids, g_inv, g_nrm, g_min);
            __m256 vinv15 = _mm256_loadu_ps(g_inv);
            __m256 vnorm  = _mm256_loadu_ps(g_nrm);
            __m256 vmin   = _mm256_loadu_ps(g_min);
            __m256 vdots    = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)dots));
            __m256 xc       = _mm256_fmadd_ps(vinv15, vdots, _mm256_mul_ps(vmin, _mm256_set1_ps((float)q_sum)));
            __m256 base     = _mm256_add_ps(_mm256_set1_ps(q_norm_sq), vnorm);
            _mm256_storeu_ps(dists, _mm256_fnmadd_ps(_mm256_set1_ps(2.f * scale), xc, base));
        }
#else
        for (int k = 0; k < 8; ++k) {
            const SQ4Meta& m = sq4MetaAt(ids[k]);
            float x_contrib = m.inv15 * (float)dots[k] + m.min * (float)q_sum;
            dists[k] = q_norm_sq + m.norm - 2.f * x_contrib * scale;
        }
#endif
    }

    // 8-way batch SQ2 distance (asymmetric). Uses dot_q_sq2_asym_8x.
    void sq2Dist8x(const uint32_t ids[8], const int8_t* q_i8,
                   float max_q, float q_norm_sq, int32_t q_sum, float dists[8]) const {
        const uint8_t* xcs[8];
        for (int k = 0; k < 8; ++k)
            xcs[k] = sq2_codes_.data() + (size_t)ids[k] * sq2_stride_;
        int32_t dots[8] = {};
        dot_q_sq2_asym_8x(q_i8, xcs, d_eff_, dots);
        const float scale = max_q / 127.f;
#if defined(__AVX2__) && defined(__FMA__)
        {
            const float* mf = (const float*)sq2_meta_.data();
            __m256i vid     = _mm256_loadu_si256((const __m256i*)ids);
            __m256i vstr    = _mm256_mullo_epi32(vid, _mm256_set1_epi32(4));
            __m256 vinv3    = _mm256_i32gather_ps(mf, _mm256_add_epi32(vstr, _mm256_set1_epi32(3)), 4);
            __m256 vnorm    = _mm256_i32gather_ps(mf, _mm256_add_epi32(vstr, _mm256_set1_epi32(2)), 4);
            __m256 vmin     = _mm256_i32gather_ps(mf, vstr, 4);
            __m256 vdots    = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)dots));
            __m256 xc       = _mm256_fmadd_ps(vinv3, vdots, _mm256_mul_ps(vmin, _mm256_set1_ps((float)q_sum)));
            __m256 base     = _mm256_add_ps(_mm256_set1_ps(q_norm_sq), vnorm);
            _mm256_storeu_ps(dists, _mm256_fnmadd_ps(_mm256_set1_ps(2.f * scale), xc, base));
        }
#else
        for (int k = 0; k < 8; ++k) {
            const SQ2Meta& m = sq2_meta_[ids[k]];
            float x_contrib = m.inv3 * (float)dots[k] + m.min * (float)q_sum;
            dists[k] = q_norm_sq + m.norm - 2.f * x_contrib * scale;
        }
#endif
    }

    // 16-way batch SQ2 (asymmetric). Uses dot_q_sq2_asym_16x kernel.
    void sq2Dist16x(const uint32_t ids[16], const int8_t* q_i8,
                    float max_q, float q_norm_sq, int32_t q_sum, float dists[16]) const {
        const uint8_t* xcs[16];
        for (int k = 0; k < 16; ++k)
            xcs[k] = sq2_codes_.data() + (size_t)ids[k] * sq2_stride_;
        int32_t dots[16] = {};
        dot_q_sq2_asym_16x(q_i8, xcs, d_eff_, dots);
        const float scale = max_q / 127.f;
#if defined(__AVX512F__)
        {
            const float* mf = (const float*)sq2_meta_.data();
            __m512i vid     = _mm512_loadu_si512(ids);
            __m512i vstr    = _mm512_mullo_epi32(vid, _mm512_set1_epi32(4));
            __m512 vinv3    = _mm512_i32gather_ps(_mm512_add_epi32(vstr, _mm512_set1_epi32(3)), mf, 4);
            __m512 vnorm    = _mm512_i32gather_ps(_mm512_add_epi32(vstr, _mm512_set1_epi32(2)), mf, 4);
            __m512 vmin     = _mm512_i32gather_ps(vstr, mf, 4);
            __m512 vdots    = _mm512_cvtepi32_ps(_mm512_loadu_si512(dots));
            __m512 xc       = _mm512_fmadd_ps(vinv3, vdots, _mm512_mul_ps(vmin, _mm512_set1_ps((float)q_sum)));
            __m512 base     = _mm512_add_ps(_mm512_set1_ps(q_norm_sq), vnorm);
            _mm512_storeu_ps(dists, _mm512_fnmadd_ps(_mm512_set1_ps(2.f * scale), xc, base));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (int b = 0; b < 2; ++b) {
            const float* mf = (const float*)sq2_meta_.data();
            __m256i vid     = _mm256_loadu_si256((const __m256i*)(ids  + b*8));
            __m256i vstr    = _mm256_mullo_epi32(vid, _mm256_set1_epi32(4));
            __m256 vinv3    = _mm256_i32gather_ps(mf, _mm256_add_epi32(vstr, _mm256_set1_epi32(3)), 4);
            __m256 vnorm    = _mm256_i32gather_ps(mf, _mm256_add_epi32(vstr, _mm256_set1_epi32(2)), 4);
            __m256 vmin     = _mm256_i32gather_ps(mf, vstr, 4);
            __m256 vdots    = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(dots + b*8)));
            __m256 xc       = _mm256_fmadd_ps(vinv3, vdots, _mm256_mul_ps(vmin, _mm256_set1_ps((float)q_sum)));
            __m256 base     = _mm256_add_ps(_mm256_set1_ps(q_norm_sq), vnorm);
            _mm256_storeu_ps(dists + b*8, _mm256_fnmadd_ps(_mm256_set1_ps(2.f * scale), xc, base));
        }
#else
        for (int k = 0; k < 16; ++k) {
            const SQ2Meta& m = sq2_meta_[ids[k]];
            float x_contrib = m.inv3 * (float)dots[k] + m.min * (float)q_sum;
            dists[k] = q_norm_sq + m.norm - 2.f * x_contrib * scale;
        }
#endif
    }

    // 16-way batch SQ4 (asymmetric). Uses dot_q_sq4_asym_16x.
    void sq4Dist16x(const uint32_t ids[16], const int8_t* q_i8,
                    float max_q, float q_norm_sq, int32_t q_sum, float dists[16]) const {
        const uint8_t* xcs[16];
        for (int k = 0; k < 16; ++k)
            xcs[k] = sq4CodesAt(ids[k]);
        int32_t dots[16] = {};
        dot_q_sq4_asym_16x(q_i8, q_sum, xcs, d_eff_, dots);
        const float scale = max_q / 127.f;
        if (is_inner_product_) [[unlikely]] {
            for (int k = 0; k < 16; ++k) {
                const SQ4Meta& m = sq4MetaAt(ids[k]);
                dists[k] = -((m.inv15 * (float)dots[k] + m.min * (float)q_sum) * scale);
            }
            return;
        }
#if defined(__AVX512F__)
        {
            float g_inv[16], g_nrm[16], g_min[16];
            sq4GatherMeta<16>(ids, g_inv, g_nrm, g_min);
            __m512 vinv15 = _mm512_loadu_ps(g_inv);
            __m512 vnorm  = _mm512_loadu_ps(g_nrm);
            __m512 vmin   = _mm512_loadu_ps(g_min);
            __m512 vdots    = _mm512_cvtepi32_ps(_mm512_loadu_si512(dots));
            __m512 xc       = _mm512_fmadd_ps(vinv15, vdots, _mm512_mul_ps(vmin, _mm512_set1_ps((float)q_sum)));
            __m512 base     = _mm512_add_ps(_mm512_set1_ps(q_norm_sq), vnorm);
            _mm512_storeu_ps(dists, _mm512_fnmadd_ps(_mm512_set1_ps(2.f * scale), xc, base));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (int b = 0; b < 2; ++b) {
            float g_inv[8], g_nrm[8], g_min[8];
            sq4GatherMeta<8>(ids + b*8, g_inv, g_nrm, g_min);
            __m256 vinv15 = _mm256_loadu_ps(g_inv);
            __m256 vnorm  = _mm256_loadu_ps(g_nrm);
            __m256 vmin   = _mm256_loadu_ps(g_min);
            __m256 vdots    = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(dots + b*8)));
            __m256 xc       = _mm256_fmadd_ps(vinv15, vdots, _mm256_mul_ps(vmin, _mm256_set1_ps((float)q_sum)));
            __m256 base     = _mm256_add_ps(_mm256_set1_ps(q_norm_sq), vnorm);
            _mm256_storeu_ps(dists + b*8, _mm256_fnmadd_ps(_mm256_set1_ps(2.f * scale), xc, base));
        }
#else
        for (int k = 0; k < 16; ++k) {
            const SQ4Meta& m = sq4MetaAt(ids[k]);
            float x_contrib = m.inv15 * (float)dots[k] + m.min * (float)q_sum;
            dists[k] = q_norm_sq + m.norm - 2.f * x_contrib * scale;
        }
#endif
    }

    // 32-way batch SQ4 (asymmetric). Uses dot_q_sq4_asym_32x.
    void sq4Dist32x(const uint32_t ids[32], const int8_t* q_i8,
                    float max_q, float q_norm_sq, int32_t q_sum, float dists[32]) const {
        const uint8_t* xcs[32];
        for (int k = 0; k < 32; ++k)
            xcs[k] = sq4CodesAt(ids[k]);
        int32_t dots[32] = {};
        dot_q_sq4_asym_32x(q_i8, q_sum, xcs, d_eff_, dots);
        const float scale = max_q / 127.f;
        if (is_inner_product_) [[unlikely]] {
            for (int k = 0; k < 32; ++k) {
                const SQ4Meta& m = sq4MetaAt(ids[k]);
                dists[k] = -((m.inv15 * (float)dots[k] + m.min * (float)q_sum) * scale);
            }
            return;
        }
#if defined(__AVX512F__)
        {
            const __m512 vs2 = _mm512_set1_ps(2.f * scale);
            const __m512 vns = _mm512_set1_ps(q_norm_sq);
            const __m512 vqs = _mm512_set1_ps((float)q_sum);
            for (int b = 0; b < 2; ++b) {
                float g_inv[16], g_nrm[16], g_min[16];
                sq4GatherMeta<16>(ids + b*16, g_inv, g_nrm, g_min);
                __m512 vinv15 = _mm512_loadu_ps(g_inv);
                __m512 vnorm  = _mm512_loadu_ps(g_nrm);
                __m512 vmin   = _mm512_loadu_ps(g_min);
                __m512 vdots  = _mm512_cvtepi32_ps(_mm512_loadu_si512(dots + b*16));
                __m512 xc     = _mm512_fmadd_ps(vinv15, vdots, _mm512_mul_ps(vmin, vqs));
                _mm512_storeu_ps(dists + b*16, _mm512_fnmadd_ps(vs2, xc, _mm512_add_ps(vns, vnorm)));
            }
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (int b = 0; b < 4; ++b) {
            float g_inv[8], g_nrm[8], g_min[8];
            sq4GatherMeta<8>(ids + b*8, g_inv, g_nrm, g_min);
            __m256 vinv15 = _mm256_loadu_ps(g_inv);
            __m256 vnorm  = _mm256_loadu_ps(g_nrm);
            __m256 vmin   = _mm256_loadu_ps(g_min);
            __m256 vdots     = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(dots + b*8)));
            __m256 xc        = _mm256_fmadd_ps(vinv15, vdots, _mm256_mul_ps(vmin, _mm256_set1_ps((float)q_sum)));
            __m256 base      = _mm256_add_ps(_mm256_set1_ps(q_norm_sq), vnorm);
            _mm256_storeu_ps(dists + b*8, _mm256_fnmadd_ps(_mm256_set1_ps(2.f * scale), xc, base));
        }
#else
        for (int k = 0; k < 32; ++k) {
            const SQ4Meta& m = sq4MetaAt(ids[k]);
            float x_contrib = m.inv15 * (float)dots[k] + m.min * (float)q_sum;
            dists[k] = q_norm_sq + m.norm - 2.f * x_contrib * scale;
        }
#endif
    }

    // 32-way batch SQ2 (asymmetric). Uses dot_q_sq2_asym_32x kernel.
    void sq2Dist32x(const uint32_t ids[32], const int8_t* q_i8,
                    float max_q, float q_norm_sq, int32_t q_sum, float dists[32]) const {
        const uint8_t* xcs[32];
        for (int k = 0; k < 32; ++k)
            xcs[k] = sq2_codes_.data() + (size_t)ids[k] * sq2_stride_;
        int32_t dots[32] = {};
        dot_q_sq2_asym_32x(q_i8, xcs, d_eff_, dots);
        const float scale = max_q / 127.f;
#if defined(__AVX512F__)
        {
            const float* mf  = (const float*)sq2_meta_.data();
            const __m512 vs2 = _mm512_set1_ps(2.f * scale);
            const __m512 vns = _mm512_set1_ps(q_norm_sq);
            const __m512 vqs = _mm512_set1_ps((float)q_sum);
            for (int b = 0; b < 2; ++b) {
                __m512i vid  = _mm512_loadu_si512(ids  + b*16);
                __m512i vstr = _mm512_mullo_epi32(vid, _mm512_set1_epi32(4));
                __m512 vinv3 = _mm512_i32gather_ps(_mm512_add_epi32(vstr,_mm512_set1_epi32(3)), mf, 4);
                __m512 vnorm = _mm512_i32gather_ps(_mm512_add_epi32(vstr,_mm512_set1_epi32(2)), mf, 4);
                __m512 vmin  = _mm512_i32gather_ps(vstr, mf, 4);
                __m512 vdots = _mm512_cvtepi32_ps(_mm512_loadu_si512(dots + b*16));
                __m512 xc    = _mm512_fmadd_ps(vinv3, vdots, _mm512_mul_ps(vmin, vqs));
                _mm512_storeu_ps(dists + b*16, _mm512_fnmadd_ps(vs2, xc, _mm512_add_ps(vns, vnorm)));
            }
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (int b = 0; b < 4; ++b) {
            const float* mf  = (const float*)sq2_meta_.data();
            __m256i vid      = _mm256_loadu_si256((const __m256i*)(ids  + b*8));
            __m256i vstr     = _mm256_mullo_epi32(vid, _mm256_set1_epi32(4));
            __m256 vinv3     = _mm256_i32gather_ps(mf, _mm256_add_epi32(vstr,_mm256_set1_epi32(3)), 4);
            __m256 vnorm     = _mm256_i32gather_ps(mf, _mm256_add_epi32(vstr,_mm256_set1_epi32(2)), 4);
            __m256 vmin      = _mm256_i32gather_ps(mf, vstr, 4);
            __m256 vdots     = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(dots + b*8)));
            __m256 xc        = _mm256_fmadd_ps(vinv3, vdots, _mm256_mul_ps(vmin, _mm256_set1_ps((float)q_sum)));
            __m256 base      = _mm256_add_ps(_mm256_set1_ps(q_norm_sq), vnorm);
            _mm256_storeu_ps(dists + b*8, _mm256_fnmadd_ps(_mm256_set1_ps(2.f * scale), xc, base));
        }
#else
        for (int k = 0; k < 32; ++k) {
            const SQ2Meta& m = sq2_meta_[ids[k]];
            float x_contrib = m.inv3 * (float)dots[k] + m.min * (float)q_sum;
            dists[k] = q_norm_sq + m.norm - 2.f * x_contrib * scale;
        }
#endif
    }

    // Approximate squared-L2 via single-node K=16 RoutingPQ scoring (IP LUT mode).
    // ip_table[M × 16] is the dequantized float IP table from gpq4_ip_table() (not the
    // uint8 vpshufb LUT). Assembles L2 = q_norm_sq + ||x_rpq||² - 2·ΣIP_subspace.
    float routingPQDist(uint32_t node_id, const float* ip_table, float q_norm_sq) const {
        const int M_PQ = routingPQM();
        const uint8_t* codes = routing_pq_codes_.data() + (size_t)node_id * M_PQ;
        float ip = 0.f;
#if defined(__AVX2__)
        {
            int s = 0;
            const __m256i vstep = _mm256_mullo_epi32(
                _mm256_set_epi32(7,6,5,4,3,2,1,0), _mm256_set1_epi32(ROUTING_PQ_K));
            __m256 vacc = _mm256_setzero_ps();
            for (; s + 8 <= M_PQ; s += 8) {
                __m256i vbase = _mm256_add_epi32(_mm256_set1_epi32(s * ROUTING_PQ_K), vstep);
                __m256i vidx  = _mm256_add_epi32(vbase,
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(codes + s))));
                vacc = _mm256_add_ps(vacc, _mm256_i32gather_ps(ip_table, vidx, 4));
            }
            __m128 lo = _mm256_castps256_ps128(vacc), hi = _mm256_extractf128_ps(vacc, 1);
            __m128 sv = _mm_add_ps(lo, hi);
            sv = _mm_add_ps(sv, _mm_movehl_ps(sv, sv));
            sv = _mm_add_ss(sv, _mm_shuffle_ps(sv, sv, 1));
            ip = _mm_cvtss_f32(sv);
            { const __m128i vstep4 = _mm_mullo_epi32(
                  _mm_set_epi32(3,2,1,0), _mm_set1_epi32(ROUTING_PQ_K));
              for (; s + 4 <= M_PQ; s += 4) {
                  __m128i vbase = _mm_add_epi32(_mm_set1_epi32(s * ROUTING_PQ_K), vstep4);
                  int raw4; memcpy(&raw4, codes + s, 4);
                  __m128i vidx = _mm_add_epi32(vbase,
                      _mm_cvtepu8_epi32(_mm_cvtsi32_si128(raw4)));
                  __m128 v4 = _mm_i32gather_ps(ip_table, vidx, 4);
                  __m128 r = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
                  ip += _mm_cvtss_f32(_mm_add_ss(r, _mm_shuffle_ps(r, r, 1)));
              } }
            for (; s < M_PQ; ++s) ip += ip_table[(size_t)s * ROUTING_PQ_K + codes[s]];
        }
#else
        for (int s = 0; s < M_PQ; ++s) ip += ip_table[(size_t)s * ROUTING_PQ_K + codes[s]];
#endif
        if (is_inner_product_) [[unlikely]] return -ip;
        return q_norm_sq + routing_pq_norm_sq_[node_id] - 2.0f * ip;
    }

    // Approximate squared-L2 via single-node K=16 RoutingPQ scoring (dist LUT mode).
    // dist_table[M × 16] holds ||q_sub - centroid||² values (from gpq4_dist_table()).
    // Contributions sum directly to L2 — no per-node norm load, no IP-to-L2 assembly.
    float routingPQDistL2(uint32_t node_id, const float* dist_table) const {
        const int M_PQ = routingPQM();
        const uint8_t* codes = routing_pq_codes_.data() + (size_t)node_id * M_PQ;
        float d = 0.f;
#if defined(__AVX2__)
        {
            int s = 0;
            const __m256i vstep = _mm256_mullo_epi32(
                _mm256_set_epi32(7,6,5,4,3,2,1,0), _mm256_set1_epi32(ROUTING_PQ_K));
            __m256 vacc = _mm256_setzero_ps();
            for (; s + 8 <= M_PQ; s += 8) {
                __m256i vbase = _mm256_add_epi32(_mm256_set1_epi32(s * ROUTING_PQ_K), vstep);
                __m256i vidx  = _mm256_add_epi32(vbase,
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(codes + s))));
                vacc = _mm256_add_ps(vacc, _mm256_i32gather_ps(dist_table, vidx, 4));
            }
            __m128 lo = _mm256_castps256_ps128(vacc), hi = _mm256_extractf128_ps(vacc, 1);
            __m128 sv = _mm_add_ps(lo, hi);
            sv = _mm_add_ps(sv, _mm_movehl_ps(sv, sv));
            sv = _mm_add_ss(sv, _mm_shuffle_ps(sv, sv, 1));
            d = _mm_cvtss_f32(sv);
            { const __m128i vstep4 = _mm_mullo_epi32(
                  _mm_set_epi32(3,2,1,0), _mm_set1_epi32(ROUTING_PQ_K));
              for (; s + 4 <= M_PQ; s += 4) {
                  __m128i vbase = _mm_add_epi32(_mm_set1_epi32(s * ROUTING_PQ_K), vstep4);
                  int raw4; memcpy(&raw4, codes + s, 4);
                  __m128i vidx = _mm_add_epi32(vbase,
                      _mm_cvtepu8_epi32(_mm_cvtsi32_si128(raw4)));
                  __m128 v4 = _mm_i32gather_ps(dist_table, vidx, 4);
                  __m128 r = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
                  d += _mm_cvtss_f32(_mm_add_ss(r, _mm_shuffle_ps(r, r, 1)));
              } }
            for (; s < M_PQ; ++s) d += dist_table[(size_t)s * ROUTING_PQ_K + codes[s]];
        }
#else
        for (int s = 0; s < M_PQ; ++s) d += dist_table[(size_t)s * ROUTING_PQ_K + codes[s]];
#endif
        return d;
    }

    // Inverted cluster lists and cluster adjacency, built lazily on the first search call
    // via std::call_once. Held behind unique_ptr so ArcFlareIndex stays movable
    // (std::once_flag is neither copyable nor movable).
    mutable std::unique_ptr<std::once_flag>    cluster_members_once_{std::make_unique<std::once_flag>()};
    // cluster_members_[c] = sorted list of node IDs assigned to cluster c. Used by the
    // cluster seeding step to enumerate candidate beam seeds for each probed cluster.
    mutable std::vector<std::vector<uint32_t>> cluster_members_;
    // cluster_neighbors_[c] = nearby cluster IDs for cluster c (precomputed inter-cluster
    // graph). Enables 2-level KMeans probe: check clusters adjacent to the top match.
    mutable std::vector<std::vector<uint32_t>> cluster_neighbors_;
    // cluster_local_blocks_[c] = routing PQ codes of cluster c's members packed in
    // gpq4_pack_block format: ceil(|members|/16) contiguous blocks of ((M+1)/2)*16 bytes.
    // Built alongside cluster_members_ when has_routing_pq_ is true.
    // Enables 16-at-a-time vpshufb batch scoring in seeding (vs scalar random access).
    mutable std::vector<std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>> cluster_local_blocks_;

    // SOAR / secondary-cluster state (stub declarations for encodeNewNodeMultiTier).
    bool                                         has_soar_        = false;
    std::vector<uint32_t>                        secondary_cid_;
    bool                                         has_global_sign_ = false;
    std::vector<uint8_t>                         global_sign_codes_;
    int                                          bq_stride_       = 0;
    int                                          tier1_n_         = 0;
    mutable std::vector<std::vector<uint32_t>>   secondary_cluster_members_;
    mutable std::vector<std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>> cluster_secondary_local_blocks_;
    // Wave 3: 32-vector FastScan flat hugepage-aligned arena built lazily for ScanTier (AVX2+).
    mutable std::unique_ptr<std::once_flag> scan_blocks32_once_{std::make_unique<std::once_flag>()};
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> scan_flat_blocks32_;
    mutable std::vector<size_t>                              scan_flat_off32_;
    mutable std::vector<int>                                 scan_flat_n32_;
    mutable std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> scan_sec_flat_blocks32_;
    mutable std::vector<size_t>                              scan_sec_flat_off32_;
    mutable std::vector<int>                                 scan_sec_flat_n32_;

public:
    // Direct constructor used by load() and unit tests.
    // raw_flat must be fp16-packed [N × D], matching the layout of raw_flat_.
    ArcFlareIndex(Property prop, SignQuantizer bq,
               std::unique_ptr<SoAGraph> graph,
               std::vector<uint32_t> eps,
               std::vector<uint16_t> raw_flat);
private:

    // Choose n diverse entry points from the graph using a k-means++-style
    // greedy farthest-first selection (by sign distance). Deterministic given seed.
    static std::vector<uint32_t> selectEntryPoints(
        const SoAGraph& graph, int n, uint32_t seed = 42);
};

} // namespace ArcFlare
