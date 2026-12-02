// sdks/python/src/arcflare_binding.cpp
// nanobind Python extension for ArcFlare.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "arcflare/Index.hpp"
#include "arcflare/HnswGraft.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/SoAGraph.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/MetricType.hpp"
#include "arcflare/SetIndex.hpp"

#include <algorithm>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace nb = nanobind;
namespace fs = std::filesystem;

using Float2D  = nb::ndarray<nb::numpy, float,   nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Float1D  = nb::ndarray<nb::numpy, float,   nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Int64_2D = nb::ndarray<nb::numpy, int64_t, nb::ndim<2>>;
using Int64_1D = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>;

// ----------------------------------------------------------------------------
// Helper: allocate an owned numpy int64 array and return as ndarray
// ----------------------------------------------------------------------------
static Int64_1D make_int64_1d(const std::vector<ArcFlare::SearchResult>& results,
                               int k)
{
    int64_t* buf = new int64_t[k];
    for (int i = 0; i < k; ++i)
        buf[i] = (i < static_cast<int>(results.size())) ?
                 static_cast<int64_t>(results[i].id) : -1;
    nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
    return Int64_1D(buf, {static_cast<size_t>(k)}, owner);
}

// ----------------------------------------------------------------------------
// Wrapper class
// ----------------------------------------------------------------------------
class PyArcFlare {
public:
    PyArcFlare(int dim, float alpha, int max_edges, bool angular,
               int k_clusters, int n_entry_points, int n_cluster_seeds)
    {
        prop_.dimension       = dim;
        prop_.alpha           = alpha;
        prop_.max_edges       = max_edges;
        prop_.k_clusters      = k_clusters;
        prop_.n_entry_points  = n_entry_points;
        prop_.n_cluster_seeds = n_cluster_seeds;
        prop_.gamma_enq       = 0.15f;
        prop_.gamma_term      = 0.35f;
        prop_.k_prime_factor  = 2.0f;
        prop_.metric = angular ? ArcFlare::MetricType::Angular
                                : ArcFlare::MetricType::L2;
    }

    // Build from a [N × D] float32 numpy array.
    void build(Float2D data, int n_threads, int batch_size)
    {
        const int n = static_cast<int>(data.shape(0));
        const int d = static_cast<int>(data.shape(1));
        if (d != prop_.dimension)
            throw std::invalid_argument("data dimension mismatch");

        const float* flat = data.data();

        // SignQuantizer
        ArcFlare::SignQuantizer bq;
        bq.init(d);
        bq.setRandomRotation(42);
        {
            int ns = std::min(n, 50000);
            std::vector<const float*> ptrs(ns);
            for (int i = 0; i < ns; ++i)
                ptrs[i] = flat + static_cast<size_t>(i) * d;
            bq.calibrateTau(ptrs, ns, prop_.metric);
        }

        // SoAGraph (words = ceil(D/64) to cover all dimensions)
        auto graph = std::make_unique<ArcFlare::SoAGraph>((d + 63) / 64);

        // Construct index
        index_ = std::make_unique<ArcFlare::ArcFlareIndex>(
            prop_, std::move(bq), std::move(graph),
            std::vector<uint32_t>{}, std::vector<uint16_t>{});

#ifdef _OPENMP
        if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
        n_threads = 1;
#endif
        for (int b = 0; b < n; b += batch_size) {
            int bn = std::min(batch_size, n - b);
            index_->insertBatch(flat + static_cast<size_t>(b) * d, bn, n_threads);
        }

        index_->buildMultiTier();
    }

    void save(const std::string& dir)
    {
        if (!index_) throw std::runtime_error("index not built");
        fs::create_directories(dir);
        index_->save(dir + "/aqindex");
        index_->saveMultiTier(dir);
    }

    void rebuild_brute_force(int k_neighbors, int n_threads, float new_alpha, int new_max_edges,
                              int k_cross = 0, int n_check = 0)
    {
        if (!index_) throw std::runtime_error("index not built");
        index_->rebuildGraphBruteForce(k_neighbors, n_threads, new_alpha, new_max_edges,
                                        k_cross, n_check);
    }

    void build_multi_tier(int n_threads, int routing_pq_m = 0,
                          float avq_threshold = std::numeric_limits<float>::quiet_NaN(),
                          bool soar = false, bool soar_orthogonal = false)
    {
        if (!index_) throw std::runtime_error("index not built");
        (void)n_threads;  // buildMultiTier uses OMP_NUM_THREADS internally
        if (routing_pq_m > 0)
            index_->setRoutingPQM(routing_pq_m);
        index_->buildMultiTier();
        if (!std::isnan(avq_threshold))
            index_->rebuildRoutingPQ(routing_pq_m > 0 ? routing_pq_m : 0, avq_threshold);
        if (soar)
            index_->enableSoarSecondary(soar_orthogonal);
    }

    // Rebuild the multi-tier index with a different k_clusters value.
    // Use after load() to refit K-means/PQ without rebuilding the graph.
    void rebuild_multi_tier(int k_clusters, int routing_pq_m, int n_threads)
    {
        if (!index_) throw std::runtime_error("index not loaded");
        (void)n_threads;
        if (k_clusters > 0)
            index_->prop().k_clusters = k_clusters;
        if (routing_pq_m > 0)
            index_->setRoutingPQM(routing_pq_m);
        index_->buildMultiTier();
    }

    void rebuild_self(int k_search, float gamma, int n_threads, float new_alpha, int new_max_edges)
    {
        if (!index_) throw std::runtime_error("index not built");
        index_->rebuildGraphSelf(k_search, gamma, n_threads, new_alpha, new_max_edges);
    }

    void rebuild_routing_pq(int routing_pq_m,
                            float avq_threshold = std::numeric_limits<float>::quiet_NaN(),
                            bool raw_space = false,
                            bool residual = false)
    {
        if (!index_) throw std::runtime_error("index not loaded");
        index_->rebuildRoutingPQ(routing_pq_m, avq_threshold, raw_space, residual);
    }

    void build_sq4_only()
    {
        if (!index_) throw std::runtime_error("index not loaded");
        index_->buildSQ4SQ2Only();
    }

    void build_sq4u()
    {
        if (!index_) throw std::runtime_error("index not loaded");
        index_->buildSQ4U();
    }

    void enable_soar_secondary(bool orthogonal = false)
    {
        if (!index_) throw std::runtime_error("index not loaded");
        index_->enableSoarSecondary(orthogonal);
    }

    bool has_sq4u() const { return index_ && index_->hasSQ4U(); }
    bool has_hnsw_upper() const { return index_ && index_->hasHnswUpper(); }

    void compact_tombstones()
    {
        if (!index_) throw std::runtime_error("index not built");
        index_->rebuild();
    }

    void reorder_locality(const std::string& mode)
    {
        if (!index_) throw std::runtime_error("index not built");
        ArcFlare::ArcFlareIndex::ReorderMode m = ArcFlare::ArcFlareIndex::ReorderMode::GORDER;
        if (mode == "bfs")    m = ArcFlare::ArcFlareIndex::ReorderMode::BFS;
        else if (mode == "rcm")    m = ArcFlare::ArcFlareIndex::ReorderMode::RCM;
        else if (mode == "gorder") m = ArcFlare::ArcFlareIndex::ReorderMode::GORDER;
        index_->reorderForLocality(m);
    }

    void load(const std::string& dir)
    {
        index_ = std::make_unique<ArcFlare::ArcFlareIndex>(
            ArcFlare::ArcFlareIndex::load(dir + "/aqindex"));
        index_->loadMultiTier(dir);
    }

    // Graft an hnswlib level-0 graph (and upper layers, when present in saveIndex) onto the loaded index,
    // rebuilding edges + derived overlays (RoutingPQ / neighbor codes / HnswUpper) in place.
    void graft_hnsw(const std::string& path)
    {
        if (!index_) throw std::runtime_error("index not loaded");
        ArcFlare::graftHnswGraph(*index_, path);
    }

    void graft_hnsw_upper(const std::string& path)
    {
        graft_hnsw(path);
    }

    void set_raw_flat(nb::ndarray<float, nb::shape<-1,-1>, nb::c_contig, nb::device::cpu> data)
    {
        if (!index_) throw std::runtime_error("index not loaded");
        index_->setRawFlat(data.data(), static_cast<int>(data.shape(0)), static_cast<int>(data.shape(1)));
    }

    // Returns id_to_external_ as a 1-D uint32 numpy array.
    // id_to_external[internal_id] == original_data_index.
    // Empty array when no reorder was applied.
    nb::ndarray<nb::numpy, uint32_t, nb::ndim<1>> get_id_to_external()
    {
        if (!index_) throw std::runtime_error("index not loaded");
        const auto& m = index_->idToExternal();
        const size_t n = m.size();
        if (n == 0) {
            // Return zero-length array; caller treats this as identity mapping.
            uint32_t* buf = new uint32_t[0];
            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<uint32_t*>(p); });
            return nb::ndarray<nb::numpy, uint32_t, nb::ndim<1>>(buf, {0}, owner);
        }
        uint32_t* buf = new uint32_t[n];
        std::memcpy(buf, m.data(), n * sizeof(uint32_t));
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<uint32_t*>(p); });
        return nb::ndarray<nb::numpy, uint32_t, nb::ndim<1>>(buf, {n}, owner);
    }

    // Single query → 1-D int64 array of k IDs.
    Int64_1D search(Float1D query, int k,
                    float gamma_enq, float gamma_term,
                    int n_probe, int max_visits, int rerank_factor,
                    int n_cluster_probe = 0, int ef = 0, int cap_cluster_members = 0,
                    float term_eps = -1.0f, float term_eps_fp16 = -1.0f,
                    int n_cluster_seeds = 0, int pool_extra = 0,
                    float adaptive_ef_threshold = -1.0f, int adaptive_ef_extended = 0,
                    int rerank_sq8 = 0, int angular_expand_n = 0,
                    float adaptive_probe_ratio = 0.0f, bool weighted_seed_budget = false,
                    int presort_seed_mult = 0, int crinn_no_improve_limit = 0,
                    int beam_rpq_filter_k = 0, float beam_rpq_gate_margin = -1.0f,
                    const std::string& beam_mode = "auto",
                    float seed_rpq_gate = -1.0f, float fp16_early_exit_factor = -1.0f,
                    int sq4_pfah = 0, float finger_gate_factor = -1.0f,
                    int scan_reorder = -1, int result_expansion = 0,
                    bool hnsw_seed = false, bool sq4u = false,
                    bool pf2hop = false, bool scan_tier = false)
    {
        if (!index_) throw std::runtime_error("index not loaded");
        int d = static_cast<int>(query.shape(0));
        std::vector<float> qvec(query.data(), query.data() + d);

        ArcFlare::SearchParameters params;
        params.k             = k;
        params.gamma_enq     = gamma_enq;
        params.gamma_term    = gamma_term;
        params.rerank_factor = rerank_factor;
        params.max_visits    = max_visits;
        if (n_probe != 0) params.n_probe = n_probe;  // negative → graph_entry (HNSW-like bypass)
        if (n_cluster_probe > 0) params.n_cluster_probe = n_cluster_probe;
        if (ef > 0) params.ef = ef;
        if (cap_cluster_members > 0) params.cap_cluster_members = cap_cluster_members;
        if (term_eps >= 0.0f) params.term_eps = term_eps;
        if (term_eps_fp16 >= 0.0f) params.term_eps_fp16 = term_eps_fp16;
        if (n_cluster_seeds > 0) params.n_cluster_seeds = n_cluster_seeds;
        if (pool_extra > 0) params.pool_extra = pool_extra;
        if (adaptive_ef_threshold >= 0.0f) params.adaptive_ef_threshold = adaptive_ef_threshold;
        if (adaptive_ef_extended > 0) params.adaptive_ef_extended = adaptive_ef_extended;
        if (rerank_sq8 > 0) params.rerank_sq8 = rerank_sq8;
        if (angular_expand_n > 0) params.angular_expand_n = angular_expand_n;
        if (adaptive_probe_ratio > 0.0f) params.adaptive_probe_ratio = adaptive_probe_ratio;
        params.weighted_seed_budget = weighted_seed_budget;
        if (presort_seed_mult > 0) params.presort_seed_mult = presort_seed_mult;
        if (crinn_no_improve_limit > 0) params.crinn_no_improve_limit = crinn_no_improve_limit;
        if (beam_rpq_filter_k > 0) params.beam_rpq_filter_k = beam_rpq_filter_k;
        if (beam_rpq_gate_margin >= 0.0f) params.beam_rpq_gate_margin = beam_rpq_gate_margin;
        if (beam_mode == "fp16")     params.beam_mode = ArcFlare::BeamMode::FP16;
        else if (beam_mode == "sq8") params.beam_mode = ArcFlare::BeamMode::SQ8;
        else if (beam_mode == "sq4") params.beam_mode = ArcFlare::BeamMode::SQ4;
        else if (beam_mode == "sq2") params.beam_mode = ArcFlare::BeamMode::SQ2;
        else if (beam_mode == "rpq") params.beam_mode = ArcFlare::BeamMode::RPQ;
        if (seed_rpq_gate >= 0.0f) params.seed_rpq_gate = seed_rpq_gate;
        if (fp16_early_exit_factor >= 0.0f) params.fp16_early_exit_factor = fp16_early_exit_factor;
        if (sq4_pfah > 0) params.sq4_pfah = sq4_pfah;
        if (finger_gate_factor >= 0.0f) params.finger_gate_factor = finger_gate_factor;
        params.scan_reorder = (scan_tier && scan_reorder <= 0) ? std::max(k * 16, 128) : scan_reorder;
        params.result_expansion = result_expansion;
        params.hnsw_seed = hnsw_seed;
        params.sq4u = sq4u;
        params.pf2hop = pf2hop;

        // Reused per thread (see arcflare_c.cpp): avoids re-zeroing the visited bitset every query.
        thread_local ArcFlare::SearchContext ctx;
        auto results = index_->search(qvec, params, ctx);
        return make_int64_1d(results, k);
    }

    // Batch query → 2-D int64 array [NQ × k]. OpenMP-parallel: one SearchContext per thread.
    Int64_2D search_batch(Float2D queries, int k,
                           float gamma_enq, float gamma_term,
                           int n_probe, int max_visits, int rerank_factor,
                           int n_threads = 0, int n_cluster_probe = 0, int ef = 0,
                           int cap_cluster_members = 0,
                           float term_eps = -1.0f, float term_eps_fp16 = -1.0f,
                           int n_cluster_seeds = 0, int pool_extra = 0,
                           float adaptive_ef_threshold = -1.0f, int adaptive_ef_extended = 0,
                           int rerank_sq8 = 0, int angular_expand_n = 0,
                           float adaptive_probe_ratio = 0.0f, bool weighted_seed_budget = false,
                           int presort_seed_mult = 0, int crinn_no_improve_limit = 0,
                           int beam_rpq_filter_k = 0, float beam_rpq_gate_margin = -1.0f,
                           const std::string& beam_mode = "auto",
                           float seed_rpq_gate = -1.0f, float fp16_early_exit_factor = -1.0f,
                           int sq4_pfah = 0, float finger_gate_factor = -1.0f,
                           int scan_reorder = -1, int result_expansion = 0,
                           bool hnsw_seed = false, bool sq4u = false,
                           bool pf2hop = false, bool scan_tier = false)
    {
        if (!index_) throw std::runtime_error("index not loaded");
        const int nq = static_cast<int>(queries.shape(0));
        const int d  = static_cast<int>(queries.shape(1));
        const float* flat = queries.data();

        ArcFlare::SearchParameters params;
        params.k             = k;
        params.gamma_enq     = gamma_enq;
        params.gamma_term    = gamma_term;
        params.rerank_factor = rerank_factor;
        params.max_visits    = max_visits;
        if (n_probe != 0) params.n_probe = n_probe;  // negative → graph_entry (HNSW-like bypass)
        if (n_cluster_probe > 0) params.n_cluster_probe = n_cluster_probe;
        if (ef > 0) params.ef = ef;
        if (cap_cluster_members > 0) params.cap_cluster_members = cap_cluster_members;
        if (term_eps >= 0.0f) params.term_eps = term_eps;
        if (term_eps_fp16 >= 0.0f) params.term_eps_fp16 = term_eps_fp16;
        if (n_cluster_seeds > 0) params.n_cluster_seeds = n_cluster_seeds;
        if (pool_extra > 0) params.pool_extra = pool_extra;
        if (adaptive_ef_threshold >= 0.0f) params.adaptive_ef_threshold = adaptive_ef_threshold;
        if (adaptive_ef_extended > 0) params.adaptive_ef_extended = adaptive_ef_extended;
        if (rerank_sq8 > 0) params.rerank_sq8 = rerank_sq8;
        if (angular_expand_n > 0) params.angular_expand_n = angular_expand_n;
        if (adaptive_probe_ratio > 0.0f) params.adaptive_probe_ratio = adaptive_probe_ratio;
        params.weighted_seed_budget = weighted_seed_budget;
        if (presort_seed_mult > 0) params.presort_seed_mult = presort_seed_mult;
        if (crinn_no_improve_limit > 0) params.crinn_no_improve_limit = crinn_no_improve_limit;
        if (beam_rpq_filter_k > 0) params.beam_rpq_filter_k = beam_rpq_filter_k;
        if (beam_rpq_gate_margin >= 0.0f) params.beam_rpq_gate_margin = beam_rpq_gate_margin;
        if (beam_mode == "fp16")     params.beam_mode = ArcFlare::BeamMode::FP16;
        else if (beam_mode == "sq8") params.beam_mode = ArcFlare::BeamMode::SQ8;
        else if (beam_mode == "sq4") params.beam_mode = ArcFlare::BeamMode::SQ4;
        else if (beam_mode == "sq2") params.beam_mode = ArcFlare::BeamMode::SQ2;
        else if (beam_mode == "rpq") params.beam_mode = ArcFlare::BeamMode::RPQ;
        if (seed_rpq_gate >= 0.0f) params.seed_rpq_gate = seed_rpq_gate;
        if (fp16_early_exit_factor >= 0.0f) params.fp16_early_exit_factor = fp16_early_exit_factor;
        if (sq4_pfah > 0) params.sq4_pfah = sq4_pfah;
        if (finger_gate_factor >= 0.0f) params.finger_gate_factor = finger_gate_factor;
        params.scan_reorder = (scan_tier && scan_reorder <= 0) ? std::max(k * 16, 128) : scan_reorder;
        params.result_expansion = result_expansion;
        params.hnsw_seed = hnsw_seed;
        params.sq4u = sq4u;
        params.pf2hop = pf2hop;

        // scantier-partition-major-batch-impl Step 3b: delegate to
        // ArcFlareIndex::searchBatch(queries, params, n_threads) instead of a hand-rolled
        // OpenMP loop over search(). This is the fix for F2 -- the OLD hand-rolled loop here
        // (and the one in arcflare_c.cpp) called search(query, params, ctx) directly, which
        // is exactly equivalent to what the new overload's beam-path branch does, but never
        // gave scan_reorder>0 a chance to reach searchScanTierBatch()'s partition-major
        // batching (that entry point didn't exist before this task). GIL is released for the
        // full call so the C++ OpenMP parallel region runs unimpeded, matching the previous
        // gil_scoped_release scope exactly.
        std::vector<std::vector<float>> qvecs(static_cast<size_t>(nq));
        for (int qi = 0; qi < nq; ++qi)
            qvecs[static_cast<size_t>(qi)].assign(flat + static_cast<size_t>(qi) * d,
                                                  flat + static_cast<size_t>(qi) * d + d);

        std::vector<std::vector<ArcFlare::SearchResult>> results;
        {
            nb::gil_scoped_release release;
            results = index_->searchBatch(qvecs, params, n_threads);
        }

        int64_t* buf = new int64_t[static_cast<size_t>(nq) * k];
        for (int qi = 0; qi < nq; ++qi) {
            const auto& r = results[static_cast<size_t>(qi)];
            for (int i = 0; i < k; ++i)
                buf[static_cast<size_t>(qi) * k + i] =
                    (i < static_cast<int>(r.size())) ? static_cast<int64_t>(r[static_cast<size_t>(i)].id) : -1;
        }

        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        return Int64_2D(buf,
                        {static_cast<size_t>(nq), static_cast<size_t>(k)},
                        owner);
    }

    size_t size() const { return index_ ? index_->size() : 0; }

private:
    ArcFlare::ArcFlareIndex::Property        prop_;
    std::unique_ptr<ArcFlare::ArcFlareIndex> index_;
};


// ----------------------------------------------------------------------------
// SetIndex (Jaccard ANN over sorted uint32 sets)
// ----------------------------------------------------------------------------
class PySetIndex {
public:
    using Int64Out = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>;
    PySetIndex(int R, int nn_k, float alpha, int sig_bits, int n_landmark, uint64_t seed,
               int nnd_iters, float nnd_delta)
    {
        if (R <= 0 || nn_k <= 0 || sig_bits < 0 || n_landmark < 0 || nnd_iters < 0)
            throw std::invalid_argument("SetIndex: R, nn_k must be > 0; sig_bits, n_landmark, nnd_iters >= 0");
        ArcFlare::SetIndexParams p;
        p.R = static_cast<uint32_t>(R);
        p.nn_k = static_cast<uint32_t>(nn_k);
        p.alpha = alpha;
        p.sig_bits = static_cast<uint32_t>(sig_bits);
        p.n_landmark = static_cast<uint32_t>(n_landmark);
        p.seed = seed;
        p.nnd_iters = static_cast<uint32_t>(nnd_iters);
        p.nnd_delta = nnd_delta;
        idx_ = std::make_unique<ArcFlare::SetIndex>(p);
    }

    using U64 = nb::ndarray<const uint64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using U32 = nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using I64 = nb::ndarray<const int64_t,  nb::ndim<1>, nb::c_contig, nb::device::cpu>;

    // CSR input: offsets[n+1], items[offsets[n]] (rows may be unsorted / hold duplicates).
    // Bound with .noconvert(): a wrong dtype is an error, never a silent astype wrap.
    void build(U64 offsets, U32 items, int n_threads) {
        if (offsets.size() < 1) throw std::invalid_argument("offsets must have n+1 entries");
        const size_t n = offsets.size() - 1;
        if (offsets.data()[n] != items.size())
            throw std::invalid_argument("offsets[n] must equal len(items)");
        if (n > 0xFFFFFFFEull) throw std::invalid_argument("too many rows");
        // The GIL stays held: SetIndex::build() must not overlap search()/load() (SetIndex.hpp), and
        // search()/load() run with the GIL, so holding it here serializes them with no extra lock.
        idx_->build(offsets.data(), items.data(), static_cast<uint32_t>(n), n_threads);  // strong guarantee
    }

    // q: int64 ids (the dtype ann-benchmarks passes); every id must fit in uint32. Bound with
    // .noconvert(): a float/other-int array raises TypeError instead of being silently truncated.
    Int64Out search(I64 q, int k, int ef, int rerank, int n_entry) {
        if (k < 0 || ef < 0 || rerank < 0 || n_entry < 0)
            throw std::invalid_argument("k, ef, rerank, n_entry must be >= 0");
        if (q.size() > 0xFFFFFFFFull) throw std::invalid_argument("query too long");
        thread_local std::vector<uint32_t> qbuf;
        qbuf.resize(q.size());
        for (size_t i = 0; i < q.size(); ++i) {
            const int64_t v = q.data()[i];
            if (v < 0 || v > 0xFFFFFFFFll) throw std::invalid_argument("query id out of uint32 range");
            qbuf[i] = static_cast<uint32_t>(v);
        }
        ArcFlare::SetSearchParams sp;
        sp.ef = static_cast<uint32_t>(ef);
        sp.rerank = static_cast<uint32_t>(rerank);
        sp.n_entry = static_cast<uint32_t>(n_entry);
        const size_t kk = std::min<size_t>(static_cast<size_t>(k), idx_->size());
        std::vector<uint32_t> ids(kk);
        std::vector<float> ds(kk);
        const uint32_t got = idx_->search(qbuf.data(), static_cast<uint32_t>(qbuf.size()),
                                          static_cast<uint32_t>(kk), sp, ids.data(), ds.data());
        std::unique_ptr<int64_t[]> buf(new int64_t[got ? got : 1]);
        for (uint32_t i = 0; i < got; ++i) buf[i] = static_cast<int64_t>(ids[i]);
        // the capsule takes ownership first; release() only after it exists, so nothing leaks if a
        // later step throws
        nb::capsule owner(buf.get(), [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        int64_t* raw = buf.release();
        return Int64Out(raw, {static_cast<size_t>(got)}, owner);
    }

    void save(const std::string& dir) const { idx_->save(dir); }
    void load(const std::string& dir) { idx_->load(dir); }
    size_t size() const { return idx_->size(); }

    nb::ndarray<nb::numpy, int64_t, nb::ndim<2>> search_batch(
            U64 q_off, U32 q_items, int k, int ef, int rerank, int n_entry, int n_threads) {
        if (k < 0 || ef < 0 || rerank < 0 || n_entry < 0)
            throw std::invalid_argument("k, ef, rerank, n_entry must be >= 0");
        if (q_off.size() < 1) throw std::invalid_argument("q_off must have nq+1 entries");
        const size_t nq = q_off.size() - 1;
        if (q_off.data()[nq] != q_items.size())
            throw std::invalid_argument("q_off[nq] must equal len(q_items)");
        if (nq > 0xFFFFFFFEull) throw std::invalid_argument("too many queries");
        ArcFlare::SetSearchParams sp;
        sp.ef = static_cast<uint32_t>(ef);
        sp.rerank = static_cast<uint32_t>(rerank);
        sp.n_entry = static_cast<uint32_t>(n_entry);
        const size_t kk = static_cast<size_t>(k);
        std::vector<uint32_t> ids(nq * kk, 0xFFFFFFFFu);
        std::vector<float> ds(nq * kk, 1.0f);
        idx_->searchBatch(q_off.data(), q_items.data(), static_cast<uint32_t>(nq),
                          static_cast<uint32_t>(kk), sp, n_threads, ids.data(), ds.data());
        std::unique_ptr<int64_t[]> buf(new int64_t[std::max<size_t>(1, nq * kk)]);
        for (size_t i = 0; i < nq * kk; ++i)
            buf[i] = (ids[i] == 0xFFFFFFFFu) ? -1LL : static_cast<int64_t>(ids[i]);
        nb::capsule owner(buf.get(), [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        int64_t* raw = buf.release();
        return nb::ndarray<nb::numpy, int64_t, nb::ndim<2>>(raw, {nq, kk}, owner);
    }

private:
    std::unique_ptr<ArcFlare::SetIndex> idx_;
};

NB_MODULE(arcflare_ext, m) {
    m.doc() = "ArcFlare ANN index — nanobind Python bindings";

    nb::class_<PyArcFlare>(m, "ArcFlare")
        .def(nb::init<int, float, int, bool, int, int, int>(),
             nb::arg("dim"),
             nb::arg("alpha")            = 1.2f,
             nb::arg("max_edges")        = 64,
             nb::arg("angular")          = false,
             nb::arg("k_clusters")       = 256,
             nb::arg("n_entry_points")   = 8,
             nb::arg("n_cluster_seeds")  = 32)
        .def("build",  &PyArcFlare::build,
             nb::arg("data"),
             nb::arg("n_threads")  = 0,
             nb::arg("batch_size") = 50000)
        .def("save",   &PyArcFlare::save,  nb::arg("dir"))
        .def("load",   &PyArcFlare::load,  nb::arg("dir"))
        .def("graft_hnsw", &PyArcFlare::graft_hnsw, nb::arg("path"),
             "Graft an hnswlib level-0 graph (saveIndex binary) onto the loaded index, "
             "rebuilding edges + RoutingPQ/neighbor overlays in place.")
        .def("graft_hnsw_upper", &PyArcFlare::graft_hnsw_upper, nb::arg("path"),
             "Graft an hnswlib graph + upper-layer seeding hierarchy onto the loaded index.")
        .def("set_raw_flat", &PyArcFlare::set_raw_flat, nb::arg("data"),
             "Inject fp16 raw vectors into a loaded index (enables fp16 beam, feef, FINGER gate).")
        .def("get_id_to_external", &PyArcFlare::get_id_to_external,
             "Return internal→external ID mapping (uint32 array). Empty if no reorder was applied.")
        .def("search", &PyArcFlare::search,
             nb::arg("query"),
             nb::arg("k"),
             nb::arg("gamma_enq")            = 0.20f,
             nb::arg("gamma_term")           = 0.40f,
             nb::arg("n_probe")              = 0,
             nb::arg("max_visits")           = 0,
             nb::arg("rerank_factor")        = 0,
             nb::arg("n_cluster_probe")      = 0,
             nb::arg("ef")                   = 0,
             nb::arg("cap_cluster_members")  = 0,
             nb::arg("term_eps")             = -1.0f,
             nb::arg("term_eps_fp16")        = -1.0f,
             nb::arg("n_cluster_seeds")      = 0,
             nb::arg("pool_extra")           = 0,
             nb::arg("adaptive_ef_threshold")= -1.0f,
             nb::arg("adaptive_ef_extended") = 0,
             nb::arg("rerank_sq8")           = 0,
             nb::arg("angular_expand_n")     = 0,
             nb::arg("adaptive_probe_ratio") = 0.0f,
             nb::arg("weighted_seed_budget") = false,
             nb::arg("presort_seed_mult")    = 0,
             nb::arg("crinn_no_improve_limit") = 0,
             nb::arg("beam_rpq_filter_k")    = 0,
             nb::arg("beam_rpq_gate_margin") = -1.0f,
             nb::arg("beam_mode")            = "auto",
             nb::arg("seed_rpq_gate")        = -1.0f,
             nb::arg("fp16_early_exit_factor") = -1.0f,
             nb::arg("sq4_pfah")             = 0,
             nb::arg("finger_gate_factor")   = -1.0f,
             nb::arg("scan_reorder")         = -1,
             nb::arg("result_expansion")     = 0,
             nb::arg("hnsw_seed")            = false,
             nb::arg("sq4u")                 = false,
             nb::arg("pf2hop")               = false,
             nb::arg("scan_tier")            = false)
        .def("search_batch", &PyArcFlare::search_batch,
             nb::arg("queries"),
             nb::arg("k"),
             nb::arg("gamma_enq")            = 0.20f,
             nb::arg("gamma_term")           = 0.40f,
             nb::arg("n_probe")              = 0,
             nb::arg("max_visits")           = 0,
             nb::arg("rerank_factor")        = 0,
             nb::arg("n_threads")            = 0,
             nb::arg("n_cluster_probe")      = 0,
             nb::arg("ef")                   = 0,
             nb::arg("cap_cluster_members")  = 0,
             nb::arg("term_eps")             = -1.0f,
             nb::arg("term_eps_fp16")        = -1.0f,
             nb::arg("n_cluster_seeds")      = 0,
             nb::arg("pool_extra")           = 0,
             nb::arg("adaptive_ef_threshold")= -1.0f,
             nb::arg("adaptive_ef_extended") = 0,
             nb::arg("rerank_sq8")           = 0,
             nb::arg("angular_expand_n")     = 0,
             nb::arg("adaptive_probe_ratio") = 0.0f,
             nb::arg("weighted_seed_budget") = false,
             nb::arg("presort_seed_mult")    = 0,
             nb::arg("crinn_no_improve_limit") = 0,
             nb::arg("beam_rpq_filter_k")    = 0,
             nb::arg("beam_rpq_gate_margin") = -1.0f,
             nb::arg("beam_mode")            = "auto",
             nb::arg("seed_rpq_gate")        = -1.0f,
             nb::arg("fp16_early_exit_factor") = -1.0f,
             nb::arg("sq4_pfah")             = 0,
             nb::arg("finger_gate_factor")   = -1.0f,
             nb::arg("scan_reorder")         = -1,
             nb::arg("result_expansion")     = 0,
             nb::arg("hnsw_seed")            = false,
             nb::arg("sq4u")                 = false,
             nb::arg("pf2hop")               = false,
             nb::arg("scan_tier")            = false)
        .def("rebuild_brute_force", &PyArcFlare::rebuild_brute_force,
             nb::arg("k_neighbors")  = 64,
             nb::arg("n_threads")    = 0,
             nb::arg("new_alpha")    = -1.0f,
             nb::arg("new_max_edges") = -1,
             nb::arg("k_cross")      = 0,
             nb::arg("n_check")      = 0)
        .def("build_multi_tier", &PyArcFlare::build_multi_tier,
             nb::arg("n_threads") = 0,
             nb::arg("routing_pq_m") = 0,
             nb::arg("avq_threshold") = std::numeric_limits<float>::quiet_NaN(),
             nb::arg("soar") = false,
             nb::arg("soar_orthogonal") = false)
        .def("rebuild_multi_tier", &PyArcFlare::rebuild_multi_tier,
             nb::arg("k_clusters")   = 0,
             nb::arg("routing_pq_m") = 0,
             nb::arg("n_threads")    = 0)
        .def("rebuild_self", &PyArcFlare::rebuild_self,
             nb::arg("k_search")     = 40,
             nb::arg("gamma")        = 0.30f,
             nb::arg("n_threads")    = 0,
             nb::arg("new_alpha")    = -1.0f,
             nb::arg("new_max_edges") = -1)
        .def("rebuild_routing_pq", &PyArcFlare::rebuild_routing_pq,
             nb::arg("routing_pq_m") = 0,
             nb::arg("avq_threshold") = std::numeric_limits<float>::quiet_NaN(),
             nb::arg("raw_space") = false,
             nb::arg("residual") = false)
        .def("build_sq4_only", &PyArcFlare::build_sq4_only)
        .def("build_sq4u", &PyArcFlare::build_sq4u)
        .def("enable_soar_secondary", &PyArcFlare::enable_soar_secondary,
             nb::arg("orthogonal") = false)
        .def("has_sq4u", &PyArcFlare::has_sq4u)
        .def("has_hnsw_upper", &PyArcFlare::has_hnsw_upper)
        .def("reorder_locality", &PyArcFlare::reorder_locality,
             nb::arg("mode") = "gorder")
        .def("compact_tombstones", &PyArcFlare::compact_tombstones,
             "Compact tombstoned nodes (required before reorder_locality)")
        .def("__len__", &PyArcFlare::size);

    nb::class_<PySetIndex>(m, "SetIndex")
        .def(nb::init<int, int, float, int, int, uint64_t, int, float>(),
             nb::arg("R") = 48, nb::arg("nn_k") = 64, nb::arg("alpha") = 1.2f,
             nb::arg("sig_bits") = 0, nb::arg("n_landmark") = 64, nb::arg("seed") = 42,
             nb::arg("nnd_iters") = 12, nb::arg("nnd_delta") = 0.001f)
        .def("build", &PySetIndex::build,
             nb::arg("offsets").noconvert(), nb::arg("items").noconvert(), nb::arg("n_threads") = 0,
             "Build from CSR: offsets uint64[n+1], items uint32[nnz].")
        .def("search", &PySetIndex::search,
             nb::arg("q").noconvert(), nb::arg("k"), nb::arg("ef") = 64, nb::arg("rerank") = 0,
             nb::arg("n_entry") = 0,
             "Top-k ids (ascending 1-Jaccard). q is a contiguous int64 array of set elements (other dtypes raise TypeError).")
        .def("search_batch", &PySetIndex::search_batch,
             nb::arg("q_off").noconvert(), nb::arg("q_items").noconvert(), nb::arg("k"),
             nb::arg("ef") = 64, nb::arg("rerank") = 0, nb::arg("n_entry") = 0, nb::arg("n_threads") = 0,
             "Batch Jaccard search over CSR queries.")
        .def("save", &PySetIndex::save, nb::arg("dir"))
        .def("load", &PySetIndex::load, nb::arg("dir"))
        .def("__len__", &PySetIndex::size);
}
