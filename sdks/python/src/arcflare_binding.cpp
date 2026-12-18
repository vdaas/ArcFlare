// sdks/python/src/arcflare_binding.cpp
// nanobind Python extension for ArcFlare.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "arcflare/ArcFlare.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/Compiler.hpp"
#include "arcflare/HnswBuild.hpp"
#include "arcflare/HnswGraft.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/SoAGraph.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/MetricType.hpp"
#include "arcflare/SetIndex.hpp"
#include "arcflare/BinaryIndex.hpp"

#include <algorithm>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace nb = nanobind;
namespace fs = std::filesystem;

using Float2D  = nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Float1D  = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Uint8_2D = nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Uint8_1D = nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Int32_2D = nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Int64_2D = nb::ndarray<nb::numpy, int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Int64_1D = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// ----------------------------------------------------------------------------
// Wrapper class
// ----------------------------------------------------------------------------
class PyArcFlare {
public:
    PyArcFlare(int dim, float alpha, int max_edges, bool angular,
               int k_clusters, int n_entry_points, int n_cluster_seeds)
    {
        if (dim <= 0 || dim > 65535 || max_edges < 0 || k_clusters < 0 ||
            n_entry_points < 0 || n_cluster_seeds < 0)
            throw std::invalid_argument("invalid index construction parameter");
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
    void build(Float2D data, int n_threads, int batch_size, bool enable_multi_tier = true)
    {
        if (data.shape(0) == 0 ||
            data.shape(0) > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            data.shape(1) > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("data shape out of bounds");
        const int n = static_cast<int>(data.shape(0));
        const int d = static_cast<int>(data.shape(1));
        if (d != prop_.dimension)
            throw std::invalid_argument("data dimension mismatch");
        if (batch_size <= 0)
            throw std::invalid_argument("batch_size must be positive");

        const float* flat = data.data();

        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);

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
        for (int b = 0; b < n;) {
            int bn = std::min(batch_size, n - b);
            index_->insertBatch(flat + static_cast<size_t>(b) * d, bn, n_threads);
            b += bn;
        }

        if (enable_multi_tier) {
            index_->buildMultiTier();
        } else {
            index_->buildMultiTierLight();
        }
    }

    // Chunked uint8 build: avoids allocating a full N x D float32 matrix in Python.
    void build_u8(Uint8_2D data, int n_threads, int batch_size, bool enable_multi_tier = true)
    {
        if (data.shape(0) == 0 ||
            data.shape(0) > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            data.shape(1) > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("data shape out of bounds");
        const int n = static_cast<int>(data.shape(0));
        const int d = static_cast<int>(data.shape(1));
        if (d != prop_.dimension)
            throw std::invalid_argument("data dimension mismatch");
        if (batch_size <= 0)
            throw std::invalid_argument("batch_size must be positive");

        const uint8_t* raw_u8 = data.data();
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);

        ArcFlare::SignQuantizer bq;
        bq.init(d);
        bq.setRandomRotation(42);
        {
            const int ns = std::min(n, 50000);
            std::vector<float> cal_buf(static_cast<size_t>(ns) * d);
            for (size_t k = 0; k < static_cast<size_t>(ns) * d; ++k) {
                cal_buf[k] = static_cast<float>(raw_u8[k]);
            }
            std::vector<const float*> ptrs(ns);
            for (int i = 0; i < ns; ++i)
                ptrs[i] = cal_buf.data() + static_cast<size_t>(i) * d;
            bq.calibrateTau(ptrs, ns, prop_.metric);
        }

        auto graph = std::make_unique<ArcFlare::SoAGraph>((d + 63) / 64);
        index_ = std::make_unique<ArcFlare::ArcFlareIndex>(
            prop_, std::move(bq), std::move(graph),
            std::vector<uint32_t>{}, std::vector<uint16_t>{});

#ifdef _OPENMP
        if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
        n_threads = 1;
#endif
        const int chunk = std::min(batch_size, n);
        std::vector<float> f32_buf(static_cast<size_t>(chunk) * d);
        for (int b = 0; b < n;) {
            const int bn = std::min(batch_size, n - b);
            const size_t total_elems = static_cast<size_t>(bn) * d;
            const uint8_t* src = raw_u8 + static_cast<size_t>(b) * d;
            for (size_t k = 0; k < total_elems; ++k) f32_buf[k] = static_cast<float>(src[k]);
            index_->insertBatch(f32_buf.data(), bn, n_threads);
            b += bn;
        }
        std::vector<float>().swap(f32_buf);

        if (enable_multi_tier) {
            index_->buildMultiTier();
        } else {
            index_->buildMultiTierLight();
        }
    }

    void save(const std::string& dir)
    {
        nb::gil_scoped_release release;
        std::shared_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not built");
        fs::create_directories(dir);
        index_->save(dir + "/aqindex");
        index_->saveMultiTier(dir);
    }

    void rebuild_brute_force(int k_neighbors, int n_threads, float new_alpha, int new_max_edges,
                              int k_cross = 0, int n_check = 0)
    {
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not built");
        index_->rebuildGraphBruteForce(k_neighbors, n_threads, new_alpha, new_max_edges,
                                        k_cross, n_check);
    }

    void build_multi_tier(int n_threads, int routing_pq_m = 0,
                          float avq_threshold = std::numeric_limits<float>::quiet_NaN())
    {
        (void)n_threads;  // buildMultiTier uses OMP_NUM_THREADS internally
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not built");
        if (routing_pq_m > 0)
            index_->setRoutingPQM(routing_pq_m);
        index_->buildMultiTier();
        if (!std::isnan(avq_threshold))
            index_->rebuildRoutingPQ(routing_pq_m > 0 ? routing_pq_m : 0, avq_threshold);
    }

    // Rebuild the multi-tier index with a different k_clusters value.
    // Use after load() to refit K-means/PQ without rebuilding the graph.
    void rebuild_multi_tier(int k_clusters, int routing_pq_m, int n_threads)
    {
        (void)n_threads;
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not loaded");
        if (k_clusters > 0)
            index_->prop().k_clusters = k_clusters;
        if (routing_pq_m > 0)
            index_->setRoutingPQM(routing_pq_m);
        index_->buildMultiTier();
    }

    void rebuild_self(int k_search, float gamma, int n_threads, float new_alpha, int new_max_edges)
    {
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not built");
        index_->rebuildGraphSelf(k_search, gamma, n_threads, new_alpha, new_max_edges);
    }

    void rebuild_routing_pq(int routing_pq_m,
                            float avq_threshold = std::numeric_limits<float>::quiet_NaN(),
                            bool raw_space = false,
                            bool residual = false)
    {
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not loaded");
        index_->rebuildRoutingPQ(routing_pq_m, avq_threshold, raw_space, residual);
    }

    void build_sq4u(int pca_dim = 0)
    {
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not loaded");
        index_->buildSQ4U(pca_dim);
    }

    void build_sq4u_ood(int pca_dim, Float2D learn_data)
    {
        if (static_cast<int>(learn_data.shape(1)) != prop_.dimension) {
            throw std::invalid_argument("build_sq4u_ood: learn_data dimension mismatch");
        }
        const float* ptr = learn_data.data();
        const size_t n_learn = learn_data.shape(0);
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not loaded");
        index_->buildSQ4U(pca_dim, ptr, n_learn);
    }

    void inject_ood_edges(Int32_2D learn_nbrs, int k_use = 24, int max_extra_deg = 24, int max_total_deg = 96)
    {
        const size_t n_learn = learn_nbrs.shape(0);
        const int k_nbrs = static_cast<int>(learn_nbrs.shape(1));
        const int32_t* ptr = learn_nbrs.data();
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not loaded");
        index_->injectOodEdges(ptr, n_learn, k_nbrs, k_use, max_extra_deg, max_total_deg);
    }

    void retrain_kmeans(int k_clusters)
    {
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not loaded");
        index_->retrainKMeans(k_clusters);
    }

    bool has_sq4u() const {
        nb::gil_scoped_release release;
        std::shared_lock<std::shared_mutex> lk(rw_mu_);
        return index_ && index_->hasSQ4U();
    }
    bool has_hnsw_upper() const {
        nb::gil_scoped_release release;
        std::shared_lock<std::shared_mutex> lk(rw_mu_);
        return index_ && index_->hasHnswUpper();
    }

    void compact_tombstones()
    {
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not built");
        index_->rebuild();
    }

    void reorder_locality(std::string_view mode)
    {
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not built");
        ArcFlare::ArcFlareIndex::ReorderMode m = ArcFlare::ArcFlareIndex::ReorderMode::GORDER;
        if (mode == "bfs")    m = ArcFlare::ArcFlareIndex::ReorderMode::BFS;
        else if (mode == "rcm")    m = ArcFlare::ArcFlareIndex::ReorderMode::RCM;
        else if (mode == "gorder") m = ArcFlare::ArcFlareIndex::ReorderMode::GORDER;
        index_->reorderForLocality(m);
    }

    void load(const std::string& dir)
    {
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        index_ = std::make_unique<ArcFlare::ArcFlareIndex>(
            ArcFlare::ArcFlareIndex::load(dir + "/aqindex"));
        index_->loadMultiTier(dir, /*lazy_rpq_store=*/true);
        index_->releaseRedundantRawFp16();
    }

    // Graft an hnswlib level-0 graph (and upper layers, when present in saveIndex) onto the loaded index,
    // rebuilding edges + derived overlays (RoutingPQ / neighbor codes / HnswUpper) in place.
    void graft_hnsw(const std::string& path)
    {
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not loaded");
        ArcFlare::graftHnswGraph(*index_, path);
    }

    // Native HNSW construction (level 0 + upper layers for hnsw_seed) from the stored vectors.
    // Call after build()/build_multi_tier() and before reorder_locality().
    void build_hnsw(int M, int ef_construction, int n_threads, uint64_t seed,
                    float alpha = 1.0f, bool keep_pruned = false, int m0 = 0, int upper_m = 0)
    {
        if (M < 2 || ef_construction < 1 || n_threads < 0)
            throw std::invalid_argument("build_hnsw: M must be >= 2, ef_construction >= 1, n_threads >= 0");
        if (!(alpha >= 1.0f) || m0 < 0 || upper_m < 0)
            throw std::invalid_argument("build_hnsw: alpha must be >= 1.0, m0 >= 0, and upper_m >= 0");
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not built");
        ArcFlare::HnswBuildParams hp;
        hp.M = M; hp.ef_construction = ef_construction; hp.n_threads = n_threads; hp.seed = seed;
        hp.alpha = alpha; hp.keep_pruned = keep_pruned; hp.M0 = m0; hp.M_upper = upper_m;
        ArcFlare::buildHnswGraph(*index_, hp);
    }

    void set_raw_flat(Float2D data)
    {
        if (data.shape(0) > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            data.shape(1) > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("array shape exceeds INT_MAX");
        const float* flat = data.data();
        const int n = static_cast<int>(data.shape(0));
        const int d = static_cast<int>(data.shape(1));
        nb::gil_scoped_release release;
        std::unique_lock<std::shared_mutex> lk(rw_mu_);
        if (!index_) throw std::runtime_error("index not loaded");
        index_->setRawFlat(flat, n, d);
    }

    // Returns id_to_external_ as a 1-D uint32 numpy array.
    // id_to_external[internal_id] == original_data_index.
    // Empty array when no reorder was applied.
    nb::ndarray<nb::numpy, uint32_t, nb::ndim<1>> get_id_to_external()
    {
        std::vector<uint32_t> copy;
        {
            nb::gil_scoped_release release;
            std::shared_lock<std::shared_mutex> lk(rw_mu_);
            if (!index_) throw std::runtime_error("index not loaded");
            copy = index_->idToExternal();
        }
        const size_t n = copy.size();
        if (n == 0) {
            // Return zero-length array; caller treats this as identity mapping.
            uint32_t* buf = new uint32_t[0];
            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<uint32_t*>(p); });
            return nb::ndarray<nb::numpy, uint32_t, nb::ndim<1>>(buf, {0}, owner);
        }
        uint32_t* buf = new uint32_t[n];
        std::memcpy(buf, copy.data(), n * sizeof(uint32_t));
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<uint32_t*>(p); });
        return nb::ndarray<nb::numpy, uint32_t, nb::ndim<1>>(buf, {n}, owner);
    }

    static ArcFlare::SearchParameters make_search_params(
            int k, int n_probe, int max_visits, int rerank_factor,
            int n_cluster_probe, int ef, int cap_cluster_members,
            float term_eps, int n_cluster_seeds, float adaptive_probe_ratio,
            int presort_seed_mult, std::string_view beam_mode,
            int scan_reorder, bool hnsw_seed, bool sq4u,
            bool pf2hop, bool scan_tier, bool perdim_sq8, int rerank_n)
    {
        ArcFlare::SearchParameters params;
        params.k             = k;
        params.rerank_factor = rerank_factor;
        params.max_visits    = max_visits;
        if (n_probe != 0) params.n_probe = n_probe;  // negative -> graph_entry (HNSW-like bypass)
        if (n_cluster_probe > 0) params.n_cluster_probe = n_cluster_probe;
        if (ef > 0) params.ef = ef;
        if (cap_cluster_members > 0) params.cap_cluster_members = cap_cluster_members;
        if (term_eps >= 0.0f) params.term_eps = term_eps;
        if (n_cluster_seeds > 0) params.n_cluster_seeds = n_cluster_seeds;
        if (adaptive_probe_ratio > 0.0f) params.adaptive_probe_ratio = adaptive_probe_ratio;
        if (presort_seed_mult > 0) params.presort_seed_mult = presort_seed_mult;
        if (beam_mode == "fp16")      params.beam_mode = ArcFlare::BeamMode::FP16;
        else if (beam_mode == "sq4u") params.beam_mode = ArcFlare::BeamMode::SQ4U;
        const int k16 = static_cast<int>(std::min<int64_t>(static_cast<int64_t>(k) * 16, std::numeric_limits<int>::max()));
        params.scan_reorder = (scan_tier && scan_reorder <= 0) ? std::max(k16, 128) : scan_reorder;
        params.hnsw_seed = hnsw_seed;
        params.sq4u = sq4u;
        params.pf2hop = pf2hop;
        params.perdim_sq8 = perdim_sq8;
        if (rerank_n > 0)               params.rerank_n = rerank_n;
        return params;
    }

    // Configure and cache search parameters + warm up lazy index caches once.
    void set_query_params(int k = 10,
                          int n_probe = 0, int max_visits = 0, int rerank_factor = 0,
                          int n_cluster_probe = 0, int ef = 0, int cap_cluster_members = 0,
                          float term_eps = -1.0f,
                          int n_cluster_seeds = 0,
                          float adaptive_probe_ratio = 0.0f,
                          int presort_seed_mult = 0,
                          std::string_view beam_mode = "auto",
                          int scan_reorder = -1,
                          bool hnsw_seed = false, bool sq4u = false,
                          bool pf2hop = false, bool scan_tier = false,
                          bool perdim_sq8 = false, int rerank_n = 0)
    {
        if (k < 0) throw std::invalid_argument("k must be non-negative");
        ArcFlare::SearchParameters p = make_search_params(
            k, n_probe, max_visits, rerank_factor, n_cluster_probe, ef,
            cap_cluster_members, term_eps, n_cluster_seeds, adaptive_probe_ratio,
            presort_seed_mult, beam_mode, scan_reorder, hnsw_seed, sq4u,
            pf2hop, scan_tier, perdim_sq8, rerank_n);
        {
            std::shared_lock<std::shared_mutex> lk(rw_mu_);
            if (!index_) throw std::runtime_error("index not loaded");
            index_->warmupSearchCaches(p);
        }
        cached_params_ = p;
        has_cached_params_ = true;
    }

    // Bind query & output buffers outside the timed query loop.
    void prepare_query(Float1D query, Int64_1D out)
    {
        if (!has_cached_params_) throw std::runtime_error("call set_query_params() first");
        const size_t k_sz = out.shape(0);
        if (k_sz > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("out length exceeds INT_MAX");
        const size_t d_sz = query.shape(0);
        if (d_sz > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("query dimension exceeds INT_MAX");
        {
            std::shared_lock<std::shared_mutex> lk(rw_mu_);
            if (!index_) throw std::runtime_error("index not loaded");
            if (static_cast<int>(d_sz) != index_->dim())
                throw std::invalid_argument("query dimension mismatch");
        }
        prep_q_holder_   = query;
        prep_out_holder_ = out;
        prep_q_ptr_      = query.data();
        prep_q_dim_      = static_cast<int>(d_sz);
        prep_out_ptr_    = out.data();
        prep_k_          = static_cast<int>(k_sz);
        prep_params_     = cached_params_;
        prep_params_.k   = prep_k_;
        if (prep_k_ > 256) {
            prep_ids_.resize(static_cast<size_t>(prep_k_));
            prep_dists_.resize(static_cast<size_t>(prep_k_));
        }
    }

    // Zero-argument single-query execution using buffers bound by prepare_query().
    void run_prepared_query()
    {
        if (!prep_q_ptr_ || !prep_out_ptr_) [[unlikely]]
            throw std::runtime_error("call prepare_query() first");
        if (prep_k_ <= 0) [[unlikely]]
            return;

        uint32_t ids_stack[256];
        float    dists_stack[256];
        uint32_t* ids_ptr   = (prep_k_ > 256) ? prep_ids_.data() : ids_stack;
        float*    dists_ptr = (prep_k_ > 256) ? prep_dists_.data() : dists_stack;

        {
            std::shared_lock<std::shared_mutex> lk(rw_mu_);
            if (!index_) [[unlikely]] throw std::runtime_error("index not loaded");
            index_->searchFlat(prep_q_ptr_, prep_q_dim_, prep_params_, prep_ctx_, ids_ptr, dists_ptr);
        }
        constexpr uint32_t kInvalid = std::numeric_limits<uint32_t>::max();
        for (int i = 0; i < prep_k_; ++i)
            prep_out_ptr_[i] = (ids_ptr[i] == kInvalid) ? -1 : static_cast<int64_t>(ids_ptr[i]);
    }

    // Bind batch queries & output buffers and pre-size scratch outside the timed loop.
    void prepare_batch_query(Float2D queries, Int64_2D out, int n_threads = 0)
    {
        if (!has_cached_params_) throw std::runtime_error("call set_query_params() first");
        const size_t nq_sz = queries.shape(0);
        const size_t d_sz  = queries.shape(1);
        const size_t out_n = out.shape(0);
        const size_t k_sz  = out.shape(1);
        if (nq_sz != out_n)
            throw std::invalid_argument("queries and out row counts must match");
        if (nq_sz > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            d_sz  > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            k_sz  > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("batch shape exceeds INT_MAX");
        if (nq_sz > 0 && k_sz > 0 &&
            nq_sz > std::numeric_limits<size_t>::max() / k_sz / sizeof(int64_t))
            throw std::invalid_argument("result buffer size overflow");
        {
            std::shared_lock<std::shared_mutex> lk(rw_mu_);
            if (!index_) throw std::runtime_error("index not loaded");
            if (nq_sz > 0 && static_cast<int>(d_sz) != index_->dim())
                throw std::invalid_argument("queries dimension mismatch");
        }
        batch_q_holder_   = queries;
        batch_out_holder_ = out;
        batch_q_ptr_      = queries.data();
        batch_nq_         = static_cast<int>(nq_sz);
        batch_d_          = static_cast<int>(d_sz);
        batch_out_ptr_    = out.data();
        batch_k_          = static_cast<int>(k_sz);
        batch_n_threads_  = n_threads;
        batch_params_     = cached_params_;
        batch_params_.k   = batch_k_;
        const size_t total = nq_sz * k_sz;
        if (batch_ids_scratch_.size() < total) {
            batch_ids_scratch_.resize(total);
            batch_dists_scratch_.resize(total);
        }
    }

    // Zero-argument batch-query execution using buffers bound by prepare_batch_query().
    void run_batch_query()
    {
        if (!batch_out_ptr_ && batch_nq_ > 0 && batch_k_ > 0) [[unlikely]]
            throw std::runtime_error("call prepare_batch_query() first");
        if (batch_nq_ <= 0 || batch_k_ <= 0) [[unlikely]]
            return;

        const size_t total = static_cast<size_t>(batch_nq_) * static_cast<size_t>(batch_k_);
        {
            nb::gil_scoped_release release;
            std::shared_lock<std::shared_mutex> lk(rw_mu_);
            if (!index_) [[unlikely]] throw std::runtime_error("index not loaded");
            index_->searchBatchFlat(batch_q_ptr_, batch_nq_, batch_d_, batch_params_,
                                    batch_n_threads_, batch_ids_scratch_.data(),
                                    batch_dists_scratch_.data());
            constexpr uint32_t kInvalid = std::numeric_limits<uint32_t>::max();
            const uint32_t* src = batch_ids_scratch_.data();
            int64_t*        dst = batch_out_ptr_;
            for (size_t i = 0; i < total; ++i)
                dst[i] = (src[i] == kInvalid) ? -1 : static_cast<int64_t>(src[i]);
        }
    }

    void clear_prepared()
    {
        prep_q_holder_    = Float1D();
        prep_out_holder_  = Int64_1D();
        prep_q_ptr_       = nullptr;
        prep_out_ptr_     = nullptr;
        prep_q_dim_       = 0;
        prep_k_           = 0;
        batch_q_holder_   = Float2D();
        batch_out_holder_ = Int64_2D();
        batch_q_ptr_      = nullptr;
        batch_out_ptr_    = nullptr;
        batch_nq_         = 0;
        batch_d_          = 0;
        batch_k_          = 0;
    }

    // Zero-kwargs single query using cached_params_ from set_query_params().
    Int64_1D search_prepared(Float1D query, int k = 0)
    {
        if (!has_cached_params_) throw std::runtime_error("call set_query_params() first");
        const int k_eff = (k > 0) ? k : cached_params_.k;
        if (k_eff < 0) throw std::invalid_argument("k must be non-negative");
        ArcFlare::SearchParameters p = cached_params_;
        p.k = k_eff;
        return exec_single_to_owned(query, p);
    }

    // Zero-alloc single query writing directly into caller-allocated 1-D int64 numpy array.
    void search_prepared_into(Float1D query, Int64_1D out)
    {
        if (!has_cached_params_) throw std::runtime_error("call set_query_params() first");
        const size_t k_sz = out.shape(0);
        if (k_sz > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("out length exceeds INT_MAX");
        const int k_eff = static_cast<int>(k_sz);
        ArcFlare::SearchParameters p = cached_params_;
        p.k = k_eff;
        exec_single_into(query, p, out.data(), k_eff);
    }

    // Single query → 1-D int64 array of k IDs.
    Int64_1D search(Float1D query, int k,
                    int n_probe = 0, int max_visits = 0, int rerank_factor = 0,
                    int n_cluster_probe = 0, int ef = 0, int cap_cluster_members = 0,
                    float term_eps = -1.0f,
                    int n_cluster_seeds = 0,
                    float adaptive_probe_ratio = 0.0f,
                    int presort_seed_mult = 0,
                    std::string_view beam_mode = "auto",
                    int scan_reorder = -1,
                    bool hnsw_seed = false, bool sq4u = false,
                    bool pf2hop = false, bool scan_tier = false,
                    bool perdim_sq8 = false, int rerank_n = 0)
    {
        if (k < 0) throw std::invalid_argument("k must be non-negative");
        ArcFlare::SearchParameters params = make_search_params(
            k, n_probe, max_visits, rerank_factor, n_cluster_probe, ef,
            cap_cluster_members, term_eps, n_cluster_seeds, adaptive_probe_ratio,
            presort_seed_mult, beam_mode, scan_reorder, hnsw_seed, sq4u,
            pf2hop, scan_tier, perdim_sq8, rerank_n);
        return exec_single_to_owned(query, params);
    }

    // Batch query → 2-D int64 array [NQ × k]. OpenMP-parallel via searchBatchFlat().
    Int64_2D search_batch_impl(Float2D queries, const ArcFlare::SearchParameters& params, int n_threads)
    {
        const int k = params.k;
        if (k < 0) throw std::invalid_argument("k must be non-negative");
        const size_t nq_sz = queries.shape(0);
        const size_t d_sz  = queries.shape(1);
        if (nq_sz > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            d_sz  > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("queries shape exceeds INT_MAX");
        const int nq = static_cast<int>(nq_sz);
        const int d  = static_cast<int>(d_sz);
        if (nq_sz > 0 && k > 0 &&
            nq_sz > std::numeric_limits<size_t>::max() / static_cast<size_t>(k) / sizeof(int64_t))
            throw std::invalid_argument("result buffer size overflow");
        const float* flat = queries.data();

        const size_t total = static_cast<size_t>(nq) * static_cast<size_t>(k);
        std::unique_ptr<int64_t[]> buf;
        {
            nb::gil_scoped_release release;
            std::vector<uint32_t> flat_ids(total);
            std::vector<float> flat_dists(total);
            {
                std::shared_lock<std::shared_mutex> lk(rw_mu_);
                if (!index_) throw std::runtime_error("index not loaded");
                if (nq > 0 && d != index_->dim())
                    throw std::invalid_argument("queries dimension mismatch");
                if (nq > 0 && k > 0)
                    index_->searchBatchFlat(flat, nq, d, params, n_threads,
                                            flat_ids.data(), flat_dists.data());
            }
            buf.reset(new int64_t[std::max<size_t>(1, total)]);
            for (size_t i = 0; i < total; ++i)
                buf[i] = (flat_ids[i] != UINT32_MAX) ? static_cast<int64_t>(flat_ids[i]) : -1;
        }

        nb::capsule owner(buf.get(), [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        int64_t* raw = buf.release();
        return Int64_2D(raw,
                        {static_cast<size_t>(nq), static_cast<size_t>(k)},
                        owner);
    }

    Int64_2D search_batch_prepared(Float2D queries, int k = 0, int n_threads = 0)
    {
        if (!has_cached_params_) throw std::runtime_error("call set_query_params() first");
        if (k < 0) throw std::invalid_argument("k must be non-negative");
        ArcFlare::SearchParameters params = cached_params_;
        if (k > 0) params.k = k;
        return search_batch_impl(queries, params, n_threads);
    }

    Int64_2D search_batch(Float2D queries, int k,
                           int n_probe = 0, int max_visits = 0, int rerank_factor = 0,
                           int n_threads = 0, int n_cluster_probe = 0, int ef = 0,
                           int cap_cluster_members = 0,
                           float term_eps = -1.0f,
                           int n_cluster_seeds = 0,
                           float adaptive_probe_ratio = 0.0f,
                           int presort_seed_mult = 0,
                           std::string_view beam_mode = "auto",
                           int scan_reorder = -1,
                           bool hnsw_seed = false, bool sq4u = false,
                           bool pf2hop = false, bool scan_tier = false,
                    bool perdim_sq8 = false, int rerank_n = 0)
    {
        if (k < 0) throw std::invalid_argument("k must be non-negative");
        ArcFlare::SearchParameters params = make_search_params(
            k, n_probe, max_visits, rerank_factor, n_cluster_probe, ef,
            cap_cluster_members, term_eps, n_cluster_seeds, adaptive_probe_ratio,
            presort_seed_mult, beam_mode, scan_reorder, hnsw_seed, sq4u,
            pf2hop, scan_tier, perdim_sq8, rerank_n);
        return search_batch_impl(queries, params, n_threads);
    }

    size_t size() const {
        nb::gil_scoped_release release;
        std::shared_lock<std::shared_mutex> lk(rw_mu_);
        return index_ ? index_->size() : 0;
    }

private:
    void exec_single_into(Float1D query, const ArcFlare::SearchParameters& params,
                          int64_t* out_ptr, int k_eff)
    {
        const size_t d_sz = query.shape(0);
        if (d_sz > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("query dimension exceeds INT_MAX");
        const int d = static_cast<int>(d_sz);
        const float* q_ptr = query.data();

        ArcFlare::StackOrHeapBuf<uint32_t, 256> ids_buf(static_cast<size_t>(k_eff));
        ArcFlare::StackOrHeapBuf<float, 256>    dists_buf(static_cast<size_t>(k_eff));
        uint32_t* ids_ptr   = ids_buf.data();
        float*    dists_ptr = dists_buf.data();

        {
            nb::gil_scoped_release release;
            std::shared_lock<std::shared_mutex> lk(rw_mu_);
            if (!index_) throw std::runtime_error("index not loaded");
            if (d != index_->dim()) throw std::invalid_argument("query dimension mismatch");
            if (k_eff > 0) {
                thread_local ArcFlare::SearchContext ctx;
                index_->searchFlat(q_ptr, d, params, ctx, ids_ptr, dists_ptr);
            }
        }
        constexpr uint32_t kInvalid = std::numeric_limits<uint32_t>::max();
        for (int i = 0; i < k_eff; ++i)
            out_ptr[i] = (ids_ptr[i] == kInvalid) ? -1 : static_cast<int64_t>(ids_ptr[i]);
    }

    Int64_1D exec_single_to_owned(Float1D query, const ArcFlare::SearchParameters& params)
    {
        const int k_eff = params.k;
        int64_t* buf = new int64_t[std::max(1, k_eff)];
        try {
            exec_single_into(query, params, buf, k_eff);
        } catch (...) {
            delete[] buf;
            throw;
        }
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        return Int64_1D(buf, {static_cast<size_t>(k_eff)}, owner);
    }

    ArcFlare::ArcFlareIndex::Property        prop_;
    std::unique_ptr<ArcFlare::ArcFlareIndex> index_;
    mutable std::shared_mutex                rw_mu_;
    ArcFlare::SearchParameters               cached_params_;
    bool                                     has_cached_params_ = false;

    // Zero-arg prepared 1T state
    Float1D                                  prep_q_holder_;
    Int64_1D                                 prep_out_holder_;
    const float*                             prep_q_ptr_ = nullptr;
    int                                      prep_q_dim_ = 0;
    int64_t*                                 prep_out_ptr_ = nullptr;
    int                                      prep_k_ = 0;
    ArcFlare::SearchParameters               prep_params_{};
    ArcFlare::SearchContext                  prep_ctx_;
    std::vector<uint32_t>                    prep_ids_;
    std::vector<float>                       prep_dists_;

    // Zero-arg prepared Batch state
    Float2D                                  batch_q_holder_;
    Int64_2D                                 batch_out_holder_;
    const float*                             batch_q_ptr_ = nullptr;
    int                                      batch_nq_ = 0;
    int                                      batch_d_ = 0;
    int64_t*                                 batch_out_ptr_ = nullptr;
    int                                      batch_k_ = 0;
    int                                      batch_n_threads_ = 0;
    ArcFlare::SearchParameters               batch_params_{};
    std::vector<uint32_t>                    batch_ids_scratch_;
    std::vector<float>                       batch_dists_scratch_;
};


// ----------------------------------------------------------------------------
// SetIndex (Jaccard ANN over sorted uint32 sets)
// ----------------------------------------------------------------------------
class PySetIndex {
public:
    using Int64Out = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>;
    using Int64_1D = nb::ndarray<nb::numpy, int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using Int64_2D = nb::ndarray<nb::numpy, int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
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
            if (static_cast<uint64_t>(v) >> 32) throw std::invalid_argument("query id out of uint32 range");
            qbuf[i] = static_cast<uint32_t>(v);
        }
        ArcFlare::SetSearchParams sp;
        sp.ef = static_cast<uint32_t>(ef);
        sp.rerank = static_cast<uint32_t>(rerank);
        sp.n_entry = static_cast<uint32_t>(n_entry);
        const size_t kk = std::min<size_t>(static_cast<size_t>(k), idx_->size());
        ArcFlare::StackOrHeapBuf<uint32_t, 256> ids(kk);
        ArcFlare::StackOrHeapBuf<float, 256>    ds(kk);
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
        const uint64_t* off_ptr = q_off.data();
        if (off_ptr[0] != 0) throw std::invalid_argument("q_off[0] must be 0");
        for (size_t i = 0; i < nq; ++i) {
            if (off_ptr[i + 1] < off_ptr[i])
                throw std::invalid_argument("q_off must be non-decreasing");
            if (off_ptr[i + 1] - off_ptr[i] > 0xFFFFFFFFull)
                throw std::invalid_argument("query length exceeds uint32");
        }
        if (off_ptr[nq] != q_items.size())
            throw std::invalid_argument("q_off[nq] must equal len(q_items)");
        if (nq > 0xFFFFFFFEull) throw std::invalid_argument("too many queries");
        ArcFlare::SetSearchParams sp;
        sp.ef = static_cast<uint32_t>(ef);
        sp.rerank = static_cast<uint32_t>(rerank);
        sp.n_entry = static_cast<uint32_t>(n_entry);
        const size_t kk = static_cast<size_t>(k);
        if (nq > 0 && kk > 0 &&
            nq > std::numeric_limits<size_t>::max() / kk / sizeof(int64_t))
            throw std::invalid_argument("result buffer size overflow");
        std::unique_ptr<int64_t[]> buf(new int64_t[std::max<size_t>(1, nq * kk)]);
        {
            nb::gil_scoped_release release;
            std::vector<uint32_t> ids(nq * kk, 0xFFFFFFFFu);
            std::vector<float> ds(nq * kk, 1.0f);
            idx_->searchBatch(off_ptr, q_items.data(), static_cast<uint32_t>(nq),
                              static_cast<uint32_t>(kk), sp, n_threads, ids.data(), ds.data());
            for (size_t i = 0; i < nq * kk; ++i)
                buf[i] = (ids[i] == 0xFFFFFFFFu) ? -1LL : static_cast<int64_t>(ids[i]);
        }
        nb::capsule owner(buf.get(), [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        int64_t* raw = buf.release();
        return nb::ndarray<nb::numpy, int64_t, nb::ndim<2>>(raw, {nq, kk}, owner);
    }

    void set_query_params(int ef = 64, int rerank = 0, int n_entry = 0)
    {
        if (ef < 0 || rerank < 0 || n_entry < 0)
            throw std::invalid_argument("ef, rerank, n_entry must be >= 0");
        cached_sp_.ef = static_cast<uint32_t>(ef);
        cached_sp_.rerank = static_cast<uint32_t>(rerank);
        cached_sp_.n_entry = static_cast<uint32_t>(n_entry);
    }

    void prepare_query(I64 q, Int64_1D out)
    {
        if (q.size() > 0xFFFFFFFFull) throw std::invalid_argument("query too long");
        const size_t k_sz = out.shape(0);
        if (k_sz > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("out length exceeds INT_MAX");
        prep_qbuf_.resize(q.size());
        const int64_t* q_src = q.data();
        for (size_t i = 0; i < q.size(); ++i) {
            const int64_t v = q_src[i];
            if (static_cast<uint64_t>(v) >> 32)
                throw std::invalid_argument("query id out of uint32 range");
            prep_qbuf_[i] = static_cast<uint32_t>(v);
        }
        prep_out_holder_ = out;
        prep_out_ptr_    = out.data();
        prep_kk_         = std::min<size_t>(k_sz, idx_->size());
        prep_got_        = 0;
        if (prep_ids_.size() < prep_kk_) {
            prep_ids_.resize(prep_kk_);
            prep_ds_.resize(prep_kk_);
        }
    }

    void run_prepared_query()
    {
        if (!prep_out_ptr_ && prep_kk_ > 0) [[unlikely]]
            throw std::runtime_error("call prepare_query() first");
        const uint32_t got = idx_->search(
            prep_qbuf_.data(), static_cast<uint32_t>(prep_qbuf_.size()),
            static_cast<uint32_t>(prep_kk_), cached_sp_,
            prep_ids_.data(), prep_ds_.data());
        prep_got_ = static_cast<size_t>(got);
        for (uint32_t i = 0; i < got; ++i)
            prep_out_ptr_[i] = static_cast<int64_t>(prep_ids_[i]);
    }

    size_t last_prepared_count() const noexcept { return prep_got_; }

    void prepare_batch_query(U64 q_off, U32 q_items, Int64_2D out, int n_threads = 0)
    {
        if (q_off.size() < 1) throw std::invalid_argument("q_off must have nq+1 entries");
        const size_t nq = q_off.size() - 1;
        if (out.shape(0) != nq) throw std::invalid_argument("q_off and out row counts must match");
        const size_t kk = out.shape(1);
        const uint64_t* off_ptr = q_off.data();
        if (off_ptr[0] != 0) throw std::invalid_argument("q_off[0] must be 0");
        for (size_t i = 0; i < nq; ++i) {
            if (off_ptr[i + 1] < off_ptr[i])
                throw std::invalid_argument("q_off must be non-decreasing");
            if (off_ptr[i + 1] - off_ptr[i] > 0xFFFFFFFFull)
                throw std::invalid_argument("query length exceeds uint32");
        }
        if (off_ptr[nq] != q_items.size())
            throw std::invalid_argument("q_off[nq] must equal len(q_items)");
        if (nq > 0xFFFFFFFEull) throw std::invalid_argument("too many queries");
        if (nq > 0 && kk > 0 &&
            nq > std::numeric_limits<size_t>::max() / kk / sizeof(int64_t))
            throw std::invalid_argument("result buffer size overflow");

        batch_off_holder_   = q_off;
        batch_items_holder_ = q_items;
        batch_out_holder_   = out;
        batch_off_ptr_      = off_ptr;
        batch_items_ptr_    = q_items.data();
        batch_out_ptr_      = out.data();
        batch_nq_           = static_cast<uint32_t>(nq);
        batch_kk_           = static_cast<uint32_t>(kk);
        batch_n_threads_    = n_threads;
        const size_t total  = nq * kk;
        if (batch_ids_.size() < total) {
            batch_ids_.resize(total);
            batch_ds_.resize(total);
        }
        if (total > 0) {
            std::fill(batch_ids_.begin(), batch_ids_.begin() + static_cast<std::ptrdiff_t>(total), 0xFFFFFFFFu);
            std::fill(batch_ds_.begin(), batch_ds_.begin() + static_cast<std::ptrdiff_t>(total), 1.0f);
        }
    }

    void run_batch_query()
    {
        if (batch_nq_ == 0 || batch_kk_ == 0) [[unlikely]]
            return;
        if (!batch_out_ptr_) [[unlikely]]
            throw std::runtime_error("call prepare_batch_query() first");
        const size_t total = static_cast<size_t>(batch_nq_) * static_cast<size_t>(batch_kk_);
        {
            nb::gil_scoped_release release;
            idx_->searchBatch(batch_off_ptr_, batch_items_ptr_, batch_nq_, batch_kk_,
                              cached_sp_, batch_n_threads_, batch_ids_.data(), batch_ds_.data());
            const uint32_t* src = batch_ids_.data();
            int64_t*        dst = batch_out_ptr_;
            for (size_t i = 0; i < total; ++i)
                dst[i] = (src[i] == 0xFFFFFFFFu) ? -1LL : static_cast<int64_t>(src[i]);
        }
    }

    void clear_prepared()
    {
        prep_out_holder_    = Int64_1D();
        prep_out_ptr_       = nullptr;
        prep_kk_            = 0;
        prep_got_           = 0;
        batch_off_holder_   = U64();
        batch_items_holder_ = U32();
        batch_out_holder_   = Int64_2D();
        batch_off_ptr_      = nullptr;
        batch_items_ptr_    = nullptr;
        batch_out_ptr_      = nullptr;
        batch_nq_           = 0;
        batch_kk_           = 0;
    }

private:
    std::unique_ptr<ArcFlare::SetIndex> idx_;
    ArcFlare::SetSearchParams           cached_sp_{};

    // Prepared 1T state
    std::vector<uint32_t>               prep_qbuf_;
    Int64_1D                            prep_out_holder_;
    int64_t*                            prep_out_ptr_ = nullptr;
    size_t                              prep_kk_ = 0;
    size_t                              prep_got_ = 0;
    std::vector<uint32_t>               prep_ids_;
    std::vector<float>                  prep_ds_;

    // Prepared Batch state
    U64                                 batch_off_holder_;
    U32                                 batch_items_holder_;
    Int64_2D                            batch_out_holder_;
    const uint64_t*                     batch_off_ptr_ = nullptr;
    const uint32_t*                     batch_items_ptr_ = nullptr;
    int64_t*                            batch_out_ptr_ = nullptr;
    uint32_t                            batch_nq_ = 0;
    uint32_t                            batch_kk_ = 0;
    int                                 batch_n_threads_ = 0;
    std::vector<uint32_t>               batch_ids_;
    std::vector<float>                  batch_ds_;
};

// ----------------------------------------------------------------------------
// PyBinaryArcFlare: packed uint8 binary vectors under exact Hamming distance
// ----------------------------------------------------------------------------
class PyBinaryArcFlare {
public:
    explicit PyBinaryArcFlare(size_t num_bytes)
        : num_bytes_(num_bytes),
          idx_(std::make_unique<ArcFlare::BinaryIndex>(num_bytes)) {}

    void build(Uint8_2D data, int M, int ef_construction, float alpha,
               bool keep_pruned, int m0, int upper_m, int n_threads,
               uint64_t seed, bool reorder)
    {
        if (data.shape(1) != num_bytes_) {
            throw std::invalid_argument("BinaryArcFlare.build: byte dimension mismatch");
        }
        const size_t n = data.shape(0);
        const uint8_t* ptr = data.data();
        ArcFlare::BinaryBuildParams bp;
        bp.M               = M;
        bp.M0              = m0;
        bp.M_upper         = upper_m;
        bp.ef_construction = ef_construction;
        bp.alpha           = alpha;
        bp.keep_pruned     = keep_pruned;
        bp.n_threads       = n_threads;
        bp.seed            = seed;
        bp.reorder         = reorder;
        nb::gil_scoped_release release;
        idx_->build(ptr, n, bp);
    }

    uint32_t insert(Uint8_1D vec) {
        if (vec.shape(0) != num_bytes_) {
            throw std::invalid_argument("BinaryArcFlare.insert: byte dimension mismatch");
        }
        const uint8_t* ptr = vec.data();
        nb::gil_scoped_release release;
        return idx_->insert(ptr);
    }

    bool remove(uint32_t ext_id) {
        nb::gil_scoped_release release;
        return idx_->remove(ext_id);
    }

    void set_query_params(int k, int ef, float term_eps = -1.0f) {
        if (k <= 0) throw std::invalid_argument("BinaryArcFlare: k must be positive");
        cached_k_        = k;
        cached_ef_       = ef > 0 ? ef : k;
        cached_term_eps_ = term_eps;
    }

    void prepare_query(Uint8_1D q, Int64_1D out) {
        if (q.shape(0) != num_bytes_) {
            throw std::invalid_argument("BinaryArcFlare.prepare_query: byte dimension mismatch");
        }
        if (out.shape(0) < static_cast<size_t>(cached_k_)) {
            throw std::invalid_argument("BinaryArcFlare.prepare_query: out buffer smaller than k");
        }
        prep_q_holder_   = q;
        prep_out_holder_ = out;
        prep_q_ptr_      = q.data();
        prep_out_ptr_    = out.data();
    }

    int run_prepared_query() {
        if (!prep_q_ptr_ || !prep_out_ptr_) {
            throw std::runtime_error("BinaryArcFlare.run_prepared_query: call prepare_query first");
        }
        prep_got_ = idx_->searchSingle1T(prep_q_ptr_, cached_k_, cached_ef_, prep_out_ptr_, nullptr, cached_term_eps_);
        return prep_got_;
    }

    int last_prepared_count() const noexcept { return prep_got_; }

    Int64_1D search(Uint8_1D q, int k, int ef) const {
        if (q.shape(0) != num_bytes_) {
            throw std::invalid_argument("BinaryArcFlare.search: byte dimension mismatch");
        }
        if (k <= 0) throw std::invalid_argument("BinaryArcFlare.search: k must be positive");
        const int eff_ef = ef > 0 ? ef : k;
        auto* buf = new int64_t[static_cast<size_t>(k)];
        const uint8_t* q_ptr = q.data();
        {
            nb::gil_scoped_release release;
            idx_->searchSingle1T(q_ptr, k, eff_ef, buf, nullptr);
        }
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[1] = {static_cast<size_t>(k)};
        return Int64_1D(buf, 1, shape, owner);
    }

    Int64_2D search_batch(Uint8_2D queries, int k, int ef, int n_threads) const {
        if (queries.shape(1) != num_bytes_) {
            throw std::invalid_argument("BinaryArcFlare.search_batch: byte dimension mismatch");
        }
        if (k <= 0) throw std::invalid_argument("BinaryArcFlare.search_batch: k must be positive");
        const size_t nq = queries.shape(0);
        const int eff_ef = ef > 0 ? ef : k;
        auto* buf = new int64_t[nq * static_cast<size_t>(k)];
        const uint8_t* q_ptr = queries.data();
        {
            nb::gil_scoped_release release;
            idx_->searchBatch(q_ptr, nq, k, eff_ef, buf, nullptr, n_threads);
        }
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[2] = {nq, static_cast<size_t>(k)};
        return Int64_2D(buf, 2, shape, owner);
    }

    void save(const std::string& path) const { idx_->save(path); }
    void load(const std::string& path) { idx_->load(path); }
    size_t size() const noexcept { return idx_->size(); }
    size_t live_size() const noexcept { return idx_->liveSize(); }

private:
    size_t num_bytes_ = 0;
    std::unique_ptr<ArcFlare::BinaryIndex> idx_;
    int cached_k_  = 10;
    int cached_ef_ = 64;
    float cached_term_eps_ = -1.0f;

    Uint8_1D       prep_q_holder_;
    Int64_1D       prep_out_holder_;
    const uint8_t* prep_q_ptr_   = nullptr;
    int64_t*       prep_out_ptr_ = nullptr;
    int            prep_got_     = 0;
};

// ═════════════════════════════════════════════════════════════════════════════
// Unified Public Index wrapper (ArcFlare::Index) with zero-overhead prepared path
// ═════════════════════════════════════════════════════════════════════════════
class PyUnifiedIndex {
public:
    PyUnifiedIndex(int dimension, int metric, int m, int ef_construction, int quantization,
                   float alpha, int m0, int upper_m, bool keep_pruned, int pca_dim,
                   bool reorder, uint64_t seed, int n_threads, int batch_size,
                   int k_clusters, int n_entry_points, int n_cluster_seeds,
                   int ood_k_use, int ood_max_extra_deg, int ood_max_total_deg) {
        ArcFlare::Config cfg;
        cfg.dimension                   = dimension;
        cfg.metric                      = static_cast<ArcFlare::Metric>(metric);
        cfg.m                           = m;
        cfg.ef_construction             = ef_construction;
        cfg.quantization                = static_cast<ArcFlare::Quantization>(quantization);
        cfg.advanced.alpha              = alpha;
        cfg.advanced.m0                 = m0;
        cfg.advanced.upper_m            = upper_m;
        cfg.advanced.keep_pruned        = keep_pruned;
        cfg.advanced.pca_dim            = pca_dim;
        cfg.advanced.reorder            = reorder;
        cfg.advanced.seed               = seed;
        cfg.advanced.n_threads          = n_threads;
        cfg.advanced.batch_size         = batch_size;
        cfg.advanced.k_clusters         = k_clusters;
        cfg.advanced.n_entry_points     = n_entry_points;
        cfg.advanced.n_cluster_seeds    = n_cluster_seeds;
        cfg.advanced.ood_k_use          = ood_k_use;
        cfg.advanced.ood_max_extra_deg  = ood_max_extra_deg;
        cfg.advanced.ood_max_total_deg  = ood_max_total_deg;
        idx_ = std::make_shared<ArcFlare::Index>(cfg);
    }

    explicit PyUnifiedIndex(ArcFlare::Index&& loaded)
        : idx_(std::make_shared<ArcFlare::Index>(std::move(loaded))) {}

    void build(Float2D data) {
        idx_->build(data.data(), data.shape(0));
    }

    void build_u8(Uint8_2D data) {
        idx_->buildUint8(data.data(), data.shape(0));
    }

    void build_binary(Uint8_2D data) {
        idx_->buildBinary(data.data(), data.shape(0));
    }

    void build_ood(Float2D data, Float2D learn_data, Int32_2D learn_nbrs) {
        idx_->buildOod(data.data(), data.shape(0),
                       learn_data.data(), learn_data.shape(0),
                       learn_nbrs.data(), static_cast<int>(learn_nbrs.shape(1)));
    }

    uint32_t insert(Float1D vec) {
        return idx_->insert(vec.data());
    }

    uint32_t insert_binary(Uint8_1D vec) {
        return idx_->insertBinary(vec.data());
    }

    bool remove(uint32_t id) {
        return idx_->remove(id);
    }

    void set_search_config(int k, int ef, int n_threads,
                           int rerank_n, float term_eps, bool hnsw_seed, bool pf2hop,
                           int n_probe, int max_visits, int rerank_factor,
                           int n_cluster_probe, int n_cluster_seeds, int cap_cluster_members,
                           float adaptive_probe_ratio, int presort_seed_mult, int scan_reorder) {
        ArcFlare::SearchConfig sc;
        sc.k                             = k;
        sc.ef                            = ef;
        sc.n_threads                     = n_threads;
        sc.advanced.rerank_n             = rerank_n;
        sc.advanced.term_eps             = term_eps;
        sc.advanced.hnsw_seed            = hnsw_seed;
        sc.advanced.pf2hop               = pf2hop;
        sc.advanced.n_probe              = n_probe;
        sc.advanced.max_visits           = max_visits;
        sc.advanced.rerank_factor        = rerank_factor;
        sc.advanced.n_cluster_probe      = n_cluster_probe;
        sc.advanced.n_cluster_seeds      = n_cluster_seeds;
        sc.advanced.cap_cluster_members  = cap_cluster_members;
        sc.advanced.adaptive_probe_ratio = adaptive_probe_ratio;
        sc.advanced.presort_seed_mult    = presort_seed_mult;
        sc.advanced.scan_reorder         = scan_reorder;
        cached_sc_ = sc;
        cached_sp_ = idx_->resolveSearchParameters(sc);
        prep_ids_buf_.resize(static_cast<size_t>(std::max(1, cached_sp_.k)));
        prep_dists_buf_.resize(static_cast<size_t>(std::max(1, cached_sp_.k)));
        if (idx_->metric() == ArcFlare::Metric::InnerProduct) {
            prep_q_f32_.assign(static_cast<size_t>(idx_->internalDim()), 0.0f);
        }
    }

    void prepare_query(nb::object q_obj, Int64_1D out) {
        const size_t k = static_cast<size_t>(std::max(1, cached_sp_.k));
        if (out.shape(0) < k) {
            throw std::invalid_argument("UnifiedIndex.prepare_query: out buffer smaller than k");
        }
        prep_out_holder_ = out;
        prep_out_ptr_    = out.data();
        if (idx_->isBinary()) {
            auto q = nb::cast<Uint8_1D>(q_obj);
            if (q.shape(0) != static_cast<size_t>(idx_->dimension() / 8)) {
                throw std::invalid_argument("UnifiedIndex.prepare_query: binary byte mismatch");
            }
            prep_q_u8_holder_ = q;
            prep_q_u8_ptr_    = q.data();
            prep_q_f32_ptr_   = nullptr;
        } else {
            auto q = nb::cast<Float1D>(q_obj);
            if (q.shape(0) != static_cast<size_t>(idx_->dimension())) {
                throw std::invalid_argument("UnifiedIndex.prepare_query: dimension mismatch");
            }
            prep_q_f32_holder_ = q;
            if (idx_->metric() == ArcFlare::Metric::InnerProduct) {
                if (prep_q_f32_.size() != static_cast<size_t>(idx_->internalDim())) {
                    prep_q_f32_.assign(static_cast<size_t>(idx_->internalDim()), 0.0f);
                }
                std::memcpy(prep_q_f32_.data(), q.data(),
                            static_cast<size_t>(idx_->dimension()) * sizeof(float));
                prep_q_f32_ptr_ = prep_q_f32_.data();
            } else {
                prep_q_f32_ptr_ = q.data();
            }
            prep_q_u8_ptr_ = nullptr;
        }
    }

    void run_prepared_query() {
        if (idx_->isBinary()) {
            const int ef = (cached_sc_.ef > 0) ? cached_sc_.ef : std::max(64, cached_sp_.k);
            idx_->rawBinary()->searchSingle1T(
                prep_q_u8_ptr_, cached_sp_.k, ef, prep_out_ptr_, nullptr,
                cached_sc_.advanced.term_eps);
            return;
        }
        idx_->rawDense()->searchFlat(
            prep_q_f32_ptr_, idx_->internalDim(), cached_sp_, prep_ctx_,
            prep_ids_buf_.data(), prep_dists_buf_.data());
        const size_t k = static_cast<size_t>(cached_sp_.k);
        for (size_t i = 0; i < k; ++i) {
            const uint32_t id = prep_ids_buf_[i];
            prep_out_ptr_[i] = (id == UINT32_MAX) ? int64_t(-1) : static_cast<int64_t>(id);
        }
    }

    Int64_1D search_f32(Float1D q) {
        if (idx_->isBinary()) {
            throw std::invalid_argument("UnifiedIndex.search: binary index requires uint8 query");
        }
        const int k = std::max(1, cached_sp_.k);
        auto* buf = new int64_t[static_cast<size_t>(k)];
        std::vector<uint32_t> ids(static_cast<size_t>(k));
        std::vector<float> dists(static_cast<size_t>(k));
        {
            nb::gil_scoped_release release;
            idx_->searchInto(q.data(), cached_sc_, prep_ctx_, ids.data(), dists.data());
        }
        for (int i = 0; i < k; ++i) {
            buf[i] = (ids[static_cast<size_t>(i)] == UINT32_MAX)
                         ? int64_t(-1)
                         : static_cast<int64_t>(ids[static_cast<size_t>(i)]);
        }
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[1] = {static_cast<size_t>(k)};
        return Int64_1D(buf, 1, shape, owner);
    }

    Int64_1D search_binary(Uint8_1D q) {
        if (!idx_->isBinary()) {
            throw std::invalid_argument("UnifiedIndex.search_binary: requires Metric::Hamming");
        }
        const int k = std::max(1, cached_sp_.k);
        auto* buf = new int64_t[static_cast<size_t>(k)];
        {
            nb::gil_scoped_release release;
            idx_->searchBinaryInto(q.data(), cached_sc_, buf, nullptr);
        }
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[1] = {static_cast<size_t>(k)};
        return Int64_1D(buf, 1, shape, owner);
    }

    Int64_2D search_batch_f32(Float2D queries) {
        if (idx_->isBinary()) {
            throw std::invalid_argument("UnifiedIndex.search_batch: binary index requires uint8 queries");
        }
        const size_t nq = queries.shape(0);
        const int k = std::max(1, cached_sp_.k);
        auto* buf = new int64_t[nq * static_cast<size_t>(k)];
        std::vector<uint32_t> ids(nq * static_cast<size_t>(k));
        std::vector<float> dists(nq * static_cast<size_t>(k));
        {
            nb::gil_scoped_release release;
            idx_->searchBatch(queries.data(), nq, cached_sc_, ids.data(), dists.data());
        }
        for (size_t i = 0; i < nq * static_cast<size_t>(k); ++i) {
            buf[i] = (ids[i] == UINT32_MAX) ? int64_t(-1) : static_cast<int64_t>(ids[i]);
        }
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[2] = {nq, static_cast<size_t>(k)};
        return Int64_2D(buf, 2, shape, owner);
    }

    Int64_2D search_batch_binary(Uint8_2D queries) {
        if (!idx_->isBinary()) {
            throw std::invalid_argument("UnifiedIndex.search_batch_binary: requires Metric::Hamming");
        }
        const size_t nq = queries.shape(0);
        const int k = std::max(1, cached_sp_.k);
        auto* buf = new int64_t[nq * static_cast<size_t>(k)];
        {
            nb::gil_scoped_release release;
            idx_->searchBinaryBatch(queries.data(), nq, cached_sc_, buf, nullptr);
        }
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
        size_t shape[2] = {nq, static_cast<size_t>(k)};
        return Int64_2D(buf, 2, shape, owner);
    }

    void save(const std::string& dir) const { idx_->save(dir); }

    static PyUnifiedIndex load(const std::string& dir) {
        return PyUnifiedIndex(ArcFlare::Index::load(dir));
    }

    size_t size() const noexcept { return idx_->size(); }
    int    dimension() const noexcept { return idx_->dimension(); }
    int    metric() const noexcept { return static_cast<int>(idx_->metric()); }
    bool   is_binary() const noexcept { return idx_->isBinary(); }

private:
    std::shared_ptr<ArcFlare::Index> idx_;
    ArcFlare::SearchConfig           cached_sc_;
    ArcFlare::SearchParameters       cached_sp_;
    ArcFlare::SearchContext          prep_ctx_;
    std::vector<uint32_t>            prep_ids_buf_;
    std::vector<float>               prep_dists_buf_;
    std::vector<float>               prep_q_f32_;

    Float1D        prep_q_f32_holder_;
    Uint8_1D       prep_q_u8_holder_;
    Int64_1D       prep_out_holder_;
    const float*   prep_q_f32_ptr_ = nullptr;
    const uint8_t* prep_q_u8_ptr_  = nullptr;
    int64_t*       prep_out_ptr_   = nullptr;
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
             nb::arg("n_threads")        = 0,
             nb::arg("batch_size")       = 50000,
             nb::arg("build_multi_tier") = true)
        .def("build_u8", &PyArcFlare::build_u8,
             nb::arg("data").noconvert(),
             nb::arg("n_threads")        = 0,
             nb::arg("batch_size")       = 50000,
             nb::arg("build_multi_tier") = true)
        .def("save",   &PyArcFlare::save,  nb::arg("dir"))
        .def("load",   &PyArcFlare::load,  nb::arg("dir"))
        .def("graft_hnsw", &PyArcFlare::graft_hnsw, nb::arg("path"),
             "Graft an hnswlib level-0 graph (saveIndex binary) onto the loaded index, "
             "rebuilding edges + RoutingPQ/neighbor overlays in place.")
        .def("build_hnsw", &PyArcFlare::build_hnsw,
             nb::arg("M") = 32, nb::arg("ef_construction") = 200,
             nb::arg("n_threads") = 0, nb::arg("seed") = 42,
             nb::arg("alpha") = 1.0f, nb::arg("keep_pruned") = false, nb::arg("m0") = 0,
             nb::arg("upper_m") = 0,
             "Build an HNSW graph natively (level 0 + upper layers for hnsw_seed) from the stored vectors.")
        .def("set_raw_flat", &PyArcFlare::set_raw_flat, nb::arg("data"),
             "Inject fp16 raw vectors into a loaded index (enables fp16 beam).")
        .def("get_id_to_external", &PyArcFlare::get_id_to_external,
             "Return internal→external ID mapping (uint32 array). Empty if no reorder was applied.")
        .def("set_query_params", &PyArcFlare::set_query_params,
             nb::arg("k")                    = 10,
             nb::arg("n_probe")              = 0,
             nb::arg("max_visits")           = 0,
             nb::arg("rerank_factor")        = 0,
             nb::arg("n_cluster_probe")      = 0,
             nb::arg("ef")                   = 0,
             nb::arg("cap_cluster_members")  = 0,
             nb::arg("term_eps")             = -1.0f,
             nb::arg("n_cluster_seeds")      = 0,
             nb::arg("adaptive_probe_ratio") = 0.0f,
             nb::arg("presort_seed_mult")    = 0,
             nb::arg("beam_mode")            = "auto",
             nb::arg("scan_reorder")         = -1,
             nb::arg("hnsw_seed")            = false,
             nb::arg("sq4u")                 = false,
             nb::arg("pf2hop")               = false,
             nb::arg("scan_tier")            = false,
             nb::arg("perdim_sq8")           = false,
             nb::arg("rerank_n")             = 0)
        .def("prepare_query", &PyArcFlare::prepare_query,
             nb::arg("query"),
             nb::arg("out"))
        .def("run_prepared_query", &PyArcFlare::run_prepared_query)
        .def("prepare_batch_query", &PyArcFlare::prepare_batch_query,
             nb::arg("queries"),
             nb::arg("out"),
             nb::arg("n_threads") = 0)
        .def("run_batch_query", &PyArcFlare::run_batch_query)
        .def("clear_prepared", &PyArcFlare::clear_prepared)
        .def("search_prepared", &PyArcFlare::search_prepared,
             nb::arg("query"),
             nb::arg("k") = 0)
        .def("search_prepared_into", &PyArcFlare::search_prepared_into,
             nb::arg("query"),
             nb::arg("out"))
        .def("search_batch_prepared", &PyArcFlare::search_batch_prepared,
             nb::arg("queries"),
             nb::arg("k") = 0,
             nb::arg("n_threads") = 0)
        .def("search", &PyArcFlare::search,
             nb::arg("query"),
             nb::arg("k"),
             nb::arg("n_probe")              = 0,
             nb::arg("max_visits")           = 0,
             nb::arg("rerank_factor")        = 0,
             nb::arg("n_cluster_probe")      = 0,
             nb::arg("ef")                   = 0,
             nb::arg("cap_cluster_members")  = 0,
             nb::arg("term_eps")             = -1.0f,
             nb::arg("n_cluster_seeds")      = 0,
             nb::arg("adaptive_probe_ratio") = 0.0f,
             nb::arg("presort_seed_mult")    = 0,
             nb::arg("beam_mode")            = "auto",
             nb::arg("scan_reorder")         = -1,
             nb::arg("hnsw_seed")            = false,
             nb::arg("sq4u")                 = false,
             nb::arg("pf2hop")               = false,
             nb::arg("scan_tier")            = false,
             nb::arg("perdim_sq8")           = false,
             nb::arg("rerank_n")             = 0)
        .def("search_batch", &PyArcFlare::search_batch,
             nb::arg("queries"),
             nb::arg("k"),
             nb::arg("n_probe")              = 0,
             nb::arg("max_visits")           = 0,
             nb::arg("rerank_factor")        = 0,
             nb::arg("n_threads")            = 0,
             nb::arg("n_cluster_probe")      = 0,
             nb::arg("ef")                   = 0,
             nb::arg("cap_cluster_members")  = 0,
             nb::arg("term_eps")             = -1.0f,
             nb::arg("n_cluster_seeds")      = 0,
             nb::arg("adaptive_probe_ratio") = 0.0f,
             nb::arg("presort_seed_mult")    = 0,
             nb::arg("beam_mode")            = "auto",
             nb::arg("scan_reorder")         = -1,
             nb::arg("hnsw_seed")            = false,
             nb::arg("sq4u")                 = false,
             nb::arg("pf2hop")               = false,
             nb::arg("scan_tier")            = false,
             nb::arg("perdim_sq8")           = false,
             nb::arg("rerank_n")             = 0)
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
             nb::arg("avq_threshold") = std::numeric_limits<float>::quiet_NaN())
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
        .def("build_sq4u", &PyArcFlare::build_sq4u,
             nb::arg("pca_dim") = 0)
        .def("build_sq4u_ood", &PyArcFlare::build_sq4u_ood,
             nb::arg("pca_dim"), nb::arg("learn_data"))
        .def("inject_ood_edges", &PyArcFlare::inject_ood_edges,
             nb::arg("learn_nbrs"), nb::arg("k_use") = 24,
             nb::arg("max_extra_deg") = 24, nb::arg("max_total_deg") = 96)
        .def("retrain_kmeans", &PyArcFlare::retrain_kmeans,
             nb::arg("k_clusters"))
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
        .def("set_query_params", &PySetIndex::set_query_params,
             nb::arg("ef") = 64, nb::arg("rerank") = 0, nb::arg("n_entry") = 0)
        .def("prepare_query", &PySetIndex::prepare_query,
             nb::arg("q").noconvert(), nb::arg("out").noconvert())
        .def("run_prepared_query", &PySetIndex::run_prepared_query)
        .def("last_prepared_count", &PySetIndex::last_prepared_count)
        .def("prepare_batch_query", &PySetIndex::prepare_batch_query,
             nb::arg("q_off").noconvert(), nb::arg("q_items").noconvert(),
             nb::arg("out").noconvert(), nb::arg("n_threads") = 0)
        .def("run_batch_query", &PySetIndex::run_batch_query)
        .def("clear_prepared", &PySetIndex::clear_prepared)
        .def("save", &PySetIndex::save, nb::arg("dir"))
        .def("load", &PySetIndex::load, nb::arg("dir"))
        .def("__len__", &PySetIndex::size);

    nb::class_<PyBinaryArcFlare>(m, "BinaryArcFlare")
        .def(nb::init<size_t>(), nb::arg("num_bytes"))
        .def("build", &PyBinaryArcFlare::build,
             nb::arg("data").noconvert(),
             nb::arg("M") = 32,
             nb::arg("ef_construction") = 200,
             nb::arg("alpha") = 1.0f,
             nb::arg("keep_pruned") = false,
             nb::arg("m0") = 0,
             nb::arg("upper_m") = 16,
             nb::arg("n_threads") = 1,
             nb::arg("seed") = 42,
             nb::arg("reorder") = true)
        .def("insert", &PyBinaryArcFlare::insert, nb::arg("vec").noconvert())
        .def("remove", &PyBinaryArcFlare::remove, nb::arg("ext_id"))
        .def("set_query_params", &PyBinaryArcFlare::set_query_params,
             nb::arg("k") = 100, nb::arg("ef") = 100, nb::arg("term_eps") = -1.0f)
        .def("prepare_query", &PyBinaryArcFlare::prepare_query,
             nb::arg("q").noconvert(), nb::arg("out").noconvert())
        .def("run_prepared_query", &PyBinaryArcFlare::run_prepared_query)
        .def("last_prepared_count", &PyBinaryArcFlare::last_prepared_count)
        .def("search", &PyBinaryArcFlare::search,
             nb::arg("q").noconvert(), nb::arg("k") = 100, nb::arg("ef") = 100)
        .def("search_batch", &PyBinaryArcFlare::search_batch,
             nb::arg("queries").noconvert(), nb::arg("k") = 100, nb::arg("ef") = 100,
             nb::arg("n_threads") = 0)
        .def("save", &PyBinaryArcFlare::save, nb::arg("path"))
        .def("load", &PyBinaryArcFlare::load, nb::arg("path"))
        .def("live_size", &PyBinaryArcFlare::live_size)
        .def("__len__", &PyBinaryArcFlare::size);

    nb::class_<PyUnifiedIndex>(m, "UnifiedIndex")
        .def(nb::init<int, int, int, int, int, float, int, int, bool, int,
                      bool, uint64_t, int, int, int, int, int, int, int, int>(),
             nb::arg("dimension"),
             nb::arg("metric")            = 0,
             nb::arg("m")                 = 24,
             nb::arg("ef_construction")   = 200,
             nb::arg("quantization")      = 0,
             nb::arg("alpha")             = 1.0f,
             nb::arg("m0")                = 0,
             nb::arg("upper_m")           = 16,
             nb::arg("keep_pruned")       = false,
             nb::arg("pca_dim")           = -1,
             nb::arg("reorder")           = true,
             nb::arg("seed")              = 42,
             nb::arg("n_threads")         = 0,
             nb::arg("batch_size")        = 50000,
             nb::arg("k_clusters")        = 32,
             nb::arg("n_entry_points")    = 8,
             nb::arg("n_cluster_seeds")   = 32,
             nb::arg("ood_k_use")         = 0,
             nb::arg("ood_max_extra_deg") = 0,
             nb::arg("ood_max_total_deg") = 0)
        .def("build", &PyUnifiedIndex::build, nb::arg("data").noconvert())
        .def("build_u8", &PyUnifiedIndex::build_u8, nb::arg("data").noconvert())
        .def("build_binary", &PyUnifiedIndex::build_binary, nb::arg("data").noconvert())
        .def("build_ood", &PyUnifiedIndex::build_ood,
             nb::arg("data").noconvert(), nb::arg("learn_data").noconvert(), nb::arg("learn_nbrs").noconvert())
        .def("insert", &PyUnifiedIndex::insert, nb::arg("vec").noconvert())
        .def("insert_binary", &PyUnifiedIndex::insert_binary, nb::arg("vec").noconvert())
        .def("remove", &PyUnifiedIndex::remove, nb::arg("id"))
        .def("set_search_config", &PyUnifiedIndex::set_search_config,
             nb::arg("k")                    = 10,
             nb::arg("ef")                   = 0,
             nb::arg("n_threads")            = 0,
             nb::arg("rerank_n")             = 0,
             nb::arg("term_eps")             = -1.0f,
             nb::arg("hnsw_seed")            = true,
             nb::arg("pf2hop")               = true,
             nb::arg("n_probe")              = 1,
             nb::arg("max_visits")           = 0,
             nb::arg("rerank_factor")        = 0,
             nb::arg("n_cluster_probe")      = 0,
             nb::arg("n_cluster_seeds")      = 0,
             nb::arg("cap_cluster_members")  = 0,
             nb::arg("adaptive_probe_ratio") = 0.0f,
             nb::arg("presort_seed_mult")    = 0,
             nb::arg("scan_reorder")         = -1)
        .def("prepare_query", &PyUnifiedIndex::prepare_query, nb::arg("query"), nb::arg("out").noconvert())
        .def("run_prepared_query", &PyUnifiedIndex::run_prepared_query)
        .def("search_f32", &PyUnifiedIndex::search_f32, nb::arg("query").noconvert())
        .def("search_binary", &PyUnifiedIndex::search_binary, nb::arg("query").noconvert())
        .def("search_batch_f32", &PyUnifiedIndex::search_batch_f32, nb::arg("queries").noconvert())
        .def("search_batch_binary", &PyUnifiedIndex::search_batch_binary, nb::arg("queries").noconvert())
        .def("save", &PyUnifiedIndex::save, nb::arg("dir"))
        .def_static("load", &PyUnifiedIndex::load, nb::arg("dir"))
        .def("dimension", &PyUnifiedIndex::dimension)
        .def("metric", &PyUnifiedIndex::metric)
        .def("is_binary", &PyUnifiedIndex::is_binary)
        .def("__len__", &PyUnifiedIndex::size);
}
