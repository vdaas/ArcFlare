// sdks/c/src/arcflare_c.cpp
// C ABI implementation for ArcFlare ANN index.
//
// 2-phase design:
//   Phase 1 (after arcflare_new):       pre_bq_ valid, impl_ is nullptr
//   Phase 2 (after arcflare_build_*):   pre_bq_ consumed, impl_ valid
//   After arcflare_load:                pre_bq_ nullptr, impl_ valid (same as Phase 2)

#include "arcflare_c.h"
#include "arcflare/Index.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/SoAGraph.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/MetricType.hpp"
#include "arcflare/SetIndex.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ─── thread-local error string ────────────────────────────────────────────────
thread_local static std::string tl_last_error;

static void set_error(const std::exception& e) noexcept {
    try { tl_last_error = e.what(); } catch (...) {}
}
static void set_error(const char* msg) noexcept {
    try { tl_last_error = msg; } catch (...) {}
}

const char* arcflare_last_error(void) {
    return tl_last_error.c_str();
}

// ─── internal index wrapper ───────────────────────────────────────────────────
struct ArcFlare_Index {
    ArcFlare::ArcFlareIndex::Property         prop_;
    std::unique_ptr<ArcFlare::SignQuantizer>  pre_bq_;  // valid before build
    std::unique_ptr<ArcFlare::ArcFlareIndex>  impl_;    // valid after build
    int dim_ = 0;
    mutable std::shared_mutex                 rw_mu_;
};

// ─── SearchParameters conversion helper ──────────────────────────────────────
static ArcFlare::SearchParameters to_cpp(const ArcFlare_SearchParams& p) {
    ArcFlare::SearchParameters sp;
    sp.k                    = p.k;
    sp.ef                   = p.ef;
    sp.max_visits           = p.max_visits;
    sp.rerank_factor        = p.rerank_factor;
    sp.rerank_n             = p.rerank_n;
    sp.n_cluster_probe      = p.n_cluster_probe;
    sp.n_probe              = p.n_probe;
    sp.seeds                = p.seeds;
    sp.n_cluster_seeds      = p.n_cluster_seeds;
    sp.term_eps             = p.term_eps;
    sp.cap_cluster_members  = p.cap_cluster_members;
    sp.scan_reorder         = p.scan_reorder;
    // API boundary: unknown values fall back to Auto instead of an out-of-range enum.
    if (p.beam_mode >= 0 && p.beam_mode <= static_cast<int>(ArcFlare::BeamMode::SQ4U))
        sp.beam_mode = static_cast<ArcFlare::BeamMode>(p.beam_mode);
    return sp;
}

// ─── API implementation ───────────────────────────────────────────────────────

ArcFlare_SearchParams arcflare_params_default(void) {
    ArcFlare_SearchParams p{};
    p.k                     = 10;
    p.ef                    = 0;
    p.max_visits            = 0;
    p.rerank_factor         = 0;
    p.rerank_n              = 0;
    p.n_cluster_probe       = 4;
    p.n_probe               = 0;
    p.seeds                 = 0;
    p.n_cluster_seeds       = 0;
    p.term_eps              = -1.0f;
    p.cap_cluster_members   = 0;
    p.scan_reorder          = -1;
    p.beam_mode             = 0;
    return p;
}

ArcFlare_Index* arcflare_new(int dim, float alpha, int max_edges,
                              int angular, int k_clusters,
                              int n_entry_points, int n_cluster_seeds) {
    if (dim <= 0 || dim > 65535 || max_edges < 0 || k_clusters < 0 ||
        n_entry_points < 0 || n_cluster_seeds < 0) {
        set_error("invalid index construction parameter");
        return nullptr;
    }
    try {
        auto* h = new ArcFlare_Index;
        h->dim_                   = dim;
        h->prop_.dimension        = dim;
        h->prop_.alpha            = alpha;
        h->prop_.max_edges        = max_edges;
        h->prop_.k_clusters       = k_clusters;
        h->prop_.n_entry_points   = n_entry_points;
        h->prop_.n_cluster_seeds  = n_cluster_seeds;
        h->prop_.gamma_enq        = 0.15f;
        h->prop_.gamma_term       = 0.35f;
        h->prop_.k_prime_factor   = 2.0f;
        h->prop_.metric = angular ? ArcFlare::MetricType::Angular
                                  : ArcFlare::MetricType::L2;
        h->pre_bq_ = std::make_unique<ArcFlare::SignQuantizer>();
        h->pre_bq_->init(dim);
        h->pre_bq_->setRandomRotation(42);
        return h;
    } catch (const std::exception& e) { set_error(e); return nullptr; }
}

void arcflare_free(ArcFlare_Index* h) { delete h; }

int arcflare_dim(const ArcFlare_Index* h) {
    if (!h) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    return h->dim_;
}

// Build from flat [N × D] float data.
// Mirrors Python SDK build(): calibrateTau → ArcFlareIndex → insertBatch.
int arcflare_build_from_data(ArcFlare_Index* h, const float* data, int n,
                              int n_threads, int batch_size) {
    if (!h) { set_error("null index"); return -1; }
    if (!data) { set_error("null data"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    if (n <= 0 || h->dim_ <= 0) { set_error("n and dim must be positive"); return -1; }
    if (h->impl_) { set_error("already built; use insert_batch for incremental inserts"); return -1; }
    if (!h->pre_bq_) { set_error("SignQuantizer not initialized"); return -1; }
    try {
        // calibrateTau on first min(n, 50000) samples
        {
            int ns = std::min(n, 50000);
            std::vector<const float*> ptrs(static_cast<size_t>(ns));
            for (int i = 0; i < ns; ++i)
                ptrs[static_cast<size_t>(i)] = data + static_cast<size_t>(i) * h->dim_;
            h->pre_bq_->calibrateTau(ptrs, ns, h->prop_.metric);
        }

        auto graph = std::make_unique<ArcFlare::SoAGraph>((h->dim_ + 63) / 64);
        h->impl_ = std::make_unique<ArcFlare::ArcFlareIndex>(
            h->prop_, std::move(*h->pre_bq_), std::move(graph),
            std::vector<uint32_t>{}, std::vector<uint16_t>{});
        h->pre_bq_.reset();  // consumed

#ifdef _OPENMP
        if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
        n_threads = 1;
#endif
        if (batch_size <= 0) batch_size = n;
        for (int b = 0; b < n;) {
            int bn = std::min(batch_size, n - b);
            h->impl_->insertBatch(
                data + static_cast<size_t>(b) * h->dim_, bn, n_threads);
            b += bn;
        }
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_insert_batch(ArcFlare_Index* h, const float* data, int n, int n_threads) {
    if (!h) { set_error("index not built; call arcflare_build_from_data first"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not built; call arcflare_build_from_data first"); return -1; }
    if (n < 0 || h->dim_ <= 0) { set_error("invalid n or index dim"); return -1; }
    if (n == 0) return 0;
    if (!data) { set_error("null data"); return -1; }
    try {
#ifdef _OPENMP
        if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
        n_threads = 1;
#endif
        h->impl_->insertBatch(data, n, n_threads);
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_insert(ArcFlare_Index* h, const float* vec, uint32_t* id_out) {
    if (!h || !vec) { set_error(!h ? "index not built" : "null vec or invalid dim"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not built"); return -1; }
    if (h->dim_ <= 0) { set_error("null vec or invalid dim"); return -1; }
    try {
        std::vector<float> v(vec, vec + h->dim_);
        uint32_t id = h->impl_->insert(v);
        if (id_out) *id_out = id;
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_build_multi_tier(ArcFlare_Index* h, int routing_pq_m) {
    if (!h) { set_error("index not built"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not built"); return -1; }
    try {
        if (routing_pq_m > 0) h->impl_->setRoutingPQM(routing_pq_m);
        h->impl_->buildMultiTier();
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_encode_new_node(ArcFlare_Index* h, uint32_t new_id) {
    if (!h) { set_error("index not built"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not built"); return -1; }
    try { h->impl_->encodeNewNodeMultiTier(new_id); return 0; }
    catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_save(ArcFlare_Index* h, const char* dir) {
    if (!h || !dir) { set_error(!h ? "index not built" : "null dir"); return -1; }
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not built"); return -1; }
    try {
        fs::create_directories(dir);
        h->impl_->save(std::string(dir) + "/aqindex");
        h->impl_->saveMultiTier(dir);
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_load(ArcFlare_Index** out, const char* dir) {
    if (!out || !dir) { set_error("null argument"); return -1; }
    try {
        std::string d(dir);
        auto* h = new ArcFlare_Index;
        std::unique_ptr<ArcFlare_Index> guard(h);
        h->impl_ = std::make_unique<ArcFlare::ArcFlareIndex>(
            ArcFlare::ArcFlareIndex::load(d + "/aqindex"));
        h->impl_->loadMultiTier(d);
        h->dim_ = h->impl_->dim();
        h->prop_ = h->impl_->prop();
        *out = guard.release();
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_search(ArcFlare_Index* h, const float* query,
                    const ArcFlare_SearchParams* params,
                    ArcFlare_SearchResult* results_out, int k) {
    if (!h) { set_error("index not loaded"); return -1; }
    if (!query || !params || !results_out) { set_error("null argument"); return -1; }
    if (k < 0) { set_error("invalid k or index dim"); return -1; }
    if (k == 0) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not loaded"); return -1; }
    if (h->dim_ <= 0) { set_error("invalid k or index dim"); return -1; }
    try {
        std::vector<float> qvec(query, query + h->dim_);
        ArcFlare::SearchParameters sp = to_cpp(*params);
        sp.k = k;
        // Reused per thread: Index::search resets all per-query state and resizes the visited bitset on size change.
        thread_local ArcFlare::SearchContext ctx;
        auto res = h->impl_->search(qvec, sp, ctx);
        const float inf = std::numeric_limits<float>::infinity();
        for (int i = 0; i < k; ++i) {
            if (i < static_cast<int>(res.size())) {
                results_out[i] = {res[static_cast<size_t>(i)].id,
                                  res[static_cast<size_t>(i)].distance};
            } else {
                results_out[i] = {UINT32_MAX, inf};
            }
        }
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_search_batch(ArcFlare_Index* h, const float* queries, int nq,
                          const ArcFlare_SearchParams* params,
                          ArcFlare_SearchResult* results_out,
                          int k, int n_threads) {
    if (!h) { set_error("index not loaded"); return -1; }
    if (!queries || !params || !results_out) { set_error("null argument"); return -1; }
    if (nq < 0 || k < 0) { set_error("invalid nq or k"); return -1; }
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not loaded"); return -1; }
    if (!h->impl_->hasMultiTier()) {
        set_error("index not built; call arcflare_build_multi_tier() first");
        return -1;
    }
    if (h->dim_ != h->impl_->dim()) {
        set_error("internal error: index handle dim_ out of sync with index dimension");
        return -1;
    }
    if (nq == 0 || k == 0) return 0;
    try {
        ArcFlare::SearchParameters sp = to_cpp(*params);
        sp.k = k;
        const int d = h->dim_;
        const size_t total = static_cast<size_t>(nq) * static_cast<size_t>(k);
        const float inf = std::numeric_limits<float>::infinity();

        std::vector<uint32_t> flat_ids(total);
        std::vector<float> flat_dists(total);
        h->impl_->searchBatchFlat(queries, nq, d, sp, n_threads,
                                  flat_ids.data(), flat_dists.data());

        for (size_t i = 0; i < total; ++i) {
            const uint32_t id = flat_ids[i];
            results_out[i] = (id != UINT32_MAX)
                ? ArcFlare_SearchResult{id, flat_dists[i]}
                : ArcFlare_SearchResult{UINT32_MAX, inf};
        }
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_remove(ArcFlare_Index* h, uint32_t id) {
    if (!h) { set_error("index not built"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not built"); return -1; }
    try { h->impl_->remove(id); return 0; }
    catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_rebuild(ArcFlare_Index* h) {
    if (!h) { set_error("index not built"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not built"); return -1; }
    try { h->impl_->rebuild(); return 0; }
    catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_compact_tombstones(ArcFlare_Index* h) {
    if (!h) { set_error("index not built"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not built"); return -1; }
    // ArcFlareIndex does not expose a standalone compactTombstones(); rebuild()
    // subsumes compaction (removes tombstones, re-selects entry points).
    try { h->impl_->rebuild(); return 0; }
    catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_rebuild_brute_force(ArcFlare_Index* h, int k_neighbors,
                                  int n_threads, float new_alpha,
                                  int new_max_edges, int k_cross, int n_check) {
    if (!h) { set_error("index not built"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not built"); return -1; }
    try {
        h->impl_->rebuildGraphBruteForce(k_neighbors, n_threads,
                                          new_alpha, new_max_edges,
                                          k_cross, n_check);
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_rebuild_self(ArcFlare_Index* h, int k_search, float gamma,
                           int n_threads, float new_alpha, int new_max_edges) {
    if (!h) { set_error("index not built"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not built"); return -1; }
    try {
        h->impl_->rebuildGraphSelf(k_search, gamma, n_threads, new_alpha, new_max_edges);
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_rebuild_multi_tier(ArcFlare_Index* h, int k_clusters,
                                 int routing_pq_m, int n_threads) {
    if (!h) { set_error("index not built"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not built"); return -1; }
    (void)n_threads;  // buildMultiTier uses OMP_NUM_THREADS internally
    try {
        if (k_clusters > 0) {
            h->prop_.k_clusters        = k_clusters;  // keep h->prop_ as single source of truth
            h->impl_->prop().k_clusters = k_clusters;
        }
        if (routing_pq_m > 0) h->impl_->setRoutingPQM(routing_pq_m);
        h->impl_->buildMultiTier();
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_rebuild_routing_pq(ArcFlare_Index* h, int routing_pq_m) {
    if (!h) { set_error("index not built"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not built"); return -1; }
    try { h->impl_->rebuildRoutingPQ(routing_pq_m); return 0; }
    catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_reorder_locality(ArcFlare_Index* h, const char* mode) {
    if (!h) { set_error("index not built"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) { set_error("index not built"); return -1; }
    try {
        ArcFlare::ArcFlareIndex::ReorderMode m = ArcFlare::ArcFlareIndex::ReorderMode::GORDER;
        if (mode) {
            std::string ms(mode);
            if      (ms == "bfs")    m = ArcFlare::ArcFlareIndex::ReorderMode::BFS;
            else if (ms == "rcm")    m = ArcFlare::ArcFlareIndex::ReorderMode::RCM;
            else if (ms == "gorder") m = ArcFlare::ArcFlareIndex::ReorderMode::GORDER;
        }
        h->impl_->reorderForLocality(m);
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

size_t arcflare_size(const ArcFlare_Index* h) {
    if (!h) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    if (!h->impl_) return 0;
    return h->impl_->size();
}

// ─── SetIndex ─────────────────────────────────────────────────────────────────

struct ArcFlare_SetIndex {
    std::unique_ptr<ArcFlare::SetIndex> impl;
    mutable std::shared_mutex rw_mu;
};

ArcFlare_SetIndex* arcflare_set_new(int R, int nn_k, float alpha, int sig_bits,
                                    int n_landmark, uint64_t seed) {
    if (R <= 0 || nn_k <= 0 || sig_bits < 0 || n_landmark < 0) {
        set_error("invalid SetIndex parameters");
        return nullptr;
    }
    try {
        ArcFlare::SetIndexParams p;
        p.R = static_cast<uint32_t>(R);
        p.nn_k = static_cast<uint32_t>(nn_k);
        p.alpha = alpha;
        p.sig_bits = static_cast<uint32_t>(sig_bits);
        p.n_landmark = static_cast<uint32_t>(n_landmark);
        p.seed = seed;
        auto h = std::make_unique<ArcFlare_SetIndex>();  // no leak if the next line throws
        h->impl = std::make_unique<ArcFlare::SetIndex>(p);
        return h.release();
    } catch (const std::exception& e) { set_error(e); return nullptr; }
}

void arcflare_set_free(ArcFlare_SetIndex* h) { delete h; }

int arcflare_set_build(ArcFlare_SetIndex* h, const uint64_t* offsets, const uint32_t* items,
                       uint32_t n, int n_threads) {
    if (!h || !offsets) { set_error("null argument"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu);
    if (!h->impl) { set_error("null argument"); return -1; }
    try {
        h->impl->build(offsets, items, n, n_threads);  // strong guarantee: a failed build keeps the old index
        return 0;
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_set_search(const ArcFlare_SetIndex* h, const uint32_t* q, uint32_t qlen, int k, int ef,
                        int rerank, int n_entry, uint32_t* ids_out, float* dist_out) {
    if (!h || (!q && qlen) || !ids_out || !dist_out || k < 0 || ef < 0 || rerank < 0 ||
        n_entry < 0) {
        set_error("invalid argument");
        return -1;
    }
    std::shared_lock<std::shared_mutex> lk(h->rw_mu);
    if (!h->impl) { set_error("invalid argument"); return -1; }
    try {
        ArcFlare::SetSearchParams sp;
        sp.ef = static_cast<uint32_t>(ef);
        sp.rerank = static_cast<uint32_t>(rerank);
        sp.n_entry = static_cast<uint32_t>(n_entry);
        return static_cast<int>(
            h->impl->search(q, qlen, static_cast<uint32_t>(k), sp, ids_out, dist_out));
    } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_set_save(const ArcFlare_SetIndex* h, const char* dir) {
    if (!h || !dir) { set_error("null argument"); return -1; }
    std::shared_lock<std::shared_mutex> lk(h->rw_mu);
    if (!h->impl) { set_error("null argument"); return -1; }
    try { h->impl->save(dir); return 0; } catch (const std::exception& e) { set_error(e); return -1; }
}

int arcflare_set_load(ArcFlare_SetIndex* h, const char* dir) {
    if (!h || !dir) { set_error("null argument"); return -1; }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu);
    if (!h->impl) { set_error("null argument"); return -1; }
    try { h->impl->load(dir); return 0; } catch (const std::exception& e) { set_error(e); return -1; }
}

size_t arcflare_set_size(const ArcFlare_SetIndex* h) {
    if (!h) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu);
    return h->impl ? h->impl->size() : 0;
}
