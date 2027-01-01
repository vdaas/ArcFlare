// sdks/c/src/arcflare_c.cpp
// C ABI implementation for ArcFlare ANN index (unified Index + SetIndex).

#include "arcflare_c.h"
#include "arcflare/ArcFlare.hpp"
#include "arcflare/SetIndex.hpp"

#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

// ─── thread-local error string ────────────────────────────────────────────────
thread_local static std::string tl_last_error;

static void set_error(const std::exception& e) noexcept {
    try {
        tl_last_error = e.what();
    } catch (...) {
    }
}
static void set_error(const char* msg) noexcept {
    try {
        tl_last_error = msg;
    } catch (...) {
    }
}

const char* arcflare_last_error(void) {
    return tl_last_error.c_str();
}

// ─── internal index wrapper ───────────────────────────────────────────────────
struct ArcFlare_Index {
    std::unique_ptr<ArcFlare::Index> unified_;
    mutable std::shared_mutex rw_mu_;
};

void arcflare_free(ArcFlare_Index* h) {
    delete h;
}

int arcflare_dim(const ArcFlare_Index* h) {
    if (!h) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    return h->unified_ ? h->unified_->dimension() : 0;
}

size_t arcflare_size(const ArcFlare_Index* h) {
    if (!h) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    return h->unified_ ? h->unified_->size() : 0;
}

int arcflare_insert(ArcFlare_Index* h, const float* vec, uint32_t* id_out) {
    if (!h || !h->unified_ || !vec) {
        set_error("null argument");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        uint32_t id = h->unified_->insert(vec);
        if (id_out) *id_out = id;
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_insert_batch(ArcFlare_Index* h, const float* data, size_t n, int n_threads) {
    if (n == 0) return 0;
    if (!h || !h->unified_ || !data) {
        set_error("null argument");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->insertBatch(data, n, n_threads);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_insert_binary(ArcFlare_Index* h, const uint8_t* vec, uint32_t* id_out) {
    if (!h || !h->unified_ || !vec) {
        set_error("null argument");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        uint32_t id = h->unified_->insertBinary(vec);
        if (id_out) *id_out = id;
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_update(ArcFlare_Index* h, uint32_t id, const float* vec) {
    if (!h || !h->unified_ || !vec) {
        set_error("null argument");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        if (!h->unified_->update(id, vec)) {
            set_error("update: invalid or removed id");
            return -1;
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_update_binary(ArcFlare_Index* h, uint32_t id, const uint8_t* vec) {
    if (!h || !h->unified_ || !vec) {
        set_error("null argument");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        if (!h->unified_->updateBinary(id, vec)) {
            set_error("update_binary: invalid or removed id");
            return -1;
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_remove(ArcFlare_Index* h, uint32_t id) {
    if (!h || !h->unified_) {
        set_error("index not initialized");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        if (!h->unified_->remove(id)) {
            set_error("remove: invalid or already removed id");
            return -1;
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_flush(ArcFlare_Index* h) {
    if (!h || !h->unified_) {
        set_error("index not initialized");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->flush();
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_flush_to(ArcFlare_Index* h, const char* dir) {
    if (!h || !h->unified_ || !dir) {
        set_error("null argument");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->flush(dir);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

// ─── SetIndex ─────────────────────────────────────────────────────────────────

struct ArcFlare_SetIndex {
    std::unique_ptr<ArcFlare::SetIndex> impl;
    mutable std::shared_mutex rw_mu;
};

ArcFlare_SetIndex* arcflare_set_new(int R, int nn_k, float alpha, int sig_bits, int n_landmark, uint64_t seed) {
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
        auto h = std::make_unique<ArcFlare_SetIndex>();
        h->impl = std::make_unique<ArcFlare::SetIndex>(p);
        return h.release();
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    }
}

void arcflare_set_free(ArcFlare_SetIndex* h) {
    delete h;
}

int arcflare_set_build(ArcFlare_SetIndex* h, const uint64_t* offsets, const uint32_t* items, uint32_t n,
                       int n_threads) {
    if (!h || !offsets) {
        set_error("null argument");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu);
    if (!h->impl) {
        set_error("null argument");
        return -1;
    }
    try {
        h->impl->build(offsets, items, n, n_threads);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_set_search(const ArcFlare_SetIndex* h, const uint32_t* q, uint32_t qlen, int k, int ef, int rerank,
                        int n_entry, uint32_t* ids_out, float* dist_out) {
    if (!h || (!q && qlen) || !ids_out || !dist_out || k < 0 || ef < 0 || rerank < 0 || n_entry < 0) {
        set_error("invalid argument");
        return -1;
    }
    std::shared_lock<std::shared_mutex> lk(h->rw_mu);
    if (!h->impl) {
        set_error("invalid argument");
        return -1;
    }
    try {
        ArcFlare::SetSearchParams sp;
        sp.ef = static_cast<uint32_t>(ef);
        sp.rerank = static_cast<uint32_t>(rerank);
        sp.n_entry = static_cast<uint32_t>(n_entry);
        return static_cast<int>(h->impl->search(q, qlen, static_cast<uint32_t>(k), sp, ids_out, dist_out));
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_set_save(const ArcFlare_SetIndex* h, const char* dir) {
    if (!h || !dir) {
        set_error("null argument");
        return -1;
    }
    std::shared_lock<std::shared_mutex> lk(h->rw_mu);
    if (!h->impl) {
        set_error("null argument");
        return -1;
    }
    try {
        h->impl->save(dir);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_set_load(ArcFlare_SetIndex* h, const char* dir) {
    if (!h || !dir) {
        set_error("null argument");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu);
    if (!h->impl) {
        set_error("null argument");
        return -1;
    }
    try {
        h->impl->load(dir);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

size_t arcflare_set_size(const ArcFlare_SetIndex* h) {
    if (!h) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu);
    return h->impl ? h->impl->size() : 0;
}

// ─── Unified Public API ───────────────────────────────────────────────────────

ArcFlare_AdvancedConfig arcflare_advanced_config_default(void) {
    ArcFlare_AdvancedConfig a{};
    a.alpha = 1.0f;
    a.m0 = 0;
    a.keep_pruned = 0;
    a.pca_dim = -1;
    a.reorder = 1;
    a.reorder_mode = ARCFLARE_REORDER_AUTO;
    a.seed = 42;
    a.n_threads = 0;
    return a;
}

ArcFlare_Config arcflare_config_default(int dimension, ArcFlare_Metric metric) {
    ArcFlare_Config c{};
    c.dimension = dimension;
    c.metric = metric;
    c.m = 24;
    c.ef_construction = 200;
    c.quantization = ARCFLARE_QUANT_AUTO;
    c.advanced = arcflare_advanced_config_default();
    return c;
}

ArcFlare_AdvancedSearchConfig arcflare_advanced_search_config_default(void) {
    ArcFlare_AdvancedSearchConfig a{};
    a.rerank_n = 0;
    a.term_eps = -1.0f;
    a.adaptive_stop = 0.0f;
    return a;
}

ArcFlare_SearchConfig arcflare_search_config_default(int k, int ef) {
    ArcFlare_SearchConfig s{};
    s.k = k;
    s.ef = ef;
    s.n_threads = 0;
    s.advanced = arcflare_advanced_search_config_default();
    return s;
}

static ArcFlare::Config to_cpp_config(const ArcFlare_Config& c) {
    ArcFlare::Config out;
    out.dimension = c.dimension;
    out.metric = static_cast<ArcFlare::Metric>(c.metric);
    out.m = c.m;
    out.ef_construction = c.ef_construction;
    out.quantization = static_cast<ArcFlare::Quantization>(c.quantization);
    out.advanced.alpha = c.advanced.alpha;
    out.advanced.m0 = c.advanced.m0;
    out.advanced.keep_pruned = (c.advanced.keep_pruned != 0);
    out.advanced.pca_dim = c.advanced.pca_dim;
    out.advanced.reorder = (c.advanced.reorder != 0);
    out.advanced.reorder_mode = static_cast<ArcFlare::ReorderMode>(c.advanced.reorder_mode);
    out.advanced.seed = c.advanced.seed;
    out.advanced.n_threads = c.advanced.n_threads;
    return out;
}

static ArcFlare::SearchConfig to_cpp_search_config(const ArcFlare_SearchConfig* cfg) {
    if (!cfg) return ArcFlare::SearchConfig{};
    ArcFlare::SearchConfig s;
    s.k = cfg->k;
    s.ef = cfg->ef;
    s.n_threads = cfg->n_threads;
    s.advanced.rerank_n = cfg->advanced.rerank_n;
    s.advanced.term_eps = cfg->advanced.term_eps;
    s.advanced.adaptive_stop = cfg->advanced.adaptive_stop;
    return s;
}

ArcFlare_Index* arcflare_create(const ArcFlare_Config* cfg) {
    if (!cfg) {
        set_error("null config");
        return nullptr;
    }
    try {
        auto h = std::make_unique<ArcFlare_Index>();
        h->unified_ = std::make_unique<ArcFlare::Index>(to_cpp_config(*cfg));
        return h.release();
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    }
}

int arcflare_build_f32(ArcFlare_Index* h, const float* data, size_t n) {
    if (!h || !h->unified_) {
        set_error("null index");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->build(data, n);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_build_u8(ArcFlare_Index* h, const uint8_t* data, size_t n) {
    if (!h || !h->unified_) {
        set_error("null index");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->buildUint8(data, n);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_build_binary(ArcFlare_Index* h, const uint8_t* data, size_t n) {
    if (!h || !h->unified_) {
        set_error("null index");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->buildBinary(data, n);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_build_ood_f32(ArcFlare_Index* h, const float* data, size_t n, const float* learn_data, size_t n_learn,
                           const int32_t* learn_nbrs, int k_nbrs) {
    if (!h || !h->unified_) {
        set_error("null index");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->buildOod(data, n, learn_data, n_learn, learn_nbrs, k_nbrs);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_build_ood_u8(ArcFlare_Index* h, const uint8_t* data, size_t n, const float* learn_data, size_t n_learn,
                          const int32_t* learn_nbrs, int k_nbrs) {
    if (!h || !h->unified_) {
        set_error("null index");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->buildOodUint8(data, n, learn_data, n_learn, learn_nbrs, k_nbrs);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query(ArcFlare_Index* h, const float* query, const ArcFlare_SearchConfig* cfg,
                   ArcFlare_SearchResult* out) {
    if (!h || !h->unified_ || !query || !out) {
        set_error("null argument");
        return -1;
    }
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        const auto sc = to_cpp_search_config(cfg);
        const int k = (sc.k > 0) ? sc.k : 1;
        thread_local ArcFlare::SearchContext tl_ctx;
        thread_local std::vector<uint32_t> tl_ids;
        thread_local std::vector<float> tl_dists;
        if (tl_ids.size() < static_cast<size_t>(k)) {
            tl_ids.resize(static_cast<size_t>(k));
            tl_dists.resize(static_cast<size_t>(k));
        }
        h->unified_->searchInto(query, sc, tl_ctx, tl_ids.data(), tl_dists.data());
        int count = 0;
        for (int i = 0; i < k; ++i) {
            if (tl_ids[static_cast<size_t>(i)] == UINT32_MAX) break;
            out[count++] = {tl_ids[static_cast<size_t>(i)], tl_dists[static_cast<size_t>(i)]};
        }
        return count;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query_batch(ArcFlare_Index* h, const float* queries, size_t nq, const ArcFlare_SearchConfig* cfg,
                         ArcFlare_SearchResult* out) {
    if (!h || !h->unified_ || (!queries && nq > 0) || (!out && nq > 0)) {
        set_error("null argument");
        return -1;
    }
    if (nq == 0) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        const auto sc = to_cpp_search_config(cfg);
        const int k = (sc.k > 0) ? sc.k : 1;
        const size_t total = nq * static_cast<size_t>(k);
        thread_local std::vector<uint32_t> tl_ids;
        thread_local std::vector<float> tl_dists;
        if (tl_ids.size() < total) {
            tl_ids.resize(total);
            tl_dists.resize(total);
        }
        h->unified_->searchBatch(queries, nq, sc, tl_ids.data(), tl_dists.data());
        for (size_t i = 0; i < total; ++i) {
            out[i] = {tl_ids[i], tl_dists[i]};
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query_binary(ArcFlare_Index* h, const uint8_t* query, const ArcFlare_SearchConfig* cfg,
                          ArcFlare_SearchResult* out) {
    if (!h || !h->unified_ || !query || !out) {
        set_error("null argument");
        return -1;
    }
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        const auto sc = to_cpp_search_config(cfg);
        const int k = (sc.k > 0) ? sc.k : 1;
        thread_local std::vector<int64_t> tl_ids;
        thread_local std::vector<uint32_t> tl_dists;
        if (tl_ids.size() < static_cast<size_t>(k)) {
            tl_ids.resize(static_cast<size_t>(k));
            tl_dists.resize(static_cast<size_t>(k));
        }
        h->unified_->searchBinaryInto(query, sc, tl_ids.data(), tl_dists.data());
        int count = 0;
        for (int i = 0; i < k; ++i) {
            if (tl_ids[static_cast<size_t>(i)] < 0) break;
            out[count++] = {static_cast<uint32_t>(tl_ids[static_cast<size_t>(i)]),
                            static_cast<float>(tl_dists[static_cast<size_t>(i)])};
        }
        return count;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query_binary_batch(ArcFlare_Index* h, const uint8_t* queries, size_t nq, const ArcFlare_SearchConfig* cfg,
                                ArcFlare_SearchResult* out) {
    if (!h || !h->unified_ || (!queries && nq > 0) || (!out && nq > 0)) {
        set_error("null argument");
        return -1;
    }
    if (nq == 0) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        const auto sc = to_cpp_search_config(cfg);
        const int k = (sc.k > 0) ? sc.k : 1;
        const size_t total = nq * static_cast<size_t>(k);
        thread_local std::vector<int64_t> tl_ids;
        thread_local std::vector<uint32_t> tl_dists;
        if (tl_ids.size() < total) {
            tl_ids.resize(total);
            tl_dists.resize(total);
        }
        h->unified_->searchBinaryBatch(queries, nq, sc, tl_ids.data(), tl_dists.data());
        for (size_t i = 0; i < total; ++i) {
            out[i] = {tl_ids[i] >= 0 ? static_cast<uint32_t>(tl_ids[i]) : UINT32_MAX, static_cast<float>(tl_dists[i])};
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query_flat(ArcFlare_Index* h, const float* query, const ArcFlare_SearchConfig* cfg, uint32_t* ids_out,
                        float* dists_out) {
    if (!h || !h->unified_ || !query || !ids_out) {
        set_error("null argument");
        return -1;
    }
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        const auto sc = to_cpp_search_config(cfg);
        thread_local ArcFlare::SearchContext tl_ctx;
        h->unified_->searchInto(query, sc, tl_ctx, ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query_batch_flat(ArcFlare_Index* h, const float* queries, size_t nq, const ArcFlare_SearchConfig* cfg,
                              uint32_t* ids_out, float* dists_out) {
    if (!h || !h->unified_ || (nq > 0 && (!queries || !ids_out))) {
        set_error("null argument");
        return -1;
    }
    if (nq == 0) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->searchBatch(queries, nq, to_cpp_search_config(cfg), ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query_binary_flat(ArcFlare_Index* h, const uint8_t* query, const ArcFlare_SearchConfig* cfg,
                               int64_t* ids_out, uint32_t* dists_out) {
    if (!h || !h->unified_ || !query || !ids_out) {
        set_error("null argument");
        return -1;
    }
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->searchBinaryInto(query, to_cpp_search_config(cfg), ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query_binary_batch_flat(ArcFlare_Index* h, const uint8_t* queries, size_t nq,
                                     const ArcFlare_SearchConfig* cfg, int64_t* ids_out, uint32_t* dists_out) {
    if (!h || !h->unified_ || (nq > 0 && (!queries || !ids_out))) {
        set_error("null argument");
        return -1;
    }
    if (nq == 0) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->searchBinaryBatch(queries, nq, to_cpp_search_config(cfg), ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_save(const ArcFlare_Index* h, const char* dir) {
    if (!h || !h->unified_ || !dir) {
        set_error("null argument");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->save(dir);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_load(ArcFlare_Index** out, const char* dir) {
    if (!out || !dir) {
        set_error("null argument");
        return -1;
    }
    try {
        auto loaded = ArcFlare::Index::load(dir);
        auto h = std::make_unique<ArcFlare_Index>();
        h->unified_ = std::make_unique<ArcFlare::Index>(std::move(loaded));
        *out = h.release();
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

ArcFlare_Metric arcflare_metric(const ArcFlare_Index* h) {
    if (!h || !h->unified_) return ARCFLARE_METRIC_L2;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    return static_cast<ArcFlare_Metric>(h->unified_->metric());
}

ArcFlare_Quantization arcflare_resolved_quantization(const ArcFlare_Index* h) {
    if (!h || !h->unified_) return ARCFLARE_QUANT_AUTO;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    return static_cast<ArcFlare_Quantization>(h->unified_->resolvedQuantization());
}

// ─── Filtered Search C ABI ────────────────────────────────────────────────────

namespace {

struct CCallbackTrampoline {
    ArcFlare_FilterCallback fn;
    const void* user_ctx;
};

bool c_filter_trampoline(const void* ctx, uint32_t id) noexcept {
    const auto* tr = static_cast<const CCallbackTrampoline*>(ctx);
    return tr && tr->fn && (tr->fn(tr->user_ctx, id) != 0);
}

ArcFlare::FilterView to_cpp_filter_view(const ArcFlare_FilterView* fv, CCallbackTrampoline& tr) noexcept {
    if (!fv || fv->mode == ARCFLARE_FILTER_NONE) return ArcFlare::FilterView::none();
    const auto scope =
        (fv->scope == ARCFLARE_FILTER_INTERNAL) ? ArcFlare::FilterScope::Internal : ArcFlare::FilterScope::External;
    if (fv->mode == ARCFLARE_FILTER_BITMASK) {
        return ArcFlare::FilterView::fromBitset(static_cast<const uint64_t*>(fv->ptr), fv->count, scope,
                                                fv->invert != 0);
    }
    if (fv->mode == ARCFLARE_FILTER_ID_LIST) {
        return ArcFlare::FilterView::fromIds(static_cast<const uint32_t*>(fv->ptr), fv->count, scope);
    }
    tr.fn = fv->callback;
    tr.user_ctx = fv->ptr;
    auto out = ArcFlare::FilterView::fromCallback(&c_filter_trampoline, &tr, scope);
    out.invert = (fv->invert != 0);
    return out;
}

} // namespace

ArcFlare_FilterView arcflare_filter_view_none(void) {
    ArcFlare_FilterView v{};
    v.mode = ARCFLARE_FILTER_NONE;
    v.scope = ARCFLARE_FILTER_EXTERNAL;
    return v;
}

ArcFlare_FilterView arcflare_filter_view_bitset(const uint64_t* bits, size_t n_bits, ArcFlare_FilterScope scope,
                                                int invert) {
    ArcFlare_FilterView v{};
    v.mode = ARCFLARE_FILTER_BITMASK;
    v.scope = scope;
    v.invert = invert;
    v.ptr = bits;
    v.count = n_bits;
    return v;
}

ArcFlare_FilterView arcflare_filter_view_ids(const uint32_t* ids, size_t n_ids, ArcFlare_FilterScope scope) {
    ArcFlare_FilterView v{};
    v.mode = ARCFLARE_FILTER_ID_LIST;
    v.scope = scope;
    v.ptr = ids;
    v.count = n_ids;
    return v;
}

int arcflare_set_attr_int(ArcFlare_Index* h, uint32_t id, const char* field, int64_t val) {
    if (!h || !h->unified_ || !field) {
        set_error("null argument");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->setAttrInt(id, field, val);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_set_attr_double(ArcFlare_Index* h, uint32_t id, const char* field, double val) {
    if (!h || !h->unified_ || !field) {
        set_error("null argument");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->setAttrDouble(id, field, val);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_set_attr_str(ArcFlare_Index* h, uint32_t id, const char* field, const char* val) {
    if (!h || !h->unified_ || !field || !val) {
        set_error("null argument");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->setAttrString(id, field, val);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_remove_attrs(ArcFlare_Index* h, uint32_t id) {
    if (!h || !h->unified_) {
        set_error("null argument");
        return -1;
    }
    std::unique_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        h->unified_->removeAttributes(id);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query_filtered_flat(ArcFlare_Index* h, const float* query, const ArcFlare_FilterView* filter,
                                 const ArcFlare_SearchConfig* cfg, uint32_t* ids_out, float* dists_out) {
    if (!h || !h->unified_ || !query || !ids_out) {
        set_error("null argument");
        return -1;
    }
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        CCallbackTrampoline tr{};
        const auto fv = to_cpp_filter_view(filter, tr);
        thread_local ArcFlare::SearchContext tl_ctx;
        h->unified_->searchFilteredInto(query, fv, to_cpp_search_config(cfg), tl_ctx, ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query_batch_filtered_flat(ArcFlare_Index* h, const float* queries, size_t nq,
                                       const ArcFlare_FilterView* filters, size_t n_filters,
                                       const ArcFlare_SearchConfig* cfg, uint32_t* ids_out, float* dists_out) {
    if (!h || !h->unified_ || (nq > 0 && (!queries || !ids_out))) {
        set_error("null argument");
        return -1;
    }
    if (nq == 0) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        const auto sc = to_cpp_search_config(cfg);
        if (!filters || n_filters == 0) {
            h->unified_->searchBatchFiltered(queries, nq, ArcFlare::FilterView::none(), sc, ids_out, dists_out);
        } else if (n_filters == 1) {
            CCallbackTrampoline tr{};
            const auto fv = to_cpp_filter_view(filters, tr);
            h->unified_->searchBatchFiltered(queries, nq, fv, sc, ids_out, dists_out);
        } else {
            if (n_filters != nq) {
                set_error("n_filters must be 0, 1, or nq");
                return -1;
            }
            std::vector<CCallbackTrampoline> trs(nq);
            std::vector<ArcFlare::FilterView> fvs(nq);
            for (size_t i = 0; i < nq; ++i) fvs[i] = to_cpp_filter_view(&filters[i], trs[i]);
            h->unified_->searchBatchFiltered(queries, nq, fvs.data(), sc, ids_out, dists_out);
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query_binary_filtered_flat(ArcFlare_Index* h, const uint8_t* query, const ArcFlare_FilterView* filter,
                                        const ArcFlare_SearchConfig* cfg, int64_t* ids_out, uint32_t* dists_out) {
    if (!h || !h->unified_ || !query || !ids_out) {
        set_error("null argument");
        return -1;
    }
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        CCallbackTrampoline tr{};
        const auto fv = to_cpp_filter_view(filter, tr);
        h->unified_->searchBinaryFilteredInto(query, fv, to_cpp_search_config(cfg), ids_out, dists_out);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query_binary_batch_filtered_flat(ArcFlare_Index* h, const uint8_t* queries, size_t nq,
                                              const ArcFlare_FilterView* filters, size_t n_filters,
                                              const ArcFlare_SearchConfig* cfg, int64_t* ids_out, uint32_t* dists_out) {
    if (!h || !h->unified_ || (nq > 0 && (!queries || !ids_out))) {
        set_error("null argument");
        return -1;
    }
    if (nq == 0) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        const auto sc = to_cpp_search_config(cfg);
        if (!filters || n_filters == 0) {
            h->unified_->searchBinaryBatchFiltered(queries, nq, ArcFlare::FilterView::none(), sc, ids_out, dists_out);
        } else if (n_filters == 1) {
            CCallbackTrampoline tr{};
            const auto fv = to_cpp_filter_view(filters, tr);
            h->unified_->searchBinaryBatchFiltered(queries, nq, fv, sc, ids_out, dists_out);
        } else {
            if (n_filters != nq) {
                set_error("n_filters must be 0, 1, or nq");
                return -1;
            }
            std::vector<CCallbackTrampoline> trs(nq);
            std::vector<ArcFlare::FilterView> fvs(nq);
            for (size_t i = 0; i < nq; ++i) fvs[i] = to_cpp_filter_view(&filters[i], trs[i]);
            h->unified_->searchBinaryBatchFiltered(queries, nq, fvs.data(), sc, ids_out, dists_out);
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

// ─── Declarative Filter AST ───────────────────────────────────────────────────

struct ArcFlare_Filter {
    ArcFlare::Filter expr;
};

void arcflare_filter_free(ArcFlare_Filter* f) {
    delete f;
}

template <typename Fn> static ArcFlare_Filter* make_c_filter(const char* field, Fn&& builder) {
    if (!field) {
        set_error("null field");
        return nullptr;
    }
    try {
        auto f = std::make_unique<ArcFlare_Filter>();
        f->expr = builder(std::string(field));
        return f.release();
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    }
}

ArcFlare_Filter* arcflare_filter_eq_int(const char* field, int64_t val) {
    return make_c_filter(field, [val](std::string k) { return ArcFlare::Filter::eq(std::move(k), val); });
}
ArcFlare_Filter* arcflare_filter_eq_double(const char* field, double val) {
    return make_c_filter(field, [val](std::string k) { return ArcFlare::Filter::eq(std::move(k), val); });
}
ArcFlare_Filter* arcflare_filter_eq_str(const char* field, const char* val) {
    if (!val) {
        set_error("null value");
        return nullptr;
    }
    return make_c_filter(field, [val](std::string k) { return ArcFlare::Filter::eq(std::move(k), std::string(val)); });
}
ArcFlare_Filter* arcflare_filter_ne_int(const char* field, int64_t val) {
    return make_c_filter(field, [val](std::string k) { return ArcFlare::Filter::ne(std::move(k), val); });
}
ArcFlare_Filter* arcflare_filter_ne_double(const char* field, double val) {
    return make_c_filter(field, [val](std::string k) { return ArcFlare::Filter::ne(std::move(k), val); });
}
ArcFlare_Filter* arcflare_filter_ne_str(const char* field, const char* val) {
    if (!val) {
        set_error("null value");
        return nullptr;
    }
    return make_c_filter(field, [val](std::string k) { return ArcFlare::Filter::ne(std::move(k), std::string(val)); });
}
ArcFlare_Filter* arcflare_filter_lt_int(const char* field, int64_t val) {
    return make_c_filter(field, [val](std::string k) { return ArcFlare::Filter::lt(std::move(k), val); });
}
ArcFlare_Filter* arcflare_filter_lt_double(const char* field, double val) {
    return make_c_filter(field, [val](std::string k) { return ArcFlare::Filter::lt(std::move(k), val); });
}
ArcFlare_Filter* arcflare_filter_le_int(const char* field, int64_t val) {
    return make_c_filter(field, [val](std::string k) { return ArcFlare::Filter::le(std::move(k), val); });
}
ArcFlare_Filter* arcflare_filter_le_double(const char* field, double val) {
    return make_c_filter(field, [val](std::string k) { return ArcFlare::Filter::le(std::move(k), val); });
}
ArcFlare_Filter* arcflare_filter_gt_int(const char* field, int64_t val) {
    return make_c_filter(field, [val](std::string k) { return ArcFlare::Filter::gt(std::move(k), val); });
}
ArcFlare_Filter* arcflare_filter_gt_double(const char* field, double val) {
    return make_c_filter(field, [val](std::string k) { return ArcFlare::Filter::gt(std::move(k), val); });
}
ArcFlare_Filter* arcflare_filter_ge_int(const char* field, int64_t val) {
    return make_c_filter(field, [val](std::string k) { return ArcFlare::Filter::ge(std::move(k), val); });
}
ArcFlare_Filter* arcflare_filter_ge_double(const char* field, double val) {
    return make_c_filter(field, [val](std::string k) { return ArcFlare::Filter::ge(std::move(k), val); });
}
ArcFlare_Filter* arcflare_filter_between_int(const char* field, int64_t lo, int64_t hi) {
    return make_c_filter(field, [lo, hi](std::string k) { return ArcFlare::Filter::between(std::move(k), lo, hi); });
}
ArcFlare_Filter* arcflare_filter_between_double(const char* field, double lo, double hi) {
    return make_c_filter(field, [lo, hi](std::string k) { return ArcFlare::Filter::between(std::move(k), lo, hi); });
}
ArcFlare_Filter* arcflare_filter_in_int(const char* field, const int64_t* vals, size_t n) {
    if (n > 0 && !vals) {
        set_error("null values");
        return nullptr;
    }
    return make_c_filter(field, [vals, n](std::string k) {
        std::vector<ArcFlare::FilterValue> vec;
        vec.reserve(n);
        for (size_t i = 0; i < n; ++i) vec.emplace_back(vals[i]);
        return ArcFlare::Filter::in(std::move(k), std::move(vec));
    });
}
ArcFlare_Filter* arcflare_filter_in_double(const char* field, const double* vals, size_t n) {
    if (n > 0 && !vals) {
        set_error("null values");
        return nullptr;
    }
    return make_c_filter(field, [vals, n](std::string k) {
        std::vector<ArcFlare::FilterValue> vec;
        vec.reserve(n);
        for (size_t i = 0; i < n; ++i) vec.emplace_back(vals[i]);
        return ArcFlare::Filter::in(std::move(k), std::move(vec));
    });
}
ArcFlare_Filter* arcflare_filter_in_str(const char* field, const char* const* vals, size_t n) {
    if (n > 0 && !vals) {
        set_error("null values");
        return nullptr;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!vals[i]) {
            set_error("null string element");
            return nullptr;
        }
    }
    return make_c_filter(field, [vals, n](std::string k) {
        std::vector<ArcFlare::FilterValue> vec;
        vec.reserve(n);
        for (size_t i = 0; i < n; ++i) vec.emplace_back(std::string(vals[i]));
        return ArcFlare::Filter::in(std::move(k), std::move(vec));
    });
}
ArcFlare_Filter* arcflare_filter_and(const ArcFlare_Filter* a, const ArcFlare_Filter* b) {
    if (!a || !b) {
        set_error("null filter");
        return nullptr;
    }
    try {
        auto f = std::make_unique<ArcFlare_Filter>();
        f->expr = ArcFlare::Filter::and_(a->expr, b->expr);
        return f.release();
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    }
}
ArcFlare_Filter* arcflare_filter_or(const ArcFlare_Filter* a, const ArcFlare_Filter* b) {
    if (!a || !b) {
        set_error("null filter");
        return nullptr;
    }
    try {
        auto f = std::make_unique<ArcFlare_Filter>();
        f->expr = ArcFlare::Filter::or_(a->expr, b->expr);
        return f.release();
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    }
}
ArcFlare_Filter* arcflare_filter_not(const ArcFlare_Filter* a) {
    if (!a) {
        set_error("null filter");
        return nullptr;
    }
    try {
        auto f = std::make_unique<ArcFlare_Filter>();
        f->expr = ArcFlare::Filter::not_(a->expr);
        return f.release();
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    }
}

int arcflare_query_filter(ArcFlare_Index* h, const float* query, const ArcFlare_Filter* filter,
                          const ArcFlare_SearchConfig* cfg, ArcFlare_SearchResult* out) {
    if (!h || !h->unified_ || !query || !out) {
        set_error("null argument");
        return -1;
    }
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        const auto sc = to_cpp_search_config(cfg);
        const auto hits = filter ? h->unified_->search(query, filter->expr, sc) : h->unified_->search(query, sc);
        for (size_t i = 0; i < hits.size(); ++i) {
            out[i].id = hits[i].id;
            out[i].distance = hits[i].distance;
        }
        return static_cast<int>(hits.size());
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query_batch_filter(ArcFlare_Index* h, const float* queries, size_t nq, const ArcFlare_Filter* filter,
                                const ArcFlare_SearchConfig* cfg, uint32_t* ids_out, float* dists_out) {
    if (!h || !h->unified_ || (nq > 0 && (!queries || !ids_out))) {
        set_error("null argument");
        return -1;
    }
    if (nq == 0) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        const auto sc = to_cpp_search_config(cfg);
        if (filter) {
            h->unified_->searchBatch(queries, nq, filter->expr, sc, ids_out, dists_out);
        } else {
            h->unified_->searchBatch(queries, nq, sc, ids_out, dists_out);
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query_binary_filter(ArcFlare_Index* h, const uint8_t* query, const ArcFlare_Filter* filter,
                                 const ArcFlare_SearchConfig* cfg, ArcFlare_SearchResult* out) {
    if (!h || !h->unified_ || !query || !out) {
        set_error("null argument");
        return -1;
    }
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        const auto sc = to_cpp_search_config(cfg);
        const auto hits =
            filter ? h->unified_->searchBinary(query, filter->expr, sc) : h->unified_->searchBinary(query, sc);
        for (size_t i = 0; i < hits.size(); ++i) {
            out[i].id = hits[i].id;
            out[i].distance = hits[i].distance;
        }
        return static_cast<int>(hits.size());
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int arcflare_query_binary_batch_filter(ArcFlare_Index* h, const uint8_t* queries, size_t nq,
                                       const ArcFlare_Filter* filter, const ArcFlare_SearchConfig* cfg,
                                       int64_t* ids_out, uint32_t* dists_out) {
    if (!h || !h->unified_ || (nq > 0 && (!queries || !ids_out))) {
        set_error("null argument");
        return -1;
    }
    if (nq == 0) return 0;
    std::shared_lock<std::shared_mutex> lk(h->rw_mu_);
    try {
        const auto sc = to_cpp_search_config(cfg);
        if (filter) {
            h->unified_->searchBinaryBatch(queries, nq, filter->expr, sc, ids_out, dists_out);
        } else {
            h->unified_->searchBinaryBatch(queries, nq, sc, ids_out, dists_out);
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}
