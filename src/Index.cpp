#include "IndexSearchInternal.hpp"

namespace ArcFlare {

ArcFlareIndex::ArcFlareIndex(Property prop, SignQuantizer bq, std::unique_ptr<SoAGraph> graph,
                             std::vector<uint32_t> eps, std::vector<uint16_t> raw_flat)
    : prop_(prop), bq_(std::move(bq)), graph_(std::move(graph)), pruner_(prop.alpha, prop.kappa),
      entry_points_(std::move(eps)), raw_flat_(raw_flat.begin(), raw_flat.end()) {
    searcher_.gamma_enq = prop_.gamma_enq;
    searcher_.gamma_term = prop_.gamma_term;
    searcher_.k_prime_factor = prop_.k_prime_factor;
}

// ---------------------------------------------------------------------------
// search (2-argument dispatch)
//
// Two paths depending on whether the multi-tier index has been built:
//
// has_multi_tier_ == true:
//   Delegates to the full ADC search path (search(query, params, ctx)) using
//   default SearchParameters. This is the primary high-recall path used after buildMultiTier().
//
// has_multi_tier_ == false (fallback):
//   BQ encode → BeamSearcher::route() graph navigation →
//   exact L2/cosine rerank from fp16 raw_flat_.
//   Used for index instances that have not been through the multi-tier build.
//   Prefetches raw_flat_ 8 slots ahead to hide memory latency during rerank.
// ---------------------------------------------------------------------------
std::vector<SearchResult> ArcFlareIndex::search(const std::vector<float>& query, int k) const {
    if (has_multi_tier_) {
        // Full multi-tier search path: delegate with default search parameters.
        SearchParameters p;
        p.k = k;
        SearchContextGuard g(*ctx_pool_);
        return search(query, p, *g);
    }

    if (static_cast<int>(query.size()) < prop_.dimension)
        throw std::invalid_argument("ArcFlareIndex::search: query dimension mismatch");
    const int D = prop_.dimension;
    const int words = (D + 63) / 64;

    // Encode query to 2-plane sign representation for beam navigation.
    std::vector<uint64_t> q_bq(static_cast<size_t>(words) * 2);
    bq_.encode(query.data(), q_bq.data());

    graph_->yieldToWriters();
    std::shared_lock<std::shared_mutex> lock(graph_->mutex());

    auto cand_ids = searcher_.route(q_bq.data(), k, *graph_, entry_points_);

    // For cosine/angular metrics, L2-normalize the query for exact dot product rerank.
    // For InnerProduct (MIPS), skip normalization and rank by -dot(q, x).
    const bool is_cosine = isAngularMetric(prop_.metric);
    const bool is_ip = (prop_.metric == ArcFlare::MetricType::InnerProduct);
    std::vector<float> qn;
    if (is_cosine) {
        qn.resize(static_cast<size_t>(D));
        normalize_and_pad_query(query.data(), std::min(D, static_cast<int>(query.size())), D, static_cast<size_t>(D),
                                true, qn.data());
    }

    // Exact rerank: L2² via SIMD fp16→f32 expansion, cosine via 1 - dot, or MIPS via -dot.
    // Both use raw_flat_ (fp16 stored, exact enough for reranking).
    std::vector<SearchResult> results;
    results.reserve(cand_ids.size());
    constexpr int PREFETCH_AHEAD = 4;
    const size_t n_cands = cand_ids.size();
    for (size_t ci = 0; ci < n_cands; ++ci) {
        if (ci + PREFETCH_AHEAD < n_cands) {
            const uint32_t nxt = cand_ids[ci + PREFETCH_AHEAD];
            if (static_cast<size_t>(nxt) * D + D <= raw_flat_.size()) {
                __builtin_prefetch(raw_flat_.data() + static_cast<size_t>(nxt) * D, 0, 1);
            }
        }
        const uint32_t id = cand_ids[ci];
        if (static_cast<size_t>(id) * D + D > raw_flat_.size()) continue;
        const uint16_t* vec = raw_flat_.data() + static_cast<size_t>(id) * D;
        float exact_dist = 0.0f;
        if (is_cosine) {
            exact_dist = 1.0f - ip_f32_fp16(qn.data(), vec, D);
        } else if (is_ip) {
            exact_dist = -ip_f32_fp16(query.data(), vec, D);
        } else {
            exact_dist = std::sqrt(l2_sq_f32_fp16(query.data(), vec, D));
        }
        float bq_dist = signDist(q_bq.data(), graph_->getNodeSign(id), words, D);
        results.push_back({id, exact_dist, bq_dist});
    }

    std::sort(results.begin(), results.end(),
              [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; });
    if (static_cast<int>(results.size()) > k) results.resize(static_cast<size_t>(k));
    // Translate permuted internal ids back to external ids (same as the multi-tier path).
    for (auto& r : results)
        if (r.id < id_to_external_.size()) r.id = id_to_external_[r.id];
    return results;
}

int ArcFlareIndex::resolveSearchThreads(int n_threads) const noexcept {
    if (n_threads > 0) return n_threads;
    if (prop_.n_search_threads > 0) return prop_.n_search_threads;
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// ---------------------------------------------------------------------------
// reorderForLocality
//
// Re-numbers all node IDs to improve sequential memory access during beam search.
// Requires a tombstone-free graph (call rebuild() first).
//
// Two reordering strategies:
//
// BFS (default):
//   Traverse from entry_points in breadth-first order.  Nodes visited together
//   during typical queries receive adjacent IDs, improving cache hit rates when
//   iterating neighbour lists.
//
// GORDER (window-based greedy):
//   Maintains a sliding window of W=5 recently placed nodes.  At each step,
//   selects the unplaced candidate with the highest number of shared neighbours
//   with the current window.  Greedily maximises neighbor co-locality within
//   the window, improving cache reuse for the typical beam traversal pattern
//   without the high cost of SGD-based methods.
//
// After computing the permutation (o2n), all data stores are reordered to match:
//   - SoAGraph (sign bits, CSR edges) via graph_->applyPermutation
//   - raw_flat_ and every per-node store in AF_INDEX_PER_NODE_STORES
//     (sq4u_rec_, id_to_external_, ...)
//   - entry_points_
// ---------------------------------------------------------------------------
std::vector<SearchResult> ArcFlareIndex::search(const std::vector<float>& query, const SearchParameters& params,
                                                SearchContext& ctx) const {
    return searchImpl(query, params, ctx, true);
}

std::vector<SearchResult> ArcFlareIndex::searchImpl(const std::vector<float>& query, const SearchParameters& params,
                                                    SearchContext& ctx, bool acquire_graph_lock) const {
    searchImplFlat(query.data(), static_cast<int>(query.size()), params, ctx, acquire_graph_lock, nullptr, nullptr);
    return std::vector<SearchResult>(ctx.final_results);
}

void ArcFlareIndex::searchFlat(const float* query, int dim, const SearchParameters& params, SearchContext& ctx,
                               uint32_t* out_ids, float* out_dists) const {
    searchImplFlat(query, dim, params, ctx, true, out_ids, out_dists);
}

void ArcFlareIndex::warmupSearchCaches(const SearchParameters& params) const {
    std::shared_lock<std::shared_mutex> lock;
    if (graph_) {
        graph_->yieldToWriters();
        lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
    }
    if (!has_multi_tier_) return;
    if (!is_angular_ && !is_inner_product_ && hasRawStore()) {
        ensureRawU8();
    }
    const bool sq4u_requested =
        (params.beam_mode == BeamMode::SQ4U || (params.beam_mode == BeamMode::Auto && params.sq4u));
    if (sq4u_requested && hasSQ4U()) {
        ensureSq4uNbrBlocks();
        ensureUpperSq4uCodes();
        if (has_sq4u_proj_) ensureSq4uProjI8();
    }
    if (params.perdim_sq8 && is_angular_ && !is_inner_product_ && !raw_flat_.empty()) {
        ensureRawPerDimU8();
        ensureUpperPdsq8Codes();
    }
}

void ArcFlareIndex::searchImplFlat(const float* query, int qdim, const SearchParameters& params, SearchContext& ctx,
                                   bool acquire_graph_lock, uint32_t* flat_ids, float* flat_dists,
                                   const float* preproj_sq4u, const PreQuantU8* pre_qu8) const {
    int k = params.k;
    int rerank_factor = params.rerank_factor;
    ctx.stats = {};
    ctx.final_results.clear();

    std::shared_lock<std::shared_mutex> lock;
    if (graph_ && graph_->hasPagedAdj()) {
        searchPagedImpl(query, qdim, params, ctx, flat_ids, flat_dists);
        return;
    }
    if (params.beam_mode == BeamMode::RaBitQ && hasRaBitQFS()) [[unlikely]] {
        searchRaBitQImpl(query, qdim, params, ctx, acquire_graph_lock, flat_ids, flat_dists);
        return;
    }
    if (acquire_graph_lock && graph_) {
        graph_->yieldToWriters();
        lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
    }

    if (!has_multi_tier_) {
        if (qdim < prop_.dimension) throw std::invalid_argument("search: query dimension mismatch");
        if (k <= 0 || !graph_ || graph_->size() == 0 || raw_flat_.empty()) {
            write_flat_topk(ctx.final_results, k, flat_ids, flat_dists);
            return;
        }
        const size_t N = graph_->size();
        std::vector<SearchResult> exact;
        exact.reserve(N);
        for (size_t i = 0; i < N; ++i) {
            if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
            const float d = evalExactStoreDist(query, static_cast<uint32_t>(i));
            const uint32_t ext_id = (!id_to_external_.empty() && i < id_to_external_.size()) ? id_to_external_[i]
                                                                                             : static_cast<uint32_t>(i);
            exact.push_back({ext_id, d, d});
        }
        const size_t got = std::min(static_cast<size_t>(k), exact.size());
        std::partial_sort(exact.begin(), exact.begin() + static_cast<ptrdiff_t>(got), exact.end(),
                          [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; });
        exact.resize(got);
        ctx.final_results = std::move(exact);
        write_flat_topk(ctx.final_results, k, flat_ids, flat_dists);
        return;
    }
    if (qdim < prop_.dimension) throw std::invalid_argument("search: query dimension mismatch");
    if (k <= 0) return;

    const bool sq4u_requested =
        (params.beam_mode == BeamMode::SQ4U || (params.beam_mode == BeamMode::Auto && params.sq4u));
    const bool want_sq4u = sq4u_requested && hasSQ4U();

    if (!raw_flat_.empty() && params.perdim_sq8 && !want_sq4u && params.hnsw_seed && hasHnswUpper() && is_angular_ &&
        !is_inner_product_ && !graph_->hasTombstones() && !graph_->hasAnyOverflow() &&
        (params.beam_mode == BeamMode::FP16 || params.beam_mode == BeamMode::Auto) && params.rerank_factor >= 0 &&
        params.max_visits <= 0) {
        ensureRawPerDimU8();
        ensureUpperPdsq8Codes();
        const size_t N_cur = graph_->size();
        if (raw_pdsq8_dmain_ > 0 && (raw_pdsq8_dmain_ % 64 == 0) &&
            raw_pdsq8_codes_.size() >= N_cur * static_cast<size_t>(raw_pdsq8_dmain_) &&
            runPdsq8DirectOne(query, qdim, params, ctx, flat_ids, flat_dists)) {
            return;
        }
    }

    const bool sq4u_stride_ok =
        (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128 ||
         (sq4u_stride_ > 128 && sq4u_stride_ <= 1024 && (sq4u_stride_ % 64 == 0)) ||
         ((sq4u_stride_ == 96 || (sq4u_stride_ > 128 && sq4u_stride_ <= 1024 && (sq4u_stride_ % 32 == 0))) &&
          !sq42u::read_meta(sq4u_lo_, sq4u_dim_, sq4u_step_, sq4u_stride_).is_uniform4b()));
    if (want_sq4u && params.hnsw_seed && hasHnswUpper() && !is_inner_product_ && !ctx.sq4u_trace &&
        !graph_->hasTombstones() && !graph_->hasAnyOverflow() && !upper_has_tombstones_ && rerank_factor >= 0 &&
        params.max_visits <= 0 && hasRawStore() && sq4u_stride_ok) {
        if (runSq4uDirectOne1T(query, qdim, params, ctx, flat_ids, flat_dists, preproj_sq4u, pre_qu8)) {
            return;
        }
    }

    searchImplFlatSlow(query, qdim, params, ctx, want_sq4u, flat_ids, flat_dists, preproj_sq4u, pre_qu8);
}

__attribute__((noinline)) void ArcFlareIndex::searchImplFlatSlow(const float* query, int qdim,
                                                                 const SearchParameters& params, SearchContext& ctx,
                                                                 bool want_sq4u, uint32_t* flat_ids, float* flat_dists,
                                                                 const float* preproj_sq4u,
                                                                 const PreQuantU8* pre_qu8) const {
    int k = params.k;
    int rerank_factor = params.rerank_factor;
    int max_visits = params.max_visits;

    // Per-query state reset for context reuse across queries and indexes.
    ctx.lp.size_ = ctx.lp.cur_ = 0;

    int k_beam = (rerank_factor > 1) ? safe_cap_mul(k, rerank_factor) : k;
    const int k_out = k;

    const int D = (d_eff_ > 0) ? d_eff_ : prop_.dimension;
    const int Draw = prop_.dimension; // raw_flat_ stride: always original dim, not d_eff_
    const int D_orig = qdim;

    const size_t raw_n = rawNodeCount();
    const bool can_fp16 = (raw_n > 0);
    bool use_fp16_beam =
        can_fp16 && !want_sq4u && (params.beam_mode == BeamMode::FP16 || params.beam_mode == BeamMode::Auto);
    const bool hnsw_seed_active =
        params.hnsw_seed && hasHnswUpper() && !is_inner_product_ &&
        (want_sq4u || (can_fp16 && (params.beam_mode == BeamMode::FP16 ||
                                    (params.beam_mode == BeamMode::Auto && params.perdim_sq8))));
    const bool pf2hop_active = params.pf2hop && hnsw_seed_active;
    uint64_t n_pf2hop = 0;
    uint64_t n_sq4u = 0, n_sq4u_beam = 0, n_sq4u_tomb = 0;
    const bool skip_fp16_srht = hnsw_seed_active && use_fp16_beam;
    const bool may_skip_qrot_sq4u = want_sq4u && hnsw_seed_active && has_sq4u_proj_ && (d_eff_ >= 128);

    // --- Phase 1: Query setup ---
    const size_t qpad_dim = static_cast<size_t>(D);
    const float* q_ptr = prepare_query_norm_pad(query, D_orig, D, qpad_dim, is_angular_, ctx);
    bool q_u8_ok = false;
    int32_t q_u8_nsq = 0;
    int32_t q_u8_sum128 = 0;
    int q_u8_dpad_eff = 0;

    auto eval_fp16_1x = [&](const float* qp, const uint16_t* vp, int d) __attribute__((always_inline)) -> float {
        return eval_fp16_metric(qp, vp, d, is_angular_, is_inner_product_);
    };
    auto eval_fp16_4x = [&](const float* qp, const uint16_t* v0, const uint16_t* v1, const uint16_t* v2,
                            const uint16_t* v3, int d, float* out) __attribute__((always_inline)) {
        eval_fp16_metric_4x(qp, v0, v1, v2, v3, d, is_angular_, is_inner_product_, out);
    };
    auto eval_fp16_8x = [&](const float* qp, const uint16_t* v0, const uint16_t* v1, const uint16_t* v2,
                            const uint16_t* v3, const uint16_t* v4, const uint16_t* v5, const uint16_t* v6,
                            const uint16_t* v7, int d, float* out) __attribute__((always_inline)) {
        eval_fp16_metric_8x(qp, v0, v1, v2, v3, v4, v5, v6, v7, d, is_angular_, is_inner_product_, out);
    };
    const uint8_t* q_u8_ptr = nullptr;
    auto eval_raw_1x = [&](uint32_t id) __attribute__((always_inline)) -> float {
        if (q_u8_ok) {
            const int8_t* p = raw_s8_.data() + static_cast<size_t>(id) * raw_u8_dpad_;
            return (q_u8_dpad_eff >= 256)
                       ? l2_sq_u8_s8<true>(q_u8_ptr, q_u8_nsq, q_u8_sum128, p, raw_u8_nsq_[id], q_u8_dpad_eff)
                       : l2_sq_u8_s8<false>(q_u8_ptr, q_u8_nsq, q_u8_sum128, p, raw_u8_nsq_[id], q_u8_dpad_eff);
        }
        if (raw_flat_.empty() && has_raw_u8_) return evalRawS8Float(id, q_ptr);
        return eval_fp16_1x(q_ptr, raw_flat_.data() + static_cast<size_t>(id) * Draw, Draw);
    };
    bool q_all_le127 = false;
    auto eval_raw_4x = [&](const uint32_t ids[4], float out[4]) __attribute__((always_inline)) {
        if (q_u8_ok) {
            const int32_t nsq4[4] = {raw_u8_nsq_[ids[0]], raw_u8_nsq_[ids[1]], raw_u8_nsq_[ids[2]],
                                     raw_u8_nsq_[ids[3]]};
            const int8_t* p0 = raw_s8_.data() + static_cast<size_t>(ids[0]) * raw_u8_dpad_;
            const int8_t* p1 = raw_s8_.data() + static_cast<size_t>(ids[1]) * raw_u8_dpad_;
            const int8_t* p2 = raw_s8_.data() + static_cast<size_t>(ids[2]) * raw_u8_dpad_;
            const int8_t* p3 = raw_s8_.data() + static_cast<size_t>(ids[3]) * raw_u8_dpad_;
            if (q_u8_dpad_eff >= 256)
                l2_sq_u8_s8_4x<true>(q_u8_ptr, q_u8_nsq, q_u8_sum128, p0, p1, p2, p3, nsq4, q_u8_dpad_eff, out, true,
                                     q_all_le127);
            else
                l2_sq_u8_s8_4x<false>(q_u8_ptr, q_u8_nsq, q_u8_sum128, p0, p1, p2, p3, nsq4, q_u8_dpad_eff, out, true,
                                      q_all_le127);
            return;
        }
        if (raw_flat_.empty() && has_raw_u8_) {
            for (int b = 0; b < 4; ++b) out[b] = evalRawS8Float(ids[b], q_ptr);
            return;
        }
        eval_fp16_4x(q_ptr, raw_flat_.data() + static_cast<size_t>(ids[0]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[1]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[2]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[3]) * Draw, Draw, out);
    };
    auto eval_raw_8x = [&](const uint32_t ids[8], float out[8]) __attribute__((always_inline)) {
        if (q_u8_ok) {
            const int8_t* ptrs[8] = {raw_s8_.data() + static_cast<size_t>(ids[0]) * raw_u8_dpad_,
                                     raw_s8_.data() + static_cast<size_t>(ids[1]) * raw_u8_dpad_,
                                     raw_s8_.data() + static_cast<size_t>(ids[2]) * raw_u8_dpad_,
                                     raw_s8_.data() + static_cast<size_t>(ids[3]) * raw_u8_dpad_,
                                     raw_s8_.data() + static_cast<size_t>(ids[4]) * raw_u8_dpad_,
                                     raw_s8_.data() + static_cast<size_t>(ids[5]) * raw_u8_dpad_,
                                     raw_s8_.data() + static_cast<size_t>(ids[6]) * raw_u8_dpad_,
                                     raw_s8_.data() + static_cast<size_t>(ids[7]) * raw_u8_dpad_};
            const int32_t nsq8[8] = {raw_u8_nsq_[ids[0]], raw_u8_nsq_[ids[1]], raw_u8_nsq_[ids[2]],
                                     raw_u8_nsq_[ids[3]], raw_u8_nsq_[ids[4]], raw_u8_nsq_[ids[5]],
                                     raw_u8_nsq_[ids[6]], raw_u8_nsq_[ids[7]]};
            if (q_u8_dpad_eff >= 256)
                l2_sq_u8_s8_8x<true>(q_u8_ptr, q_u8_nsq, q_u8_sum128, ptrs, nsq8, q_u8_dpad_eff, out, true,
                                     q_all_le127);
            else
                l2_sq_u8_s8_8x<false>(q_u8_ptr, q_u8_nsq, q_u8_sum128, ptrs, nsq8, q_u8_dpad_eff, out, true,
                                      q_all_le127);
            return;
        }
        if (raw_flat_.empty() && has_raw_u8_) {
            for (int b = 0; b < 8; ++b) out[b] = evalRawS8Float(ids[b], q_ptr);
            return;
        }
        eval_fp16_8x(q_ptr, raw_flat_.data() + static_cast<size_t>(ids[0]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[1]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[2]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[3]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[4]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[5]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[6]) * Draw,
                     raw_flat_.data() + static_cast<size_t>(ids[7]) * Draw, Draw, out);
    };
    // Apply SRHT: diag × WHT × (1/√D) rotation into PQ space (skipped when hnsw_seed + fp16 or PCA-projected SQ4U).
    bool did_qrot = false;
    if (!skip_fp16_srht && !may_skip_qrot_sq4u) {
        ctx.q_rot.resize(static_cast<size_t>(D));
        srht_->apply(q_ptr, ctx.q_rot.data());
        did_qrot = true;
    }

    const size_t N = graph_->size();

    if (pre_qu8 != nullptr && pre_qu8->ptr != nullptr) {
        q_u8_ptr = pre_qu8->ptr;
        q_u8_ok = true;
        q_u8_nsq = pre_qu8->nsq;
        q_u8_sum128 = pre_qu8->sum128;
        q_u8_dpad_eff = pre_qu8->dpad_eff;
    } else if (!is_angular_ && !is_inner_product_ && hasRawStore()) {
        ensureRawU8();
        if (has_raw_u8_ && raw_u8_dpad_ >= Draw && raw_u8_nsq_.size() >= N &&
            raw_s8_.size() >= N * static_cast<size_t>(raw_u8_dpad_)) {
            ctx.q_u8.resize(static_cast<size_t>(raw_u8_dpad_));
            const uint32_t* perm_ptr =
                (raw_u8_perm_.size() == static_cast<size_t>(Draw)) ? raw_u8_perm_.data() : nullptr;
            q_u8_ok = try_quantize_query_u8_exact_perm(q_ptr, Draw, raw_u8_dpad_, perm_ptr, ctx.q_u8.data(), &q_u8_nsq,
                                                       &q_u8_sum128, &q_u8_dpad_eff);
            q_u8_ptr = ctx.q_u8.data();
        }
    }
    if (q_u8_ok) q_all_le127 = u8_all_le127(q_u8_ptr, q_u8_dpad_eff);

    // sq4u_active is read under the shared lock: buildSQ4U()/clear take the unique lock.
    const bool sq4u_active = want_sq4u && hnsw_seed_active;
#if defined(__AVX512BW__) || defined(__AVX2__)
    const bool sq4u_int_score = sq4u_active && !ctx.sq4u_trace && rerank_factor >= 0 && hasRawStore() &&
                                (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128);
#else
    const bool sq4u_int_score = false;
#endif
    use_fp16_beam = can_fp16 && !sq4u_active;
    if (params.hnsw_seed && !hnsw_seed_active) {
        static std::atomic<bool> hnsw_warned{false};
        if (!hnsw_warned.exchange(true))
            std::fprintf(stderr, "[arcflare] hnsw_seed requested but not applicable (%s); using entry-point seeding\n",
                         !hasHnswUpper() ? "index has no mt_hnsw_upper.bin section" : "needs beam_mode=fp16/sq4u");
    }
    const bool sq4u_proj_active = sq4u_active && has_sq4u_proj_ && sq4u_dim_ > 0 &&
                                  sq4u_proj_mat_.size() == static_cast<size_t>(sq4u_dim_) * Draw;
    if (!did_qrot && !sq4u_proj_active && !(hnsw_seed_active && use_fp16_beam)) {
        ctx.q_rot.resize(static_cast<size_t>(D));
        srht_->apply(q_ptr, ctx.q_rot.data());
        did_qrot = true;
    }
    if ((params.sq4u || params.beam_mode == BeamMode::SQ4U) && !sq4u_active) {
        static std::atomic<bool> sq4u_warned{false};
        if (!sq4u_warned.exchange(true))
            std::fprintf(stderr, "[arcflare] sq4u requested but not applicable (%s)\n",
                         !hnsw_seed_active ? "needs an active hnsw_seed"
                                           : "index has no SQ4U store (buildSQ4U / mt_sq4u.bin)");
    }

    if (sq4u_active) {
        ensureSq4uNbrBlocks();
        ensureUpperSq4uCodes();
    }

    // Per-dim zero-metadata SQ8 beam for angular FP16 indices (e.g. lastfm-64-dot).
    bool pdsq8_active = false;
    int pd_dmain = 0;
    float pdsq8_bias = 0.0f;
    float pdsq8_scale = 0.0f;
    alignas(64) int8_t q_pd_i8[256] = {};
    if (params.perdim_sq8 && use_fp16_beam && hnsw_seed_active && is_angular_ && !is_inner_product_ &&
        !raw_flat_.empty() && !graph_->hasTombstones() && !graph_->hasAnyOverflow()) {
        ensureRawPerDimU8();
        ensureUpperPdsq8Codes();
        pd_dmain = raw_pdsq8_dmain_;
        const bool pd_tail_ok = (pd_dmain >= Draw) || (Draw == pd_dmain + 1 && q_ptr[Draw - 1] == 0.0f);
        if (pd_dmain > 0 && (pd_dmain % 64 == 0) && pd_dmain <= 256 && pd_tail_ok &&
            raw_pdsq8_codes_.size() >= N * static_cast<size_t>(pd_dmain)) {
            const int d_act = std::min(Draw, pd_dmain);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
            constexpr int kPdQMax = 127;
#else
            constexpr int kPdQMax = 63;
#endif
            if (prepare_pdsq8_query(q_ptr, d_act, raw_pdsq8_lo_.data(), raw_pdsq8_step_.data(), kPdQMax, q_pd_i8,
                                    pdsq8_bias, pdsq8_scale)) {
                pdsq8_active = true;
            }
        }
    }

    auto eval_pdsq8_1x = [&](const uint8_t* p) __attribute__((always_inline)) -> float {
        return pdsq8_bias - pdsq8_scale * static_cast<float>(pdsq8_dot_1x(p, q_pd_i8, pd_dmain));
    };
    BeamPool& lp = ctx.lp;
    ctx.results.clear();
    const size_t reserve_res = static_cast<size_t>(std::max(0, safe_cap_mul(k_beam, 30)));
    if (ctx.results.capacity() < reserve_res) ctx.results.reserve(reserve_res);
    auto& results = ctx.results;

    size_t n_visits = 0;

    const int ef_env = params.ef;
    const int ef_req = (ef_env > 0) ? ef_env
                                    : (max_visits > 0 ? std::max(safe_cap_mul(k_beam, 4), max_visits)
                                                      : std::max(safe_cap_mul(k_beam, 16), 128));
    int lp_ef = std::max(k_out, ef_req);
    const bool ef_lt_k = (ef_env > 0 && ef_env < k_out);
    const int max_expansions = ef_lt_k ? ef_env : std::numeric_limits<int>::max();

    // --- Phase 4: Visited set initialisation ---
    const size_t vis_words = (static_cast<size_t>(N) + 63) / 64;
    const bool sq4u_coloc_est = sq4u_active && !graph_->hasTombstones() && !graph_->hasAnyOverflow() &&
                                (sq4u_stride_ <= 512) && !sq4u_nbr_blocks_.empty();
    const bool ef_ht_ok = (ef_env > 0 && ef_env <= 64);
    bool use_vis_ht = hnsw_seed_active && !ctx.sq4u_trace && !graph_->hasAnyOverflow() &&
                      (pdsq8_active || sq4u_active) &&
                      ((sq4u_coloc_est && vis_words >= 4096ULL && (lp_ef <= 64 || ef_ht_ok)) ||
                       (!sq4u_coloc_est && vis_words >= 8192ULL && (lp_ef <= 24 || ef_ht_ok)));
    const size_t vis_ht_cap = sq4u_coloc_est ? 1024 : 2048;
    reset_visited_for_query(ctx, use_vis_ht, vis_ht_cap, vis_words, N);
    auto ensure_vis_room = [&](size_t extra) __attribute__((always_inline)) {
        if (use_vis_ht && !ctx.vis_ht.can_fit(extra)) [[unlikely]] {
            ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
            use_vis_ht = false;
        }
    };
    auto is_visited = [&](uint32_t id) -> bool {
        if (use_vis_ht) return ctx.vis_ht.contains(id);
        return (ctx.vis[id >> 6] >> (id & 63)) & 1ULL;
    };
    auto check_and_mark_visited = [&](uint32_t id) __attribute__((always_inline)) -> bool {
        if (use_vis_ht) return ctx.vis_ht.check_and_mark(id);
        const uint64_t w = id >> 6;
        const uint64_t bit = 1ULL << (id & 63);
        uint64_t& word = ctx.vis[w];
        if (word & bit) return true;
        word |= bit;
        ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
        return false;
    };
    auto mark_visited = [&](uint32_t id) {
        if (use_vis_ht) {
            ensure_vis_room(1);
            if (use_vis_ht) {
                ctx.vis_ht.check_and_mark(id);
                return;
            }
        }
        mark_vis_dirty(id, ctx.vis, ctx.vis_dirty);
    };
    if (is_angular_ && !hnsw_seed_active && lp_ef < (int)prop_.max_edges) lp_ef = (int)prop_.max_edges;
    lp.reset(lp_ef);

    // SQ4U query: half-step integer query in [even|odd]-per-chunk order, plus sum qq^2.
    int32_t q_sq4u_qq2 = 0;
    if (sq4u_active) {
        const int udim = sq4u_proj_active ? sq4u_dim_ : D;
        const float* q_u = ctx.q_rot.data();
        if (sq4u_proj_active) {
            if (preproj_sq4u != nullptr) {
                q_u = preproj_sq4u;
            } else {
                ctx.q_sq4u_proj.resize(static_cast<size_t>(udim));
                sq4uProjectQuery(q_ptr, ctx.q_sq4u_proj.data(), q_u8_ok ? q_u8_ptr : nullptr,
                                 q_u8_ok ? q_u8_dpad_eff : -1);
                q_u = ctx.q_sq4u_proj.data();
            }
        }
        ctx.q_sq4u.resize(static_cast<size_t>(2) * sq4u_stride_);
        sq4u::prepare_query(q_u, udim, sq4u_lo_.data(), sq4u_step_, sq4u_stride_, nullptr, ctx.q_sq4u.data(),
                            &q_sq4u_qq2);
    }

    // --- Phase 7: Seeding ---
    assert(!hnsw_seed_active || use_fp16_beam || sq4u_active);
    if (hnsw_seed_active) {
        auto alive = [&](uint32_t id) { return id < N && !graph_->isTombstone(id); };
        auto fp16_d1 = [&](uint32_t id) -> float {
            if (static_cast<size_t>(id) < raw_n) return eval_raw_1x(id);
            return std::numeric_limits<float>::infinity();
        };
        auto seed_d1 = [&](uint32_t id) -> float {
            if (pdsq8_active) {
                return (id < N) ? eval_pdsq8_1x(raw_pdsq8_codes_.data() +
                                                static_cast<size_t>(id) * static_cast<size_t>(pd_dmain))
                                : std::numeric_limits<float>::infinity();
            }
            if (use_fp16_beam) return fp16_d1(id);
            ++n_sq4u;
            return sq4uDist1(id, ctx.q_sq4u.data(), q_sq4u_qq2);
        };
        HnswUpper::DescendResult r;
        if (pdsq8_active) {
            r = pdsq8_descend_upper<false>(hnsw_upper_, entry_points_, raw_pdsq8_codes_, upper_pdsq8_codes_, N,
                                           pd_dmain, q_pd_i8, pdsq8_bias, pdsq8_scale);
        } else if (use_fp16_beam) {
            const int fp16_cl = std::min(4, q_u8_ok ? ((q_u8_dpad_eff + 63) / 64) : ((Draw * 2 + 63) / 64));
            auto pf_fp16 = [&](uint32_t id) {
                if (q_u8_ok) {
                    if (id < N) {
                        const int8_t* p = raw_s8_.data() + static_cast<size_t>(id) * raw_u8_dpad_;
                        for (int cl = 0; cl < fp16_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                    }
                    return;
                }
                if ((size_t)id * Draw + Draw <= raw_flat_.size()) {
                    const uint16_t* p = raw_flat_.data() + (size_t)id * Draw;
                    for (int cl = 0; cl < fp16_cl; ++cl) __builtin_prefetch(p + 32 * cl, 0, 1);
                }
            };
            auto fp16_dN = [&](const uint32_t* ids, int cnt, float* out) {
                int k = 0;
                for (; k + 4 <= cnt; k += 4) eval_raw_4x(ids + k, out + k);
                for (; k < cnt; ++k) out[k] = fp16_d1(ids[k]);
            };
            if (!upper_has_tombstones_ && hnsw_upper_.hasDense()) {
                const auto& u2g = hnsw_upper_.dense().uid_to_gid;
                auto pf_uid = [&](uint32_t uid) { pf_fp16(u2g[uid]); };
                auto d1_uid = [&](uint32_t uid) -> float { return fp16_d1(u2g[uid]); };
                auto dN_uid = [&](const uint32_t* uids, int cnt, float* out) {
                    uint32_t gids[64];
                    for (int i = 0; i < cnt; ++i) gids[i] = u2g[uids[i]];
                    fp16_dN(gids, cnt, out);
                };
                r = hnsw_upper_.descendDenseBatch(d1_uid, dN_uid, pf_uid);
            } else {
                r = hnsw_upper_.descendBatch(fp16_d1, fp16_dN, pf_fp16, alive);
            }
        } else if (sq4u_active) {
            const int sq4u_cl = std::min(4, (sq4u_stride_ + 63) / 64);
            if (!upper_has_tombstones_ && hnsw_upper_.hasDense() &&
                upper_sq4u_codes_.size() >= hnsw_upper_.dense().uid_to_gid.size() * static_cast<size_t>(sq4u_stride_)) {
                const uint8_t* up_base = upper_sq4u_codes_.data();
                auto pf_sq4u = [&](uint32_t uid) {
                    const uint8_t* p = up_base + static_cast<size_t>(uid) * static_cast<size_t>(sq4u_stride_);
                    for (int cl = 0; cl < sq4u_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                };
#if defined(__AVX512BW__) || defined(__AVX2__)
                if (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128) {
                    auto run_up_i32 = [&]<int STRIDE>(std::integral_constant<int, STRIDE>) {
                        const float sq4u_h2_up = (sq4u_step_ * 0.5f) * (sq4u_step_ * 0.5f);
                        const double sq4u_inv_4h2_up = 0.25 / static_cast<double>(sq4u_h2_up);
                        const Sq4uEvalCtx<STRIDE> ec_up(ctx.q_sq4u.data(), q_sq4u_qq2, sq4u_step_, sq4u_h2_up,
                                                        sq4u_inv_4h2_up);
                        const HnswUpper::DescendResultI32 ri =
                            sq4u_descend_dense_i32<STRIDE>(hnsw_upper_, up_base, ec_up);
                        r.id = ri.id;
                        r.evals = ri.evals;
                        r.dist = (ri.id != HnswUpper::kNone)
                                     ? (sq4u_int_score ? static_cast<float>(ri.score) : ec_up.i32_to_dist1(ri.score))
                                     : 0.0f;
                    };
                    if (sq4u_stride_ == 16)
                        run_up_i32(std::integral_constant<int, 16>{});
                    else if (sq4u_stride_ == 32)
                        run_up_i32(std::integral_constant<int, 32>{});
                    else if (sq4u_stride_ == 64)
                        run_up_i32(std::integral_constant<int, 64>{});
                    else
                        run_up_i32(std::integral_constant<int, 128>{});
                } else
#endif
                {
                    auto sq4u_d1 = [&](uint32_t uid) {
                        return sq4u_int_score
                                   ? static_cast<float>(sq4u::S_kernel(up_base + static_cast<size_t>(uid) *
                                                                                     static_cast<size_t>(sq4u_stride_),
                                                                       ctx.q_sq4u.data(), sq4u_stride_))
                                   : sq4uDist1Base(up_base, uid, ctx.q_sq4u.data(), q_sq4u_qq2);
                    };
                    auto sq4u_dN = [&](const uint32_t* uids, int cnt, float* out) {
                        if (sq4u_int_score) {
                            for (int k = 0; k < cnt; ++k) out[k] = sq4u_d1(uids[k]);
                        } else {
                            sq4uDistNBase(up_base, uids, cnt, ctx.q_sq4u.data(), q_sq4u_qq2, out);
                        }
                    };
                    r = hnsw_upper_.descendDenseBatch(sq4u_d1, sq4u_dN, pf_sq4u);
                }
            } else {
                auto pf_sq4u = [&](uint32_t id) {
                    if (id < N) {
                        const uint8_t* p = sq4uAt(id);
                        for (int cl = 0; cl < sq4u_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                    }
                };
                auto sq4u_d1 = [&](uint32_t id) {
                    return sq4u_int_score
                               ? static_cast<float>(sq4u::S_kernel(sq4uAt(id), ctx.q_sq4u.data(), sq4u_stride_))
                               : sq4uDist1(id, ctx.q_sq4u.data(), q_sq4u_qq2);
                };
                auto sq4u_dN = [&](const uint32_t* ids, int cnt, float* out) {
                    if (sq4u_int_score) {
                        for (int k = 0; k < cnt; ++k) out[k] = sq4u_d1(ids[k]);
                    } else {
                        sq4uDistN(ids, cnt, ctx.q_sq4u.data(), q_sq4u_qq2, out);
                    }
                };
                r = hnsw_upper_.descendBatch(sq4u_d1, sq4u_dN, pf_sq4u, alive);
            }
        }
        ctx.stats.hnsw_seed_evals = r.evals;
        if (sq4u_active) n_sq4u += r.evals;
        if (r.id == HnswUpper::kNone) { // every upper node is tombstoned: best live global entry point
            auto seed_d1_eff = [&](uint32_t id) -> float {
                if (sq4u_int_score)
                    return static_cast<float>(sq4u::S_kernel(sq4uAt(id), ctx.q_sq4u.data(), sq4u_stride_));
                return seed_d1(id);
            };
            float bd = std::numeric_limits<float>::infinity();
            for (uint32_t ep : entry_points_) {
                if (!alive(ep)) continue;
                const float d = seed_d1_eff(ep);
                if (d < bd) {
                    bd = d;
                    r.id = ep;
                    r.dist = d;
                }
            }
            for (uint32_t id = 0; r.id == HnswUpper::kNone && id < N; ++id)
                if (alive(id)) {
                    r.id = id;
                    r.dist = seed_d1_eff(id);
                }
        }
        ctx.stats.hnsw_seed_id = r.id;
        ctx.stats.hnsw_seed_dist =
            (sq4u_int_score && r.id != HnswUpper::kNone) ? sq4uDist1(r.id, ctx.q_sq4u.data(), q_sq4u_qq2) : r.dist;
        if (r.id != HnswUpper::kNone) {
            mark_visited(r.id);
            lp.insert(r.id, r.dist);
        }
        goto seeds_done;
    }
    {
        auto seed_d1_fb = [&](uint32_t id) -> float {
            if (use_fp16_beam && static_cast<size_t>(id) < raw_n) return eval_raw_1x(id);
            if (sq4u_active) {
                ++n_sq4u;
                return sq4uDist1(id, ctx.q_sq4u.data(), q_sq4u_qq2);
            }
            return 0.0f;
        };
        bool seeded = false;
        auto try_seed = [&](uint32_t id) {
            if (id >= N || graph_->isTombstone(id) || is_visited(id)) return;
            mark_visited(id);
            const float d = seed_d1_fb(id);
            if (lp.insert(id, d)) {
                graph_->prefetchOffset(id);
                seeded = true;
            }
        };
        if (N <= static_cast<size_t>(std::max(lp_ef, 64))) {
            for (size_t id = 0; id < N; ++id) try_seed(static_cast<uint32_t>(id));
        } else {
            for (uint32_t ep : entry_points_) try_seed(ep);
            if (graph_->hasTombstones()) {
                const size_t extra = static_cast<size_t>(std::min(std::max(lp_ef, 1), 32));
                const size_t step = std::max<size_t>(1, N / extra);
                size_t added = 0;
                for (size_t base = 0; base < N && added < extra; base += step) {
                    const size_t limit = std::min(N, base + step);
                    for (size_t id = base; id < limit; ++id) {
                        const uint32_t uid = static_cast<uint32_t>(id);
                        if (!graph_->isTombstone(uid)) {
                            try_seed(uid);
                            ++added;
                            break;
                        }
                    }
                }
            }
        }
        if (!seeded) {
            for (size_t id = 0; id < N; ++id) {
                const uint32_t uid = static_cast<uint32_t>(id);
                if (graph_->isTombstone(uid)) continue;
                try_seed(uid);
                if (seeded) break;
            }
        }
    }

seeds_done:
    auto exact_fp16 = [&](uint32_t id) -> float {
        if (static_cast<size_t>(id) >= raw_n) return std::numeric_limits<float>::max();
        return eval_raw_1x(id);
    };

    // --- Phase 8: Beam loop ---
    {
        const bool has_tomb = graph_->hasTombstones();
        const bool sq4u_coloc_active =
            sq4u_active && !has_tomb && !graph_->hasAnyOverflow() && !sq4u_nbr_blocks_.empty() &&
            sq4u_nbr_blocks_.size() == graph_->edgeCount() * static_cast<size_t>(sq4u_stride_);
        const float term_eps = params.term_eps;
        const float term_coeff = 1.0f + term_eps;
        float d_k_prev = std::numeric_limits<float>::max();
        int no_improve_cnt = 0;
        const int NO_IMPROVE_LIMIT = std::max(1, std::min(lp.ef_, ef_req) * 2 / 3);
        const bool skip_rerank = (params.rerank_n < 0);
#if defined(__AVX512BW__) || defined(__AVX2__)
        const bool sq4u_fast_eligible =
            sq4u_active && !ctx.sq4u_trace &&
            (sq4u_coloc_active || sq4u_rec_.size() >= static_cast<size_t>(N) * static_cast<size_t>(sq4u_stride_)) &&
            (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128);
#else
        const bool sq4u_fast_eligible = false;
#endif
        const bool direct_pool_sq4u =
            sq4u_fast_eligible &&
            (skip_rerank || (params.rerank_n > 0 && params.rerank_n <= lp.ef_ && rerank_factor >= 0 && hasRawStore()));
        const bool fp16_fast_eligible = use_fp16_beam && !pdsq8_active && term_eps < 0.0f && !has_tomb &&
                                        !graph_->hasAnyOverflow() && !raw_flat_.empty() && !q_u8_ok &&
                                        static_cast<size_t>(N) * static_cast<size_t>(Draw) <= raw_flat_.size();
        if (sq4u_fast_eligible) {
#if defined(__AVX512BW__) || defined(__AVX2__)
            auto run_sq4u_fast = [&]<int STRIDE, bool COLOC, bool HAS_DYN, bool INT_SCORE>(
                                     std::integral_constant<int, STRIDE>, std::bool_constant<COLOC>,
                                     std::bool_constant<HAS_DYN>,
                                     std::bool_constant<INT_SCORE>) __attribute__((noinline)) {
                const int8_t* uq = ctx.q_sq4u.data();
                const uint8_t* sq4u_base = sq4u_rec_.data();
                constexpr int rec_cl = (STRIDE + 63) / 64;
                auto prefetch_u_fast = [&](uint32_t id) __attribute__((always_inline)) {
                    if (id < N) {
                        const uint8_t* p = sq4u_base + static_cast<size_t>(id) * static_cast<size_t>(STRIDE);
                        for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(p + 64 * c, 0, 1);
                    }
                };
#if defined(__AVX512BW__) || defined(__AVX2__)
                const float sq4u_h2 = (sq4u_step_ * 0.5f) * (sq4u_step_ * 0.5f);
                const double sq4u_inv_4h2 = 0.25 / static_cast<double>(sq4u_h2);
                const Sq4uEvalCtx<STRIDE> ec(uq, q_sq4u_qq2, sq4u_step_, sq4u_h2, sq4u_inv_4h2);
#endif

                while (lp.has_next() && n_visits < static_cast<uint64_t>(max_expansions)) {
                    const float dx = lp.dists_[lp.cur_];
                    if (term_eps >= 0.0f) [[unlikely]] {
                        if (sq4u_term_stop(dx, lp, k_out, term_eps, INT_SCORE, q_sq4u_qq2)) {
                            break;
                        }
                    }
                    const uint32_t x = lp.pop();
                    uint32_t pf2_pred = UINT32_MAX;
                    if (lp.cur_ < lp.size_) {
                        const uint32_t nxt = BeamPool::rawid(lp.ids_[lp.cur_]);
                        pf2_pred = nxt;
                        graph_->prefetchNeighborsFull(nxt);
                        if (const int64_t nxt2 = lp.next_unchecked_after(lp.cur_ + 1); nxt2 >= 0) {
                            graph_->prefetchNeighborsFull(static_cast<uint32_t>(nxt2));
                        }
                    }
                    if (!direct_pool_sq4u) results.push_back({dx, x});
                    ++n_visits;
                    if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) break;

                    const SoAGraph::NeighborView u_csr = graph_->getNeighbors(x);
                    const uint32_t* u_ids = u_csr.data;
                    size_t u_cnt = u_csr.size();
                    if (u_cnt == 0 && !HAS_DYN) continue;
                    if (u_cnt > 0) ensure_vis_room(u_cnt);

                    const uint8_t* u_blk = nullptr;
                    if constexpr (COLOC) {
                        u_blk = sq4u_nbr_blocks_.data() + graph_->edgeOffset(x) * static_cast<size_t>(STRIDE);
                        if (!pf2hop_active) {
                            const size_t blk_bytes = std::min<size_t>(u_cnt * static_cast<size_t>(STRIDE), 1024);
                            for (size_t off = 0; off < blk_bytes; off += 64) __builtin_prefetch(u_blk + off, 0, 1);
                        }
                        const uint64_t ns = sq4u_score_coloc_sbv_lp<STRIDE, true, INT_SCORE>(
                            ec, u_ids, u_blk, u_cnt, N, lp, use_vis_ht, ctx.vis_ht, ctx.vis, ctx.vis_dirty);
                        n_sq4u += ns;
                        n_sq4u_beam += ns;
                    } else {
                        uint32_t unvis_ids[129];
                        const uint8_t* unvis_ptrs[129];
                        auto collect_vfp_chunk = [&](auto use_ht_c, size_t chunk_start, size_t chunk_end)
                                                     __attribute__((always_inline)) -> int {
                            constexpr bool kUseHt = decltype(use_ht_c)::value;
                            int unvis_cnt = 0;
                            if constexpr (!kUseHt && !HAS_DYN) {
                                uint64_t* __restrict vis_p = ctx.vis.data();
                                uint64_t* __restrict dirty_p = ctx.vis_dirty.data();
                                const bool pf_vis = (ctx.vis.size() > 16384);
                                for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                                    if (pf_vis && ni + 8 < chunk_end) {
                                        const uint32_t pid = u_ids[ni + 8];
                                        if (pid < N) __builtin_prefetch(vis_p + (pid >> 6), 1, 1);
                                    }
                                    const uint32_t u = u_ids[ni];
                                    if (u >= N) [[unlikely]]
                                        continue;
                                    const uint64_t w = u >> 6;
                                    const uint64_t bit = 1ULL << (u & 63);
                                    const uint64_t prev = vis_p[w];
                                    vis_p[w] = prev | bit;
                                    const int is_new = ((prev & bit) == 0);
                                    unvis_ids[unvis_cnt] = u;
                                    unvis_ptrs[unvis_cnt] =
                                        sq4u_base + static_cast<size_t>(u) * static_cast<size_t>(STRIDE);
                                    unvis_cnt += is_new;
                                }
                                for (int i = 0; i < unvis_cnt; ++i) {
                                    const uint32_t u = unvis_ids[i];
                                    dirty_p[u >> 15] |= 1ULL << ((u >> 9) & 63);
                                }
                            } else {
                                for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                                    const uint32_t u = u_ids[ni];
                                    if (u >= N) [[unlikely]]
                                        continue;
                                    if constexpr (HAS_DYN) {
                                        if (graph_->isTombstone(u)) [[unlikely]]
                                            continue;
                                    }
                                    if constexpr (kUseHt) {
                                        if (ctx.vis_ht.check_and_mark(u)) continue;
                                    } else {
                                        if (check_and_mark_visited(u)) continue;
                                    }
                                    unvis_ids[unvis_cnt] = u;
                                    unvis_ptrs[unvis_cnt] =
                                        sq4u_base + static_cast<size_t>(u) * static_cast<size_t>(STRIDE);
                                    ++unvis_cnt;
                                }
                            }
                            return unvis_cnt;
                        };
                        auto run_vfp_chunks = [&]() __attribute__((always_inline)) {
                            constexpr int kPfCap1T = 12;
                            for (size_t chunk_start = 0; chunk_start < u_cnt; chunk_start += 128) {
                                const size_t chunk_end = std::min(u_cnt, chunk_start + 128);
                                const int unvis_cnt =
                                    use_vis_ht ? collect_vfp_chunk(std::true_type{}, chunk_start, chunk_end)
                                               : collect_vfp_chunk(std::false_type{}, chunk_start, chunk_end);
                                const int pf_n = std::min(unvis_cnt, kPfCap1T);
                                for (int i = 0; i < pf_n; ++i) {
                                    const uint8_t* vp = unvis_ptrs[i];
                                    for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(vp + 64 * c, 0, 1);
                                }
                                sq4u_score_unvis_lp<STRIDE, kPfCap1T, INT_SCORE>(ec, unvis_ids, unvis_ptrs, unvis_cnt,
                                                                                 lp);
                                n_sq4u += static_cast<uint64_t>(unvis_cnt);
                                n_sq4u_beam += static_cast<uint64_t>(unvis_cnt);
                            }
                        };
                        run_vfp_chunks();
                        if constexpr (HAS_DYN) {
                            const SoAGraph::NeighborView ov = graph_->getOverflow(x);
                            if (ov.size() > 0) {
                                ensure_vis_room(ov.size());
                                u_ids = ov.data;
                                u_cnt = ov.size();
                                run_vfp_chunks();
                            }
                        }
                    }

                    if (pf2hop_active && lp.cur_ < lp.size_) {
                        ++n_pf2hop;
                        if constexpr (COLOC) {
                            auto pf_coloc_u = [&](uint32_t f, size_t max_bytes) {
                                if (f >= N) return;
                                const SoAGraph::NeighborView v = graph_->getNeighbors(f);
                                const uint8_t* fblk =
                                    sq4u_nbr_blocks_.data() + graph_->edgeOffset(f) * static_cast<size_t>(STRIDE);
                                const size_t fbytes =
                                    std::min<size_t>(v.size() * static_cast<size_t>(STRIDE), max_bytes);
                                for (size_t off = 0; off < fbytes; off += 64) __builtin_prefetch(fblk + off, 0, 1);
                            };
                            const uint32_t nf = BeamPool::rawid(lp.ids_[lp.cur_]);
                            if (nf != pf2_pred) graph_->prefetchNeighborsFull(nf);
                            pf_coloc_u(nf, 1024);
                            if (const int64_t nxt2 = lp.next_unchecked_after(lp.cur_ + 1); nxt2 >= 0)
                                pf_coloc_u(static_cast<uint32_t>(nxt2), 512);
                        } else {
                            auto pf_records_u = [&](uint32_t f) {
                                if (f >= N) return;
                                const SoAGraph::NeighborView v = graph_->getNeighbors(f);
                                const size_t pf_lim =
                                    std::min<size_t>(v.size(), static_cast<size_t>(std::max(8, 32 / rec_cl)));
                                for (size_t i = 0; i < pf_lim; ++i) prefetch_u_fast(v.data[i]);
                            };
                            const uint32_t nf = BeamPool::rawid(lp.ids_[lp.cur_]);
                            if (nf != pf2_pred) graph_->prefetchNeighborsFull(nf);
                            pf_records_u(nf);
                            if (const int64_t nxt2 = lp.next_unchecked_after(lp.cur_ + 1); nxt2 >= 0)
                                pf_records_u(static_cast<uint32_t>(nxt2));
                        }
                    }
                }
            };
            auto dispatch_sq4u = [&](auto coloc_c, auto tomb_c, auto int_c) __attribute__((always_inline)) {
                if (sq4u_stride_ == 16)
                    run_sq4u_fast(std::integral_constant<int, 16>{}, coloc_c, tomb_c, int_c);
                else if (sq4u_stride_ == 32)
                    run_sq4u_fast(std::integral_constant<int, 32>{}, coloc_c, tomb_c, int_c);
                else if (sq4u_stride_ == 64)
                    run_sq4u_fast(std::integral_constant<int, 64>{}, coloc_c, tomb_c, int_c);
                else if constexpr (!coloc_c())
                    run_sq4u_fast(std::integral_constant<int, 128>{}, coloc_c, tomb_c, int_c);
            };
            if (sq4u_int_score) {
                if (sq4u_coloc_active) {
                    dispatch_sq4u(std::true_type{}, std::false_type{}, std::true_type{});
                } else {
                    if (has_tomb || graph_->hasAnyOverflow())
                        dispatch_sq4u(std::false_type{}, std::true_type{}, std::true_type{});
                    else
                        dispatch_sq4u(std::false_type{}, std::false_type{}, std::true_type{});
                }
            } else {
                if (sq4u_coloc_active) {
                    dispatch_sq4u(std::true_type{}, std::false_type{}, std::false_type{});
                } else {
                    if (has_tomb || graph_->hasAnyOverflow())
                        dispatch_sq4u(std::false_type{}, std::true_type{}, std::false_type{});
                    else
                        dispatch_sq4u(std::false_type{}, std::false_type{}, std::false_type{});
                }
            }
            if (direct_pool_sq4u) {
                const size_t n_take =
                    std::min<size_t>(static_cast<size_t>(lp.size_),
                                     skip_rerank ? static_cast<size_t>(k_out) : static_cast<size_t>(params.rerank_n));
                ctx.stats.visits = n_visits;
                ctx.stats.pf2hop_hops = n_pf2hop;
                ctx.stats.sq4u_evals = n_sq4u;
                ctx.stats.sq4u_beam_evals = n_sq4u_beam;
                ctx.stats.sq4u_beam_tomb_evals = n_sq4u_tomb;
                ctx.stats.pool = n_take;
                if (skip_rerank || (flat_ids != nullptr && !is_inner_product_)) {
                    finalizeInterleavedSlot(q_ptr, Draw, params, ctx, false, q_u8_ok, q_u8_nsq, q_u8_sum128, flat_ids,
                                            flat_dists, q_u8_dpad_eff, q_u8_ptr);
                    return;
                }
                results.resize(n_take);
                for (size_t i = 0; i < n_take; ++i) results[i] = {lp.dists_[i], BeamPool::rawid(lp.ids_[i])};
                auto& final_results = ctx.final_results;
                final_results.clear();
                final_results.reserve(n_take);
                rerankRawExactPool(q_ptr, Draw, k_out, results, q_u8_ptr ? q_u8_ptr : ctx.q_u8.data(), q_u8_ok,
                                   q_u8_nsq, q_u8_sum128, q_u8_dpad_eff, final_results, true);
                finalize_topk_results(final_results, k_out, !is_inner_product_, id_to_external_, flat_ids, flat_dists,
                                      true);
                return;
            }
#endif
        } else if (pdsq8_active) {
            const uint8_t* const pd_base = raw_pdsq8_codes_.data();
            const int pd_cl = pd_dmain / 64;
            uint32_t unvis_ids[129];
            const uint8_t* unvis_ptrs[129];

            while (lp.has_next() && n_visits < static_cast<uint64_t>(max_expansions)) {
                const float dx = lp.dists_[lp.cur_];
                const uint32_t x = lp.pop();
                uint32_t pf2_pred = UINT32_MAX;
                if (lp.cur_ < lp.size_) {
                    const uint32_t nxt = BeamPool::rawid(lp.ids_[lp.cur_]);
                    pf2_pred = nxt;
                    graph_->prefetchNeighborsFull(nxt);
                    if (const int64_t nxt2 = lp.next_unchecked_after(lp.cur_ + 1); nxt2 >= 0)
                        graph_->prefetchNeighborsFull(static_cast<uint32_t>(nxt2));
                }
                results.push_back({dx, x});
                ++n_visits;
                if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) break;

                const SoAGraph::NeighborView pd_nbrs = graph_->getNeighbors(x);
                const uint32_t* pd_ids = pd_nbrs.data;
                const size_t pd_cnt = pd_nbrs.size();
                if (pd_cnt == 0) continue;
                ensure_vis_room(pd_cnt);

                for (size_t chunk_start = 0; chunk_start < pd_cnt; chunk_start += 128) {
                    const size_t chunk_end = std::min(pd_cnt, chunk_start + 128);
                    const int unvis_cnt =
                        use_vis_ht
                            ? pdsq8_collect_unvis<true>(pd_ids, chunk_start, chunk_end, N, pd_base, pd_dmain, pd_cl,
                                                        ctx.vis_ht, ctx.vis, ctx.vis_dirty, unvis_ids, unvis_ptrs)
                            : pdsq8_collect_unvis<false>(pd_ids, chunk_start, chunk_end, N, pd_base, pd_dmain, pd_cl,
                                                         ctx.vis_ht, ctx.vis, ctx.vis_dirty, unvis_ids, unvis_ptrs);
                    pdsq8_score_unvis_lp(pd_dmain, q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids, unvis_ptrs, unvis_cnt,
                                         lp);
                }

                if (lp.cur_ < lp.size_) {
                    const uint32_t new_front = BeamPool::rawid(lp.ids_[lp.cur_]);
                    if (new_front != pf2_pred) graph_->prefetchNeighborsFull(new_front);
                    if (const int64_t nxt2 = lp.next_unchecked_after(lp.cur_ + 1); nxt2 >= 0)
                        graph_->prefetchNeighborsFull(static_cast<uint32_t>(nxt2));
                }
            }
        } else if (fp16_fast_eligible) {
            int d_ip_eff = Draw;
            if (is_angular_ || is_inner_product_) {
                while (d_ip_eff > 0 && q_ptr[d_ip_eff - 1] == 0.0f) --d_ip_eff;
            }
            const int n_cl = (d_ip_eff * 2 + 63) / 64;
            const uint16_t* raw_base = raw_flat_.data();
            uint32_t unvis_ids[128];
            const uint16_t* unvis_ptrs[128];
            alignas(32) float d8[8];

            while (lp.has_next() && n_visits < static_cast<uint64_t>(max_expansions)) {
                const float dx = lp.dists_[lp.cur_];
                const uint32_t x = lp.pop();
                uint32_t pf2_pred = UINT32_MAX;
                if (lp.cur_ < lp.size_) {
                    const uint32_t nxt = BeamPool::rawid(lp.ids_[lp.cur_]);
                    pf2_pred = nxt;
                    graph_->prefetchNeighborsFull(nxt);
                    if (const int64_t nxt2 = lp.next_unchecked_after(lp.cur_ + 1); nxt2 >= 0)
                        graph_->prefetchNeighborsFull(static_cast<uint32_t>(nxt2));
                }
                results.push_back({dx, x});
                ++n_visits;
                if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) break;

                const SoAGraph::NeighborView fp_nbrs = graph_->getNeighbors(x);
                const uint32_t* fp_ids = fp_nbrs.data;
                const size_t fp_cnt = fp_nbrs.size();
                if (fp_cnt == 0) continue;

                for (size_t chunk_start = 0; chunk_start < fp_cnt; chunk_start += 128) {
                    const size_t chunk_end = std::min(fp_cnt, chunk_start + 128);
                    int unvis_cnt = 0;
                    for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                        const uint32_t u = fp_ids[ni];
                        if (u >= N) [[unlikely]]
                            continue;
                        if (check_and_mark_visited(u)) continue;
                        const uint16_t* vp = raw_base + static_cast<size_t>(u) * static_cast<size_t>(Draw);
                        for (int cl = 0; cl < n_cl; ++cl) __builtin_prefetch(vp + 32 * cl, 0, 1);
                        unvis_ids[unvis_cnt] = u;
                        unvis_ptrs[unvis_cnt] = vp;
                        ++unvis_cnt;
                    }
                    int ui = 0;
                    for (; ui + 8 <= unvis_cnt; ui += 8) {
                        eval_fp16_8x(q_ptr, unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                                     unvis_ptrs[ui + 4], unvis_ptrs[ui + 5], unvis_ptrs[ui + 6], unvis_ptrs[ui + 7],
                                     d_ip_eff, d8);
                        if (d_ip_eff >= 256) {
                            for (int j = 0; j < 8; ++j) {
                                if (lp.insert(unvis_ids[ui + j], d8[j]))
                                    graph_->prefetchNeighborsFull(unvis_ids[ui + j]);
                            }
                        } else {
                            lp.insert8(unvis_ids + ui, d8);
                        }
                    }
                    if (ui + 4 <= unvis_cnt) {
                        float d4[4];
                        eval_fp16_4x(q_ptr, unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                                     d_ip_eff, d4);
                        if (d_ip_eff >= 256) {
                            for (int j = 0; j < 4; ++j) {
                                if (lp.insert(unvis_ids[ui + j], d4[j]))
                                    graph_->prefetchNeighborsFull(unvis_ids[ui + j]);
                            }
                        } else {
                            insert4_filtered_lp(lp, unvis_ids + ui, d4);
                        }
                        ui += 4;
                    }
                    for (; ui < unvis_cnt; ++ui) {
                        if (lp.insert(unvis_ids[ui], eval_fp16_1x(q_ptr, unvis_ptrs[ui], d_ip_eff)) &&
                            d_ip_eff >= 256) {
                            graph_->prefetchNeighborsFull(unvis_ids[ui]);
                        }
                    }
                }

                if (lp.cur_ < lp.size_) {
                    const uint32_t new_front = BeamPool::rawid(lp.ids_[lp.cur_]);
                    if (new_front != pf2_pred) graph_->prefetchNeighborsFull(new_front);
                    if (const int64_t nxt2 = lp.next_unchecked_after(lp.cur_ + 1); nxt2 >= 0)
                        graph_->prefetchNeighborsFull(static_cast<uint32_t>(nxt2));
                }
            }
        } else
            while (lp.has_next() && n_visits < static_cast<uint64_t>(max_expansions)) {
                float dx = lp.dists_[lp.cur_];
                if (term_eps >= 0.0f && lp.size_ >= k_out &&
                    pool_eps_stop(dx, term_coeff, lp.dists_[k_out - 1], is_inner_product_))
                    break;
                uint32_t x = lp.pop();
                uint32_t pf2_pred = UINT32_MAX;
                if (lp.cur_ < lp.size_) {
                    uint32_t nxt = BeamPool::rawid(lp.ids_[lp.cur_]);
                    pf2_pred = nxt;
                    graph_->prefetchNeighborsFull(nxt);
                    if (const int64_t nxt2 = lp.next_unchecked_after(lp.cur_ + 1); nxt2 >= 0)
                        graph_->prefetchNeighborsFull(static_cast<uint32_t>(nxt2));
                }
                results.push_back({dx, x});
                ++n_visits;

                if (graph_->hasAnyOverflow()) {
                    auto ov = graph_->getOverflow(x);
                    for (size_t oi = 0; oi < ov.size(); ++oi) {
                        uint32_t u = ov[oi];
                        if (u >= N) continue;
                        if (has_tomb && graph_->isTombstone(u)) continue;
                        if (is_visited(u)) continue;
                        mark_visited(u);
                        lp.insert(u, exact_fp16(u));
                    }
                }
                if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) break;

                if (use_fp16_beam) {
                    SoAGraph::NeighborView fp_nbrs = graph_->getNeighbors(x);
                    const uint32_t* fp_ids = fp_nbrs.data;
                    const size_t fp_cnt = fp_nbrs.size();
                    if (fp_cnt == 0) continue;

                    const int n_cl = q_u8_ok ? ((q_u8_dpad_eff + 63) / 64) : ((Draw * 2 + 63) / 64);
                    auto prefetch_vec = [&](uint32_t id) __attribute__((always_inline)) {
                        if (q_u8_ok) {
                            if (id < N) {
                                const int8_t* p = raw_s8_.data() + static_cast<size_t>(id) * raw_u8_dpad_;
                                for (int cl = 0; cl < n_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                            }
                            return;
                        }
                        if (id < N && (size_t)id * Draw + Draw <= raw_flat_.size()) {
                            const uint16_t* p = raw_flat_.data() + (size_t)id * Draw;
                            for (int cl = 0; cl < n_cl; ++cl) __builtin_prefetch(p + 32 * cl, 0, 1);
                        }
                    };
                    float d8[8];
                    uint32_t unvis_ids[128];
                    for (size_t chunk_start = 0; chunk_start < fp_cnt; chunk_start += 128) {
                        const size_t chunk_end = std::min(fp_cnt, chunk_start + 128);
                        int unvis_cnt = 0;
                        for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                            uint32_t u = fp_ids[ni];
                            if (u >= N) [[unlikely]]
                                continue;
                            if (has_tomb && graph_->isTombstone(u)) [[unlikely]]
                                continue;
                            if (check_and_mark_visited(u)) continue;
                            if (static_cast<size_t>(u) >= raw_n) [[unlikely]] {
                                lp.insert(u, std::numeric_limits<float>::max());
                                continue;
                            }
                            prefetch_vec(u);
                            unvis_ids[unvis_cnt++] = u;
                        }
                        int ui = 0;
                        for (; ui + 8 <= unvis_cnt; ui += 8) {
                            eval_raw_8x(unvis_ids + ui, d8);
                            if (prop_.dimension >= 256) {
                                for (int j = 0; j < 8; ++j) {
                                    if (lp.insert(unvis_ids[ui + j], d8[j]))
                                        graph_->prefetchNeighborsFull(unvis_ids[ui + j]);
                                }
                            } else {
                                lp.insert8(unvis_ids + ui, d8);
                            }
                        }
                        if (ui + 4 <= unvis_cnt) {
                            float d4[4];
                            eval_raw_4x(unvis_ids + ui, d4);
                            for (int j = 0; j < 4; ++j) {
                                if (lp.insert(unvis_ids[ui + j], d4[j]) && prop_.dimension >= 256)
                                    graph_->prefetchNeighborsFull(unvis_ids[ui + j]);
                            }
                            ui += 4;
                        }
                        for (; ui < unvis_cnt; ++ui) {
                            if (lp.insert(unvis_ids[ui], eval_raw_1x(unvis_ids[ui])) && prop_.dimension >= 256)
                                graph_->prefetchNeighborsFull(unvis_ids[ui]);
                        }
                    }
                    if (lp.cur_ < lp.size_) {
                        uint32_t new_front = BeamPool::rawid(lp.ids_[lp.cur_]);
                        if (new_front != pf2_pred) {
                            graph_->prefetchNeighborsFull(new_front);
                        }
                        if (const int64_t nxt2 = lp.next_unchecked_after(lp.cur_ + 1); nxt2 >= 0)
                            graph_->prefetchNeighborsFull(static_cast<uint32_t>(nxt2));
                    }
                    continue;
                }

                if (sq4u_active) {
                    SoAGraph::NeighborView u_csr = graph_->getNeighbors(x);
                    const uint32_t* u_ids = u_csr.data;
                    const size_t u_cnt = u_csr.size();
                    if (u_cnt == 0) continue;
                    const int8_t* uq = ctx.q_sq4u.data();
                    if (sq4u_coloc_active) {
                        const uint8_t* u_blk =
                            sq4u_nbr_blocks_.data() + graph_->edgeOffset(x) * static_cast<size_t>(sq4u_stride_);
                        {
                            const size_t blk_bytes = u_cnt * static_cast<size_t>(sq4u_stride_);
                            for (size_t off = 0; off < blk_bytes; off += 64) af_pf_l1(u_blk + off);
                        }

                        uint32_t u_batch[32];
                        const uint8_t* u_ptrs[32];
                        int u_bcnt = 0;
                        alignas(32) float u_d32[32];

                        constexpr int flush_thr = 32;
                        const int coloc_vis_pf = (N > 4194304 ? 8 : 0);

                        auto flush_coloc = [&]() __attribute__((always_inline)) {
#if defined(__AVX2__)
                            const float h = sq4u_step_ * 0.5f;
                            const __m128 vh2 = _mm_set1_ps(h * h);
                            const __m128i vqq2 = _mm_set1_epi32(q_sq4u_qq2);
                            for (int k = 0; k < 32; k += 4) {
                                alignas(16) int32_t s4[4];
                                sq4u::S4x_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3], uq,
                                                 sq4u_stride_, s4);
                                const __m128i vs = _mm_load_si128(reinterpret_cast<const __m128i*>(s4));
                                const __m128i arg = _mm_add_epi32(vqq2, _mm_slli_epi32(vs, 2));
                                _mm_storeu_ps(u_d32 + k, _mm_mul_ps(vh2, _mm_cvtepi32_ps(arg)));
                            }
#else
                            for (int k = 0; k < 32; k += 4) {
                                int32_t s4[4];
                                sq4u::S4x_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3], uq,
                                                 sq4u_stride_, s4);
                                for (int j = 0; j < 4; ++j)
                                    u_d32[k + j] = sq4u::dist_from_S(s4[j], q_sq4u_qq2, sq4u_step_);
                            }
#endif
                            if (ctx.sq4u_trace)
                                for (int k = 0; k < 32; ++k) ctx.sq4u_trace->emplace_back(u_batch[k], u_d32[k]);
                            lp.insert8(u_batch, u_d32);
                            lp.insert8(u_batch + 8, u_d32 + 8);
                            lp.insert8(u_batch + 16, u_d32 + 16);
                            lp.insert8(u_batch + 24, u_d32 + 24);
                            n_sq4u += 32;
                            n_sq4u_beam += 32;
                            u_bcnt = 0;
                        };
                        auto tail_coloc = [&]() __attribute__((always_inline)) {
                            if (u_bcnt == 0) return;
                            int k = 0;
                            {
#if defined(__AVX2__)
                                const float h = sq4u_step_ * 0.5f;
                                const __m128 vh2 = _mm_set1_ps(h * h);
                                const __m128i vqq2 = _mm_set1_epi32(q_sq4u_qq2);
                                for (; k + 4 <= u_bcnt; k += 4) {
                                    alignas(16) int32_t s4[4];
                                    sq4u::S4x_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3], uq,
                                                     sq4u_stride_, s4);
                                    const __m128i vs = _mm_load_si128(reinterpret_cast<const __m128i*>(s4));
                                    const __m128i arg = _mm_add_epi32(vqq2, _mm_slli_epi32(vs, 2));
                                    _mm_storeu_ps(u_d32 + k, _mm_mul_ps(vh2, _mm_cvtepi32_ps(arg)));
                                }
#else
                                for (; k + 4 <= u_bcnt; k += 4) {
                                    int32_t s4[4];
                                    sq4u::S4x_kernel(u_ptrs[k], u_ptrs[k + 1], u_ptrs[k + 2], u_ptrs[k + 3], uq,
                                                     sq4u_stride_, s4);
                                    for (int j = 0; j < 4; ++j)
                                        u_d32[k + j] = sq4u::dist_from_S(s4[j], q_sq4u_qq2, sq4u_step_);
                                }
#endif
                            }
                            for (; k < u_bcnt; ++k)
                                u_d32[k] = sq4u::dist_from_S(sq4u::S_kernel(u_ptrs[k], uq, sq4u_stride_), q_sq4u_qq2,
                                                             sq4u_step_);
                            if (ctx.sq4u_trace)
                                for (int m = 0; m < u_bcnt; ++m) ctx.sq4u_trace->emplace_back(u_batch[m], u_d32[m]);
                            int i = 0;
                            for (; i + 8 <= u_bcnt; i += 8) lp.insert8(u_batch + i, u_d32 + i);
                            for (; i < u_bcnt; ++i) lp.insert(u_batch[i], u_d32[i]);
                            n_sq4u += static_cast<uint64_t>(u_bcnt);
                            n_sq4u_beam += static_cast<uint64_t>(u_bcnt);
                            u_bcnt = 0;
                        };

                        for (size_t ni = 0; ni < u_cnt; ++ni) {
                            if (coloc_vis_pf > 0 && ni + static_cast<size_t>(coloc_vis_pf) < u_cnt) {
                                const uint32_t pfu = u_ids[ni + static_cast<size_t>(coloc_vis_pf)];
                                if (pfu < N) __builtin_prefetch(&ctx.vis[pfu >> 6], 0, 1);
                            }
                            uint32_t u = u_ids[ni];
                            if (u >= N) [[unlikely]]
                                continue;
                            if (check_and_mark_visited(u)) continue;
                            u_batch[u_bcnt] = u;
                            u_ptrs[u_bcnt] = u_blk + ni * static_cast<size_t>(sq4u_stride_);
                            ++u_bcnt;
                            if (u_bcnt == flush_thr) flush_coloc();
                        }
                        tail_coloc();

                        if (pf2hop_active && lp.cur_ < lp.size_) {
                            ++n_pf2hop;
                            auto pf_coloc_u = [&](uint32_t f, size_t max_bytes) {
                                if (f >= N) return;
                                const SoAGraph::NeighborView v = graph_->getNeighbors(f);
                                const uint8_t* fblk =
                                    sq4u_nbr_blocks_.data() + graph_->edgeOffset(f) * static_cast<size_t>(sq4u_stride_);
                                const size_t fbytes =
                                    std::min<size_t>(v.size() * static_cast<size_t>(sq4u_stride_), max_bytes);
                                for (size_t off = 0; off < fbytes; off += 64) __builtin_prefetch(fblk + off, 0, 1);
                            };
                            const uint32_t nf = BeamPool::rawid(lp.ids_[lp.cur_]);
                            if (nf != pf2_pred) graph_->prefetchNeighborsFull(nf);
                            pf_coloc_u(nf, 1024);
                            if (const int64_t nxt2 = lp.next_unchecked_after(lp.cur_ + 1); nxt2 >= 0)
                                pf_coloc_u(static_cast<uint32_t>(nxt2), 512);
                        }
                        continue;
                    }

                    auto prefetch_u = [&](uint32_t id) __attribute__((always_inline)) {
                        if (id < N) {
                            const uint8_t* p = sq4uAt(id);
                            const int cl = (int)((((uintptr_t)p & 63) + (size_t)sq4u_stride_ + 63) / 64);
                            for (int c = 0; c < cl; ++c) __builtin_prefetch(p + 64 * c, 0, 1);
                        }
                    };
                    uint32_t u_batch[32];
                    int u_bcnt = 0;
                    float u_d32[32];
                    auto flush_u = [&]() __attribute__((always_inline)) {
                        sq4uDistN(u_batch, 32, uq, q_sq4u_qq2, u_d32);
                        if (ctx.sq4u_trace)
                            for (int k = 0; k < 32; ++k) ctx.sq4u_trace->emplace_back(u_batch[k], u_d32[k]);
                        lp.insert8(u_batch, u_d32);
                        lp.insert8(u_batch + 8, u_d32 + 8);
                        lp.insert8(u_batch + 16, u_d32 + 16);
                        lp.insert8(u_batch + 24, u_d32 + 24);
                        n_sq4u += 32;
                        n_sq4u_beam += 32;
                        u_bcnt = 0;
                    };
                    auto tail_u = [&]() __attribute__((always_inline)) {
                        sq4uDistN(u_batch, u_bcnt, uq, q_sq4u_qq2, u_d32);
                        if (ctx.sq4u_trace)
                            for (int k = 0; k < u_bcnt; ++k) ctx.sq4u_trace->emplace_back(u_batch[k], u_d32[k]);
                        int k = 0;
                        for (; k + 8 <= u_bcnt; k += 8) lp.insert8(u_batch + k, u_d32 + k);
                        for (; k < u_bcnt; ++k) lp.insert(u_batch[k], u_d32[k]);
                        n_sq4u += (uint64_t)u_bcnt;
                        n_sq4u_beam += (uint64_t)u_bcnt;
                        u_bcnt = 0;
                    };
                    const int rec_cl = std::max(1, (sq4u_stride_ + 63) / 64);
                    const int eff_pfah = std::max(4, 32 / rec_cl);
                    for (int pf = 0; pf < eff_pfah && (size_t)pf < u_cnt; ++pf) prefetch_u(u_ids[pf]);
                    for (size_t ni = 0; ni < u_cnt; ++ni) {
                        if ((size_t)(ni + eff_pfah) < u_cnt) prefetch_u(u_ids[ni + eff_pfah]);
                        uint32_t u = u_ids[ni];
                        if (u >= N) [[unlikely]]
                            continue;
                        if (has_tomb && graph_->isTombstone(u)) [[unlikely]]
                            continue;
                        if (is_visited(u)) continue;
                        mark_visited(u);
                        u_batch[u_bcnt++] = u;
                        if (u_bcnt == 32) flush_u();
                    }
                    tail_u();
                    if (pf2hop_active && lp.cur_ < lp.size_) {
                        ++n_pf2hop;
                        auto pf_records_u = [&](uint32_t f) {
                            if (f >= N) return;
                            const SoAGraph::NeighborView v = graph_->getNeighbors(f);
                            const size_t pf_lim = std::min<size_t>(v.size(), (size_t)std::max(8, 32 / rec_cl));
                            for (size_t i = 0; i < pf_lim; ++i) prefetch_u(v.data[i]);
                        };
                        const uint32_t nf = BeamPool::rawid(lp.ids_[lp.cur_]);
                        if (nf != pf2_pred) graph_->prefetchNeighborsFull(nf);
                        pf_records_u(nf);
                        if (const int64_t nxt2 = lp.next_unchecked_after(lp.cur_ + 1); nxt2 >= 0)
                            pf_records_u(static_cast<uint32_t>(nxt2));
                    }
                    continue;
                }
            }
        for (int i = lp.cur_; i < lp.size_; ++i) {
            if (!BeamPool::checked(lp.ids_[i])) {
                results.push_back({lp.dists_[i], BeamPool::rawid(lp.ids_[i])});
            }
        }
    }

    ctx.stats.visits = n_visits;
    ctx.stats.pf2hop_hops = n_pf2hop;
    ctx.stats.sq4u_evals = n_sq4u;
    ctx.stats.sq4u_beam_evals = n_sq4u_beam;
    ctx.stats.sq4u_beam_tomb_evals = n_sq4u_tomb;

    if (rerank_factor < 0 || params.rerank_n < 0) {
        const size_t out_n = std::min(static_cast<size_t>(k_out), results.size());
        std::partial_sort(results.begin(), results.begin() + out_n, results.end());
        auto& approx_results = ctx.final_results;
        approx_results.clear();
        approx_results.reserve(out_n);
        for (size_t i = 0; i < out_n; ++i) {
            uint32_t id = results[i].second;
            if (graph_->isTombstone(id)) continue;
            approx_results.push_back({id, results[i].first, results[i].first});
        }
        emit_sorted_topk(approx_results, k_out, /*take_sqrt=*/false, id_to_external_, flat_ids, flat_dists);
        return;
    }

    // --- Phase 9: Exact rerank ---
    size_t refine_n = results.size();
    const int rerank_n_env = params.rerank_n;
    if (rerank_n_env > 0)
        refine_n = static_cast<size_t>(rerank_n_env);
    else if (pdsq8_active)
        refine_n = std::max<size_t>(20, static_cast<size_t>(k_out) * 2);
    else if (!use_fp16_beam && !sq4u_active && !pdsq8_active)
        refine_n = 10u * static_cast<size_t>(k_out);
    ctx.stats.pool = results.size();
    if (results.size() > refine_n) {
        std::nth_element(results.begin(), results.begin() + refine_n, results.end());
        results.resize(refine_n);
    }

    {
        // Angular expansion: traverse neighbours of top-EXPAND_N approximate results
        // to recover true near-neighbours that the beam loop may have missed.
        // Angular metrics cluster vectors by direction; neighbours of top results
        // are disproportionately likely to be true answers not yet scored.
        // Sort results by stored distance so we expand the truly-best candidates.
        // At ef < 100 (below minimum benchmarked ef), results.size() ≈ ef, so
        // expand_from = min(EXPAND_N, ef) is already small. But using ef/2+1 as
        // the default reduces partial_sort work and makes expansion proportional
        // to the beam effort at new low-ef operating points.
        // Threshold: lp_ef < 100 keeps all existing benchmarks (min ef=100) intact.
        const size_t default_expand = (lp_ef < 100) ? static_cast<size_t>(lp_ef / 2 + 1) : 200;
        const size_t EXPAND_N = (is_angular_ && !hnsw_seed_active) ? default_expand : 0;
        if (EXPAND_N > 0 && results.size() > 1) {
            const size_t sort_n = std::min(EXPAND_N, results.size());
            std::partial_sort(results.begin(), results.begin() + sort_n, results.end());
        }
        const size_t expand_from = std::min(EXPAND_N, results.size());
        auto expand_neighbor = [&](uint32_t u) __attribute__((always_inline)) {
            if (u >= static_cast<uint32_t>(N) || graph_->isTombstone(u)) return;
            if (is_visited(u)) return;
            mark_visited(u);
            float d_u;
            if (use_fp16_beam && !raw_flat_.empty()) {
                d_u = eval_fp16_1x(q_ptr, raw_flat_.data() + static_cast<size_t>(u) * Draw, Draw);
            } else {
                d_u = 0.0f;
            }
            results.push_back({d_u, u});
        };
        const bool expand_overflow = graph_->hasAnyOverflow();
        for (size_t ei = 0; ei < expand_from; ++ei) {
            uint32_t node = results[ei].second;
            for (uint32_t u : graph_->getNeighbors(node)) expand_neighbor(u);
            if (expand_overflow) {
                auto ov = graph_->getOverflow(node);
                for (size_t oi = 0; oi < ov.size(); ++oi) expand_neighbor(ov[oi]);
            }
        }
    }

    auto& final_results = ctx.final_results;
    final_results.clear();
    if (!graph_->hasTombstones() && (use_fp16_beam && !pdsq8_active) && rerank_factor <= 1) {
        const size_t out_n_fast = std::min(static_cast<size_t>(k_out), results.size());
        std::partial_sort(results.begin(), results.begin() + out_n_fast, results.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        final_results.reserve(out_n_fast);
        for (size_t ri = 0; ri < out_n_fast; ++ri) {
            const auto& [exact_d, id] = results[ri];
            if (static_cast<size_t>(id) >= raw_n) [[unlikely]]
                continue;
            final_results.push_back({id, exact_d, exact_d});
        }
        bool all_valid = (final_results.size() == out_n_fast);
        for (size_t i = 0; all_valid && i < final_results.size(); ++i)
            for (size_t j = i + 1; j < final_results.size(); ++j)
                if (final_results[i].id == final_results[j].id) {
                    all_valid = false;
                    break;
                }
        if (all_valid) [[likely]] {
            emit_sorted_topk(final_results, k_out, !is_inner_product_, id_to_external_, flat_ids, flat_dists);
            return;
        }
        final_results.clear();
    }
    final_results.reserve(results.size());
    {
        const int nr = static_cast<int>(results.size());
        if ((use_fp16_beam && !pdsq8_active) && rerank_factor <= 1) {
            for (int ri = 0; ri < nr; ++ri) {
                auto& [approx_d, id] = results[ri];
                if (static_cast<size_t>(id) >= raw_n) continue;
                if (graph_->isTombstone(static_cast<uint32_t>(id))) continue;
                final_results.push_back({id, approx_d, approx_d});
            }
        } else {
            rerankRawExactPool(q_ptr, Draw, k_out, results, q_u8_ptr ? q_u8_ptr : ctx.q_u8.data(), q_u8_ok, q_u8_nsq,
                               q_u8_sum128, q_u8_dpad_eff, final_results);
        }
    }
    finalize_topk_results(final_results, k_out, !is_inner_product_, id_to_external_, flat_ids, flat_dists);
}

__attribute__((noinline, cold)) size_t ArcFlareIndex::size() const {
    std::shared_lock<std::shared_mutex> lock;
    if (graph_) lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
    return graph_->activeCount();
}

size_t ArcFlareIndex::nodeCount() const {
    return graph_->size();
}

} // namespace ArcFlare
