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

bool ArcFlareIndex::needsRpqLoad(const SearchParameters& params) const noexcept {
    return rpq_deferred_ &&
           (!params.hnsw_seed || !hasHnswUpper() || params.scan_reorder > 0 || is_inner_product_ ||
            (!((params.beam_mode == BeamMode::SQ4U || (params.beam_mode == BeamMode::Auto && params.sq4u)) &&
               hasSQ4U()) &&
             params.beam_mode != BeamMode::FP16 && !(params.beam_mode == BeamMode::RaBitQ && hasRaBitQ())));
}

float ArcFlareIndex::buildGlobalLUT16FromPrepared(const float* q_norm_padded, const float* q_rot, RoutingPQLUT& lut,
                                                  SearchContext& ctx, float* ip_out, bool dist_lut, bool negate_ip,
                                                  int max_q) const {
    const int D = (d_eff_ > 0) ? d_eff_ : prop_.dimension;
    const int M_PQ = routingPQM();
    const int D_sub = routingPQDSub();

    ctx.routing_pq_ip_scratch.resize((size_t)M_PQ * ROUTING_PQ_K);
    const float* q_rpq = rpq_raw_space_ ? q_norm_padded : q_rot;
    if (!rpq_raw_space_) transform_bapq_saq(q_rot, D, M_PQ, D_sub, bapq_perm_, saq_rots_, ctx.q_bapq, ctx.q_saq, q_rpq);
    if (dist_lut) {
        gpq4_dist_table(q_rpq, M_PQ, routing_pq_codebook_T_.data(), D_sub, ctx.routing_pq_ip_scratch.data());
    } else {
        gpq4_ip_table(q_rpq, M_PQ, routing_pq_codebook_T_.data(), D_sub, ctx.routing_pq_ip_scratch.data());
        if (negate_ip) {
            for (float& v : ctx.routing_pq_ip_scratch) v = -v;
        }
    }
    gpq4_build_lut_q(ctx.routing_pq_ip_scratch.data(), M_PQ, max_q, lut);
    if (ip_out) std::copy(ctx.routing_pq_ip_scratch.begin(), ctx.routing_pq_ip_scratch.end(), ip_out);

    float q_norm_sq = 0.f;
    for (int d = 0; d < D; ++d) q_norm_sq += q_rot[d] * q_rot[d];
    return q_norm_sq;
}

// ---------------------------------------------------------------------------
// reorderForLocality
//
// Re-numbers all node IDs to improve sequential memory access during beam search.
// Requires a tombstone-free graph (call rebuild() first).
//
// Three reordering strategies:
//
// BFS (default):
//   Traverse from entry_points in breadth-first order.  Nodes visited together
//   during typical queries receive adjacent IDs, improving cache hit rates when
//   iterating neighbour lists.
//
// RCM (Reverse Cuthill-McKee):
//   Start from the minimum-degree node; expand in BFS order sorted by degree
//   (lower-degree neighbours first), then reverse the resulting permutation.
//   Minimises graph bandwidth — the maximum |u - v| over all edges.  Good for
//   reducing L2 cache misses when the graph has high-degree hubs.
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
//     (routing_pq_codes_, routing_pq_norm_sq_, sq4u_rec_, id_to_external_, ...)
//   - entry_points_
//   - SoAGraph RoutingPQ contiguous store (rebuilt from reordered codes)
// ---------------------------------------------------------------------------
static inline void af_emit16(SeedScore* __restrict wp, const float* __restrict bip, const uint32_t* __restrict mp) {
#if defined(__AVX2__)
    for (int h = 0; h < 16; h += 8) {
        __m256i s = _mm256_castps_si256(_mm256_loadu_ps(bip + h));
        __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mp + h));
        __m256i lo = _mm256_unpacklo_epi32(s, d); // [s0 d0 s1 d1 | s4 d4 s5 d5]
        __m256i hi = _mm256_unpackhi_epi32(s, d); // [s2 d2 s3 d3 | s6 d6 s7 d7]
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(wp + h), _mm256_permute2x128_si256(lo, hi, 0x20)); // pairs 0..3
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(wp + h + 4),
                            _mm256_permute2x128_si256(lo, hi, 0x31)); // pairs 4..7
    }
#else
    for (int i = 0; i < 16; ++i) {
        wp[i].score = bip[i];
        wp[i].id = mp[i];
    }
#endif
}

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
    if (!params.hnsw_seed || !hasHnswUpper() || params.scan_reorder > 0) {
        if (rpq_deferred_) ensureRpqLoaded();
        ensureClusterTables();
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
    if (params.beam_mode == BeamMode::RaBitQ && hasRaBitQ()) [[unlikely]] {
        searchRaBitQImpl(query, qdim, params, ctx, acquire_graph_lock, flat_ids, flat_dists);
        return;
    }
    if (disk_raw_store_ && raw_flat_.empty()) {
        std::vector<float> qv(query, query + qdim);
        auto res = searchDiskRerank(qv, params, ctx);
        write_flat_topk(res, k, flat_ids, flat_dists);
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

    // Partition-scan search mode (ScanTier.cpp). Bypasses the graph beam
    // entirely — centroid route → gpq4 LUT16 dist-mode scan → dynamic-ε top-N → fp16 rerank.
    if (params.scan_reorder > 0 && rpq_deferred_) [[unlikely]]
        ensureRpqLoaded();
    if (params.scan_reorder > 0 && has_routing_pq_ && !routing_pq_codes_.empty() && !routing_pq_codebook_.empty() &&
        !raw_flat_.empty()) {
        std::vector<float> tmpq(query, query + qdim);
        ctx.final_results = searchScanTier(tmpq, params, ctx);
        write_flat_topk(ctx.final_results, k, flat_ids, flat_dists);
        return;
    }

    const bool sq4u_requested =
        (params.beam_mode == BeamMode::SQ4U || (params.beam_mode == BeamMode::Auto && params.sq4u));
    const bool want_sq4u = sq4u_requested && hasSQ4U();

    if (!raw_flat_.empty() && params.perdim_sq8 && !want_sq4u && params.hnsw_seed && hasHnswUpper() && is_angular_ &&
        !is_inner_product_ && !graph_->hasTombstones() && !graph_->hasAnyOverflow() &&
        (params.beam_mode == BeamMode::FP16 || params.beam_mode == BeamMode::Auto) && params.scan_reorder <= 0 &&
        params.rerank_factor >= 0 && params.max_visits <= 0) {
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
         (sq4u_stride_ > 128 && sq4u_stride_ <= 1024 && (sq4u_stride_ % 64 == 0)));
    if (want_sq4u && params.hnsw_seed && hasHnswUpper() && !is_inner_product_ && !ctx.sq4u_trace &&
        !graph_->hasTombstones() && !graph_->hasAnyOverflow() && !upper_has_tombstones_ && rerank_factor >= 0 &&
        params.max_visits <= 0 && params.scan_reorder <= 0 && hasRawStore() && sq4u_stride_ok) {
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
    ctx.probe_dists.clear();
    ctx.probe_clusters.clear();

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
    if (!hnsw_seed_active || params.scan_reorder > 0) [[unlikely]] {
        if (rpq_deferred_) ensureRpqLoaded();
    }
    const bool has_rpq = hasRoutingPQ();
    const bool pf2hop_active = params.pf2hop && hnsw_seed_active;
    uint64_t n_pf2hop = 0;
    uint64_t n_sq4u = 0, n_sq4u_beam = 0, n_sq4u_tomb = 0;
    const bool skip_fp16_rpq = hnsw_seed_active && use_fp16_beam;
    const bool may_skip_qrot_sq4u = want_sq4u && hnsw_seed_active && has_sq4u_proj_ && (d_eff_ >= 128);

    // --- Phase 1: Query setup ---
    const size_t qpad_dim = std::max<size_t>(static_cast<size_t>(D),
                                             rpq_raw_space_ ? static_cast<size_t>(routingPQM()) * routingPQDSub() : 0u);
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
    if (!skip_fp16_rpq && !may_skip_qrot_sq4u) {
        ctx.q_rot.resize(static_cast<size_t>(D));
        srht_->apply(q_ptr, ctx.q_rot.data());
        did_qrot = true;
    }

    // --- Phase 2: Coarse cluster routing ---
    const int n_cluster_probe = hnsw_seed_active ? 0 : [&]() -> int {
        if (params.n_cluster_probe > 4) return params.n_cluster_probe;
        if (!kmeans_) return params.n_cluster_probe;
        const uint32_t K = kmeans_->num_clusters();
        if (K < 64) return params.n_cluster_probe;
        const int S = static_cast<int>(std::lround(std::sqrt(static_cast<double>(K))));
        return std::min(S, 32); // clamp to nearest_2level's MAXP=32
    }();
    uint32_t active_cid = (hnsw_seed_active || !kmeans_) ? 0u
                          : is_inner_product_            ? kmeans_->nearest_ip_fp16(ctx.q_rot.data())
                          : has_rpq                      ? kmeans_->nearest_2level(ctx.q_rot.data(), n_cluster_probe)
                                                         : kmeans_->nearest_public(ctx.q_rot.data());
    const uint32_t initial_cid = active_cid;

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
            std::fprintf(stderr, "[arcflare] hnsw_seed requested but not applicable (%s); using legacy seeding\n",
                         !hasHnswUpper() ? "index has no mt_hnsw_upper.bin section"
                                         : "needs beam_mode=fp16/sq4u + RoutingPQ");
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
                         !hnsw_seed_active ? "needs an active hnsw_seed + RoutingPQ"
                                           : "index has no SQ4U store (buildSQ4U / mt_sq4u.bin)");
    }

    if (!hnsw_seed_active) ensureClusterTables();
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
                                (sq4u_stride_ <= 128) && !sq4u_nbr_blocks_.empty();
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

    // --- Phase 5: Build routing LUT (when cluster seeding uses RoutingPQ) ---
    float q_ns_batch = 0.f;
    const bool use_dist_lut = has_rpq && !is_inner_product_;
    if (has_rpq && !skip_fp16_rpq && !sq4u_active) {
        ctx.batch_ip.resize((size_t)routingPQM() * ROUTING_PQ_K);
        q_ns_batch = buildGlobalLUT16FromPrepared(q_ptr, ctx.q_rot.data(), ctx.batch_lut, ctx, ctx.batch_ip.data(),
                                                  use_dist_lut, false);
    }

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
    auto coarse_dist = [&](uint32_t id) -> float {
        if (use_dist_lut) return routingPQDistL2(id, ctx.batch_ip.data());
        return routingPQDist(id, ctx.batch_ip.data(), q_ns_batch);
    };

    const int N_CLUSTER_SEEDS = (params.n_cluster_seeds > 0) ? params.n_cluster_seeds : prop_.n_cluster_seeds;
    const bool batch_angular = is_angular_ && has_rpq;
    const int angular_default = batch_angular ? n_cluster_probe : 20;
    const int n_probe = (params.n_probe > 0) ? params.n_probe : (is_angular_ ? angular_default : 3);

    // --- Phase 7: Seeding ---
    const bool graph_entry = (params.n_probe < 0) && has_rpq;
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
    if (graph_entry) {
        auto& scored = ctx.scored;
        scored.clear();
        for (uint32_t ep : entry_points_) {
            if (ep >= N || graph_->isTombstone(ep)) continue;
            scored.push_back({coarse_dist(ep), ep});
        }
        if (scored.empty() && N > 0) scored.push_back({coarse_dist(0u), 0u});
        std::sort(scored.begin(), scored.end(),
                  [](const SeedScore& a, const SeedScore& b) { return a.score < b.score; });
        for (const auto& s : scored) {
            if (is_visited(s.id)) continue;
            mark_visited(s.id);
            lp.insert(s.id, s.score);
        }
        goto seeds_done;
    }
    {
        auto& probe_clusters = ctx.probe_clusters;
        probe_clusters.clear();
        // Exact top-n_probe clusters via exhaustive fp16 centroid scan.
        // For K=256 this is ~2μs but guarantees truly nearest clusters,
        // avoiding coverage gaps from "neighbors of initial_cid" expansion.
        if (has_rpq && n_probe > 1 && kmeans_ && kmeans_->num_clusters() >= static_cast<uint32_t>(n_probe)) {
            probe_clusters.resize(static_cast<size_t>(n_probe));
            // Only populate probe_dists when adaptive_probe_ratio is active.
            float* pd_out = nullptr;
            if (params.adaptive_probe_ratio > 0.0f) {
                auto& probe_dists = ctx.probe_dists;
                probe_dists.resize(static_cast<size_t>(n_probe));
                pd_out = probe_dists.data();
            } else {
                ctx.probe_dists.clear();
            }
            if (is_inner_product_)
                kmeans_->nearest_n_ip_fp16(ctx.q_rot.data(), n_probe, probe_clusters.data(), pd_out);
            else
                kmeans_->nearest_n_fp16(ctx.q_rot.data(), n_probe, probe_clusters.data(), pd_out);
        } else {
            probe_clusters.push_back(initial_cid);
            if (initial_cid < cluster_neighbors_.size()) {
                for (uint32_t c2 : cluster_neighbors_[initial_cid]) {
                    if (static_cast<int>(probe_clusters.size()) >= n_probe) break;
                    probe_clusters.push_back(c2);
                }
            }
        }

        // Adaptive n_probe: trim tail probe clusters whose centroid distance exceeds
        // dist[0] * (1 + adaptive_probe_ratio).  Only active when probe_dists was
        // populated (has_rpq && n_probe > 1) and ratio > 0.
        if (params.adaptive_probe_ratio > 0.0f && !ctx.probe_dists.empty() && probe_clusters.size() > 1 &&
            !(is_inner_product_ && ctx.probe_dists[0] <= 0.f)) {
            const float* pd = ctx.probe_dists.data();
            const float threshold = pd[0] * (1.0f + params.adaptive_probe_ratio);
            size_t keep = 1;
            while (keep < probe_clusters.size() && keep < ctx.probe_dists.size() && pd[keep] <= threshold) ++keep;
            if (keep < probe_clusters.size()) probe_clusters.resize(keep);
        }

        auto& scored = ctx.scored;
        scored.clear();
        {
            const uint32_t K_clust_pre = kmeans_ ? kmeans_->num_clusters() : 0;
            const size_t avg_sz_pre = (N > 0 && K_clust_pre > 0) ? N / static_cast<size_t>(K_clust_pre) : 200;
            const size_t need = static_cast<size_t>(n_probe) * avg_sz_pre;
            if (scored.capacity() < need) scored.reserve(need);
        }

        // Pre-compute block byte size for probe-to-probe prefetch.
        const int rpq_blk_bytes_pf = ((routingPQM() + 1) / 2) * 16;
        const size_t n_probes_outer = probe_clusters.size();
        // Adaptive seed selection: skip the per-cluster nth_element cap when it is redundant.
        // The global RoutingPQ presort below culls seeds to lp_ef*presort_seed_mult before the
        // fp16 rescore. When per-cluster capping would still leave more seeds than that
        // (n_probe*N_CLUSTER_SEEDS >= presort_cap), the presort re-culls to the same count
        // regardless, so the per-cluster nth_element — O(sum of cluster sizes), the dominant
        // scan cost on high-n_probe angular workloads (e.g. GloVe: 128 probes x ~1155) — is
        // pure overhead. Emit every member straight into `scored` and let one global
        // nth_element select. When the cap actually shrinks the seed set below presort_cap
        // (low-n_probe L2, e.g. SIFT graft), keep it so the fp16 rescore stays small.
        const bool global_presort_active = use_fp16_beam && params.presort_seed_mult > 0;
        const size_t presort_cap_est = static_cast<size_t>(lp_ef) * static_cast<size_t>(params.presort_seed_mult);
        const bool prefer_single_global =
            global_presort_active &&
            static_cast<size_t>(n_probe) * static_cast<size_t>(N_CLUSTER_SEEDS) >= presort_cap_est;
        // Single-global emits every probed member into `scored`, so reserve the exact
        // total up front. The avg-based reserve above can undershoot when the probed
        // (nearest) clusters are denser than average, forcing a mid-loop reallocation —
        // which can fail under memory pressure. Summing the actual sizes is O(n_probe).
        if (prefer_single_global) {
            size_t sg_total = 0;
            for (uint32_t cid : probe_clusters)
                if (cid < cluster_members_.size()) sg_total += cluster_members_[cid].size();
            if (scored.capacity() < sg_total) scored.reserve(sg_total);
        }
        for (size_t pi_outer = 0; pi_outer < n_probes_outer; ++pi_outer) {
            const uint32_t cid_p = probe_clusters[pi_outer];
            // Prefetch next probe's leading cluster_local_blocks_ blocks into L2 to hide the
            // inter-probe cache-miss latency on the leading blocks of each new cluster.
            // Warm up 8 blocks (8KB for M=128) to cover the first 128 neighbors immediately.
            if (pi_outer + 1 < n_probes_outer) {
                const uint32_t next_cid = probe_clusters[pi_outer + 1];
                if (next_cid < cluster_local_blocks_.size() && !cluster_local_blocks_[next_cid].empty()) {
                    const uint8_t* nb = cluster_local_blocks_[next_cid].data();
                    const size_t nb_bytes = cluster_local_blocks_[next_cid].size();
                    static constexpr int N_WARM = 8;
                    for (int wi = 0; wi < N_WARM; ++wi) {
                        const size_t off = static_cast<size_t>(wi) * rpq_blk_bytes_pf;
                        if (off < nb_bytes) __builtin_prefetch(nb + off, 0, 1);
                    }
                }
            }
            if (cid_p >= cluster_members_.size()) continue;
            const auto& members = cluster_members_[cid_p];
            if (members.empty()) continue;

            const int cap_mbrs = params.cap_cluster_members;
            const size_t take =
                is_angular_ ? members.size()
                            : (cap_mbrs > 0 ? std::min(members.size(), static_cast<size_t>(cap_mbrs)) : members.size());
            const bool l2_batch_topk = take > static_cast<size_t>(N_CLUSTER_SEEDS);
            if (has_rpq && !use_dist_lut) {
                for (size_t mi = 0; mi < take; ++mi)
                    if (members[mi] < N) __builtin_prefetch(&routing_pq_norm_sq_[members[mi]], 0, 1);
            }
            const bool stage_topk = !prefer_single_global && l2_batch_topk;
            auto& clus_buf = ctx.clus_buf;
            if (stage_topk) {
                clus_buf.clear();
                clus_buf.reserve(take);
            }
            // Fast path: batch vpshufb seeding using cluster-local packed blocks.
            // Scores 16 nodes per vpshufb pass instead of one random-access scalar loop.
            // Requires dist_lut mode (ctx.batch_lut populated) and prebuilt local blocks.
            const bool use_local_batch = has_rpq && use_dist_lut && cid_p < cluster_local_blocks_.size() &&
                                         !cluster_local_blocks_[cid_p].empty();
            if (use_local_batch) {
                const int M_rpq = routingPQM();
                const int blk_bytes_rpq = ((M_rpq + 1) / 2) * 16;
                const auto& local_blocks = cluster_local_blocks_[cid_p];
                const int n_blocks = static_cast<int>((take + 15) / 16);
                float bip0[16], bip1[16], bip2[16], bip3[16];
                const RoutingPQLUT* seed_lut = &ctx.batch_lut;
                // Process blocks in groups of 4 to maximise MLP and LUT broadcast reuse.
                // PF_DIST=12: for M=128 (1KB/block), 12 blocks ahead ≈ 3-4 DRAM latencies on next-gen machines.
                static constexpr int PF_DIST = 12;
                const uint8_t* base_ptr = local_blocks.data();
                // Emit fast path: when the graph carries no tombstones, every cluster
                // member is a valid seed (ids < N by construction, none removed), so we
                // pre-size the destination once and write {score,id} pairs branch-free via
                // af_emit16 — eliminating the per-element bounds/tombstone tests and the
                // push_back bookkeeping that dominate this scan. Tombstoned indices fall
                // back to the checked scalar emit.
                const bool fast_emit = !graph_->hasTombstones();
                std::vector<SeedScore>& out_buf = stage_topk ? clus_buf : scored;
                SeedScore* wp = nullptr;
                if (fast_emit) {
                    const size_t emit_base = out_buf.size();
                    out_buf.resize(emit_base + take);
                    wp = out_buf.data() + emit_base;
                }
                auto emit_block = [&](const float* bip, int bi) __attribute__((always_inline)) {
                    const int cnt = std::min(16, static_cast<int>(take) - bi * 16);
                    if (cnt <= 0) return;
                    const uint32_t* mp = members.data() + static_cast<size_t>(bi) * 16;
                    if (fast_emit) {
                        if (cnt == 16) {
                            af_emit16(wp, bip, mp);
                            wp += 16;
                        } else
                            for (int i = 0; i < cnt; ++i) {
                                wp->score = bip[i];
                                wp->id = mp[i];
                                ++wp;
                            }
                    } else {
                        for (int i = 0; i < cnt; ++i) {
                            uint32_t ep = mp[i];
                            if (ep >= N || graph_->isTombstone(ep)) continue;
                            out_buf.push_back({bip[i], ep});
                        }
                    }
                };
                int b = 0;
                // 4-block loop
                for (; b + 3 < n_blocks; b += 4) {
                    for (int k = 0; k < 4; ++k) {
                        if (b + PF_DIST + k < n_blocks) {
                            const uint8_t* pf = base_ptr + static_cast<size_t>(b + PF_DIST + k) * blk_bytes_rpq;
                            __builtin_prefetch(pf, 0, 1);
                            __builtin_prefetch(pf + 512, 0, 1);
                        }
                    }
                    gpq4_batch_ip_4block(base_ptr + static_cast<size_t>(b) * blk_bytes_rpq,
                                         base_ptr + static_cast<size_t>(b + 1) * blk_bytes_rpq,
                                         base_ptr + static_cast<size_t>(b + 2) * blk_bytes_rpq,
                                         base_ptr + static_cast<size_t>(b + 3) * blk_bytes_rpq, *seed_lut, bip0, bip1,
                                         bip2, bip3);
                    emit_block(bip0, b);
                    emit_block(bip1, b + 1);
                    emit_block(bip2, b + 2);
                    emit_block(bip3, b + 3);
                }
                // 2-block tail
                for (; b + 1 < n_blocks; b += 2) {
                    if (b + PF_DIST < n_blocks) {
                        const uint8_t* pf = base_ptr + static_cast<size_t>(b + PF_DIST) * blk_bytes_rpq;
                        __builtin_prefetch(pf, 0, 1);
                        __builtin_prefetch(pf + 512, 0, 1);
                    }
                    if (b + PF_DIST + 1 < n_blocks) {
                        const uint8_t* pf = base_ptr + static_cast<size_t>(b + PF_DIST + 1) * blk_bytes_rpq;
                        __builtin_prefetch(pf, 0, 1);
                        __builtin_prefetch(pf + 512, 0, 1);
                    }
                    gpq4_batch_ip_2block(base_ptr + static_cast<size_t>(b) * blk_bytes_rpq,
                                         base_ptr + static_cast<size_t>(b + 1) * blk_bytes_rpq, *seed_lut, bip0, bip1);
                    emit_block(bip0, b);
                    emit_block(bip1, b + 1);
                }
                // 1-block tail
                if (b < n_blocks) {
                    if (b + PF_DIST < n_blocks) {
                        const uint8_t* pf = base_ptr + static_cast<size_t>(b + PF_DIST) * blk_bytes_rpq;
                        __builtin_prefetch(pf, 0, 1);
                        __builtin_prefetch(pf + 512, 0, 1);
                    }
                    gpq4_batch_ip(base_ptr + static_cast<size_t>(b) * blk_bytes_rpq, *seed_lut, bip0);
                    emit_block(bip0, b);
                }
            } else {
                for (size_t mi = 0; mi < take; ++mi) {
                    uint32_t ep = members[mi];
                    if (ep >= N || graph_->isTombstone(ep)) continue;
                    float d_approx;
                    if (has_rpq) {
                        d_approx = coarse_dist(ep);
                    } else if (use_fp16_beam && static_cast<size_t>(ep) * Draw + Draw <= raw_flat_.size()) {
                        d_approx = eval_raw_1x(ep);
                    } else {
                        d_approx = 0.0f;
                    }
                    (stage_topk ? clus_buf : scored).push_back({d_approx, ep});
                }
            }
            if (stage_topk) {
                const int topk_limit = N_CLUSTER_SEEDS;
                if (clus_buf.size() > static_cast<size_t>(topk_limit)) {
                    std::nth_element(clus_buf.begin(), clus_buf.begin() + topk_limit, clus_buf.end(),
                                     [](const SeedScore& a, const SeedScore& b) { return a.score < b.score; });
                    clus_buf.resize(static_cast<size_t>(topk_limit));
                }
                scored.insert(scored.end(), clus_buf.begin(), clus_buf.end());
            }
        }

        // Seed pre-filter: cull seeds to top (lp_ef × presort_seed_mult)
        if (use_fp16_beam && params.presort_seed_mult > 0 && !scored.empty()) {
            const size_t presort_cap = static_cast<size_t>(lp_ef) * static_cast<size_t>(params.presort_seed_mult);
            const size_t n_sc = scored.size();
            const auto seed_lt = [](const SeedScore& a, const SeedScore& b) { return a.score < b.score; };
            if (n_sc > presort_cap * 4) {
                // Large scan (single-global seed path): a full nth_element over
                // n_sc entries is the dominant presort cost (GloVe np=128:
                // 148k entries, ~875us). Estimate the cap-quantile threshold
                // from a 2048-point strided sample, compact in one predictable
                // pass, then exact-select within the survivors.
                //
                // Keep the 1.3x overshoot at large cap without letting small samples keep too many candidates
                // w < cap survivors, losing recall (WS-1: sift np48 exact 0.7792 vs 0.7749
                // = +0.0043). The undershoot is a SAMPLE-VARIANCE effect: when the target
                // sample rank `srank` is tiny (small cap relative to n_sc), the quantile
                // estimate from a handful of order statistics is noisy and biases low.
                // Keep the 1.3x overshoot at large cap (robust against sample variance)
                // estimate, unchanged) but bump it to 2.0x ONLY when the config is
                // undershoot-prone — i.e. when the 1.3x target sample rank is tiny
                // (< B2_SMALL_SRANK), the small-cap / low-recall regime where a handful of
                // order statistics gives a noisy, low-biased quantile that keeps w < cap
                // seeds and loses recall (WS-1: sift np48 0.7749 vs exact 0.7792). At 2.0x
                // the survivor count lands just above cap there (measured w~1.3x cap on sift
                // np48 → cheap nth_element, EXACT top-cap: +0.0035 recall @ −1.5% QPS),
                // while large-cap workloads (glove np128, srank~117) stay on the 1.3x path
                // byte-for-byte — 0% regression (measured 405→405 QPS, recall identical).
                constexpr size_t PRESORT_SAMPLE = 2048;
                constexpr size_t B2_SMALL_SRANK = 32;
                float smp[PRESORT_SAMPLE];
                const size_t stride = n_sc / PRESORT_SAMPLE;
                for (size_t i = 0; i < PRESORT_SAMPLE; ++i) smp[i] = scored[i * stride].score;
                const size_t srank13 =
                    static_cast<size_t>((double)presort_cap / (double)n_sc * 1.3 * (double)PRESORT_SAMPLE);
                const double overshoot = (srank13 < B2_SMALL_SRANK) ? 2.0 : 1.3;
                const size_t srank =
                    std::min(PRESORT_SAMPLE - 1, static_cast<size_t>((double)presort_cap / (double)n_sc * overshoot *
                                                                     (double)PRESORT_SAMPLE));
                std::nth_element(smp, smp + srank, smp + PRESORT_SAMPLE);
                const float thr = smp[srank];
                size_t w = 0;
                for (size_t i = 0; i < n_sc; ++i)
                    if (scored[i].score <= thr) scored[w++] = scored[i];
                if (w > presort_cap) {
                    std::nth_element(scored.begin(), scored.begin() + static_cast<ptrdiff_t>(presort_cap),
                                     scored.begin() + static_cast<ptrdiff_t>(w), seed_lt);
                    scored.resize(presort_cap);
                } else {
                    // Residual undershoot: keep the w survivors (rare at 2.0x overshoot).
                    scored.resize(w);
                }
            } else if (n_sc > presort_cap) {
                std::nth_element(scored.begin(), scored.begin() + static_cast<ptrdiff_t>(presort_cap), scored.end(),
                                 seed_lt);
                scored.resize(presort_cap);
            }
        }

        if (scored.empty()) {
            for (uint32_t ep : entry_points_) {
                if (ep < N && !graph_->isTombstone(ep)) {
                    scored.push_back({std::numeric_limits<float>::infinity(), ep});
                }
            }
        }

        if (!use_fp16_beam) {
            std::sort(scored.begin(), scored.end(),
                      [](const SeedScore& a, const SeedScore& b) { return a.score < b.score; });
        }

        if (use_fp16_beam) {
            if (!raw_flat_.empty()) {
                const size_t ns = scored.size();
                constexpr int SEED_PFAH = 16;
                const int n_cl_s = (Draw * 2 + 63) / 64;
                auto pf_seed = [&](size_t idx) __attribute__((always_inline)) {
                    if (idx >= ns) return;
                    uint32_t pid = scored[idx].id;
                    if (pid < static_cast<uint32_t>(N) && static_cast<size_t>(pid) * Draw + Draw <= raw_flat_.size()) {
                        const uint16_t* pp = raw_flat_.data() + static_cast<size_t>(pid) * Draw;
                        for (int cl = 0; cl < n_cl_s; ++cl) __builtin_prefetch(pp + 32 * cl, 0, 1);
                    }
                };
                for (int pf = 0; pf < SEED_PFAH; ++pf) pf_seed(pf);
                size_t ni = 0;
                float bd[8];
                for (; ni + 8 <= ns; ni += 8) {
                    for (int k = 0; k < 8; ++k) pf_seed(ni + SEED_PFAH + k);
                    if (scored[ni].id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(scored[ni].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni + 1].id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(scored[ni + 1].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni + 2].id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(scored[ni + 2].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni + 3].id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(scored[ni + 3].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni + 4].id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(scored[ni + 4].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni + 5].id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(scored[ni + 5].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni + 6].id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(scored[ni + 6].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni + 7].id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(scored[ni + 7].id) * Draw + Draw <= raw_flat_.size()) {
                        eval_fp16_8x(q_ptr, raw_flat_.data() + static_cast<size_t>(scored[ni].id) * Draw,
                                     raw_flat_.data() + static_cast<size_t>(scored[ni + 1].id) * Draw,
                                     raw_flat_.data() + static_cast<size_t>(scored[ni + 2].id) * Draw,
                                     raw_flat_.data() + static_cast<size_t>(scored[ni + 3].id) * Draw,
                                     raw_flat_.data() + static_cast<size_t>(scored[ni + 4].id) * Draw,
                                     raw_flat_.data() + static_cast<size_t>(scored[ni + 5].id) * Draw,
                                     raw_flat_.data() + static_cast<size_t>(scored[ni + 6].id) * Draw,
                                     raw_flat_.data() + static_cast<size_t>(scored[ni + 7].id) * Draw, Draw, bd);
                        for (int k = 0; k < 8; ++k) scored[ni + k].score = bd[k];
                    } else {
                        for (int k = 0; k < 8; ++k) {
                            auto& s = scored[ni + k];
                            if (s.id < static_cast<uint32_t>(N) &&
                                static_cast<size_t>(s.id) * Draw + Draw <= raw_flat_.size()) {
                                s.score =
                                    eval_fp16_1x(q_ptr, raw_flat_.data() + static_cast<size_t>(s.id) * Draw, Draw);
                            }
                        }
                    }
                }
                for (; ni + 4 <= ns; ni += 4) {
                    for (int k = 0; k < 4; ++k) pf_seed(ni + SEED_PFAH + k);
                    if (scored[ni].id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(scored[ni].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni + 1].id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(scored[ni + 1].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni + 2].id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(scored[ni + 2].id) * Draw + Draw <= raw_flat_.size() &&
                        scored[ni + 3].id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(scored[ni + 3].id) * Draw + Draw <= raw_flat_.size()) {
                        eval_fp16_4x(q_ptr, raw_flat_.data() + static_cast<size_t>(scored[ni].id) * Draw,
                                     raw_flat_.data() + static_cast<size_t>(scored[ni + 1].id) * Draw,
                                     raw_flat_.data() + static_cast<size_t>(scored[ni + 2].id) * Draw,
                                     raw_flat_.data() + static_cast<size_t>(scored[ni + 3].id) * Draw, Draw, bd);
                        scored[ni].score = bd[0];
                        scored[ni + 1].score = bd[1];
                        scored[ni + 2].score = bd[2];
                        scored[ni + 3].score = bd[3];
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            auto& s = scored[ni + k];
                            if (s.id < static_cast<uint32_t>(N) &&
                                static_cast<size_t>(s.id) * Draw + Draw <= raw_flat_.size()) {
                                s.score =
                                    eval_fp16_1x(q_ptr, raw_flat_.data() + static_cast<size_t>(s.id) * Draw, Draw);
                            }
                        }
                    }
                }
                for (; ni < ns; ++ni) {
                    auto& s = scored[ni];
                    if (s.id < static_cast<uint32_t>(N) &&
                        static_cast<size_t>(s.id) * Draw + Draw <= raw_flat_.size()) {
                        s.score = eval_fp16_1x(q_ptr, raw_flat_.data() + static_cast<size_t>(s.id) * Draw, Draw);
                    }
                }
                const size_t ns_s = scored.size();
                const size_t top_k = static_cast<size_t>(lp_ef) * 4;
                if (ns_s > top_k) {
                    std::partial_sort(scored.begin(), scored.begin() + static_cast<ptrdiff_t>(top_k), scored.end(),
                                      [](const SeedScore& a, const SeedScore& b) { return a.score < b.score; });
                } else {
                    std::sort(scored.begin(), scored.end(),
                              [](const SeedScore& a, const SeedScore& b) { return a.score < b.score; });
                }
            }
        }

        for (const auto& s : scored) {
            if (is_visited(s.id)) continue;
            float d = s.score;
            if (!lp.insert(s.id, d)) break;
            mark_visited(s.id);
            graph_->prefetchOffset(s.id);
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
                    if (!use_fp16_beam && !sq4u_active && has_rpq) {
                        graph_->prefetchRoutingPQ(nxt);
                        if (const int64_t nxt2 = lp.next_unchecked_after(lp.cur_ + 1); nxt2 >= 0)
                            graph_->prefetchRoutingPQ(static_cast<uint32_t>(nxt2));
                    }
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

                if (has_rpq && graph_->hasRoutingPQ()) {
                    const uint8_t* blocks = graph_->rpqBlocks(x);
                    const uint32_t nblk = graph_->rpqNumBlocks(x);
                    if (!blocks || nblk == 0) continue;
                    graph_->prefetchRoutingPQ(x);
                    const size_t blk_bytes = graph_->rpqBlockBytes();
                    const SoAGraph::NeighborView csr_nbrs = graph_->getNeighbors(x);
                    const uint32_t* nbr_ids = csr_nbrs.data;
                    const size_t n_nbrs = csr_nbrs.size();
                    alignas(64) float bip0b[16], bip1b[16], bip2b[16], bip3b[16];
                    if (use_dist_lut) {
                        for (uint32_t pb = 1; pb < nblk; ++pb)
                            __builtin_prefetch(blocks + (size_t)pb * blk_bytes, 0, 0);
                        auto process_rpq_blocks = [&](uint32_t b_start, int nb,
                                                      float* const* bips) __attribute__((always_inline)) {
                            for (int bi = 0; bi < nb; ++bi) {
                                const uint32_t base = (b_start + bi) * 16u;
                                const uint32_t cnt = (uint32_t)std::min<size_t>(16, n_nbrs - base);
                                for (uint32_t pos = 0; pos < cnt; ++pos) {
                                    uint32_t u = nbr_ids[base + pos];
                                    if (u >= N) [[unlikely]]
                                        continue;
                                    if (has_tomb && graph_->isTombstone(u)) [[unlikely]]
                                        continue;
                                    if (is_visited(u)) continue;
                                    mark_visited(u);
                                    if (lp.insert(u, bips[bi][pos])) graph_->prefetchRoutingPQ(u);
                                }
                            }
                        };
                        uint32_t b = 0;
                        for (; b + 3 < nblk; b += 4) {
                            gpq4_batch_ip_4block(blocks + (size_t)b * blk_bytes, blocks + (size_t)(b + 1) * blk_bytes,
                                                 blocks + (size_t)(b + 2) * blk_bytes,
                                                 blocks + (size_t)(b + 3) * blk_bytes, ctx.batch_lut, bip0b, bip1b,
                                                 bip2b, bip3b);
                            float* bips[4] = {bip0b, bip1b, bip2b, bip3b};
                            process_rpq_blocks(b, 4, bips);
                        }
                        if (b + 1 < nblk) {
                            gpq4_batch_ip_2block(blocks + (size_t)b * blk_bytes, blocks + (size_t)(b + 1) * blk_bytes,
                                                 ctx.batch_lut, bip0b, bip1b);
                            float* bips[2] = {bip0b, bip1b};
                            process_rpq_blocks(b, 2, bips);
                            b += 2;
                        }
                        if (b < nblk) {
                            gpq4_batch_ip(blocks + (size_t)b * blk_bytes, ctx.batch_lut, bip0b);
                            float* bips[1] = {bip0b};
                            process_rpq_blocks(b, 1, bips);
                        }
                    } else {
                        const bool fused = graph_->rpqFusedNorm();
                        if (!fused) {
                            for (size_t ni = 0; ni < n_nbrs; ++ni) {
                                uint32_t u = nbr_ids[ni];
                                if (u < N) __builtin_prefetch(&routing_pq_norm_sq_[u], 0, 1);
                            }
                        }
                        for (uint32_t pb = 1; pb < nblk; ++pb)
                            __builtin_prefetch(blocks + (size_t)pb * blk_bytes, 0, 0);
                        auto process_rpq_blocks_l2 = [&](uint32_t b_start, int nb,
                                                         float* const* bips) __attribute__((always_inline)) {
                            for (int bi = 0; bi < nb; ++bi) {
                                const uint32_t base = (b_start + bi) * 16u;
                                const uint32_t cnt = (uint32_t)std::min<size_t>(16, n_nbrs - base);
                                for (uint32_t pos = 0; pos < cnt; ++pos) {
                                    uint32_t u = nbr_ids[base + pos];
                                    if (u >= N || graph_->isTombstone(u)) continue;
                                    if (is_visited(u)) continue;
                                    mark_visited(u);
                                    float d_u =
                                        is_inner_product_
                                            ? -bips[bi][pos]
                                            : (q_ns_batch +
                                               (fused ? graph_->rpqBlockNorm(
                                                            blocks + (size_t)(b_start + bi) * blk_bytes, (int)pos)
                                                      : routing_pq_norm_sq_[u]) -
                                               2.0f * bips[bi][pos]);
                                    if (lp.insert(u, d_u)) graph_->prefetchRoutingPQ(u);
                                }
                            }
                        };
                        uint32_t b = 0;
                        for (; b + 3 < nblk; b += 4) {
                            gpq4_batch_ip_4block(blocks + (size_t)b * blk_bytes, blocks + (size_t)(b + 1) * blk_bytes,
                                                 blocks + (size_t)(b + 2) * blk_bytes,
                                                 blocks + (size_t)(b + 3) * blk_bytes, ctx.batch_lut, bip0b, bip1b,
                                                 bip2b, bip3b);
                            float* bips[4] = {bip0b, bip1b, bip2b, bip3b};
                            process_rpq_blocks_l2(b, 4, bips);
                        }
                        if (b + 1 < nblk) {
                            gpq4_batch_ip_2block(blocks + (size_t)b * blk_bytes, blocks + (size_t)(b + 1) * blk_bytes,
                                                 ctx.batch_lut, bip0b, bip1b);
                            float* bips[2] = {bip0b, bip1b};
                            process_rpq_blocks_l2(b, 2, bips);
                            b += 2;
                        }
                        if (b < nblk) {
                            gpq4_batch_ip(blocks + (size_t)b * blk_bytes, ctx.batch_lut, bip0b);
                            float* bips[1] = {bip0b};
                            process_rpq_blocks_l2(b, 1, bips);
                        }
                    }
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
            } else if (has_rpq) {
                d_u = coarse_dist(u);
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
