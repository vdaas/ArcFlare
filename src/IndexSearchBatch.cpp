#include "IndexSearchInternal.hpp"

namespace ArcFlare {

// ---------------------------------------------------------------------------
// searchBatch (injected SearchParameters overload)
// ---------------------------------------------------------------------------
template <class FlushFn> static void dispatch_scantier_chunks(int nq_tot, int nt, FlushFn&& flush_chunk) {
#ifdef _OPENMP
    if (nq_tot / 8 >= nt) {
#pragma omp parallel num_threads(nt)
        {
            const int tid = omp_get_thread_num();
            const int nth = omp_get_num_threads();
            const int start = static_cast<int>((static_cast<int64_t>(tid) * nq_tot) / nth);
            const int end = static_cast<int>((static_cast<int64_t>(tid + 1) * nq_tot) / nth);
            const int n = end - start;
            if (n > 0) {
                std::vector<SearchContext>& ctxs = get_tl_batch_ctxs(static_cast<size_t>(n));
                std::vector<const float*> qptrs(static_cast<size_t>(n));
                std::vector<std::vector<SearchResult>> chunk_out(static_cast<size_t>(n));
                flush_chunk(start, n, ctxs, qptrs, chunk_out);
            }
        }
        return;
    }
#endif
    const int per_t = (nq_tot + nt - 1) / std::max(1, nt);
    const int kChunk = std::max(8, std::min(128, per_t));
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
    {
        std::vector<SearchContext>& ctxs = get_tl_batch_ctxs(static_cast<size_t>(kChunk));
        std::vector<const float*> qptrs(static_cast<size_t>(kChunk));
        std::vector<std::vector<SearchResult>> chunk_out(static_cast<size_t>(kChunk));
#pragma omp for schedule(dynamic, 1)
        for (int base = 0; base < nq_tot; base += kChunk)
            flush_chunk(base, std::min(kChunk, nq_tot - base), ctxs, qptrs, chunk_out);
    }
#else
    std::vector<SearchContext>& ctxs = get_tl_batch_ctxs(static_cast<size_t>(kChunk));
    std::vector<const float*> qptrs(static_cast<size_t>(kChunk));
    std::vector<std::vector<SearchResult>> chunk_out(static_cast<size_t>(kChunk));
    for (int base = 0; base < nq_tot; base += kChunk)
        flush_chunk(base, std::min(kChunk, nq_tot - base), ctxs, qptrs, chunk_out);
#endif
}

std::vector<std::vector<SearchResult>> ArcFlareIndex::searchBatch(const std::vector<std::vector<float>>& queries,
                                                                  const SearchParameters& params, int n_threads) const {
    const int nq = static_cast<int>(queries.size());
    std::vector<std::vector<SearchResult>> out(static_cast<size_t>(nq));
    if (nq == 0) return out;

    const int nt = resolveSearchThreads(n_threads);

    std::shared_lock<std::shared_mutex> batch_lock;
    if (graph_ && !graph_->hasPagedAdj()) {
        graph_->yieldToWriters();
        batch_lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
    }

    if (needsRpqLoad(params)) {
        ensureRpqLoaded();
    }
    const bool has_rpq_codes = has_routing_pq_ && !routing_pq_codes_.empty() && !routing_pq_codebook_.empty();
    const bool scan_mode = params.scan_reorder > 0 && has_rpq_codes && !raw_flat_.empty();
    if (scan_mode) {
#if defined(__AVX2__) && defined(_OPENMP)
        const bool use_global = should_use_scan_global(params.n_probe);
        if (use_global && nt >= 4 && nq >= 256) {
            searchScanTierBatchGlobal(queries, params, nt, out);
            return out;
        }
#endif
        dispatch_scantier_chunks(
            nq, nt,
            [&](int base, int n, std::vector<SearchContext>& ctxs, std::vector<const float*>& qptrs,
                std::vector<std::vector<SearchResult>>& chunk_out) {
                for (int i = 0; i < n; ++i)
                    qptrs[static_cast<size_t>(i)] = queries[static_cast<size_t>(base + i)].data();
                searchScanTierBatch(qptrs, n, params, ctxs, chunk_out);
                for (int i = 0; i < n; ++i)
                    out[static_cast<size_t>(base + i)] = std::move(chunk_out[static_cast<size_t>(i)]);
            });
        return out;
    }

    // Beam path: dispatches uniform queries to interleaved searchBatchFlat(), or falls back
    // to per-query OpenMP loop with one SearchContext per worker thread.
    if (!has_multi_tier_) throw std::runtime_error("search: call buildMultiTier() first");
    if (nq >= 4 && params.k > 0 && (!graph_ || !graph_->hasPagedAdj())) {
        const size_t dim0 = queries[0].size();
        bool uniform = (dim0 >= static_cast<size_t>(prop_.dimension));
        for (int qi = 1; qi < nq && uniform; ++qi)
            if (queries[static_cast<size_t>(qi)].size() != dim0) uniform = false;
        if (uniform) {
            if (batch_lock.owns_lock()) batch_lock.unlock();
            std::vector<float> flat_q(static_cast<size_t>(nq) * dim0);
            for (int qi = 0; qi < nq; ++qi)
                std::memcpy(flat_q.data() + static_cast<size_t>(qi) * dim0, queries[static_cast<size_t>(qi)].data(),
                            dim0 * sizeof(float));
            const int k = params.k;
            std::vector<uint32_t> flat_ids(static_cast<size_t>(nq) * k, UINT32_MAX);
            std::vector<float> flat_dists(static_cast<size_t>(nq) * k, std::numeric_limits<float>::max());
            searchBatchFlat(flat_q.data(), nq, static_cast<int>(dim0), params, nt, flat_ids.data(), flat_dists.data());
            for (int qi = 0; qi < nq; ++qi) {
                auto& v = out[static_cast<size_t>(qi)];
                v.reserve(static_cast<size_t>(k));
                for (int j = 0; j < k; ++j) {
                    const uint32_t id = flat_ids[static_cast<size_t>(qi) * k + j];
                    if (id == UINT32_MAX) break;
                    const float d = flat_dists[static_cast<size_t>(qi) * k + j];
                    v.push_back({id, d, d});
                }
            }
            return out;
        }
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
    {
        SearchContextGuard ctx_guard(*ctx_pool_);
#pragma omp for schedule(dynamic, 32)
        for (int qi = 0; qi < nq; ++qi)
            out[static_cast<size_t>(qi)] = searchImpl(queries[static_cast<size_t>(qi)], params, *ctx_guard, false);
    }
#else
    SearchContextGuard ctx_guard(*ctx_pool_);
    for (int qi = 0; qi < nq; ++qi)
        out[static_cast<size_t>(qi)] = searchImpl(queries[static_cast<size_t>(qi)], params, *ctx_guard, false);
#endif
    return out;
}

template <int kTile> struct Sq4uBatchTile {
    std::vector<float, AlignedAlloc<float, 64>> preproj;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> qu8;
    alignas(64) std::array<uint8_t, kTile> qu8_ok{};
    alignas(64) std::array<int32_t, kTile> qu8_nsq{};
    alignas(64) std::array<int32_t, kTile> qu8_sum128{};
    alignas(64) std::array<int, kTile> qu8_dpad{};

    [[gnu::always_inline]] void init(bool can_preproj, int sq4u_dim, bool prequant_u8, int raw_u8_dpad) {
        if (can_preproj) preproj.resize(static_cast<size_t>(kTile) * sq4u_dim);
        if (prequant_u8) qu8.resize(static_cast<size_t>(kTile) * raw_u8_dpad);
    }

    template <class ProjFn>
    [[gnu::always_inline]] void project(ProjFn&& proj_fn, const float* q_base, int b, int dim, bool prequant_u8) {
        proj_fn(q_base, b, dim, preproj.data(), prequant_u8 ? qu8.data() : nullptr,
                prequant_u8 ? qu8_ok.data() : nullptr, prequant_u8 ? qu8_nsq.data() : nullptr,
                prequant_u8 ? qu8_sum128.data() : nullptr, prequant_u8 ? qu8_dpad.data() : nullptr);
    }

    template <class PreQuantT>
    [[gnu::always_inline]] const PreQuantT* get_prequant(int bi, int raw_u8_dpad, PreQuantT& out) const noexcept {
        if (qu8_ok[bi] == 0) return nullptr;
        out.ptr = qu8.data() + static_cast<size_t>(bi) * raw_u8_dpad;
        out.nsq = qu8_nsq[bi];
        out.sum128 = qu8_sum128[bi];
        out.dpad_eff = qu8_dpad[bi];
        return &out;
    }
};

void ArcFlareIndex::searchBatchFlat(const float* queries, int nq, int dim, const SearchParameters& params,
                                    int n_threads, uint32_t* out_ids, float* out_dists) const {
    if (nq <= 0 || params.k <= 0) return;
    if (params.beam_mode == BeamMode::RaBitQ && hasRaBitQ()) [[unlikely]] {
        searchBatchRaBitQ(queries, nq, dim, params, n_threads, out_ids, out_dists);
        return;
    }
    if (graph_ && graph_->hasPagedAdj()) {
        if (!has_multi_tier_) throw std::runtime_error("searchBatchFlat: call buildMultiTier() first");
        if (dim < prop_.dimension) throw std::invalid_argument("searchBatchFlat: query dimension mismatch");
        const int k = params.k;
#ifdef _OPENMP
        const int nt = (n_threads > 0)                ? n_threads
                       : (prop_.n_search_threads > 0) ? prop_.n_search_threads
                                                      : omp_get_max_threads();
#pragma omp parallel num_threads(nt)
        {
            SearchContext& ctx = get_tl_batch_ctxs(1)[0];
#pragma omp for schedule(dynamic, 4)
            for (int q = 0; q < nq; ++q) {
                searchPagedImpl(queries + static_cast<size_t>(q) * dim, dim, params, ctx,
                                out_ids + static_cast<size_t>(q) * k,
                                out_dists ? (out_dists + static_cast<size_t>(q) * k) : nullptr);
            }
        }
#else
        SearchContext& ctx = get_tl_batch_ctxs(1)[0];
        for (int q = 0; q < nq; ++q) {
            searchPagedImpl(queries + static_cast<size_t>(q) * dim, dim, params, ctx,
                            out_ids + static_cast<size_t>(q) * k,
                            out_dists ? (out_dists + static_cast<size_t>(q) * k) : nullptr);
        }
#endif
        return;
    }
    std::shared_lock<std::shared_mutex> batch_lock;
    if (graph_) {
        graph_->yieldToWriters();
        batch_lock = std::shared_lock<std::shared_mutex>(graph_->mutex());
    }
    if (!has_multi_tier_) throw std::runtime_error("searchBatchFlat: call buildMultiTier() first");
    if (dim < prop_.dimension) throw std::invalid_argument("searchBatchFlat: query dimension mismatch");

    if (nq == 1) {
        const bool is_scan =
            (params.scan_reorder > 0) &&
            ((has_routing_pq_ && !routing_pq_codes_.empty() && !routing_pq_codebook_.empty() && !raw_flat_.empty()) ||
             needsRpqLoad(params));
        if (!is_scan) {
            SearchContext& ctx = get_tl_batch_ctxs(1)[0];
            searchImplFlat(queries, dim, params, ctx, false, out_ids, out_dists);
            return;
        }
    }

    const int nt = resolveSearchThreads(n_threads);
    const int k_out = params.k;

    if (needsRpqLoad(params)) {
        ensureRpqLoaded();
    }
    const bool has_rpq_codes = has_routing_pq_ && !routing_pq_codes_.empty() && !routing_pq_codebook_.empty();
    const bool scan_mode = params.scan_reorder > 0 && has_rpq_codes && !raw_flat_.empty();
    if (scan_mode) {
#if defined(__AVX2__) && defined(_OPENMP)
        const bool use_global = should_use_scan_global(params.n_probe);
        if (use_global && nt >= 4 && nq >= 256) {
            searchScanTierBatchGlobalFlat(queries, nq, dim, params, nt, out_ids, out_dists);
            return;
        }
#endif
        auto flush_scan_chunk = [&](int base, int n, std::vector<SearchContext>& ctxs, std::vector<const float*>& qptrs,
                                    std::vector<std::vector<SearchResult>>& chunk_out) {
            for (int i = 0; i < n; ++i) qptrs[static_cast<size_t>(i)] = queries + static_cast<size_t>(base + i) * dim;
            searchScanTierBatch(qptrs, n, params, ctxs, chunk_out);
            for (int i = 0; i < n; ++i) {
                write_flat_topk(chunk_out[static_cast<size_t>(i)], k_out,
                                out_ids + static_cast<size_t>(base + i) * k_out,
                                out_dists ? (out_dists + static_cast<size_t>(base + i) * k_out) : nullptr);
            }
        };
        dispatch_scantier_chunks(nq, nt, flush_scan_chunk);
        return;
    }

    const bool want_sq4u =
        (params.beam_mode == BeamMode::SQ4U || (params.beam_mode == BeamMode::Auto && params.sq4u)) && hasSQ4U();
    if (want_sq4u && params.hnsw_seed) {
        if (sq4u_stride_ <= 64) ensureSq4uNbrBlocks();
        ensureUpperSq4uCodes();
    }
    const bool can_preproj_sq4u =
        want_sq4u && params.hnsw_seed && has_sq4u_proj_ && sq4u_dim_ > 0 && (dim >= prop_.dimension) && (d_eff_ >= 128);
    if (can_preproj_sq4u) ensureSq4uProjI8();
    if (!is_angular_ && !is_inner_product_ && hasRawStore()) {
        ensureRawU8();
    }
    if (params.perdim_sq8 && is_angular_ && !is_inner_product_ && !raw_flat_.empty()) {
        ensureRawPerDimU8();
        if (params.hnsw_seed && hasHnswUpper()) ensureUpperPdsq8Codes();
    }

    const size_t N_graph = graph_ ? graph_->size() : 0;
    const int interleave_g = (N_graph >= 500000 ? 2 : 4);
    const bool has_dyn = graph_ && (graph_->hasTombstones() || graph_->hasAnyOverflow());
    const bool interleave_common = (nq >= interleave_g) && graph_ && N_graph > 0 && params.hnsw_seed &&
                                   hasHnswUpper() && !is_inner_product_ && params.rerank_factor >= 0 &&
                                   params.max_visits <= 0;

    if (interleave_common && want_sq4u &&
        (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128)) {
        const bool coloc_ok = !has_dyn && (sq4u_stride_ <= 64) && !sq4u_nbr_blocks_.empty() &&
                              sq4u_nbr_blocks_.size() <= (2560ULL << 20) &&
                              sq4u_nbr_blocks_.size() == graph_->edgeCount() * static_cast<size_t>(sq4u_stride_);
        if (coloc_ok || sq4u_rec_.size() >= N_graph * static_cast<size_t>(sq4u_stride_)) {
            const size_t vis_words_disp = (N_graph + 63) / 64;
            const int k_beam_disp =
                (params.rerank_factor > 1) ? safe_cap_mul(params.k, params.rerank_factor) : params.k;
            const int lp_ef_disp =
                std::max(params.k, (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam_disp, 16), 128));
            const bool ht_sq4u_disp = coloc_ok ? ((vis_words_disp >= 4096ULL) && (lp_ef_disp <= 64))
                                               : ((vis_words_disp >= 8192ULL) && (lp_ef_disp <= 32));
            const int sq4u_g = (ht_sq4u_disp && nq >= 4) ? 4 : interleave_g;
            auto dispatch_g = [&](auto coloc_c, auto dyn_c) {
                auto launch = [&](auto g_c, auto term_c) {
                    constexpr int GG = decltype(g_c)::value;
                    constexpr bool TT = decltype(term_c)::value;
                    if constexpr (coloc_c()) {
                        if (sq4u_stride_ == 16)
                            runBatchSq4uInterleaved<GG, 16, true, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                               out_dists, can_preproj_sq4u);
                        else if (sq4u_stride_ == 32)
                            runBatchSq4uInterleaved<GG, 32, true, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                               out_dists, can_preproj_sq4u);
                        else
                            runBatchSq4uInterleaved<GG, 64, true, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                               out_dists, can_preproj_sq4u);
                    } else {
                        if (sq4u_stride_ == 16)
                            runBatchSq4uInterleaved<GG, 16, false, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                out_dists, can_preproj_sq4u);
                        else if (sq4u_stride_ == 32)
                            runBatchSq4uInterleaved<GG, 32, false, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                out_dists, can_preproj_sq4u);
                        else if (sq4u_stride_ == 64)
                            runBatchSq4uInterleaved<GG, 64, false, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                out_dists, can_preproj_sq4u);
                        else
                            runBatchSq4uInterleaved<GG, 128, false, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                 out_dists, can_preproj_sq4u);
                    }
                };
                if (params.term_eps >= 0.0f) [[unlikely]] {
                    if (sq4u_g == 2)
                        launch(std::integral_constant<int, 2>{}, std::true_type{});
                    else
                        launch(std::integral_constant<int, 4>{}, std::true_type{});
                } else {
                    if (sq4u_g == 2)
                        launch(std::integral_constant<int, 2>{}, std::false_type{});
                    else
                        launch(std::integral_constant<int, 4>{}, std::false_type{});
                }
            };
            if (coloc_ok)
                dispatch_g(std::true_type{}, std::false_type{});
            else if (has_dyn)
                dispatch_g(std::false_type{}, std::true_type{});
            else
                dispatch_g(std::false_type{}, std::false_type{});
            return;
        }
    }

    if (interleave_common && params.perdim_sq8 && !want_sq4u &&
        (params.beam_mode == BeamMode::FP16 || params.beam_mode == BeamMode::Auto) && !raw_flat_.empty() &&
        is_angular_ && !raw_pdsq8_codes_.empty() && raw_pdsq8_dmain_ > 0 && (raw_pdsq8_dmain_ % 64 == 0) &&
        raw_pdsq8_dmain_ <= 256 && raw_pdsq8_codes_.size() >= N_graph * static_cast<size_t>(raw_pdsq8_dmain_)) {
        if (raw_pdsq8_codes_.size() > (32ULL << 20)) {
            auto launch_pd = [&](auto g_c, auto dyn_c) {
                constexpr int GG = decltype(g_c)::value;
                constexpr bool DD = decltype(dyn_c)::value;
                auto call_t = [&](auto term_c) {
                    constexpr bool TT = decltype(term_c)::value;
                    if (raw_pdsq8_dmain_ == 64)
                        runBatchPdsq8Interleaved<GG, DD, 64, TT>(queries, nq, dim, params, nt, out_ids, out_dists);
                    else if (raw_pdsq8_dmain_ == 128)
                        runBatchPdsq8Interleaved<GG, DD, 128, TT>(queries, nq, dim, params, nt, out_ids, out_dists);
                    else
                        runBatchPdsq8Interleaved<GG, DD, 0, TT>(queries, nq, dim, params, nt, out_ids, out_dists);
                };
                if (params.term_eps >= 0.0f) [[unlikely]]
                    call_t(std::true_type{});
                else
                    call_t(std::false_type{});
            };
            if (has_dyn) {
                if (interleave_g == 2)
                    launch_pd(std::integral_constant<int, 2>{}, std::true_type{});
                else
                    launch_pd(std::integral_constant<int, 4>{}, std::true_type{});
            } else {
                if (interleave_g == 2)
                    launch_pd(std::integral_constant<int, 2>{}, std::false_type{});
                else
                    launch_pd(std::integral_constant<int, 4>{}, std::false_type{});
            }
            return;
        }
        runBatchPdsq8Direct(queries, nq, dim, params, nt, out_ids, out_dists);
        return;
    }

    constexpr int kProjTile = 16;
    const int n_tiles = (nq + kProjTile - 1) / kProjTile;
    const int Draw_flat = prop_.dimension;
    const bool raw_u8_ready_flat = !is_angular_ && !is_inner_product_ && hasRawStore() && has_raw_u8_ &&
                                   raw_u8_dpad_ >= Draw_flat && raw_u8_nsq_.size() >= N_graph &&
                                   raw_s8_.size() >= N_graph * static_cast<size_t>(raw_u8_dpad_);
    const bool prequant_u8_flat =
        can_preproj_sq4u && raw_u8_ready_flat && (sq4u_proj_cpad_ > 0) && (raw_u8_dpad_ == sq4u_proj_cpad_);
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
        SearchContext& ctx = get_tl_batch_ctxs(1)[0];
        Sq4uBatchTile<kProjTile> tile;
        tile.init(can_preproj_sq4u, sq4u_dim_, prequant_u8_flat, raw_u8_dpad_);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int ti = 0; ti < n_tiles; ++ti) {
            const int q0 = ti * kProjTile;
            const int b = std::min(kProjTile, nq - q0);
            if (can_preproj_sq4u) {
                tile.project([&](const float* qb, int bb, int d, float* out_b, uint8_t* u8, uint8_t* ok, int32_t* nsq,
                                 int32_t* s128,
                                 int* dpad) { sq4uProjectQueryBatch(qb, bb, d, out_b, u8, ok, nsq, s128, dpad); },
                             queries + static_cast<size_t>(q0) * dim, b, dim, prequant_u8_flat);
            }
            for (int bi = 0; bi < b; ++bi) {
                const int qi = q0 + bi;
                const float* pre =
                    can_preproj_sq4u ? (tile.preproj.data() + static_cast<size_t>(bi) * sq4u_dim_) : nullptr;
                PreQuantU8 pq{};
                const PreQuantU8* pq_ptr = prequant_u8_flat ? tile.get_prequant(bi, raw_u8_dpad_, pq) : nullptr;
                searchImplFlat(queries + static_cast<size_t>(qi) * dim, dim, params, ctx, false,
                               out_ids + static_cast<size_t>(qi) * k_out,
                               out_dists ? (out_dists + static_cast<size_t>(qi) * k_out) : nullptr, pre, pq_ptr);
            }
        }
    }
}

static inline void sqrt_dists_inplace(float* dists, size_t n) noexcept {
    size_t si = 0;
#if defined(__AVX512F__)
    const __m512 vzero16 = _mm512_setzero_ps();
    for (; si + 16 <= n; si += 16) {
        const __m512 v = _mm512_max_ps(_mm512_loadu_ps(dists + si), vzero16);
        _mm512_storeu_ps(dists + si, _mm512_sqrt_ps(v));
    }
#endif
#if defined(__AVX2__)
    const __m256 vzero8 = _mm256_setzero_ps();
    for (; si + 8 <= n; si += 8) {
        const __m256 v = _mm256_max_ps(_mm256_loadu_ps(dists + si), vzero8);
        _mm256_storeu_ps(dists + si, _mm256_sqrt_ps(v));
    }
#endif
    for (; si < n; ++si) dists[si] = std::sqrt(std::max(0.f, dists[si]));
}

namespace {
template <bool USE_TERM_EPS>
[[gnu::always_inline]] inline bool prepare_pdsq8_slot_query(const float* q_ptr, int Draw, int pd_dmain,
                                                            const float* pd_lo, const float* pd_step, int kPdQMax,
                                                            int8_t* q_pd_i8, float& bias, float& scale) {
    const bool pd_tail_ok = (pd_dmain >= Draw) || (Draw == pd_dmain + 1 && q_ptr[Draw - 1] == 0.0f);
    if (!pd_tail_ok) return false;
    const int d_act = std::min(Draw, pd_dmain);
    if (pd_dmain > d_act) std::memset(q_pd_i8 + d_act, 0, static_cast<size_t>(pd_dmain - d_act));
    return prepare_pdsq8_query<USE_TERM_EPS>(q_ptr, d_act, pd_lo, pd_step, kPdQMax, q_pd_i8, bias, scale);
}

template <class DirectCandT>
[[gnu::always_inline]] inline void emit_direct_rerank_topk(DirectCandT* cands, size_t scored_n, int k_out,
                                                           const std::vector<uint32_t>& id_to_external,
                                                           uint32_t* flat_ids, float* flat_dists,
                                                           std::vector<SearchResult>& final_results) {
    const size_t got = std::min<size_t>(static_cast<size_t>(k_out), scored_n);
    std::partial_sort(cands, cands + got, cands + scored_n,
                      [](const DirectCandT& a, const DirectCandT& b) { return a.dist < b.dist; });
    const bool has_ext = !id_to_external.empty();
    const size_t ext_n = id_to_external.size();
    if (has_ext) {
        for (size_t i = 0; i < got; ++i) {
            if (cands[i].id < ext_n) __builtin_prefetch(id_to_external.data() + cands[i].id, 0, 1);
        }
    }
    if (flat_ids) {
        for (size_t i = 0; i < got; ++i) {
            const uint32_t rid = cands[i].id;
            flat_ids[i] = (has_ext && rid < ext_n) ? id_to_external[rid] : rid;
            if (flat_dists) flat_dists[i] = cands[i].dist;
        }
        if (flat_dists) sqrt_dists_inplace(flat_dists, got);
        for (size_t i = got; i < static_cast<size_t>(k_out); ++i) {
            flat_ids[i] = UINT32_MAX;
            if (flat_dists) flat_dists[i] = std::numeric_limits<float>::max();
        }
    } else {
        final_results.resize(got);
        for (size_t i = 0; i < got; ++i) {
            const uint32_t rid = cands[i].id;
            const uint32_t ext_id = (has_ext && rid < ext_n) ? id_to_external[rid] : rid;
            const float d_sq = cands[i].dist;
            final_results[i] = {ext_id, std::sqrt(std::max(0.f, d_sq)), d_sq};
        }
    }
}

struct RerankEarlyStop {
    bool enabled = false;
    bool have_kth = false;
    int k_out = 0;
    size_t min_scan = 0;
    size_t patience = 16;
    size_t no_improve = 0;
    float kth_dist = std::numeric_limits<float>::infinity();
    float top_d[32]{};

    RerankEarlyStop(int k, size_t valid_n) noexcept
        : enabled(k > 0 && k <= 32 && valid_n > static_cast<size_t>(std::max(k * 3, 32))), k_out(k),
          min_scan(static_cast<size_t>(std::max(k * 2, 24))) {}

    template <class DirectCandT>
    inline __attribute__((always_inline)) bool step(const DirectCandT* cands, size_t ri_prev, size_t ri_next,
                                                    size_t batch_sz) noexcept {
        if (!enabled) return false;
        if (!have_kth) {
            if (ri_next < min_scan) return false;
            std::array<float, 64> tmp;
            const size_t n_copy = std::min(ri_next, tmp.size());
            for (size_t i = 0; i < n_copy; ++i) tmp[i] = cands[i].dist;
            std::partial_sort_copy(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(n_copy), top_d,
                                   top_d + k_out);
            kth_dist = top_d[k_out - 1];
            have_kth = true;
            return false;
        }
        bool improved = false;
        for (size_t i = ri_prev; i < ri_next; ++i) {
            const float d = cands[i].dist;
            if (d < kth_dist) {
                improved = true;
                int pos = k_out - 1;
                while (pos > 0 && top_d[pos - 1] > d) {
                    top_d[pos] = top_d[pos - 1];
                    --pos;
                }
                top_d[pos] = d;
                kth_dist = top_d[k_out - 1];
            }
        }
        if (improved) {
            no_improve = 0;
            return false;
        }
        no_improve += batch_sz;
        return no_improve >= patience;
    }
};
} // namespace

__attribute__((noinline)) size_t ArcFlareIndex::rerankDirectPoolU8(const uint32_t* ids_buf, size_t valid_n,
                                                                   const uint8_t* q_u8_ptr, int32_t q_u8_nsq,
                                                                   int32_t q_u8_sum128, int u8_dpad_eff,
                                                                   DirectCand* cands, int k_out) const {
    RerankEarlyStop early(k_out, valid_n);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const bool q_all_le127 = false;
#else
    const bool q_all_le127 = u8_all_le127(q_u8_ptr, u8_dpad_eff);
#endif
    const int ncl = std::min(8, static_cast<int>((static_cast<size_t>(u8_dpad_eff) + 63) / 64));
    auto pf_rr = [&](uint32_t id) __attribute__((always_inline)) {
        af_pf_l1(&raw_u8_nsq_[id]);
        const uint8_t* p = reinterpret_cast<const uint8_t*>(raw_s8_.data() + static_cast<size_t>(id) * raw_u8_dpad_);
        for (int cl = 0; cl < ncl; ++cl) af_pf_l1(p + 64 * cl);
    };
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    const size_t init_pf = std::min<size_t>(valid_n, 16);
#else
    const size_t init_pf = std::min<size_t>(valid_n, 8);
#endif
    for (size_t i = 0; i < init_pf; ++i) pf_rr(ids_buf[i]);
    size_t ri = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    for (; ri + 16 <= valid_n; ri += 16) {
        for (size_t p = ri + 16; p < ri + 24 && p < valid_n; ++p) pf_rr(ids_buf[p]);
        alignas(64) const int8_t* ptrs[16];
        alignas(64) int32_t nsq16[16];
        for (int b = 0; b < 16; ++b) {
            const uint32_t id_b = ids_buf[ri + b];
            ptrs[b] = raw_s8_.data() + static_cast<size_t>(id_b) * raw_u8_dpad_;
            nsq16[b] = raw_u8_nsq_[id_b];
        }
        alignas(64) float out16[16];
        if (u8_dpad_eff >= 256)
            l2_sq_u8_s8_16x<true>(q_u8_ptr, q_u8_nsq, q_u8_sum128, ptrs, nsq16, u8_dpad_eff, out16, true, q_all_le127);
        else
            l2_sq_u8_s8_16x<false>(q_u8_ptr, q_u8_nsq, q_u8_sum128, ptrs, nsq16, u8_dpad_eff, out16, true, q_all_le127);
        for (int b = 0; b < 16; ++b) cands[ri + b] = {out16[b], ids_buf[ri + b]};
        if (early.step(cands, ri, ri + 16, 16)) return ri + 16;
    }
#endif
    for (; ri + 8 <= valid_n; ri += 8) {
        for (size_t p = ri + 8; p < ri + 16 && p < valid_n; ++p) pf_rr(ids_buf[p]);
        alignas(32) float out8[8];
        alignas(64) const int8_t* ptrs[8] = {raw_s8_.data() + static_cast<size_t>(ids_buf[ri]) * raw_u8_dpad_,
                                             raw_s8_.data() + static_cast<size_t>(ids_buf[ri + 1]) * raw_u8_dpad_,
                                             raw_s8_.data() + static_cast<size_t>(ids_buf[ri + 2]) * raw_u8_dpad_,
                                             raw_s8_.data() + static_cast<size_t>(ids_buf[ri + 3]) * raw_u8_dpad_,
                                             raw_s8_.data() + static_cast<size_t>(ids_buf[ri + 4]) * raw_u8_dpad_,
                                             raw_s8_.data() + static_cast<size_t>(ids_buf[ri + 5]) * raw_u8_dpad_,
                                             raw_s8_.data() + static_cast<size_t>(ids_buf[ri + 6]) * raw_u8_dpad_,
                                             raw_s8_.data() + static_cast<size_t>(ids_buf[ri + 7]) * raw_u8_dpad_};
        alignas(32) const int32_t nsq8[8] = {raw_u8_nsq_[ids_buf[ri]],     raw_u8_nsq_[ids_buf[ri + 1]],
                                             raw_u8_nsq_[ids_buf[ri + 2]], raw_u8_nsq_[ids_buf[ri + 3]],
                                             raw_u8_nsq_[ids_buf[ri + 4]], raw_u8_nsq_[ids_buf[ri + 5]],
                                             raw_u8_nsq_[ids_buf[ri + 6]], raw_u8_nsq_[ids_buf[ri + 7]]};
        if (u8_dpad_eff >= 256)
            l2_sq_u8_s8_8x<true>(q_u8_ptr, q_u8_nsq, q_u8_sum128, ptrs, nsq8, u8_dpad_eff, out8, true, q_all_le127);
        else
            l2_sq_u8_s8_8x<false>(q_u8_ptr, q_u8_nsq, q_u8_sum128, ptrs, nsq8, u8_dpad_eff, out8, true, q_all_le127);
        for (int b = 0; b < 8; ++b) cands[ri + b] = {out8[b], ids_buf[ri + b]};
        if (early.step(cands, ri, ri + 8, 8)) return ri + 8;
    }
    for (; ri + 4 <= valid_n; ri += 4) {
        alignas(16) float out4[4];
        alignas(16) const int32_t nsq4[4] = {raw_u8_nsq_[ids_buf[ri]], raw_u8_nsq_[ids_buf[ri + 1]],
                                             raw_u8_nsq_[ids_buf[ri + 2]], raw_u8_nsq_[ids_buf[ri + 3]]};
        const int8_t* p0 = raw_s8_.data() + static_cast<size_t>(ids_buf[ri]) * raw_u8_dpad_;
        const int8_t* p1 = raw_s8_.data() + static_cast<size_t>(ids_buf[ri + 1]) * raw_u8_dpad_;
        const int8_t* p2 = raw_s8_.data() + static_cast<size_t>(ids_buf[ri + 2]) * raw_u8_dpad_;
        const int8_t* p3 = raw_s8_.data() + static_cast<size_t>(ids_buf[ri + 3]) * raw_u8_dpad_;
        if (u8_dpad_eff >= 256)
            l2_sq_u8_s8_4x<true>(q_u8_ptr, q_u8_nsq, q_u8_sum128, p0, p1, p2, p3, nsq4, u8_dpad_eff, out4, true,
                                 q_all_le127);
        else
            l2_sq_u8_s8_4x<false>(q_u8_ptr, q_u8_nsq, q_u8_sum128, p0, p1, p2, p3, nsq4, u8_dpad_eff, out4, true,
                                  q_all_le127);
        for (int b = 0; b < 4; ++b) cands[ri + b] = {out4[b], ids_buf[ri + b]};
    }
    for (; ri < valid_n; ++ri) {
        const uint32_t id = ids_buf[ri];
        const int8_t* p = raw_s8_.data() + static_cast<size_t>(id) * raw_u8_dpad_;
        const float d = (u8_dpad_eff >= 256)
                            ? l2_sq_u8_s8<true>(q_u8_ptr, q_u8_nsq, q_u8_sum128, p, raw_u8_nsq_[id], u8_dpad_eff)
                            : l2_sq_u8_s8<false>(q_u8_ptr, q_u8_nsq, q_u8_sum128, p, raw_u8_nsq_[id], u8_dpad_eff);
        cands[ri] = {d, id};
    }
    return valid_n;
}

__attribute__((noinline)) size_t ArcFlareIndex::rerankDirectPoolFp16(const uint32_t* ids_buf, size_t valid_n,
                                                                     const float* q_ptr, int Draw, int Draw_rr,
                                                                     DirectCand* cands, int k_out) const {
    RerankEarlyStop early(k_out, valid_n);
    const size_t rr_bytes = static_cast<size_t>(Draw_rr) * 2;
    auto pf_rr = [&](uint32_t id) __attribute__((always_inline)) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(raw_flat_.data() + static_cast<size_t>(id) * Draw);
        const int ncl_fp16 = std::min(8, static_cast<int>((((uintptr_t)p & 63) + rr_bytes + 63) / 64));
        for (int cl = 0; cl < ncl_fp16; ++cl) af_pf_l1(p + 64 * cl);
    };
    const size_t init_pf = std::min<size_t>(valid_n, 16);
    for (size_t i = 0; i < init_pf; ++i) pf_rr(ids_buf[i]);
    size_t ri = 0;
    for (; ri + 8 <= valid_n; ri += 8) {
        for (size_t p = ri + 16; p < ri + 24 && p < valid_n; ++p) pf_rr(ids_buf[p]);
        alignas(32) float out8[8];
        eval_fp16_metric_8x(q_ptr, raw_flat_.data() + static_cast<size_t>(ids_buf[ri]) * Draw,
                            raw_flat_.data() + static_cast<size_t>(ids_buf[ri + 1]) * Draw,
                            raw_flat_.data() + static_cast<size_t>(ids_buf[ri + 2]) * Draw,
                            raw_flat_.data() + static_cast<size_t>(ids_buf[ri + 3]) * Draw,
                            raw_flat_.data() + static_cast<size_t>(ids_buf[ri + 4]) * Draw,
                            raw_flat_.data() + static_cast<size_t>(ids_buf[ri + 5]) * Draw,
                            raw_flat_.data() + static_cast<size_t>(ids_buf[ri + 6]) * Draw,
                            raw_flat_.data() + static_cast<size_t>(ids_buf[ri + 7]) * Draw, Draw_rr, is_angular_,
                            is_inner_product_, out8);
        for (int b = 0; b < 8; ++b) cands[ri + b] = {out8[b], ids_buf[ri + b]};
        if (early.step(cands, ri, ri + 8, 8)) return ri + 8;
    }
    for (; ri + 4 <= valid_n; ri += 4) {
        alignas(16) float out4[4];
        eval_fp16_metric_4x(q_ptr, raw_flat_.data() + static_cast<size_t>(ids_buf[ri]) * Draw,
                            raw_flat_.data() + static_cast<size_t>(ids_buf[ri + 1]) * Draw,
                            raw_flat_.data() + static_cast<size_t>(ids_buf[ri + 2]) * Draw,
                            raw_flat_.data() + static_cast<size_t>(ids_buf[ri + 3]) * Draw, Draw_rr, is_angular_,
                            is_inner_product_, out4);
        for (int b = 0; b < 4; ++b) cands[ri + b] = {out4[b], ids_buf[ri + b]};
    }
    for (; ri < valid_n; ++ri) {
        const uint32_t id = ids_buf[ri];
        const float d = eval_fp16_metric(q_ptr, raw_flat_.data() + static_cast<size_t>(id) * Draw, Draw_rr, is_angular_,
                                         is_inner_product_);
        cands[ri] = {d, id};
    }
    return valid_n;
}

void ArcFlareIndex::finalizeInterleavedSlot(const float* q_ptr, int Draw, const SearchParameters& params,
                                            SearchContext& ctx, bool use_fp16_beam, bool q_u8_ok, int32_t q_u8_nsq,
                                            int32_t q_u8_sum128, uint32_t* flat_ids, float* flat_dists,
                                            int q_u8_dpad_eff, const uint8_t* q_u8_override, bool use_ilp) const {
    const int u8_dpad_eff = (q_u8_dpad_eff >= 0 && q_u8_dpad_eff <= raw_u8_dpad_) ? q_u8_dpad_eff : raw_u8_dpad_;
    const int k_out = params.k;
    const int rerank_n_env = params.rerank_n;

    auto& results = ctx.results;
    const int pool_ef = use_ilp ? ctx.ilp.ef_ : ctx.lp.ef_;
    const int pool_size = use_ilp ? ctx.ilp.size_ : ctx.lp.size_;
    const uint32_t* pool_ids = use_ilp ? ctx.ilp.ids_.data() : ctx.lp.ids_.data();
    size_t refine_n;
    if (rerank_n_env > 0) {
        refine_n = static_cast<size_t>(rerank_n_env);
    } else if (use_fp16_beam) {
        refine_n = std::max<size_t>(20, static_cast<size_t>(k_out) * 2);
    } else if (use_ilp) {
        refine_n = std::min<size_t>(static_cast<size_t>(pool_ef), std::max<size_t>(48, static_cast<size_t>(k_out) * 4));
    } else {
        refine_n = SIZE_MAX;
    }
    const bool direct_pool = (refine_n <= static_cast<size_t>(pool_ef));
    if (direct_pool && k_out > 0 && !graph_->hasTombstones() && hasRawStore() && (q_u8_ok || !raw_flat_.empty())) {
        const size_t n_take = std::min<size_t>(static_cast<size_t>(pool_size), refine_n);
        if (n_take <= 1024) {
            const size_t raw_n = rawNodeCount();
            const uint8_t* const q_u8_ptr = q_u8_override ? q_u8_override : ctx.q_u8.data();
            const int Draw_rr =
                (!q_u8_ok && (is_angular_ || is_inner_product_)) ? trim_trailing_zeros_dim(q_ptr, Draw) : Draw;
            alignas(64) uint32_t ids_buf[1024];
            size_t valid_n = 0;
            for (size_t i = 0; i < n_take; ++i) {
                const uint32_t id = BeamPool::rawid(pool_ids[i]);
                if (static_cast<size_t>(id) < raw_n) ids_buf[valid_n++] = id;
            }
            alignas(64) DirectCand cands[1024];
            const size_t scored_n =
                q_u8_ok
                    ? rerankDirectPoolU8(ids_buf, valid_n, q_u8_ptr, q_u8_nsq, q_u8_sum128, u8_dpad_eff, cands, k_out)
                    : rerankDirectPoolFp16(ids_buf, valid_n, q_ptr, Draw, Draw_rr, cands, k_out);
            emit_direct_rerank_topk(cands, scored_n, k_out, id_to_external_, flat_ids, flat_dists, ctx.final_results);
            return;
        }
    }
    if (direct_pool) {
        const size_t n_take = std::min<size_t>(static_cast<size_t>(pool_size), refine_n);
        results.resize(n_take);
        if (use_ilp) {
            for (size_t i = 0; i < n_take; ++i) {
                results[i] = {static_cast<float>(ctx.ilp.dists_[i]), IntBeamPool::rawid(ctx.ilp.ids_[i])};
            }
        } else {
            for (size_t i = 0; i < n_take; ++i) {
                results[i] = {ctx.lp.dists_[i], BeamPool::rawid(ctx.lp.ids_[i])};
            }
        }
    } else if (use_ilp) {
        for (int i = ctx.ilp.cur_; i < ctx.ilp.size_; ++i) {
            if (!IntBeamPool::checked(ctx.ilp.ids_[i])) {
                results.push_back({static_cast<float>(ctx.ilp.dists_[i]), IntBeamPool::rawid(ctx.ilp.ids_[i])});
            }
        }
        if (results.size() > refine_n) {
            std::nth_element(results.begin(), results.begin() + refine_n, results.end());
            results.resize(refine_n);
        }
    } else {
        for (int i = ctx.lp.cur_; i < ctx.lp.size_; ++i) {
            if (!BeamPool::checked(ctx.lp.ids_[i])) {
                results.push_back({ctx.lp.dists_[i], BeamPool::rawid(ctx.lp.ids_[i])});
            }
        }
        if (results.size() > refine_n) {
            std::nth_element(results.begin(), results.begin() + refine_n, results.end());
            results.resize(refine_n);
        }
    }

    auto& final_results = ctx.final_results;
    final_results.clear();
    if (hasRawStore()) {
        rerankRawExactPool(q_ptr, Draw, k_out, results, q_u8_override ? q_u8_override : ctx.q_u8.data(), q_u8_ok,
                           q_u8_nsq, q_u8_sum128, u8_dpad_eff, final_results, direct_pool);
    } else {
        for (const auto& [d, id] : results) final_results.push_back({id, d, d});
    }

    finalize_topk_results(final_results, k_out, true, id_to_external_, flat_ids, flat_dists, true);
}

template <int G, int STRIDE, bool COLOC, bool HAS_DYN, bool USE_TERM_EPS>
void ArcFlareIndex::runBatchSq4uInterleaved(const float* queries, int nq, int dim, const SearchParameters& params,
                                            int nt, uint32_t* out_ids, float* out_dists, bool can_preproj_sq4u) const {
#ifndef _OPENMP
    (void)nt;
#endif
    const size_t N = graph_->size();
    const int Draw = prop_.dimension;
    const int D = (d_eff_ > 0) ? d_eff_ : Draw;
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
    const int lp_ef = std::max(k_out, (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128));
    const int NO_IMPROVE_LIMIT = std::max(1, lp_ef * 2 / 3);
    const float term_eps = params.term_eps;
    const bool raw_u8_ready = !is_angular_ && hasRawStore() && has_raw_u8_ && raw_u8_dpad_ >= Draw &&
                              raw_u8_nsq_.size() >= N && raw_s8_.size() >= N * static_cast<size_t>(raw_u8_dpad_);
    const bool sq4u_proj_active =
        has_sq4u_proj_ && sq4u_dim_ > 0 && sq4u_proj_mat_.size() == static_cast<size_t>(sq4u_dim_) * Draw;
    const int udim = sq4u_proj_active ? sq4u_dim_ : D;
    const uint8_t* const sq4u_base = sq4u_rec_.data();
    const uint8_t* const coloc_base = sq4u_nbr_blocks_.data();
    constexpr int rec_cl = (STRIDE + 63) / 64;
    const int eff_pfah = std::min(16, std::max(8, 24 / rec_cl));
    const size_t vis_words = (N + 63) / 64;
    const size_t qpad_dim = std::max<size_t>(static_cast<size_t>(D),
                                             rpq_raw_space_ ? static_cast<size_t>(routingPQM()) * routingPQDSub() : 0u);
    const int sq4u_cl = std::min(4, (STRIDE + 63) / 64);

    constexpr int kTile = 32;
    const int n_tiles = (nq + kTile - 1) / kTile;
    const bool ht_eligible =
        COLOC ? ((vis_words >= 4096ULL) && (lp_ef <= 64)) : ((vis_words >= 8192ULL) && (lp_ef <= 32));
    const size_t ht_cap = COLOC ? 1024 : ((lp_ef <= 24) ? 2048 : 4096);
    const size_t auto_sq4u_rr =
        (params.rerank_n > 0)
            ? static_cast<size_t>(params.rerank_n)
            : std::min<size_t>(static_cast<size_t>(lp_ef), std::max<size_t>(48, static_cast<size_t>(k_out) * 4));
    const bool direct_pool = (params.rerank_factor >= 0 && auto_sq4u_rr <= static_cast<size_t>(lp_ef) &&
                              !graph_->hasTombstones() && hasRawStore());
    const bool sq4u_int_score = (params.rerank_factor >= 0 && hasRawStore());
    const float term_coeff = USE_TERM_EPS ? (1.0f + term_eps) : 1.0f;
    const int req_n = std::max(k_out, static_cast<int>(auto_sq4u_rr));

    struct Slot {
        int qi = 0;
        const float* q_ptr = nullptr;
        uint32_t cur_x = 0;
        uint32_t pf_pred = UINT32_MAX;
        int no_improve_cnt = 0;
        float d_k_prev = std::numeric_limits<float>::max();
        int32_t d_k_prev_i32 = std::numeric_limits<int32_t>::max();
        int32_t q_sq4u_qq2 = 0;
        float term_qq2_bias = 0.0f;
        int32_t term_cached_dk = std::numeric_limits<int32_t>::max();
        int32_t term_cached_stop = std::numeric_limits<int32_t>::max();
        int32_t ext_s_thr = std::numeric_limits<int32_t>::max();
        bool q_u8_ok = false;
        int32_t q_u8_nsq = 0;
        int32_t q_u8_sum128 = 0;
        int q_u8_dpad_eff = 0;
        int unvis_cnt = 0;
        size_t coloc_cnt = 0;
        const uint32_t* coloc_ids = nullptr;
        const uint8_t* coloc_blk = nullptr;
        const uint8_t* q_u8_ptr = nullptr;
        bool use_ht = false;
        bool active = false;
        Sq4uEvalCtx<STRIDE> ec{};
        struct EmptyUnvis {};
        [[no_unique_address]] alignas(64) std::conditional_t<COLOC, EmptyUnvis, uint32_t[129]> unvis_ids{};
        [[no_unique_address]] alignas(64) std::conditional_t<COLOC, EmptyUnvis, const uint8_t* [129]> unvis_ptrs{};
    };

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
        std::vector<SearchContext>& ctxs = get_tl_batch_ctxs(G);
        std::array<Slot, G> sl;
        Sq4uBatchTile<kTile> tile;
        const bool prequant_u8 =
            can_preproj_sq4u && raw_u8_ready && (sq4u_proj_cpad_ > 0) && (raw_u8_dpad_ == sq4u_proj_cpad_);
        tile.init(can_preproj_sq4u, sq4u_dim_, prequant_u8, raw_u8_dpad_);

        auto alive_id = [&](uint32_t id) __attribute__((always_inline)) {
            if (id >= N) return false;
            if constexpr (HAS_DYN) return !graph_->isTombstone(id);
            return true;
        };

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int ti = 0; ti < n_tiles; ++ti) {
            const int q0 = ti * kTile;
            const int b = std::min(kTile, nq - q0);
            if (can_preproj_sq4u) {
                tile.project([&](const float* qb, int bb, int d, float* out_b, uint8_t* u8, uint8_t* ok, int32_t* nsq,
                                 int32_t* s128,
                                 int* dpad) { sq4uProjectQueryBatch(qb, bb, d, out_b, u8, ok, nsq, s128, dpad); },
                             queries + static_cast<size_t>(q0) * dim, b, dim, prequant_u8);
            }

            int next_bi = 0;
            int active_cnt = 0;

            auto finish_slot = [&](int s) __attribute__((always_inline)) {
                const int qi = sl[s].qi;
                finalizeInterleavedSlot(sl[s].q_ptr, Draw, params, ctxs[s], false, sl[s].q_u8_ok, sl[s].q_u8_nsq,
                                        sl[s].q_u8_sum128, out_ids + static_cast<size_t>(qi) * k_out,
                                        out_dists ? (out_dists + static_cast<size_t>(qi) * k_out) : nullptr,
                                        sl[s].q_u8_dpad_eff, sl[s].q_u8_ptr, sq4u_int_score);
            };

            auto advance_slot = [&](int s) __attribute__((always_inline)) -> bool {
                uint32_t x;
                if (sq4u_int_score) {
                    IntBeamPool& lp = ctxs[s].ilp;
                    if (!lp.has_next()) return false;
                    const int32_t dx = lp.dists_[lp.cur_];
                    if constexpr (USE_TERM_EPS) {
                        sl[s].ext_s_thr = std::numeric_limits<int32_t>::max();
                        if (lp.size_ >= k_out) {
                            const int32_t cur_dk = lp.dists_[k_out - 1];
                            if (cur_dk != sl[s].term_cached_dk) [[unlikely]] {
                                sl[s].term_cached_dk = cur_dk;
                                const float rhs = sl[s].term_qq2_bias + term_coeff * static_cast<float>(cur_dk);
                                sl[s].term_cached_stop = (rhs >= 2147483640.0f) ? std::numeric_limits<int32_t>::max()
                                                         : (rhs <= -2147483640.0f)
                                                             ? std::numeric_limits<int32_t>::min()
                                                             : static_cast<int32_t>(std::floor(rhs));
                            }
                            if (dx > sl[s].term_cached_stop) return false;
                            if (direct_pool && sl[s].term_cached_stop < std::numeric_limits<int32_t>::max() &&
                                lp.size_ >= req_n && lp.dists_[req_n - 1] <= sl[s].term_cached_stop) {
                                sl[s].ext_s_thr = sl[s].term_cached_stop + 1;
                            }
                        }
                    }
                    x = lp.pop();
                    if (!direct_pool) ctxs[s].results.push_back({static_cast<float>(dx), x});
                    if (check_no_improve_i32(lp, k_out, NO_IMPROVE_LIMIT, sl[s].d_k_prev_i32, sl[s].no_improve_cnt))
                        return false;
                    sl[s].cur_x = x;
                    if (x != sl[s].pf_pred) graph_->prefetchNeighborsFull(x);
                    if (lp.cur_ < lp.size_) {
                        const uint32_t nxt = IntBeamPool::rawid(lp.ids_[lp.cur_]);
                        sl[s].pf_pred = nxt;
                        graph_->prefetchNeighborsFull(nxt);
                    } else {
                        sl[s].pf_pred = UINT32_MAX;
                    }
                } else {
                    BeamPool& lp = ctxs[s].lp;
                    if (!lp.has_next()) return false;
                    const float dx = lp.dists_[lp.cur_];
                    if constexpr (USE_TERM_EPS) {
                        if (sq4u_term_stop(dx, lp, k_out, term_eps, false, sl[s].q_sq4u_qq2)) {
                            return false;
                        }
                    }
                    x = lp.pop();
                    if (!direct_pool) ctxs[s].results.push_back({dx, x});
                    if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, sl[s].d_k_prev, sl[s].no_improve_cnt))
                        return false;
                    sl[s].cur_x = x;
                    if (x != sl[s].pf_pred) graph_->prefetchNeighborsFull(x);
                    if (lp.cur_ < lp.size_) {
                        const uint32_t nxt = BeamPool::rawid(lp.ids_[lp.cur_]);
                        sl[s].pf_pred = nxt;
                        graph_->prefetchNeighborsFull(nxt);
                    } else {
                        sl[s].pf_pred = UINT32_MAX;
                    }
                }
                if constexpr (COLOC) {
                    const uint8_t* xblk = coloc_base + graph_->edgeOffset(x) * static_cast<size_t>(STRIDE);
                    for (int cl = 0; cl < 4; ++cl) af_pf_l1(xblk + 64 * cl);
                }
                return true;
            };

            const float sq4u_h2 = (sq4u_step_ * 0.5f) * (sq4u_step_ * 0.5f);
            const double sq4u_inv_4h2 = 0.25 / static_cast<double>(sq4u_h2);

            auto init_slot = [&](int s) -> bool {
                while (next_bi < b) {
                    const int bi = next_bi++;
                    const int qi = q0 + bi;
                    SearchContext& ctx = ctxs[s];
                    Slot& st = sl[s];
                    const float* query = queries + static_cast<size_t>(qi) * dim;
                    const float* q_ptr = prepare_query_norm_pad(query, dim, D, qpad_dim, is_angular_, ctx);

                    st.qi = qi;
                    st.q_ptr = q_ptr;
                    st.pf_pred = UINT32_MAX;
                    st.no_improve_cnt = 0;
                    st.d_k_prev = std::numeric_limits<float>::max();
                    st.d_k_prev_i32 = std::numeric_limits<int32_t>::max();
                    st.q_sq4u_qq2 = 0;
                    st.q_u8_ok = false;
                    st.q_u8_nsq = 0;
                    st.q_u8_sum128 = 0;
                    st.q_u8_dpad_eff = raw_u8_dpad_;
                    st.q_u8_ptr = nullptr;
                    st.unvis_cnt = 0;
                    st.coloc_cnt = 0;
                    st.use_ht = ht_eligible;

                    if (raw_u8_ready) {
                        if (prequant_u8 && tile.qu8_ok[bi] != 0) {
                            st.q_u8_ptr = tile.qu8.data() + static_cast<size_t>(bi) * raw_u8_dpad_;
                            st.q_u8_ok = true;
                            st.q_u8_nsq = tile.qu8_nsq[bi];
                            st.q_u8_sum128 = tile.qu8_sum128[bi];
                            st.q_u8_dpad_eff = tile.qu8_dpad[bi];
                        } else {
                            ctx.q_u8.resize(static_cast<size_t>(raw_u8_dpad_));
                            const uint32_t* perm_ptr =
                                (raw_u8_perm_.size() == static_cast<size_t>(Draw)) ? raw_u8_perm_.data() : nullptr;
                            st.q_u8_ok =
                                try_quantize_query_u8_exact_perm(q_ptr, Draw, raw_u8_dpad_, perm_ptr, ctx.q_u8.data(),
                                                                 &st.q_u8_nsq, &st.q_u8_sum128, &st.q_u8_dpad_eff);
                            st.q_u8_ptr = ctx.q_u8.data();
                        }
                    }

                    const float* q_u = nullptr;
                    if (sq4u_proj_active) {
                        if (can_preproj_sq4u) {
                            q_u = tile.preproj.data() + static_cast<size_t>(bi) * sq4u_dim_;
                        } else {
                            ctx.q_sq4u_proj.resize(static_cast<size_t>(udim));
                            sq4uProjectQuery(q_ptr, ctx.q_sq4u_proj.data(), st.q_u8_ok ? ctx.q_u8.data() : nullptr,
                                             st.q_u8_ok ? st.q_u8_dpad_eff : -1);
                            q_u = ctx.q_sq4u_proj.data();
                        }
                    } else {
                        ctx.q_rot.resize(static_cast<size_t>(D));
                        srht_->apply(q_ptr, ctx.q_rot.data());
                        q_u = ctx.q_rot.data();
                    }

                    ctx.q_sq4u.resize(static_cast<size_t>(2) * STRIDE);
                    sq4u::prepare_query(q_u, udim, sq4u_lo_.data(), sq4u_step_, STRIDE, nullptr, ctx.q_sq4u.data(),
                                        &st.q_sq4u_qq2);
                    st.term_qq2_bias = USE_TERM_EPS ? ((term_eps * 0.25f) * static_cast<float>(st.q_sq4u_qq2)) : 0.0f;
                    st.term_cached_dk = std::numeric_limits<int32_t>::max();
                    st.term_cached_stop = std::numeric_limits<int32_t>::max();
                    st.ext_s_thr = std::numeric_limits<int32_t>::max();
                    st.ec = Sq4uEvalCtx<STRIDE>(ctx.q_sq4u.data(), st.q_sq4u_qq2, sq4u_step_, sq4u_h2, sq4u_inv_4h2);

                    reset_visited_for_query(ctx, st.use_ht, ht_cap, vis_words, N);

                    if (!direct_pool) {
                        ctx.results.clear();
                        if (ctx.results.capacity() < static_cast<size_t>(k_beam * 30))
                            ctx.results.reserve(static_cast<size_t>(k_beam * 30));
                    }
                    if (sq4u_int_score)
                        ctx.ilp.reset(lp_ef);
                    else
                        ctx.lp.reset(lp_ef);

                    HnswUpper::DescendResult r;
                    const size_t up_sq4u_bytes =
                        hnsw_upper_.hasDense() ? hnsw_upper_.dense().uid_to_gid.size() * static_cast<size_t>(STRIDE)
                                               : 0;
                    if (up_sq4u_bytes > 0 && up_sq4u_bytes <= (16ULL << 20) &&
                        upper_sq4u_codes_.size() >= up_sq4u_bytes) {
                        const HnswUpper::DescendResultI32 ri =
                            sq4u_descend_dense_i32<STRIDE>(hnsw_upper_, upper_sq4u_codes_.data(), st.ec);
                        r.id = ri.id;
                        r.evals = ri.evals;
                        r.dist = (ri.id != HnswUpper::kNone)
                                     ? (sq4u_int_score ? static_cast<float>(ri.score) : st.ec.i32_to_dist1(ri.score))
                                     : 0.0f;
                        if constexpr (HAS_DYN) {
                            if (r.id != HnswUpper::kNone && !alive_id(r.id)) r.id = HnswUpper::kNone;
                        }
                    } else {
                        auto pf_sq4u = [&](uint32_t id) {
                            if (id < N) {
                                const uint8_t* p = sq4uAt(id);
                                for (int cl = 0; cl < sq4u_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                            }
                        };
                        auto sq4u_d1 = [&](uint32_t id) -> float {
                            return sq4u_int_score
                                       ? static_cast<float>(sq4u::S_kernel(sq4uAt(id), ctx.q_sq4u.data(), STRIDE))
                                       : sq4uDist1(id, ctx.q_sq4u.data(), st.q_sq4u_qq2);
                        };
                        auto sq4u_dN = [&](const uint32_t* ids, int cnt, float* out) {
                            if (sq4u_int_score) {
                                for (int k = 0; k < cnt; ++k) out[k] = sq4u_d1(ids[k]);
                            } else {
                                sq4uDistN(ids, cnt, ctx.q_sq4u.data(), st.q_sq4u_qq2, out);
                            }
                        };
                        r = hnsw_upper_.descendBatch(sq4u_d1, sq4u_dN, pf_sq4u, alive_id);
                    }
                    if (r.id == HnswUpper::kNone) {
                        auto raw_d1 = [&](uint32_t id) -> float {
                            return sq4u_int_score
                                       ? static_cast<float>(sq4u::S_kernel(sq4uAt(id), ctx.q_sq4u.data(), STRIDE))
                                       : sq4uDist1(id, ctx.q_sq4u.data(), st.q_sq4u_qq2);
                        };
                        float bd = std::numeric_limits<float>::infinity();
                        for (uint32_t ep : entry_points_) {
                            if (!alive_id(ep)) continue;
                            const float d = raw_d1(ep);
                            if (d < bd) {
                                bd = d;
                                r.id = ep;
                                r.dist = d;
                            }
                        }
                        if (r.id == HnswUpper::kNone && N > 0 && alive_id(0)) {
                            r.id = 0;
                            r.dist = raw_d1(0);
                        }
                    }
                    if (r.id != HnswUpper::kNone) {
                        if (st.use_ht) {
                            ctx.vis_ht.check_and_mark(r.id);
                        } else {
                            mark_vis_dirty(r.id, ctx.vis, ctx.vis_dirty);
                        }
                        if (sq4u_int_score)
                            ctx.ilp.insert(r.id, static_cast<int32_t>(r.dist));
                        else
                            ctx.lp.insert(r.id, r.dist);
                    }
                    if (advance_slot(s)) {
                        st.active = true;
                        return true;
                    }
                    finish_slot(s);
                }
                sl[s].active = false;
                return false;
            };

            for (int s = 0; s < G; ++s) {
                if (init_slot(s)) ++active_cnt;
            }

            while (active_cnt > 0) {
                // Stage A: load neighbor list of each active slot, mark visited, issue prefetches
                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active) continue;
                    Slot& st = sl[s];
                    SearchContext& ctx = ctxs[s];
                    const SoAGraph::NeighborView u_csr = graph_->getNeighbors(st.cur_x);
                    const uint32_t* u_ids = u_csr.data;
                    size_t u_cnt = u_csr.size();
                    st.unvis_cnt = 0;
                    st.coloc_cnt = 0;
                    if (u_cnt == 0 && !HAS_DYN) continue;
                    if (u_cnt > 0 && st.use_ht && !ctx.vis_ht.can_fit(u_cnt)) [[unlikely]] {
                        ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                        st.use_ht = false;
                    }

                    if constexpr (COLOC) {
                        const uint8_t* u_blk = coloc_base + graph_->edgeOffset(st.cur_x) * static_cast<size_t>(STRIDE);
                        const size_t blk_bytes = std::min<size_t>(u_cnt * static_cast<size_t>(STRIDE), 2048);
                        for (size_t off = 256; off < blk_bytes; off += 64) af_pf_l1(u_blk + off);
                        st.coloc_ids = u_ids;
                        st.coloc_blk = u_blk;
                        st.coloc_cnt = u_cnt;
                    } else {
                        const bool use_sq4u_vfp = (N * static_cast<size_t>(STRIDE) <= (32ULL << 20));
                        auto stageA_loop = [&](auto use_ht_c) __attribute__((always_inline)) {
                            constexpr bool kUseHt = decltype(use_ht_c)::value;
                            const bool ht_epoch = ctx.vis_ht.epoch_mode_;
                            if (!use_sq4u_vfp) {
                                for (int pf = 0; pf < eff_pfah && static_cast<size_t>(pf) < u_cnt; ++pf) {
                                    const uint32_t pid = u_ids[pf];
                                    if (pid < N) {
                                        const uint8_t* vp =
                                            sq4u_base + static_cast<size_t>(pid) * static_cast<size_t>(STRIDE);
                                        for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(vp + 64 * c, 0, 1);
                                    }
                                }
                            }
                            for (size_t ni = 0; ni < u_cnt; ++ni) {
                                if constexpr (!kUseHt) {
                                    if (vis_words > 16384 && ni + 8 < u_cnt) {
                                        const uint32_t pid = u_ids[ni + 8];
                                        if (pid < N) __builtin_prefetch(ctx.vis.data() + (pid >> 6), 1, 1);
                                    }
                                }
                                if (!use_sq4u_vfp && ni + static_cast<size_t>(eff_pfah) < u_cnt) {
                                    const uint32_t pid = u_ids[ni + static_cast<size_t>(eff_pfah)];
                                    if (pid < N) {
                                        const uint8_t* vp =
                                            sq4u_base + static_cast<size_t>(pid) * static_cast<size_t>(STRIDE);
                                        for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(vp + 64 * c, 0, 1);
                                    }
                                }
                                const uint32_t u = u_ids[ni];
                                if (u >= N) [[unlikely]]
                                    continue;
                                if constexpr (HAS_DYN) {
                                    if (graph_->isTombstone(u)) [[unlikely]]
                                        continue;
                                }
                                if constexpr (kUseHt) {
                                    if (ht_epoch ? ctx.vis_ht.check_and_mark_epoch(u)
                                                 : ctx.vis_ht.check_and_mark_large(u))
                                        continue;
                                } else {
                                    const uint64_t w = u >> 6;
                                    const uint64_t bit = 1ULL << (u & 63);
                                    uint64_t& word = ctx.vis[w];
                                    if (word & bit) continue;
                                    word |= bit;
                                    ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                                }
                                const uint8_t* vp = sq4u_base + static_cast<size_t>(u) * static_cast<size_t>(STRIDE);
                                for (int c = 0; c < rec_cl; ++c) af_pf_l1(vp + 64 * c);
                                st.unvis_ids[st.unvis_cnt] = u;
                                st.unvis_ptrs[st.unvis_cnt] = vp;
                                if (++st.unvis_cnt == 128) [[unlikely]] {
                                    [&]() __attribute__((noinline, cold)) {
                                        if (sq4u_int_score) {
                                            sq4u_score_unvis_lp<STRIDE, 0, true, IntBeamPool, USE_TERM_EPS>(
                                                st.ec, st.unvis_ids, st.unvis_ptrs, 128, ctx.ilp, st.ext_s_thr);
                                        } else {
                                            sq4u_score_unvis_lp<STRIDE, 0, false>(st.ec, st.unvis_ids, st.unvis_ptrs,
                                                                                  128, ctx.lp);
                                        }
                                        st.unvis_cnt = 0;
                                    }();
                                }
                            }
                        };
                        if (u_cnt > 0) {
                            if (st.use_ht)
                                stageA_loop(std::true_type{});
                            else
                                stageA_loop(std::false_type{});
                        }
                        if constexpr (HAS_DYN) {
                            const SoAGraph::NeighborView ov = graph_->getOverflow(st.cur_x);
                            if (ov.size() > 0) {
                                u_ids = ov.data;
                                u_cnt = ov.size();
                                if (st.use_ht && !ctx.vis_ht.can_fit(u_cnt)) [[unlikely]] {
                                    ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                                    st.use_ht = false;
                                }
                                if (st.use_ht)
                                    stageA_loop(std::true_type{});
                                else
                                    stageA_loop(std::false_type{});
                            }
                        }
                    }
                }

                // Stage B: score all prefetched unvisited neighbors and update each slot's BeamPool
                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active) continue;
                    Slot& st = sl[s];
                    SearchContext& ctx = ctxs[s];
                    if constexpr (COLOC) {
                        if (st.coloc_cnt > 0) {
                            if (sq4u_int_score) {
                                sq4u_score_coloc_sbv_lp<STRIDE, false, true, IntBeamPool, USE_TERM_EPS>(
                                    st.ec, st.coloc_ids, st.coloc_blk, st.coloc_cnt, N, ctx.ilp, st.use_ht, ctx.vis_ht,
                                    ctx.vis, ctx.vis_dirty, st.ext_s_thr);
                            } else {
                                sq4u_score_coloc_sbv_lp_float<STRIDE, false>(st.ec, st.coloc_ids, st.coloc_blk,
                                                                             st.coloc_cnt, N, ctx.lp, st.use_ht,
                                                                             ctx.vis_ht, ctx.vis, ctx.vis_dirty);
                            }
                            st.coloc_cnt = 0;
                        }
                    } else {
                        if (st.unvis_cnt == 0) continue;
                        if (sq4u_int_score) {
                            sq4u_score_unvis_lp<STRIDE, 0, true, IntBeamPool, USE_TERM_EPS>(
                                st.ec, st.unvis_ids, st.unvis_ptrs, st.unvis_cnt, ctx.ilp, st.ext_s_thr);
                        } else {
                            sq4u_score_unvis_lp<STRIDE, 0, false>(st.ec, st.unvis_ids, st.unvis_ptrs, st.unvis_cnt,
                                                                  ctx.lp);
                        }
                        st.unvis_cnt = 0;
                    }
                }

                // Stage C: advance each slot, finish & refill completed slots immediately
                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active) continue;
                    if (!advance_slot(s)) {
                        finish_slot(s);
                        if (!init_slot(s)) --active_cnt;
                    }
                }
            }
        }
    }
}

template <int PD_DMAIN_T, bool INT_SCORE, int PF_AHEAD = 0>
__attribute__((always_inline)) inline void pdsq8_score_unvis_dispatch(int pd_dmain, const int8_t* q_pd_i8,
                                                                      float pdsq8_bias, float pdsq8_scale,
                                                                      const uint32_t* unvis_ids,
                                                                      const uint8_t* const* unvis_ptrs, int unvis_cnt,
                                                                      BeamPool& lp) {
#if defined(__AVX512BW__) || defined(__AVX2__)
    if constexpr (PD_DMAIN_T > 0) {
        pdsq8_score_unvis_fixed<PD_DMAIN_T, INT_SCORE, PF_AHEAD>(q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids,
                                                                 unvis_ptrs, unvis_cnt, lp);
    } else if (pd_dmain == 192) {
        pdsq8_score_unvis_fixed<192, INT_SCORE, PF_AHEAD>(q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids, unvis_ptrs,
                                                          unvis_cnt, lp);
    } else if (pd_dmain == 256) {
        pdsq8_score_unvis_fixed<256, INT_SCORE, PF_AHEAD>(q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids, unvis_ptrs,
                                                          unvis_cnt, lp);
    } else {
        af_unreachable();
    }
#else
    (void)pd_dmain;
    pdsq8_score_unvis_lp<INT_SCORE>(pd_dmain, q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids, unvis_ptrs, unvis_cnt, lp);
#endif
}

template <int G, bool HAS_DYN, int PD_DMAIN_T, bool USE_TERM_EPS>
void ArcFlareIndex::runBatchPdsq8Interleaved(const float* queries, int nq, int dim, const SearchParameters& params,
                                             int nt, uint32_t* out_ids, float* out_dists) const {
#ifndef _OPENMP
    (void)nt;
#endif
    const size_t N = graph_->size();
    const int Draw = prop_.dimension;
    const int pd_dmain = (PD_DMAIN_T > 0) ? PD_DMAIN_T : raw_pdsq8_dmain_;
    const int pd_cl = pd_dmain / 64;
    const uint8_t* const pd_base = raw_pdsq8_codes_.data();
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
    const int lp_ef = std::max(k_out, (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128));
    const int NO_IMPROVE_LIMIT = std::max(1, lp_ef * 2 / 3);
    const size_t vis_words = (N + 63) / 64;
    const size_t qpad_dim = static_cast<size_t>(Draw);

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr int kPdQMax = 127;
#else
    constexpr int kPdQMax = 63;
#endif

    constexpr int kTile = 32;
    const int n_tiles = (nq + kTile - 1) / kTile;
    const size_t pd_refine_n = (params.rerank_n > 0) ? static_cast<size_t>(params.rerank_n)
                                                     : std::max<size_t>(20, static_cast<size_t>(k_out) * 2);
    const float pd_term_eps = params.term_eps;
    const bool ht_eligible = (vis_words >= 8192ULL) && (lp_ef <= 32);
    const size_t ht_cap = (lp_ef <= 24) ? 2048 : 4096;
    const bool direct_pool = (pd_refine_n <= static_cast<size_t>(lp_ef));

    struct Slot {
        int qi = 0;
        const float* q_ptr = nullptr;
        uint32_t cur_x = 0;
        uint32_t pf_pred = UINT32_MAX;
        int no_improve_cnt = 0;
        float d_k_prev = std::numeric_limits<float>::max();
        float pdsq8_bias = 0.0f;
        float pdsq8_scale = 0.0f;
        alignas(64) int8_t q_pd_i8[256] = {};
        int unvis_cnt = 0;
        bool use_ht = false;
        bool active = false;
        alignas(64) uint32_t unvis_ids[129];
        alignas(64) const uint8_t* unvis_ptrs[129];
    };

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
        std::vector<SearchContext>& ctxs = get_tl_batch_ctxs(G);
        std::array<Slot, G> sl;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int ti = 0; ti < n_tiles; ++ti) {
            const int q0 = ti * kTile;
            const int b = std::min(kTile, nq - q0);
            int next_bi = 0;
            int active_cnt = 0;

            auto finish_slot = [&](int s) __attribute__((always_inline)) {
                const int qi = sl[s].qi;
                finalizeInterleavedSlot(sl[s].q_ptr, Draw, params, ctxs[s], true, false, 0, 0,
                                        out_ids + static_cast<size_t>(qi) * k_out,
                                        out_dists ? (out_dists + static_cast<size_t>(qi) * k_out) : nullptr);
            };

            auto advance_slot = [&](int s) __attribute__((always_inline)) -> bool {
                BeamPool& lp = ctxs[s].lp;
                if (!lp.has_next()) return false;
                const float dx = lp.dists_[lp.cur_];
                if constexpr (USE_TERM_EPS) {
                    const float bos = (sl[s].pdsq8_scale > 0.0f) ? (sl[s].pdsq8_bias / sl[s].pdsq8_scale) : 0.0f;
                    if (pdsq8_term_stop(dx, lp, k_out, pd_term_eps, true, bos)) return false;
                }
                const uint32_t x = lp.pop();
                if (!direct_pool) ctxs[s].results.push_back({dx, x});
                if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, sl[s].d_k_prev, sl[s].no_improve_cnt)) return false;
                sl[s].cur_x = x;
                if (x != sl[s].pf_pred) graph_->prefetchNeighborsFull(x);
                if (lp.cur_ < lp.size_) {
                    const uint32_t nxt = BeamPool::rawid(lp.ids_[lp.cur_]);
                    sl[s].pf_pred = nxt;
                    graph_->prefetchNeighborsFull(nxt);
                } else {
                    sl[s].pf_pred = UINT32_MAX;
                }
                return true;
            };

            auto init_slot = [&](int s) -> bool {
                while (next_bi < b) {
                    const int bi = next_bi++;
                    const int qi = q0 + bi;
                    SearchContext& ctx = ctxs[s];
                    Slot& st = sl[s];
                    const float* query = queries + static_cast<size_t>(qi) * dim;
                    const float* q_ptr = prepare_query_norm_pad(query, dim, Draw, qpad_dim, true, ctx);

                    if (!prepare_pdsq8_slot_query<USE_TERM_EPS>(q_ptr, Draw, pd_dmain, raw_pdsq8_lo_.data(),
                                                                raw_pdsq8_step_.data(), kPdQMax, st.q_pd_i8,
                                                                st.pdsq8_bias, st.pdsq8_scale)) {
                        searchImplFlat(query, dim, params, ctx, false, out_ids + static_cast<size_t>(qi) * k_out,
                                       out_dists ? (out_dists + static_cast<size_t>(qi) * k_out) : nullptr, nullptr);
                        continue;
                    }
                    st.qi = qi;
                    st.q_ptr = q_ptr;
                    st.pf_pred = UINT32_MAX;
                    st.no_improve_cnt = 0;
                    st.d_k_prev = std::numeric_limits<float>::max();
                    st.unvis_cnt = 0;
                    st.use_ht = ht_eligible;

                    reset_visited_for_query(ctx, st.use_ht, ht_cap, vis_words, N);
                    if (!direct_pool) {
                        ctx.results.clear();
                        if (ctx.results.capacity() < static_cast<size_t>(k_beam * 30))
                            ctx.results.reserve(static_cast<size_t>(k_beam * 30));
                    }
                    ctx.lp.reset(lp_ef);

                    HnswUpper::DescendResult r =
                        pdsq8_descend_upper<true>(hnsw_upper_, entry_points_, raw_pdsq8_codes_, upper_pdsq8_codes_, N,
                                                  pd_dmain, st.q_pd_i8, st.pdsq8_bias, st.pdsq8_scale);
                    if (r.id != HnswUpper::kNone) {
                        if (st.use_ht) {
                            ctx.vis_ht.check_and_mark(r.id);
                        } else {
                            mark_vis_dirty(r.id, ctx.vis, ctx.vis_dirty);
                        }
                        ctx.lp.insert(r.id, r.dist);
                    }
                    if (advance_slot(s)) {
                        st.active = true;
                        return true;
                    }
                    finish_slot(s);
                }
                sl[s].active = false;
                return false;
            };

            for (int s = 0; s < G; ++s) {
                if (init_slot(s)) ++active_cnt;
            }

            while (active_cnt > 0) {
                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active) continue;
                    Slot& st = sl[s];
                    SearchContext& ctx = ctxs[s];
                    const SoAGraph::NeighborView nbrs = graph_->getNeighbors(st.cur_x);
                    const uint32_t* ids = nbrs.data;
                    size_t cnt = nbrs.size();
                    st.unvis_cnt = 0;
                    if (cnt == 0 && !HAS_DYN) continue;
                    if (cnt > 0 && st.use_ht && !ctx.vis_ht.can_fit(cnt)) [[unlikely]] {
                        ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                        st.use_ht = false;
                    }
                    constexpr int kPdCl = (PD_DMAIN_T > 0) ? (PD_DMAIN_T / 64) : 0;
                    const int n_pd_cl = (kPdCl > 0) ? kPdCl : pd_cl;
                    auto pd_stageA = [&](auto use_ht_c) __attribute__((always_inline)) {
                        constexpr bool kUseHt = decltype(use_ht_c)::value;
                        const bool ht_epoch = ctx.vis_ht.epoch_mode_;
                        for (size_t ni = 0; ni < cnt; ++ni) {
                            if constexpr (!kUseHt) {
                                if (vis_words > 16384 && ni + 8 < cnt) {
                                    const uint32_t pid = ids[ni + 8];
                                    if (pid < N) __builtin_prefetch(ctx.vis.data() + (pid >> 6), 1, 1);
                                }
                            }
                            const uint32_t u = ids[ni];
                            if (u >= N) [[unlikely]]
                                continue;
                            if constexpr (HAS_DYN) {
                                if (graph_->isTombstone(u)) [[unlikely]]
                                    continue;
                            }
                            if constexpr (kUseHt) {
                                if (ht_epoch ? ctx.vis_ht.check_and_mark_epoch(u) : ctx.vis_ht.check_and_mark_large(u))
                                    continue;
                            } else {
                                const uint64_t w = u >> 6;
                                const uint64_t bit = 1ULL << (u & 63);
                                uint64_t& word = ctx.vis[w];
                                if (word & bit) continue;
                                word |= bit;
                                ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                            }
                            const uint8_t* vp = pd_base + static_cast<size_t>(u) * static_cast<size_t>(pd_dmain);
                            if (st.unvis_cnt < 8) {
                                for (int cl = 0; cl < n_pd_cl; ++cl) af_pf_l1(vp + 64 * cl);
                            }
                            st.unvis_ids[st.unvis_cnt] = u;
                            st.unvis_ptrs[st.unvis_cnt] = vp;
                            if (++st.unvis_cnt == 128) [[unlikely]] {
                                [&]() __attribute__((noinline, cold)) {
                                    pdsq8_score_unvis_dispatch<PD_DMAIN_T, true, 8>(pd_dmain, st.q_pd_i8, st.pdsq8_bias,
                                                                                    st.pdsq8_scale, st.unvis_ids,
                                                                                    st.unvis_ptrs, 128, ctx.lp);
                                    st.unvis_cnt = 0;
                                }();
                            }
                        }
                    };
                    if (cnt > 0) {
                        if (st.use_ht)
                            pd_stageA(std::true_type{});
                        else
                            pd_stageA(std::false_type{});
                    }
                    if constexpr (HAS_DYN) {
                        const SoAGraph::NeighborView ov = graph_->getOverflow(st.cur_x);
                        if (ov.size() > 0) {
                            ids = ov.data;
                            cnt = ov.size();
                            if (st.use_ht && !ctx.vis_ht.can_fit(cnt)) [[unlikely]] {
                                ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                                st.use_ht = false;
                            }
                            if (st.use_ht)
                                pd_stageA(std::true_type{});
                            else
                                pd_stageA(std::false_type{});
                        }
                    }
                }

                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active || sl[s].unvis_cnt == 0) continue;
                    Slot& st = sl[s];
                    pdsq8_score_unvis_dispatch<PD_DMAIN_T, true, 8>(pd_dmain, st.q_pd_i8, st.pdsq8_bias, st.pdsq8_scale,
                                                                    st.unvis_ids, st.unvis_ptrs, st.unvis_cnt,
                                                                    ctxs[s].lp);
                    st.unvis_cnt = 0;
                }

                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active) continue;
                    if (!advance_slot(s)) {
                        finish_slot(s);
                        if (!init_slot(s)) --active_cnt;
                    }
                }
            }
        }
    }
}

template <int PD_DMAIN_T, bool USE_TERM_EPS>
__attribute__((noinline)) static bool runPdsq8DirectOneImpl(
    const SoAGraph* graph_, const HnswUpper& hnsw_upper_, const std::vector<uint32_t>& entry_points_,
    const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& raw_pdsq8_codes_,
    const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& upper_pdsq8_codes_, const std::vector<float>& raw_pdsq8_lo_,
    const std::vector<float>& raw_pdsq8_step_, int raw_pdsq8_dmain_, int Draw, const float* query, int dim,
    const SearchParameters& params, SearchContext& ctx, const float*& q_ptr_out) {
    const size_t N = graph_->size();
    const int pd_dmain = (PD_DMAIN_T > 0) ? PD_DMAIN_T : raw_pdsq8_dmain_;
    const int pd_cl = pd_dmain / 64;
    const uint8_t* const pd_base = raw_pdsq8_codes_.data();
    const float* const pd_lo = raw_pdsq8_lo_.data();
    const float* const pd_step = raw_pdsq8_step_.data();
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
    const int lp_ef = std::max(k_out, (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128));
    const int NO_IMPROVE_LIMIT = std::max(1, lp_ef * 2 / 3);
    const size_t vis_words = (N + 63) / 64;
    const size_t qpad_dim = static_cast<size_t>(Draw);

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr int kPdQMax = 127;
#else
    constexpr int kPdQMax = 63;
#endif

    const float* q_ptr = prepare_query_norm_pad(query, dim, Draw, qpad_dim, true, ctx);

    alignas(64) int8_t q_pd_i8[256];
    float pdsq8_bias = 0.0f, pdsq8_scale = 0.0f;
    if (!prepare_pdsq8_slot_query<USE_TERM_EPS>(q_ptr, Draw, pd_dmain, pd_lo, pd_step, kPdQMax, q_pd_i8, pdsq8_bias,
                                                pdsq8_scale)) {
        return false;
    }

    const size_t pd_refine_n = (params.rerank_n > 0) ? static_cast<size_t>(params.rerank_n)
                                                     : std::max<size_t>(20, static_cast<size_t>(k_out) * 2);
    const float pd_term_eps = params.term_eps;
    const bool ht_eligible = (vis_words >= 8192ULL) && (lp_ef <= 32);
    const size_t ht_cap = (lp_ef <= 24) ? 2048 : 4096;
    const bool direct_pool = (pd_refine_n <= static_cast<size_t>(lp_ef));
    bool use_ht = ht_eligible;
    reset_visited_for_query(ctx, use_ht, ht_cap, vis_words, N);
    if (!direct_pool) {
        ctx.results.clear();
        if (ctx.results.capacity() < static_cast<size_t>(k_beam * 30))
            ctx.results.reserve(static_cast<size_t>(k_beam * 30));
    }
    ctx.lp.reset(lp_ef);

    HnswUpper::DescendResult r =
        pdsq8_descend_upper<true>(hnsw_upper_, entry_points_, raw_pdsq8_codes_, upper_pdsq8_codes_, N, pd_dmain,
                                  q_pd_i8, pdsq8_bias, pdsq8_scale);
    if (r.id != HnswUpper::kNone) {
        if (use_ht) {
            ctx.vis_ht.check_and_mark(r.id);
        } else {
            mark_vis_dirty(r.id, ctx.vis, ctx.vis_dirty);
        }
        ctx.lp.insert(r.id, r.dist);
    }

    const float pd_bos = USE_TERM_EPS ? ((pdsq8_scale > 0.0f) ? (pdsq8_bias / pdsq8_scale) : 0.0f) : 0.0f;
    float d_k_prev = std::numeric_limits<float>::max();
    int no_improve_cnt = 0;
    uint64_t visits = 0;
    alignas(64) uint32_t unvis_ids[128];
    alignas(64) const uint8_t* unvis_ptrs[128];
    while (ctx.lp.has_next()) {
        const float dx = ctx.lp.dists_[ctx.lp.cur_];
        if constexpr (USE_TERM_EPS) {
            if (pdsq8_term_stop(dx, ctx.lp, k_out, pd_term_eps, true, pd_bos)) break;
        }
        const uint32_t x = ctx.lp.pop();
        uint32_t pf2_pred = UINT32_MAX;
        if (ctx.lp.cur_ < ctx.lp.size_) {
            const uint32_t nxt = BeamPool::rawid(ctx.lp.ids_[ctx.lp.cur_]);
            pf2_pred = nxt;
            graph_->prefetchNeighborsFull(nxt);
        }
        ++visits;
        if (!direct_pool) ctx.results.push_back({dx, x});
        if (check_no_improve(ctx.lp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) break;

        const SoAGraph::NeighborView pd_nbrs = graph_->getNeighbors(x);
        const uint32_t* pd_ids = pd_nbrs.data;
        const size_t pd_cnt = pd_nbrs.size();
        if (pd_cnt == 0) continue;
        if (use_ht && !ctx.vis_ht.can_fit(pd_cnt)) [[unlikely]] {
            ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
            use_ht = false;
        }

        for (size_t chunk_start = 0; chunk_start < pd_cnt; chunk_start += 128) {
            const size_t chunk_end = std::min(pd_cnt, chunk_start + 128);
            const int unvis_cnt =
                use_ht
                    ? pdsq8_collect_unvis<true, PD_DMAIN_T>(pd_ids, chunk_start, chunk_end, N, pd_base, pd_dmain, pd_cl,
                                                            ctx.vis_ht, ctx.vis, ctx.vis_dirty, unvis_ids, unvis_ptrs)
                    : pdsq8_collect_unvis<false, PD_DMAIN_T>(pd_ids, chunk_start, chunk_end, N, pd_base, pd_dmain,
                                                             pd_cl, ctx.vis_ht, ctx.vis, ctx.vis_dirty, unvis_ids,
                                                             unvis_ptrs);
            pdsq8_score_unvis_dispatch<PD_DMAIN_T, true, 8>(pd_dmain, q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids,
                                                            unvis_ptrs, unvis_cnt, ctx.lp);
        }

        if (ctx.lp.cur_ < ctx.lp.size_) {
            const uint32_t new_front = BeamPool::rawid(ctx.lp.ids_[ctx.lp.cur_]);
            if (new_front != pf2_pred) {
                graph_->prefetchNeighborsFull(new_front);
            }
        }
    }

    ctx.stats.hnsw_seed_id = r.id;
    ctx.stats.hnsw_seed_dist = r.dist;
    ctx.stats.hnsw_seed_evals = r.evals;
    ctx.stats.visits = visits;
    ctx.stats.pool = direct_pool ? std::min<uint64_t>(ctx.lp.size_, pd_refine_n) : ctx.results.size();
    q_ptr_out = q_ptr;
    return true;
}

bool ArcFlareIndex::runPdsq8DirectOne(const float* query, int dim, const SearchParameters& params, SearchContext& ctx,
                                      uint32_t* flat_ids, float* flat_dists) const {
    const float* q_ptr = nullptr;
    bool ok = false;
    auto call_pd = [&]<int PD_DMAIN_T>() {
        if (params.term_eps >= 0.0f) [[unlikely]] {
            return runPdsq8DirectOneImpl<PD_DMAIN_T, true>(
                graph_.get(), hnsw_upper_, entry_points_, raw_pdsq8_codes_, upper_pdsq8_codes_, raw_pdsq8_lo_,
                raw_pdsq8_step_, raw_pdsq8_dmain_, prop_.dimension, query, dim, params, ctx, q_ptr);
        }
        return runPdsq8DirectOneImpl<PD_DMAIN_T, false>(
            graph_.get(), hnsw_upper_, entry_points_, raw_pdsq8_codes_, upper_pdsq8_codes_, raw_pdsq8_lo_,
            raw_pdsq8_step_, raw_pdsq8_dmain_, prop_.dimension, query, dim, params, ctx, q_ptr);
    };
    if (raw_pdsq8_dmain_ == 64)
        ok = call_pd.template operator()<64>();
    else if (raw_pdsq8_dmain_ == 128)
        ok = call_pd.template operator()<128>();
    else
        ok = call_pd.template operator()<0>();
    if (!ok) return false;
    finalizeInterleavedSlot(q_ptr, prop_.dimension, params, ctx, true, false, 0, 0, flat_ids, flat_dists);
    return true;
}

void ArcFlareIndex::runBatchPdsq8Direct(const float* queries, int nq, int dim, const SearchParameters& params, int nt,
                                        uint32_t* out_ids, float* out_dists) const {
#ifndef _OPENMP
    (void)nt;
#endif
    const int Draw = prop_.dimension;
    const int D = (d_eff_ > 0) ? d_eff_ : Draw;
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
    const size_t qpad_dim = std::max<size_t>(static_cast<size_t>(D),
                                             rpq_raw_space_ ? static_cast<size_t>(routingPQM()) * routingPQDSub() : 0u);

    const int kTile = std::max(1, std::min(64, (nq + std::max(1, nt) * 4 - 1) / (std::max(1, nt) * 4)));
    const int n_tiles = (nq + kTile - 1) / kTile;

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
        SearchContext& ctx = get_tl_batch_ctxs(1)[0];
        ctx.q_padded.assign(qpad_dim, 0.f);
        ctx.results.reserve(static_cast<size_t>(k_beam * 30));

        auto run_pd_tiles = [&]<int PD_DMAIN_T>(std::integral_constant<int, PD_DMAIN_T>) {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int ti = 0; ti < n_tiles; ++ti) {
                const int q0 = ti * kTile;
                const int q1 = std::min(nq, q0 + kTile);
                for (int qi = q0; qi < q1; ++qi) {
                    const float* query = queries + static_cast<size_t>(qi) * dim;
                    uint32_t* ids_dst = out_ids + static_cast<size_t>(qi) * k_out;
                    float* dists_dst = out_dists ? (out_dists + static_cast<size_t>(qi) * k_out) : nullptr;
                    const float* q_ptr = nullptr;
                    const bool ok =
                        (params.term_eps >= 0.0f)
                            ? runPdsq8DirectOneImpl<PD_DMAIN_T, true>(graph_.get(), hnsw_upper_, entry_points_,
                                                                      raw_pdsq8_codes_, upper_pdsq8_codes_,
                                                                      raw_pdsq8_lo_, raw_pdsq8_step_, raw_pdsq8_dmain_,
                                                                      prop_.dimension, query, dim, params, ctx, q_ptr)
                            : runPdsq8DirectOneImpl<PD_DMAIN_T, false>(graph_.get(), hnsw_upper_, entry_points_,
                                                                       raw_pdsq8_codes_, upper_pdsq8_codes_,
                                                                       raw_pdsq8_lo_, raw_pdsq8_step_, raw_pdsq8_dmain_,
                                                                       prop_.dimension, query, dim, params, ctx, q_ptr);
                    if (ok) {
                        finalizeInterleavedSlot(q_ptr, prop_.dimension, params, ctx, true, false, 0, 0, ids_dst,
                                                dists_dst);
                    } else {
                        searchImplFlat(query, dim, params, ctx, false, ids_dst, dists_dst, nullptr);
                    }
                }
            }
        };
        if (raw_pdsq8_dmain_ == 64) {
            run_pd_tiles(std::integral_constant<int, 64>{});
        } else if (raw_pdsq8_dmain_ == 128) {
            run_pd_tiles(std::integral_constant<int, 128>{});
        } else {
            run_pd_tiles(std::integral_constant<int, 0>{});
        }
    }
}

__attribute__((noinline, cold)) float ArcFlareIndex::evalRawS8Float(uint32_t id, const float* q_ptr) const {
    const int Draw = prop_.dimension;
    const int8_t* s8 = raw_s8_.data() + static_cast<size_t>(id) * raw_u8_dpad_;
    const bool has_perm = (raw_u8_perm_.size() == static_cast<size_t>(Draw));
    float acc = 0.0f;
    int j = 0;
#if defined(__AVX2__)
    if (!has_perm) {
        const __m256 c128 = _mm256_set1_ps(128.0f);
        __m256 s0 = _mm256_setzero_ps();
        for (; j + 8 <= Draw; j += 8) {
            const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(s8 + j));
            const __m256 x = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), c128);
            const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(q_ptr + j), x);
            s0 = af_fmadd256(d, d, s0);
        }
        acc = hsum_ps_avx2(s0);
    }
#endif
    for (; j < Draw; ++j) {
        const float qj = has_perm ? q_ptr[raw_u8_perm_[static_cast<size_t>(j)]] : q_ptr[j];
        const float diff = qj - static_cast<float>(static_cast<int>(s8[j]) + 128);
        acc += diff * diff;
    }
    return acc;
}

template <int STRIDE, bool COLOC, bool USE_TERM_EPS>
__attribute__((noinline)) bool ArcFlareIndex::runSq4uDirectOne1TImpl(const float* query, int dim,
                                                                     const SearchParameters& params, SearchContext& ctx,
                                                                     uint32_t* flat_ids, float* flat_dists,
                                                                     const float* preproj_sq4u,
                                                                     const PreQuantU8* pre_qu8) const {
    const size_t N = graph_->size();
    if (N == 0 || !hnsw_upper_.hasDense()) return false;
    if (upper_sq4u_codes_.size() < hnsw_upper_.dense().uid_to_gid.size() * static_cast<size_t>(STRIDE)) return false;
    if constexpr (COLOC) {
        if (sq4u_nbr_blocks_.size() < graph_->edgeCount() * static_cast<size_t>(STRIDE)) return false;
    }

    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
    int lp_ef = (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128);
    if (lp_ef < k_out) lp_ef = k_out;
    const size_t auto_sq4u_rr =
        (params.rerank_n > 0)
            ? static_cast<size_t>(params.rerank_n)
            : std::min<size_t>(static_cast<size_t>(lp_ef), std::max<size_t>(48, static_cast<size_t>(k_out) * 4));
    const bool direct_pool = (params.rerank_factor >= 0 && auto_sq4u_rr <= static_cast<size_t>(lp_ef) &&
                              !graph_->hasTombstones() && hasRawStore());

    ctx.stats = {};
    ctx.final_results.clear();
    if (!direct_pool) {
        ctx.results.clear();
        ctx.results.reserve(static_cast<size_t>(k_beam * 30));
    }
    ctx.ilp.reset(lp_ef);

    const int Draw = prop_.dimension;
    const int D = (d_eff_ > 0) ? d_eff_ : Draw;
    const size_t qpad_dim = std::max<size_t>(static_cast<size_t>(D),
                                             rpq_raw_space_ ? static_cast<size_t>(routingPQM()) * routingPQDSub() : 0u);
    const float* q_ptr = prepare_query_norm_pad(query, dim, D, qpad_dim, is_angular_, ctx);

    bool q_u8_ok = false;
    int32_t q_u8_nsq = 0;
    int32_t q_u8_sum128 = 0;
    int q_u8_dpad_eff = 0;
    const uint8_t* q_u8_ptr = nullptr;
    if (pre_qu8 && pre_qu8->ptr && pre_qu8->dpad_eff <= raw_u8_dpad_) {
        q_u8_ok = true;
        q_u8_nsq = pre_qu8->nsq;
        q_u8_sum128 = pre_qu8->sum128;
        q_u8_dpad_eff = pre_qu8->dpad_eff;
        q_u8_ptr = pre_qu8->ptr;
    } else if (!is_angular_ && has_raw_u8_ && raw_u8_dpad_ >= Draw && raw_u8_nsq_.size() >= N &&
               raw_s8_.size() >= N * static_cast<size_t>(raw_u8_dpad_)) {
        ctx.q_u8.resize(static_cast<size_t>(raw_u8_dpad_));
        const uint32_t* perm_ptr = (raw_u8_perm_.size() == static_cast<size_t>(Draw)) ? raw_u8_perm_.data() : nullptr;
        q_u8_ok = try_quantize_query_u8_exact_perm(q_ptr, Draw, raw_u8_dpad_, perm_ptr, ctx.q_u8.data(), &q_u8_nsq,
                                                   &q_u8_sum128, &q_u8_dpad_eff);
        q_u8_ptr = ctx.q_u8.data();
    }

    const float* q_u = nullptr;
    if (has_sq4u_proj_) {
        if (preproj_sq4u) {
            q_u = preproj_sq4u;
        } else {
            ctx.q_sq4u_proj.resize(static_cast<size_t>(sq4u_dim_));
            sq4uProjectQuery(q_ptr, ctx.q_sq4u_proj.data(), q_u8_ok ? q_u8_ptr : nullptr, q_u8_ok ? q_u8_dpad_eff : -1);
            q_u = ctx.q_sq4u_proj.data();
        }
    } else {
        ctx.q_rot.resize(static_cast<size_t>(D));
        srht_->apply(q_ptr, ctx.q_rot.data());
        q_u = ctx.q_rot.data();
    }
    ctx.q_sq4u.resize(static_cast<size_t>(2) * STRIDE);
    int32_t q_sq4u_qq2 = 0;
    sq4u::prepare_query(q_u, sq4u_dim_, sq4u_lo_.data(), sq4u_step_, STRIDE, nullptr, ctx.q_sq4u.data(), &q_sq4u_qq2);

    const float sq4u_h2 = (sq4u_step_ * 0.5f) * (sq4u_step_ * 0.5f);
    const Sq4uEvalCtx<STRIDE> ec(ctx.q_sq4u.data(), q_sq4u_qq2, sq4u_step_, sq4u_h2, 0.0);

    const size_t vis_words = (N + 63) / 64;
    bool use_vis_ht = (COLOC && vis_words >= 4096ULL && lp_ef <= 64) || (!COLOC && vis_words >= 8192ULL && lp_ef <= 24);
    const size_t vis_ht_cap = COLOC ? 1024 : 2048;
    reset_visited_for_query(ctx, use_vis_ht, vis_ht_cap, vis_words, N);

    const HnswUpper::DescendResultI32 ri = sq4u_descend_dense_i32<STRIDE>(hnsw_upper_, upper_sq4u_codes_.data(), ec);
    if (ri.id == HnswUpper::kNone) return false;

    ctx.stats.hnsw_seed_id = ri.id;
    ctx.stats.hnsw_seed_dist = ec.i32_to_dist1(ri.score);
    ctx.stats.hnsw_seed_evals = ri.evals;

    if (use_vis_ht) {
        if (!ctx.vis_ht.can_fit(1)) [[unlikely]] {
            ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
            use_vis_ht = false;
            mark_vis_dirty(ri.id, ctx.vis, ctx.vis_dirty);
        } else {
            ctx.vis_ht.check_and_mark(ri.id);
        }
    } else {
        mark_vis_dirty(ri.id, ctx.vis, ctx.vis_dirty);
    }
    ctx.ilp.insert(ri.id, ri.score);

    const uint8_t* const sq4u_base = sq4u_rec_.data();
    const uint8_t* const coloc_base = sq4u_nbr_blocks_.data();
    constexpr int rec_cl = (STRIDE + 63) / 64;
    const int NO_IMPROVE_LIMIT = std::max(1, lp_ef * 2 / 3);
    const bool pf2hop_active = params.pf2hop;
    const bool dram_noncoloc = (!COLOC) && (sq4u_rec_.size() > (32ULL << 20));
    constexpr int kMultiPop = (STRIDE <= 64) ? 4 : 3;

    auto pf_node = [&](uint32_t nid) __attribute__((always_inline)) {
        graph_->prefetchNeighborsFull(nid);
        if constexpr (COLOC) {
            const uint8_t* pb = coloc_base + graph_->edgeOffset(nid) * static_cast<size_t>(STRIDE);
            const size_t nbytes = std::min<size_t>(graph_->neighborCount(nid) * static_cast<size_t>(STRIDE), 512);
            for (size_t off = 0; off < nbytes; off += 64) af_pf_l1(pb + off);
        }
    };
    auto pf_noncoloc_recs = [&](uint32_t nid) __attribute__((always_inline)) {
        if constexpr (!COLOC) {
            if (nid >= N) return;
            const SoAGraph::NeighborView v = graph_->getNeighbors(nid);
            const size_t pf_lim = std::min<size_t>(v.size(), static_cast<size_t>(std::max(8, 32 / rec_cl)));
            for (size_t i = 0; i < pf_lim; ++i) {
                const uint32_t pid = v.data[i];
                if (pid < N) {
                    const uint8_t* vp = sq4u_base + static_cast<size_t>(pid) * static_cast<size_t>(STRIDE);
                    for (int c = 0; c < rec_cl; ++c) af_pf_l1(vp + 64 * c);
                }
            }
        }
    };

    uint64_t n_visits = 0, n_pf2hop = 0, n_sq4u_beam = 0;
    int32_t d_k_prev = std::numeric_limits<int32_t>::max();
    int no_improve_cnt = 0;
    const float sq_term_eps = params.term_eps;
    const float term_qq2_bias = USE_TERM_EPS ? ((sq_term_eps * 0.25f) * static_cast<float>(q_sq4u_qq2)) : 0.0f;
    const float term_coeff = USE_TERM_EPS ? (1.0f + sq_term_eps) : 1.0f;
    int32_t term_cached_dk = std::numeric_limits<int32_t>::max();
    int32_t term_cached_stop = std::numeric_limits<int32_t>::max();

    while (ctx.ilp.has_next()) {
        const int32_t dx = ctx.ilp.dists_[ctx.ilp.cur_];
        int32_t ext_s_thr = std::numeric_limits<int32_t>::max();
        if constexpr (USE_TERM_EPS) {
            if (ctx.ilp.size_ >= k_out) {
                const int32_t cur_dk = ctx.ilp.dists_[k_out - 1];
                if (cur_dk != term_cached_dk) [[unlikely]] {
                    term_cached_dk = cur_dk;
                    const float rhs = term_qq2_bias + term_coeff * static_cast<float>(cur_dk);
                    term_cached_stop = (rhs >= 2147483640.0f)    ? std::numeric_limits<int32_t>::max()
                                       : (rhs <= -2147483640.0f) ? std::numeric_limits<int32_t>::min()
                                                                 : static_cast<int32_t>(std::floor(rhs));
                }
                if (dx > term_cached_stop) break;
                if (direct_pool && term_cached_stop < std::numeric_limits<int32_t>::max()) {
                    const int req_n = std::max(k_out, static_cast<int>(auto_sq4u_rr));
                    if (ctx.ilp.size_ >= req_n && ctx.ilp.dists_[req_n - 1] <= term_cached_stop) {
                        ext_s_thr = term_cached_stop + 1;
                    }
                }
            }
        }
        if constexpr (!COLOC) {
            if (dram_noncoloc && ctx.ilp.size_ >= 4) {
                uint32_t x_mp[kMultiPop];
                int32_t dx_mp[kMultiPop];
                int m = 0;
                while (m < kMultiPop && ctx.ilp.has_next()) {
                    const int32_t cdx = ctx.ilp.dists_[ctx.ilp.cur_];
                    if constexpr (USE_TERM_EPS) {
                        if (cdx > term_cached_stop) break;
                    }
                    dx_mp[m] = cdx;
                    x_mp[m] = ctx.ilp.pop();
                    ++m;
                }
                if (m == 0) break;
                if (ctx.ilp.cur_ < ctx.ilp.size_) pf_node(IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]));
                for (int b = 0; b < m; ++b) {
                    if (!direct_pool) ctx.results.push_back({static_cast<float>(dx_mp[b]), x_mp[b]});
                    graph_->prefetchNeighborsFull(x_mp[b]);
                }
                n_visits += static_cast<uint64_t>(m);
                if (k_out > 0 && ctx.ilp.size_ >= k_out) {
                    const int32_t d_k_cur = ctx.ilp.dists_[k_out - 1];
                    if (d_k_cur < d_k_prev) {
                        d_k_prev = d_k_cur;
                        no_improve_cnt = 0;
                    } else if ((no_improve_cnt += m) >= NO_IMPROVE_LIMIT) {
                        break;
                    }
                }
                alignas(64) uint32_t mp_ids[257];
                alignas(64) const uint8_t* mp_ptrs[257];
                constexpr int kPfCapMp = 16;
                int mp_cnt = 0;
                for (int b = 0; b < m; ++b) {
                    const SoAGraph::NeighborView nbrs = graph_->getNeighbors(x_mp[b]);
                    const uint32_t* nbr_ids = nbrs.data;
                    const size_t n_nbrs = nbrs.size();
                    if (n_nbrs == 0) continue;
                    if (use_vis_ht && !ctx.vis_ht.can_fit(n_nbrs)) [[unlikely]] {
                        ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                        use_vis_ht = false;
                    }
                    if (mp_cnt + static_cast<int>(n_nbrs) > 256) {
                        n_sq4u_beam += static_cast<uint64_t>(mp_cnt);
                        sq4u_score_unvis_lp<STRIDE, kPfCapMp, true, IntBeamPool, USE_TERM_EPS>(
                            ec, mp_ids, mp_ptrs, mp_cnt, ctx.ilp, ext_s_thr);
                        mp_cnt = 0;
                    }
                    if (!use_vis_ht) {
                        uint64_t* __restrict__ vis_p = ctx.vis.data();
                        uint64_t* __restrict__ dirty_p = ctx.vis_dirty.data();
                        for (size_t ni = 0; ni < n_nbrs; ++ni) {
                            if (ni + 8 < n_nbrs) {
                                const uint32_t pid = nbr_ids[ni + 8];
                                if (pid < N) __builtin_prefetch(vis_p + (pid >> 6), 1, 1);
                            }
                            const uint32_t u = nbr_ids[ni];
                            if (u >= N) [[unlikely]]
                                continue;
                            const uint64_t w = u >> 6;
                            const uint64_t bit = 1ULL << (u & 63);
                            const uint64_t prev = vis_p[w];
                            if ((prev & bit) == 0) {
                                vis_p[w] = prev | bit;
                                dirty_p[u >> 15] |= 1ULL << ((u >> 9) & 63);
                                const uint8_t* vp = sq4u_base + static_cast<size_t>(u) * static_cast<size_t>(STRIDE);
                                if (mp_cnt < kPfCapMp) {
                                    for (int c = 0; c < rec_cl; ++c) af_pf_l1(vp + 64 * c);
                                }
                                mp_ids[mp_cnt] = u;
                                mp_ptrs[mp_cnt] = vp;
                                ++mp_cnt;
                            }
                        }
                    } else {
                        const bool ht_epoch = ctx.vis_ht.epoch_mode_;
                        for (size_t ni = 0; ni < n_nbrs; ++ni) {
                            const uint32_t u = nbr_ids[ni];
                            if (u >= N) [[unlikely]]
                                continue;
                            if (ht_epoch ? ctx.vis_ht.check_and_mark_epoch(u) : ctx.vis_ht.check_and_mark_large(u))
                                continue;
                            const uint8_t* vp = sq4u_base + static_cast<size_t>(u) * static_cast<size_t>(STRIDE);
                            if (mp_cnt < kPfCapMp) {
                                for (int c = 0; c < rec_cl; ++c) af_pf_l1(vp + 64 * c);
                            }
                            mp_ids[mp_cnt] = u;
                            mp_ptrs[mp_cnt] = vp;
                            ++mp_cnt;
                        }
                    }
                }
                if (mp_cnt > 0) {
                    n_sq4u_beam += static_cast<uint64_t>(mp_cnt);
                    sq4u_score_unvis_lp<STRIDE, kPfCapMp, true, IntBeamPool, USE_TERM_EPS>(ec, mp_ids, mp_ptrs, mp_cnt,
                                                                                           ctx.ilp, ext_s_thr);
                }
                if (pf2hop_active && ctx.ilp.cur_ < ctx.ilp.size_) {
                    ++n_pf2hop;
                    const uint32_t nf = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]);
                    pf_node(nf);
                    pf_noncoloc_recs(nf);
                    const int64_t nxt2 = ctx.ilp.next_unchecked_after(ctx.ilp.cur_ + 1);
                    if (nxt2 >= 0) {
                        const uint32_t n2 = static_cast<uint32_t>(nxt2);
                        pf_node(n2);
                        pf_noncoloc_recs(n2);
                    }
                }
                continue;
            }
        }
        const uint32_t x = ctx.ilp.pop();
        uint32_t pf2_pred = UINT32_MAX;
        if (ctx.ilp.cur_ < ctx.ilp.size_) {
            const uint32_t nxt = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]);
            pf2_pred = nxt;
            pf_node(nxt);
            if (pf2hop_active) {
                const int64_t nxt2 = ctx.ilp.next_unchecked_after(ctx.ilp.cur_ + 1);
                if (nxt2 >= 0) pf_node(static_cast<uint32_t>(nxt2));
            }
        }
        if (!direct_pool) ctx.results.push_back({static_cast<float>(dx), x});
        ++n_visits;
        if (check_no_improve_i32(ctx.ilp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) break;

        const SoAGraph::NeighborView nbrs = graph_->getNeighbors(x);
        const uint32_t* nbr_ids = nbrs.data;
        const size_t n_nbrs = nbrs.size();
        if (n_nbrs > 0) {
            if (use_vis_ht && !ctx.vis_ht.can_fit(n_nbrs)) [[unlikely]] {
                ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                use_vis_ht = false;
            }
            if constexpr (COLOC) {
                const uint8_t* u_blk = coloc_base + graph_->edgeOffset(x) * static_cast<size_t>(STRIDE);
                n_sq4u_beam += sq4u_score_coloc_sbv_lp<STRIDE, true, true, IntBeamPool, USE_TERM_EPS>(
                    ec, nbr_ids, u_blk, n_nbrs, N, ctx.ilp, use_vis_ht, ctx.vis_ht, ctx.vis, ctx.vis_dirty, ext_s_thr);
            } else {
                alignas(64) uint32_t unvis_ids[129];
                alignas(64) const uint8_t* unvis_ptrs[129];
                constexpr int kPfCap1T = 16;
                auto collect_unvis_chunk = [&](auto use_ht_c, size_t chunk_start, size_t chunk_end)
                                               __attribute__((always_inline)) -> int {
                    constexpr bool kUseHt = decltype(use_ht_c)::value;
                    int unvis_cnt = 0;
                    if constexpr (!kUseHt) {
                        uint64_t* __restrict vis_p = ctx.vis.data();
                        uint64_t* __restrict dirty_p = ctx.vis_dirty.data();
                        const bool pf_vis = (ctx.vis.size() > 16384);
                        if (dram_noncoloc) {
                            for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                                if (pf_vis && ni + 8 < chunk_end) {
                                    const uint32_t pid = nbr_ids[ni + 8];
                                    if (pid < N) __builtin_prefetch(vis_p + (pid >> 6), 1, 1);
                                }
                                const uint32_t u = nbr_ids[ni];
                                if (u >= N) [[unlikely]]
                                    continue;
                                const uint64_t w = u >> 6;
                                const uint64_t bit = 1ULL << (u & 63);
                                const uint64_t prev = vis_p[w];
                                if ((prev & bit) == 0) {
                                    vis_p[w] = prev | bit;
                                    dirty_p[u >> 15] |= 1ULL << ((u >> 9) & 63);
                                    const uint8_t* vp =
                                        sq4u_base + static_cast<size_t>(u) * static_cast<size_t>(STRIDE);
                                    if (unvis_cnt < kPfCap1T) {
                                        for (int c = 0; c < rec_cl; ++c) af_pf_l1(vp + 64 * c);
                                    }
                                    unvis_ids[unvis_cnt] = u;
                                    unvis_ptrs[unvis_cnt] = vp;
                                    ++unvis_cnt;
                                }
                            }
                        } else {
                            for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                                if (pf_vis && ni + 8 < chunk_end) {
                                    const uint32_t pid = nbr_ids[ni + 8];
                                    if (pid < N) __builtin_prefetch(vis_p + (pid >> 6), 1, 1);
                                }
                                const uint32_t u = nbr_ids[ni];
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
                            const int pf_n = std::min(unvis_cnt, kPfCap1T);
                            for (int i = 0; i < pf_n; ++i) {
                                const uint8_t* vp = unvis_ptrs[i];
                                for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(vp + 64 * c, 0, 1);
                            }
                        }
                    } else {
                        const bool ht_epoch = ctx.vis_ht.epoch_mode_;
                        for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                            const uint32_t u = nbr_ids[ni];
                            if (u >= N) [[unlikely]]
                                continue;
                            if (ht_epoch ? ctx.vis_ht.check_and_mark_epoch(u) : ctx.vis_ht.check_and_mark_large(u))
                                continue;
                            const uint8_t* vp = sq4u_base + static_cast<size_t>(u) * static_cast<size_t>(STRIDE);
                            if (unvis_cnt < kPfCap1T) {
                                for (int c = 0; c < rec_cl; ++c) af_pf_l1(vp + 64 * c);
                            }
                            unvis_ids[unvis_cnt] = u;
                            unvis_ptrs[unvis_cnt] = vp;
                            ++unvis_cnt;
                        }
                    }
                    return unvis_cnt;
                };
                for (size_t chunk_start = 0; chunk_start < n_nbrs; chunk_start += 128) {
                    const size_t chunk_end = std::min(n_nbrs, chunk_start + 128);
                    const int unvis_cnt = use_vis_ht ? collect_unvis_chunk(std::true_type{}, chunk_start, chunk_end)
                                                     : collect_unvis_chunk(std::false_type{}, chunk_start, chunk_end);
                    n_sq4u_beam += static_cast<uint64_t>(unvis_cnt);
                    sq4u_score_unvis_lp<STRIDE, kPfCap1T, true, IntBeamPool, USE_TERM_EPS>(
                        ec, unvis_ids, unvis_ptrs, unvis_cnt, ctx.ilp, ext_s_thr);
                }
            }
        }

        if (pf2hop_active && ctx.ilp.cur_ < ctx.ilp.size_) {
            ++n_pf2hop;
            const uint32_t nf = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]);
            if (nf != pf2_pred) pf_node(nf);
            if constexpr (!COLOC) {
                if (dram_noncoloc) pf_noncoloc_recs(nf);
            }
            const int64_t nxt2 = ctx.ilp.next_unchecked_after(ctx.ilp.cur_ + 1);
            if (nxt2 >= 0) {
                const uint32_t n2 = static_cast<uint32_t>(nxt2);
                pf_node(n2);
                if constexpr (!COLOC) {
                    if (dram_noncoloc) pf_noncoloc_recs(n2);
                }
            }
        }
    }

    const size_t n_take =
        direct_pool ? std::min<size_t>(static_cast<size_t>(ctx.ilp.size_), auto_sq4u_rr) : ctx.results.size();
    ctx.stats.visits = n_visits;
    ctx.stats.pf2hop_hops = n_pf2hop;
    ctx.stats.sq4u_evals = ri.evals + n_sq4u_beam;
    ctx.stats.sq4u_beam_evals = n_sq4u_beam;
    ctx.stats.pool = n_take;
    finalizeInterleavedSlot(q_ptr, Draw, params, ctx, false, q_u8_ok, q_u8_nsq, q_u8_sum128, flat_ids, flat_dists,
                            q_u8_dpad_eff, q_u8_ptr, true);
    return true;
}

bool ArcFlareIndex::runSq4uDirectOne1T(const float* query, int dim, const SearchParameters& params, SearchContext& ctx,
                                       uint32_t* flat_ids, float* flat_dists, const float* preproj_sq4u,
                                       const PreQuantU8* pre_qu8) const {
    if (!is_angular_ && !is_inner_product_ && hasRawStore()) ensureRawU8();
    ensureSq4uNbrBlocks();
    ensureUpperSq4uCodes();
    const bool coloc = (sq4u_stride_ <= 64) && !sq4u_nbr_blocks_.empty();
    auto call_sq = [&]<int STRIDE>() {
        if (params.term_eps >= 0.0f) [[unlikely]] {
            return coloc ? runSq4uDirectOne1TImpl<STRIDE, true, true>(query, dim, params, ctx, flat_ids, flat_dists,
                                                                      preproj_sq4u, pre_qu8)
                         : runSq4uDirectOne1TImpl<STRIDE, false, true>(query, dim, params, ctx, flat_ids, flat_dists,
                                                                       preproj_sq4u, pre_qu8);
        }
        return coloc ? runSq4uDirectOne1TImpl<STRIDE, true, false>(query, dim, params, ctx, flat_ids, flat_dists,
                                                                   preproj_sq4u, pre_qu8)
                     : runSq4uDirectOne1TImpl<STRIDE, false, false>(query, dim, params, ctx, flat_ids, flat_dists,
                                                                    preproj_sq4u, pre_qu8);
    };
    if (sq4u_stride_ == 16) return call_sq.template operator()<16>();
    if (sq4u_stride_ == 32) return call_sq.template operator()<32>();
    if (sq4u_stride_ == 64) return call_sq.template operator()<64>();
    if (sq4u_stride_ == 128)
        return (params.term_eps >= 0.0f) ? runSq4uDirectOne1TImpl<128, false, true>(query, dim, params, ctx, flat_ids,
                                                                                    flat_dists, preproj_sq4u, pre_qu8)
                                         : runSq4uDirectOne1TImpl<128, false, false>(query, dim, params, ctx, flat_ids,
                                                                                     flat_dists, preproj_sq4u, pre_qu8);
    return false;
}

} // namespace ArcFlare
