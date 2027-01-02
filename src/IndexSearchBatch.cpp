#include "IndexSearchInternal.hpp"

namespace ArcFlare {

namespace {

// Forward declaration (defined before runBatchSq4uInterleaved).
bool run_sq42u_one_impl(const ArcFlareIndex* self, const SoAGraph* graph, const HnswUpper& hnsw_upper,
                        const std::vector<uint32_t>& entry_points, const std::vector<float>& sq4u_lo,
                        const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& sq4u_rec,
                        const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& sq4u_nbr_blocks,
                        const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& upper_sq4u_codes,
                        void (*proj_fn)(const ArcFlareIndex*, const float*, float*), bool has_sq4u_proj, int sq4u_dim,
                        int sq4u_stride, float sq4u_step, const sq42u::Sq42uMeta& meta, int Draw, int D,
                        bool is_angular, bool has_raw_store, const SRHT* srht, const float* query, int dim,
                        const SearchParameters& params, SearchContext& ctx, const float*& q_ptr_out,
                        const float* preproj_sq4u = nullptr, const QuantizedMedoidRouter* medoid_router = nullptr);

template <int G, bool COLOC>
void runBatchSq42uInterleaved(const ArcFlareIndex* self, const SoAGraph* graph, const HnswUpper& hnsw_upper,
                              const std::vector<uint32_t>& entry_points, const QuantizedMedoidRouter* medoid_router,
                              const std::vector<float>& sq4u_lo,
                              const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& sq4u_rec,
                              const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& sq4u_nbr_blocks,
                              const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& upper_sq4u_codes,
                              void (*proj_fn)(const ArcFlareIndex*, const float*, float*),
                              void (*fin_fn)(const ArcFlareIndex*, const float*, int, const SearchParameters&,
                                             SearchContext&, uint32_t*, float*),
                              void (*flat_fn)(const ArcFlareIndex*, const float*, int, const SearchParameters&,
                                              SearchContext&, uint32_t*, float*),
                              bool has_sq4u_proj, int sq4u_dim, const sq42u::Sq42uMeta& meta, int Draw, int D,
                              bool is_angular, bool has_raw_store, const SRHT* srht, const float* queries, int nq,
                              int dim, const SearchParameters& params, int nt, uint32_t* out_ids, float* out_dists);

} // namespace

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

void ArcFlareIndex::searchBatchExactFlat(const float* queries, int nq, int dim, const SearchParameters& params,
                                         int n_threads, uint32_t* out_ids, float* out_dists) const {
    if (nq <= 0 || params.k <= 0) return;
    if (dim < prop_.dimension) throw std::invalid_argument("searchBatchFlat: query dimension mismatch");
    const int k_out = params.k;
    const size_t k_lim = static_cast<size_t>(k_out);
    const size_t N = graph_ ? graph_->size() : 0;
    const int D = prop_.dimension;
    const bool ip = is_inner_product_ || prop_.metric == MetricType::InnerProduct;
    const bool ang = !ip && (is_angular_ || isAngularMetric(prop_.metric));
    const bool use_raw_flat = (D > 0) && (raw_flat_.size() >= N * static_cast<size_t>(D));
    const bool use_raw_s8 = !use_raw_flat && !ip && !ang && (D > 0) && has_raw_u8_ && raw_u8_dpad_ >= D &&
                            raw_s8_.size() >= N * static_cast<size_t>(raw_u8_dpad_);

    auto fill_empty = [&]() {
        for (int q = 0; q < nq; ++q) {
            if (out_ids) {
                std::fill(out_ids + static_cast<size_t>(q) * k_lim, out_ids + static_cast<size_t>(q + 1) * k_lim,
                          UINT32_MAX);
            }
            if (out_dists) {
                std::fill(out_dists + static_cast<size_t>(q) * k_lim, out_dists + static_cast<size_t>(q + 1) * k_lim,
                          std::numeric_limits<float>::max());
            }
        }
    };
    if (N == 0 || (!use_raw_flat && !use_raw_s8)) {
        fill_empty();
        return;
    }

    struct ExactHeapItem {
        float dist;
        uint32_t id;
    };
    auto exact_better = [](const ExactHeapItem& a, const ExactHeapItem& b) noexcept -> bool {
        return (a.dist < b.dist) || (a.dist == b.dist && a.id < b.id);
    };
    auto exact_sift_down = [&](ExactHeapItem* h, size_t n) noexcept {
        size_t i = 0;
        while (true) {
            const size_t l = 2 * i + 1;
            if (l >= n) break;
            const size_t r = l + 1;
            const size_t worst = (r < n && exact_better(h[l], h[r])) ? r : l;
            if (!exact_better(h[i], h[worst])) break;
            std::swap(h[i], h[worst]);
            i = worst;
        }
    };
    auto exact_push = [&](std::vector<ExactHeapItem>& h, float d, uint32_t ext_id) noexcept {
        const ExactHeapItem item{d, ext_id};
        if (h.size() < k_lim) {
            h.push_back(item);
            std::push_heap(h.begin(), h.end(), exact_better);
        } else if (exact_better(item, h[0])) {
            h[0] = item;
            exact_sift_down(h.data(), h.size());
        }
    };

    const bool has_tomb = graph_->hasTombstones();
    const bool has_ext = !id_to_external_.empty();
    const size_t ext_n = id_to_external_.size();
    auto map_ext = [&](uint32_t id) noexcept -> uint32_t { return (has_ext && id < ext_n) ? id_to_external_[id] : id; };

    const uint16_t* const raw_base = raw_flat_.data();
    const size_t D_sz = static_cast<size_t>(D);
    constexpr int kQTile = 64;

    auto scan_range = [&](const std::vector<float>& q_tile, int qt_n, size_t i0, size_t i1,
                          std::vector<std::vector<ExactHeapItem>>& heaps) {
        if (use_raw_flat) {
            if (!has_tomb) {
                constexpr size_t kDbBlock = 512;
                for (size_t b0 = i0; b0 < i1; b0 += kDbBlock) {
                    const size_t b1 = std::min(i1, b0 + kDbBlock);
                    for (int qi = 0; qi < qt_n; ++qi) {
                        const float* q_ptr = q_tile.data() + static_cast<size_t>(qi) * D_sz;
                        auto& h = heaps[static_cast<size_t>(qi)];
                        size_t i = b0;
                        for (; i + 8 <= b1; i += 8) {
                            alignas(32) float d8[8];
                            eval_fp16_metric_8x(q_ptr, raw_base + (i + 0) * D_sz, raw_base + (i + 1) * D_sz,
                                                raw_base + (i + 2) * D_sz, raw_base + (i + 3) * D_sz,
                                                raw_base + (i + 4) * D_sz, raw_base + (i + 5) * D_sz,
                                                raw_base + (i + 6) * D_sz, raw_base + (i + 7) * D_sz, D, ang, ip, d8);
                            for (int lane = 0; lane < 8; ++lane) {
                                const float dv = d8[lane];
                                if (h.size() < k_lim || dv <= h[0].dist) {
                                    exact_push(h, dv, map_ext(static_cast<uint32_t>(i + lane)));
                                }
                            }
                        }
                        for (; i < b1; ++i) {
                            const float dv = eval_fp16_metric(q_ptr, raw_base + i * D_sz, D, ang, ip);
                            if (h.size() < k_lim || dv <= h[0].dist) {
                                exact_push(h, dv, map_ext(static_cast<uint32_t>(i)));
                            }
                        }
                    }
                }
            } else {
                uint32_t live_ids[8];
                const uint16_t* live_ptrs[8];
                int cnt = 0;
                auto flush_live = [&]() {
                    if (cnt == 8) {
                        for (int qi = 0; qi < qt_n; ++qi) {
                            const float* q_ptr = q_tile.data() + static_cast<size_t>(qi) * D_sz;
                            auto& h = heaps[static_cast<size_t>(qi)];
                            alignas(32) float d8[8];
                            eval_fp16_metric_8x(q_ptr, live_ptrs[0], live_ptrs[1], live_ptrs[2], live_ptrs[3],
                                                live_ptrs[4], live_ptrs[5], live_ptrs[6], live_ptrs[7], D, ang, ip, d8);
                            for (int lane = 0; lane < 8; ++lane) {
                                if (h.size() < k_lim || d8[lane] <= h[0].dist) {
                                    exact_push(h, d8[lane], map_ext(live_ids[lane]));
                                }
                            }
                        }
                    } else if (cnt > 0) {
                        for (int qi = 0; qi < qt_n; ++qi) {
                            const float* q_ptr = q_tile.data() + static_cast<size_t>(qi) * D_sz;
                            auto& h = heaps[static_cast<size_t>(qi)];
                            for (int lane = 0; lane < cnt; ++lane) {
                                const float dv = eval_fp16_metric(q_ptr, live_ptrs[lane], D, ang, ip);
                                if (h.size() < k_lim || dv <= h[0].dist) {
                                    exact_push(h, dv, map_ext(live_ids[lane]));
                                }
                            }
                        }
                    }
                    cnt = 0;
                };
                for (size_t i = i0; i < i1; ++i) {
                    if (graph_->isTombstone(static_cast<uint32_t>(i))) continue;
                    live_ids[cnt] = static_cast<uint32_t>(i);
                    live_ptrs[cnt] = raw_base + i * D_sz;
                    if (++cnt == 8) flush_live();
                }
                flush_live();
            }
        } else {
            for (size_t i = i0; i < i1; ++i) {
                if (has_tomb && graph_->isTombstone(static_cast<uint32_t>(i))) continue;
                const uint32_t eid = map_ext(static_cast<uint32_t>(i));
                for (int qi = 0; qi < qt_n; ++qi) {
                    const float* q_ptr = q_tile.data() + static_cast<size_t>(qi) * D_sz;
                    auto& h = heaps[static_cast<size_t>(qi)];
                    const float dv = evalRawS8Float(static_cast<uint32_t>(i), q_ptr);
                    if (h.size() < k_lim || dv <= h[0].dist) {
                        exact_push(h, dv, eid);
                    }
                }
            }
        }
    };

    auto prepare_qtile = [&](int q0, int qt_n, std::vector<float>& q_tile) {
        q_tile.resize(static_cast<size_t>(qt_n) * D_sz);
        for (int qi = 0; qi < qt_n; ++qi) {
            const float* src = queries + static_cast<size_t>(q0 + qi) * static_cast<size_t>(dim);
            float* dst = q_tile.data() + static_cast<size_t>(qi) * D_sz;
            if (ang) {
                float nsq = 0.0f;
                for (int d = 0; d < D; ++d) nsq += src[d] * src[d];
                const float inv = (nsq > 0.0f) ? (1.0f / std::sqrt(nsq)) : 0.0f;
                for (int d = 0; d < D; ++d) dst[d] = src[d] * inv;
            } else {
                std::memcpy(dst, src, D_sz * sizeof(float));
            }
        }
    };

    auto write_tile = [&](int q0, int qt_n, std::vector<std::vector<ExactHeapItem>>& heaps) {
        for (int qi = 0; qi < qt_n; ++qi) {
            auto& h = heaps[static_cast<size_t>(qi)];
            std::sort(h.begin(), h.end(), exact_better);
            const size_t got = std::min(k_lim, h.size());
            const size_t row = static_cast<size_t>(q0 + qi) * k_lim;
            for (size_t j = 0; j < got; ++j) {
                if (out_ids) out_ids[row + j] = h[j].id;
                if (out_dists) out_dists[row + j] = h[j].dist;
            }
            for (size_t j = got; j < k_lim; ++j) {
                if (out_ids) out_ids[row + j] = UINT32_MAX;
                if (out_dists) out_dists[row + j] = std::numeric_limits<float>::max();
            }
        }
    };

    const int nt = resolveSearchThreads(n_threads);
#ifdef _OPENMP
    const bool par_queries = (nq >= nt * kQTile) || (N < 4096) || (nt <= 1);
    if (par_queries) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt) if (nt > 1 && nq > kQTile)
        for (int q0 = 0; q0 < nq; q0 += kQTile) {
            const int qt_n = std::min(kQTile, nq - q0);
            std::vector<float> q_tile;
            prepare_qtile(q0, qt_n, q_tile);
            std::vector<std::vector<ExactHeapItem>> heaps(static_cast<size_t>(qt_n));
            for (auto& h : heaps) h.reserve(k_lim);
            scan_range(q_tile, qt_n, 0, N, heaps);
            write_tile(q0, qt_n, heaps);
        }
        return;
    }
    for (int q0 = 0; q0 < nq; q0 += kQTile) {
        const int qt_n = std::min(kQTile, nq - q0);
        std::vector<float> q_tile;
        prepare_qtile(q0, qt_n, q_tile);
        std::vector<std::vector<std::vector<ExactHeapItem>>> tl_heaps(static_cast<size_t>(nt));
#pragma omp parallel num_threads(nt)
        {
            const int tid = omp_get_thread_num();
            const int nth = omp_get_num_threads();
            const size_t i0 = (N * static_cast<size_t>(tid)) / static_cast<size_t>(nth);
            const size_t i1 = (N * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nth);
            auto& lh = tl_heaps[static_cast<size_t>(tid)];
            lh.resize(static_cast<size_t>(qt_n));
            for (auto& h : lh) h.reserve(k_lim);
            if (i0 < i1) scan_range(q_tile, qt_n, i0, i1, lh);
        }
        std::vector<std::vector<ExactHeapItem>> merged(static_cast<size_t>(qt_n));
        for (int qi = 0; qi < qt_n; ++qi) {
            auto& mh = merged[static_cast<size_t>(qi)];
            mh.reserve(k_lim);
            for (int t = 0; t < nt; ++t) {
                for (const auto& item : tl_heaps[static_cast<size_t>(t)][static_cast<size_t>(qi)]) {
                    exact_push(mh, item.dist, item.id);
                }
            }
        }
        write_tile(q0, qt_n, merged);
    }
#else
    (void)nt;
    for (int q0 = 0; q0 < nq; q0 += kQTile) {
        const int qt_n = std::min(kQTile, nq - q0);
        std::vector<float> q_tile;
        prepare_qtile(q0, qt_n, q_tile);
        std::vector<std::vector<ExactHeapItem>> heaps(static_cast<size_t>(qt_n));
        for (auto& h : heaps) h.reserve(k_lim);
        scan_range(q_tile, qt_n, 0, N, heaps);
        write_tile(q0, qt_n, heaps);
    }
#endif
}

void ArcFlareIndex::searchBatchFlat(const float* queries, int nq, int dim, const SearchParameters& params,
                                    int n_threads, uint32_t* out_ids, float* out_dists) const {
    if (nq <= 0 || params.k <= 0) return;
    if (params.beam_mode == BeamMode::RaBitQ && hasRaBitQFS()) [[unlikely]] {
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
    if (!has_multi_tier_) {
        searchBatchExactFlat(queries, nq, dim, params, n_threads, out_ids, out_dists);
        return;
    }
    if (dim < prop_.dimension) throw std::invalid_argument("searchBatchFlat: query dimension mismatch");

    if (nq == 1) {
        SearchContext& ctx = get_tl_batch_ctxs(1)[0];
        searchImplFlat(queries, dim, params, ctx, false, out_ids, out_dists);
        return;
    }

    const int nt = resolveSearchThreads(n_threads);
    const int k_out = params.k;

    const bool want_sq4u =
        (params.beam_mode == BeamMode::SQ4U || (params.beam_mode == BeamMode::Auto && params.sq4u)) && hasSQ4U();
    if (want_sq4u && params.hnsw_seed) {
        ensureSq4uNbrBlocks();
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

    const bool sq4u_uniform_stride_ok =
        (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128 ||
         (sq4u_stride_ > 128 && sq4u_stride_ <= 1024 && (sq4u_stride_ % 64 == 0)));
    const bool sq42u_extra_stride_ok =
        (sq4u_stride_ == 96 || (sq4u_stride_ > 128 && sq4u_stride_ <= 1024 && (sq4u_stride_ % 32 == 0)));
    if (interleave_common && want_sq4u && (sq4u_uniform_stride_ok || sq42u_extra_stride_ok)) {
        const sq42u::Sq42uMeta sq42u_meta = sq42u::read_meta(sq4u_lo_, sq4u_dim_, sq4u_step_, sq4u_stride_);
        if (!sq42u_meta.is_uniform4b()) [[unlikely]] {
            if (has_sq4u_proj_) ensureSq4uProjI8();
            auto proj_fn = [](const ArcFlareIndex* idx, const float* qp, float* out) {
                idx->sq4uProjectQuery(qp, out);
            };
            const size_t sq42u_st = static_cast<size_t>(sq4u_stride_);
            const bool sq42u_coloc_ok = !has_dyn && (sq4u_stride_ <= 512) && !sq4u_nbr_blocks_.empty() &&
                                        sq4u_nbr_blocks_.size() == graph_->edgeCount() * sq42u_st;
            const bool sq42u_can_interleave = (nq >= 4) && !has_dyn && (has_sq4u_proj_ || srht_ != nullptr) &&
                                              (sq4u_rec_.size() >= N_graph * sq42u_st);
            if (sq42u_can_interleave) {
                auto fin_fn = [](const ArcFlareIndex* idx, const float* q_ptr, int Draw, const SearchParameters& p,
                                 SearchContext& ctx, uint32_t* ids_dst, float* dists_dst) {
                    idx->finalizeInterleavedSlot(q_ptr, Draw, p, ctx, false, false, 0, 0, ids_dst, dists_dst, -1,
                                                 nullptr, /*use_ilp=*/true);
                };
                auto flat_fn = [](const ArcFlareIndex* idx, const float* q_row, int d, const SearchParameters& p,
                                  SearchContext& ctx, uint32_t* ids_dst, float* dists_dst) {
                    idx->searchImplFlat(q_row, d, p, ctx, false, ids_dst, dists_dst, nullptr);
                };
                if (sq42u_coloc_ok) {
                    runBatchSq42uInterleaved<4, true>(
                        this, graph_.get(), hnsw_upper_, entry_points_, &medoid_router_, sq4u_lo_, sq4u_rec_,
                        sq4u_nbr_blocks_, upper_sq4u_codes_, proj_fn, fin_fn, flat_fn, has_sq4u_proj_, sq4u_dim_,
                        sq42u_meta, prop_.dimension, (d_eff_ > 0) ? d_eff_ : prop_.dimension, is_angular_,
                        hasRawStore(), srht_.get(), queries, nq, dim, params, nt, out_ids, out_dists);
                } else {
                    runBatchSq42uInterleaved<4, false>(
                        this, graph_.get(), hnsw_upper_, entry_points_, &medoid_router_, sq4u_lo_, sq4u_rec_,
                        sq4u_nbr_blocks_, upper_sq4u_codes_, proj_fn, fin_fn, flat_fn, has_sq4u_proj_, sq4u_dim_,
                        sq42u_meta, prop_.dimension, (d_eff_ > 0) ? d_eff_ : prop_.dimension, is_angular_,
                        hasRawStore(), srht_.get(), queries, nq, dim, params, nt, out_ids, out_dists);
                }
                return;
            }
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
            {
                SearchContext& ctx = get_tl_batch_ctxs(1)[0];
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
                for (int qi = 0; qi < nq; ++qi) {
                    const float* q_row = queries + static_cast<size_t>(qi) * dim;
                    uint32_t* ids_dst = out_ids + static_cast<size_t>(qi) * params.k;
                    float* dists_dst = out_dists ? (out_dists + static_cast<size_t>(qi) * params.k) : nullptr;
                    const float* q_ptr = nullptr;
                    if (run_sq42u_one_impl(this, graph_.get(), hnsw_upper_, entry_points_, sq4u_lo_, sq4u_rec_,
                                           sq4u_nbr_blocks_, upper_sq4u_codes_, proj_fn, has_sq4u_proj_, sq4u_dim_,
                                           sq4u_stride_, sq4u_step_, sq42u_meta, prop_.dimension,
                                           (d_eff_ > 0) ? d_eff_ : prop_.dimension, is_angular_, hasRawStore(),
                                           srht_.get(), q_row, dim, params, ctx, q_ptr, nullptr, &medoid_router_)) {
                        finalizeInterleavedSlot(q_ptr, prop_.dimension, params, ctx, false, false, 0, 0, ids_dst,
                                                dists_dst, -1, nullptr, /*use_ilp=*/true);
                    } else {
                        searchImplFlat(q_row, dim, params, ctx, false, ids_dst, dists_dst, nullptr);
                    }
                }
            }
            return;
        }
#ifdef __EMSCRIPTEN__
        const size_t default_coloc_limit = 256ULL << 20;
#else
        const size_t default_coloc_limit = 12ULL << 30;
#endif
        const bool env_coloc = (std::getenv("ARCFLARE_COLOC_RAM_CAP_GB") != nullptr);
        const size_t coloc_limit = (coloc_ram_cap_bytes_ > 0) ? coloc_ram_cap_bytes_ : default_coloc_limit;
        const int coloc_max_stride = (coloc_ram_cap_bytes_ > 0 || env_coloc) ? 512 : 64;
        const bool coloc_stride_ok = (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 ||
                                      sq4u_stride_ == 128 || sq4u_stride_ == 192 || sq4u_stride_ == 256 ||
                                      sq4u_stride_ == 320 || sq4u_stride_ == 384 || sq4u_stride_ == 512);
        const bool coloc_ok = !has_dyn && (sq4u_stride_ <= coloc_max_stride) && coloc_stride_ok &&
                              !sq4u_nbr_blocks_.empty() && sq4u_nbr_blocks_.size() <= coloc_limit &&
                              sq4u_nbr_blocks_.size() == graph_->edgeCount() * static_cast<size_t>(sq4u_stride_);
        if (sq4u_uniform_stride_ok && (coloc_ok || sq4u_rec_.size() >= N_graph * static_cast<size_t>(sq4u_stride_))) {
            const size_t vis_words_disp = (N_graph + 63) / 64;
            const size_t avg_deg_disp = N_graph > 0 ? (graph_->edgeCount() / N_graph) : 0;
            const int k_beam_disp =
                (params.rerank_factor > 1) ? safe_cap_mul(params.k, params.rerank_factor) : params.k;
            const int lp_ef_disp =
                std::max(params.k, (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam_disp, 16), 128));
            const bool ht_sq4u_disp = sq4u_ht_eligible(coloc_ok, vis_words_disp, lp_ef_disp, params.ef, avg_deg_disp);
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
                        else if (sq4u_stride_ == 64)
                            runBatchSq4uInterleaved<GG, 64, true, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                               out_dists, can_preproj_sq4u);
                        else if (sq4u_stride_ == 128)
                            runBatchSq4uInterleaved<GG, 128, true, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                out_dists, can_preproj_sq4u);
                        else if (sq4u_stride_ == 192)
                            runBatchSq4uInterleaved<GG, 192, true, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                out_dists, can_preproj_sq4u);
                        else if (sq4u_stride_ == 256)
                            runBatchSq4uInterleaved<GG, 256, true, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                out_dists, can_preproj_sq4u);
                        else if (sq4u_stride_ == 320)
                            runBatchSq4uInterleaved<GG, 320, true, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                out_dists, can_preproj_sq4u);
                        else if (sq4u_stride_ == 384)
                            runBatchSq4uInterleaved<GG, 384, true, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                out_dists, can_preproj_sq4u);
                        else if (sq4u_stride_ == 512)
                            runBatchSq4uInterleaved<GG, 512, true, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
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
                        else if (sq4u_stride_ == 128)
                            runBatchSq4uInterleaved<GG, 128, false, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                 out_dists, can_preproj_sq4u);
                        else if (sq4u_stride_ == 192)
                            runBatchSq4uInterleaved<GG, 192, false, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                 out_dists, can_preproj_sq4u);
                        else if (sq4u_stride_ == 256)
                            runBatchSq4uInterleaved<GG, 256, false, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                 out_dists, can_preproj_sq4u);
                        else if (sq4u_stride_ == 320)
                            runBatchSq4uInterleaved<GG, 320, false, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                 out_dists, can_preproj_sq4u);
                        else if (sq4u_stride_ == 384)
                            runBatchSq4uInterleaved<GG, 384, false, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                 out_dists, can_preproj_sq4u);
                        else if (sq4u_stride_ == 512)
                            runBatchSq4uInterleaved<GG, 512, false, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                 out_dists, can_preproj_sq4u);
                        else
                            runBatchSq4uInterleaved<GG, 1024, false, dyn_c(), TT>(queries, nq, dim, params, nt, out_ids,
                                                                                  out_dists, can_preproj_sq4u);
                    }
                };
                if (params.term_eps >= 0.0f || params.adaptive_stop > 0.0f) [[unlikely]] {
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
            const bool sq4u_tmpl_ok = (sq4u_stride_ <= 256 || sq4u_stride_ == 320 || sq4u_stride_ == 384 ||
                                       sq4u_stride_ == 512 || sq4u_stride_ == 1024);
            if (sq4u_tmpl_ok) {
                if (coloc_ok)
                    dispatch_g(std::true_type{}, std::false_type{});
                else if (has_dyn)
                    dispatch_g(std::false_type{}, std::true_type{});
                else
                    dispatch_g(std::false_type{}, std::false_type{});
                return;
            }
            if (params.term_eps >= 0.0f || params.adaptive_stop > 0.0f) [[unlikely]] {
                if (sq4u_g == 2)
                    runBatchSq4uInterleavedDyn<2, true>(queries, nq, dim, params, nt, out_ids, out_dists,
                                                        can_preproj_sq4u);
                else
                    runBatchSq4uInterleavedDyn<4, true>(queries, nq, dim, params, nt, out_ids, out_dists,
                                                        can_preproj_sq4u);
            } else {
                if (sq4u_g == 2)
                    runBatchSq4uInterleavedDyn<2, false>(queries, nq, dim, params, nt, out_ids, out_dists,
                                                         can_preproj_sq4u);
                else
                    runBatchSq4uInterleavedDyn<4, false>(queries, nq, dim, params, nt, out_ids, out_dists,
                                                         can_preproj_sq4u);
            }
            return;
        }
    }

    if (interleave_common && params.perdim_sq8 && !want_sq4u &&
        (params.beam_mode == BeamMode::FP16 || params.beam_mode == BeamMode::Auto) && !raw_flat_.empty() &&
        is_angular_ && !raw_pdsq8_codes_.empty() && raw_pdsq8_dmain_ > 0 && (raw_pdsq8_dmain_ % 64 == 0) &&
        raw_pdsq8_codes_.size() >= N_graph * static_cast<size_t>(raw_pdsq8_dmain_)) {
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
                    else if (raw_pdsq8_dmain_ == 192)
                        runBatchPdsq8Interleaved<GG, DD, 192, TT>(queries, nq, dim, params, nt, out_ids, out_dists);
                    else if (raw_pdsq8_dmain_ == 256)
                        runBatchPdsq8Interleaved<GG, DD, 256, TT>(queries, nq, dim, params, nt, out_ids, out_dists);
                    else if (raw_pdsq8_dmain_ == 384)
                        runBatchPdsq8Interleaved<GG, DD, 384, TT>(queries, nq, dim, params, nt, out_ids, out_dists);
                    else if (raw_pdsq8_dmain_ == 512)
                        runBatchPdsq8Interleaved<GG, DD, 512, TT>(queries, nq, dim, params, nt, out_ids, out_dists);
                    else if (raw_pdsq8_dmain_ == 768)
                        runBatchPdsq8Interleaved<GG, DD, 768, TT>(queries, nq, dim, params, nt, out_ids, out_dists);
                    else if (raw_pdsq8_dmain_ == 1024)
                        runBatchPdsq8Interleaved<GG, DD, 1024, TT>(queries, nq, dim, params, nt, out_ids, out_dists);
                    else if (raw_pdsq8_dmain_ == 2048)
                        runBatchPdsq8Interleaved<GG, DD, 2048, TT>(queries, nq, dim, params, nt, out_ids, out_dists);
                    else
                        runBatchPdsq8Interleaved<GG, DD, 0, TT>(queries, nq, dim, params, nt, out_ids, out_dists);
                };
                if (params.term_eps >= 0.0f || params.adaptive_stop > 0.0f) [[unlikely]]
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
// Dynamic-d_main (> 256, 64B-multiple) pdsq8 helpers; do not assume <= 256.
inline __attribute__((always_inline)) int32_t pdsq8_dot_1x_dyn(const uint8_t* p, const int8_t* q_pd_i8, int pd_dmain) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m512i acc = _mm512_setzero_si512();
    for (int off = 0; off < pd_dmain; off += 64) {
        acc = _mm512_dpbusd_epi32(acc, _mm512_load_si512(reinterpret_cast<const void*>(p + off)),
                                  _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off)));
    }
    return _mm512_reduce_add_epi32(acc);
#elif defined(__AVX512BW__)
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i acc = _mm512_setzero_si512();
    for (int off = 0; off < pd_dmain; off += 64) {
        const __m512i m = _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p + off)),
                                               _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off)));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(m, ones));
    }
    return _mm512_reduce_add_epi32(acc);
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    for (int off = 0; off < pd_dmain; off += 64) {
        const __m256i m0 = _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p + off)),
                                                _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off)));
        const __m256i m1 =
            _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p + off + 32)),
                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off + 32)));
        acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_madd_epi16(m0, ones), _mm256_madd_epi16(m1, ones)));
    }
    return hsum_i32_avx2(acc);
#else
    int32_t dot = 0;
    for (int j = 0; j < pd_dmain; ++j) dot += static_cast<int32_t>(p[j]) * static_cast<int32_t>(q_pd_i8[j]);
    return dot;
#endif
}

inline __attribute__((always_inline)) void pdsq8_dot_4x_dyn(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2,
                                                            const uint8_t* p3, const int8_t* q_pd_i8, int pd_dmain,
                                                            int32_t out[4]) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    for (int off = 0; off < pd_dmain; off += 64) {
        const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off));
        a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), vq);
        a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), vq);
        a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), vq);
        a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), vq);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), hsum4_i32_avx512_vec(a0, a1, a2, a3));
#elif defined(__AVX512BW__)
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    for (int off = 0; off < pd_dmain; off += 64) {
        const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off));
        a0 = _mm512_add_epi32(
            a0, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), vq),
                                  ones));
        a1 = _mm512_add_epi32(
            a1, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), vq),
                                  ones));
        a2 = _mm512_add_epi32(
            a2, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), vq),
                                  ones));
        a3 = _mm512_add_epi32(
            a3, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), vq),
                                  ones));
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), hsum4_i32_avx512_vec(a0, a1, a2, a3));
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    for (int off = 0; off < pd_dmain; off += 32) {
        const __m256i vq = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off));
        a0 = _mm256_add_epi32(
            a0, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + off)), vq), ones));
        a1 = _mm256_add_epi32(
            a1, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + off)), vq), ones));
        a2 = _mm256_add_epi32(
            a2, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + off)), vq), ones));
        a3 = _mm256_add_epi32(
            a3, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + off)), vq), ones));
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), hsum4_i32_avx2_vec(a0, a1, a2, a3));
#else
    out[0] = pdsq8_dot_1x_dyn(p0, q_pd_i8, pd_dmain);
    out[1] = pdsq8_dot_1x_dyn(p1, q_pd_i8, pd_dmain);
    out[2] = pdsq8_dot_1x_dyn(p2, q_pd_i8, pd_dmain);
    out[3] = pdsq8_dot_1x_dyn(p3, q_pd_i8, pd_dmain);
#endif
}

inline __attribute__((always_inline)) void pdsq8_dot_8x_dyn(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2,
                                                            const uint8_t* p3, const uint8_t* p4, const uint8_t* p5,
                                                            const uint8_t* p6, const uint8_t* p7, const int8_t* q_pd_i8,
                                                            int pd_dmain, int32_t out[8]) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
    __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
    for (int off = 0; off < pd_dmain; off += 64) {
        const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off));
        a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), vq);
        a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), vq);
        a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), vq);
        a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), vq);
        a4 = _mm512_dpbusd_epi32(a4, _mm512_load_si512(reinterpret_cast<const void*>(p4 + off)), vq);
        a5 = _mm512_dpbusd_epi32(a5, _mm512_load_si512(reinterpret_cast<const void*>(p5 + off)), vq);
        a6 = _mm512_dpbusd_epi32(a6, _mm512_load_si512(reinterpret_cast<const void*>(p6 + off)), vq);
        a7 = _mm512_dpbusd_epi32(a7, _mm512_load_si512(reinterpret_cast<const void*>(p7 + off)), vq);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),
                        _mm256_set_m128i(hsum4_i32_avx512_vec(a4, a5, a6, a7), hsum4_i32_avx512_vec(a0, a1, a2, a3)));
#elif defined(__AVX512BW__)
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
    __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
    for (int off = 0; off < pd_dmain; off += 64) {
        const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off));
        a0 = _mm512_add_epi32(
            a0, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), vq),
                                  ones));
        a1 = _mm512_add_epi32(
            a1, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), vq),
                                  ones));
        a2 = _mm512_add_epi32(
            a2, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), vq),
                                  ones));
        a3 = _mm512_add_epi32(
            a3, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), vq),
                                  ones));
        a4 = _mm512_add_epi32(
            a4, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p4 + off)), vq),
                                  ones));
        a5 = _mm512_add_epi32(
            a5, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p5 + off)), vq),
                                  ones));
        a6 = _mm512_add_epi32(
            a6, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p6 + off)), vq),
                                  ones));
        a7 = _mm512_add_epi32(
            a7, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p7 + off)), vq),
                                  ones));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),
                        _mm256_set_m128i(hsum4_i32_avx512_vec(a4, a5, a6, a7), hsum4_i32_avx512_vec(a0, a1, a2, a3)));
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
    __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
    for (int off = 0; off < pd_dmain; off += 32) {
        const __m256i vq = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off));
        a0 = _mm256_add_epi32(
            a0, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + off)), vq), ones));
        a1 = _mm256_add_epi32(
            a1, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + off)), vq), ones));
        a2 = _mm256_add_epi32(
            a2, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + off)), vq), ones));
        a3 = _mm256_add_epi32(
            a3, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + off)), vq), ones));
        a4 = _mm256_add_epi32(
            a4, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p4 + off)), vq), ones));
        a5 = _mm256_add_epi32(
            a5, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p5 + off)), vq), ones));
        a6 = _mm256_add_epi32(
            a6, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p6 + off)), vq), ones));
        a7 = _mm256_add_epi32(
            a7, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p7 + off)), vq), ones));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),
                        _mm256_set_m128i(hsum4_i32_avx2_vec(a4, a5, a6, a7), hsum4_i32_avx2_vec(a0, a1, a2, a3)));
#else
    pdsq8_dot_4x_dyn(p0, p1, p2, p3, q_pd_i8, pd_dmain, out);
    pdsq8_dot_4x_dyn(p4, p5, p6, p7, q_pd_i8, pd_dmain, out + 4);
#endif
}

template <bool NEED_BIAS = true>
inline bool prepare_pdsq8_query_dyn(const float* __restrict q_ptr, int d_act, const float* __restrict pd_lo,
                                    const float* __restrict pd_step, int pd_kmax, int8_t* __restrict q_pd_i8,
                                    float& out_bias, float& out_scale) {
    StackOrHeapBuf<float, 2048, 64> qt_buf(static_cast<size_t>(d_act));
    float* qt = qt_buf.data();
    float q_bias = 0.0f;
    float q_max = 0.0f;
    int j = 0;
#if defined(__AVX512F__)
    {
        __m512 vbias = _mm512_setzero_ps();
        __m512 vmax = _mm512_setzero_ps();
        for (; j + 16 <= d_act; j += 16) {
            const __m512 vq = _mm512_loadu_ps(q_ptr + j);
            if constexpr (NEED_BIAS) vbias = _mm512_fmadd_ps(vq, _mm512_loadu_ps(pd_lo + j), vbias);
            const __m512 vw = _mm512_mul_ps(vq, _mm512_loadu_ps(pd_step + j));
            _mm512_store_ps(qt + j, vw);
            vmax = _mm512_max_ps(vmax, _mm512_abs_ps(vw));
        }
        if constexpr (NEED_BIAS) q_bias += _mm512_reduce_add_ps(vbias);
        q_max = std::max(q_max, _mm512_reduce_max_ps(vmax));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    {
        __m256 vbias = _mm256_setzero_ps();
        __m256 vmax = _mm256_setzero_ps();
        const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        for (; j + 8 <= d_act; j += 8) {
            const __m256 vq = _mm256_loadu_ps(q_ptr + j);
            if constexpr (NEED_BIAS) vbias = _mm256_fmadd_ps(vq, _mm256_loadu_ps(pd_lo + j), vbias);
            const __m256 vw = _mm256_mul_ps(vq, _mm256_loadu_ps(pd_step + j));
            _mm256_store_ps(qt + j, vw);
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(vw, vabs));
        }
        if constexpr (NEED_BIAS) q_bias += hsum_ps_avx2(vbias);
        q_max = std::max(q_max, hmax_ps_avx2(vmax));
    }
#endif
    for (; j < d_act; ++j) {
        const float qv = q_ptr[j];
        if constexpr (NEED_BIAS) q_bias += qv * pd_lo[j];
        const float w = qv * pd_step[j];
        qt[j] = w;
        const float aw = std::fabs(w);
        if (aw > q_max) q_max = aw;
    }
    if (!(q_max > 1e-20f)) return false;
    const float fkmax = static_cast<float>(pd_kmax);
    const float inv_qs = fkmax / q_max;
    int k = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    {
        const __m512 vinv = _mm512_set1_ps(inv_qs);
        const __m512i vlo = _mm512_set1_epi32(-pd_kmax);
        const __m512i vhi = _mm512_set1_epi32(pd_kmax);
        for (; k + 16 <= d_act; k += 16) {
            const __m512 vw = _mm512_mul_ps(_mm512_load_ps(qt + k), vinv);
            const __m512i vi = _mm512_max_epi32(vlo, _mm512_min_epi32(vhi, _mm512_cvtps_epi32(vw)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q_pd_i8 + k), _mm512_cvtepi32_epi8(vi));
        }
    }
#elif defined(__AVX2__)
    {
        const __m256 vinv = _mm256_set1_ps(inv_qs);
        const __m256i vlo = _mm256_set1_epi32(-pd_kmax);
        const __m256i vhi = _mm256_set1_epi32(pd_kmax);
        for (; k + 8 <= d_act; k += 8) {
            const __m256 vw = _mm256_mul_ps(_mm256_load_ps(qt + k), vinv);
            const __m256i vi = _mm256_max_epi32(vlo, _mm256_min_epi32(vhi, _mm256_cvtps_epi32(vw)));
            const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(vi), _mm256_extracti128_si256(vi, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(q_pd_i8 + k), _mm_packs_epi16(p16, p16));
        }
    }
#endif
    for (; k < d_act; ++k) {
        const long qv = std::lround(static_cast<double>(qt[k]) * static_cast<double>(inv_qs));
        q_pd_i8[k] = static_cast<int8_t>(std::clamp<long>(qv, -pd_kmax, pd_kmax));
    }
    out_bias = NEED_BIAS ? (2.0f * (1.0f - q_bias)) : 0.0f;
    out_scale = 2.0f * (q_max / fkmax);
    return true;
}

template <bool USE_TERM_EPS>
[[gnu::always_inline]] inline bool prepare_pdsq8_slot_query(const float* q_ptr, int Draw, int pd_dmain,
                                                            const float* pd_lo, const float* pd_step, int kPdQMax,
                                                            int8_t* q_pd_i8, float& bias, float& scale) {
    const bool pd_tail_ok = (pd_dmain >= Draw) || (Draw == pd_dmain + 1 && q_ptr[Draw - 1] == 0.0f);
    if (!pd_tail_ok) return false;
    const int d_act = std::min(Draw, pd_dmain);
    if (pd_dmain > d_act) std::memset(q_pd_i8 + d_act, 0, static_cast<size_t>(pd_dmain - d_act));
    if (pd_dmain <= 256)
        return prepare_pdsq8_query<USE_TERM_EPS>(q_ptr, d_act, pd_lo, pd_step, kPdQMax, q_pd_i8, bias, scale);
    return prepare_pdsq8_query_dyn<USE_TERM_EPS>(q_ptr, d_act, pd_lo, pd_step, kPdQMax, q_pd_i8, bias, scale);
}

template <bool INT_SCORE = false, int PF_AHEAD = 0>
inline __attribute__((always_inline)) void pdsq8_score_unvis_dyn(int pd_dmain, const int8_t* q_pd_i8, float pdsq8_bias,
                                                                 float pdsq8_scale, const uint32_t* unvis_ids,
                                                                 const uint8_t* const* unvis_ptrs, int unvis_cnt,
                                                                 BeamPool& lp) {
    const int pd_cl = std::min(8, pd_dmain / 64);
    int ui = 0;
#if defined(__AVX512BW__) || defined(__AVX2__)
    const __m256 vbias8 = _mm256_set1_ps(pdsq8_bias);
    const __m256 vscale8 = _mm256_set1_ps(pdsq8_scale);
    alignas(32) int32_t s8[8];
    alignas(32) float d8[8];
    while (ui + 8 <= unvis_cnt && lp.size_ < lp.capacity_) {
        if constexpr (PF_AHEAD > 0) {
            const int pf_end = std::min(unvis_cnt, ui + PF_AHEAD + 8);
            for (int pi = ui + PF_AHEAD; pi < pf_end; ++pi) {
                const uint8_t* vp = unvis_ptrs[pi];
                for (int cl = 0; cl < pd_cl; ++cl) af_pf_l1(vp + 64 * cl);
            }
        }
        pdsq8_dot_8x_dyn(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3], unvis_ptrs[ui + 4],
                         unvis_ptrs[ui + 5], unvis_ptrs[ui + 6], unvis_ptrs[ui + 7], q_pd_i8, pd_dmain, s8);
        const __m256i vs8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s8));
        const __m256 vd8 = INT_SCORE ? _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_setzero_si256(), vs8))
                                     : _mm256_sub_ps(vbias8, _mm256_mul_ps(vscale8, _mm256_cvtepi32_ps(vs8)));
        _mm256_store_ps(d8, vd8);
        lp.insert8(unvis_ids + ui, d8);
        ui += 8;
    }
    if (lp.size_ >= lp.capacity_) {
        const double inv_scale = (!INT_SCORE && pdsq8_scale > 0.0f) ? (1.0 / static_cast<double>(pdsq8_scale)) : 0.0;
        int32_t s_thr = INT_SCORE ? -static_cast<int32_t>(lp.dists_[lp.size_ - 1])
                                  : pdsq8_s_thresh(lp.dists_[lp.size_ - 1], pdsq8_bias, inv_scale);
        for (; ui + 8 <= unvis_cnt; ui += 8) {
            if constexpr (PF_AHEAD > 0) {
                const int pf_end = std::min(unvis_cnt, ui + PF_AHEAD + 8);
                for (int pi = ui + PF_AHEAD; pi < pf_end; ++pi) {
                    const uint8_t* vp = unvis_ptrs[pi];
                    for (int cl = 0; cl < pd_cl; ++cl) af_pf_l1(vp + 64 * cl);
                }
            }
            pdsq8_dot_8x_dyn(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                             unvis_ptrs[ui + 4], unvis_ptrs[ui + 5], unvis_ptrs[ui + 6], unvis_ptrs[ui + 7], q_pd_i8,
                             pd_dmain, s8);
            const __m256i vs8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s8));
            int mask = af_cmpgt_i32_mask8(vs8, _mm256_set1_epi32(s_thr));
            if (!mask) continue;
            while (mask) {
                const int idx = std::countr_zero(static_cast<unsigned>(mask));
                mask &= mask - 1;
                if constexpr (INT_SCORE) {
                    const int32_t sv = s8[idx];
                    if (sv > s_thr && lp.insert(unvis_ids[ui + idx], static_cast<float>(-sv))) {
                        s_thr = -static_cast<int32_t>(lp.dists_[lp.size_ - 1]);
                    }
                } else {
                    const float dist_u = pdsq8_bias - pdsq8_scale * static_cast<float>(s8[idx]);
                    if (dist_u < lp.dists_[lp.size_ - 1] && lp.insert(unvis_ids[ui + idx], dist_u)) {
                        s_thr = pdsq8_s_thresh(lp.dists_[lp.size_ - 1], pdsq8_bias, inv_scale);
                    }
                }
            }
        }
        if (ui + 4 <= unvis_cnt) {
            alignas(16) int32_t s4[4];
            pdsq8_dot_4x_dyn(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3], q_pd_i8,
                             pd_dmain, s4);
            const __m128i vs4 = _mm_load_si128(reinterpret_cast<const __m128i*>(s4));
            int m4 = af_cmpgt_i32_mask4(vs4, _mm_set1_epi32(s_thr));
            while (m4) {
                const int idx = std::countr_zero(static_cast<unsigned>(m4));
                m4 &= m4 - 1;
                if constexpr (INT_SCORE) {
                    const int32_t sv = s4[idx];
                    if (sv > s_thr) lp.insert(unvis_ids[ui + idx], static_cast<float>(-sv));
                } else {
                    const float dist_u = pdsq8_bias - pdsq8_scale * static_cast<float>(s4[idx]);
                    if (dist_u < lp.dists_[lp.size_ - 1]) lp.insert(unvis_ids[ui + idx], dist_u);
                }
            }
            ui += 4;
        }
    } else if (ui + 4 <= unvis_cnt) {
        alignas(16) int32_t s4[4];
        pdsq8_dot_4x_dyn(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3], q_pd_i8, pd_dmain,
                         s4);
        for (int j = 0; j < 4; ++j) {
            const float d =
                INT_SCORE ? static_cast<float>(-s4[j]) : (pdsq8_bias - pdsq8_scale * static_cast<float>(s4[j]));
            lp.insert(unvis_ids[ui + j], d);
        }
        ui += 4;
    }
#else
    (void)pd_cl;
    for (; ui + 4 <= unvis_cnt; ui += 4) {
        int32_t s4[4];
        pdsq8_dot_4x_dyn(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3], q_pd_i8, pd_dmain,
                         s4);
        for (int j = 0; j < 4; ++j) {
            const float d =
                INT_SCORE ? static_cast<float>(-s4[j]) : (pdsq8_bias - pdsq8_scale * static_cast<float>(s4[j]));
            lp.insert(unvis_ids[ui + j], d);
        }
    }
#endif
    for (; ui < unvis_cnt; ++ui) {
        const int32_t sv = pdsq8_dot_1x_dyn(unvis_ptrs[ui], q_pd_i8, pd_dmain);
        const float d = INT_SCORE ? static_cast<float>(-sv) : (pdsq8_bias - pdsq8_scale * static_cast<float>(sv));
        lp.insert(unvis_ids[ui], d);
    }
}

template <bool INT_SCORE = false>
__attribute__((noinline)) static HnswUpper::DescendResult pdsq8_descend_upper_dyn(
    const HnswUpper& hnsw_upper, const std::vector<uint32_t>& entry_points,
    const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& raw_pdsq8_codes,
    const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& upper_pdsq8_codes, size_t N, int pd_dmain,
    const int8_t* q_pd_i8, float pdsq8_bias, float pdsq8_scale) {
    const uint8_t* const pd_base = raw_pdsq8_codes.data();
    const int pd_seed_cl = std::min(4, pd_dmain / 64);
    auto alive_id = [&](uint32_t id) __attribute__((always_inline)) { return id < N; };
    auto pd_d1_raw = [&](uint32_t id) __attribute__((always_inline)) -> float {
        if (id < N)
            return pdsq8_bias - pdsq8_scale * static_cast<float>(pdsq8_dot_1x_dyn(
                                                  pd_base + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain),
                                                  q_pd_i8, pd_dmain));
        return std::numeric_limits<float>::infinity();
    };
    const size_t up_pd_bytes =
        hnsw_upper.hasDense() ? hnsw_upper.dense().uid_to_gid.size() * static_cast<size_t>(pd_dmain) : 0;
    HnswUpper::DescendResult r;
    if (up_pd_bytes > 0 && up_pd_bytes <= (16ULL << 20) && upper_pdsq8_codes.size() >= up_pd_bytes) {
        const uint8_t* const up_base = upper_pdsq8_codes.data();
        auto pd_s1 = [&](uint32_t uid) __attribute__((always_inline)) -> int32_t {
            return pdsq8_dot_1x_dyn(up_base + static_cast<size_t>(uid) * static_cast<size_t>(pd_dmain), q_pd_i8,
                                    pd_dmain);
        };
        auto pf_pd = [&](uint32_t uid) __attribute__((always_inline)) {
            const uint8_t* ptr = up_base + static_cast<size_t>(uid) * static_cast<size_t>(pd_dmain);
            for (int cl = 0; cl < pd_seed_cl; ++cl) __builtin_prefetch(ptr + 64 * cl, 0, 1);
        };
        auto pd_sN = [&](const uint32_t* ids, int cnt, int32_t* out) __attribute__((always_inline)) {
            int k = 0;
            for (; k + 8 <= cnt; k += 8) {
                pdsq8_dot_8x_dyn(up_base + static_cast<size_t>(ids[k]) * pd_dmain,
                                 up_base + static_cast<size_t>(ids[k + 1]) * pd_dmain,
                                 up_base + static_cast<size_t>(ids[k + 2]) * pd_dmain,
                                 up_base + static_cast<size_t>(ids[k + 3]) * pd_dmain,
                                 up_base + static_cast<size_t>(ids[k + 4]) * pd_dmain,
                                 up_base + static_cast<size_t>(ids[k + 5]) * pd_dmain,
                                 up_base + static_cast<size_t>(ids[k + 6]) * pd_dmain,
                                 up_base + static_cast<size_t>(ids[k + 7]) * pd_dmain, q_pd_i8, pd_dmain, out + k);
            }
            for (; k + 4 <= cnt; k += 4) {
                pdsq8_dot_4x_dyn(up_base + static_cast<size_t>(ids[k]) * pd_dmain,
                                 up_base + static_cast<size_t>(ids[k + 1]) * pd_dmain,
                                 up_base + static_cast<size_t>(ids[k + 2]) * pd_dmain,
                                 up_base + static_cast<size_t>(ids[k + 3]) * pd_dmain, q_pd_i8, pd_dmain, out + k);
            }
            for (; k < cnt; ++k) out[k] = pd_s1(ids[k]);
        };
        const HnswUpper::DescendResultI32 r_i32 = hnsw_upper.descendDenseBatchI32<true>(pd_s1, pd_sN, pf_pd);
        r.id = r_i32.id;
        r.evals = r_i32.evals;
        r.dist = (r_i32.id != HnswUpper::kNone)
                     ? (INT_SCORE ? static_cast<float>(-r_i32.score)
                                  : (pdsq8_bias - pdsq8_scale * static_cast<float>(r_i32.score)))
                     : 0.0f;
    } else {
        auto pf_pd = [&](uint32_t id) __attribute__((always_inline)) {
            if (id < N) {
                const uint8_t* ptr = pd_base + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain);
                for (int cl = 0; cl < pd_seed_cl; ++cl) __builtin_prefetch(ptr + 64 * cl, 0, 1);
            }
        };
        auto pd_d1_int = [&](uint32_t id) __attribute__((always_inline)) -> float {
            const uint8_t* ptr = pd_base + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain);
            const int32_t sv = pdsq8_dot_1x_dyn(ptr, q_pd_i8, pd_dmain);
            return INT_SCORE ? static_cast<float>(-sv) : (pdsq8_bias - pdsq8_scale * static_cast<float>(sv));
        };
        auto pd_dN = [&](const uint32_t* ids, int cnt, float* out) __attribute__((always_inline)) {
            int k = 0;
            for (; k + 4 <= cnt; k += 4) {
                int32_t s4[4];
                pdsq8_dot_4x_dyn(pd_base + static_cast<size_t>(ids[k]) * pd_dmain,
                                 pd_base + static_cast<size_t>(ids[k + 1]) * pd_dmain,
                                 pd_base + static_cast<size_t>(ids[k + 2]) * pd_dmain,
                                 pd_base + static_cast<size_t>(ids[k + 3]) * pd_dmain, q_pd_i8, pd_dmain, s4);
                for (int j = 0; j < 4; ++j) {
                    out[k + j] =
                        INT_SCORE ? static_cast<float>(-s4[j]) : (pdsq8_bias - pdsq8_scale * static_cast<float>(s4[j]));
                }
            }
            for (; k < cnt; ++k) out[k] = INT_SCORE ? pd_d1_int(ids[k]) : pd_d1_raw(ids[k]);
        };
        if constexpr (INT_SCORE) {
            r = hnsw_upper.descendBatch(pd_d1_int, pd_dN, pf_pd, alive_id);
        } else {
            r = hnsw_upper.descendBatch(pd_d1_raw, pd_dN, pf_pd, alive_id);
        }
    }
    if (r.id == HnswUpper::kNone) {
        float bd = std::numeric_limits<float>::infinity();
        for (uint32_t ep : entry_points) {
            if (ep >= N) continue;
            const float d =
                INT_SCORE ? static_cast<float>(-pdsq8_dot_1x_dyn(
                                pd_base + static_cast<size_t>(ep) * static_cast<size_t>(pd_dmain), q_pd_i8, pd_dmain))
                          : pd_d1_raw(ep);
            if (d < bd) {
                bd = d;
                r.id = ep;
                r.dist = d;
            }
        }
        if (r.id == HnswUpper::kNone && N > 0) {
            r.id = 0;
            r.dist = INT_SCORE ? static_cast<float>(-pdsq8_dot_1x_dyn(pd_base, q_pd_i8, pd_dmain)) : pd_d1_raw(0);
        }
    }
    return r;
}

// Dynamic-stride (> 128, 64B-multiple up to 1024) SQ4U evaluator — zero int16 saturation.
struct Sq4uEvalCtxDyn {
    const int8_t* uq = nullptr;
    int stride = 0;
    int32_t qq2 = 0;
    float step = 0.0f;
    float h2 = 0.0f;

    __attribute__((always_inline)) inline float i32_to_dist1(int32_t s) const noexcept {
        return h2 * static_cast<float>(qq2 + 4 * s);
    }

    __attribute__((always_inline)) inline void eval4_ptrs(const uint8_t* const* ptrs, int k, int32_t out4[4]) const {
        sq4u::S4x_kernel(ptrs[k], ptrs[k + 1], ptrs[k + 2], ptrs[k + 3], uq, stride, out4);
    }

#if defined(__AVX512BW__) || defined(__AVX2__)
    __attribute__((always_inline)) inline __m128i eval4_ptrs_i32(const uint8_t* const* ptrs, int k) const {
        alignas(16) int32_t s4[4];
        sq4u::S4x_kernel(ptrs[k], ptrs[k + 1], ptrs[k + 2], ptrs[k + 3], uq, stride, s4);
        return _mm_load_si128(reinterpret_cast<const __m128i*>(s4));
    }

    __attribute__((always_inline)) inline __m256i eval8_ptrs_i32(const uint8_t* const* ptrs, int k) const {
        alignas(32) int32_t s8[8];
        sq4u::S4x_kernel(ptrs[k], ptrs[k + 1], ptrs[k + 2], ptrs[k + 3], uq, stride, s8);
        sq4u::S4x_kernel(ptrs[k + 4], ptrs[k + 5], ptrs[k + 6], ptrs[k + 7], uq, stride, s8 + 4);
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(s8));
    }
#endif
};

__attribute__((noinline)) static HnswUpper::DescendResultI32 sq4u_descend_dense_i32_dyn(const HnswUpper& hnsw_upper,
                                                                                        const uint8_t* up_base,
                                                                                        const Sq4uEvalCtxDyn& ec) {
    const int st = ec.stride;
    const int pf_cl = std::min(4, (st + 63) / 64);
    auto pf_sq4u = [&](uint32_t uid) {
        const uint8_t* p = up_base + static_cast<size_t>(uid) * static_cast<size_t>(st);
        for (int cl = 0; cl < pf_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
    };
    auto sq4u_s1 = [&](uint32_t uid) -> int32_t {
        return sq4u::S_kernel(up_base + static_cast<size_t>(uid) * static_cast<size_t>(st), ec.uq, st);
    };
    auto sq4u_sN = [&](const uint32_t* uids, int cnt, int32_t* out) {
        int k = 0;
        for (; k + 4 <= cnt; k += 4) {
            sq4u::S4x_kernel(up_base + static_cast<size_t>(uids[k]) * static_cast<size_t>(st),
                             up_base + static_cast<size_t>(uids[k + 1]) * static_cast<size_t>(st),
                             up_base + static_cast<size_t>(uids[k + 2]) * static_cast<size_t>(st),
                             up_base + static_cast<size_t>(uids[k + 3]) * static_cast<size_t>(st), ec.uq, st, out + k);
        }
        for (; k < cnt; ++k) out[k] = sq4u_s1(uids[k]);
    };
    return hnsw_upper.descendDenseBatchI32<false>(sq4u_s1, sq4u_sN, pf_sq4u);
}

template <bool USE_TERM_EPS>
inline __attribute__((always_inline)) void sq4u_score_unvis_ilp_dyn(const Sq4uEvalCtxDyn& ec, const uint32_t* u_ids,
                                                                    const uint8_t* const* u_ptrs, int u_cnt,
                                                                    IntBeamPool& lp, int32_t ext_s_thr) {
    if (u_cnt <= 0) return;
    const int st = ec.stride;
    const int pf_cl = std::min(16, (st + 63) / 64);
    const bool bypass_fill = USE_TERM_EPS && (ext_s_thr < std::numeric_limits<int32_t>::max());
    int ui = 0;
#if defined(__AVX512BW__) || defined(__AVX2__)
    auto pf_ahead_8 = [&](int ui_base) __attribute__((always_inline)) {
        const int pf_start = ui_base + 8;
        const int pf_end = std::min(u_cnt, pf_start + 8);
        for (int pi = pf_start; pi < pf_end; ++pi) {
            const uint8_t* vp = u_ptrs[pi];
            for (int c = 0; c < pf_cl; ++c) af_pf_l1(vp + 64 * c);
        }
    };
    if (!bypass_fill) {
        while (ui + 8 <= u_cnt && lp.size_ < lp.capacity_) {
            pf_ahead_8(ui);
            const __m256i vs8 = ec.eval8_ptrs_i32(u_ptrs, ui);
            insert8_filtered_ilp_vec(lp, u_ids + ui, vs8);
            ui += 8;
        }
    }
    if (lp.size_ == lp.capacity_ || bypass_fill) {
        int32_t s_thr;
        if constexpr (USE_TERM_EPS) {
            s_thr = (lp.size_ == lp.capacity_) ? std::min(lp.dists_[lp.size_ - 1], ext_s_thr) : ext_s_thr;
        } else {
            s_thr = lp.dists_[lp.size_ - 1];
        }
        for (; ui + 8 <= u_cnt; ui += 8) {
            pf_ahead_8(ui);
            const __m256i vs8 = ec.eval8_ptrs_i32(u_ptrs, ui);
            int mask = af_cmpgt_i32_mask8(_mm256_set1_epi32(s_thr), vs8);
            if (!mask) continue;
            alignas(32) int32_t s8[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
            while (mask) {
                const int idx = std::countr_zero(static_cast<unsigned>(mask));
                mask &= mask - 1;
                const int32_t sv = s8[idx];
                if (sv < s_thr && lp.insert(u_ids[ui + idx], sv)) {
                    if constexpr (USE_TERM_EPS) {
                        s_thr = (lp.size_ == lp.capacity_) ? std::min(lp.dists_[lp.size_ - 1], ext_s_thr) : ext_s_thr;
                    } else {
                        s_thr = lp.dists_[lp.size_ - 1];
                    }
                }
            }
        }
        if (ui + 4 <= u_cnt) {
            const __m128i vs4 = ec.eval4_ptrs_i32(u_ptrs, ui);
            int m4 = af_cmpgt_i32_mask4(_mm_set1_epi32(s_thr), vs4);
            if (m4) {
                alignas(16) int32_t s4[4];
                _mm_store_si128(reinterpret_cast<__m128i*>(s4), vs4);
                while (m4) {
                    const int idx = std::countr_zero(static_cast<unsigned>(m4));
                    m4 &= m4 - 1;
                    const int32_t sv = s4[idx];
                    if (sv < s_thr && lp.insert(u_ids[ui + idx], sv)) {
                        if constexpr (USE_TERM_EPS) {
                            s_thr =
                                (lp.size_ == lp.capacity_) ? std::min(lp.dists_[lp.size_ - 1], ext_s_thr) : ext_s_thr;
                        } else {
                            s_thr = lp.dists_[lp.size_ - 1];
                        }
                    }
                }
            }
            ui += 4;
        }
        for (; ui < u_cnt; ++ui) {
            const int32_t sv = sq4u::S_kernel(u_ptrs[ui], ec.uq, st);
            if (sv < s_thr && lp.insert(u_ids[ui], sv)) {
                if constexpr (USE_TERM_EPS) {
                    s_thr = (lp.size_ == lp.capacity_) ? std::min(lp.dists_[lp.size_ - 1], ext_s_thr) : ext_s_thr;
                } else {
                    s_thr = lp.dists_[lp.size_ - 1];
                }
            }
        }
        return;
    }
    if (ui + 4 <= u_cnt) {
        const __m128i vs4 = ec.eval4_ptrs_i32(u_ptrs, ui);
        insert4_filtered_ilp_vec(lp, u_ids + ui, vs4);
        ui += 4;
    }
#else
    (void)pf_cl;
    (void)bypass_fill;
    for (; ui + 4 <= u_cnt; ui += 4) {
        alignas(16) int32_t s4[4];
        ec.eval4_ptrs(u_ptrs, ui, s4);
        int32_t s_thr;
        if constexpr (USE_TERM_EPS) {
            s_thr = (lp.size_ == lp.capacity_) ? std::min(lp.dists_[lp.size_ - 1], ext_s_thr) : ext_s_thr;
        } else {
            s_thr = (lp.size_ == lp.capacity_) ? lp.dists_[lp.size_ - 1] : std::numeric_limits<int32_t>::max();
        }
        for (int r = 0; r < 4; ++r) {
            if (s4[r] < s_thr && lp.insert(u_ids[ui + r], s4[r])) {
                if constexpr (USE_TERM_EPS) {
                    s_thr = (lp.size_ == lp.capacity_) ? std::min(lp.dists_[lp.size_ - 1], ext_s_thr) : ext_s_thr;
                } else if (lp.size_ == lp.capacity_) {
                    s_thr = lp.dists_[lp.size_ - 1];
                }
            }
        }
    }
#endif
    for (; ui < u_cnt; ++ui) {
        const int32_t sv = sq4u::S_kernel(u_ptrs[ui], ec.uq, st);
        if constexpr (USE_TERM_EPS) {
            if (sv < ext_s_thr) lp.insert(u_ids[ui], sv);
        } else {
            lp.insert(u_ids[ui], sv);
        }
    }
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

    RerankEarlyStop(int k, size_t valid_n) noexcept : k_out(k), min_scan(static_cast<size_t>(std::max(k * 2, 24))) {
        if (k > 0 && k <= 32) {
            enabled = (valid_n > static_cast<size_t>(std::max(k * 3, 32)) && valid_n <= 96);
        }
    }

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
        const int ncl_total = static_cast<int>((((uintptr_t)p & 63) + rr_bytes + 63) / 64);
        const int ncl_l1 = std::min(8, ncl_total);
        for (int cl = 0; cl < ncl_l1; ++cl) af_pf_l1(p + 64 * cl);
        const int ncl_l2 = std::min(24, ncl_total);
        for (int cl = ncl_l1; cl < ncl_l2; ++cl) __builtin_prefetch(p + 64 * cl, 0, 2);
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
    const int pool_cap = use_ilp ? ctx.ilp.capacity_ : ctx.lp.capacity_;
    const int pool_size = use_ilp ? ctx.ilp.size_ : ctx.lp.size_;
    const uint32_t* pool_ids = use_ilp ? ctx.ilp.ids_.data() : ctx.lp.ids_.data();
    if (rerank_n_env < 0) {
        const bool has_tomb = graph_ && graph_->hasTombstones();
        const bool has_ext = !id_to_external_.empty();
        const size_t ext_n = id_to_external_.size();
        const int want = std::max(0, k_out);
        auto& final_results = ctx.final_results;
        final_results.clear();
        if (!flat_ids) final_results.reserve(static_cast<size_t>(std::min(pool_size, want)));
        int got = 0;
        for (int i = 0; i < pool_size && got < want; ++i) {
            const uint32_t rid = BeamPool::rawid(pool_ids[i]);
            if (has_tomb && graph_->isTombstone(rid)) continue;
            const uint32_t eid = (has_ext && rid < ext_n) ? id_to_external_[rid] : rid;
            const float d = use_ilp ? static_cast<float>(ctx.ilp.dists_[i]) : ctx.lp.dists_[i];
            if (flat_ids) {
                flat_ids[got] = eid;
                if (flat_dists) flat_dists[got] = d;
            } else {
                final_results.push_back({eid, d, d});
            }
            ++got;
        }
        if (flat_ids) {
            for (int i = got; i < want; ++i) {
                flat_ids[i] = UINT32_MAX;
                if (flat_dists) flat_dists[i] = std::numeric_limits<float>::max();
            }
        }
        return;
    }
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
    const bool direct_pool = can_use_direct_pool(refine_n, pool_cap);
    if (hasRawF32() && k_out > 0 && !graph_->hasTombstones()) [[unlikely]] {
        const size_t f32_dim = static_cast<size_t>(raw_f32_dim_);
        const size_t f32_n = raw_f32_.size() / f32_dim;
        size_t n_take = 0;
        if (direct_pool) {
            n_take = std::min<size_t>(static_cast<size_t>(pool_size), refine_n);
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
            n_take = results.size();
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
            n_take = results.size();
        }
        std::vector<DirectCand> heap_cands;
        alignas(64) DirectCand stack_cands[1024];
        DirectCand* cands = stack_cands;
        if (n_take > 1024) {
            heap_cands.resize(n_take);
            cands = heap_cands.data();
        }
        const int f32_d = raw_f32_dim_;
        const RawF32Metric f32_metric = raw_f32_metric_;
        const bool is_l2_f32 = (f32_metric == RawF32Metric::L2);
        const bool is_cos_f32 = (f32_metric == RawF32Metric::Cosine);
        const float* const f32_base = raw_f32_.data();
        const int ncl_l1 = std::min(8, static_cast<int>((f32_dim * sizeof(float) + 63) / 64));
        auto pf_f32 = [&](uint32_t pid) __attribute__((always_inline)) {
            if (static_cast<size_t>(pid) < f32_n) {
                const uint8_t* p = reinterpret_cast<const uint8_t*>(f32_base + static_cast<size_t>(pid) * f32_dim);
                for (int cl = 0; cl < ncl_l1; ++cl) af_pf_l1(p + 64 * cl);
            }
        };
        auto score_f32 = [&](const float* row) __attribute__((always_inline)) -> float {
            if (is_l2_f32) return l2_sq(q_ptr, row, f32_d);
            if (is_cos_f32) return std::max(0.0f, 1.0f - ip_f32(q_ptr, row, f32_d));
            return -ip_f32(q_ptr, row, f32_d);
        };
        constexpr size_t kPfAhead = 4;
        size_t valid_n = 0;
        if (direct_pool) {
            const size_t init_pf = std::min(n_take, kPfAhead);
            for (size_t i = 0; i < init_pf; ++i) pf_f32(BeamPool::rawid(pool_ids[i]));
            for (size_t i = 0; i < n_take; ++i) {
                if (i + kPfAhead < n_take) pf_f32(BeamPool::rawid(pool_ids[i + kPfAhead]));
                const uint32_t id = BeamPool::rawid(pool_ids[i]);
                if (static_cast<size_t>(id) < f32_n) {
                    const float* row = f32_base + static_cast<size_t>(id) * f32_dim;
                    cands[valid_n++] = {score_f32(row), id};
                }
            }
        } else {
            const size_t init_pf = std::min(n_take, kPfAhead);
            for (size_t i = 0; i < init_pf; ++i) pf_f32(results[i].second);
            for (size_t i = 0; i < n_take; ++i) {
                if (i + kPfAhead < n_take) pf_f32(results[i + kPfAhead].second);
                const uint32_t id = results[i].second;
                if (static_cast<size_t>(id) < f32_n) {
                    const float* row = f32_base + static_cast<size_t>(id) * f32_dim;
                    cands[valid_n++] = {score_f32(row), id};
                }
            }
        }
        const size_t got = std::min<size_t>(static_cast<size_t>(k_out), valid_n);
        std::partial_sort(cands, cands + got, cands + valid_n,
                          [](const DirectCand& a, const DirectCand& b) { return a.dist < b.dist; });
        const bool has_ext = !id_to_external_.empty();
        const size_t ext_n = id_to_external_.size();
        if (flat_ids) {
            for (size_t i = 0; i < got; ++i) {
                const uint32_t rid = cands[i].id;
                flat_ids[i] = (has_ext && rid < ext_n) ? id_to_external_[rid] : rid;
                if (flat_dists) {
                    flat_dists[i] = is_l2_f32 ? std::sqrt(std::max(0.0f, cands[i].dist)) : cands[i].dist;
                }
            }
            for (size_t i = got; i < static_cast<size_t>(k_out); ++i) {
                flat_ids[i] = UINT32_MAX;
                if (flat_dists) flat_dists[i] = std::numeric_limits<float>::max();
            }
        } else {
            ctx.final_results.resize(got);
            for (size_t i = 0; i < got; ++i) {
                const uint32_t rid = cands[i].id;
                const uint32_t ext_id = (has_ext && rid < ext_n) ? id_to_external_[rid] : rid;
                const float d = cands[i].dist;
                ctx.final_results[i] = {ext_id, is_l2_f32 ? std::sqrt(std::max(0.0f, d)) : d, d};
            }
        }
        return;
    }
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

namespace {

// Self-contained SQ2U / SQ42U single-query search kernel reusing IntBeamPool, COLOC,
// HnswUpper dense descent, pf2hop, and QAES. Kept out of Uniform4b template bodies so
// Uniform4b codegen stays identical.
bool run_sq42u_one_impl(const ArcFlareIndex* self, const SoAGraph* graph, const HnswUpper& hnsw_upper,
                        const std::vector<uint32_t>& entry_points, const std::vector<float>& sq4u_lo,
                        const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& sq4u_rec,
                        const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& sq4u_nbr_blocks,
                        const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& upper_sq4u_codes,
                        void (*proj_fn)(const ArcFlareIndex*, const float*, float*), bool has_sq4u_proj, int sq4u_dim,
                        int sq4u_stride, float sq4u_step, const sq42u::Sq42uMeta& meta, int Draw, int D,
                        bool is_angular, bool has_raw_store, const SRHT* srht, const float* query, int dim,
                        const SearchParameters& params, SearchContext& ctx, const float*& q_ptr_out,
                        const float* preproj_sq4u, const QuantizedMedoidRouter* medoid_router) {
    (void)sq4u_step;
    (void)Draw;
    const size_t N = graph->size();
    if (N == 0) return false;
    const sq42u::LayoutSpec sp = meta.spec();
    const bool has_dyn = graph->hasTombstones() || graph->hasAnyOverflow();
    const bool coloc = !has_dyn && (sq4u_stride <= 512) && !sq4u_nbr_blocks.empty() &&
                       sq4u_nbr_blocks.size() == graph->edgeCount() * static_cast<size_t>(sq4u_stride);

    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
    const int ef_req = (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128);
    const int lp_ef = std::max(k_out, ef_req);
    const bool ef_lt_k = (params.ef > 0 && params.ef < k_out);
    const int max_expansions = ef_lt_k ? params.ef : std::numeric_limits<int>::max();
    const bool skip_rerank = (params.rerank_n < 0);
    const size_t auto_rr =
        skip_rerank ? static_cast<size_t>(k_out)
                    : ((params.rerank_n > 0) ? static_cast<size_t>(params.rerank_n)
                                             : std::min<size_t>(static_cast<size_t>(lp_ef),
                                                                std::max<size_t>(48, static_cast<size_t>(k_out) * 4)));
    const int req_n = std::max(k_out, static_cast<int>(auto_rr));
    const int pool_cap = (!skip_rerank && params.rerank_n > lp_ef && params.rerank_n <= 1024) ? params.rerank_n : lp_ef;
    const bool direct_pool = skip_rerank || (params.rerank_factor >= 0 && can_use_direct_pool(auto_rr, pool_cap) &&
                                             !graph->hasTombstones() && has_raw_store);

    ctx.stats = {};
    ctx.final_results.clear();
    if (!direct_pool) {
        ctx.results.clear();
        ctx.results.reserve(static_cast<size_t>(k_beam * 30));
    }
    ctx.ilp.reset(lp_ef, pool_cap);

    const float* q_ptr = prepare_query_norm_pad(query, dim, D, static_cast<size_t>(D), is_angular, ctx);
    const float* q_u = nullptr;
    if (has_sq4u_proj) {
        if (preproj_sq4u) {
            q_u = preproj_sq4u;
        } else {
            ctx.q_sq4u_proj.resize(static_cast<size_t>(sq4u_dim));
            proj_fn(self, q_ptr, ctx.q_sq4u_proj.data());
            q_u = ctx.q_sq4u_proj.data();
        }
    } else if (srht) {
        ctx.q_rot.resize(static_cast<size_t>(D));
        srht->apply(q_ptr, ctx.q_rot.data());
        q_u = ctx.q_rot.data();
    } else {
        return false;
    }

    ctx.q_sq4u.resize(static_cast<size_t>(sp.qperm_bytes()));
    int32_t qq2_hi = 0, qq2_lo = 0;
    sq42u::prepare_query_42(q_u, sp, sq4u_lo.data(), meta.step_hi, meta.step_lo, nullptr, ctx.q_sq4u.data(), &qq2_hi,
                            &qq2_lo);

    Sq42uEvalCtx ec;
    ec.uq = ctx.q_sq4u.data();
    ec.sp = sp;
    ec.w_hi = meta.w_hi_q10;
    ec.w_lo = meta.w_lo_q10;
    ec.qq2_hi = qq2_hi;
    ec.qq2_lo = qq2_lo;
    ec.step_hi = meta.step_hi;
    ec.step_lo = meta.step_lo;

    const size_t vis_words = (N + 63) / 64;
    const size_t avg_deg = N > 0 ? (graph->edgeCount() / N) : 0;
    bool use_ht = sq4u_ht_eligible(coloc, vis_words, lp_ef, params.ef, avg_deg);
    reset_visited_for_query(ctx, use_ht, sq4u_ht_cap_for_graph(coloc, lp_ef, avg_deg), vis_words, N);

    auto alive_id = [&](uint32_t id)
                        __attribute__((always_inline)) { return id < N && (!has_dyn || !graph->isTombstone(id)); };

    const uint8_t* const sq4u_base = sq4u_rec.data();
    const uint8_t* const coloc_base = sq4u_nbr_blocks.data();
    const size_t st = static_cast<size_t>(sp.stride);

    HnswUpper::DescendResultI32 ri{HnswUpper::kNone, std::numeric_limits<int32_t>::max(), 0};
    if (medoid_router && !medoid_router->empty()) [[unlikely]] {
        uint32_t seeds[8];
        const int want_seeds = (medoid_router->seedsPerCluster() > 1) ? 8 : 4;
        const int n_seeds = medoid_router->select(q_ptr, want_seeds, seeds);
        ri.evals = static_cast<uint64_t>(medoid_router->numMedoids());
        for (int si = 0; si < n_seeds; ++si) {
            const uint32_t sid = seeds[si];
            if (!alive_id(sid)) continue;
            bool dup = false;
            if (use_ht) {
                if (!ctx.vis_ht.can_fit(1)) [[unlikely]] {
                    ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                    use_ht = false;
                    const uint64_t w = sid >> 6;
                    const uint64_t bit = 1ULL << (sid & 63);
                    if (ctx.vis[w] & bit) {
                        dup = true;
                    } else {
                        ctx.vis[w] |= bit;
                        ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                    }
                } else {
                    dup = ctx.vis_ht.check_and_mark(sid);
                }
            } else {
                const uint64_t w = sid >> 6;
                const uint64_t bit = 1ULL << (sid & 63);
                if (ctx.vis[w] & bit) {
                    dup = true;
                } else {
                    ctx.vis[w] |= bit;
                    ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                }
            }
            if (dup) continue;
            const int32_t sc = ec.eval1_i32(sq4u_base + static_cast<size_t>(sid) * st);
            ctx.ilp.insert(sid, sc);
            if (ri.id == HnswUpper::kNone || sc < ri.score) {
                ri.id = sid;
                ri.score = sc;
            }
        }
    }
    if (ri.id == HnswUpper::kNone) {
        const size_t up_bytes = hnsw_upper.hasDense() ? hnsw_upper.dense().uid_to_gid.size() * st : 0;
        if (up_bytes > 0 && up_bytes <= (16ULL << 20) && upper_sq4u_codes.size() >= up_bytes) {
            ri = sq42u_descend_dense_i32(hnsw_upper, upper_sq4u_codes.data(), ec);
            if (has_dyn && ri.id != HnswUpper::kNone && !alive_id(ri.id)) ri.id = HnswUpper::kNone;
        } else if (!hnsw_upper.empty()) {
            auto pf_fn = [&](uint32_t id) {
                if (id < N) af_pf_l1(sq4u_base + static_cast<size_t>(id) * st);
            };
            auto d1 = [&](uint32_t id) -> float { return static_cast<float>(ec.eval1_i32(sq4u_base + id * st)); };
            auto dN = [&](const uint32_t* ids, int cnt, float* out) {
                for (int k = 0; k < cnt; ++k) out[k] = d1(ids[k]);
            };
            const HnswUpper::DescendResult dr = hnsw_upper.descendBatch(d1, dN, pf_fn, alive_id);
            ri.id = dr.id;
            ri.evals = dr.evals;
            ri.score =
                (dr.id != HnswUpper::kNone) ? static_cast<int32_t>(dr.dist) : std::numeric_limits<int32_t>::max();
        }
        if (ri.id == HnswUpper::kNone) {
            int32_t best = std::numeric_limits<int32_t>::max();
            for (uint32_t ep : entry_points) {
                if (!alive_id(ep)) continue;
                const int32_t s = ec.eval1_i32(sq4u_base + static_cast<size_t>(ep) * st);
                if (s < best) {
                    best = s;
                    ri.id = ep;
                    ri.score = s;
                }
            }
            if (ri.id == HnswUpper::kNone && alive_id(0)) {
                ri.id = 0;
                ri.score = ec.eval1_i32(sq4u_base);
            }
        }
        if (ri.id == HnswUpper::kNone) return false;
        if (use_ht) {
            if (!ctx.vis_ht.can_fit(1)) [[unlikely]] {
                ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                use_ht = false;
                mark_vis_dirty(ri.id, ctx.vis, ctx.vis_dirty);
            } else {
                ctx.vis_ht.check_and_mark(ri.id);
            }
        } else {
            mark_vis_dirty(ri.id, ctx.vis, ctx.vis_dirty);
        }
        ctx.ilp.insert(ri.id, ri.score);
    }
    ctx.stats.hnsw_seed_id = ri.id;
    ctx.stats.hnsw_seed_dist = ec.i32_to_dist1(ri.score);
    ctx.stats.hnsw_seed_evals = ri.evals;

    const int NO_IMPROVE_LIMIT = std::max(1, std::min(lp_ef, ef_req) * 2 / 3);
    const float term_eps = params.term_eps;
    const bool use_term = (term_eps >= 0.0f);
    const bool use_qaes = (params.adaptive_stop > 0.0f);
    QaesState qaes;
    if (use_qaes) qaes.reset(params.adaptive_stop, NO_IMPROVE_LIMIT);
    const int64_t qconst_comb = (sp.d_hi == 0)   ? static_cast<int64_t>(qq2_lo)
                                : (sp.d_lo == 0) ? static_cast<int64_t>(qq2_hi)
                                                 : (static_cast<int64_t>(meta.w_hi_q10) * static_cast<int64_t>(qq2_hi) +
                                                    static_cast<int64_t>(meta.w_lo_q10) * static_cast<int64_t>(qq2_lo));
    const double term_bias = use_term ? (static_cast<double>(term_eps) * 0.25 * static_cast<double>(qconst_comb)) : 0.0;
    const double term_coeff = use_term ? (1.0 + static_cast<double>(term_eps)) : 1.0;
    int32_t term_cached_dk = std::numeric_limits<int32_t>::max();
    int32_t term_cached_stop = std::numeric_limits<int32_t>::max();
    int32_t d_k_prev = std::numeric_limits<int32_t>::max();
    int no_improve_cnt = 0;

    uint64_t n_visits = 0, n_pf2hop = 0, n_sq_beam = 0;
    alignas(64) uint32_t unvis_ids[129];
    alignas(64) const uint8_t* unvis_ptrs[129];

    const int mp_k = (!ef_lt_k && ef_req >= 48) ? select_multipop_k(ef_req, 4) : 1;
    while (ctx.ilp.has_next() && n_visits < static_cast<uint64_t>(max_expansions)) {
        const int32_t dx = ctx.ilp.dists_[ctx.ilp.cur_];
        int32_t ext_s_thr = std::numeric_limits<int32_t>::max();
        if (use_term && ctx.ilp.size_ >= k_out) {
            const int32_t cur_dk = ctx.ilp.dists_[k_out - 1];
            if (cur_dk != term_cached_dk) [[unlikely]] {
                term_cached_dk = cur_dk;
                const double rhs = term_bias + term_coeff * static_cast<double>(cur_dk);
                term_cached_stop = (rhs >= 2147483640.0)    ? std::numeric_limits<int32_t>::max()
                                   : (rhs <= -2147483640.0) ? std::numeric_limits<int32_t>::min()
                                                            : static_cast<int32_t>(std::floor(rhs));
            }
            if (dx > term_cached_stop) break;
            if (direct_pool && term_cached_stop < std::numeric_limits<int32_t>::max() && ctx.ilp.size_ >= req_n &&
                ctx.ilp.dists_[req_n - 1] <= term_cached_stop) {
                ext_s_thr = term_cached_stop + 1;
            }
        }
        if (coloc && mp_k > 1 && ctx.ilp.size_ >= 4 && max_expansions > 1) {
            uint32_t x_mp[4];
            int32_t dx_mp[4];
            int m = 0;
            const int m_lim = static_cast<int>(
                std::min<uint64_t>(static_cast<uint64_t>(mp_k), static_cast<uint64_t>(max_expansions) - n_visits));
            while (m < m_lim && ctx.ilp.has_next()) {
                const int32_t cdx = ctx.ilp.dists_[ctx.ilp.cur_];
                if (use_term && cdx > term_cached_stop) break;
                dx_mp[m] = cdx;
                x_mp[m] = ctx.ilp.pop();
                ++m;
            }
            if (m == 0) break;
            if (ctx.ilp.cur_ < ctx.ilp.size_) {
                graph->prefetchNeighborsFull(IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]));
            }
            for (int b = 0; b < m; ++b) {
                if (!direct_pool) ctx.results.push_back({static_cast<float>(dx_mp[b]), x_mp[b]});
                graph->prefetchNeighborsFull(x_mp[b]);
                const uint8_t* xblk = coloc_base + graph->edgeOffset(x_mp[b]) * st;
                for (int cl = 0; cl < 4; ++cl) af_pf_l1(xblk + 64 * cl);
            }
            n_visits += static_cast<uint64_t>(m);
            if (use_qaes) {
                if (qaes_check_stop_i32(dx_mp[m - 1], ctx.ilp, k_out, m, qaes)) break;
            } else if (k_out > 0 && ctx.ilp.size_ >= k_out) {
                const int32_t d_k_cur = ctx.ilp.dists_[k_out - 1];
                if (d_k_cur < d_k_prev) {
                    d_k_prev = d_k_cur;
                    no_improve_cnt = 0;
                } else if ((no_improve_cnt += m) >= NO_IMPROVE_LIMIT) {
                    break;
                }
            }
            for (int b = 0; b < m; ++b) {
                const SoAGraph::NeighborView nbrs = graph->getNeighbors(x_mp[b]);
                const uint32_t* nbr_ids = nbrs.data;
                const size_t n_nbrs = nbrs.size();
                if (n_nbrs == 0) continue;
                if (use_ht && !ctx.vis_ht.can_fit(n_nbrs)) [[unlikely]] {
                    ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                    use_ht = false;
                }
                const uint8_t* u_blk = coloc_base + graph->edgeOffset(x_mp[b]) * st;
                n_sq_beam += sq42u_score_coloc_sbv_ilp(ec, nbr_ids, u_blk, n_nbrs, N, ctx.ilp, use_ht, ctx.vis_ht,
                                                       ctx.vis, ctx.vis_dirty, ext_s_thr);
            }
            if (params.pf2hop && ctx.ilp.cur_ < ctx.ilp.size_) {
                ++n_pf2hop;
                graph->prefetchNeighborsFull(IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]));
            }
            continue;
        }
        const uint32_t x = ctx.ilp.pop();
        if (ctx.ilp.cur_ < ctx.ilp.size_) graph->prefetchNeighborsFull(IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]));
        if (!direct_pool) ctx.results.push_back({static_cast<float>(dx), x});
        ++n_visits;
        if (use_qaes) {
            if (qaes_check_stop_i32(dx, ctx.ilp, k_out, 1, qaes)) break;
        } else {
            if (check_no_improve_i32(ctx.ilp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) break;
        }

        const SoAGraph::NeighborView nbrs = graph->getNeighbors(x);
        const uint32_t* nbr_ids = nbrs.data;
        const size_t n_nbrs = nbrs.size();
        if (n_nbrs > 0) {
            if (use_ht && !ctx.vis_ht.can_fit(n_nbrs)) [[unlikely]] {
                ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                use_ht = false;
            }
            if (coloc) {
                const uint8_t* u_blk = coloc_base + graph->edgeOffset(x) * st;
                n_sq_beam += sq42u_score_coloc_sbv_ilp(ec, nbr_ids, u_blk, n_nbrs, N, ctx.ilp, use_ht, ctx.vis_ht,
                                                       ctx.vis, ctx.vis_dirty, ext_s_thr);
            } else {
                auto process_list = [&](const uint32_t* ids, size_t cnt) {
                    int unvis_cnt = 0;
                    const bool ht_epoch = ctx.vis_ht.epoch_mode_;
                    for (size_t ni = 0; ni < cnt; ++ni) {
                        const uint32_t u = ids[ni];
                        if (!alive_id(u)) continue;
                        if (use_ht) {
                            if (ht_epoch ? ctx.vis_ht.check_and_mark_epoch(u) : ctx.vis_ht.check_and_mark_large(u))
                                continue;
                        } else {
                            const uint64_t w = u >> 6;
                            const uint64_t bit = 1ULL << (u & 63);
                            if (ctx.vis[w] & bit) continue;
                            ctx.vis[w] |= bit;
                            ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                        }
                        unvis_ids[unvis_cnt] = u;
                        unvis_ptrs[unvis_cnt] = sq4u_base + static_cast<size_t>(u) * st;
                        if (++unvis_cnt == 128) {
                            n_sq_beam += static_cast<uint64_t>(unvis_cnt);
                            sq42u_score_unvis_ilp(ec, unvis_ids, unvis_ptrs, unvis_cnt, ctx.ilp, ext_s_thr);
                            unvis_cnt = 0;
                        }
                    }
                    if (unvis_cnt > 0) {
                        n_sq_beam += static_cast<uint64_t>(unvis_cnt);
                        sq42u_score_unvis_ilp(ec, unvis_ids, unvis_ptrs, unvis_cnt, ctx.ilp, ext_s_thr);
                    }
                };
                process_list(nbr_ids, n_nbrs);
                if (has_dyn) {
                    const SoAGraph::NeighborView ov = graph->getOverflow(x);
                    if (ov.size() > 0) {
                        if (use_ht && !ctx.vis_ht.can_fit(ov.size())) [[unlikely]] {
                            ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                            use_ht = false;
                        }
                        process_list(ov.data, ov.size());
                    }
                }
            }
        }
        if (params.pf2hop && ctx.ilp.cur_ < ctx.ilp.size_) {
            ++n_pf2hop;
            graph->prefetchNeighborsFull(IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]));
        }
    }
    (void)self;
    ctx.stats.visits = n_visits;
    ctx.stats.pf2hop_hops = n_pf2hop;
    ctx.stats.sq4u_evals = ri.evals + n_sq_beam;
    ctx.stats.sq4u_beam_evals = n_sq_beam;
    ctx.stats.pool = direct_pool ? std::min<size_t>(static_cast<size_t>(ctx.ilp.size_), auto_rr) : ctx.results.size();
    q_ptr_out = q_ptr;
    return true;
}

template <int G, bool COLOC>
void runBatchSq42uInterleaved(const ArcFlareIndex* self, const SoAGraph* graph, const HnswUpper& hnsw_upper,
                              const std::vector<uint32_t>& entry_points, const QuantizedMedoidRouter* medoid_router,
                              const std::vector<float>& sq4u_lo,
                              const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& sq4u_rec,
                              const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& sq4u_nbr_blocks,
                              const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& upper_sq4u_codes,
                              void (*proj_fn)(const ArcFlareIndex*, const float*, float*),
                              void (*fin_fn)(const ArcFlareIndex*, const float*, int, const SearchParameters&,
                                             SearchContext&, uint32_t*, float*),
                              void (*flat_fn)(const ArcFlareIndex*, const float*, int, const SearchParameters&,
                                              SearchContext&, uint32_t*, float*),
                              bool has_sq4u_proj, int sq4u_dim, const sq42u::Sq42uMeta& meta, int Draw, int D,
                              bool is_angular, bool has_raw_store, const SRHT* srht, const float* queries, int nq,
                              int dim, const SearchParameters& params, int nt, uint32_t* out_ids, float* out_dists) {
#ifndef _OPENMP
    (void)nt;
#endif
    const size_t N = graph->size();
    const sq42u::LayoutSpec sp = meta.spec();
    const size_t st = static_cast<size_t>(sp.stride);
    const int rec_cl = std::min(4, (sp.stride + 63) / 64);
    const int eff_pfah = std::min(16, std::max(8, 24 / rec_cl));
    const uint8_t* const sq4u_base = sq4u_rec.data();
    const uint8_t* const coloc_base = sq4u_nbr_blocks.data();

    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
    const int ef_req = (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128);
    const int lp_ef = std::max(k_out, ef_req);
    const bool ef_lt_k = (params.ef > 0 && params.ef < k_out);
    const int max_expansions = ef_lt_k ? params.ef : std::numeric_limits<int>::max();
    const int NO_IMPROVE_LIMIT = std::max(1, std::min(lp_ef, ef_req) * 2 / 3);
    const float term_eps = params.term_eps;
    const bool use_term = (term_eps >= 0.0f);
    const bool use_qaes = (params.adaptive_stop > 0.0f);
    const double term_coeff = use_term ? (1.0 + static_cast<double>(term_eps)) : 1.0;
    const bool skip_rerank = (params.rerank_n < 0);
    const size_t auto_rr =
        skip_rerank ? static_cast<size_t>(k_out)
                    : ((params.rerank_n > 0) ? static_cast<size_t>(params.rerank_n)
                                             : std::min<size_t>(static_cast<size_t>(lp_ef),
                                                                std::max<size_t>(48, static_cast<size_t>(k_out) * 4)));
    const int req_n = std::max(k_out, static_cast<int>(auto_rr));
    const int pool_cap = (!skip_rerank && params.rerank_n > lp_ef && params.rerank_n <= 1024) ? params.rerank_n : lp_ef;
    const bool direct_pool = skip_rerank || (params.rerank_factor >= 0 && can_use_direct_pool(auto_rr, pool_cap) &&
                                             !graph->hasTombstones() && has_raw_store);

    const size_t vis_words = (N + 63) / 64;
    const size_t avg_deg = N > 0 ? (graph->edgeCount() / N) : 0;
    const bool ht_eligible = sq4u_ht_eligible(COLOC, vis_words, lp_ef, params.ef, avg_deg);
    const size_t ht_cap = sq4u_ht_cap_for_graph(COLOC, lp_ef, avg_deg);
    const size_t up_bytes = hnsw_upper.hasDense() ? hnsw_upper.dense().uid_to_gid.size() * st : 0;
    const bool use_dense_upper = (up_bytes > 0 && up_bytes <= (16ULL << 20) && upper_sq4u_codes.size() >= up_bytes);
    const bool use_rec_pf = (!COLOC) && (N * st > (32ULL << 20));

    constexpr int kTile = 32;
    const int n_tiles = (nq + kTile - 1) / kTile;

    struct Slot {
        int qi = 0;
        const float* q_ptr = nullptr;
        uint32_t cur_x = 0;
        uint32_t pf_pred = UINT32_MAX;
        int visits = 0;
        int no_improve_cnt = 0;
        int32_t d_k_prev_i32 = std::numeric_limits<int32_t>::max();
        double term_bias = 0.0;
        int32_t term_cached_dk = std::numeric_limits<int32_t>::max();
        int32_t term_cached_stop = std::numeric_limits<int32_t>::max();
        int32_t ext_s_thr = std::numeric_limits<int32_t>::max();
        int unvis_cnt = 0;
        size_t coloc_cnt = 0;
        const uint32_t* coloc_ids = nullptr;
        const uint8_t* coloc_blk = nullptr;
        bool use_ht = false;
        bool active = false;
        Sq42uEvalCtx ec{};
        QaesState qaes{};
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
                fin_fn(self, sl[s].q_ptr, Draw, params, ctxs[s], out_ids + static_cast<size_t>(qi) * k_out,
                       out_dists ? (out_dists + static_cast<size_t>(qi) * k_out) : nullptr);
            };

            auto advance_slot = [&](int s) __attribute__((always_inline)) -> bool {
                if (sl[s].visits >= max_expansions) return false;
                IntBeamPool& lp = ctxs[s].ilp;
                if (!lp.has_next()) return false;
                const int32_t dx = lp.dists_[lp.cur_];
                sl[s].ext_s_thr = std::numeric_limits<int32_t>::max();
                if (use_term && lp.size_ >= k_out) {
                    const int32_t cur_dk = lp.dists_[k_out - 1];
                    if (cur_dk != sl[s].term_cached_dk) [[unlikely]] {
                        sl[s].term_cached_dk = cur_dk;
                        const double rhs = sl[s].term_bias + term_coeff * static_cast<double>(cur_dk);
                        sl[s].term_cached_stop = (rhs >= 2147483640.0)    ? std::numeric_limits<int32_t>::max()
                                                 : (rhs <= -2147483640.0) ? std::numeric_limits<int32_t>::min()
                                                                          : static_cast<int32_t>(std::floor(rhs));
                    }
                    if (dx > sl[s].term_cached_stop) return false;
                    if (direct_pool && sl[s].term_cached_stop < std::numeric_limits<int32_t>::max() &&
                        lp.size_ >= req_n && lp.dists_[req_n - 1] <= sl[s].term_cached_stop) {
                        sl[s].ext_s_thr = sl[s].term_cached_stop + 1;
                    }
                }
                const uint32_t x = lp.pop();
                ++sl[s].visits;
                if (!direct_pool) ctxs[s].results.push_back({static_cast<float>(dx), x});
                if (use_qaes) {
                    if (qaes_check_stop_i32(dx, lp, k_out, 1, sl[s].qaes)) return false;
                } else if (check_no_improve_i32(lp, k_out, NO_IMPROVE_LIMIT, sl[s].d_k_prev_i32,
                                                sl[s].no_improve_cnt)) {
                    return false;
                }
                sl[s].cur_x = x;
                if (x != sl[s].pf_pred) graph->prefetchNeighborsFull(x);
                if (params.pf2hop && lp.cur_ < lp.size_) {
                    const uint32_t nxt = IntBeamPool::rawid(lp.ids_[lp.cur_]);
                    sl[s].pf_pred = nxt;
                    graph->prefetchNeighborsFull(nxt);
                } else {
                    sl[s].pf_pred = UINT32_MAX;
                }
                if constexpr (COLOC) {
                    const uint8_t* xblk = coloc_base + graph->edgeOffset(x) * st;
                    for (int cl = 0; cl < 4; ++cl) af_pf_l1(xblk + 64 * cl);
                }
                return true;
            };

            auto init_slot = [&](int s) -> bool {
                while (next_bi < b) {
                    const int bi = next_bi++;
                    const int qi = q0 + bi;
                    SearchContext& ctx = ctxs[s];
                    Slot& st_s = sl[s];
                    const float* q_row = queries + static_cast<size_t>(qi) * dim;
                    const float* q_ptr = prepare_query_norm_pad(q_row, dim, D, static_cast<size_t>(D), is_angular, ctx);

                    const float* q_u = nullptr;
                    if (has_sq4u_proj) {
                        ctx.q_sq4u_proj.resize(static_cast<size_t>(sq4u_dim));
                        proj_fn(self, q_ptr, ctx.q_sq4u_proj.data());
                        q_u = ctx.q_sq4u_proj.data();
                    } else if (srht) {
                        ctx.q_rot.resize(static_cast<size_t>(D));
                        srht->apply(q_ptr, ctx.q_rot.data());
                        q_u = ctx.q_rot.data();
                    } else {
                        flat_fn(self, q_row, dim, params, ctx, out_ids + static_cast<size_t>(qi) * k_out,
                                out_dists ? (out_dists + static_cast<size_t>(qi) * k_out) : nullptr);
                        continue;
                    }

                    ctx.q_sq4u.resize(static_cast<size_t>(sp.qperm_bytes()));
                    int32_t qq2_hi = 0, qq2_lo = 0;
                    sq42u::prepare_query_42(q_u, sp, sq4u_lo.data(), meta.step_hi, meta.step_lo, nullptr,
                                            ctx.q_sq4u.data(), &qq2_hi, &qq2_lo);

                    st_s.qi = qi;
                    st_s.q_ptr = q_ptr;
                    st_s.pf_pred = UINT32_MAX;
                    st_s.visits = 0;
                    st_s.no_improve_cnt = 0;
                    if (use_qaes) st_s.qaes.reset(params.adaptive_stop, NO_IMPROVE_LIMIT);
                    st_s.d_k_prev_i32 = std::numeric_limits<int32_t>::max();
                    const int64_t qconst_comb =
                        (sp.d_hi == 0)   ? static_cast<int64_t>(qq2_lo)
                        : (sp.d_lo == 0) ? static_cast<int64_t>(qq2_hi)
                                         : (static_cast<int64_t>(meta.w_hi_q10) * static_cast<int64_t>(qq2_hi) +
                                            static_cast<int64_t>(meta.w_lo_q10) * static_cast<int64_t>(qq2_lo));
                    st_s.term_bias =
                        use_term ? (static_cast<double>(term_eps) * 0.25 * static_cast<double>(qconst_comb)) : 0.0;
                    st_s.term_cached_dk = std::numeric_limits<int32_t>::max();
                    st_s.term_cached_stop = std::numeric_limits<int32_t>::max();
                    st_s.ext_s_thr = std::numeric_limits<int32_t>::max();
                    st_s.unvis_cnt = 0;
                    st_s.coloc_cnt = 0;
                    st_s.use_ht = ht_eligible;
                    st_s.ec.uq = ctx.q_sq4u.data();
                    st_s.ec.sp = sp;
                    st_s.ec.w_hi = meta.w_hi_q10;
                    st_s.ec.w_lo = meta.w_lo_q10;
                    st_s.ec.qq2_hi = qq2_hi;
                    st_s.ec.qq2_lo = qq2_lo;
                    st_s.ec.step_hi = meta.step_hi;
                    st_s.ec.step_lo = meta.step_lo;

                    reset_visited_for_query(ctx, st_s.use_ht, ht_cap, vis_words, N);
                    if (!direct_pool) {
                        ctx.results.clear();
                        if (ctx.results.capacity() < static_cast<size_t>(k_beam * 30))
                            ctx.results.reserve(static_cast<size_t>(k_beam * 30));
                    }
                    ctx.ilp.reset(lp_ef, pool_cap);

                    HnswUpper::DescendResultI32 ri{HnswUpper::kNone, std::numeric_limits<int32_t>::max(), 0};
                    if (medoid_router && !medoid_router->empty()) [[unlikely]] {
                        uint32_t seeds[8];
                        const int want_seeds = (medoid_router->seedsPerCluster() > 1) ? 8 : 4;
                        const int n_seeds = medoid_router->select(q_ptr, want_seeds, seeds);
                        ri.evals = static_cast<uint64_t>(medoid_router->numMedoids());
                        for (int si = 0; si < n_seeds; ++si) {
                            const uint32_t sid = seeds[si];
                            if (sid >= N) continue;
                            bool dup = false;
                            if (st_s.use_ht) {
                                if (!ctx.vis_ht.can_fit(1)) [[unlikely]] {
                                    ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                                    st_s.use_ht = false;
                                    const uint64_t w = sid >> 6;
                                    const uint64_t bit = 1ULL << (sid & 63);
                                    if (ctx.vis[w] & bit) {
                                        dup = true;
                                    } else {
                                        ctx.vis[w] |= bit;
                                        ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                                    }
                                } else {
                                    dup = ctx.vis_ht.check_and_mark(sid);
                                }
                            } else {
                                const uint64_t w = sid >> 6;
                                const uint64_t bit = 1ULL << (sid & 63);
                                if (ctx.vis[w] & bit) {
                                    dup = true;
                                } else {
                                    ctx.vis[w] |= bit;
                                    ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                                }
                            }
                            if (dup) continue;
                            const int32_t sc = st_s.ec.eval1_i32(sq4u_base + static_cast<size_t>(sid) * st);
                            ctx.ilp.insert(sid, sc);
                            if (ri.id == HnswUpper::kNone || sc < ri.score) {
                                ri.id = sid;
                                ri.score = sc;
                            }
                        }
                    }
                    if (ri.id == HnswUpper::kNone) {
                        if (use_dense_upper) {
                            ri = sq42u_descend_dense_i32(hnsw_upper, upper_sq4u_codes.data(), st_s.ec);
                        } else if (!hnsw_upper.empty()) {
                            auto pf_fn = [&](uint32_t id) {
                                if (id < N) af_pf_l1(sq4u_base + static_cast<size_t>(id) * st);
                            };
                            auto d1 = [&](uint32_t id) -> float {
                                return static_cast<float>(st_s.ec.eval1_i32(sq4u_base + static_cast<size_t>(id) * st));
                            };
                            auto dN = [&](const uint32_t* ids, int cnt, float* out) {
                                for (int k = 0; k < cnt; ++k) out[k] = d1(ids[k]);
                            };
                            auto alive_id = [&](uint32_t id) __attribute__((always_inline)) { return id < N; };
                            const HnswUpper::DescendResult dr = hnsw_upper.descendBatch(d1, dN, pf_fn, alive_id);
                            ri.id = dr.id;
                            ri.evals = dr.evals;
                            ri.score = (dr.id != HnswUpper::kNone) ? static_cast<int32_t>(dr.dist)
                                                                   : std::numeric_limits<int32_t>::max();
                        }
                        if (ri.id == HnswUpper::kNone) {
                            int32_t best = std::numeric_limits<int32_t>::max();
                            for (uint32_t ep : entry_points) {
                                if (ep >= N) continue;
                                const int32_t sc = st_s.ec.eval1_i32(sq4u_base + static_cast<size_t>(ep) * st);
                                if (sc < best) {
                                    best = sc;
                                    ri.id = ep;
                                    ri.score = sc;
                                }
                            }
                            if (ri.id == HnswUpper::kNone && N > 0) {
                                ri.id = 0;
                                ri.score = st_s.ec.eval1_i32(sq4u_base);
                            }
                        }
                        if (ri.id == HnswUpper::kNone) {
                            flat_fn(self, q_row, dim, params, ctx, out_ids + static_cast<size_t>(qi) * k_out,
                                    out_dists ? (out_dists + static_cast<size_t>(qi) * k_out) : nullptr);
                            continue;
                        }
                        if (st_s.use_ht) {
                            if (!ctx.vis_ht.can_fit(1)) [[unlikely]] {
                                ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                                st_s.use_ht = false;
                                mark_vis_dirty(ri.id, ctx.vis, ctx.vis_dirty);
                            } else {
                                ctx.vis_ht.check_and_mark(ri.id);
                            }
                        } else {
                            mark_vis_dirty(ri.id, ctx.vis, ctx.vis_dirty);
                        }
                        ctx.ilp.insert(ri.id, ri.score);
                    }
                    if (advance_slot(s)) {
                        st_s.active = true;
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
                // Stage A: load neighbor lists, mark visited, issue prefetches
                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active) continue;
                    Slot& st_s = sl[s];
                    SearchContext& ctx = ctxs[s];
                    const SoAGraph::NeighborView u_csr = graph->getNeighbors(st_s.cur_x);
                    const uint32_t* u_ids = u_csr.data;
                    const size_t u_cnt = u_csr.size();
                    st_s.unvis_cnt = 0;
                    st_s.coloc_cnt = 0;
                    if (u_cnt == 0) continue;
                    if (st_s.use_ht && !ctx.vis_ht.can_fit(u_cnt)) [[unlikely]] {
                        ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                        st_s.use_ht = false;
                    }
                    if constexpr (COLOC) {
                        const uint8_t* u_blk = coloc_base + graph->edgeOffset(st_s.cur_x) * st;
                        const size_t blk_bytes = std::min<size_t>(u_cnt * st, 2048);
                        for (size_t off = 256; off < blk_bytes; off += 64) af_pf_l1(u_blk + off);
                        st_s.coloc_ids = u_ids;
                        st_s.coloc_blk = u_blk;
                        st_s.coloc_cnt = u_cnt;
                    } else {
                        const bool ht_epoch = ctx.vis_ht.epoch_mode_;
                        if (use_rec_pf) {
                            for (int pf = 0; pf < eff_pfah && static_cast<size_t>(pf) < u_cnt; ++pf) {
                                const uint32_t pid = u_ids[pf];
                                if (pid < N) {
                                    const uint8_t* vp = sq4u_base + static_cast<size_t>(pid) * st;
                                    for (int c = 0; c < rec_cl; ++c) af_pf_l1(vp + 64 * c);
                                }
                            }
                        }
                        for (size_t ni = 0; ni < u_cnt; ++ni) {
                            if (use_rec_pf && ni + static_cast<size_t>(eff_pfah) < u_cnt) {
                                const uint32_t pid = u_ids[ni + static_cast<size_t>(eff_pfah)];
                                if (pid < N) {
                                    const uint8_t* vp = sq4u_base + static_cast<size_t>(pid) * st;
                                    for (int c = 0; c < rec_cl; ++c) af_pf_l1(vp + 64 * c);
                                }
                            }
                            const uint32_t u = u_ids[ni];
                            if (u >= N) [[unlikely]]
                                continue;
                            if (st_s.use_ht) {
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
                            const uint8_t* vp = sq4u_base + static_cast<size_t>(u) * st;
                            for (int c = 0; c < rec_cl; ++c) af_pf_l1(vp + 64 * c);
                            st_s.unvis_ids[st_s.unvis_cnt] = u;
                            st_s.unvis_ptrs[st_s.unvis_cnt] = vp;
                            if (++st_s.unvis_cnt == 128) [[unlikely]] {
                                sq42u_score_unvis_ilp(st_s.ec, st_s.unvis_ids, st_s.unvis_ptrs, 128, ctx.ilp,
                                                      st_s.ext_s_thr);
                                st_s.unvis_cnt = 0;
                            }
                        }
                    }
                }

                // Stage B: 4-way score all prefetched unvisited neighbors
                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active) continue;
                    Slot& st_s = sl[s];
                    SearchContext& ctx = ctxs[s];
                    if constexpr (COLOC) {
                        if (st_s.coloc_cnt > 0) {
                            sq42u_score_coloc_sbv_ilp(st_s.ec, st_s.coloc_ids, st_s.coloc_blk, st_s.coloc_cnt, N,
                                                      ctx.ilp, st_s.use_ht, ctx.vis_ht, ctx.vis, ctx.vis_dirty,
                                                      st_s.ext_s_thr);
                            st_s.coloc_cnt = 0;
                        }
                    } else {
                        if (st_s.unvis_cnt == 0) continue;
                        sq42u_score_unvis_ilp(st_s.ec, st_s.unvis_ids, st_s.unvis_ptrs, st_s.unvis_cnt, ctx.ilp,
                                              st_s.ext_s_thr);
                        st_s.unvis_cnt = 0;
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

} // namespace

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
    const int ef_req = (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128);
    const int lp_ef = std::max(k_out, ef_req);
    const bool ef_lt_k = (params.ef > 0 && params.ef < k_out);
    const int max_expansions = ef_lt_k ? params.ef : std::numeric_limits<int>::max();
    const int NO_IMPROVE_LIMIT = std::max(1, std::min(lp_ef, ef_req) * 2 / 3);
    const float term_eps = params.term_eps;
    const bool use_term = USE_TERM_EPS && (term_eps >= 0.0f);
    const bool use_qaes = USE_TERM_EPS && (params.adaptive_stop > 0.0f);
    const bool skip_rerank = (params.rerank_n < 0);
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
    const size_t qpad_dim = static_cast<size_t>(D);
    const int sq4u_cl = std::min(4, (STRIDE + 63) / 64);

    constexpr int kTile = 32;
    const int n_tiles = (nq + kTile - 1) / kTile;
    const size_t avg_deg = N > 0 ? (graph_->edgeCount() / N) : 0;
    const bool ht_eligible = sq4u_ht_eligible(COLOC, vis_words, lp_ef, params.ef, avg_deg);
    const size_t ht_cap = sq4u_ht_cap_for_graph(COLOC, lp_ef, avg_deg);
    const size_t auto_sq4u_rr =
        skip_rerank ? static_cast<size_t>(k_out)
                    : ((params.rerank_n > 0) ? static_cast<size_t>(params.rerank_n)
                                             : std::min<size_t>(static_cast<size_t>(lp_ef),
                                                                std::max<size_t>(48, static_cast<size_t>(k_out) * 4)));
    const int pool_cap = (!skip_rerank && params.rerank_n > lp_ef && params.rerank_n <= 1024) ? params.rerank_n : lp_ef;
    const bool direct_pool = skip_rerank || (params.rerank_factor >= 0 && can_use_direct_pool(auto_sq4u_rr, pool_cap) &&
                                             !graph_->hasTombstones() && hasRawStore());
    const bool sq4u_int_score = skip_rerank || (params.rerank_factor >= 0 && hasRawStore());
    const float term_coeff = USE_TERM_EPS ? (1.0f + term_eps) : 1.0f;
    const int req_n = std::max(k_out, static_cast<int>(auto_sq4u_rr));

    struct Slot {
        int qi = 0;
        const float* q_ptr = nullptr;
        uint32_t cur_x = 0;
        uint32_t pf_pred = UINT32_MAX;
        int visits = 0;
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
        struct EmptyQaes {};
        [[no_unique_address]] alignas(64) std::conditional_t<COLOC, EmptyUnvis, uint32_t[129]> unvis_ids{};
        [[no_unique_address]] alignas(64) std::conditional_t<COLOC, EmptyUnvis, const uint8_t* [129]> unvis_ptrs{};
        [[no_unique_address]] std::conditional_t<USE_TERM_EPS, QaesState, EmptyQaes> qaes{};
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
                if (sl[s].visits >= max_expansions) return false;
                uint32_t x;
                if (sq4u_int_score) {
                    IntBeamPool& lp = ctxs[s].ilp;
                    if (!lp.has_next()) return false;
                    const int32_t dx = lp.dists_[lp.cur_];
                    if constexpr (USE_TERM_EPS) {
                        sl[s].ext_s_thr = std::numeric_limits<int32_t>::max();
                        if (use_term && lp.size_ >= k_out) {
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
                    ++sl[s].visits;
                    if (!direct_pool) ctxs[s].results.push_back({static_cast<float>(dx), x});
                    if constexpr (USE_TERM_EPS) {
                        if (use_qaes) {
                            if (qaes_check_stop_i32(dx, lp, k_out, 1, sl[s].qaes)) return false;
                        } else if (check_no_improve_i32(lp, k_out, NO_IMPROVE_LIMIT, sl[s].d_k_prev_i32,
                                                        sl[s].no_improve_cnt)) {
                            return false;
                        }
                    } else {
                        if (check_no_improve_i32(lp, k_out, NO_IMPROVE_LIMIT, sl[s].d_k_prev_i32, sl[s].no_improve_cnt))
                            return false;
                    }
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
                        if (use_term && sq4u_term_stop(dx, lp, k_out, term_eps, false, sl[s].q_sq4u_qq2)) {
                            return false;
                        }
                    }
                    x = lp.pop();
                    ++sl[s].visits;
                    if (!direct_pool) ctxs[s].results.push_back({dx, x});
                    if constexpr (USE_TERM_EPS) {
                        if (use_qaes) {
                            if (qaes_check_stop_f32(dx, lp, k_out, 1, sl[s].qaes)) return false;
                        } else if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, sl[s].d_k_prev,
                                                    sl[s].no_improve_cnt)) {
                            return false;
                        }
                    } else {
                        if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, sl[s].d_k_prev, sl[s].no_improve_cnt))
                            return false;
                    }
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
                    st.visits = 0;
                    st.no_improve_cnt = 0;
                    if constexpr (USE_TERM_EPS) {
                        if (use_qaes) st.qaes.reset(params.adaptive_stop, NO_IMPROVE_LIMIT);
                    }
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
                    st.term_qq2_bias = use_term ? ((term_eps * 0.25f) * static_cast<float>(st.q_sq4u_qq2)) : 0.0f;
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
                        ctx.ilp.reset(lp_ef, pool_cap);
                    else
                        ctx.lp.reset(lp_ef, pool_cap);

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

template <int PF_AHEAD = 0>
inline __attribute__((always_inline)) void pdsq8_score_unvis_ilp_dyn(int pd_dmain, const int8_t* q_pd_i8,
                                                                     const uint32_t* unvis_ids,
                                                                     const uint8_t* const* unvis_ptrs, int unvis_cnt,
                                                                     IntBeamPool& lp) {
    const int pd_cl = std::min(8, pd_dmain / 64);
    int ui = 0;
#if defined(__AVX512BW__) || defined(__AVX2__)
    alignas(32) int32_t s8[8];
    for (; ui + 8 <= unvis_cnt; ui += 8) {
        if constexpr (PF_AHEAD > 0) {
            const int pf_end = std::min(unvis_cnt, ui + PF_AHEAD + 8);
            for (int pi = ui + PF_AHEAD; pi < pf_end; ++pi) {
                const uint8_t* vp = unvis_ptrs[pi];
                for (int cl = 0; cl < pd_cl; ++cl) af_pf_l1(vp + 64 * cl);
            }
        }
        pdsq8_dot_8x_dyn(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3], unvis_ptrs[ui + 4],
                         unvis_ptrs[ui + 5], unvis_ptrs[ui + 6], unvis_ptrs[ui + 7], q_pd_i8, pd_dmain, s8);
        const __m256i vd8 =
            _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_load_si256(reinterpret_cast<const __m256i*>(s8)));
        insert8_filtered_ilp_vec(lp, unvis_ids + ui, vd8);
    }
    if (ui + 4 <= unvis_cnt) {
        alignas(16) int32_t s4[4];
        pdsq8_dot_4x_dyn(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3], q_pd_i8, pd_dmain,
                         s4);
        const __m128i vd4 = _mm_sub_epi32(_mm_setzero_si128(), _mm_load_si128(reinterpret_cast<const __m128i*>(s4)));
        insert4_filtered_ilp_vec(lp, unvis_ids + ui, vd4);
        ui += 4;
    }
#else
    (void)pd_cl;
    for (; ui + 4 <= unvis_cnt; ui += 4) {
        int32_t s4[4];
        pdsq8_dot_4x_dyn(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3], q_pd_i8, pd_dmain,
                         s4);
        for (int j = 0; j < 4; ++j) lp.insert(unvis_ids[ui + j], -s4[j]);
    }
#endif
    for (; ui < unvis_cnt; ++ui) {
        lp.insert(unvis_ids[ui], -pdsq8_dot_1x_dyn(unvis_ptrs[ui], q_pd_i8, pd_dmain));
    }
}

template <int PD_DMAIN_T, int PF_AHEAD = 0>
__attribute__((always_inline)) inline void pdsq8_score_unvis_ilp_dispatch(int pd_dmain, const int8_t* q_pd_i8,
                                                                          const uint32_t* unvis_ids,
                                                                          const uint8_t* const* unvis_ptrs,
                                                                          int unvis_cnt, IntBeamPool& lp) {
#if defined(__AVX512BW__) || defined(__AVX2__)
    if constexpr (PD_DMAIN_T > 0) {
        pdsq8_score_unvis_ilp_fixed<PD_DMAIN_T, PF_AHEAD>(q_pd_i8, unvis_ids, unvis_ptrs, unvis_cnt, lp);
    } else if (pd_dmain == 192) {
        pdsq8_score_unvis_ilp_fixed<192, PF_AHEAD>(q_pd_i8, unvis_ids, unvis_ptrs, unvis_cnt, lp);
    } else if (pd_dmain == 256) {
        pdsq8_score_unvis_ilp_fixed<256, PF_AHEAD>(q_pd_i8, unvis_ids, unvis_ptrs, unvis_cnt, lp);
    } else {
        pdsq8_score_unvis_ilp_dyn<PF_AHEAD>(pd_dmain, q_pd_i8, unvis_ids, unvis_ptrs, unvis_cnt, lp);
    }
#else
    pdsq8_score_unvis_ilp_dyn<PF_AHEAD>(pd_dmain, q_pd_i8, unvis_ids, unvis_ptrs, unvis_cnt, lp);
#endif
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
        pdsq8_score_unvis_dyn<INT_SCORE, PF_AHEAD>(pd_dmain, q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids, unvis_ptrs,
                                                   unvis_cnt, lp);
    }
#else
    pdsq8_score_unvis_dyn<INT_SCORE, PF_AHEAD>(pd_dmain, q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids, unvis_ptrs,
                                               unvis_cnt, lp);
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
    const int ef_req = (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128);
    const int lp_ef = std::max(k_out, ef_req);
    const bool ef_lt_k = (params.ef > 0 && params.ef < k_out);
    const int max_expansions = ef_lt_k ? params.ef : std::numeric_limits<int>::max();
    const int NO_IMPROVE_LIMIT = std::max(1, std::min(lp_ef, ef_req) * 2 / 3);
    const bool skip_rerank = (params.rerank_n < 0);
    const size_t vis_words = (N + 63) / 64;
    const size_t qpad_dim = static_cast<size_t>(Draw);

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr int kPdQMax = 127;
#else
    constexpr int kPdQMax = 63;
#endif

    constexpr int kTile = 32;
    const int n_tiles = (nq + kTile - 1) / kTile;
    const size_t pd_refine_n = skip_rerank
                                   ? static_cast<size_t>(k_out)
                                   : ((params.rerank_n > 0) ? static_cast<size_t>(params.rerank_n)
                                                            : std::max<size_t>(20, static_cast<size_t>(k_out) * 2));
    const float pd_term_eps = params.term_eps;
    const bool pd_use_term = USE_TERM_EPS && (pd_term_eps >= 0.0f);
    const bool pd_use_qaes = USE_TERM_EPS && (params.adaptive_stop > 0.0f);
    const size_t avg_deg = N > 0 ? (graph_->edgeCount() / N) : 0;
    const bool ht_eligible = sq4u_ht_eligible(false, vis_words, lp_ef, params.ef, avg_deg);
    const size_t ht_cap = sq4u_ht_cap_for_graph(false, lp_ef, avg_deg);
    const bool direct_pool = skip_rerank || can_use_direct_pool(pd_refine_n, lp_ef);

    struct Slot {
        int qi = 0;
        const float* q_ptr = nullptr;
        uint32_t cur_x = 0;
        uint32_t pf_pred = UINT32_MAX;
        int visits = 0;
        int no_improve_cnt = 0;
        float d_k_prev = std::numeric_limits<float>::max();
        float pdsq8_bias = 0.0f;
        float pdsq8_scale = 0.0f;
        alignas(64) int8_t q_pd_i8[256] = {};
        std::vector<int8_t, AlignedAlloc<int8_t, 64>> q_pd_i8_heap;
        int8_t* q_pd_i8_ptr(int dm) noexcept { return (dm <= 256) ? q_pd_i8 : q_pd_i8_heap.data(); }
        int unvis_cnt = 0;
        bool use_ht = false;
        bool active = false;
        alignas(64) uint32_t unvis_ids[129];
        alignas(64) const uint8_t* unvis_ptrs[129];
        struct EmptyQaes {};
        [[no_unique_address]] std::conditional_t<USE_TERM_EPS, QaesState, EmptyQaes> qaes{};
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
                if (sl[s].visits >= max_expansions) return false;
                BeamPool& lp = ctxs[s].lp;
                if (!lp.has_next()) return false;
                const float dx = lp.dists_[lp.cur_];
                if constexpr (USE_TERM_EPS) {
                    if (pd_use_term) {
                        const float bos = (sl[s].pdsq8_scale > 0.0f) ? (sl[s].pdsq8_bias / sl[s].pdsq8_scale) : 0.0f;
                        if (pdsq8_term_stop(dx, lp, k_out, pd_term_eps, true, bos)) return false;
                    }
                }
                const uint32_t x = lp.pop();
                ++sl[s].visits;
                if (!direct_pool) ctxs[s].results.push_back({dx, x});
                if constexpr (USE_TERM_EPS) {
                    if (pd_use_qaes) {
                        if (qaes_check_stop_f32(dx, lp, k_out, 1, sl[s].qaes)) return false;
                    } else if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, sl[s].d_k_prev, sl[s].no_improve_cnt)) {
                        return false;
                    }
                } else {
                    if (check_no_improve(lp, k_out, NO_IMPROVE_LIMIT, sl[s].d_k_prev, sl[s].no_improve_cnt))
                        return false;
                }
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

                    if (pd_dmain > 256 && st.q_pd_i8_heap.size() < static_cast<size_t>(pd_dmain)) {
                        st.q_pd_i8_heap.assign(static_cast<size_t>(pd_dmain), int8_t(0));
                    }
                    int8_t* q_pd_p = st.q_pd_i8_ptr(pd_dmain);
                    if (!prepare_pdsq8_slot_query<USE_TERM_EPS>(q_ptr, Draw, pd_dmain, raw_pdsq8_lo_.data(),
                                                                raw_pdsq8_step_.data(), kPdQMax, q_pd_p, st.pdsq8_bias,
                                                                st.pdsq8_scale)) {
                        searchImplFlat(query, dim, params, ctx, false, out_ids + static_cast<size_t>(qi) * k_out,
                                       out_dists ? (out_dists + static_cast<size_t>(qi) * k_out) : nullptr, nullptr);
                        continue;
                    }
                    st.qi = qi;
                    st.q_ptr = q_ptr;
                    st.pf_pred = UINT32_MAX;
                    st.visits = 0;
                    st.no_improve_cnt = 0;
                    if constexpr (USE_TERM_EPS) {
                        if (pd_use_qaes) st.qaes.reset(params.adaptive_stop, NO_IMPROVE_LIMIT);
                    }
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
                        (pd_dmain <= 256) ? pdsq8_descend_upper<true>(hnsw_upper_, entry_points_, raw_pdsq8_codes_,
                                                                      upper_pdsq8_codes_, N, pd_dmain, q_pd_p,
                                                                      st.pdsq8_bias, st.pdsq8_scale)
                                          : pdsq8_descend_upper_dyn<true>(hnsw_upper_, entry_points_, raw_pdsq8_codes_,
                                                                          upper_pdsq8_codes_, N, pd_dmain, q_pd_p,
                                                                          st.pdsq8_bias, st.pdsq8_scale);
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
                                    pdsq8_score_unvis_dispatch<PD_DMAIN_T, true, 8>(
                                        pd_dmain, st.q_pd_i8_ptr(pd_dmain), st.pdsq8_bias, st.pdsq8_scale, st.unvis_ids,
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
                    pdsq8_score_unvis_dispatch<PD_DMAIN_T, true, 8>(pd_dmain, st.q_pd_i8_ptr(pd_dmain), st.pdsq8_bias,
                                                                    st.pdsq8_scale, st.unvis_ids, st.unvis_ptrs,
                                                                    st.unvis_cnt, ctxs[s].lp);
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
    const SearchParameters& params, SearchContext& ctx, const float*& q_ptr_out,
    const QuantizedMedoidRouter* medoid_router = nullptr, const uint8_t* coloc_base = nullptr, size_t coloc_size = 0) {
    const size_t N = graph_->size();
    const int pd_dmain = (PD_DMAIN_T > 0) ? PD_DMAIN_T : raw_pdsq8_dmain_;
    const int pd_cl = pd_dmain / 64;
    const uint8_t* const pd_base = raw_pdsq8_codes_.data();
    const float* const pd_lo = raw_pdsq8_lo_.data();
    const float* const pd_step = raw_pdsq8_step_.data();
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
    const int ef_req = (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128);
    const int lp_ef = std::max(k_out, ef_req);
    const bool ef_lt_k = (params.ef > 0 && params.ef < k_out);
    const int max_expansions = ef_lt_k ? params.ef : std::numeric_limits<int>::max();
    const int NO_IMPROVE_LIMIT = std::max(1, std::min(lp_ef, ef_req) * 2 / 3);
    const bool skip_rerank = (params.rerank_n < 0);
    const size_t vis_words = (N + 63) / 64;
    const size_t qpad_dim = static_cast<size_t>(Draw);

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr int kPdQMax = 127;
#else
    constexpr int kPdQMax = 63;
#endif

    const float* q_ptr = prepare_query_norm_pad(query, dim, Draw, qpad_dim, true, ctx);

    StackOrHeapBuf<int8_t, 2048, 64> q_pd_i8_buf(static_cast<size_t>(pd_dmain));
    int8_t* q_pd_i8 = q_pd_i8_buf.data();
    float pdsq8_bias = 0.0f, pdsq8_scale = 0.0f;
    if (!prepare_pdsq8_slot_query<USE_TERM_EPS>(q_ptr, Draw, pd_dmain, pd_lo, pd_step, kPdQMax, q_pd_i8, pdsq8_bias,
                                                pdsq8_scale)) {
        return false;
    }

    const size_t pd_refine_n = skip_rerank
                                   ? static_cast<size_t>(k_out)
                                   : ((params.rerank_n > 0) ? static_cast<size_t>(params.rerank_n)
                                                            : std::max<size_t>(20, static_cast<size_t>(k_out) * 2));
    const float pd_term_eps = params.term_eps;
    const bool pd_use_term = USE_TERM_EPS && (pd_term_eps >= 0.0f);
    const bool pd_use_qaes = USE_TERM_EPS && (params.adaptive_stop > 0.0f);
    const size_t avg_deg = N > 0 ? (graph_->edgeCount() / N) : 0;
    const bool coloc_pd = (coloc_base != nullptr) && (pd_dmain > 0) && (pd_dmain <= 128) && ((pd_dmain & 63) == 0) &&
                          (coloc_size == graph_->edgeCount() * static_cast<size_t>(pd_dmain)) &&
                          !graph_->hasTombstones() && !graph_->hasAnyOverflow();
    const bool ht_eligible = sq4u_ht_eligible(coloc_pd, vis_words, lp_ef, params.ef, avg_deg);
    const size_t ht_cap = sq4u_ht_cap_for_graph(coloc_pd, lp_ef, avg_deg);
    const int pool_cap = (!skip_rerank && params.rerank_n > lp_ef && params.rerank_n <= 1024) ? params.rerank_n : lp_ef;
    const bool direct_pool = skip_rerank || can_use_direct_pool(pd_refine_n, pool_cap);
    bool use_ht = ht_eligible;
    reset_visited_for_query(ctx, use_ht, ht_cap, vis_words, N);
    if (!direct_pool) {
        ctx.results.clear();
        if (ctx.results.capacity() < static_cast<size_t>(k_beam * 30))
            ctx.results.reserve(static_cast<size_t>(k_beam * 30));
    }
    ctx.ilp.reset(lp_ef, pool_cap);

    HnswUpper::DescendResult r{};
    r.id = HnswUpper::kNone;
    if (medoid_router && !medoid_router->empty()) [[unlikely]] {
        uint32_t seeds[8];
        const int want_seeds = (medoid_router->seedsPerCluster() > 1) ? 8 : 4;
        const int n_seeds = medoid_router->select(q_ptr, want_seeds, seeds);
        r.id = HnswUpper::kNone;
        r.evals = static_cast<uint64_t>(medoid_router->numMedoids());
        int32_t best_sc = std::numeric_limits<int32_t>::max();
        for (int si = 0; si < n_seeds; ++si) {
            const uint32_t sid = seeds[si];
            if (sid >= N) continue;
            const bool dup =
                use_ht ? ctx.vis_ht.check_and_mark(sid) : (mark_vis_dirty(sid, ctx.vis, ctx.vis_dirty), false);
            if (dup) continue;
            const int32_t sv =
                pdsq8_dot_1x_dyn(pd_base + static_cast<size_t>(sid) * static_cast<size_t>(pd_dmain), q_pd_i8, pd_dmain);
            const int32_t sd = -sv;
            ctx.ilp.insert(sid, sd);
            if (r.id == HnswUpper::kNone || sd < best_sc) {
                r.id = sid;
                best_sc = sd;
                r.dist = static_cast<float>(sd);
            }
        }
    }
    if (r.id == HnswUpper::kNone) {
        r = (pd_dmain <= 256)
                ? pdsq8_descend_upper<true>(hnsw_upper_, entry_points_, raw_pdsq8_codes_, upper_pdsq8_codes_, N,
                                            pd_dmain, q_pd_i8, pdsq8_bias, pdsq8_scale)
                : pdsq8_descend_upper_dyn<true>(hnsw_upper_, entry_points_, raw_pdsq8_codes_, upper_pdsq8_codes_, N,
                                                pd_dmain, q_pd_i8, pdsq8_bias, pdsq8_scale);
        if (r.id != HnswUpper::kNone) {
            if (use_ht) {
                ctx.vis_ht.check_and_mark(r.id);
            } else {
                mark_vis_dirty(r.id, ctx.vis, ctx.vis_dirty);
            }
            const int32_t sd = -pdsq8_dot_1x_dyn(pd_base + static_cast<size_t>(r.id) * static_cast<size_t>(pd_dmain),
                                                 q_pd_i8, pd_dmain);
            ctx.ilp.insert(r.id, sd);
        }
    }

    const float pd_bos =
        (USE_TERM_EPS && pd_term_eps >= 0.0f) ? ((pdsq8_scale > 0.0f) ? (pdsq8_bias / pdsq8_scale) : 0.0f) : 0.0f;
    const bool dram_pd = raw_pdsq8_codes_.size() > (32ULL << 20);
    constexpr int kMultiPop = 3;
    const int pd_pf_cl = std::min(16, std::max(1, pd_cl));
    const int pd_coloc_pf_cl = std::min(4, std::max(1, pd_cl));
    auto pf_pd_coloc = [&](uint32_t nid) __attribute__((always_inline)) {
        if (nid >= N) return;
        const uint8_t* u_blk = coloc_base + graph_->edgeOffset(nid) * static_cast<size_t>(pd_dmain);
        for (int cl = 0; cl < pd_coloc_pf_cl; ++cl) af_pf_l1(u_blk + 64 * cl);
    };
    auto pf_pd_recs = [&](uint32_t nid) __attribute__((always_inline)) {
        if (nid >= N) return;
        const SoAGraph::NeighborView v = graph_->getNeighbors(nid);
        const size_t pf_lim = std::min<size_t>(v.size(), static_cast<size_t>(std::max(4, 32 / pd_pf_cl)));
        for (size_t i = 0; i < pf_lim; ++i) {
            const uint32_t pid = v.data[i];
            if (pid < N) {
                const uint8_t* vp = pd_base + static_cast<size_t>(pid) * static_cast<size_t>(pd_dmain);
                for (int cl = 0; cl < pd_pf_cl; ++cl) af_pf_l1(vp + 64 * cl);
            }
        }
    };
    int32_t d_k_prev = std::numeric_limits<int32_t>::max();
    int no_improve_cnt = 0;
    struct EmptyQaes {};
    std::conditional_t<USE_TERM_EPS, QaesState, EmptyQaes> qaes{};
    if constexpr (USE_TERM_EPS) {
        if (pd_use_qaes) qaes.reset(params.adaptive_stop, NO_IMPROVE_LIMIT);
    }
    uint64_t visits = 0;
    alignas(64) uint32_t unvis_ids[256];
    alignas(64) const uint8_t* unvis_ptrs[256];
    while (ctx.ilp.has_next() && visits < static_cast<uint64_t>(max_expansions)) {
        const int32_t dx = ctx.ilp.dists_[ctx.ilp.cur_];
        if constexpr (USE_TERM_EPS) {
            if (pd_use_term && pdsq8_term_stop_i32(dx, ctx.ilp, k_out, pd_term_eps, pd_bos)) break;
        }
        const int mp_k = select_multipop_k(ef_req, kMultiPop);
        if (dram_pd && mp_k > 1 && ctx.ilp.size_ >= 4) {
            uint32_t x_mp[kMultiPop];
            int32_t dx_mp[kMultiPop];
            int m = 0;
            const int m_lim = static_cast<int>(
                std::min<uint64_t>(static_cast<uint64_t>(mp_k), static_cast<uint64_t>(max_expansions) - visits));
            while (m < m_lim && ctx.ilp.has_next()) {
                const int32_t cdx = ctx.ilp.dists_[ctx.ilp.cur_];
                if constexpr (USE_TERM_EPS) {
                    if (pd_use_term && pdsq8_term_stop_i32(cdx, ctx.ilp, k_out, pd_term_eps, pd_bos)) break;
                }
                dx_mp[m] = cdx;
                x_mp[m] = ctx.ilp.pop();
                ++m;
            }
            if (m == 0) break;
            if (ctx.ilp.cur_ < ctx.ilp.size_)
                graph_->prefetchNeighborsFull(IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]));
            for (int b = 0; b < m; ++b) {
                if (!direct_pool) ctx.results.push_back({static_cast<float>(dx_mp[b]), x_mp[b]});
                graph_->prefetchNeighborsFull(x_mp[b]);
            }
            visits += static_cast<uint64_t>(m);
            if constexpr (USE_TERM_EPS) {
                if (pd_use_qaes) {
                    if (qaes_check_stop_i32(dx_mp[m - 1], ctx.ilp, k_out, m, qaes)) break;
                } else if (k_out > 0 && ctx.ilp.size_ >= k_out) {
                    const int32_t d_k_cur = ctx.ilp.dists_[k_out - 1];
                    if (d_k_cur < d_k_prev) {
                        d_k_prev = d_k_cur;
                        no_improve_cnt = 0;
                    } else if ((no_improve_cnt += m) >= NO_IMPROVE_LIMIT) {
                        break;
                    }
                }
            } else if (k_out > 0 && ctx.ilp.size_ >= k_out) {
                const int32_t d_k_cur = ctx.ilp.dists_[k_out - 1];
                if (d_k_cur < d_k_prev) {
                    d_k_prev = d_k_cur;
                    no_improve_cnt = 0;
                } else if ((no_improve_cnt += m) >= NO_IMPROVE_LIMIT) {
                    break;
                }
            }
            if (coloc_pd) {
                for (int b = 0; b < m; ++b) {
                    const SoAGraph::NeighborView pd_nbrs = graph_->getNeighbors(x_mp[b]);
                    const size_t pd_cnt = pd_nbrs.size();
                    if (pd_cnt == 0) continue;
                    if (use_ht && !ctx.vis_ht.can_fit(pd_cnt)) [[unlikely]] {
                        ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                        use_ht = false;
                    }
                    const uint8_t* u_blk = coloc_base + graph_->edgeOffset(x_mp[b]) * static_cast<size_t>(pd_dmain);
                    pdsq8_score_coloc_sbv_ilp<PD_DMAIN_T, true>(pd_dmain, q_pd_i8, pd_nbrs.data, u_blk, pd_cnt, N,
                                                                ctx.ilp, use_ht, ctx.vis_ht, ctx.vis, ctx.vis_dirty);
                }
            } else {
                int mp_cnt = 0;
                for (int b = 0; b < m; ++b) {
                    const SoAGraph::NeighborView pd_nbrs = graph_->getNeighbors(x_mp[b]);
                    const uint32_t* pd_ids = pd_nbrs.data;
                    const size_t pd_cnt = pd_nbrs.size();
                    if (pd_cnt == 0) continue;
                    if (use_ht && !ctx.vis_ht.can_fit(pd_cnt)) [[unlikely]] {
                        ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                        use_ht = false;
                    }
                    for (size_t ni = 0; ni < pd_cnt;) {
                        if (mp_cnt == 256) {
                            pdsq8_score_unvis_ilp_dispatch<PD_DMAIN_T, 8>(pd_dmain, q_pd_i8, unvis_ids, unvis_ptrs, 256,
                                                                          ctx.ilp);
                            mp_cnt = 0;
                        }
                        const size_t avail = static_cast<size_t>(256 - mp_cnt);
                        const size_t cend = std::min(pd_cnt, ni + avail);
                        if (!use_ht) {
                            uint64_t* __restrict vis_p = ctx.vis.data();
                            uint64_t* __restrict dirty_p = ctx.vis_dirty.data();
                            const bool pf_vis = (ctx.vis.size() > 16384);
                            for (size_t idx = ni; idx < cend; ++idx) {
                                if (pf_vis && idx + 8 < cend) {
                                    const uint32_t pid = pd_ids[idx + 8];
                                    if (pid < N) __builtin_prefetch(vis_p + (pid >> 6), 1, 1);
                                }
                                const uint32_t u = pd_ids[idx];
                                if (u >= N) [[unlikely]]
                                    continue;
                                const uint64_t w = u >> 6;
                                const uint64_t bit = 1ULL << (u & 63);
                                const uint64_t prev = vis_p[w];
                                if ((prev & bit) == 0) {
                                    vis_p[w] = prev | bit;
                                    dirty_p[u >> 15] |= 1ULL << ((u >> 9) & 63);
                                    const uint8_t* vp =
                                        pd_base + static_cast<size_t>(u) * static_cast<size_t>(pd_dmain);
                                    if (mp_cnt < 16) {
                                        for (int cl = 0; cl < pd_pf_cl; ++cl) af_pf_l1(vp + 64 * cl);
                                    }
                                    unvis_ids[mp_cnt] = u;
                                    unvis_ptrs[mp_cnt] = vp;
                                    ++mp_cnt;
                                }
                            }
                        } else {
                            const bool ht_epoch = ctx.vis_ht.epoch_mode_;
                            for (size_t idx = ni; idx < cend; ++idx) {
                                const uint32_t u = pd_ids[idx];
                                if (u >= N) [[unlikely]]
                                    continue;
                                if (ht_epoch ? ctx.vis_ht.check_and_mark_epoch(u) : ctx.vis_ht.check_and_mark_large(u))
                                    continue;
                                const uint8_t* vp = pd_base + static_cast<size_t>(u) * static_cast<size_t>(pd_dmain);
                                if (mp_cnt < 16) {
                                    for (int cl = 0; cl < pd_pf_cl; ++cl) af_pf_l1(vp + 64 * cl);
                                }
                                unvis_ids[mp_cnt] = u;
                                unvis_ptrs[mp_cnt] = vp;
                                ++mp_cnt;
                            }
                        }
                        ni = cend;
                    }
                }
                if (mp_cnt > 0) {
                    pdsq8_score_unvis_ilp_dispatch<PD_DMAIN_T, 8>(pd_dmain, q_pd_i8, unvis_ids, unvis_ptrs, mp_cnt,
                                                                  ctx.ilp);
                }
            }
            if (params.pf2hop && ctx.ilp.cur_ < ctx.ilp.size_) {
                const uint32_t nf = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]);
                graph_->prefetchNeighborsFull(nf);
                if (coloc_pd)
                    pf_pd_coloc(nf);
                else
                    pf_pd_recs(nf);
                const int64_t nxt2 = ctx.ilp.next_unchecked_after(ctx.ilp.cur_ + 1);
                if (nxt2 >= 0) {
                    const uint32_t n2 = static_cast<uint32_t>(nxt2);
                    graph_->prefetchNeighborsFull(n2);
                    if (coloc_pd)
                        pf_pd_coloc(n2);
                    else
                        pf_pd_recs(n2);
                }
            }
            continue;
        }
        const uint32_t x = ctx.ilp.pop();
        uint32_t pf2_pred = UINT32_MAX;
        if (ctx.ilp.cur_ < ctx.ilp.size_) {
            const uint32_t nxt = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]);
            pf2_pred = nxt;
            graph_->prefetchNeighborsFull(nxt);
        }
        ++visits;
        if (!direct_pool) ctx.results.push_back({static_cast<float>(dx), x});
        if constexpr (USE_TERM_EPS) {
            if (pd_use_qaes) {
                if (qaes_check_stop_i32(dx, ctx.ilp, k_out, 1, qaes)) break;
            } else if (check_no_improve_i32(ctx.ilp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) {
                break;
            }
        } else {
            if (check_no_improve_i32(ctx.ilp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) break;
        }

        const SoAGraph::NeighborView pd_nbrs = graph_->getNeighbors(x);
        const uint32_t* pd_ids = pd_nbrs.data;
        const size_t pd_cnt = pd_nbrs.size();
        if (pd_cnt == 0) continue;
        if (use_ht && !ctx.vis_ht.can_fit(pd_cnt)) [[unlikely]] {
            ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
            use_ht = false;
        }

        if (coloc_pd) {
            const uint8_t* u_blk = coloc_base + graph_->edgeOffset(x) * static_cast<size_t>(pd_dmain);
            pdsq8_score_coloc_sbv_ilp<PD_DMAIN_T, true>(pd_dmain, q_pd_i8, pd_ids, u_blk, pd_cnt, N, ctx.ilp, use_ht,
                                                        ctx.vis_ht, ctx.vis, ctx.vis_dirty);
        } else {
            for (size_t chunk_start = 0; chunk_start < pd_cnt; chunk_start += 128) {
                const size_t chunk_end = std::min(pd_cnt, chunk_start + 128);
                const int unvis_cnt =
                    use_ht ? pdsq8_collect_unvis<true, PD_DMAIN_T>(pd_ids, chunk_start, chunk_end, N, pd_base, pd_dmain,
                                                                   pd_cl, ctx.vis_ht, ctx.vis, ctx.vis_dirty, unvis_ids,
                                                                   unvis_ptrs)
                           : pdsq8_collect_unvis<false, PD_DMAIN_T>(pd_ids, chunk_start, chunk_end, N, pd_base,
                                                                    pd_dmain, pd_cl, ctx.vis_ht, ctx.vis, ctx.vis_dirty,
                                                                    unvis_ids, unvis_ptrs);
                pdsq8_score_unvis_ilp_dispatch<PD_DMAIN_T, 8>(pd_dmain, q_pd_i8, unvis_ids, unvis_ptrs, unvis_cnt,
                                                              ctx.ilp);
            }
        }

        if (ctx.ilp.cur_ < ctx.ilp.size_) {
            const uint32_t new_front = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]);
            if (new_front != pf2_pred) {
                graph_->prefetchNeighborsFull(new_front);
            }
            if ((dram_pd || coloc_pd) && params.pf2hop) {
                if (coloc_pd)
                    pf_pd_coloc(new_front);
                else
                    pf_pd_recs(new_front);
                const int64_t nxt2 = ctx.ilp.next_unchecked_after(ctx.ilp.cur_ + 1);
                if (nxt2 >= 0) {
                    const uint32_t n2 = static_cast<uint32_t>(nxt2);
                    graph_->prefetchNeighborsFull(n2);
                    if (coloc_pd)
                        pf_pd_coloc(n2);
                    else
                        pf_pd_recs(n2);
                }
            }
        }
    }

    ctx.stats.hnsw_seed_id = r.id;
    ctx.stats.hnsw_seed_dist = r.dist;
    ctx.stats.hnsw_seed_evals = r.evals;
    ctx.stats.visits = visits;
    ctx.stats.pool = direct_pool ? std::min<uint64_t>(ctx.ilp.size_, pd_refine_n) : ctx.results.size();
    q_ptr_out = q_ptr;
    return true;
}

bool ArcFlareIndex::runPdsq8DirectOne(const float* query, int dim, const SearchParameters& params, SearchContext& ctx,
                                      uint32_t* flat_ids, float* flat_dists) const {
    ensurePdsq8NbrBlocks();
    const uint8_t* const coloc_base = pdsq8_nbr_blocks_.empty() ? nullptr : pdsq8_nbr_blocks_.data();
    const size_t coloc_size = pdsq8_nbr_blocks_.size();
    const float* q_ptr = nullptr;
    bool ok = false;
    auto call_pd = [&]<int PD_DMAIN_T>() {
        if (params.term_eps >= 0.0f || params.adaptive_stop > 0.0f) [[unlikely]] {
            return runPdsq8DirectOneImpl<PD_DMAIN_T, true>(graph_.get(), hnsw_upper_, entry_points_, raw_pdsq8_codes_,
                                                           upper_pdsq8_codes_, raw_pdsq8_lo_, raw_pdsq8_step_,
                                                           raw_pdsq8_dmain_, prop_.dimension, query, dim, params, ctx,
                                                           q_ptr, &medoid_router_, coloc_base, coloc_size);
        }
        return runPdsq8DirectOneImpl<PD_DMAIN_T, false>(graph_.get(), hnsw_upper_, entry_points_, raw_pdsq8_codes_,
                                                        upper_pdsq8_codes_, raw_pdsq8_lo_, raw_pdsq8_step_,
                                                        raw_pdsq8_dmain_, prop_.dimension, query, dim, params, ctx,
                                                        q_ptr, &medoid_router_, coloc_base, coloc_size);
    };
    if (raw_pdsq8_dmain_ == 64)
        ok = call_pd.template operator()<64>();
    else if (raw_pdsq8_dmain_ == 128)
        ok = call_pd.template operator()<128>();
    else if (raw_pdsq8_dmain_ == 192)
        ok = call_pd.template operator()<192>();
    else if (raw_pdsq8_dmain_ == 256)
        ok = call_pd.template operator()<256>();
    else if (raw_pdsq8_dmain_ == 384)
        ok = call_pd.template operator()<384>();
    else if (raw_pdsq8_dmain_ == 512)
        ok = call_pd.template operator()<512>();
    else if (raw_pdsq8_dmain_ == 768)
        ok = call_pd.template operator()<768>();
    else if (raw_pdsq8_dmain_ == 1024)
        ok = call_pd.template operator()<1024>();
    else if (raw_pdsq8_dmain_ == 2048)
        ok = call_pd.template operator()<2048>();
    else if (raw_pdsq8_dmain_ == 5120)
        ok = call_pd.template operator()<5120>();
    else
        ok = call_pd.template operator()<0>();
    if (!ok) return false;
    finalizeInterleavedSlot(q_ptr, prop_.dimension, params, ctx, true, false, 0, 0, flat_ids, flat_dists, -1, nullptr,
                            /*use_ilp=*/true);
    return true;
}

void ArcFlareIndex::runBatchPdsq8Direct(const float* queries, int nq, int dim, const SearchParameters& params, int nt,
                                        uint32_t* out_ids, float* out_dists) const {
#ifndef _OPENMP
    (void)nt;
#endif
    ensurePdsq8NbrBlocks();
    const uint8_t* const coloc_base = pdsq8_nbr_blocks_.empty() ? nullptr : pdsq8_nbr_blocks_.data();
    const size_t coloc_size = pdsq8_nbr_blocks_.size();
    const int Draw = prop_.dimension;
    const int D = (d_eff_ > 0) ? d_eff_ : Draw;
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
    const size_t qpad_dim = static_cast<size_t>(D);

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
                        (params.term_eps >= 0.0f || params.adaptive_stop > 0.0f)
                            ? runPdsq8DirectOneImpl<PD_DMAIN_T, true>(
                                  graph_.get(), hnsw_upper_, entry_points_, raw_pdsq8_codes_, upper_pdsq8_codes_,
                                  raw_pdsq8_lo_, raw_pdsq8_step_, raw_pdsq8_dmain_, prop_.dimension, query, dim, params,
                                  ctx, q_ptr, &medoid_router_, coloc_base, coloc_size)
                            : runPdsq8DirectOneImpl<PD_DMAIN_T, false>(
                                  graph_.get(), hnsw_upper_, entry_points_, raw_pdsq8_codes_, upper_pdsq8_codes_,
                                  raw_pdsq8_lo_, raw_pdsq8_step_, raw_pdsq8_dmain_, prop_.dimension, query, dim, params,
                                  ctx, q_ptr, &medoid_router_, coloc_base, coloc_size);
                    if (ok) {
                        finalizeInterleavedSlot(q_ptr, prop_.dimension, params, ctx, true, false, 0, 0, ids_dst,
                                                dists_dst, -1, nullptr, /*use_ilp=*/true);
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
        } else if (raw_pdsq8_dmain_ == 192) {
            run_pd_tiles(std::integral_constant<int, 192>{});
        } else if (raw_pdsq8_dmain_ == 256) {
            run_pd_tiles(std::integral_constant<int, 256>{});
        } else if (raw_pdsq8_dmain_ == 384) {
            run_pd_tiles(std::integral_constant<int, 384>{});
        } else if (raw_pdsq8_dmain_ == 512) {
            run_pd_tiles(std::integral_constant<int, 512>{});
        } else if (raw_pdsq8_dmain_ == 768) {
            run_pd_tiles(std::integral_constant<int, 768>{});
        } else if (raw_pdsq8_dmain_ == 1024) {
            run_pd_tiles(std::integral_constant<int, 1024>{});
        } else if (raw_pdsq8_dmain_ == 2048) {
            run_pd_tiles(std::integral_constant<int, 2048>{});
        } else if (raw_pdsq8_dmain_ == 5120) {
            run_pd_tiles(std::integral_constant<int, 5120>{});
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

template <int STRIDE> __attribute__((always_inline)) inline void pf_sq4u_rec_t01(const uint8_t* vp) {
    constexpr int kRecCl = (STRIDE + 63) / 64;
    if constexpr (kRecCl <= 4) {
        for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
    } else {
        for (int c = 0; c < 4; ++c) af_pf_l1(vp + 64 * c);
        for (int c = 4; c < kRecCl; ++c) __builtin_prefetch(vp + 64 * c, 0, 2);
    }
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
    const int ef_req = (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128);
    int lp_ef = std::max(k_out, ef_req);
    const bool ef_lt_k = (params.ef > 0 && params.ef < k_out);
    const int max_expansions = ef_lt_k ? params.ef : std::numeric_limits<int>::max();
    const bool skip_rerank = (params.rerank_n < 0);
    const size_t auto_sq4u_rr =
        skip_rerank ? static_cast<size_t>(k_out)
                    : ((params.rerank_n > 0) ? static_cast<size_t>(params.rerank_n)
                                             : std::min<size_t>(static_cast<size_t>(lp_ef),
                                                                std::max<size_t>(48, static_cast<size_t>(k_out) * 4)));
    const int pool_cap = (!skip_rerank && params.rerank_n > lp_ef && params.rerank_n <= 1024) ? params.rerank_n : lp_ef;
    const bool direct_pool =
        skip_rerank || (params.rerank_factor >= 0 && auto_sq4u_rr <= static_cast<size_t>(pool_cap) &&
                        !graph_->hasTombstones() && hasRawStore());

    ctx.stats = {};
    ctx.final_results.clear();
    if (!direct_pool) {
        ctx.results.clear();
        ctx.results.reserve(static_cast<size_t>(k_beam * 30));
    }
    ctx.ilp.reset(lp_ef, pool_cap);

    const int Draw = prop_.dimension;
    const int D = (d_eff_ > 0) ? d_eff_ : Draw;
    const size_t qpad_dim = static_cast<size_t>(D);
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
    const size_t avg_deg = N > 0 ? (graph_->edgeCount() / N) : 0;
    bool use_vis_ht = sq4u_ht_eligible(COLOC, vis_words, lp_ef, params.ef, avg_deg);
    const size_t vis_ht_cap = sq4u_ht_cap_for_graph(COLOC, lp_ef, avg_deg);
    reset_visited_for_query(ctx, use_vis_ht, vis_ht_cap, vis_words, N);

    const uint8_t* const sq4u_base = sq4u_rec_.data();
    const uint8_t* const coloc_base = sq4u_nbr_blocks_.data();
    HnswUpper::DescendResultI32 ri{HnswUpper::kNone, std::numeric_limits<int32_t>::max(), 0};
    if (!medoid_router_.empty()) [[unlikely]] {
        uint32_t seeds[8];
        const int want_seeds = (medoid_router_.seedsPerCluster() > 1) ? 8 : 4;
        const int n_seeds = medoid_router_.select(q_ptr, want_seeds, seeds);
        ri.evals = static_cast<uint64_t>(medoid_router_.numMedoids());
        for (int si = 0; si < n_seeds; ++si) {
            const uint32_t sid = seeds[si];
            if (sid >= N) continue;
            bool dup = false;
            if (use_vis_ht) {
                if (!ctx.vis_ht.can_fit(1)) [[unlikely]] {
                    ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                    use_vis_ht = false;
                    mark_vis_dirty(sid, ctx.vis, ctx.vis_dirty);
                } else {
                    dup = ctx.vis_ht.check_and_mark(sid);
                }
            } else {
                mark_vis_dirty(sid, ctx.vis, ctx.vis_dirty);
            }
            if (dup) continue;
            const int32_t sc = sq4u::S_kernel(sq4u_base + static_cast<size_t>(sid) * static_cast<size_t>(STRIDE),
                                              ctx.q_sq4u.data(), STRIDE);
            ctx.ilp.insert(sid, sc);
            if (ri.id == HnswUpper::kNone || sc < ri.score) {
                ri.id = sid;
                ri.score = sc;
            }
        }
    }
    if (ri.id == HnswUpper::kNone) {
        ri = sq4u_descend_dense_i32<STRIDE>(hnsw_upper_, upper_sq4u_codes_.data(), ec);
        if (ri.id == HnswUpper::kNone) return false;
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
    }
    ctx.stats.hnsw_seed_id = ri.id;
    ctx.stats.hnsw_seed_dist = ec.i32_to_dist1(ri.score);
    ctx.stats.hnsw_seed_evals = ri.evals;

    constexpr int rec_cl = (STRIDE + 63) / 64;
    const int NO_IMPROVE_LIMIT = std::max(1, std::min(lp_ef, ef_req) * 2 / 3);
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
            if constexpr (STRIDE > 256) {
                const size_t pf_lim = std::min<size_t>(v.size(), static_cast<size_t>(std::max(2, 32 / rec_cl)));
                for (size_t i = 0; i < pf_lim; ++i) {
                    const uint32_t pid = v.data[i];
                    if (pid < N) {
                        const uint8_t* vp = sq4u_base + static_cast<size_t>(pid) * static_cast<size_t>(STRIDE);
                        for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(vp + 64 * c, 0, 2);
                    }
                }
            } else {
                const size_t pf_lim = std::min<size_t>(v.size(), static_cast<size_t>(std::max(8, 32 / rec_cl)));
                for (size_t i = 0; i < pf_lim; ++i) {
                    const uint32_t pid = v.data[i];
                    if (pid < N) {
                        const uint8_t* vp = sq4u_base + static_cast<size_t>(pid) * static_cast<size_t>(STRIDE);
                        for (int c = 0; c < rec_cl; ++c) af_pf_l1(vp + 64 * c);
                    }
                }
            }
        }
    };

    uint64_t n_visits = 0, n_pf2hop = 0, n_sq4u_beam = 0;
    int32_t d_k_prev = std::numeric_limits<int32_t>::max();
    int no_improve_cnt = 0;
    const float sq_term_eps = params.term_eps;
    const bool sq_use_term = USE_TERM_EPS && (sq_term_eps >= 0.0f);
    const bool sq_use_qaes = USE_TERM_EPS && (params.adaptive_stop > 0.0f);
    struct EmptyQaes {};
    std::conditional_t<USE_TERM_EPS, QaesState, EmptyQaes> qaes{};
    if constexpr (USE_TERM_EPS) {
        if (sq_use_qaes) qaes.reset(params.adaptive_stop, NO_IMPROVE_LIMIT);
    }
    const float term_qq2_bias = sq_use_term ? ((sq_term_eps * 0.25f) * static_cast<float>(q_sq4u_qq2)) : 0.0f;
    const float term_coeff = sq_use_term ? (1.0f + sq_term_eps) : 1.0f;
    int32_t term_cached_dk = std::numeric_limits<int32_t>::max();
    int32_t term_cached_stop = std::numeric_limits<int32_t>::max();

    while (ctx.ilp.has_next() && n_visits < static_cast<uint64_t>(max_expansions)) {
        const int32_t dx = ctx.ilp.dists_[ctx.ilp.cur_];
        int32_t ext_s_thr = std::numeric_limits<int32_t>::max();
        if constexpr (USE_TERM_EPS) {
            if (sq_use_term && ctx.ilp.size_ >= k_out) {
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
            const int mp_eff_ef = ef_lt_k ? ef_req : ((k_out >= 64) ? std::max(ef_req, k_out / 2) : ef_req);
            const int mp_k = (STRIDE > 128) ? select_multipop_k(mp_eff_ef, kMultiPop) : kMultiPop;
            if (dram_noncoloc && mp_k > 1 && ctx.ilp.size_ >= 4) {
                uint32_t x_mp[kMultiPop];
                int32_t dx_mp[kMultiPop];
                int m = 0;
                const int m_lim = static_cast<int>(
                    std::min<uint64_t>(static_cast<uint64_t>(mp_k), static_cast<uint64_t>(max_expansions) - n_visits));
                while (m < m_lim && ctx.ilp.has_next()) {
                    const int32_t cdx = ctx.ilp.dists_[ctx.ilp.cur_];
                    if constexpr (USE_TERM_EPS) {
                        if (sq_use_term && cdx > term_cached_stop) break;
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
                if constexpr (USE_TERM_EPS) {
                    if (sq_use_qaes) {
                        if (qaes_check_stop_i32(dx_mp[m - 1], ctx.ilp, k_out, m, qaes)) break;
                    } else if (k_out > 0 && ctx.ilp.size_ >= k_out) {
                        const int32_t d_k_cur = ctx.ilp.dists_[k_out - 1];
                        if (d_k_cur < d_k_prev) {
                            d_k_prev = d_k_cur;
                            no_improve_cnt = 0;
                        } else if ((no_improve_cnt += m) >= NO_IMPROVE_LIMIT) {
                            break;
                        }
                    }
                } else if (k_out > 0 && ctx.ilp.size_ >= k_out) {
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
                constexpr int kPfCapEff = (STRIDE > 256) ? std::max(4, 4096 / STRIDE) : 16;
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
                        sq4u_score_unvis_lp<STRIDE, kPfCapEff, true, IntBeamPool, USE_TERM_EPS>(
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
                                if (mp_cnt < kPfCapEff) {
                                    pf_sq4u_rec_t01<STRIDE>(vp);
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
                            if (mp_cnt < kPfCapEff) {
                                pf_sq4u_rec_t01<STRIDE>(vp);
                            }
                            mp_ids[mp_cnt] = u;
                            mp_ptrs[mp_cnt] = vp;
                            ++mp_cnt;
                        }
                    }
                }
                if (mp_cnt > 0) {
                    n_sq4u_beam += static_cast<uint64_t>(mp_cnt);
                    sq4u_score_unvis_lp<STRIDE, kPfCapEff, true, IntBeamPool, USE_TERM_EPS>(ec, mp_ids, mp_ptrs, mp_cnt,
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
        if constexpr (USE_TERM_EPS) {
            if (sq_use_qaes) {
                if (qaes_check_stop_i32(dx, ctx.ilp, k_out, 1, qaes)) break;
            } else if (check_no_improve_i32(ctx.ilp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) {
                break;
            }
        } else {
            if (check_no_improve_i32(ctx.ilp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) break;
        }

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
                constexpr int kPfCapEff = (STRIDE > 256) ? std::max(4, 4096 / STRIDE) : 16;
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
                                    if (unvis_cnt < kPfCapEff) {
                                        pf_sq4u_rec_t01<STRIDE>(vp);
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
                            const int pf_n = std::min(unvis_cnt, kPfCapEff);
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
                            if (unvis_cnt < kPfCapEff) {
                                pf_sq4u_rec_t01<STRIDE>(vp);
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
                    sq4u_score_unvis_lp<STRIDE, kPfCapEff, true, IntBeamPool, USE_TERM_EPS>(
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

template <int G, bool USE_TERM_EPS>
void ArcFlareIndex::runBatchSq4uInterleavedDyn(const float* queries, int nq, int dim, const SearchParameters& params,
                                               int nt, uint32_t* out_ids, float* out_dists,
                                               bool can_preproj_sq4u) const {
#ifndef _OPENMP
    (void)nt;
#endif
    const size_t N = graph_->size();
    const int Draw = prop_.dimension;
    const int D = (d_eff_ > 0) ? d_eff_ : Draw;
    const int st = sq4u_stride_;
    const int k_out = params.k;
    const int rerank_factor = params.rerank_factor;
    const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
    const int ef_req = (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128);
    const int lp_ef = std::max(k_out, ef_req);
    const bool ef_lt_k = (params.ef > 0 && params.ef < k_out);
    const int max_expansions = ef_lt_k ? params.ef : std::numeric_limits<int>::max();
    const int NO_IMPROVE_LIMIT = std::max(1, std::min(lp_ef, ef_req) * 2 / 3);
    const float term_eps = params.term_eps;
    const bool use_term = USE_TERM_EPS && (term_eps >= 0.0f);
    const bool use_qaes = USE_TERM_EPS && (params.adaptive_stop > 0.0f);
    const bool skip_rerank = (params.rerank_n < 0);
    const bool raw_u8_ready = !is_angular_ && hasRawStore() && has_raw_u8_ && raw_u8_dpad_ >= Draw &&
                              raw_u8_nsq_.size() >= N && raw_s8_.size() >= N * static_cast<size_t>(raw_u8_dpad_);
    const bool sq4u_proj_active =
        has_sq4u_proj_ && sq4u_dim_ > 0 && sq4u_proj_mat_.size() == static_cast<size_t>(sq4u_dim_) * Draw;
    const int udim = sq4u_proj_active ? sq4u_dim_ : D;
    const uint8_t* const sq4u_base = sq4u_rec_.data();
    const bool has_dyn = graph_->hasTombstones() || graph_->hasAnyOverflow();
    const int rec_cl = std::min(16, (st + 63) / 64);
    const int eff_pfah = std::min(16, std::max(4, 32 / rec_cl));
    const size_t vis_words = (N + 63) / 64;
    const size_t qpad_dim = static_cast<size_t>(D);
    const int sq4u_cl = std::min(4, (st + 63) / 64);
    const size_t up_sq4u_bytes =
        hnsw_upper_.hasDense() ? hnsw_upper_.dense().uid_to_gid.size() * static_cast<size_t>(st) : 0;

    constexpr int kTile = 32;
    const int n_tiles = (nq + kTile - 1) / kTile;
    const size_t avg_deg = N > 0 ? (graph_->edgeCount() / N) : 0;
    const bool ht_eligible = sq4u_ht_eligible(false, vis_words, lp_ef, params.ef, avg_deg);
    const size_t ht_cap = sq4u_ht_cap_for_graph(false, lp_ef, avg_deg);
    const size_t auto_sq4u_rr =
        skip_rerank ? static_cast<size_t>(k_out)
                    : ((params.rerank_n > 0) ? static_cast<size_t>(params.rerank_n)
                                             : std::min<size_t>(static_cast<size_t>(lp_ef),
                                                                std::max<size_t>(48, static_cast<size_t>(k_out) * 4)));
    const int pool_cap = (!skip_rerank && params.rerank_n > lp_ef && params.rerank_n <= 1024) ? params.rerank_n : lp_ef;
    const bool direct_pool = skip_rerank || (params.rerank_factor >= 0 && can_use_direct_pool(auto_sq4u_rr, pool_cap) &&
                                             !graph_->hasTombstones() && hasRawStore());
    const float term_coeff = use_term ? (1.0f + term_eps) : 1.0f;
    const int req_n = std::max(k_out, static_cast<int>(auto_sq4u_rr));
    const float sq4u_h2 = (sq4u_step_ * 0.5f) * (sq4u_step_ * 0.5f);

    struct Slot {
        int qi = 0;
        const float* q_ptr = nullptr;
        uint32_t cur_x = 0;
        uint32_t pf_pred = UINT32_MAX;
        int visits = 0;
        int no_improve_cnt = 0;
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
        const uint8_t* q_u8_ptr = nullptr;
        bool use_ht = false;
        bool active = false;
        Sq4uEvalCtxDyn ec{};
        alignas(64) uint32_t unvis_ids[129]{};
        alignas(64) const uint8_t* unvis_ptrs[129]{};
        struct EmptyQaes {};
        [[no_unique_address]] std::conditional_t<USE_TERM_EPS, QaesState, EmptyQaes> qaes{};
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
            return !has_dyn || !graph_->isTombstone(id);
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
                                        sl[s].q_u8_dpad_eff, sl[s].q_u8_ptr, true);
            };

            auto advance_slot = [&](int s) __attribute__((always_inline)) -> bool {
                if (sl[s].visits >= max_expansions) return false;
                IntBeamPool& lp = ctxs[s].ilp;
                if (!lp.has_next()) return false;
                const int32_t dx = lp.dists_[lp.cur_];
                if constexpr (USE_TERM_EPS) {
                    sl[s].ext_s_thr = std::numeric_limits<int32_t>::max();
                    if (use_term && lp.size_ >= k_out) {
                        const int32_t cur_dk = lp.dists_[k_out - 1];
                        if (cur_dk != sl[s].term_cached_dk) [[unlikely]] {
                            sl[s].term_cached_dk = cur_dk;
                            const float rhs = sl[s].term_qq2_bias + term_coeff * static_cast<float>(cur_dk);
                            sl[s].term_cached_stop = (rhs >= 2147483640.0f)    ? std::numeric_limits<int32_t>::max()
                                                     : (rhs <= -2147483640.0f) ? std::numeric_limits<int32_t>::min()
                                                                               : static_cast<int32_t>(std::floor(rhs));
                        }
                        if (dx > sl[s].term_cached_stop) return false;
                        if (direct_pool && sl[s].term_cached_stop < std::numeric_limits<int32_t>::max() &&
                            lp.size_ >= req_n && lp.dists_[req_n - 1] <= sl[s].term_cached_stop) {
                            sl[s].ext_s_thr = sl[s].term_cached_stop + 1;
                        }
                    }
                }
                const uint32_t x = lp.pop();
                ++sl[s].visits;
                if (!direct_pool) ctxs[s].results.push_back({static_cast<float>(dx), x});
                if constexpr (USE_TERM_EPS) {
                    if (use_qaes) {
                        if (qaes_check_stop_i32(dx, lp, k_out, 1, sl[s].qaes)) return false;
                    } else if (check_no_improve_i32(lp, k_out, NO_IMPROVE_LIMIT, sl[s].d_k_prev_i32,
                                                    sl[s].no_improve_cnt)) {
                        return false;
                    }
                } else {
                    if (check_no_improve_i32(lp, k_out, NO_IMPROVE_LIMIT, sl[s].d_k_prev_i32, sl[s].no_improve_cnt))
                        return false;
                }
                sl[s].cur_x = x;
                if (x != sl[s].pf_pred) graph_->prefetchNeighborsFull(x);
                if (lp.cur_ < lp.size_) {
                    const uint32_t nxt = IntBeamPool::rawid(lp.ids_[lp.cur_]);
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
                    Slot& slot = sl[s];
                    const float* query = queries + static_cast<size_t>(qi) * dim;
                    const float* q_ptr = prepare_query_norm_pad(query, dim, D, qpad_dim, is_angular_, ctx);

                    slot.qi = qi;
                    slot.q_ptr = q_ptr;
                    slot.pf_pred = UINT32_MAX;
                    slot.visits = 0;
                    slot.no_improve_cnt = 0;
                    if constexpr (USE_TERM_EPS) {
                        if (use_qaes) slot.qaes.reset(params.adaptive_stop, NO_IMPROVE_LIMIT);
                    }
                    slot.d_k_prev_i32 = std::numeric_limits<int32_t>::max();
                    slot.q_sq4u_qq2 = 0;
                    slot.q_u8_ok = false;
                    slot.q_u8_nsq = 0;
                    slot.q_u8_sum128 = 0;
                    slot.q_u8_dpad_eff = raw_u8_dpad_;
                    slot.q_u8_ptr = nullptr;
                    slot.unvis_cnt = 0;
                    slot.use_ht = ht_eligible;

                    if (raw_u8_ready) {
                        if (prequant_u8 && tile.qu8_ok[bi] != 0) {
                            slot.q_u8_ptr = tile.qu8.data() + static_cast<size_t>(bi) * raw_u8_dpad_;
                            slot.q_u8_ok = true;
                            slot.q_u8_nsq = tile.qu8_nsq[bi];
                            slot.q_u8_sum128 = tile.qu8_sum128[bi];
                            slot.q_u8_dpad_eff = tile.qu8_dpad[bi];
                        } else {
                            ctx.q_u8.resize(static_cast<size_t>(raw_u8_dpad_));
                            const uint32_t* perm_ptr =
                                (raw_u8_perm_.size() == static_cast<size_t>(Draw)) ? raw_u8_perm_.data() : nullptr;
                            slot.q_u8_ok = try_quantize_query_u8_exact_perm(q_ptr, Draw, raw_u8_dpad_, perm_ptr,
                                                                            ctx.q_u8.data(), &slot.q_u8_nsq,
                                                                            &slot.q_u8_sum128, &slot.q_u8_dpad_eff);
                            slot.q_u8_ptr = ctx.q_u8.data();
                        }
                    }

                    const float* q_u = nullptr;
                    if (sq4u_proj_active) {
                        if (can_preproj_sq4u) {
                            q_u = tile.preproj.data() + static_cast<size_t>(bi) * sq4u_dim_;
                        } else {
                            ctx.q_sq4u_proj.resize(static_cast<size_t>(udim));
                            sq4uProjectQuery(q_ptr, ctx.q_sq4u_proj.data(), slot.q_u8_ok ? ctx.q_u8.data() : nullptr,
                                             slot.q_u8_ok ? slot.q_u8_dpad_eff : -1);
                            q_u = ctx.q_sq4u_proj.data();
                        }
                    } else {
                        ctx.q_rot.resize(static_cast<size_t>(D));
                        srht_->apply(q_ptr, ctx.q_rot.data());
                        q_u = ctx.q_rot.data();
                    }

                    ctx.q_sq4u.resize(static_cast<size_t>(2) * static_cast<size_t>(st));
                    sq4u::prepare_query(q_u, udim, sq4u_lo_.data(), sq4u_step_, st, nullptr, ctx.q_sq4u.data(),
                                        &slot.q_sq4u_qq2);
                    slot.term_qq2_bias = use_term ? ((term_eps * 0.25f) * static_cast<float>(slot.q_sq4u_qq2)) : 0.0f;
                    slot.term_cached_dk = std::numeric_limits<int32_t>::max();
                    slot.term_cached_stop = std::numeric_limits<int32_t>::max();
                    slot.ext_s_thr = std::numeric_limits<int32_t>::max();
                    slot.ec = Sq4uEvalCtxDyn{ctx.q_sq4u.data(), st, slot.q_sq4u_qq2, sq4u_step_, sq4u_h2};

                    reset_visited_for_query(ctx, slot.use_ht, ht_cap, vis_words, N);
                    if (!direct_pool) {
                        ctx.results.clear();
                        if (ctx.results.capacity() < static_cast<size_t>(k_beam * 30))
                            ctx.results.reserve(static_cast<size_t>(k_beam * 30));
                    }
                    ctx.ilp.reset(lp_ef, pool_cap);

                    HnswUpper::DescendResultI32 ri{};
                    if (up_sq4u_bytes > 0 && up_sq4u_bytes <= (16ULL << 20) &&
                        upper_sq4u_codes_.size() >= up_sq4u_bytes) {
                        ri = sq4u_descend_dense_i32_dyn(hnsw_upper_, upper_sq4u_codes_.data(), slot.ec);
                        if (has_dyn && ri.id != HnswUpper::kNone && !alive_id(ri.id)) ri.id = HnswUpper::kNone;
                    } else {
                        auto pf_sq4u = [&](uint32_t id) {
                            if (id < N) {
                                const uint8_t* p = sq4uAt(id);
                                for (int cl = 0; cl < sq4u_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
                            }
                        };
                        auto sq4u_d1 = [&](uint32_t id) -> float {
                            return static_cast<float>(sq4u::S_kernel(sq4uAt(id), ctx.q_sq4u.data(), st));
                        };
                        auto sq4u_dN = [&](const uint32_t* ids, int cnt, float* out) {
                            for (int k = 0; k < cnt; ++k) out[k] = sq4u_d1(ids[k]);
                        };
                        const HnswUpper::DescendResult dr =
                            hnsw_upper_.descendBatch(sq4u_d1, sq4u_dN, pf_sq4u, alive_id);
                        ri.id = dr.id;
                        ri.score = static_cast<int32_t>(dr.dist);
                    }
                    if (ri.id == HnswUpper::kNone) {
                        int32_t bd = std::numeric_limits<int32_t>::max();
                        for (uint32_t ep : entry_points_) {
                            if (!alive_id(ep)) continue;
                            const int32_t s_ep = sq4u::S_kernel(sq4uAt(ep), ctx.q_sq4u.data(), st);
                            if (s_ep < bd) {
                                bd = s_ep;
                                ri.id = ep;
                                ri.score = s_ep;
                            }
                        }
                        if (ri.id == HnswUpper::kNone && N > 0 && alive_id(0)) {
                            ri.id = 0;
                            ri.score = sq4u::S_kernel(sq4uAt(0), ctx.q_sq4u.data(), st);
                        }
                    }
                    if (ri.id != HnswUpper::kNone) {
                        if (slot.use_ht)
                            ctx.vis_ht.check_and_mark(ri.id);
                        else
                            mark_vis_dirty(ri.id, ctx.vis, ctx.vis_dirty);
                        ctx.ilp.insert(ri.id, ri.score);
                    }
                    if (advance_slot(s)) {
                        slot.active = true;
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
                    Slot& slot = sl[s];
                    SearchContext& ctx = ctxs[s];
                    const SoAGraph::NeighborView u_csr = graph_->getNeighbors(slot.cur_x);
                    const uint32_t* u_ids = u_csr.data;
                    size_t u_cnt = u_csr.size();
                    slot.unvis_cnt = 0;
                    if (u_cnt == 0 && !has_dyn) continue;
                    if (u_cnt > 0 && slot.use_ht && !ctx.vis_ht.can_fit(u_cnt)) [[unlikely]] {
                        ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                        slot.use_ht = false;
                    }

                    auto stageA_loop = [&](const uint32_t* ids, size_t cnt) {
                        const bool ht_epoch = ctx.vis_ht.epoch_mode_;
                        for (int pf = 0; pf < eff_pfah && static_cast<size_t>(pf) < cnt; ++pf) {
                            const uint32_t pid = ids[pf];
                            if (pid < N) {
                                const uint8_t* vp = sq4u_base + static_cast<size_t>(pid) * static_cast<size_t>(st);
                                for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(vp + 64 * c, 0, 1);
                            }
                        }
                        for (size_t ni = 0; ni < cnt; ++ni) {
                            if (ni + static_cast<size_t>(eff_pfah) < cnt) {
                                const uint32_t pid = ids[ni + static_cast<size_t>(eff_pfah)];
                                if (pid < N) {
                                    const uint8_t* vp = sq4u_base + static_cast<size_t>(pid) * static_cast<size_t>(st);
                                    for (int c = 0; c < rec_cl; ++c) __builtin_prefetch(vp + 64 * c, 0, 1);
                                }
                            }
                            const uint32_t u = ids[ni];
                            if (u >= N || (has_dyn && graph_->isTombstone(u))) continue;
                            if (slot.use_ht) {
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
                            const uint8_t* vp = sq4u_base + static_cast<size_t>(u) * static_cast<size_t>(st);
                            for (int c = 0; c < rec_cl; ++c) af_pf_l1(vp + 64 * c);
                            slot.unvis_ids[slot.unvis_cnt] = u;
                            slot.unvis_ptrs[slot.unvis_cnt] = vp;
                            if (++slot.unvis_cnt == 128) [[unlikely]] {
                                sq4u_score_unvis_ilp_dyn<USE_TERM_EPS>(slot.ec, slot.unvis_ids, slot.unvis_ptrs, 128,
                                                                       ctx.ilp, slot.ext_s_thr);
                                slot.unvis_cnt = 0;
                            }
                        }
                    };
                    if (u_cnt > 0) stageA_loop(u_ids, u_cnt);
                    if (has_dyn) {
                        const SoAGraph::NeighborView ov = graph_->getOverflow(slot.cur_x);
                        if (ov.size() > 0) {
                            if (slot.use_ht && !ctx.vis_ht.can_fit(ov.size())) [[unlikely]] {
                                ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                                slot.use_ht = false;
                            }
                            stageA_loop(ov.data, ov.size());
                        }
                    }
                }

                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active || sl[s].unvis_cnt == 0) continue;
                    sq4u_score_unvis_ilp_dyn<USE_TERM_EPS>(sl[s].ec, sl[s].unvis_ids, sl[s].unvis_ptrs, sl[s].unvis_cnt,
                                                           ctxs[s].ilp, sl[s].ext_s_thr);
                    sl[s].unvis_cnt = 0;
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

bool ArcFlareIndex::runSq4uDirectOne1T(const float* query, int dim, const SearchParameters& params, SearchContext& ctx,
                                       uint32_t* flat_ids, float* flat_dists, const float* preproj_sq4u,
                                       const PreQuantU8* pre_qu8) const {
    if (!is_angular_ && !is_inner_product_ && hasRawStore()) ensureRawU8();
    ensureSq4uNbrBlocks();
    ensureUpperSq4uCodes();
    const sq42u::Sq42uMeta sq42u_meta = sq42u::read_meta(sq4u_lo_, sq4u_dim_, sq4u_step_, sq4u_stride_);
    if (!sq42u_meta.is_uniform4b()) [[unlikely]] {
        auto proj_fn = [](const ArcFlareIndex* idx, const float* qp, float* out) { idx->sq4uProjectQuery(qp, out); };
        const float* q_ptr = nullptr;
        if (!run_sq42u_one_impl(this, graph_.get(), hnsw_upper_, entry_points_, sq4u_lo_, sq4u_rec_, sq4u_nbr_blocks_,
                                upper_sq4u_codes_, proj_fn, has_sq4u_proj_, sq4u_dim_, sq4u_stride_, sq4u_step_,
                                sq42u_meta, prop_.dimension, (d_eff_ > 0) ? d_eff_ : prop_.dimension, is_angular_,
                                hasRawStore(), srht_.get(), query, dim, params, ctx, q_ptr, preproj_sq4u)) {
            return false;
        }
        finalizeInterleavedSlot(q_ptr, prop_.dimension, params, ctx, false, false, 0, 0, flat_ids, flat_dists, -1,
                                nullptr, /*use_ilp=*/true);
        return true;
    }
    const bool coloc = (sq4u_stride_ <= 512) && !sq4u_nbr_blocks_.empty() &&
                       sq4u_nbr_blocks_.size() == graph_->edgeCount() * static_cast<size_t>(sq4u_stride_);
    auto call_sq = [&]<int STRIDE>() {
        constexpr bool kAllowColoc = (STRIDE <= 512);
        if (params.term_eps >= 0.0f || params.adaptive_stop > 0.0f) [[unlikely]] {
            if constexpr (kAllowColoc) {
                return coloc ? runSq4uDirectOne1TImpl<STRIDE, true, true>(query, dim, params, ctx, flat_ids, flat_dists,
                                                                          preproj_sq4u, pre_qu8)
                             : runSq4uDirectOne1TImpl<STRIDE, false, true>(query, dim, params, ctx, flat_ids,
                                                                           flat_dists, preproj_sq4u, pre_qu8);
            } else {
                return runSq4uDirectOne1TImpl<STRIDE, false, true>(query, dim, params, ctx, flat_ids, flat_dists,
                                                                   preproj_sq4u, pre_qu8);
            }
        }
        if constexpr (kAllowColoc) {
            return coloc ? runSq4uDirectOne1TImpl<STRIDE, true, false>(query, dim, params, ctx, flat_ids, flat_dists,
                                                                       preproj_sq4u, pre_qu8)
                         : runSq4uDirectOne1TImpl<STRIDE, false, false>(query, dim, params, ctx, flat_ids, flat_dists,
                                                                        preproj_sq4u, pre_qu8);
        } else {
            return runSq4uDirectOne1TImpl<STRIDE, false, false>(query, dim, params, ctx, flat_ids, flat_dists,
                                                                preproj_sq4u, pre_qu8);
        }
    };
    if (sq4u_stride_ == 16) return call_sq.template operator()<16>();
    if (sq4u_stride_ == 32) return call_sq.template operator()<32>();
    if (sq4u_stride_ == 64) return call_sq.template operator()<64>();
    if (sq4u_stride_ == 128) return call_sq.template operator()<128>();
    if (sq4u_stride_ == 192) return call_sq.template operator()<192>();
    if (sq4u_stride_ == 256) return call_sq.template operator()<256>();
    if (sq4u_stride_ == 320) return call_sq.template operator()<320>();
    if (sq4u_stride_ == 384) return call_sq.template operator()<384>();
    if (sq4u_stride_ == 512) return call_sq.template operator()<512>();
    if (sq4u_stride_ == 1024) return call_sq.template operator()<1024>();
    if (sq4u_stride_ > 128 && sq4u_stride_ <= 2560 && (sq4u_stride_ % 64 == 0)) {
        const size_t N = graph_->size();
        if (N == 0 || !hnsw_upper_.hasDense()) return false;
        const int st = sq4u_stride_;
        if (upper_sq4u_codes_.size() < hnsw_upper_.dense().uid_to_gid.size() * static_cast<size_t>(st)) return false;

        const int k_out = params.k;
        const int rerank_factor = params.rerank_factor;
        const int k_beam = (rerank_factor > 1) ? safe_cap_mul(k_out, rerank_factor) : k_out;
        const int ef_req = (params.ef > 0) ? params.ef : std::max(safe_cap_mul(k_beam, 16), 128);
        const int lp_ef = std::max(k_out, ef_req);
        const bool ef_lt_k = (params.ef > 0 && params.ef < k_out);
        const int max_expansions = ef_lt_k ? params.ef : std::numeric_limits<int>::max();
        const bool skip_rerank = (params.rerank_n < 0);
        const size_t auto_sq4u_rr =
            skip_rerank
                ? static_cast<size_t>(k_out)
                : ((params.rerank_n > 0) ? static_cast<size_t>(params.rerank_n)
                                         : std::min<size_t>(static_cast<size_t>(lp_ef),
                                                            std::max<size_t>(48, static_cast<size_t>(k_out) * 4)));
        const int pool_cap =
            (!skip_rerank && params.rerank_n > lp_ef && params.rerank_n <= 1024) ? params.rerank_n : lp_ef;
        const bool direct_pool =
            skip_rerank || (params.rerank_factor >= 0 && can_use_direct_pool(auto_sq4u_rr, pool_cap) &&
                            !graph_->hasTombstones() && hasRawStore());

        ctx.stats = {};
        ctx.final_results.clear();
        if (!direct_pool) {
            ctx.results.clear();
            ctx.results.reserve(static_cast<size_t>(k_beam * 30));
        }
        ctx.ilp.reset(lp_ef, pool_cap);

        const int Draw = prop_.dimension;
        const int D = (d_eff_ > 0) ? d_eff_ : Draw;
        const size_t qpad_dim = static_cast<size_t>(D);
        const float* q_ptr = prepare_query_norm_pad(query, dim, D, qpad_dim, is_angular_, ctx);

        bool q_u8_ok = false;
        int32_t q_u8_nsq = 0, q_u8_sum128 = 0;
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
            const uint32_t* perm_ptr =
                (raw_u8_perm_.size() == static_cast<size_t>(Draw)) ? raw_u8_perm_.data() : nullptr;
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
                sq4uProjectQuery(q_ptr, ctx.q_sq4u_proj.data(), q_u8_ok ? q_u8_ptr : nullptr,
                                 q_u8_ok ? q_u8_dpad_eff : -1);
                q_u = ctx.q_sq4u_proj.data();
            }
        } else {
            ctx.q_rot.resize(static_cast<size_t>(D));
            srht_->apply(q_ptr, ctx.q_rot.data());
            q_u = ctx.q_rot.data();
        }
        ctx.q_sq4u.resize(static_cast<size_t>(2) * static_cast<size_t>(st));
        int32_t q_sq4u_qq2 = 0;
        sq4u::prepare_query(q_u, sq4u_dim_, sq4u_lo_.data(), sq4u_step_, st, nullptr, ctx.q_sq4u.data(), &q_sq4u_qq2);

        const float sq4u_h2 = (sq4u_step_ * 0.5f) * (sq4u_step_ * 0.5f);
        const Sq4uEvalCtxDyn ec{ctx.q_sq4u.data(), st, q_sq4u_qq2, sq4u_step_, sq4u_h2};

        const size_t vis_words = (N + 63) / 64;
        const size_t avg_deg = N > 0 ? (graph_->edgeCount() / N) : 0;
        bool use_vis_ht = sq4u_ht_eligible(false, vis_words, lp_ef, params.ef, avg_deg);
        reset_visited_for_query(ctx, use_vis_ht, sq4u_ht_cap_for_graph(false, lp_ef, avg_deg), vis_words, N);

        const uint8_t* const sq4u_base = sq4u_rec_.data();
        HnswUpper::DescendResultI32 ri{HnswUpper::kNone, std::numeric_limits<int32_t>::max(), 0};
        if (!medoid_router_.empty()) [[unlikely]] {
            uint32_t seeds[8];
            const int want_seeds = (medoid_router_.seedsPerCluster() > 1) ? 8 : 4;
            const int n_seeds = medoid_router_.select(q_ptr, want_seeds, seeds);
            ri.evals = static_cast<uint64_t>(medoid_router_.numMedoids());
            for (int si = 0; si < n_seeds; ++si) {
                const uint32_t sid = seeds[si];
                if (sid >= N) continue;
                bool dup = false;
                if (use_vis_ht) {
                    if (!ctx.vis_ht.can_fit(1)) [[unlikely]] {
                        ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                        use_vis_ht = false;
                        mark_vis_dirty(sid, ctx.vis, ctx.vis_dirty);
                    } else {
                        dup = ctx.vis_ht.check_and_mark(sid);
                    }
                } else {
                    mark_vis_dirty(sid, ctx.vis, ctx.vis_dirty);
                }
                if (dup) continue;
                const int32_t sc = sq4u::S_kernel(sq4u_base + static_cast<size_t>(sid) * static_cast<size_t>(st),
                                                  ctx.q_sq4u.data(), st);
                ctx.ilp.insert(sid, sc);
                if (ri.id == HnswUpper::kNone || sc < ri.score) {
                    ri.id = sid;
                    ri.score = sc;
                }
            }
        }
        if (ri.id == HnswUpper::kNone) {
            ri = sq4u_descend_dense_i32_dyn(hnsw_upper_, upper_sq4u_codes_.data(), ec);
            if (ri.id == HnswUpper::kNone) return false;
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
        }
        ctx.stats.hnsw_seed_id = ri.id;
        ctx.stats.hnsw_seed_dist = ec.i32_to_dist1(ri.score);
        ctx.stats.hnsw_seed_evals = ri.evals;

        const int rec_cl = std::min(16, (st + 63) / 64);
        const bool dram_noncoloc = sq4u_rec_.size() > (32ULL << 20);
        constexpr int kMultiPop = 3;
        const int NO_IMPROVE_LIMIT = std::max(1, std::min(lp_ef, ef_req) * 2 / 3);
        const bool use_term = (params.term_eps >= 0.0f);
        const bool use_qaes = (params.adaptive_stop > 0.0f);
        const float term_qq2_bias = use_term ? ((params.term_eps * 0.25f) * static_cast<float>(q_sq4u_qq2)) : 0.0f;
        const float term_coeff = use_term ? (1.0f + params.term_eps) : 1.0f;
        int32_t term_cached_dk = std::numeric_limits<int32_t>::max();
        int32_t term_cached_stop = std::numeric_limits<int32_t>::max();

        auto pf_node_dyn = [&](uint32_t nid) __attribute__((always_inline)) { graph_->prefetchNeighborsFull(nid); };
        auto pf_noncoloc_recs_dyn = [&](uint32_t nid) __attribute__((always_inline)) {
            if (nid >= N) return;
            const SoAGraph::NeighborView v = graph_->getNeighbors(nid);
            const size_t pf_lim = std::min<size_t>(v.size(), static_cast<size_t>(std::max(4, 32 / rec_cl)));
            for (size_t i = 0; i < pf_lim; ++i) {
                const uint32_t pid = v.data[i];
                if (pid < N) {
                    const uint8_t* vp = sq4u_base + static_cast<size_t>(pid) * static_cast<size_t>(st);
                    for (int c = 0; c < rec_cl; ++c) af_pf_l1(vp + 64 * c);
                }
            }
        };

        auto collect_dyn_chunk = [&](const uint32_t* nbr_ids, size_t chunk_start, size_t chunk_end,
                                     uint32_t* out_ids_buf, const uint8_t** out_ptrs_buf, int& out_cnt, int max_buf) {
            if (use_vis_ht) {
                const bool ht_epoch = ctx.vis_ht.epoch_mode_;
                for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                    const uint32_t u = nbr_ids[ni];
                    if (u >= N) continue;
                    if (ht_epoch ? ctx.vis_ht.check_and_mark_epoch(u) : ctx.vis_ht.check_and_mark_large(u)) continue;
                    const uint8_t* vp = sq4u_base + static_cast<size_t>(u) * static_cast<size_t>(st);
                    if (out_cnt < 12) {
                        for (int c = 0; c < rec_cl; ++c) af_pf_l1(vp + 64 * c);
                    }
                    out_ids_buf[out_cnt] = u;
                    out_ptrs_buf[out_cnt] = vp;
                    if (++out_cnt == max_buf) break;
                }
            } else {
                uint64_t* __restrict vis_p = ctx.vis.data();
                uint64_t* __restrict dirty_p = ctx.vis_dirty.data();
                for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
                    if (ni + 8 < chunk_end) {
                        const uint32_t pid = nbr_ids[ni + 8];
                        if (pid < N) __builtin_prefetch(vis_p + (pid >> 6), 1, 1);
                    }
                    const uint32_t u = nbr_ids[ni];
                    if (u >= N) continue;
                    const uint64_t w = u >> 6;
                    const uint64_t bit = 1ULL << (u & 63);
                    const uint64_t prev = vis_p[w];
                    if (prev & bit) continue;
                    vis_p[w] = prev | bit;
                    dirty_p[u >> 15] |= 1ULL << ((u >> 9) & 63);
                    const uint8_t* vp = sq4u_base + static_cast<size_t>(u) * static_cast<size_t>(st);
                    if (out_cnt < 12) {
                        for (int c = 0; c < rec_cl; ++c) af_pf_l1(vp + 64 * c);
                    }
                    out_ids_buf[out_cnt] = u;
                    out_ptrs_buf[out_cnt] = vp;
                    if (++out_cnt == max_buf) break;
                }
            }
        };

        uint64_t n_visits = 0, n_pf2hop = 0, n_sq4u_beam = 0;
        int32_t d_k_prev = std::numeric_limits<int32_t>::max();
        int no_improve_cnt = 0;
        QaesState qaes{};
        if (params.adaptive_stop > 0.0f) qaes.reset(params.adaptive_stop, NO_IMPROVE_LIMIT);
        alignas(64) uint32_t unvis_ids[257];
        alignas(64) const uint8_t* unvis_ptrs[257];

        while (ctx.ilp.has_next() && n_visits < static_cast<uint64_t>(max_expansions)) {
            const int32_t dx = ctx.ilp.dists_[ctx.ilp.cur_];
            int32_t ext_s_thr = std::numeric_limits<int32_t>::max();
            if (use_term && ctx.ilp.size_ >= k_out) {
                const int32_t cur_dk = ctx.ilp.dists_[k_out - 1];
                if (cur_dk != term_cached_dk) [[unlikely]] {
                    term_cached_dk = cur_dk;
                    const float rhs = term_qq2_bias + term_coeff * static_cast<float>(cur_dk);
                    term_cached_stop = (rhs >= 2147483640.0f)    ? std::numeric_limits<int32_t>::max()
                                       : (rhs <= -2147483640.0f) ? std::numeric_limits<int32_t>::min()
                                                                 : static_cast<int32_t>(std::floor(rhs));
                }
                if (dx > term_cached_stop) break;
                const int req_n = std::max(k_out, static_cast<int>(auto_sq4u_rr));
                if (direct_pool && term_cached_stop < std::numeric_limits<int32_t>::max() && ctx.ilp.size_ >= req_n &&
                    ctx.ilp.dists_[req_n - 1] <= term_cached_stop) {
                    ext_s_thr = term_cached_stop + 1;
                }
            }
            const int mp_k = select_multipop_k(ef_req, kMultiPop);
            if (dram_noncoloc && mp_k > 1 && ctx.ilp.size_ >= 4) {
                uint32_t x_mp[kMultiPop];
                int32_t dx_mp[kMultiPop];
                int m = 0;
                const int m_lim = static_cast<int>(
                    std::min<uint64_t>(static_cast<uint64_t>(mp_k), static_cast<uint64_t>(max_expansions) - n_visits));
                while (m < m_lim && ctx.ilp.has_next()) {
                    const int32_t cdx = ctx.ilp.dists_[ctx.ilp.cur_];
                    if (use_term && cdx > term_cached_stop) break;
                    dx_mp[m] = cdx;
                    x_mp[m] = ctx.ilp.pop();
                    ++m;
                }
                if (m == 0) break;
                if (ctx.ilp.cur_ < ctx.ilp.size_) pf_node_dyn(IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]));
                for (int b = 0; b < m; ++b) {
                    if (!direct_pool) ctx.results.push_back({static_cast<float>(dx_mp[b]), x_mp[b]});
                    pf_node_dyn(x_mp[b]);
                }
                n_visits += static_cast<uint64_t>(m);
                if (use_qaes) {
                    if (qaes_check_stop_i32(dx_mp[m - 1], ctx.ilp, k_out, m, qaes)) break;
                } else if (k_out > 0 && ctx.ilp.size_ >= k_out) {
                    const int32_t d_k_cur = ctx.ilp.dists_[k_out - 1];
                    if (d_k_cur < d_k_prev) {
                        d_k_prev = d_k_cur;
                        no_improve_cnt = 0;
                    } else if ((no_improve_cnt += m) >= NO_IMPROVE_LIMIT) {
                        break;
                    }
                }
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
                    for (size_t ni = 0; ni < n_nbrs;) {
                        if (mp_cnt == 256) {
                            n_sq4u_beam += static_cast<uint64_t>(mp_cnt);
                            if (use_term)
                                sq4u_score_unvis_ilp_dyn<true>(ec, unvis_ids, unvis_ptrs, mp_cnt, ctx.ilp, ext_s_thr);
                            else
                                sq4u_score_unvis_ilp_dyn<false>(ec, unvis_ids, unvis_ptrs, mp_cnt, ctx.ilp, ext_s_thr);
                            mp_cnt = 0;
                        }
                        const size_t avail = static_cast<size_t>(256 - mp_cnt);
                        const size_t cend = std::min(n_nbrs, ni + avail);
                        collect_dyn_chunk(nbr_ids, ni, cend, unvis_ids, unvis_ptrs, mp_cnt, 256);
                        ni = cend;
                    }
                }
                if (mp_cnt > 0) {
                    n_sq4u_beam += static_cast<uint64_t>(mp_cnt);
                    if (use_term)
                        sq4u_score_unvis_ilp_dyn<true>(ec, unvis_ids, unvis_ptrs, mp_cnt, ctx.ilp, ext_s_thr);
                    else
                        sq4u_score_unvis_ilp_dyn<false>(ec, unvis_ids, unvis_ptrs, mp_cnt, ctx.ilp, ext_s_thr);
                }
                if (params.pf2hop && ctx.ilp.cur_ < ctx.ilp.size_) {
                    ++n_pf2hop;
                    const uint32_t nf = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]);
                    pf_node_dyn(nf);
                    pf_noncoloc_recs_dyn(nf);
                    const int64_t nxt2 = ctx.ilp.next_unchecked_after(ctx.ilp.cur_ + 1);
                    if (nxt2 >= 0) {
                        const uint32_t n2 = static_cast<uint32_t>(nxt2);
                        pf_node_dyn(n2);
                        pf_noncoloc_recs_dyn(n2);
                    }
                }
                continue;
            }
            const uint32_t x = ctx.ilp.pop();
            if (ctx.ilp.cur_ < ctx.ilp.size_) pf_node_dyn(IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]));
            if (!direct_pool) ctx.results.push_back({static_cast<float>(dx), x});
            ++n_visits;
            if (use_qaes) {
                if (qaes_check_stop_i32(dx, ctx.ilp, k_out, 1, qaes)) break;
            } else if (check_no_improve_i32(ctx.ilp, k_out, NO_IMPROVE_LIMIT, d_k_prev, no_improve_cnt)) {
                break;
            }

            const SoAGraph::NeighborView nbrs = graph_->getNeighbors(x);
            const uint32_t* nbr_ids = nbrs.data;
            const size_t n_nbrs = nbrs.size();
            if (n_nbrs > 0) {
                if (use_vis_ht && !ctx.vis_ht.can_fit(n_nbrs)) [[unlikely]] {
                    ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                    use_vis_ht = false;
                }
                for (size_t chunk_start = 0; chunk_start < n_nbrs; chunk_start += 128) {
                    const size_t chunk_end = std::min(n_nbrs, chunk_start + 128);
                    int unvis_cnt = 0;
                    collect_dyn_chunk(nbr_ids, chunk_start, chunk_end, unvis_ids, unvis_ptrs, unvis_cnt, 128);
                    n_sq4u_beam += static_cast<uint64_t>(unvis_cnt);
                    if (use_term)
                        sq4u_score_unvis_ilp_dyn<true>(ec, unvis_ids, unvis_ptrs, unvis_cnt, ctx.ilp, ext_s_thr);
                    else
                        sq4u_score_unvis_ilp_dyn<false>(ec, unvis_ids, unvis_ptrs, unvis_cnt, ctx.ilp, ext_s_thr);
                }
            }
            if (params.pf2hop && ctx.ilp.cur_ < ctx.ilp.size_) {
                ++n_pf2hop;
                const uint32_t nf = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]);
                pf_node_dyn(nf);
                pf_noncoloc_recs_dyn(nf);
                const int64_t nxt2 = ctx.ilp.next_unchecked_after(ctx.ilp.cur_ + 1);
                if (nxt2 >= 0) {
                    const uint32_t n2 = static_cast<uint32_t>(nxt2);
                    pf_node_dyn(n2);
                    pf_noncoloc_recs_dyn(n2);
                }
            }
        }
        ctx.stats.visits = n_visits;
        ctx.stats.pf2hop_hops = n_pf2hop;
        ctx.stats.sq4u_evals = ri.evals + n_sq4u_beam;
        ctx.stats.sq4u_beam_evals = n_sq4u_beam;
        ctx.stats.pool =
            direct_pool ? std::min<size_t>(static_cast<size_t>(ctx.ilp.size_), auto_sq4u_rr) : ctx.results.size();
        finalizeInterleavedSlot(q_ptr, Draw, params, ctx, false, q_u8_ok, q_u8_nsq, q_u8_sum128, flat_ids, flat_dists,
                                q_u8_dpad_eff, q_u8_ptr, true);
        return true;
    }
    return false;
}

} // namespace ArcFlare
