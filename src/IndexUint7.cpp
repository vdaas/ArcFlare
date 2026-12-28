#include "arcflare/Uint7.hpp"
#include "IndexSearchInternal.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <shared_mutex>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ArcFlare::detail {

namespace {

template <int STRIDE>
inline __attribute__((always_inline)) uint32_t eval_u7_1x(const uint8_t* q_u7, const uint8_t* base, int dyn_stride,
                                                          uint32_t id) noexcept {
    const int st = (STRIDE > 0) ? STRIDE : dyn_stride;
    const uint8_t* p = base + static_cast<size_t>(id) * static_cast<size_t>(st);
    return u7::l2_sq_u7_u7_t<STRIDE, u7::ResidualMode::Aligned64>(q_u7, p, st);
}

template <int STRIDE>
inline __attribute__((always_inline)) void eval_u7_4x(const uint8_t* q_u7, const uint8_t* p0, const uint8_t* p1,
                                                      const uint8_t* p2, const uint8_t* p3, int dyn_stride,
                                                      uint32_t* out4) noexcept {
    const int st = (STRIDE > 0) ? STRIDE : dyn_stride;
    u7::l2_sq_u7_4x_t<STRIDE, u7::ResidualMode::Aligned64>(q_u7, p0, p1, p2, p3, st, out4);
}

template <int STRIDE, bool USE_TERM_EPS>
void searchUint7BeamImpl(const Uint7IndexView& view, const uint8_t* q_u7, const float* q_ptr,
                         const SearchParameters& params, SearchContext& ctx, uint32_t* out_ids, float* out_dists) {
    const SoAGraph& graph = *view.graph;
    const int D = view.prop_dim;
    const size_t N = graph.size();
    const int k_out = (params.k > 0) ? params.k : 1;
    const int ef_req = (params.ef > 0) ? params.ef : std::max(64, k_out);
    const int ef = std::max(k_out, ef_req);
    const bool ef_lt_k = (params.ef > 0 && params.ef < k_out);
    const int max_expansions = ef_lt_k ? params.ef : std::numeric_limits<int>::max();
    const bool skip_rerank = (params.rerank_n < 0);
    const int rerank_req =
        (params.rerank_n > 0) ? params.rerank_n : ((params.rerank_factor > 0) ? params.rerank_factor * k_out : ef);
    const int rerank_n = std::max(k_out, rerank_req);

    const int stride = (STRIDE > 0) ? STRIDE : view.uint7_stride;
    const size_t st = static_cast<size_t>(stride);
    const int rec_cl = (stride + 63) >> 6;
    const int pf_cl = std::min(rec_cl, 8);
    const int pf2_cl = std::min(rec_cl, 4);
    const int kMultiPop = (stride <= 128) ? 4 : ((stride <= 512) ? 3 : 2);
    const bool pf2hop_active = params.pf2hop;
    const uint8_t* const __restrict__ base = view.uint7_codes;
    const bool has_tomb = graph.hasTombstones();
    const bool has_ov = graph.hasAnyOverflow();

    ctx.ilp.reset(ef);

    // L1D-resident VisitedHashTable with dirty-bitset spill on capacity overflow.
    const size_t vis_words = (N + 63u) >> 6;
    const size_t ht_cap =
        std::min<size_t>(32768u, std::bit_ceil(std::max<size_t>(256u, static_cast<size_t>(ef_req) * 16u)));
    ctx.vis_ht.reset(ht_cap, N);
    bool use_vis_ht = true;

    auto mark_vis = [&](uint32_t id) __attribute__((always_inline)) -> bool {
        if (use_vis_ht) {
            if (!ctx.vis_ht.can_fit(1)) [[unlikely]] {
                ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                use_vis_ht = false;
            } else {
                return !(ctx.vis_ht.epoch_mode_ ? ctx.vis_ht.check_and_mark_epoch(id)
                                                : ctx.vis_ht.check_and_mark_large(id));
            }
        }
        const uint64_t w = id >> 6;
        const uint64_t bit = 1ULL << (id & 63u);
        if (ctx.vis[w] & bit) return false;
        ctx.vis[w] |= bit;
        ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63u);
        return true;
    };

    auto push_seed = [&](uint32_t id) {
        if (id >= N || (has_tomb && graph.isTombstone(id)) || !mark_vis(id)) return;
        const uint32_t d = eval_u7_1x<STRIDE>(q_u7, base, stride, id);
        ctx.ilp.insert(id, static_cast<int32_t>(d));
    };

    if (view.medoid_router && !view.medoid_router->empty()) [[unlikely]] {
        uint32_t seeds[8];
        const int n_seeds = view.medoid_router->select(q_ptr, 8, seeds);
        for (int si = 0; si < n_seeds; ++si) push_seed(seeds[si]);
    }
    if (!ctx.ilp.has_next() && params.hnsw_seed && view.hnsw_upper && !view.hnsw_upper->empty()) {
        auto dr = view.hnsw_upper->descend(
            [&](uint32_t id) { return static_cast<float>(eval_u7_1x<STRIDE>(q_u7, base, stride, id)); },
            [&](uint32_t id) { return !has_tomb || !graph.isTombstone(id); });
        if (dr.id != HnswUpper::kNone) {
            push_seed(dr.id);
        }
    }
    for (size_t i = 0; i < view.n_entry_points; ++i) {
        push_seed(view.entry_points[i]);
    }
    if (!ctx.ilp.has_next()) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(N); ++i) {
            if (!has_tomb || !graph.isTombstone(i)) {
                push_seed(i);
                break;
            }
        }
    }

    constexpr int kPfAhead = 16;
    const float term_coeff = USE_TERM_EPS ? (1.0f + params.term_eps) : 1.0f;

    alignas(64) uint32_t unvis_ids[256];
    alignas(64) const uint8_t* unvis_ptrs[256];

    auto score_unvis_batch = [&](int cnt) __attribute__((always_inline)) {
        if (cnt <= 0) return;
        int i = 0;
        for (; i + 4 <= cnt; i += 4) {
            if (i + kPfAhead < cnt) {
                const int pf_end = std::min(cnt, i + kPfAhead + 4);
                for (int pi = i + kPfAhead; pi < pf_end; ++pi) {
                    const uint8_t* vp = unvis_ptrs[pi];
                    for (int c = 0; c < pf_cl; ++c) af_pf_l1(vp + 64 * c);
                }
            }
            uint32_t out4[4];
            eval_u7_4x<STRIDE>(q_u7, unvis_ptrs[i], unvis_ptrs[i + 1], unvis_ptrs[i + 2], unvis_ptrs[i + 3], stride,
                               out4);
            const int32_t worst = (ctx.ilp.size_ == ctx.ilp.capacity_) ? ctx.ilp.dists_[ctx.ilp.size_ - 1]
                                                                       : std::numeric_limits<int32_t>::max();
            for (int r = 0; r < 4; ++r) {
                const int32_t dn = static_cast<int32_t>(out4[r]);
                if (dn < worst) ctx.ilp.insert(unvis_ids[i + r], dn);
            }
        }
        for (; i < cnt; ++i) {
            const int32_t dn = static_cast<int32_t>(
                u7::l2_sq_u7_u7_t<STRIDE, u7::ResidualMode::Aligned64>(q_u7, unvis_ptrs[i], stride));
            ctx.ilp.insert(unvis_ids[i], dn);
        }
    };

    auto collect_neighbor_list = [&](const uint32_t* nbr_ids, size_t n_nbrs,
                                     int& unvis_cnt) __attribute__((always_inline)) {
        if (n_nbrs == 0) return;
        if (use_vis_ht && !ctx.vis_ht.can_fit(n_nbrs)) [[unlikely]] {
            ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
            use_vis_ht = false;
        }
        if (use_vis_ht) {
            const bool ht_epoch = ctx.vis_ht.epoch_mode_;
            for (size_t ni = 0; ni < n_nbrs; ++ni) {
                const uint32_t nb = nbr_ids[ni];
                if (nb >= N || (has_tomb && graph.isTombstone(nb))) continue;
                if (ht_epoch ? ctx.vis_ht.check_and_mark_epoch(nb) : ctx.vis_ht.check_and_mark_large(nb)) continue;
                const uint8_t* vp = base + static_cast<size_t>(nb) * st;
                if (unvis_cnt < kPfAhead) {
                    for (int c = 0; c < pf_cl; ++c) af_pf_l1(vp + 64 * c);
                }
                unvis_ids[unvis_cnt] = nb;
                unvis_ptrs[unvis_cnt] = vp;
                ++unvis_cnt;
                if (unvis_cnt == 256) {
                    score_unvis_batch(unvis_cnt);
                    unvis_cnt = 0;
                }
            }
        } else {
            uint64_t* const __restrict__ vis_p = ctx.vis.data();
            uint64_t* const __restrict__ dirty_p = ctx.vis_dirty.data();
            const bool pf_vis = (ctx.vis.size() > 16384);
            for (size_t ni = 0; ni < n_nbrs; ++ni) {
                if (pf_vis && ni + 8 < n_nbrs) {
                    const uint32_t pid = nbr_ids[ni + 8];
                    if (pid < N) __builtin_prefetch(vis_p + (pid >> 6), 1, 1);
                }
                const uint32_t nb = nbr_ids[ni];
                if (nb >= N || (has_tomb && graph.isTombstone(nb))) continue;
                const uint64_t w = nb >> 6;
                const uint64_t bit = 1ULL << (nb & 63u);
                const uint64_t prev = vis_p[w];
                if ((prev & bit) != 0) continue;
                vis_p[w] = prev | bit;
                dirty_p[nb >> 15] |= 1ULL << ((nb >> 9) & 63u);
                const uint8_t* vp = base + static_cast<size_t>(nb) * st;
                if (unvis_cnt < kPfAhead) {
                    for (int c = 0; c < pf_cl; ++c) af_pf_l1(vp + 64 * c);
                }
                unvis_ids[unvis_cnt] = nb;
                unvis_ptrs[unvis_cnt] = vp;
                ++unvis_cnt;
                if (unvis_cnt == 256) {
                    score_unvis_batch(unvis_cnt);
                    unvis_cnt = 0;
                }
            }
        }
    };

    auto pf_u7_2hop = [&](uint32_t nid) __attribute__((always_inline)) {
        if (nid >= N) return;
        graph.prefetchNeighborsFull(nid);
        const auto v = graph.getNeighbors(nid);
        const size_t pf_lim = std::min<size_t>(v.size(), static_cast<size_t>(std::max(4, 16 / std::max(1, pf2_cl))));
        for (size_t i = 0; i < pf_lim; ++i) {
            const uint32_t pid = v.data[i];
            if (pid < N) {
                const uint8_t* vp = base + static_cast<size_t>(pid) * st;
                for (int c = 0; c < pf2_cl; ++c) af_pf_l1(vp + 64 * c);
            }
        }
    };

    int visits = 0;
    uint64_t n_pf2hop = 0;
    while (ctx.ilp.has_next() && visits < max_expansions) {
        uint32_t popped[4];
        int m = 0;
        const int m_lim = std::min(kMultiPop, max_expansions - visits);
        while (m < m_lim && ctx.ilp.has_next()) {
            if constexpr (USE_TERM_EPS) {
                if (k_out > 0 && ctx.ilp.size_ >= k_out) {
                    const int32_t d_k = ctx.ilp.dists_[k_out - 1];
                    const int32_t dx = ctx.ilp.dists_[ctx.ilp.cur_];
                    if (static_cast<float>(dx) > term_coeff * static_cast<float>(d_k)) break;
                }
            }
            popped[m++] = ctx.ilp.pop();
        }
        if (m == 0) break;
        visits += m;

        if (m > 1) {
            for (int b = 0; b < m; ++b) graph.prefetchNeighborsFull(popped[b]);
        }
        if (ctx.ilp.cur_ < ctx.ilp.size_) {
            graph.prefetchNeighborsFull(IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]));
        }

        int unvis_cnt = 0;
        for (int b = 0; b < m; ++b) {
            const uint32_t u = popped[b];
            const auto nbrs = graph.getNeighbors(u);
            collect_neighbor_list(nbrs.data, nbrs.size(), unvis_cnt);
            if (has_ov) {
                const auto ov = graph.getOverflow(u);
                collect_neighbor_list(ov.data, ov.size(), unvis_cnt);
            }
        }
        score_unvis_batch(unvis_cnt);

        if (pf2hop_active && ctx.ilp.cur_ < ctx.ilp.size_) {
            ++n_pf2hop;
            const uint32_t nf = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]);
            pf_u7_2hop(nf);
            const int64_t nxt2 = ctx.ilp.next_unchecked_after(ctx.ilp.cur_ + 1);
            if (nxt2 >= 0) pf_u7_2hop(static_cast<uint32_t>(nxt2));
        }
    }

    ctx.stats.visits = static_cast<uint64_t>(visits);
    ctx.stats.pf2hop_hops = n_pf2hop;
    ctx.stats.pool = static_cast<uint64_t>(ctx.ilp.size_);

    if (skip_rerank) {
        const int n_emit = std::min(ctx.ilp.size_, k_out);
        ctx.final_results.clear();
        ctx.final_results.reserve(static_cast<size_t>(n_emit));
        for (int i = 0; i < n_emit; ++i) {
            const uint32_t iid = IntBeamPool::rawid(ctx.ilp.ids_[i]);
            const uint32_t eid = (view.id_to_external && iid < view.n_id_to_external) ? view.id_to_external[iid] : iid;
            ctx.final_results.push_back({eid, static_cast<float>(ctx.ilp.dists_[i]), 0.0f});
        }
        write_flat_topk(ctx.final_results, k_out, out_ids, out_dists);
        return;
    }

    // Exact FP16 top-rerank_n polish.
    const int n_rerank = std::min(ctx.ilp.size_, rerank_n);
    ctx.final_results.clear();
    ctx.final_results.reserve(static_cast<size_t>(n_rerank));

    const bool has_raw_fp16 = (view.raw_flat != nullptr) && (view.raw_flat_size >= N * static_cast<size_t>(D));
    if (has_raw_fp16) {
        const int Draw_rr = (view.is_angular || view.is_inner_product) ? trim_trailing_zeros_dim(q_ptr, D) : D;
        const uint16_t* const __restrict__ rf = view.raw_flat;
        const size_t d_sz = static_cast<size_t>(D);

        int i = 0;
        for (; i + 8 <= n_rerank; i += 8) {
            if (i + 16 <= n_rerank) {
                for (int pi = i + 8; pi < i + 16; ++pi) {
                    const uint32_t pid = IntBeamPool::rawid(ctx.ilp.ids_[pi]);
                    af_pf_l1(rf + static_cast<size_t>(pid) * d_sz);
                }
            }
            const uint32_t id0 = IntBeamPool::rawid(ctx.ilp.ids_[i]);
            const uint32_t id1 = IntBeamPool::rawid(ctx.ilp.ids_[i + 1]);
            const uint32_t id2 = IntBeamPool::rawid(ctx.ilp.ids_[i + 2]);
            const uint32_t id3 = IntBeamPool::rawid(ctx.ilp.ids_[i + 3]);
            const uint32_t id4 = IntBeamPool::rawid(ctx.ilp.ids_[i + 4]);
            const uint32_t id5 = IntBeamPool::rawid(ctx.ilp.ids_[i + 5]);
            const uint32_t id6 = IntBeamPool::rawid(ctx.ilp.ids_[i + 6]);
            const uint32_t id7 = IntBeamPool::rawid(ctx.ilp.ids_[i + 7]);
            float out8[8];
            eval_fp16_metric_8x(q_ptr, rf + static_cast<size_t>(id0) * d_sz, rf + static_cast<size_t>(id1) * d_sz,
                                rf + static_cast<size_t>(id2) * d_sz, rf + static_cast<size_t>(id3) * d_sz,
                                rf + static_cast<size_t>(id4) * d_sz, rf + static_cast<size_t>(id5) * d_sz,
                                rf + static_cast<size_t>(id6) * d_sz, rf + static_cast<size_t>(id7) * d_sz, Draw_rr,
                                view.is_angular, view.is_inner_product, out8);
            const uint32_t ids8[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
            for (int r = 0; r < 8; ++r) {
                const uint32_t iid = ids8[r];
                const uint32_t eid =
                    (view.id_to_external && iid < view.n_id_to_external) ? view.id_to_external[iid] : iid;
                ctx.final_results.push_back({eid, out8[r], 0.0f});
            }
        }
        for (; i + 4 <= n_rerank; i += 4) {
            const uint32_t id0 = IntBeamPool::rawid(ctx.ilp.ids_[i]);
            const uint32_t id1 = IntBeamPool::rawid(ctx.ilp.ids_[i + 1]);
            const uint32_t id2 = IntBeamPool::rawid(ctx.ilp.ids_[i + 2]);
            const uint32_t id3 = IntBeamPool::rawid(ctx.ilp.ids_[i + 3]);
            float out4[4];
            eval_fp16_metric_4x(q_ptr, rf + static_cast<size_t>(id0) * d_sz, rf + static_cast<size_t>(id1) * d_sz,
                                rf + static_cast<size_t>(id2) * d_sz, rf + static_cast<size_t>(id3) * d_sz, Draw_rr,
                                view.is_angular, view.is_inner_product, out4);
            const uint32_t ids4[4] = {id0, id1, id2, id3};
            for (int r = 0; r < 4; ++r) {
                const uint32_t iid = ids4[r];
                const uint32_t eid =
                    (view.id_to_external && iid < view.n_id_to_external) ? view.id_to_external[iid] : iid;
                ctx.final_results.push_back({eid, out4[r], 0.0f});
            }
        }
        for (; i < n_rerank; ++i) {
            const uint32_t iid = IntBeamPool::rawid(ctx.ilp.ids_[i]);
            const float dist = eval_fp16_metric(q_ptr, rf + static_cast<size_t>(iid) * d_sz, Draw_rr, view.is_angular,
                                                view.is_inner_product);
            const uint32_t eid = (view.id_to_external && iid < view.n_id_to_external) ? view.id_to_external[iid] : iid;
            ctx.final_results.push_back({eid, dist, 0.0f});
        }
    } else if (view.fallback_exact != nullptr) {
        for (int i = 0; i < n_rerank; ++i) {
            const uint32_t iid = IntBeamPool::rawid(ctx.ilp.ids_[i]);
            const float dist = view.fallback_exact(view.fallback_ctx, q_ptr, iid);
            const uint32_t eid = (view.id_to_external && iid < view.n_id_to_external) ? view.id_to_external[iid] : iid;
            ctx.final_results.push_back({eid, dist, 0.0f});
        }
    } else {
        for (int i = 0; i < n_rerank; ++i) {
            const uint32_t iid = IntBeamPool::rawid(ctx.ilp.ids_[i]);
            const uint32_t eid = (view.id_to_external && iid < view.n_id_to_external) ? view.id_to_external[iid] : iid;
            ctx.final_results.push_back({eid, static_cast<float>(ctx.ilp.dists_[i]), 0.0f});
        }
    }

    const size_t keep = std::min(ctx.final_results.size(), static_cast<size_t>(k_out));
    std::partial_sort(ctx.final_results.begin(), ctx.final_results.begin() + static_cast<std::ptrdiff_t>(keep),
                      ctx.final_results.end(),
                      [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; });
    write_flat_topk(ctx.final_results, k_out, out_ids, out_dists);
}

template <bool USE_TERM_EPS>
void dispatchStride(const Uint7IndexView& view, const uint8_t* q_u7, const float* q_ptr, const SearchParameters& params,
                    SearchContext& ctx, uint32_t* out_ids, float* out_dists) {
    switch (view.uint7_stride) {
    case 64:
        searchUint7BeamImpl<64, USE_TERM_EPS>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
        break;
    case 128:
        searchUint7BeamImpl<128, USE_TERM_EPS>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
        break;
    case 192:
        searchUint7BeamImpl<192, USE_TERM_EPS>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
        break;
    case 256:
        searchUint7BeamImpl<256, USE_TERM_EPS>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
        break;
    case 384:
        searchUint7BeamImpl<384, USE_TERM_EPS>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
        break;
    case 512:
        searchUint7BeamImpl<512, USE_TERM_EPS>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
        break;
    case 768:
        searchUint7BeamImpl<768, USE_TERM_EPS>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
        break;
    case 832:
        searchUint7BeamImpl<832, USE_TERM_EPS>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
        break;
    case 960:
        searchUint7BeamImpl<960, USE_TERM_EPS>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
        break;
    case 1024:
        searchUint7BeamImpl<1024, USE_TERM_EPS>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
        break;
    case 2048:
        searchUint7BeamImpl<2048, USE_TERM_EPS>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
        break;
    case 5120:
        searchUint7BeamImpl<5120, USE_TERM_EPS>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
        break;
    default:
        searchUint7BeamImpl<0, USE_TERM_EPS>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
        break;
    }
}

void searchUint7Unlocked(const Uint7IndexView& view, const float* query, int dim, const SearchParameters& params,
                         SearchContext& ctx, uint32_t* out_ids, float* out_dists) {
    const int D = view.prop_dim;
    const size_t N = view.graph->size();
    const int k_out = (params.k > 0) ? params.k : 1;
    if (N == 0) {
        for (int i = 0; i < k_out; ++i) {
            if (out_ids) out_ids[i] = UINT32_MAX;
            if (out_dists) out_dists[i] = 0.0f;
        }
        return;
    }

    alignas(64) float q_f32_stack[2048];
    const float* q_ptr = query;
    if (view.is_angular || dim != D) {
        float* q_dst = q_f32_stack;
        if (D > static_cast<int>(sizeof(q_f32_stack) / sizeof(float))) {
            ctx.q_padded.resize(static_cast<size_t>(D));
            q_dst = ctx.q_padded.data();
        }
        normalize_and_pad_query(query, dim, D, static_cast<size_t>(D), view.is_angular, q_dst);
        q_ptr = q_dst;
    }

    alignas(64) uint8_t q_stack[2048];
    uint8_t* q_u7 = q_stack;
    if (view.uint7_stride > static_cast<int>(sizeof(q_stack))) {
        ctx.q_u8.resize(static_cast<size_t>(view.uint7_stride));
        q_u7 = ctx.q_u8.data();
    }
    u7::quantize_u7_per_dim(q_ptr, D, view.uint7_stride, view.uint7_min, view.uint7_inv_scale, q_u7);

    if (params.term_eps >= 0.0f) {
        dispatchStride<true>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
    } else {
        dispatchStride<false>(view, q_u7, q_ptr, params, ctx, out_ids, out_dists);
    }
}

} // namespace

void searchUint7(const Uint7IndexView& view, const float* query, int dim, const SearchParameters& params,
                 SearchContext& ctx, uint32_t* out_ids, float* out_dists) {
    if (!view.graph || !view.uint7_codes || view.uint7_stride <= 0) return;
    std::shared_lock<std::shared_mutex> lock(view.graph->mutex());
    searchUint7Unlocked(view, query, dim, params, ctx, out_ids, out_dists);
}

void searchBatchUint7(const Uint7IndexView& view, const float* queries, int nq, int dim, const SearchParameters& params,
                      int n_threads, uint32_t* out_ids, float* out_dists) {
    if (nq <= 0 || !view.graph || !view.uint7_codes || view.uint7_stride <= 0) return;
    std::shared_lock<std::shared_mutex> lock(view.graph->mutex());
    const int k_out = (params.k > 0) ? params.k : 1;
    int nt = n_threads;
    if (nt <= 0) nt = view.n_threads_default;
#ifdef _OPENMP
    if (nt <= 0) nt = omp_get_max_threads();
#else
    if (nt <= 0) nt = 1;
#endif
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) if (nq >= 4)
#endif
    {
        SearchContext tl_ctx;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
        for (int i = 0; i < nq; ++i) {
            const float* q = queries + static_cast<size_t>(i) * static_cast<size_t>(dim);
            uint32_t* o_ids = out_ids ? (out_ids + static_cast<size_t>(i) * static_cast<size_t>(k_out)) : nullptr;
            float* o_dists = out_dists ? (out_dists + static_cast<size_t>(i) * static_cast<size_t>(k_out)) : nullptr;
            searchUint7Unlocked(view, q, dim, params, tl_ctx, o_ids, o_dists);
        }
    }
}

} // namespace ArcFlare::detail
