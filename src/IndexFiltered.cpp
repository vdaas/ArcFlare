// src/IndexFiltered.cpp
// Cold-split 3-Regime Selectivity-Adaptive Filtered Search for ArcFlareIndex and BinaryIndex.
// Separated into its own translation unit so unfiltered hot loops incur 0.0% regression.

#include "arcflare/BinaryIndex.hpp"
#include "arcflare/Filter.hpp"
#include "arcflare/HammingSIMD.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/unordered_dense.h"
#include "IndexInternal.hpp"
#include "IndexSearchInternal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <shared_mutex>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ArcFlare {

namespace {

inline void writeEmptyDense(int k_out, uint32_t* out_ids, float* out_dists) noexcept {
    if (!out_ids || k_out <= 0) return;
    for (int i = 0; i < k_out; ++i) {
        out_ids[i] = UINT32_MAX;
        if (out_dists) out_dists[i] = std::numeric_limits<float>::max();
    }
}

inline int writeEmptyBinary(int k_out, int64_t* out_ids, uint32_t* out_dists) noexcept {
    if (!out_ids || k_out <= 0) return 0;
    for (int i = 0; i < k_out; ++i) {
        out_ids[i] = -1;
        if (out_dists) out_dists[i] = UINT32_MAX;
    }
    return 0;
}

// Materialize FilterView into internal-ID bitset `scratch.allow_words` fused with `~tomb_bits`.
// Used for N <= 65536, Callback, or large IdList. Returns exact |S_live|.
size_t buildInternalAllowBitset(const FilterView& filter, size_t N, const uint64_t* tomb_bits,
                                const std::vector<uint32_t>& id_to_ext, FilteredSearchScratch& scratch,
                                const std::vector<uint32_t>* ext_to_int = nullptr) {
    const size_t n_words = (N + 63u) >> 6;
    if (n_words == 0) return 0;
    scratch.allow_words.resize(n_words);

    if (filter.empty()) {
        return fuseAllowAndNotTomb(nullptr, tomb_bits, scratch.allow_words.data(), N, false);
    }

    const bool map_ext = (filter.scope == FilterScope::External) && !id_to_ext.empty();

    if (filter.mode == FilterView::Mode::Bitmask) {
        const auto* src_bits = static_cast<const uint64_t*>(filter.ptr);
        const size_t src_nbits = filter.count;
        if (!map_ext) {
            if (src_nbits >= N) {
                return fuseAllowAndNotTomb(src_bits, tomb_bits, scratch.allow_words.data(), N, filter.invert);
            }
            scratch.ext_words.assign(n_words, 0ULL);
            const size_t copy_words = (src_nbits + 63u) >> 6;
            if (src_bits && copy_words > 0) {
                std::memcpy(scratch.ext_words.data(), src_bits, copy_words * sizeof(uint64_t));
                const size_t tail = src_nbits & 63u;
                if (tail != 0) scratch.ext_words[copy_words - 1] &= ((1ULL << tail) - 1ULL);
            }
            return fuseAllowAndNotTomb(scratch.ext_words.data(), tomb_bits, scratch.allow_words.data(), N,
                                       filter.invert);
        }
        scratch.ext_words.assign(n_words, 0ULL);
        for (size_t i = 0; i < N; ++i) {
            const uint32_t ext_id = (i < id_to_ext.size()) ? id_to_ext[i] : static_cast<uint32_t>(i);
            if (testBit(src_bits, src_nbits, ext_id)) {
                scratch.ext_words[i >> 6] |= (1ULL << (i & 63u));
            }
        }
        return fuseAllowAndNotTomb(scratch.ext_words.data(), tomb_bits, scratch.allow_words.data(), N, filter.invert);
    }

    if (filter.mode == FilterView::Mode::IdList) {
        const auto* ids = static_cast<const uint32_t*>(filter.ptr);
        const size_t n_ids = filter.count;
        scratch.ext_words.assign(n_words, 0ULL);
        if (!map_ext) {
            for (size_t i = 0; i < n_ids; ++i) {
                const uint32_t id = ids[i];
                if (static_cast<size_t>(id) < N) scratch.ext_words[id >> 6] |= (1ULL << (id & 63u));
            }
        } else if (ext_to_int && !ext_to_int->empty()) {
            const size_t ext_sz = ext_to_int->size();
            for (size_t i = 0; i < n_ids; ++i) {
                const uint32_t raw_id = ids[i];
                const uint32_t iid = (raw_id < ext_sz) ? (*ext_to_int)[raw_id] : UINT32_MAX;
                if (iid < N) scratch.ext_words[iid >> 6] |= (1ULL << (iid & 63u));
            }
        } else {
            ankerl::unordered_dense::set<uint32_t> id_set;
            id_set.reserve(n_ids);
            for (size_t i = 0; i < n_ids; ++i) id_set.insert(ids[i]);
            for (size_t i = 0; i < N; ++i) {
                const uint32_t ext_id = (i < id_to_ext.size()) ? id_to_ext[i] : static_cast<uint32_t>(i);
                if (id_set.contains(ext_id)) scratch.ext_words[i >> 6] |= (1ULL << (i & 63u));
            }
        }
        return fuseAllowAndNotTomb(scratch.ext_words.data(), tomb_bits, scratch.allow_words.data(), N, filter.invert);
    }

    // Callback mode
    scratch.ext_words.assign(n_words, 0ULL);
    if (filter.callback) {
        for (size_t i = 0; i < N; ++i) {
            const uint32_t qid = (map_ext && i < id_to_ext.size()) ? id_to_ext[i] : static_cast<uint32_t>(i);
            if (filter.callback(filter.ptr, qid)) scratch.ext_words[i >> 6] |= (1ULL << (i & 63u));
        }
    }
    return fuseAllowAndNotTomb(scratch.ext_words.data(), tomb_bits, scratch.allow_words.data(), N, filter.invert);
}

enum class FilterRoutingMode : uint8_t {
    ExactScan = 1,
    TwoHopGraph = 2,
    InlineGraph = 3,
};

inline FilterRoutingMode chooseRegime(size_t s_live, size_t n_live, int k_out) noexcept {
    const size_t exact_thresh = std::max<size_t>(4096u, 4u * static_cast<size_t>(k_out));
    if (s_live <= static_cast<size_t>(k_out) || s_live <= exact_thresh) return FilterRoutingMode::ExactScan;
    const double sel = (n_live > 0) ? (static_cast<double>(s_live) / static_cast<double>(n_live)) : 0.0;
    if (sel < 0.015) return FilterRoutingMode::ExactScan;
    if (sel < 0.55) return FilterRoutingMode::TwoHopGraph;
    return FilterRoutingMode::InlineGraph;
}

struct VisDirtyGuard {
    size_t vis_words;
    SearchContext& ctx;
    bool& vis_spilled;
    ~VisDirtyGuard() {
        if (vis_spilled) clear_dirty_vis_bitset(vis_words, ctx.vis, ctx.vis_dirty);
    }
};

} // namespace

template <int STRIDE, bool COLOC, class TestPassFn>
void ArcFlareIndex::searchFilteredSq4uImpl(const float* query, int dim, int regime_i, size_t s_live, double sel,
                                           const SearchParameters& params, SearchContext& ctx,
                                           FilteredSearchScratch& scratch, const TestPassFn& test_pass,
                                           bool on_the_fly_bitmask, const uint64_t* allow, bool map_ext,
                                           uint32_t* out_ids, float* out_dists, const uint32_t* seed_ids,
                                           size_t n_seed_ids, const uint64_t* pf_sig_base) const {
    const FilterRoutingMode regime = static_cast<FilterRoutingMode>(regime_i);
    const size_t N = graph_->size();
    const int k_out = (params.k > 0) ? params.k : 1;
    const int base_ef = (params.ef > 0) ? params.ef : std::max(64, k_out);
    const int D = prop_.dimension;
    const int use_dim = (dim > 0 && dim < D) ? dim : D;
    const bool use_ip = is_angular_ || is_inner_product_;
    const bool has_raw = !raw_flat_.empty();
    const uint16_t* __restrict__ raw_base = has_raw ? raw_flat_.data() : nullptr;

    int32_t sq4u_qq2 = 0;
    prepareSq4uQueryFloat(query, ctx.q_sq4u, sq4u_qq2);
    const float sq4u_h2 = (sq4u_step_ * 0.5f) * (sq4u_step_ * 0.5f);
    const Sq4uEvalCtx<STRIDE> ec(ctx.q_sq4u.data(), sq4u_qq2, sq4u_step_, sq4u_h2, 0.0);

    const uint8_t* __restrict__ sq4u_base = sq4u_rec_.data();
    const uint8_t* __restrict__ coloc_base = COLOC ? sq4u_nbr_blocks_.data() : nullptr;
    const uint32_t* __restrict__ edge_ids = graph_->edgeIdsData();
    const bool has_ovf = graph_->hasAnyOverflow();
    const uint32_t* __restrict__ id_ext_p = (map_ext && !id_to_external_.empty()) ? id_to_external_.data() : nullptr;
    const size_t id_ext_n = id_ext_p ? id_to_external_.size() : 0;

    ctx.vis_ht.reset(2048, N);
    const size_t vis_words = (N + 63u) >> 6;
    bool vis_spilled = false;
    VisDirtyGuard vis_guard{vis_words, ctx, vis_spilled};

    auto is_vis = [&](uint32_t id) noexcept -> bool {
        if (!vis_spilled) return ctx.vis_ht.contains(id);
        return ((ctx.vis[id >> 6] >> (id & 63u)) & 1ULL) != 0ULL;
    };
    auto check_and_mark_vis = [&](uint32_t id) noexcept -> bool {
        if (!vis_spilled) {
            if (ctx.vis_ht.can_fit(1)) return ctx.vis_ht.check_and_mark(id);
            ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
            vis_spilled = true;
        }
        const uint64_t w = id >> 6;
        const uint64_t m = 1ULL << (id & 63u);
        if ((ctx.vis[w] & m) != 0ULL) return true;
        ctx.vis[w] |= m;
        ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63u);
        return false;
    };

    constexpr int kRecCl = (STRIDE + 63) / 64;
    constexpr int kPfCap1T = 12;
    auto pf_node = [&](uint32_t nid) __attribute__((always_inline)) {
        graph_->prefetchNeighborsFull(nid);
        if constexpr (COLOC) {
            const uint8_t* pb = coloc_base + graph_->edgeOffset(nid) * static_cast<size_t>(STRIDE);
            const size_t nbytes = std::min<size_t>(graph_->neighborCount(nid) * static_cast<size_t>(STRIDE), 512);
            for (size_t off = 0; off < nbytes; off += 64) af_pf_l1(pb + off);
        }
    };

    auto rerank_and_write = [&](const IntBeamPool& pool) {
        const int pool_sz = pool.size_;
        const int rr_n = std::min(pool_sz, std::max(params.rerank_n, k_out * 4));
        auto& rr = scratch.match_res;
        rr.resize(static_cast<size_t>(rr_n));
        if (has_raw) {
            const size_t d_sz = static_cast<size_t>(D);
            int i = 0;
            for (; i + 4 <= rr_n; i += 4) {
                const uint32_t id0 = IntBeamPool::rawid(pool.ids_[i]);
                const uint32_t id1 = IntBeamPool::rawid(pool.ids_[i + 1]);
                const uint32_t id2 = IntBeamPool::rawid(pool.ids_[i + 2]);
                const uint32_t id3 = IntBeamPool::rawid(pool.ids_[i + 3]);
                const uint16_t* r0 = raw_base + static_cast<size_t>(id0) * d_sz;
                const uint16_t* r1 = raw_base + static_cast<size_t>(id1) * d_sz;
                const uint16_t* r2 = raw_base + static_cast<size_t>(id2) * d_sz;
                const uint16_t* r3 = raw_base + static_cast<size_t>(id3) * d_sz;
                float d4[4];
                if (use_ip) {
                    ip_f32_fp16_4x(query, r0, r1, r2, r3, use_dim, d4);
                    d4[0] = 1.0f - d4[0];
                    d4[1] = 1.0f - d4[1];
                    d4[2] = 1.0f - d4[2];
                    d4[3] = 1.0f - d4[3];
                } else {
                    l2_sq_f32_fp16_4x(query, r0, r1, r2, r3, use_dim, d4);
                }
                rr[static_cast<size_t>(i)] = {d4[0], id0};
                rr[static_cast<size_t>(i + 1)] = {d4[1], id1};
                rr[static_cast<size_t>(i + 2)] = {d4[2], id2};
                rr[static_cast<size_t>(i + 3)] = {d4[3], id3};
            }
            for (; i < rr_n; ++i) {
                const uint32_t id = IntBeamPool::rawid(pool.ids_[i]);
                const uint16_t* row = raw_base + static_cast<size_t>(id) * d_sz;
                const float d =
                    use_ip ? (1.0f - ip_f32_fp16(query, row, use_dim)) : l2_sq_f32_fp16(query, row, use_dim);
                rr[static_cast<size_t>(i)] = {d, id};
            }
        } else {
            for (int i = 0; i < rr_n; ++i) {
                const uint32_t id = IntBeamPool::rawid(pool.ids_[i]);
                rr[static_cast<size_t>(i)] = {evalExactStoreDist(query, id, nullptr), id};
            }
        }
        const int got = std::min(k_out, rr_n);
        if (got > 0) {
            std::partial_sort(rr.begin(), rr.begin() + got, rr.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        const bool has_ext = !id_to_external_.empty();
        const size_t ext_n = id_to_external_.size();
        for (int i = 0; i < got; ++i) {
            const uint32_t iid = rr[static_cast<size_t>(i)].second;
            out_ids[i] = (has_ext && iid < ext_n) ? id_to_external_[iid] : iid;
            if (out_dists) out_dists[i] = rr[static_cast<size_t>(i)].first;
        }
        for (int i = got; i < k_out; ++i) {
            out_ids[i] = UINT32_MAX;
            if (out_dists) out_dists[i] = std::numeric_limits<float>::max();
        }
    };

    if (regime == FilterRoutingMode::InlineGraph) {
        const int ef_eff = std::max(base_ef, k_out);
        ctx.ilp.reset(ef_eff);

        auto seed_pass_only = [&](uint32_t id) {
            if (id >= N || graph_->isTombstone(id)) return;
            if (test_pass(id)) {
                if (!check_and_mark_vis(id)) {
                    const int32_t s = sq4u::S_kernel(sq4u_base + static_cast<size_t>(id) * STRIDE, ec.uq, STRIDE);
                    ctx.ilp.insert(id, s);
                }
            }
        };

        if (params.hnsw_seed && !hnsw_upper_.empty()) {
            uint32_t seed_id = HnswUpper::kNone;
            int32_t seed_score = 0;
            if (!upper_sq4u_codes_.empty()) {
                const auto ri = sq4u_descend_dense_i32<STRIDE>(hnsw_upper_, upper_sq4u_codes_.data(), ec);
                seed_id = ri.id;
                seed_score = ri.score;
            } else {
                const auto desc = hnsw_upper_.descend(
                    [&](uint32_t id) {
                        return ec.i32_to_dist1(
                            sq4u::S_kernel(sq4u_base + static_cast<size_t>(id) * STRIDE, ec.uq, STRIDE));
                    },
                    [&](uint32_t id) { return id < N && !graph_->isTombstone(id); });
                seed_id = desc.id;
                if (seed_id < N) {
                    seed_score = sq4u::S_kernel(sq4u_base + static_cast<size_t>(seed_id) * STRIDE, ec.uq, STRIDE);
                }
            }
            if (seed_id < N && !graph_->isTombstone(seed_id)) {
                if (test_pass(seed_id)) {
                    if (!check_and_mark_vis(seed_id)) ctx.ilp.insert(seed_id, seed_score);
                } else {
                    const uint32_t off = graph_->edgeOffset(seed_id);
                    const uint32_t deg = graph_->neighborCount(seed_id);
                    for (uint32_t j = 0; j < deg; ++j) seed_pass_only(edge_ids[off + j]);
                }
            }
        }
        for (uint32_t ep : entry_points_) seed_pass_only(ep);
        if (seed_ids && n_seed_ids > 0) {
            const size_t stride = std::max<size_t>(1u, n_seed_ids / 16u);
            for (size_t i = 0; i < n_seed_ids && ctx.ilp.size_ < 16; i += stride) seed_pass_only(seed_ids[i]);
        }
        if (ctx.ilp.size_ == 0) {
            const size_t stride = std::max<size_t>(1u, N / 64u);
            for (size_t i = 0; i < N && ctx.ilp.size_ < 4; i += stride) seed_pass_only(static_cast<uint32_t>(i));
        }

        uint32_t unvis_ids[129];
        const uint8_t* unvis_ptrs[129];
        const bool pf2hop_active = params.pf2hop;
        const bool dram_noncoloc = (!COLOC) && (sq4u_rec_.size() > (32ULL << 20));
        constexpr int kMultiPop = (STRIDE <= 64) ? 4 : 3;

        while (ctx.ilp.has_next()) {
            if constexpr (!COLOC) {
                if (dram_noncoloc && ctx.ilp.size_ >= 4) {
                    uint32_t x_mp[kMultiPop];
                    int m = 0;
                    while (m < kMultiPop && ctx.ilp.has_next()) x_mp[m++] = ctx.ilp.pop();
                    if (ctx.ilp.cur_ < ctx.ilp.size_) {
                        const uint32_t nxt = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]);
                        pf_node(nxt);
                        if (pf2hop_active) {
                            const int64_t nxt2 = ctx.ilp.next_unchecked_after(ctx.ilp.cur_ + 1);
                            if (nxt2 >= 0) pf_node(static_cast<uint32_t>(nxt2));
                        }
                    }
                    for (int b = 0; b < m; ++b) graph_->prefetchNeighborsFull(x_mp[b]);
                    uint32_t mp_ids[257];
                    const uint8_t* mp_ptrs[257];
                    constexpr int kPfCapMp = 24;
                    int mp_cnt = 0;
                    for (int b = 0; b < m; ++b) {
                        const uint32_t bx = x_mp[b];
                        const uint32_t off = graph_->edgeOffset(bx);
                        const uint32_t deg = graph_->neighborCount(bx);
                        const uint32_t* __restrict__ nbr_ids = edge_ids + off;
                        if (mp_cnt + static_cast<int>(deg) > 256) {
                            sq4u_score_unvis_lp<STRIDE, kPfCapMp, true, IntBeamPool, false>(ec, mp_ids, mp_ptrs, mp_cnt,
                                                                                            ctx.ilp);
                            mp_cnt = 0;
                        }
                        for (uint32_t j = 0; j < deg; ++j) {
                            if (pf_sig_base && j + 8 < deg) {
                                const uint32_t pid = nbr_ids[j + 8];
                                if (pid < N) __builtin_prefetch(pf_sig_base + pid, 0, 1);
                            } else if (id_ext_p && on_the_fly_bitmask && j + 8 < deg) {
                                const uint32_t pid = nbr_ids[j + 8];
                                if (pid < id_ext_n) __builtin_prefetch(id_ext_p + pid, 0, 1);
                            }
                            const uint32_t nb = nbr_ids[j];
                            if (nb >= N || graph_->isTombstone(nb) || !test_pass(nb)) continue;
                            if (check_and_mark_vis(nb)) continue;
                            const uint8_t* vp = sq4u_base + static_cast<size_t>(nb) * static_cast<size_t>(STRIDE);
                            if (mp_cnt < kPfCapMp) {
                                for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                            }
                            mp_ids[mp_cnt] = nb;
                            mp_ptrs[mp_cnt] = vp;
                            ++mp_cnt;
                            if (mp_cnt == 256) {
                                sq4u_score_unvis_lp<STRIDE, kPfCapMp, true, IntBeamPool, false>(ec, mp_ids, mp_ptrs,
                                                                                                mp_cnt, ctx.ilp);
                                mp_cnt = 0;
                            }
                        }
                    }
                    if (mp_cnt > 0) {
                        sq4u_score_unvis_lp<STRIDE, kPfCapMp, true, IntBeamPool, false>(ec, mp_ids, mp_ptrs, mp_cnt,
                                                                                        ctx.ilp);
                    }
                    continue;
                }
            }
            const uint32_t x = ctx.ilp.pop();
            if (ctx.ilp.cur_ < ctx.ilp.size_) {
                const uint32_t nxt = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]);
                pf_node(nxt);
                if (pf2hop_active) {
                    const int64_t nxt2 = ctx.ilp.next_unchecked_after(ctx.ilp.cur_ + 1);
                    if (nxt2 >= 0) pf_node(static_cast<uint32_t>(nxt2));
                }
            }

            const uint32_t off = graph_->edgeOffset(x);
            const uint32_t deg = graph_->neighborCount(x);
            const uint32_t* __restrict__ nbr_ids = edge_ids + off;
            const uint8_t* __restrict__ u_blk =
                COLOC ? (coloc_base + static_cast<size_t>(off) * static_cast<size_t>(STRIDE)) : nullptr;

            int total_unvis = 0;
            for (uint32_t c_start = 0; c_start < deg; c_start += 128u) {
                const uint32_t c_end = std::min<uint32_t>(deg, c_start + 128u);
                int unvis_cnt = 0;
                for (uint32_t j = c_start; j < c_end; ++j) {
                    if (pf_sig_base && j + 8 < c_end) {
                        const uint32_t pid = nbr_ids[j + 8];
                        if (pid < N) __builtin_prefetch(pf_sig_base + pid, 0, 1);
                    } else if (id_ext_p && on_the_fly_bitmask && j + 8 < c_end) {
                        const uint32_t pid = nbr_ids[j + 8];
                        if (pid < id_ext_n) __builtin_prefetch(id_ext_p + pid, 0, 1);
                    }
                    const uint32_t nb = nbr_ids[j];
                    if (nb >= N || graph_->isTombstone(nb) || !test_pass(nb)) continue;
                    if (check_and_mark_vis(nb)) continue;
                    const uint8_t* vp = COLOC ? (u_blk + static_cast<size_t>(j) * static_cast<size_t>(STRIDE))
                                              : (sq4u_base + static_cast<size_t>(nb) * static_cast<size_t>(STRIDE));
                    if constexpr (!COLOC) {
                        if (unvis_cnt < kPfCap1T) {
                            for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                        }
                    }
                    unvis_ids[unvis_cnt] = nb;
                    unvis_ptrs[unvis_cnt] = vp;
                    ++unvis_cnt;
                }
                total_unvis += unvis_cnt;
                sq4u_score_unvis_lp<STRIDE, COLOC ? 0 : kPfCap1T, true, IntBeamPool, false>(ec, unvis_ids, unvis_ptrs,
                                                                                            unvis_cnt, ctx.ilp);
            }

            if (has_ovf) {
                int unvis_cnt = 0;
                for (uint32_t nb : graph_->getOverflow(x)) {
                    if (nb >= N || graph_->isTombstone(nb) || !test_pass(nb)) continue;
                    if (check_and_mark_vis(nb)) continue;
                    const uint8_t* vp = sq4u_base + static_cast<size_t>(nb) * static_cast<size_t>(STRIDE);
                    if (unvis_cnt < kPfCap1T) {
                        for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                    }
                    unvis_ids[unvis_cnt] = nb;
                    unvis_ptrs[unvis_cnt] = vp;
                    ++unvis_cnt;
                    if (unvis_cnt == 128) {
                        total_unvis += unvis_cnt;
                        sq4u_score_unvis_lp<STRIDE, kPfCap1T, true, IntBeamPool, false>(ec, unvis_ids, unvis_ptrs,
                                                                                        unvis_cnt, ctx.ilp);
                        unvis_cnt = 0;
                    }
                }
                if (unvis_cnt > 0) {
                    total_unvis += unvis_cnt;
                    sq4u_score_unvis_lp<STRIDE, kPfCap1T, true, IntBeamPool, false>(ec, unvis_ids, unvis_ptrs,
                                                                                    unvis_cnt, ctx.ilp);
                }
            }

            // Lightweight 2-hop pocket rescue only if trapped with underfilled beam
            if (total_unvis == 0 && ctx.ilp.size_ < k_out && !ctx.ilp.has_next()) {
                int bridges_tried = 0;
                int unvis_cnt = 0;
                for (uint32_t j = 0; j < deg && bridges_tried < 4 && unvis_cnt < 64; ++j) {
                    const uint32_t br = nbr_ids[j];
                    if (br >= N || graph_->isTombstone(br) || test_pass(br)) continue;
                    ++bridges_tried;
                    const uint32_t boff = graph_->edgeOffset(br);
                    const uint32_t bdeg = graph_->neighborCount(br);
                    for (uint32_t bj = 0; bj < bdeg && unvis_cnt < 64; ++bj) {
                        const uint32_t g = edge_ids[boff + bj];
                        if (g >= N || graph_->isTombstone(g) || !test_pass(g)) continue;
                        if (check_and_mark_vis(g)) continue;
                        unvis_ids[unvis_cnt] = g;
                        unvis_ptrs[unvis_cnt] = sq4u_base + static_cast<size_t>(g) * static_cast<size_t>(STRIDE);
                        ++unvis_cnt;
                    }
                }
                if (unvis_cnt > 0) {
                    sq4u_score_unvis_lp<STRIDE, kPfCap1T, true, IntBeamPool, false>(ec, unvis_ids, unvis_ptrs,
                                                                                    unvis_cnt, ctx.ilp);
                }
            }
        }

        if (ctx.ilp.size_ < k_out) {
            if (seed_ids && n_seed_ids > 0) {
                for (size_t i = 0; i < n_seed_ids; ++i) {
                    const uint32_t id = seed_ids[i];
                    if (id < N && !graph_->isTombstone(id) && !is_vis(id) && test_pass(id)) {
                        const int32_t s = sq4u::S_kernel(sq4u_base + static_cast<size_t>(id) * STRIDE, ec.uq, STRIDE);
                        ctx.ilp.insert(id, s);
                    }
                }
            } else if (!on_the_fly_bitmask && allow) {
                for (size_t wi = 0; wi < vis_words; ++wi) {
                    uint64_t w = allow[wi];
                    while (w != 0) {
                        const uint32_t bit = static_cast<uint32_t>(std::countr_zero(w));
                        w &= (w - 1ULL);
                        const uint32_t id = static_cast<uint32_t>(wi << 6) + bit;
                        if (id < N && !is_vis(id)) {
                            const int32_t s =
                                sq4u::S_kernel(sq4u_base + static_cast<size_t>(id) * STRIDE, ec.uq, STRIDE);
                            ctx.ilp.insert(id, s);
                        }
                    }
                }
            } else {
                for (size_t i = 0; i < N; ++i) {
                    const uint32_t id = static_cast<uint32_t>(i);
                    if (!graph_->isTombstone(id) && test_pass(id) && !is_vis(id)) {
                        const int32_t s = sq4u::S_kernel(sq4u_base + static_cast<size_t>(id) * STRIDE, ec.uq, STRIDE);
                        ctx.ilp.insert(id, s);
                    }
                }
            }
        }
        rerank_and_write(ctx.ilp);
        return;
    }

    // Regime B (TwoHopGraph): Dual IntBeamPool (ctx.ilp nav + tl_match_ilp passing) + SIMD 8-way SQ4U
    const int ef_match = std::max(base_ef, k_out);
    const int ef_nav = std::clamp<int>(
        static_cast<int>(static_cast<double>(base_ef) * std::min(3.0, 1.0 / std::sqrt(std::max(sel, 0.01)))), ef_match,
        std::min<int>(static_cast<int>(std::max<size_t>(s_live, static_cast<size_t>(ef_match))), 1024));

    ctx.ilp.reset(ef_nav);
    thread_local IntBeamPool tl_match_ilp;
    tl_match_ilp.reset(ef_match);
    scratch.prepareBridgeSeen();

    auto seed_dual = [&](uint32_t id) {
        if (id >= N || graph_->isTombstone(id)) return;
        const bool pass = test_pass(id);
        if (check_and_mark_vis(id)) return;
        const int32_t s = sq4u::S_kernel(sq4u_base + static_cast<size_t>(id) * STRIDE, ec.uq, STRIDE);
        ctx.ilp.insert(id, s);
        if (pass) tl_match_ilp.insert(id, s);
    };

    if (params.hnsw_seed && !hnsw_upper_.empty()) {
        if (!upper_sq4u_codes_.empty()) {
            const auto ri = sq4u_descend_dense_i32<STRIDE>(hnsw_upper_, upper_sq4u_codes_.data(), ec);
            if (ri.id < N && !graph_->isTombstone(ri.id) && !check_and_mark_vis(ri.id)) {
                ctx.ilp.insert(ri.id, ri.score);
                if (test_pass(ri.id)) tl_match_ilp.insert(ri.id, ri.score);
            }
        } else {
            const auto desc = hnsw_upper_.descend(
                [&](uint32_t id) {
                    return ec.i32_to_dist1(sq4u::S_kernel(sq4u_base + static_cast<size_t>(id) * STRIDE, ec.uq, STRIDE));
                },
                [&](uint32_t id) { return id < N && !graph_->isTombstone(id); });
            if (desc.id < N) seed_dual(desc.id);
        }
    }
    for (uint32_t ep : entry_points_) seed_dual(ep);
    if (seed_ids && n_seed_ids > 0) {
        const size_t stride = std::max<size_t>(1u, n_seed_ids / 16u);
        for (size_t i = 0; i < n_seed_ids && tl_match_ilp.size_ < 16; i += stride) seed_dual(seed_ids[i]);
    }

    if (tl_match_ilp.size_ < 8) {
        const size_t stride = std::max<size_t>(1u, N / 64u);
        size_t seeded = 0;
        for (size_t i = 0; i < N && seeded < 16u; i += stride) {
            const uint32_t iid = static_cast<uint32_t>(i);
            if (!graph_->isTombstone(iid) && test_pass(iid)) {
                seed_dual(iid);
                ++seeded;
            }
        }
    }

    auto score_into_dual = [&](const uint32_t* u_ids, const uint8_t* const* u_ptrs, int u_cnt, bool also_match) {
        if (u_cnt <= 0) return;
        int ui = 0;
        int32_t m_thr = (also_match && tl_match_ilp.size_ == tl_match_ilp.capacity_)
                            ? tl_match_ilp.dists_[tl_match_ilp.size_ - 1]
                            : std::numeric_limits<int32_t>::max();
        int32_t n_thr = (ctx.ilp.size_ == ctx.ilp.capacity_) ? ctx.ilp.dists_[ctx.ilp.size_ - 1]
                                                             : std::numeric_limits<int32_t>::max();
#if defined(__AVX512BW__) || defined(__AVX2__)
        for (; ui + 8 <= u_cnt; ui += 8) {
            if (ui + 8 < u_cnt) {
                const int pf_end = std::min(u_cnt, ui + 16);
                for (int pi = ui + 8; pi < pf_end; ++pi) {
                    const uint8_t* vp = u_ptrs[pi];
                    for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                }
            }
            const __m256i vs8 = ec.eval8_ptrs_i32(u_ptrs, ui);
            alignas(32) int32_t s8[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
            const int32_t thr = also_match ? std::max(m_thr, n_thr) : n_thr;
            int mask =
                (thr == std::numeric_limits<int32_t>::max()) ? 0xFF : af_cmpgt_i32_mask8(_mm256_set1_epi32(thr), vs8);
            while (mask) {
                const int idx = std::countr_zero(static_cast<unsigned>(mask));
                mask &= mask - 1;
                const uint32_t id = u_ids[ui + idx];
                const int32_t sv = s8[idx];
                if (also_match && sv < m_thr && tl_match_ilp.insert(id, sv)) {
                    m_thr = (tl_match_ilp.size_ == tl_match_ilp.capacity_) ? tl_match_ilp.dists_[tl_match_ilp.size_ - 1]
                                                                           : std::numeric_limits<int32_t>::max();
                }
                if (sv < n_thr && ctx.ilp.insert(id, sv)) {
                    n_thr = (ctx.ilp.size_ == ctx.ilp.capacity_) ? ctx.ilp.dists_[ctx.ilp.size_ - 1]
                                                                 : std::numeric_limits<int32_t>::max();
                }
            }
        }
#endif
        for (; ui < u_cnt; ++ui) {
            const uint32_t id = u_ids[ui];
            const int32_t sv = sq4u::S_kernel(u_ptrs[ui], ec.uq, STRIDE);
            if (also_match && sv < m_thr && tl_match_ilp.insert(id, sv)) {
                m_thr = (tl_match_ilp.size_ == tl_match_ilp.capacity_) ? tl_match_ilp.dists_[tl_match_ilp.size_ - 1]
                                                                       : std::numeric_limits<int32_t>::max();
            }
            if (sv < n_thr && ctx.ilp.insert(id, sv)) {
                n_thr = (ctx.ilp.size_ == ctx.ilp.capacity_) ? ctx.ilp.dists_[ctx.ilp.size_ - 1]
                                                             : std::numeric_limits<int32_t>::max();
            }
        }
    };

    uint32_t unvis_ids[260];
    const uint8_t* unvis_ptrs[260];
    uint32_t bridges[64];
    const uint8_t* bridge_ptrs[64];
    const int max_two_hop_parents = 6;
    const size_t max_expansions = static_cast<size_t>(ef_nav) * 6u;
    size_t expansions = 0;

    while (ctx.ilp.has_next() && expansions < max_expansions) {
        const int32_t dx = ctx.ilp.dists_[ctx.ilp.cur_];
        if (tl_match_ilp.size_ >= ef_match && dx > tl_match_ilp.dists_[ef_match - 1]) break;
        const uint32_t x = ctx.ilp.pop();
        ++expansions;
        if (ctx.ilp.cur_ < ctx.ilp.size_) pf_node(IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]));

        const uint32_t off = graph_->edgeOffset(x);
        const uint32_t deg = graph_->neighborCount(x);
        const uint32_t* __restrict__ nbr_ids = edge_ids + off;
        const uint8_t* __restrict__ u_blk =
            COLOC ? (coloc_base + static_cast<size_t>(off) * static_cast<size_t>(STRIDE)) : nullptr;

        int unvis_cnt = 0;
        int b_cnt = 0;
        auto inspect_1hop = [&](uint32_t nb, const uint8_t* vp) {
            if (nb >= N || graph_->isTombstone(nb)) return;
            if (test_pass(nb)) {
                if (!check_and_mark_vis(nb) && unvis_cnt < 256) {
                    if (unvis_cnt < kPfCap1T) {
                        for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                    }
                    unvis_ids[unvis_cnt] = nb;
                    unvis_ptrs[unvis_cnt] = vp;
                    ++unvis_cnt;
                }
            } else if (b_cnt < max_two_hop_parents && !scratch.bridge_vis.checkAndMark(nb)) {
                bridges[b_cnt++] = nb;
            }
        };

        for (uint32_t j = 0; j < deg; ++j) {
            if (pf_sig_base && j + 8 < deg) {
                const uint32_t pid = nbr_ids[j + 8];
                if (pid < N) __builtin_prefetch(pf_sig_base + pid, 0, 1);
            } else if (id_ext_p && on_the_fly_bitmask && j + 8 < deg) {
                const uint32_t pid = nbr_ids[j + 8];
                if (pid < id_ext_n) __builtin_prefetch(id_ext_p + pid, 0, 1);
            }
            const uint32_t nb = nbr_ids[j];
            const uint8_t* vp = COLOC
                                    ? (u_blk + static_cast<size_t>(j) * static_cast<size_t>(STRIDE))
                                    : (sq4u_base + static_cast<size_t>(nb < N ? nb : 0) * static_cast<size_t>(STRIDE));
            inspect_1hop(nb, vp);
        }
        if (has_ovf) {
            for (uint32_t nb : graph_->getOverflow(x)) {
                const uint8_t* vp = sq4u_base + static_cast<size_t>(nb < N ? nb : 0) * static_cast<size_t>(STRIDE);
                inspect_1hop(nb, vp);
            }
        }

        const int pass_1hop = unvis_cnt;
        if (b_cnt > 0 && (pass_1hop < 4 || pass_1hop * 2 < static_cast<int>(deg))) {
            for (int bi = 0; bi < b_cnt; ++bi) graph_->prefetchAdjacency(bridges[bi]);
            const int two_hop_cap = std::min<int>(256, std::max(16, static_cast<int>(deg) * 2));
            for (int bi = 0; bi < b_cnt && unvis_cnt < two_hop_cap; ++bi) {
                const uint32_t br = bridges[bi];
                const uint32_t boff = graph_->edgeOffset(br);
                const uint32_t bdeg = graph_->neighborCount(br);
                for (uint32_t j = 0; j < bdeg && unvis_cnt < two_hop_cap; ++j) {
                    const uint32_t g = edge_ids[boff + j];
                    if (g < N && !graph_->isTombstone(g) && test_pass(g) && !check_and_mark_vis(g)) {
                        const uint8_t* vp = sq4u_base + static_cast<size_t>(g) * static_cast<size_t>(STRIDE);
                        if (unvis_cnt < kPfCap1T) {
                            for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                        }
                        unvis_ids[unvis_cnt] = g;
                        unvis_ptrs[unvis_cnt] = vp;
                        ++unvis_cnt;
                    }
                }
            }
        }

        score_into_dual(unvis_ids, unvis_ptrs, unvis_cnt, true);

        if (b_cnt > 0 && (tl_match_ilp.size_ < ef_match || pass_1hop * 4 < static_cast<int>(deg))) {
            int kept_b = 0;
            for (int bi = 0; bi < b_cnt; ++bi) {
                const uint32_t br = bridges[bi];
                if (!check_and_mark_vis(br)) {
                    const uint8_t* vp = sq4u_base + static_cast<size_t>(br) * static_cast<size_t>(STRIDE);
                    if (kept_b < kPfCap1T) {
                        for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                    }
                    bridges[kept_b] = br;
                    bridge_ptrs[kept_b] = vp;
                    ++kept_b;
                }
            }
            score_into_dual(bridges, bridge_ptrs, kept_b, false);
        }
    }

    if (tl_match_ilp.size_ < k_out) {
        if (seed_ids && n_seed_ids > 0) {
            for (size_t i = 0; i < n_seed_ids; ++i) {
                const uint32_t id = seed_ids[i];
                if (id < N && !graph_->isTombstone(id) && !is_vis(id) && test_pass(id)) {
                    const int32_t s = sq4u::S_kernel(sq4u_base + static_cast<size_t>(id) * STRIDE, ec.uq, STRIDE);
                    tl_match_ilp.insert(id, s);
                }
            }
        } else if (!on_the_fly_bitmask && allow) {
            for (size_t wi = 0; wi < vis_words; ++wi) {
                uint64_t w = allow[wi];
                while (w != 0) {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(w));
                    w &= (w - 1ULL);
                    const uint32_t id = static_cast<uint32_t>(wi << 6) + bit;
                    if (id < N && !is_vis(id)) {
                        const int32_t s = sq4u::S_kernel(sq4u_base + static_cast<size_t>(id) * STRIDE, ec.uq, STRIDE);
                        tl_match_ilp.insert(id, s);
                    }
                }
            }
        } else {
            for (size_t i = 0; i < N; ++i) {
                const uint32_t id = static_cast<uint32_t>(i);
                if (!graph_->isTombstone(id) && test_pass(id) && !is_vis(id)) {
                    const int32_t s = sq4u::S_kernel(sq4u_base + static_cast<size_t>(id) * STRIDE, ec.uq, STRIDE);
                    tl_match_ilp.insert(id, s);
                }
            }
        }
    }
    rerank_and_write(tl_match_ilp);
}

void ArcFlareIndex::ensureExtToInternal() const {
    if (id_to_external_.empty() || !ext_to_internal_mtx_) return;
    std::lock_guard<std::mutex> g(*ext_to_internal_mtx_);
    const size_t n = id_to_external_.size();
    if (!ext_to_internal_.empty() && ext_to_internal_.size() >= n) return;
    uint32_t max_ext = 0;
    for (size_t i = 0; i < n; ++i) {
        if (id_to_external_[i] > max_ext) max_ext = id_to_external_[i];
    }
    ext_to_internal_.assign(std::max<size_t>(n, static_cast<size_t>(max_ext) + 1u), UINT32_MAX);
    for (uint32_t i = 0; i < static_cast<uint32_t>(n); ++i) {
        ext_to_internal_[id_to_external_[i]] = i;
    }
}

[[gnu::noinline]] void ArcFlareIndex::searchFiltered(const float* query, int dim, const FilterView& filter,
                                                     const SearchParameters& params, SearchContext& ctx,
                                                     uint32_t* out_ids, float* out_dists) const {
    const int k_out = (params.k > 0) ? params.k : 1;
    if (!out_ids || !query || !graph_) {
        writeEmptyDense(k_out, out_ids, out_dists);
        return;
    }
    std::shared_lock<std::shared_mutex> lock(graph_->mutex());
    searchFilteredLocked(query, dim, filter, params, ctx, out_ids, out_dists);
}

void ArcFlareIndex::searchFilteredLocked(const float* query, int dim, const FilterView& filter,
                                         const SearchParameters& params, SearchContext& ctx, uint32_t* out_ids,
                                         float* out_dists) const {
    const int k_out = (params.k > 0) ? params.k : 1;
    const size_t N = graph_->size();
    const size_t n_live = graph_->activeCount();
    if (N == 0 || n_live == 0) {
        writeEmptyDense(k_out, out_ids, out_dists);
        return;
    }

    auto& scratch = ctx.ensureFilterScratch();
    const int fast_thresh = std::max(4096, 4 * k_out);
    const bool map_ext = (filter.scope == FilterScope::External) && !id_to_external_.empty();

    // 1. Direct IdList fast-path for BOTH Internal and External scopes: O(|S|), 0 N-bit scan!
    const size_t idlist_exact_thresh =
        std::max<size_t>(static_cast<size_t>(fast_thresh),
                         std::min<size_t>(32768u, static_cast<size_t>(0.015 * static_cast<double>(n_live))));
    if (filter.mode == FilterView::Mode::IdList && !filter.invert && filter.count <= idlist_exact_thresh) {
        if (map_ext) ensureExtToInternal();
        const auto* src_ids = static_cast<const uint32_t*>(filter.ptr);
        scratch.decoded_ids.resize(filter.count + 16u);
        size_t cnt = 0;
        const size_t ext_sz = ext_to_internal_.size();
        for (size_t i = 0; i < filter.count; ++i) {
            const uint32_t raw_id = src_ids[i];
            const uint32_t iid = map_ext ? ((raw_id < ext_sz) ? ext_to_internal_[raw_id] : UINT32_MAX) : raw_id;
            if (iid < N && !graph_->isTombstone(iid)) scratch.decoded_ids[cnt++] = iid;
        }
        if (cnt == 0) {
            writeEmptyDense(k_out, out_ids, out_dists);
            return;
        }
        filteredExactScanImpl(query, dim, scratch.decoded_ids.data(), cnt, k_out, out_ids, out_dists);
        return;
    }

    // 2. Large-N Bitmask zero-allocation / O(1)-sampling path (N > 65536)
    bool on_the_fly_bitmask = false;
    const uint64_t* __restrict__ otf_bits = nullptr;
    size_t otf_nbits = 0;
    size_t s_live = 0;
    double sel = 1.0;
    FilterRoutingMode regime = FilterRoutingMode::InlineGraph;

    if (N > 65536u && filter.mode == FilterView::Mode::Bitmask) {
        otf_bits = static_cast<const uint64_t*>(filter.ptr);
        otf_nbits = filter.count;
        sel = estimateBitsetSelectivity(otf_bits, otf_nbits, filter.invert);
        const size_t est_live = static_cast<size_t>(sel * static_cast<double>(n_live));
        if (est_live <= static_cast<size_t>(fast_thresh) || sel < 0.015)
            regime = FilterRoutingMode::ExactScan;
        else if (sel < 0.55)
            regime = FilterRoutingMode::TwoHopGraph;
        else
            regime = FilterRoutingMode::InlineGraph;

        if (regime == FilterRoutingMode::ExactScan && !filter.invert && otf_bits) {
            if (map_ext) ensureExtToInternal();
            const size_t n_src_words = (otf_nbits + 63u) >> 6;
            const size_t tail_bits = otf_nbits & 63u;
            const uint64_t last_mask = (tail_bits == 0) ? ~0ULL : ((1ULL << tail_bits) - 1ULL);
            scratch.decoded_ids.clear();
            const size_t ext_sz = ext_to_internal_.size();
            for (size_t wi = 0; wi < n_src_words; ++wi) {
                uint64_t w = otf_bits[wi];
                if (wi + 1 == n_src_words) w &= last_mask;
                if (w == 0) continue;
                const uint32_t base = static_cast<uint32_t>(wi << 6);
                while (w != 0) {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(w));
                    w &= (w - 1ULL);
                    const uint32_t raw_id = base + bit;
                    const uint32_t iid = map_ext ? ((raw_id < ext_sz) ? ext_to_internal_[raw_id] : UINT32_MAX) : raw_id;
                    if (iid < N && !graph_->isTombstone(iid)) scratch.decoded_ids.push_back(iid);
                }
            }
            if (scratch.decoded_ids.empty()) {
                writeEmptyDense(k_out, out_ids, out_dists);
                return;
            }
            const size_t cnt = scratch.decoded_ids.size();
            scratch.decoded_ids.resize(cnt + 16u);
            filteredExactScanImpl(query, dim, scratch.decoded_ids.data(), cnt, k_out, out_ids, out_dists);
            return;
        }

        if (regime != FilterRoutingMode::ExactScan) {
            on_the_fly_bitmask = true;
            s_live = std::max<size_t>(1u, est_live);
        }
    }

    const uint64_t* __restrict__ allow = nullptr;
    if (!on_the_fly_bitmask) {
        if (map_ext && filter.mode == FilterView::Mode::IdList) ensureExtToInternal();
        s_live =
            buildInternalAllowBitset(filter, N, graph_->tombBitsData(), id_to_external_, scratch, &ext_to_internal_);
        if (s_live == 0) {
            writeEmptyDense(k_out, out_ids, out_dists);
            return;
        }
        allow = scratch.allow_words.data();
        sel = static_cast<double>(s_live) / static_cast<double>(n_live);
        regime = chooseRegime(s_live, n_live, k_out);

        if (regime == FilterRoutingMode::ExactScan) {
            scratch.decoded_ids.resize(s_live + 16u);
            const size_t cnt = extractSetBits(allow, N, scratch.decoded_ids.data());
            filteredExactScanImpl(query, dim, scratch.decoded_ids.data(), cnt, k_out, out_ids, out_dists);
            return;
        }
    }

    auto test_pass = [&](uint32_t iid) noexcept -> bool {
        if (!on_the_fly_bitmask) return testBit(allow, N, iid);
        const uint32_t qid = (map_ext && iid < id_to_external_.size()) ? id_to_external_[iid] : iid;
        const bool b = testBit(otf_bits, otf_nbits, qid);
        return filter.invert ? !b : b;
    };

    // Regime B (Dual-Pool + ACORN-1 2-Hop + Stall Fallback) or Regime C (1-Hop Inline Bitset)
    const bool use_sq4u_beam = hasSQ4U() && !is_inner_product_ && !sq4u_rec_.empty() && sq4u_stride_ > 0 && params.sq4u;
    if (use_sq4u_beam && (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128)) {
        if (sq4u_stride_ <= 64) ensureSq4uNbrBlocks();
        const bool coloc_ok = !graph_->hasAnyOverflow() && !sq4u_nbr_blocks_.empty() &&
                              sq4u_nbr_blocks_.size() == graph_->edgeCount() * static_cast<size_t>(sq4u_stride_);
        auto dispatch_sq4u = [&]<int STRIDE>() {
            const int reg_i = static_cast<int>(regime);
            if constexpr (STRIDE <= 64) {
                if (coloc_ok) {
                    searchFilteredSq4uImpl<STRIDE, true>(query, dim, reg_i, s_live, sel, params, ctx, scratch,
                                                         test_pass, on_the_fly_bitmask, allow, map_ext, out_ids,
                                                         out_dists);
                    return;
                }
            }
            searchFilteredSq4uImpl<STRIDE, false>(query, dim, reg_i, s_live, sel, params, ctx, scratch, test_pass,
                                                  on_the_fly_bitmask, allow, map_ext, out_ids, out_dists);
        };
        if (sq4u_stride_ == 16) {
            dispatch_sq4u.template operator()<16>();
            return;
        }
        if (sq4u_stride_ == 32) {
            dispatch_sq4u.template operator()<32>();
            return;
        }
        if (sq4u_stride_ == 64) {
            dispatch_sq4u.template operator()<64>();
            return;
        }
        dispatch_sq4u.template operator()<128>();
        return;
    }

    const int D = prop_.dimension;
    const int use_dim = (dim > 0 && dim < D) ? dim : D;
    const bool use_ip = is_angular_ || is_inner_product_;
    const bool has_raw = !raw_flat_.empty();
    const uint16_t* __restrict__ raw_base = has_raw ? raw_flat_.data() : nullptr;

    int32_t sq4u_qq2 = 0;
    const uint8_t* __restrict__ sq4u_base = use_sq4u_beam ? sq4u_rec_.data() : nullptr;
    const size_t sq4u_st = static_cast<size_t>(sq4u_stride_);
    const float sq4u_step = sq4u_step_;
    if (use_sq4u_beam) prepareSq4uQueryFloat(query, ctx.q_sq4u, sq4u_qq2);
    const int8_t* __restrict__ q_sq4u_ptr = use_sq4u_beam ? ctx.q_sq4u.data() : nullptr;

    auto score_exact_one = [&](uint32_t id) noexcept -> float {
        if (has_raw) {
            const uint16_t* row = raw_base + static_cast<size_t>(id) * static_cast<size_t>(D);
            return use_ip ? (1.0f - ip_f32_fp16(query, row, use_dim)) : l2_sq_f32_fp16(query, row, use_dim);
        }
        return evalExactStoreDist(query, id, nullptr);
    };

    auto score_one = [&](uint32_t id) noexcept -> float {
        if (use_sq4u_beam) {
            const int32_t s = sq4u::S_kernel(sq4u_base + static_cast<size_t>(id) * sq4u_st, q_sq4u_ptr, sq4u_stride_);
            return sq4u::dist_from_S(s, sq4u_qq2, sq4u_step);
        }
        return score_exact_one(id);
    };

    auto score_batch = [&](const uint32_t* ids, int cnt, float* dists) {
        if (use_sq4u_beam) {
            int i = 0;
            int32_t s4[4];
            for (; i + 4 <= cnt; i += 4) {
                sq4u::S4x_kernel(sq4u_base + static_cast<size_t>(ids[i]) * sq4u_st,
                                 sq4u_base + static_cast<size_t>(ids[i + 1]) * sq4u_st,
                                 sq4u_base + static_cast<size_t>(ids[i + 2]) * sq4u_st,
                                 sq4u_base + static_cast<size_t>(ids[i + 3]) * sq4u_st, q_sq4u_ptr, sq4u_stride_, s4);
                dists[i] = sq4u::dist_from_S(s4[0], sq4u_qq2, sq4u_step);
                dists[i + 1] = sq4u::dist_from_S(s4[1], sq4u_qq2, sq4u_step);
                dists[i + 2] = sq4u::dist_from_S(s4[2], sq4u_qq2, sq4u_step);
                dists[i + 3] = sq4u::dist_from_S(s4[3], sq4u_qq2, sq4u_step);
            }
            for (; i < cnt; ++i) {
                const int32_t s =
                    sq4u::S_kernel(sq4u_base + static_cast<size_t>(ids[i]) * sq4u_st, q_sq4u_ptr, sq4u_stride_);
                dists[i] = sq4u::dist_from_S(s, sq4u_qq2, sq4u_step);
            }
            return;
        }
        if (has_raw) {
            const size_t d_sz = static_cast<size_t>(D);
            int i = 0;
            for (; i + 4 <= cnt; i += 4) {
                const uint16_t* r0 = raw_base + static_cast<size_t>(ids[i]) * d_sz;
                const uint16_t* r1 = raw_base + static_cast<size_t>(ids[i + 1]) * d_sz;
                const uint16_t* r2 = raw_base + static_cast<size_t>(ids[i + 2]) * d_sz;
                const uint16_t* r3 = raw_base + static_cast<size_t>(ids[i + 3]) * d_sz;
                if (use_ip) {
                    ip_f32_fp16_4x(query, r0, r1, r2, r3, use_dim, dists + i);
                    dists[i] = 1.0f - dists[i];
                    dists[i + 1] = 1.0f - dists[i + 1];
                    dists[i + 2] = 1.0f - dists[i + 2];
                    dists[i + 3] = 1.0f - dists[i + 3];
                } else {
                    l2_sq_f32_fp16_4x(query, r0, r1, r2, r3, use_dim, dists + i);
                }
            }
            for (; i < cnt; ++i) dists[i] = score_exact_one(ids[i]);
        } else {
            for (int i = 0; i < cnt; ++i) dists[i] = evalExactStoreDist(query, ids[i], nullptr);
        }
    };

    const int base_ef = (params.ef > 0) ? params.ef : std::max(64, k_out);
    const size_t ef_eff =
        (regime == FilterRoutingMode::TwoHopGraph)
            ? static_cast<size_t>(std::clamp<int>(
                  static_cast<int>(static_cast<double>(base_ef) * std::min(4.0, 1.0 / std::sqrt(std::max(sel, 0.01)))),
                  base_ef, static_cast<int>(std::min<size_t>(s_live, 2048u))))
            : static_cast<size_t>(base_ef);

    ctx.vis_ht.reset(2048, N);
    const size_t vis_words = (N + 63u) >> 6;
    bool vis_spilled = false;
    VisDirtyGuard vis_guard{vis_words, ctx, vis_spilled};
    auto is_vis = [&](uint32_t id) -> bool {
        if (!vis_spilled) return ctx.vis_ht.contains(id);
        return ((ctx.vis[id >> 6] >> (id & 63u)) & 1ULL) != 0ULL;
    };
    auto check_and_mark_vis = [&](uint32_t id) -> bool {
        if (!vis_spilled) {
            if (ctx.vis_ht.can_fit(1)) return ctx.vis_ht.check_and_mark(id);
            ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
            vis_spilled = true;
        }
        const uint64_t w = id >> 6;
        const uint64_t m = 1ULL << (id & 63u);
        if ((ctx.vis[w] & m) != 0ULL) return true;
        ctx.vis[w] |= m;
        ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63u);
        return false;
    };

    auto& cand = scratch.cand;
    auto& nav_res = scratch.nav_res;
    auto& match_res = scratch.match_res;
    cand.clear();
    nav_res.clear();
    match_res.clear();

    using Entry = std::pair<float, uint32_t>;
    auto push_cand = [&](Entry e) {
        cand.push_back(e);
        std::push_heap(cand.begin(), cand.end(), std::greater<Entry>{});
    };
    auto push_bounded = [](std::vector<Entry>& heap, size_t cap, Entry e) {
        if (heap.size() < cap) {
            heap.push_back(e);
            if (heap.size() == cap) std::make_heap(heap.begin(), heap.end());
        } else if (e.first < heap.front().first) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = e;
            std::push_heap(heap.begin(), heap.end());
        }
    };

    auto seed_node = [&](uint32_t id) {
        if (id >= N || graph_->isTombstone(id)) return;
        const bool pass = test_pass(id);
        if (check_and_mark_vis(id)) return;
        const float d = score_one(id);
        push_cand({d, id});
        push_bounded(nav_res, ef_eff, {d, id});
        if (pass) push_bounded(match_res, ef_eff, {d, id});
    };

    if (params.hnsw_seed && !hnsw_upper_.empty()) {
        auto desc = hnsw_upper_.descend([&](uint32_t id) { return score_one(id); },
                                        [&](uint32_t id) { return id < N && !graph_->isTombstone(id); });
        if (desc.id < N) seed_node(desc.id);
    }
    for (uint32_t ep : entry_points_) seed_node(ep);

    // O(1) strided passing seeds if entry points missed the filter or Regime B needs multi-region anchors
    if (match_res.empty() || regime == FilterRoutingMode::TwoHopGraph) {
        const size_t stride = std::max<size_t>(1u, N / 64u);
        size_t seeded = 0;
        for (size_t i = 0; i < N && seeded < 16u; i += stride) {
            const uint32_t iid = static_cast<uint32_t>(i);
            if (!graph_->isTombstone(iid) && test_pass(iid)) {
                seed_node(iid);
                ++seeded;
            }
        }
    }

    const uint32_t* __restrict__ edge_ids = graph_->edgeIdsData();
    const bool has_ovf = graph_->hasAnyOverflow();
    const int max_two_hop_parents = 6;
    if (regime == FilterRoutingMode::TwoHopGraph) scratch.prepareBridgeSeen();

    std::vector<uint32_t> bridges;
    const size_t max_expansions = ef_eff * 8u;
    size_t expansions = 0;

    while (!cand.empty() && expansions < max_expansions) {
        const Entry top = cand.front();
        std::pop_heap(cand.begin(), cand.end(), std::greater<Entry>{});
        cand.pop_back();

        if (match_res.size() >= ef_eff && top.first > match_res.front().first) break;
        ++expansions;

        const uint32_t x = top.second;
        if (!cand.empty()) graph_->prefetchAdjacency(cand.front().second);

        const uint32_t off = graph_->edgeOffset(x);
        const uint32_t deg = graph_->neighborCount(x);
        auto& batch_ids = scratch.batch_ids;
        auto& batch_dists = scratch.batch_dists;
        batch_ids.clear();
        bridges.clear();

        auto inspect_1hop = [&](uint32_t nb) {
            if (nb >= N || graph_->isTombstone(nb)) return;
            if (test_pass(nb)) {
                if (!check_and_mark_vis(nb)) batch_ids.push_back(nb);
            } else if (regime == FilterRoutingMode::TwoHopGraph) {
                if (!scratch.bridge_vis.checkAndMark(nb) && static_cast<int>(bridges.size()) < max_two_hop_parents) {
                    bridges.push_back(nb);
                }
            }
        };

        for (uint32_t j = 0; j < deg; ++j) inspect_1hop(edge_ids[off + j]);
        if (has_ovf) {
            for (uint32_t nb : graph_->getOverflow(x)) inspect_1hop(nb);
        }

        const int pass_1hop = static_cast<int>(batch_ids.size());
        if (regime == FilterRoutingMode::TwoHopGraph && !bridges.empty() &&
            (pass_1hop == 0 || pass_1hop * 2 < static_cast<int>(deg))) {
            const int two_hop_cap = std::max(16, static_cast<int>(deg) * 2);
            for (uint32_t br : bridges) {
                const uint32_t boff = graph_->edgeOffset(br);
                const uint32_t bdeg = graph_->neighborCount(br);
                for (uint32_t j = 0; j < bdeg && static_cast<int>(batch_ids.size()) < two_hop_cap; ++j) {
                    const uint32_t g = edge_ids[boff + j];
                    if (g < N && !graph_->isTombstone(g) && test_pass(g)) {
                        if (!check_and_mark_vis(g)) batch_ids.push_back(g);
                    }
                }
            }
        }

        const int cnt = static_cast<int>(batch_ids.size());
        if (cnt > 0) {
            batch_dists.resize(static_cast<size_t>(cnt));
            score_batch(batch_ids.data(), cnt, batch_dists.data());
            for (int i = 0; i < cnt; ++i) {
                const float d = batch_dists[static_cast<size_t>(i)];
                const uint32_t u = batch_ids[static_cast<size_t>(i)];
                if (match_res.size() < ef_eff || d < match_res.front().first) {
                    push_cand({d, u});
                    push_bounded(nav_res, ef_eff, {d, u});
                    push_bounded(match_res, ef_eff, {d, u});
                }
            }
        }

        // Allow top bridges to keep graph navigation connected across sparse/disconnected pockets.
        if (regime == FilterRoutingMode::TwoHopGraph && !bridges.empty() &&
            (match_res.size() < ef_eff || pass_1hop * 4 < static_cast<int>(deg))) {
            const int bcnt = static_cast<int>(bridges.size());
            batch_dists.resize(static_cast<size_t>(bcnt));
            score_batch(bridges.data(), bcnt, batch_dists.data());
            for (int i = 0; i < bcnt; ++i) {
                const float bd = batch_dists[static_cast<size_t>(i)];
                const uint32_t br = bridges[static_cast<size_t>(i)];
                if ((nav_res.size() < ef_eff || bd < nav_res.front().first) && !check_and_mark_vis(br)) {
                    push_cand({bd, br});
                    push_bounded(nav_res, ef_eff, {bd, br});
                }
            }
        }
    }

    // Deterministic stall fallback: guarantee 0 underfills whenever |S_live| >= k_out.
    if (static_cast<int>(match_res.size()) < k_out) {
        if (!on_the_fly_bitmask && allow) {
            const size_t n_words = (N + 63u) >> 6;
            for (size_t wi = 0; wi < n_words; ++wi) {
                uint64_t w = allow[wi];
                while (w != 0) {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(w));
                    w &= (w - 1ULL);
                    const uint32_t id = static_cast<uint32_t>(wi << 6) + bit;
                    if (id < N && !is_vis(id)) {
                        const float d = score_one(id);
                        push_bounded(match_res, static_cast<size_t>(k_out), {d, id});
                    }
                }
            }
        } else {
            for (size_t i = 0; i < N; ++i) {
                const uint32_t id = static_cast<uint32_t>(i);
                if (!graph_->isTombstone(id) && test_pass(id) && !is_vis(id)) {
                    const float d = score_one(id);
                    push_bounded(match_res, static_cast<size_t>(k_out), {d, id});
                }
            }
        }
    }

    std::sort(match_res.begin(), match_res.end());
    if (use_sq4u_beam && !match_res.empty()) {
        const size_t rr_n = std::min(match_res.size(), static_cast<size_t>(std::max(params.rerank_n, k_out * 4)));
        for (size_t i = 0; i < rr_n; ++i) {
            match_res[i].first = score_exact_one(match_res[i].second);
        }
        std::sort(match_res.begin(), match_res.begin() + static_cast<std::ptrdiff_t>(rr_n));
    }
    const int got = std::min(k_out, static_cast<int>(match_res.size()));
    const bool has_ext = !id_to_external_.empty();
    for (int i = 0; i < got; ++i) {
        const uint32_t iid = match_res[static_cast<size_t>(i)].second;
        out_ids[i] = (has_ext && iid < id_to_external_.size()) ? id_to_external_[iid] : iid;
        if (out_dists) out_dists[i] = match_res[static_cast<size_t>(i)].first;
    }
    for (int i = got; i < k_out; ++i) {
        out_ids[i] = UINT32_MAX;
        if (out_dists) out_dists[i] = std::numeric_limits<float>::max();
    }
}

[[gnu::noinline]] void ArcFlareIndex::searchBatchFiltered(const float* queries, int nq, int dim,
                                                          const FilterView* filters, size_t n_filters,
                                                          const SearchParameters& params, int n_threads,
                                                          uint32_t* out_ids, float* out_dists) const {
    if (nq <= 0 || !queries || !out_ids || !graph_) return;
    const int k_out = (params.k > 0) ? params.k : 1;
    const int nt = resolveSearchThreads(n_threads);

    std::shared_lock<std::shared_mutex> lock(graph_->mutex());
    const size_t N = graph_->size();
    const size_t n_live = graph_->activeCount();
    if (N == 0 || n_live == 0) {
        for (int q = 0; q < nq; ++q) {
            writeEmptyDense(k_out, out_ids + static_cast<size_t>(q) * static_cast<size_t>(k_out),
                            out_dists ? (out_dists + static_cast<size_t>(q) * static_cast<size_t>(k_out)) : nullptr);
        }
        return;
    }

    // Pre-permute shared External bitset -> Internal bitset once in parallel to eliminate
    // per-neighbor id_to_external_ DRAM misses across all queries in the batch.
    std::vector<uint64_t> shared_internal_allow;
    FilterView shared_fv = (n_filters == 1) ? filters[0] : FilterView::none();
    if (n_filters == 1 && nq >= 32 && N > 65536u && shared_fv.mode == FilterView::Mode::Bitmask &&
        shared_fv.scope == FilterScope::External && !id_to_external_.empty() && shared_fv.ptr) {
        const uint64_t* src_bits = static_cast<const uint64_t*>(shared_fv.ptr);
        const size_t src_nbits = shared_fv.count;
        const bool inv = shared_fv.invert;
        const uint64_t* tomb_bits = graph_->tombBitsData();
        const uint32_t* id_ext = id_to_external_.data();
        const size_t id_ext_n = id_to_external_.size();
        const size_t n_words = (N + 63u) >> 6;
        shared_internal_allow.resize(n_words, 0ULL);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(static, 256)
#endif
        for (size_t wi = 0; wi < n_words; ++wi) {
            const size_t base = wi << 6;
            const size_t lim = std::min<size_t>(N - base, 64u);
            uint64_t w = 0ULL;
            for (size_t b = 0; b < lim; ++b) {
                const size_t iid = base + b;
                const uint32_t eid = (iid < id_ext_n) ? id_ext[iid] : static_cast<uint32_t>(iid);
                const bool pass = inv ? !testBit(src_bits, src_nbits, eid) : testBit(src_bits, src_nbits, eid);
                if (pass) w |= (1ULL << b);
            }
            if (tomb_bits) w &= ~tomb_bits[wi];
            shared_internal_allow[wi] = w;
        }
        shared_fv = FilterView::fromBitset(shared_internal_allow.data(), N, FilterScope::Internal);
    }

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
    {
        thread_local SearchContext tl_ctx;
#pragma omp for schedule(dynamic, 4)
        for (int q = 0; q < nq; ++q) {
            const FilterView fv = (n_filters == 0)   ? FilterView::none()
                                  : (n_filters == 1) ? shared_fv
                                                     : filters[static_cast<size_t>(q)];
            searchFilteredLocked(queries + static_cast<size_t>(q) * static_cast<size_t>(dim), dim, fv, params, tl_ctx,
                                 out_ids + static_cast<size_t>(q) * static_cast<size_t>(k_out),
                                 out_dists ? (out_dists + static_cast<size_t>(q) * static_cast<size_t>(k_out))
                                           : nullptr);
        }
    }
#else
    (void)nt;
    thread_local SearchContext tl_ctx;
    for (int q = 0; q < nq; ++q) {
        const FilterView fv = (n_filters == 0)   ? FilterView::none()
                              : (n_filters == 1) ? shared_fv
                                                 : filters[static_cast<size_t>(q)];
        searchFilteredLocked(queries + static_cast<size_t>(q) * static_cast<size_t>(dim), dim, fv, params, tl_ctx,
                             out_ids + static_cast<size_t>(q) * static_cast<size_t>(k_out),
                             out_dists ? (out_dists + static_cast<size_t>(q) * static_cast<size_t>(k_out)) : nullptr);
    }
#endif
}

void ArcFlareIndex::buildTagIndex(const uint64_t* doc_indptr, const uint32_t* doc_tags, size_t n_docs, size_t n_tags) {
    if (!graph_) throw std::runtime_error("ArcFlareIndex::buildTagIndex: graph not initialized");
    std::unique_lock<std::shared_mutex> lock(graph_->mutex());
    const size_t N = graph_->size();
    auto ti = std::make_unique<TagIndex>();
    ti->n_docs = n_docs;
    ti->n_tags = n_tags;
    ti->doc_tag_off_.assign(N + 1u, 0u);
    ti->node_tag_sig_.assign(N, 0ULL);
    ti->tag_off_.assign(n_tags + 1u, 0ULL);

    if (N == 0 || n_docs == 0 || n_tags == 0 || !doc_indptr || !doc_tags) {
        tag_index_ = std::move(ti);
        return;
    }

    const bool map_ext = !id_to_external_.empty();
    if (map_ext) ensureExtToInternal();
    const size_t ext_sz = ext_to_internal_.size();
    auto ext_to_int = [&](uint32_t d) noexcept -> uint32_t {
        if (!map_ext) return (d < N) ? d : UINT32_MAX;
        return (d < ext_sz) ? ext_to_internal_[d] : UINT32_MAX;
    };

    for (size_t d = 0; d < n_docs; ++d) {
        const uint32_t iid = ext_to_int(static_cast<uint32_t>(d));
        if (iid >= N) continue;
        const uint64_t s = doc_indptr[d];
        const uint64_t e = doc_indptr[d + 1];
        uint32_t cnt = 0;
        for (uint64_t p = s; p < e; ++p) {
            const uint32_t t = doc_tags[p];
            if (t < n_tags) {
                ++cnt;
                ++ti->tag_off_[static_cast<size_t>(t) + 1u];
            }
        }
        ti->doc_tag_off_[iid + 1u] = cnt;
    }

    for (size_t i = 1; i <= N; ++i) ti->doc_tag_off_[i] += ti->doc_tag_off_[i - 1u];
    for (size_t t = 1; t <= n_tags; ++t) ti->tag_off_[t] += ti->tag_off_[t - 1u];

    ti->doc_tags_.resize(ti->doc_tag_off_[N]);
    ti->tag_ids_.resize(ti->tag_off_[n_tags]);
    std::vector<uint32_t> doc_cur(ti->doc_tag_off_.begin(), ti->doc_tag_off_.end());

    for (size_t d = 0; d < n_docs; ++d) {
        const uint32_t iid = ext_to_int(static_cast<uint32_t>(d));
        if (iid >= N) continue;
        const uint64_t s = doc_indptr[d];
        const uint64_t e = doc_indptr[d + 1];
        uint64_t sig = 0ULL;
        for (uint64_t p = s; p < e; ++p) {
            const uint32_t t = doc_tags[p];
            if (t < n_tags) {
                ti->doc_tags_[doc_cur[iid]++] = t;
                sig |= TagIndex::tagSig(t);
            }
        }
        ti->node_tag_sig_[iid] = sig;
        std::sort(ti->doc_tags_.begin() + ti->doc_tag_off_[iid], ti->doc_tags_.begin() + ti->doc_tag_off_[iid + 1u]);
    }

    // Build inverted lists in internal ID order [0..N-1] so each posting list is sorted by internal ID
    std::vector<uint64_t> tag_cur(ti->tag_off_.begin(), ti->tag_off_.end());
    for (uint32_t iid = 0; iid < static_cast<uint32_t>(N); ++iid) {
        const uint32_t lo = ti->doc_tag_off_[iid];
        const uint32_t hi = ti->doc_tag_off_[iid + 1u];
        for (uint32_t p = lo; p < hi; ++p) {
            const uint32_t t = ti->doc_tags_[p];
            ti->tag_ids_[tag_cur[t]++] = iid;
        }
    }

    tag_index_ = std::move(ti);
    if (hasSQ4U() && !is_inner_product_ && !sq4u_rec_.empty() &&
        (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128)) {
        buildTagSubGraphs(*tag_index_);
    }
}

namespace {

inline void clearDirtyWords(std::vector<uint64_t>& vis, std::vector<uint32_t>& dirty) noexcept {
    for (uint32_t w : dirty) vis[w] = 0ULL;
    dirty.clear();
}

struct LocalVisGuard {
    std::vector<uint64_t>& vis;
    std::vector<uint32_t>& dirty;
    ~LocalVisGuard() { clearDirtyWords(vis, dirty); }
};

inline bool checkAndMarkLocalVis(uint32_t id, std::vector<uint64_t>& vis, std::vector<uint32_t>& dirty) noexcept {
    const uint32_t w = id >> 6;
    const uint64_t m = 1ULL << (id & 63u);
    const uint64_t cur = vis[w];
    if ((cur & m) != 0ULL) return true;
    if (cur == 0ULL) dirty.push_back(w);
    vis[w] = cur | m;
    return false;
}

} // namespace

void ArcFlareIndex::buildTagSubGraphs(TagIndex& ti) {
    const auto t0 = std::chrono::steady_clock::now();
    constexpr size_t kSubGraphMinSize = 5000u;
    ti.tag_to_sub_.assign(ti.n_tags, -1);
    ti.subgraphs_.clear();

    std::vector<uint32_t> small_subs;
    std::vector<uint32_t> large_subs;
    size_t total_pts = 0;

    for (size_t t = 0; t < ti.n_tags; ++t) {
        const size_t cnt = static_cast<size_t>(ti.tag_off_[t + 1u] - ti.tag_off_[t]);
        if (cnt < kSubGraphMinSize) continue;
        const int32_t sid = static_cast<int32_t>(ti.subgraphs_.size());
        ti.tag_to_sub_[t] = sid;
        TagIndex::TagSubGraph sg;
        sg.n = static_cast<uint32_t>(cnt);
        sg.M = (cnt >= 200000u) ? 23u : 15u;
        sg.stride = sg.M + 1u;
        sg.entry = 0u;
        sg.gids = ti.tag_ids_.data() + ti.tag_off_[t];
        sg.adj.assign(cnt * static_cast<size_t>(sg.stride), 0u);
        ti.subgraphs_.push_back(std::move(sg));
        total_pts += cnt;
        if (cnt >= 100000u)
            large_subs.push_back(static_cast<uint32_t>(sid));
        else
            small_subs.push_back(static_cast<uint32_t>(sid));
    }
    if (ti.subgraphs_.empty()) return;

    const int D = prop_.dimension;
    const uint8_t* __restrict__ sq4u_base = sq4u_rec_.data();
    const float sq4u_h2 = (sq4u_step_ * 0.5f) * (sq4u_step_ * 0.5f);
    const bool fast_u8 = has_raw_u8_ && !raw_s8_.empty();
    const int8_t* __restrict__ s8_base = fast_u8 ? raw_s8_.data() : nullptr;
    const size_t s8_pad = static_cast<size_t>(raw_u8_dpad_);

    auto fast_dist = [&](uint32_t v, uint32_t u) noexcept -> float {
        if (fast_u8) {
            const int8_t* sv = s8_base + static_cast<size_t>(v) * s8_pad;
            const int8_t* su = s8_base + static_cast<size_t>(u) * s8_pad;
            int32_t acc = 0;
            int j = 0;
#if defined(__AVX2__)
            __m256i vacc = _mm256_setzero_si256();
            for (; j + 16 <= D; j += 16) {
                const __m256i a16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sv + j)));
                const __m256i b16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(su + j)));
                const __m256i d16 = _mm256_sub_epi16(a16, b16);
                vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(d16, d16));
            }
            acc = hsum_i32_avx2(vacc);
#endif
            for (; j < D; ++j) {
                const int32_t d = static_cast<int32_t>(sv[j]) - static_cast<int32_t>(su[j]);
                acc += d * d;
            }
            return static_cast<float>(acc);
        }
        return rawDistNodes(v, u);
    };

    auto init_subgraph = [&](TagIndex::TagSubGraph& sg) {
        const uint32_t n = sg.n;
        // Medoid entry point from up to 64 evenly-spaced nodes
        const uint32_t n_samp = std::min<uint32_t>(n, 64u);
        uint32_t samp[64];
        for (uint32_t i = 0; i < n_samp; ++i) samp[i] = static_cast<uint32_t>((static_cast<uint64_t>(i) * n) / n_samp);
        double best_sum = std::numeric_limits<double>::max();
        uint32_t best_ep = 0u;
        for (uint32_t i = 0; i < n_samp; ++i) {
            double s = 0.0;
            const uint32_t gi = sg.gids[samp[i]];
            for (uint32_t j = 0; j < n_samp; ++j) {
                if (i != j) s += static_cast<double>(fast_dist(gi, sg.gids[samp[j]]));
            }
            if (s < best_sum) {
                best_sum = s;
                best_ep = samp[i];
            }
        }
        sg.entry = best_ep;

        const uint32_t M = std::min(sg.M, n - 1u);
        for (uint32_t u = 0; u < n; ++u) {
            uint32_t* row = sg.adj.data() + static_cast<size_t>(u) * sg.stride;
            row[0] = M;
            uint64_t h = (static_cast<uint64_t>(u) + 1ULL) * 0x9e3779b97f4a7c15ULL;
            for (uint32_t j = 0; j < M; ++j) {
                uint32_t v = 0;
                for (int tries = 0; tries < 32; ++tries) {
                    h ^= h >> 30;
                    h *= 0xbf58476d1ce4e5b9ULL;
                    h ^= h >> 27;
                    h *= 0x94d049bb133111ebULL;
                    v = static_cast<uint32_t>((h >> 16) % n);
                    if (v == u) continue;
                    bool dup = false;
                    for (uint32_t k = 0; k < j; ++k) {
                        if (row[1u + k] == v) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) break;
                }
                if (v == u) v = (u + 1u + j) % n;
                row[1u + j] = v;
            }
        }
    };

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
    for (size_t si = 0; si < ti.subgraphs_.size(); ++si) init_subgraph(ti.subgraphs_[si]);

    auto prepare_node_sq4u = [&](uint32_t gid, std::vector<int8_t, AlignedAlloc<int8_t, 64>>& qbuf, int32_t& qq2,
                                 std::vector<float>& qf_tmp) {
        if ((static_cast<size_t>(gid) + 1u) * static_cast<size_t>(D) <= raw_flat_.size()) {
            prepareSq4uQueryFp16(raw_flat_.data() + static_cast<size_t>(gid) * static_cast<size_t>(D), qbuf, qq2);
        } else if (fast_u8) {
            qf_tmp.resize(static_cast<size_t>(D));
            const int8_t* s8 = s8_base + static_cast<size_t>(gid) * s8_pad;
            for (int j = 0; j < D; ++j)
                qf_tmp[static_cast<size_t>(j)] = static_cast<float>(static_cast<int>(s8[j]) + 128);
            prepareSq4uQueryFloat(qf_tmp.data(), qbuf, qq2);
        }
    };

    auto build_one_node = [&]<int STRIDE>(
                              TagIndex::TagSubGraph& sg, uint32_t u, int ef_c, size_t keep_cap, float alpha,
                              std::mutex* stripe_locks, std::vector<uint64_t>& vis, std::vector<uint32_t>& dirty,
                              std::vector<int8_t, AlignedAlloc<int8_t, 64>>& qbuf, std::vector<float>& qf_tmp,
                              IntBeamPool& ilp, std::vector<std::pair<int32_t, uint32_t>>& cands,
                              std::vector<std::pair<float, uint32_t>>& exact_cands, std::vector<uint32_t>& pruned) {
        const uint32_t n = sg.n;
        const size_t n_words = (static_cast<size_t>(n) + 63u) >> 6;
        if (vis.size() < n_words) vis.assign(n_words, 0ULL);
        LocalVisGuard vguard{vis, dirty};

        const uint32_t u_gid = sg.gids[u];
        int32_t qq2 = 0;
        prepare_node_sq4u(u_gid, qbuf, qq2, qf_tmp);
        const Sq4uEvalCtx<STRIDE> ec(qbuf.data(), qq2, sq4u_step_, sq4u_h2, 0.0);

        ilp.reset(ef_c);
        cands.clear();
        checkAndMarkLocalVis(u, vis, dirty);

        auto seed_node = [&](uint32_t sid) {
            if (sid < n && !checkAndMarkLocalVis(sid, vis, dirty)) {
                const int32_t s = sq4u::S_kernel(sq4u_base + static_cast<size_t>(sg.gids[sid]) * STRIDE, ec.uq, STRIDE);
                ilp.insert(sid, s);
                cands.emplace_back(s, sid);
            }
        };
        seed_node(sg.entry);
        if (n > 16u) {
            seed_node(n / 4u);
            seed_node(n / 2u);
            seed_node((3u * n) / 4u);
        }

        uint32_t nbr_buf[32];
        uint32_t unvis_ids[32];
        const uint8_t* unvis_ptrs[32];

        while (ilp.has_next()) {
            const uint32_t x = ilp.pop();
            uint32_t deg = 0;
            if (stripe_locks) {
                std::lock_guard<std::mutex> lk(stripe_locks[x & 4095u]);
                const uint32_t* row = sg.adj.data() + static_cast<size_t>(x) * sg.stride;
                deg = std::min(row[0], sg.M);
                std::memcpy(nbr_buf, row + 1u, deg * sizeof(uint32_t));
            } else {
                const uint32_t* row = sg.adj.data() + static_cast<size_t>(x) * sg.stride;
                deg = std::min(row[0], sg.M);
                std::memcpy(nbr_buf, row + 1u, deg * sizeof(uint32_t));
            }

            int ucnt = 0;
            for (uint32_t j = 0; j < deg; ++j) {
                const uint32_t nb = nbr_buf[j];
                if (nb < n && !checkAndMarkLocalVis(nb, vis, dirty)) {
                    const uint8_t* vp = sq4u_base + static_cast<size_t>(sg.gids[nb]) * STRIDE;
                    unvis_ids[ucnt] = nb;
                    unvis_ptrs[ucnt] = vp;
                    ++ucnt;
                }
            }
            if (ucnt <= 0) continue;
            int ui = 0;
#if defined(__AVX512BW__) || defined(__AVX2__)
            for (; ui + 8 <= ucnt; ui += 8) {
                const __m256i vs8 = ec.eval8_ptrs_i32(unvis_ptrs, ui);
                alignas(32) int32_t s8[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
                for (int b = 0; b < 8; ++b) {
                    const uint32_t id = unvis_ids[ui + b];
                    const int32_t sv = s8[b];
                    ilp.insert(id, sv);
                    cands.emplace_back(sv, id);
                }
            }
#endif
            for (; ui < ucnt; ++ui) {
                const uint32_t id = unvis_ids[ui];
                const int32_t sv = sq4u::S_kernel(unvis_ptrs[ui], ec.uq, STRIDE);
                ilp.insert(id, sv);
                cands.emplace_back(sv, id);
            }
        }

        if (cands.empty()) return;
        const size_t keep_n = std::min<size_t>(cands.size(), keep_cap);
        std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(keep_n), cands.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });

        exact_cands.clear();
        exact_cands.reserve(keep_n);
        for (size_t ci = 0; ci < keep_n; ++ci) {
            const uint32_t c = cands[ci].second;
            if (c != u) exact_cands.emplace_back(fast_dist(u_gid, sg.gids[c]), c);
        }
        std::sort(exact_cands.begin(), exact_cands.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        // alpha-RNG RobustPrune in ascending d_uc order
        pruned.clear();
        for (size_t ci = 0; ci < exact_cands.size() && pruned.size() < sg.M; ++ci) {
            const float d_uc = exact_cands[ci].first;
            const uint32_t c = exact_cands[ci].second;
            bool occl = false;
            for (uint32_t p : pruned) {
                const float d_pc = fast_dist(sg.gids[p], sg.gids[c]);
                if (alpha * d_pc < d_uc) {
                    occl = true;
                    break;
                }
            }
            if (!occl) pruned.push_back(c);
        }
        if (pruned.empty() && !exact_cands.empty()) pruned.push_back(exact_cands[0].second);

        auto write_row = [&](uint32_t dst, const uint32_t* new_nbrs, uint32_t new_deg) {
            uint32_t* row = sg.adj.data() + static_cast<size_t>(dst) * sg.stride;
            row[0] = new_deg;
            std::memcpy(row + 1u, new_nbrs, new_deg * sizeof(uint32_t));
        };
        if (stripe_locks) {
            std::lock_guard<std::mutex> lk(stripe_locks[u & 4095u]);
            write_row(u, pruned.data(), static_cast<uint32_t>(pruned.size()));
        } else {
            write_row(u, pruned.data(), static_cast<uint32_t>(pruned.size()));
        }

        // Reverse edge insertion (only replace last slot if closer)
        for (uint32_t v : pruned) {
            const uint32_t v_gid = sg.gids[v];
            auto add_rev = [&]() {
                uint32_t* vrow = sg.adj.data() + static_cast<size_t>(v) * sg.stride;
                const uint32_t vdeg = std::min(vrow[0], sg.M);
                for (uint32_t j = 0; j < vdeg; ++j) {
                    if (vrow[1u + j] == u) return;
                }
                if (vdeg < sg.M) {
                    vrow[1u + vdeg] = u;
                    vrow[0] = vdeg + 1u;
                } else if (sg.M > 0) {
                    const uint32_t tail = vrow[sg.M];
                    if (fast_dist(v_gid, u_gid) < fast_dist(v_gid, sg.gids[tail])) {
                        vrow[sg.M] = u;
                    }
                }
            };
            if (stripe_locks) {
                std::lock_guard<std::mutex> lk(stripe_locks[v & 4095u]);
                add_rev();
            } else {
                add_rev();
            }
        }
    };

    auto run_for_stride = [&]<int STRIDE>() {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (size_t si = 0; si < small_subs.size(); ++si) {
            auto& sg = ti.subgraphs_[small_subs[si]];
            std::vector<uint64_t> vis;
            std::vector<uint32_t> dirty;
            std::vector<int8_t, AlignedAlloc<int8_t, 64>> qbuf;
            std::vector<float> qf_tmp;
            IntBeamPool ilp;
            std::vector<std::pair<int32_t, uint32_t>> cands;
            std::vector<std::pair<float, uint32_t>> exact_cands;
            std::vector<uint32_t> pruned;
            for (int pass = 0; pass < 2; ++pass) {
                const int ef_c = (pass == 0) ? 36 : 48;
                const size_t keep_cap = (pass == 0) ? 32u : 40u;
                const float alpha = (pass == 0) ? 1.0f : 1.2f;
                for (uint32_t u = 0; u < sg.n; ++u) {
                    build_one_node.template operator()<STRIDE>(sg, u, ef_c, keep_cap, alpha, nullptr, vis, dirty, qbuf,
                                                               qf_tmp, ilp, cands, exact_cands, pruned);
                }
            }
        }

        if (!large_subs.empty()) {
            std::vector<std::mutex> locks(4096);
            for (uint32_t sid : large_subs) {
                auto& sg = ti.subgraphs_[sid];
                for (int pass = 0; pass < 2; ++pass) {
                    const int ef_c = (pass == 0) ? 48 : 64;
                    const size_t keep_cap = (pass == 0) ? 32u : 48u;
                    const float alpha = (pass == 0) ? 1.0f : 1.2f;
#ifdef _OPENMP
#pragma omp parallel
#endif
                    {
                        std::vector<uint64_t> vis;
                        std::vector<uint32_t> dirty;
                        std::vector<int8_t, AlignedAlloc<int8_t, 64>> qbuf;
                        std::vector<float> qf_tmp;
                        IntBeamPool ilp;
                        std::vector<std::pair<int32_t, uint32_t>> cands;
                        std::vector<std::pair<float, uint32_t>> exact_cands;
                        std::vector<uint32_t> pruned;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 256)
#endif
                        for (uint32_t u = 0; u < sg.n; ++u) {
                            build_one_node.template operator()<STRIDE>(sg, u, ef_c, keep_cap, alpha, locks.data(), vis,
                                                                       dirty, qbuf, qf_tmp, ilp, cands, exact_cands,
                                                                       pruned);
                        }
                    }
                }
            }
        }
    };

    if (sq4u_stride_ == 16)
        run_for_stride.template operator()<16>();
    else if (sq4u_stride_ == 32)
        run_for_stride.template operator()<32>();
    else if (sq4u_stride_ == 64)
        run_for_stride.template operator()<64>();
    else
        run_for_stride.template operator()<128>();

    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[buildTagIndex] subgraphs=%zu total_pts=%zu in %.2fs\n", ti.subgraphs_.size(), total_pts, dt);
}

template <int STRIDE>
void ArcFlareIndex::searchTagSubGraph1Tag(const TagIndex::TagSubGraph& sg, const float* query, int dim,
                                          const SearchParameters& params, SearchContext& ctx, uint32_t* out_ids,
                                          float* out_dists) const {
    const uint32_t n = sg.n;
    const int k_out = (params.k > 0) ? params.k : 1;
    const int ef = std::max(params.ef > 0 ? params.ef : std::max(64, k_out), k_out);
    const int D = prop_.dimension;
    const int use_dim = (dim > 0 && dim < D) ? dim : D;
    const bool use_ip = is_angular_ || is_inner_product_;
    const bool has_raw = !raw_flat_.empty();
    const uint16_t* __restrict__ raw_base = has_raw ? raw_flat_.data() : nullptr;

    int32_t sq4u_qq2 = 0;
    prepareSq4uQueryFloat(query, ctx.q_sq4u, sq4u_qq2);
    const float sq4u_h2 = (sq4u_step_ * 0.5f) * (sq4u_step_ * 0.5f);
    const Sq4uEvalCtx<STRIDE> ec(ctx.q_sq4u.data(), sq4u_qq2, sq4u_step_, sq4u_h2, 0.0);

    const uint8_t* __restrict__ sq4u_base = sq4u_rec_.data();
    const uint32_t* __restrict__ gids = sg.gids;
    const uint32_t* __restrict__ adj = sg.adj.data();
    const uint32_t stride = sg.stride;

    thread_local std::vector<uint64_t> tl_vis;
    thread_local std::vector<uint32_t> tl_dirty;
    const size_t n_words = (static_cast<size_t>(n) + 63u) >> 6;
    if (tl_vis.size() < n_words) tl_vis.assign(n_words, 0ULL);
    LocalVisGuard vguard{tl_vis, tl_dirty};

    ctx.ilp.reset(ef);
    auto seed_lid = [&](uint32_t lid) {
        if (lid < n && !checkAndMarkLocalVis(lid, tl_vis, tl_dirty)) {
            const int32_t s = sq4u::S_kernel(sq4u_base + static_cast<size_t>(gids[lid]) * STRIDE, ec.uq, STRIDE);
            ctx.ilp.insert(lid, s);
        }
    };
    seed_lid(sg.entry);
    if (n > 8u) {
        for (uint32_t i = 1; i <= 4; ++i) seed_lid((n * i) / 5u);
    }

    constexpr int kRecCl = (STRIDE + 63) / 64;
    uint32_t unvis_ids[64];
    const uint8_t* unvis_ptrs[64];

    while (ctx.ilp.has_next()) {
        uint32_t pop_ids[2];
        int m = 0;
        while (m < 2 && ctx.ilp.has_next()) pop_ids[m++] = ctx.ilp.pop();
        if (ctx.ilp.cur_ < ctx.ilp.size_) {
            const uint32_t nxt = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]);
            af_pf_l1(adj + static_cast<size_t>(nxt) * stride);
        }
        int ucnt = 0;
        for (int b = 0; b < m; ++b) {
            const uint32_t* row = adj + static_cast<size_t>(pop_ids[b]) * stride;
            const uint32_t deg = row[0];
            for (uint32_t j = 1; j <= deg; ++j) {
                const uint32_t nb = row[j];
                if (nb < n && !checkAndMarkLocalVis(nb, tl_vis, tl_dirty)) {
                    const uint8_t* vp = sq4u_base + static_cast<size_t>(gids[nb]) * STRIDE;
                    if (ucnt < 16) {
                        for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                    }
                    unvis_ids[ucnt] = nb;
                    unvis_ptrs[ucnt] = vp;
                    ++ucnt;
                }
            }
        }
        if (ucnt > 0)
            sq4u_score_unvis_lp<STRIDE, 0, true, IntBeamPool, false>(ec, unvis_ids, unvis_ptrs, ucnt, ctx.ilp);
    }

    const int rr_n = std::min(ctx.ilp.size_, std::max(params.rerank_n, std::max(k_out * 2, std::clamp(ef, 24, 96))));
    auto& rr = ctx.ensureFilterScratch().match_res;
    rr.resize(static_cast<size_t>(rr_n));
    if (has_raw) {
        const size_t d_sz = static_cast<size_t>(D);
        int i = 0;
        for (; i + 4 <= rr_n; i += 4) {
            const uint32_t id0 = gids[IntBeamPool::rawid(ctx.ilp.ids_[i])];
            const uint32_t id1 = gids[IntBeamPool::rawid(ctx.ilp.ids_[i + 1])];
            const uint32_t id2 = gids[IntBeamPool::rawid(ctx.ilp.ids_[i + 2])];
            const uint32_t id3 = gids[IntBeamPool::rawid(ctx.ilp.ids_[i + 3])];
            float d4[4];
            l2_sq_f32_fp16_4x(query, raw_base + static_cast<size_t>(id0) * d_sz,
                              raw_base + static_cast<size_t>(id1) * d_sz, raw_base + static_cast<size_t>(id2) * d_sz,
                              raw_base + static_cast<size_t>(id3) * d_sz, use_dim, d4);
            rr[static_cast<size_t>(i)] = {d4[0], id0};
            rr[static_cast<size_t>(i + 1)] = {d4[1], id1};
            rr[static_cast<size_t>(i + 2)] = {d4[2], id2};
            rr[static_cast<size_t>(i + 3)] = {d4[3], id3};
        }
        for (; i < rr_n; ++i) {
            const uint32_t id = gids[IntBeamPool::rawid(ctx.ilp.ids_[i])];
            const float d = l2_sq_f32_fp16(query, raw_base + static_cast<size_t>(id) * d_sz, use_dim);
            rr[static_cast<size_t>(i)] = {d, id};
        }
    } else {
        (void)use_ip;
        for (int i = 0; i < rr_n; ++i) {
            const uint32_t id = gids[IntBeamPool::rawid(ctx.ilp.ids_[i])];
            rr[static_cast<size_t>(i)] = {evalExactStoreDist(query, id, nullptr), id};
        }
    }
    const int got = std::min(k_out, rr_n);
    if (got > 0) {
        std::partial_sort(rr.begin(), rr.begin() + got, rr.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    const bool has_ext = !id_to_external_.empty();
    const size_t ext_n = id_to_external_.size();
    for (int i = 0; i < got; ++i) {
        const uint32_t iid = rr[static_cast<size_t>(i)].second;
        out_ids[i] = (has_ext && iid < ext_n) ? id_to_external_[iid] : iid;
        if (out_dists) out_dists[i] = rr[static_cast<size_t>(i)].first;
    }
    for (int i = got; i < k_out; ++i) {
        out_ids[i] = UINT32_MAX;
        if (out_dists) out_dists[i] = std::numeric_limits<float>::max();
    }
}

template <int STRIDE, class TestPassFn>
void ArcFlareIndex::searchTagSubGraphFiltered(const TagIndex::TagSubGraph& sg, const float* query, int dim,
                                              const SearchParameters& params, SearchContext& ctx,
                                              const TestPassFn& test_pass, const uint32_t* local_seeds,
                                              size_t n_local_seeds, const uint64_t* pf_sig_base, uint32_t* out_ids,
                                              float* out_dists) const {
    const uint32_t n = sg.n;
    const int k_out = (params.k > 0) ? params.k : 1;
    const int ef_match = std::max(params.ef > 0 ? params.ef : std::max(64, k_out), k_out);
    const int ef_nav = std::clamp(ef_match * 4, ef_match, 512);
    const int D = prop_.dimension;
    const int use_dim = (dim > 0 && dim < D) ? dim : D;
    const bool has_raw = !raw_flat_.empty();
    const uint16_t* __restrict__ raw_base = has_raw ? raw_flat_.data() : nullptr;

    int32_t sq4u_qq2 = 0;
    prepareSq4uQueryFloat(query, ctx.q_sq4u, sq4u_qq2);
    const float sq4u_h2 = (sq4u_step_ * 0.5f) * (sq4u_step_ * 0.5f);
    const Sq4uEvalCtx<STRIDE> ec(ctx.q_sq4u.data(), sq4u_qq2, sq4u_step_, sq4u_h2, 0.0);

    const uint8_t* __restrict__ sq4u_base = sq4u_rec_.data();
    const uint32_t* __restrict__ gids = sg.gids;
    const uint32_t* __restrict__ adj = sg.adj.data();
    const uint32_t stride = sg.stride;

    thread_local std::vector<uint64_t> tl_vis;
    thread_local std::vector<uint32_t> tl_dirty;
    const size_t n_words = (static_cast<size_t>(n) + 63u) >> 6;
    if (tl_vis.size() < n_words) tl_vis.assign(n_words, 0ULL);
    LocalVisGuard vguard{tl_vis, tl_dirty};

    ctx.ilp.reset(ef_nav);
    thread_local IntBeamPool tl_match_ilp;
    tl_match_ilp.reset(ef_match);

    auto seed_lid = [&](uint32_t lid) {
        if (lid < n && !checkAndMarkLocalVis(lid, tl_vis, tl_dirty)) {
            const uint32_t gid = gids[lid];
            const int32_t s = sq4u::S_kernel(sq4u_base + static_cast<size_t>(gid) * STRIDE, ec.uq, STRIDE);
            ctx.ilp.insert(lid, s);
            if (test_pass(gid)) tl_match_ilp.insert(lid, s);
        }
    };
    if (local_seeds && n_local_seeds > 0) {
        for (size_t i = 0; i < n_local_seeds; ++i) seed_lid(local_seeds[i]);
    }
    seed_lid(sg.entry);
    if (n > 8u) {
        for (uint32_t i = 1; i <= 4; ++i) seed_lid((n * i) / 5u);
    }

    auto score_into_dual = [&](const uint32_t* u_lids, const uint8_t* const* u_ptrs, int u_cnt, bool also_match) {
        if (u_cnt <= 0) return;
        int ui = 0;
        int32_t m_thr = (also_match && tl_match_ilp.size_ == tl_match_ilp.capacity_)
                            ? tl_match_ilp.dists_[tl_match_ilp.size_ - 1]
                            : std::numeric_limits<int32_t>::max();
        int32_t n_thr = (ctx.ilp.size_ == ctx.ilp.capacity_) ? ctx.ilp.dists_[ctx.ilp.size_ - 1]
                                                             : std::numeric_limits<int32_t>::max();
#if defined(__AVX512BW__) || defined(__AVX2__)
        for (; ui + 8 <= u_cnt; ui += 8) {
            const __m256i vs8 = ec.eval8_ptrs_i32(u_ptrs, ui);
            alignas(32) int32_t s8[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
            const int32_t thr = also_match ? std::max(m_thr, n_thr) : n_thr;
            int mask =
                (thr == std::numeric_limits<int32_t>::max()) ? 0xFF : af_cmpgt_i32_mask8(_mm256_set1_epi32(thr), vs8);
            while (mask) {
                const int idx = std::countr_zero(static_cast<unsigned>(mask));
                mask &= mask - 1;
                const uint32_t lid = u_lids[ui + idx];
                const int32_t sv = s8[idx];
                if (also_match && sv < m_thr && tl_match_ilp.insert(lid, sv)) {
                    m_thr = (tl_match_ilp.size_ == tl_match_ilp.capacity_) ? tl_match_ilp.dists_[tl_match_ilp.size_ - 1]
                                                                           : std::numeric_limits<int32_t>::max();
                }
                if (sv < n_thr && ctx.ilp.insert(lid, sv)) {
                    n_thr = (ctx.ilp.size_ == ctx.ilp.capacity_) ? ctx.ilp.dists_[ctx.ilp.size_ - 1]
                                                                 : std::numeric_limits<int32_t>::max();
                }
            }
        }
#endif
        for (; ui < u_cnt; ++ui) {
            const uint32_t lid = u_lids[ui];
            const int32_t sv = sq4u::S_kernel(u_ptrs[ui], ec.uq, STRIDE);
            if (also_match && sv < m_thr && tl_match_ilp.insert(lid, sv)) {
                m_thr = (tl_match_ilp.size_ == tl_match_ilp.capacity_) ? tl_match_ilp.dists_[tl_match_ilp.size_ - 1]
                                                                       : std::numeric_limits<int32_t>::max();
            }
            if (sv < n_thr && ctx.ilp.insert(lid, sv)) {
                n_thr = (ctx.ilp.size_ == ctx.ilp.capacity_) ? ctx.ilp.dists_[ctx.ilp.size_ - 1]
                                                             : std::numeric_limits<int32_t>::max();
            }
        }
    };

    constexpr int kRecCl = (STRIDE + 63) / 64;
    uint32_t unvis_ids[96];
    const uint8_t* unvis_ptrs[96];
    uint32_t bridges[8];
    const uint8_t* bridge_ptrs[8];
    const size_t max_exp = static_cast<size_t>(ef_nav) * 6u;
    size_t exp = 0;

    while (ctx.ilp.has_next() && exp < max_exp) {
        const int32_t dx = ctx.ilp.dists_[ctx.ilp.cur_];
        if (tl_match_ilp.size_ >= ef_match && dx > tl_match_ilp.dists_[ef_match - 1]) break;
        const uint32_t x = ctx.ilp.pop();
        ++exp;
        if (ctx.ilp.cur_ < ctx.ilp.size_)
            af_pf_l1(adj + static_cast<size_t>(IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_])) * stride);

        const uint32_t* row = adj + static_cast<size_t>(x) * stride;
        const uint32_t deg = row[0];
        int ucnt = 0;
        int bcnt = 0;
        for (uint32_t j = 1; j <= deg; ++j) {
            if (pf_sig_base && j + 8 <= deg) af_pf_l1(pf_sig_base + gids[row[j + 8]]);
            const uint32_t nb = row[j];
            if (nb >= n || checkAndMarkLocalVis(nb, tl_vis, tl_dirty)) continue;
            const uint32_t gid = gids[nb];
            const uint8_t* vp = sq4u_base + static_cast<size_t>(gid) * STRIDE;
            if (test_pass(gid)) {
                if (ucnt < 96) {
                    if (ucnt < 16) {
                        for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                    }
                    unvis_ids[ucnt] = nb;
                    unvis_ptrs[ucnt] = vp;
                    ++ucnt;
                }
            } else if (bcnt < 6) {
                bridges[bcnt] = nb;
                bridge_ptrs[bcnt] = vp;
                ++bcnt;
            }
        }
        if (ucnt < 2 && bcnt > 0) {
            for (int bi = 0; bi < bcnt && ucnt < 64; ++bi) {
                const uint32_t* brow = adj + static_cast<size_t>(bridges[bi]) * stride;
                const uint32_t bdeg = brow[0];
                for (uint32_t bj = 1; bj <= bdeg && ucnt < 64; ++bj) {
                    const uint32_t g = brow[bj];
                    if (g >= n || checkAndMarkLocalVis(g, tl_vis, tl_dirty)) continue;
                    const uint32_t ggid = gids[g];
                    if (test_pass(ggid)) {
                        const uint8_t* vp = sq4u_base + static_cast<size_t>(ggid) * STRIDE;
                        unvis_ids[ucnt] = g;
                        unvis_ptrs[ucnt] = vp;
                        ++ucnt;
                    }
                }
            }
        }
        score_into_dual(unvis_ids, unvis_ptrs, ucnt, true);
        if (bcnt > 0 && (tl_match_ilp.size_ < ef_match || ucnt < 2)) {
            score_into_dual(bridges, bridge_ptrs, bcnt, false);
        }
    }

    if (tl_match_ilp.size_ < k_out) {
        for (uint32_t lid = 0; lid < n; ++lid) {
            if (lid + 16u < n && pf_sig_base) af_pf_l1(pf_sig_base + gids[lid + 16u]);
            const uint32_t gid = gids[lid];
            if (test_pass(gid) && !checkAndMarkLocalVis(lid, tl_vis, tl_dirty)) {
                const int32_t s = sq4u::S_kernel(sq4u_base + static_cast<size_t>(gid) * STRIDE, ec.uq, STRIDE);
                tl_match_ilp.insert(lid, s);
            }
        }
    }

    const int rr_n =
        std::min(tl_match_ilp.size_, std::max(params.rerank_n, std::max(k_out * 2, std::clamp(ef_match, 24, 96))));
    auto& rr = ctx.ensureFilterScratch().match_res;
    rr.resize(static_cast<size_t>(rr_n));
    if (has_raw) {
        const size_t d_sz = static_cast<size_t>(D);
        int i = 0;
        for (; i + 4 <= rr_n; i += 4) {
            const uint32_t id0 = gids[IntBeamPool::rawid(tl_match_ilp.ids_[i])];
            const uint32_t id1 = gids[IntBeamPool::rawid(tl_match_ilp.ids_[i + 1])];
            const uint32_t id2 = gids[IntBeamPool::rawid(tl_match_ilp.ids_[i + 2])];
            const uint32_t id3 = gids[IntBeamPool::rawid(tl_match_ilp.ids_[i + 3])];
            float d4[4];
            l2_sq_f32_fp16_4x(query, raw_base + static_cast<size_t>(id0) * d_sz,
                              raw_base + static_cast<size_t>(id1) * d_sz, raw_base + static_cast<size_t>(id2) * d_sz,
                              raw_base + static_cast<size_t>(id3) * d_sz, use_dim, d4);
            rr[static_cast<size_t>(i)] = {d4[0], id0};
            rr[static_cast<size_t>(i + 1)] = {d4[1], id1};
            rr[static_cast<size_t>(i + 2)] = {d4[2], id2};
            rr[static_cast<size_t>(i + 3)] = {d4[3], id3};
        }
        for (; i < rr_n; ++i) {
            const uint32_t id = gids[IntBeamPool::rawid(tl_match_ilp.ids_[i])];
            const float d = l2_sq_f32_fp16(query, raw_base + static_cast<size_t>(id) * d_sz, use_dim);
            rr[static_cast<size_t>(i)] = {d, id};
        }
    } else {
        for (int i = 0; i < rr_n; ++i) {
            const uint32_t id = gids[IntBeamPool::rawid(tl_match_ilp.ids_[i])];
            rr[static_cast<size_t>(i)] = {evalExactStoreDist(query, id, nullptr), id};
        }
    }
    const int got = std::min(k_out, rr_n);
    if (got > 0) {
        std::partial_sort(rr.begin(), rr.begin() + got, rr.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    const bool has_ext = !id_to_external_.empty();
    const size_t ext_n = id_to_external_.size();
    for (int i = 0; i < got; ++i) {
        const uint32_t iid = rr[static_cast<size_t>(i)].second;
        out_ids[i] = (has_ext && iid < ext_n) ? id_to_external_[iid] : iid;
        if (out_dists) out_dists[i] = rr[static_cast<size_t>(i)].first;
    }
    for (int i = got; i < k_out; ++i) {
        out_ids[i] = UINT32_MAX;
        if (out_dists) out_dists[i] = std::numeric_limits<float>::max();
    }
}

void ArcFlareIndex::searchFilteredTagsLocked(const float* query, int dim, const uint32_t* q_tags, size_t n_qtags,
                                             const SearchParameters& params, SearchContext& ctx, uint32_t* out_ids,
                                             float* out_dists) const {
    const int k_out = (params.k > 0) ? params.k : 1;
    const size_t N = graph_->size();
    const size_t n_live = graph_->activeCount();
    if (N == 0 || n_live == 0) {
        writeEmptyDense(k_out, out_ids, out_dists);
        return;
    }
    if (n_qtags == 0 || !q_tags) {
        searchFlat(query, dim, params, ctx, out_ids, out_dists);
        return;
    }
    if (!tag_index_) {
        writeEmptyDense(k_out, out_ids, out_dists);
        return;
    }

    const auto& ti = *tag_index_;
    for (size_t i = 0; i < n_qtags; ++i) {
        if (q_tags[i] >= ti.n_tags) {
            writeEmptyDense(k_out, out_ids, out_dists);
            return;
        }
    }

    const bool use_sq4u_beam = hasSQ4U() && !is_inner_product_ && !sq4u_rec_.empty() && sq4u_stride_ > 0 &&
                               params.sq4u &&
                               (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128);
    constexpr size_t kTagExactThresh = 5000u;
    auto& scratch = ctx.ensureFilterScratch();
    const bool map_ext = !id_to_external_.empty();

    auto dispatch_sq4u = [&](FilterRoutingMode regime, size_t s_live, double sel, const auto& test_pass,
                             const uint32_t* seed_ids, size_t n_seed_ids) {
        const bool coloc_ok = !graph_->hasAnyOverflow() && !sq4u_nbr_blocks_.empty() &&
                              sq4u_nbr_blocks_.size() == graph_->edgeCount() * static_cast<size_t>(sq4u_stride_);
        const int reg_i = static_cast<int>(regime);
        const uint64_t* pf_sig = ti.node_tag_sig_.data();
        auto call = [&]<int STRIDE>() {
            if constexpr (STRIDE <= 64) {
                if (coloc_ok) {
                    searchFilteredSq4uImpl<STRIDE, true>(query, dim, reg_i, s_live, sel, params, ctx, scratch,
                                                         test_pass, false, nullptr, map_ext, out_ids, out_dists,
                                                         seed_ids, n_seed_ids, pf_sig);
                    return;
                }
            }
            searchFilteredSq4uImpl<STRIDE, false>(query, dim, reg_i, s_live, sel, params, ctx, scratch, test_pass,
                                                  false, nullptr, map_ext, out_ids, out_dists, seed_ids, n_seed_ids,
                                                  pf_sig);
        };
        if (sq4u_stride_ == 16)
            call.template operator()<16>();
        else if (sq4u_stride_ == 32)
            call.template operator()<32>();
        else if (sq4u_stride_ == 64)
            call.template operator()<64>();
        else
            call.template operator()<128>();
    };

    if (n_qtags == 1) {
        const uint32_t t0 = q_tags[0];
        const uint64_t p_lo = ti.tag_off_[t0];
        const uint64_t p_hi = ti.tag_off_[t0 + 1u];
        const size_t cnt = static_cast<size_t>(p_hi - p_lo);
        if (cnt == 0) {
            writeEmptyDense(k_out, out_ids, out_dists);
            return;
        }
        const uint32_t* plist = ti.tag_ids_.data() + p_lo;
        if (cnt < kTagExactThresh || !use_sq4u_beam) {
            filteredExactScanImpl(query, dim, plist, cnt, k_out, out_ids, out_dists);
            return;
        }
        const int32_t sid = (t0 < ti.tag_to_sub_.size()) ? ti.tag_to_sub_[t0] : -1;
        if (sid >= 0) {
            const auto& sg = ti.subgraphs_[static_cast<size_t>(sid)];
            if (sq4u_stride_ == 16)
                searchTagSubGraph1Tag<16>(sg, query, dim, params, ctx, out_ids, out_dists);
            else if (sq4u_stride_ == 32)
                searchTagSubGraph1Tag<32>(sg, query, dim, params, ctx, out_ids, out_dists);
            else if (sq4u_stride_ == 64)
                searchTagSubGraph1Tag<64>(sg, query, dim, params, ctx, out_ids, out_dists);
            else
                searchTagSubGraph1Tag<128>(sg, query, dim, params, ctx, out_ids, out_dists);
            return;
        }
        const double sel = static_cast<double>(cnt) / static_cast<double>(n_live);
        const FilterRoutingMode regime = (sel < 0.55) ? FilterRoutingMode::TwoHopGraph : FilterRoutingMode::InlineGraph;
        const uint64_t sig0 = TagIndex::tagSig(t0);
        auto test_fn = [&](uint32_t iid) noexcept -> bool { return ti.nodeHasTag(iid, t0, sig0); };
        dispatch_sq4u(regime, cnt, sel, test_fn, plist, cnt);
        return;
    }

    // Multi-tag query: sort tags by ascending posting length
    uint32_t sorted_tags[16];
    const size_t nt = std::min<size_t>(n_qtags, 16u);
    for (size_t i = 0; i < nt; ++i) sorted_tags[i] = q_tags[i];
    std::sort(sorted_tags, sorted_tags + nt, [&](uint32_t a, uint32_t b) {
        return (ti.tag_off_[a + 1u] - ti.tag_off_[a]) < (ti.tag_off_[b + 1u] - ti.tag_off_[b]);
    });

    const uint32_t t_small = sorted_tags[0];
    const uint64_t p_lo = ti.tag_off_[t_small];
    const uint64_t p_hi = ti.tag_off_[t_small + 1u];
    const size_t small_cnt = static_cast<size_t>(p_hi - p_lo);
    if (small_cnt == 0) {
        writeEmptyDense(k_out, out_ids, out_dists);
        return;
    }
    const uint32_t* plist = ti.tag_ids_.data() + p_lo;
    uint64_t qsig = 0ULL;
    for (size_t i = 0; i < nt; ++i) qsig |= TagIndex::tagSig(sorted_tags[i]);

    auto test_all = [&](uint32_t iid) noexcept -> bool { return ti.nodeHasAllTags(iid, sorted_tags, nt, qsig); };

    if (small_cnt < kTagExactThresh || !use_sq4u_beam) {
        scratch.decoded_ids.clear();
        for (size_t i = 0; i < small_cnt; ++i) {
            if (i + 16 < small_cnt) af_pf_l1(ti.node_tag_sig_.data() + plist[i + 16]);
            const uint32_t iid = plist[i];
            if (ti.nodeHasAllTags(iid, sorted_tags + 1, nt - 1u, qsig)) {
                scratch.decoded_ids.push_back(iid);
            }
        }
        const size_t m_cnt = scratch.decoded_ids.size();
        if (m_cnt == 0) {
            writeEmptyDense(k_out, out_ids, out_dists);
            return;
        }
        filteredExactScanImpl(query, dim, scratch.decoded_ids.data(), m_cnt, k_out, out_ids, out_dists);
        return;
    }

    const int32_t sid = (t_small < ti.tag_to_sub_.size()) ? ti.tag_to_sub_[t_small] : -1;
    if (sid >= 0) {
        const auto& sg = ti.subgraphs_[static_cast<size_t>(sid)];
        uint32_t local_seeds[16];
        size_t n_local_seeds = 0;
        const size_t step = std::max<size_t>(1u, small_cnt / 256u);
        size_t sampled = 0;
        size_t hits = 0;
        for (size_t i = 0; i < small_cnt && sampled < 256u; i += step, ++sampled) {
            if (i + step * 8u < small_cnt) af_pf_l1(ti.node_tag_sig_.data() + plist[i + step * 8u]);
            const uint32_t gid = plist[i];
            if (ti.nodeHasAllTags(gid, sorted_tags + 1, nt - 1u, qsig)) {
                ++hits;
                if (n_local_seeds < 16u) local_seeds[n_local_seeds++] = static_cast<uint32_t>(i);
                if (n_local_seeds == 16u && sampled >= 64u) break;
            }
        }
        const size_t est_inter =
            (hits == 0) ? 0u
                        : static_cast<size_t>(static_cast<double>(small_cnt) * (static_cast<double>(hits) / sampled));
        if (est_inter <= 2048u && small_cnt <= 65536u) {
            scratch.decoded_ids.clear();
            for (size_t i = 0; i < small_cnt; ++i) {
                if (i + 16 < small_cnt) af_pf_l1(ti.node_tag_sig_.data() + plist[i + 16]);
                const uint32_t gid = plist[i];
                if (ti.nodeHasAllTags(gid, sorted_tags + 1, nt - 1u, qsig)) {
                    scratch.decoded_ids.push_back(gid);
                }
            }
            const size_t m_cnt = scratch.decoded_ids.size();
            if (m_cnt == 0) {
                writeEmptyDense(k_out, out_ids, out_dists);
                return;
            }
            if (m_cnt <= kTagExactThresh) {
                filteredExactScanImpl(query, dim, scratch.decoded_ids.data(), m_cnt, k_out, out_ids, out_dists);
                return;
            }
        }
        auto dispatch_sub = [&]<int STRIDE>() {
            searchTagSubGraphFiltered<STRIDE>(sg, query, dim, params, ctx, test_all, local_seeds, n_local_seeds,
                                              ti.node_tag_sig_.data(), out_ids, out_dists);
        };
        if (sq4u_stride_ == 16)
            dispatch_sub.template operator()<16>();
        else if (sq4u_stride_ == 32)
            dispatch_sub.template operator()<32>();
        else if (sq4u_stride_ == 64)
            dispatch_sub.template operator()<64>();
        else
            dispatch_sub.template operator()<128>();
        return;
    }

    if (small_cnt <= 65536u) {
        scratch.decoded_ids.clear();
        for (size_t i = 0; i < small_cnt; ++i) {
            if (i + 16 < small_cnt) af_pf_l1(ti.node_tag_sig_.data() + plist[i + 16]);
            const uint32_t iid = plist[i];
            if (ti.nodeHasAllTags(iid, sorted_tags + 1, nt - 1u, qsig)) {
                scratch.decoded_ids.push_back(iid);
            }
        }
        const size_t m_cnt = scratch.decoded_ids.size();
        if (m_cnt == 0) {
            writeEmptyDense(k_out, out_ids, out_dists);
            return;
        }
        if (m_cnt <= kTagExactThresh || !use_sq4u_beam) {
            filteredExactScanImpl(query, dim, scratch.decoded_ids.data(), m_cnt, k_out, out_ids, out_dists);
            return;
        }
        const double sel = static_cast<double>(m_cnt) / static_cast<double>(n_live);
        const FilterRoutingMode regime = (sel < 0.55) ? FilterRoutingMode::TwoHopGraph : FilterRoutingMode::InlineGraph;
        dispatch_sq4u(regime, m_cnt, sel, test_all, scratch.decoded_ids.data(), m_cnt);
        return;
    }

    // Large smallest posting (> 65536): O(1) strided intersection estimation + seed collection
    uint32_t local_seeds[32];
    size_t n_local_seeds = 0;
    const size_t step = std::max<size_t>(1u, small_cnt / 128u);
    size_t sampled = 0;
    size_t hits = 0;
    for (size_t i = 0; i < small_cnt && sampled < 128u; i += step, ++sampled) {
        const uint32_t iid = plist[i];
        if (ti.nodeHasAllTags(iid, sorted_tags + 1, nt - 1u, qsig)) {
            ++hits;
            if (n_local_seeds < 16u) local_seeds[n_local_seeds++] = iid;
        }
    }
    if (hits == 0) {
        const size_t step2 = std::max<size_t>(1u, small_cnt / 2048u);
        for (size_t i = 0; i < small_cnt && n_local_seeds < 16u; i += step2) {
            const uint32_t iid = plist[i];
            if (ti.nodeHasAllTags(iid, sorted_tags + 1, nt - 1u, qsig)) {
                local_seeds[n_local_seeds++] = iid;
            }
        }
    }
    const size_t est_inter =
        (hits == 0) ? 0u : static_cast<size_t>(static_cast<double>(small_cnt) * (static_cast<double>(hits) / sampled));
    if (est_inter <= kTagExactThresh) {
        scratch.decoded_ids.clear();
        for (size_t i = 0; i < small_cnt; ++i) {
            const uint32_t iid = plist[i];
            if (ti.nodeHasAllTags(iid, sorted_tags + 1, nt - 1u, qsig)) {
                scratch.decoded_ids.push_back(iid);
            }
        }
        const size_t m_cnt = scratch.decoded_ids.size();
        if (m_cnt == 0) {
            writeEmptyDense(k_out, out_ids, out_dists);
            return;
        }
        if (m_cnt <= kTagExactThresh) {
            filteredExactScanImpl(query, dim, scratch.decoded_ids.data(), m_cnt, k_out, out_ids, out_dists);
            return;
        }
        const double sel = static_cast<double>(m_cnt) / static_cast<double>(n_live);
        const FilterRoutingMode regime = (sel < 0.55) ? FilterRoutingMode::TwoHopGraph : FilterRoutingMode::InlineGraph;
        dispatch_sq4u(regime, m_cnt, sel, test_all, scratch.decoded_ids.data(), m_cnt);
        return;
    }

    const double sel = static_cast<double>(est_inter) / static_cast<double>(n_live);
    const FilterRoutingMode regime = (sel < 0.55) ? FilterRoutingMode::TwoHopGraph : FilterRoutingMode::InlineGraph;
    dispatch_sq4u(regime, est_inter, sel, test_all, local_seeds, n_local_seeds);
}

[[gnu::noinline]] void ArcFlareIndex::searchBatchFilteredTags(const float* queries, int nq, int dim,
                                                              const uint64_t* q_indptr, const uint32_t* q_tags,
                                                              const SearchParameters& params, int n_threads,
                                                              uint32_t* out_ids, float* out_dists) const {
    if (nq <= 0 || !queries || !out_ids || !graph_) return;
    const int k_out = (params.k > 0) ? params.k : 1;
    const int nt = resolveSearchThreads(n_threads);
    std::shared_lock<std::shared_mutex> lock(graph_->mutex());
    if (params.sq4u && sq4u_stride_ > 0 && sq4u_stride_ <= 64) ensureSq4uNbrBlocks();

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
    {
        thread_local SearchContext tl_ctx;
#pragma omp for schedule(dynamic, 16)
        for (int q = 0; q < nq; ++q) {
            const uint64_t s = q_indptr ? q_indptr[q] : 0ULL;
            const uint64_t e = q_indptr ? q_indptr[q + 1] : 0ULL;
            searchFilteredTagsLocked(queries + static_cast<size_t>(q) * static_cast<size_t>(dim), dim,
                                     q_tags ? (q_tags + s) : nullptr, static_cast<size_t>(e - s), params, tl_ctx,
                                     out_ids + static_cast<size_t>(q) * static_cast<size_t>(k_out),
                                     out_dists ? (out_dists + static_cast<size_t>(q) * static_cast<size_t>(k_out))
                                               : nullptr);
        }
    }
#else
    (void)nt;
    thread_local SearchContext tl_ctx;
    for (int q = 0; q < nq; ++q) {
        const uint64_t s = q_indptr ? q_indptr[q] : 0ULL;
        const uint64_t e = q_indptr ? q_indptr[q + 1] : 0ULL;
        searchFilteredTagsLocked(
            queries + static_cast<size_t>(q) * static_cast<size_t>(dim), dim, q_tags ? (q_tags + s) : nullptr,
            static_cast<size_t>(e - s), params, tl_ctx, out_ids + static_cast<size_t>(q) * static_cast<size_t>(k_out),
            out_dists ? (out_dists + static_cast<size_t>(q) * static_cast<size_t>(k_out)) : nullptr);
    }
#endif
}

[[gnu::noinline]] int BinaryIndex::searchFiltered(const uint8_t* query, const FilterView& filter, int k, int ef,
                                                  FilteredSearchScratch& scratch, int64_t* out_ids, uint32_t* out_dists,
                                                  float term_eps) const {
    std::shared_lock<std::shared_mutex> lk(rw_mu_);
    return searchFilteredLocked(query, filter, k, ef, scratch, out_ids, out_dists, term_eps);
}

int BinaryIndex::searchFilteredLocked(const uint8_t* query, const FilterView& filter, int k, int ef,
                                      FilteredSearchScratch& scratch, int64_t* out_ids, uint32_t* out_dists,
                                      float term_eps) const {
    (void)term_eps;
    const int k_out = (k > 0) ? k : 1;
    if (!out_ids || !query || n_ == 0 || live_count_ == 0) return writeEmptyBinary(k_out, out_ids, out_dists);

    const size_t n_words = (n_ + 63u) >> 6;
    std::vector<uint64_t> tomb_words(n_words, 0ULL);
    for (size_t i = 0; i < n_; ++i) {
        if (deleted_[i]) tomb_words[i >> 6] |= (1ULL << (i & 63u));
    }

    const size_t s_live = buildInternalAllowBitset(filter, n_, tomb_words.data(), internal_to_external_, scratch);
    if (s_live == 0) return writeEmptyBinary(k_out, out_ids, out_dists);

    const uint64_t* __restrict__ allow = scratch.allow_words.data();
    const FilterRoutingMode regime = chooseRegime(s_live, live_count_, k_out);

    if (regime == FilterRoutingMode::ExactScan) {
        scratch.decoded_ids.resize(s_live + 16u);
        const size_t cnt = extractSetBits(allow, n_, scratch.decoded_ids.data());
        return filteredExactScanImpl(query, scratch.decoded_ids.data(), cnt, k_out, out_ids, out_dists);
    }

    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> q_words(stride_words_, 0ULL);
    packVector(query, q_words.data());
    const uint64_t* __restrict__ qp = q_words.data();

    const size_t ef_eff = static_cast<size_t>(std::max(ef, k_out));
    std::vector<uint8_t> vis(n_, 0);
    using Entry = std::pair<uint32_t, uint32_t>;
    std::vector<Entry> cand;
    std::vector<Entry> nav_res;
    std::vector<Entry> match_res;
    cand.reserve(ef_eff * 2);

    auto push_cand = [&](Entry e) {
        cand.push_back(e);
        std::push_heap(cand.begin(), cand.end(), std::greater<Entry>{});
    };
    auto push_bounded = [](std::vector<Entry>& heap, size_t cap, Entry e) {
        if (heap.size() < cap) {
            heap.push_back(e);
            if (heap.size() == cap) std::make_heap(heap.begin(), heap.end());
        } else if (e.first < heap.front().first || (e.first == heap.front().first && e.second < heap.front().second)) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = e;
            std::push_heap(heap.begin(), heap.end());
        }
    };

    auto seed_node = [&](uint32_t id) {
        if (id >= n_ || deleted_[id] || vis[id]) return;
        const bool pass = testBit(allow, n_, id);
        if (regime == FilterRoutingMode::InlineGraph && !pass) return;
        vis[id] = 1;
        const uint32_t d = hammingDist(qp, codePtr(id), stride_words_);
        push_cand({d, id});
        push_bounded(nav_res, ef_eff, {d, id});
        if (pass) push_bounded(match_res, ef_eff, {d, id});
    };

    if (entry_point_ < n_) seed_node(entry_point_);
    if (match_res.empty() || regime == FilterRoutingMode::TwoHopGraph) {
        const size_t stride = std::max<size_t>(1u, s_live / 16u);
        size_t seen = 0, seeded = 0;
        for (size_t wi = 0; wi < n_words && seeded < 16u; ++wi) {
            uint64_t w = allow[wi];
            while (w != 0 && seeded < 16u) {
                const uint32_t bit = static_cast<uint32_t>(std::countr_zero(w));
                w &= (w - 1ULL);
                if (seen++ % stride == 0) {
                    seed_node(static_cast<uint32_t>(wi << 6) + bit);
                    ++seeded;
                }
            }
        }
    }

    if (regime == FilterRoutingMode::TwoHopGraph) scratch.prepareBridgeSeen();
    std::vector<uint32_t> bridges;
    const int bridge_cap = 6;

    while (!cand.empty()) {
        const Entry top = cand.front();
        std::pop_heap(cand.begin(), cand.end(), std::greater<Entry>{});
        cand.pop_back();
        if (match_res.size() >= ef_eff && top.first > match_res.front().first) break;

        const uint32_t x = top.second;
        const uint32_t* nbrs = l0_.data() + static_cast<size_t>(x) * l0_stride_;
        const uint32_t deg = nbrs[0];
        auto& batch_ids = scratch.batch_ids;
        batch_ids.clear();
        bridges.clear();

        for (uint32_t j = 1; j <= deg; ++j) {
            const uint32_t nb = nbrs[j];
            if (nb >= n_ || deleted_[nb]) continue;
            if (testBit(allow, n_, nb)) {
                if (!vis[nb]) {
                    vis[nb] = 1;
                    batch_ids.push_back(nb);
                }
            } else if (regime == FilterRoutingMode::TwoHopGraph && !scratch.bridge_vis.checkAndMark(nb) &&
                       static_cast<int>(bridges.size()) < bridge_cap) {
                bridges.push_back(nb);
            }
        }

        if (regime == FilterRoutingMode::TwoHopGraph && !bridges.empty() &&
            (batch_ids.empty() || static_cast<int>(batch_ids.size()) * 2 < static_cast<int>(deg))) {
            const int two_hop_cap = std::max(16, static_cast<int>(deg) * 2);
            for (uint32_t br : bridges) {
                const uint32_t* bnbrs = l0_.data() + static_cast<size_t>(br) * l0_stride_;
                const uint32_t bdeg = bnbrs[0];
                for (uint32_t j = 1; j <= bdeg && static_cast<int>(batch_ids.size()) < two_hop_cap; ++j) {
                    const uint32_t g = bnbrs[j];
                    if (g < n_ && !deleted_[g] && !vis[g] && testBit(allow, n_, g)) {
                        vis[g] = 1;
                        batch_ids.push_back(g);
                    }
                }
            }
        }

        for (uint32_t u : batch_ids) {
            const uint32_t d = hammingDist(qp, codePtr(u), stride_words_);
            if (match_res.size() < ef_eff || d < match_res.front().first) {
                push_cand({d, u});
                push_bounded(nav_res, ef_eff, {d, u});
                push_bounded(match_res, ef_eff, {d, u});
            }
        }

        if (regime == FilterRoutingMode::TwoHopGraph && match_res.size() < static_cast<size_t>(k_out)) {
            for (uint32_t br : bridges) {
                if (!vis[br]) {
                    vis[br] = 1;
                    const uint32_t d = hammingDist(qp, codePtr(br), stride_words_);
                    if (nav_res.size() < ef_eff || d < nav_res.front().first) {
                        push_cand({d, br});
                        push_bounded(nav_res, ef_eff, {d, br});
                    }
                }
            }
        }
    }

    if (static_cast<int>(match_res.size()) < k_out && static_cast<int>(s_live) > static_cast<int>(match_res.size())) {
        for (size_t wi = 0; wi < n_words; ++wi) {
            uint64_t w = allow[wi];
            while (w != 0) {
                const uint32_t bit = static_cast<uint32_t>(std::countr_zero(w));
                w &= (w - 1ULL);
                const uint32_t id = static_cast<uint32_t>(wi << 6) + bit;
                if (id < n_ && !vis[id]) {
                    const uint32_t d = hammingDist(qp, codePtr(id), stride_words_);
                    push_bounded(match_res, static_cast<size_t>(k_out), {d, id});
                }
            }
        }
    }

    std::sort(match_res.begin(), match_res.end());
    const int got = std::min(k_out, static_cast<int>(match_res.size()));
    for (int i = 0; i < got; ++i) {
        const uint32_t iid = match_res[static_cast<size_t>(i)].second;
        out_ids[i] = (iid < internal_to_external_.size()) ? static_cast<int64_t>(internal_to_external_[iid])
                                                          : static_cast<int64_t>(iid);
        if (out_dists) out_dists[i] = match_res[static_cast<size_t>(i)].first;
    }
    for (int i = got; i < k_out; ++i) {
        out_ids[i] = -1;
        if (out_dists) out_dists[i] = UINT32_MAX;
    }
    return got;
}

[[gnu::noinline]] void BinaryIndex::searchBatchFiltered(const uint8_t* queries, size_t nq, const FilterView* filters,
                                                        size_t n_filters, int k, int ef, int64_t* out_ids,
                                                        uint32_t* out_dists, int n_threads, float term_eps) const {
    if (nq == 0 || !queries || !out_ids) return;
    std::shared_lock<std::shared_mutex> lk(rw_mu_);
    const size_t k_out = static_cast<size_t>(k > 0 ? k : 1);
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
#pragma omp parallel num_threads(nt)
    {
        thread_local FilteredSearchScratch tl_scratch;
#pragma omp for schedule(dynamic, 4)
        for (size_t q = 0; q < nq; ++q) {
            const FilterView fv = (n_filters == 0) ? FilterView::none() : (n_filters == 1) ? filters[0] : filters[q];
            searchFilteredLocked(queries + q * num_bytes_, fv, k, ef, tl_scratch, out_ids + q * k_out,
                                 out_dists ? (out_dists + q * k_out) : nullptr, term_eps);
        }
    }
#else
    (void)n_threads;
    thread_local FilteredSearchScratch tl_scratch;
    for (size_t q = 0; q < nq; ++q) {
        const FilterView fv = (n_filters == 0) ? FilterView::none() : (n_filters == 1) ? filters[0] : filters[q];
        searchFilteredLocked(queries + q * num_bytes_, fv, k, ef, tl_scratch, out_ids + q * k_out,
                             out_dists ? (out_dists + q * k_out) : nullptr, term_eps);
    }
#endif
}

} // namespace ArcFlare
