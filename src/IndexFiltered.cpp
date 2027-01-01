// src/IndexFiltered.cpp
// Cold-split 3-Regime Selectivity-Adaptive Filtered Search for ArcFlareIndex and BinaryIndex.
// Separated into its own translation unit so unfiltered hot loops incur 0.0% regression.

#include "arcflare/BinaryIndex.hpp"
#include "arcflare/BinaryIO.hpp"
#include "arcflare/Filter.hpp"
#include "arcflare/HammingSIMD.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/unordered_dense.h"
#include "IndexInternal.hpp"
#include "IndexSearchInternal.hpp"
#include "StreamHashInternal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <shared_mutex>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ArcFlare {

namespace detail {
extern thread_local int tl_filtered_scan_ef;
extern thread_local int tl_filtered_scan_rerank_n;
struct ScopedFilteredScanEf {
    int prev;
    explicit ScopedFilteredScanEf(int ef) noexcept : prev(tl_filtered_scan_ef) { tl_filtered_scan_ef = ef; }
    ~ScopedFilteredScanEf() noexcept { tl_filtered_scan_ef = prev; }
};
struct ScopedFilteredScanRerank {
    int prev;
    explicit ScopedFilteredScanRerank(int rr) noexcept : prev(tl_filtered_scan_rerank_n) {
        tl_filtered_scan_rerank_n = rr;
    }
    ~ScopedFilteredScanRerank() noexcept { tl_filtered_scan_rerank_n = prev; }
};
} // namespace detail

namespace {

template <class IdAtFn, class DistAtFn>
inline void writeDirectPoolAndPad(int pool_sz, int k_out, const std::vector<uint32_t>& id_to_external,
                                  uint32_t* __restrict__ out_ids, float* __restrict__ out_dists, IdAtFn&& id_at,
                                  DistAtFn&& dist_at) noexcept {
    const int got = std::min(k_out, pool_sz);
    const bool has_ext = !id_to_external.empty();
    const size_t ext_n = id_to_external.size();
    for (int i = 0; i < got; ++i) {
        const uint32_t iid = id_at(i);
        out_ids[i] = (has_ext && iid < ext_n) ? id_to_external[iid] : iid;
        if (out_dists) out_dists[i] = dist_at(i);
    }
    for (int i = got; i < k_out; ++i) {
        out_ids[i] = UINT32_MAX;
        if (out_dists) out_dists[i] = std::numeric_limits<float>::max();
    }
}

template <int STRIDE>
inline void unpackSq4uRecToQperm(const uint8_t* __restrict__ rec, int8_t* __restrict__ qperm, int32_t& qq2) noexcept {
    int32_t s2 = 0;
    for (int o = 0; o < STRIDE;) {
#if defined(__AVX512BW__)
        const int w = (STRIDE - o >= 64) ? 64 : (STRIDE - o >= 32) ? 32 : 16;
#else
        const int w = (STRIDE - o >= 32) ? 32 : 16;
#endif
        for (int i = 0; i < w; ++i) {
            const uint8_t b = rec[o + i];
            const int8_t qe = static_cast<int8_t>((b & 0x0Fu) << 1);
            const int8_t qo = static_cast<int8_t>(((b >> 4) & 0x0Fu) << 1);
            qperm[2 * o + i] = qe;
            qperm[2 * o + w + i] = qo;
            s2 += static_cast<int32_t>(qe) * qe + static_cast<int32_t>(qo) * qo;
        }
        o += w;
    }
    qq2 = s2;
}

struct alignas(64) PaddedMutex {
    std::mutex m;
};

template <class RRVec, class IdAtFn, class EvalS8Fn>
inline void rerankRawS8AndWriteOut(RRVec& rr, size_t rr_n, int k_out, const int8_t* __restrict__ s8_base,
                                   size_t s8_stride, const std::vector<uint32_t>& id_to_external,
                                   uint32_t* __restrict__ out_ids, float* __restrict__ out_dists, IdAtFn&& id_at,
                                   EvalS8Fn&& eval_s8) {
    rr.resize(rr_n);
    for (size_t i = 0; i < rr_n; ++i) {
        if (i + 4u < rr_n) {
            const int8_t* pf = s8_base + static_cast<size_t>(id_at(i + 4u)) * s8_stride;
            af_pf_l1(pf);
            if (s8_stride > 64u) af_pf_l1(pf + 64);
        }
        const uint32_t id = id_at(i);
        rr[i] = {eval_s8(id), id};
    }
    const int got = std::min<int>(k_out, static_cast<int>(rr_n));
    if (got > 0) {
        std::partial_sort(rr.begin(), rr.begin() + got, rr.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    const bool has_ext = !id_to_external.empty();
    const size_t ext_n = id_to_external.size();
    for (int i = 0; i < got; ++i) {
        const uint32_t iid = rr[static_cast<size_t>(i)].second;
        out_ids[i] = (has_ext && iid < ext_n) ? id_to_external[iid] : iid;
        if (out_dists) out_dists[i] = rr[static_cast<size_t>(i)].first;
    }
    for (int i = got; i < k_out; ++i) {
        out_ids[i] = UINT32_MAX;
        if (out_dists) out_dists[i] = std::numeric_limits<float>::max();
    }
}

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
        if (params.rerank_n < 0) {
            writeDirectPoolAndPad(
                pool_sz, k_out, id_to_external_, out_ids, out_dists,
                [&](int i) noexcept { return IntBeamPool::rawid(pool.ids_[i]); },
                [&](int i) noexcept { return ec.i32_to_dist1(pool.dists_[i]); });
            return;
        }
        const size_t rr_n = static_cast<size_t>(std::min(pool_sz, std::max(params.rerank_n, k_out * 4)));
        auto& rr = scratch.match_res;
        const bool use_raw_s8 = !use_ip && !is_angular_ && has_raw_u8_ && !raw_s8_.empty() && raw_u8_dpad_ > 0 &&
                                rawNodeCount() >= graph_->size();
        if (use_raw_s8) {
            rerankRawS8AndWriteOut(
                rr, rr_n, k_out, raw_s8_.data(), static_cast<size_t>(raw_u8_dpad_), id_to_external_, out_ids, out_dists,
                [&](size_t i) noexcept { return IntBeamPool::rawid(pool.ids_[i]); },
                [&](uint32_t id) { return evalRawS8Float(id, query); });
            return;
        }
        rerankExactFp16AndWriteOut(
            rr, rr_n, k_out, query, use_dim, D, raw_base, has_raw, use_ip, id_to_external_, out_ids, out_dists,
            [&](size_t i) noexcept { return IntBeamPool::rawid(pool.ids_[i]); },
            [use_ip](const float* q, const uint16_t* r0, const uint16_t* r1, const uint16_t* r2, const uint16_t* r3,
                     int dim, float* d4) noexcept {
                if (use_ip) {
                    ip_f32_fp16_4x(q, r0, r1, r2, r3, dim, d4);
                } else {
                    l2_sq_f32_fp16_4x(q, r0, r1, r2, r3, dim, d4);
                }
            },
            [use_ip](const float* q, const uint16_t* r, int dim) noexcept {
                return use_ip ? ip_f32_fp16(q, r, dim) : l2_sq_f32_fp16(q, r, dim);
            },
            [&](uint32_t id) { return evalExactStoreDist(query, id, nullptr); });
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
    const int ef_eff_scan = std::max(params.ef > 0 ? params.ef : std::max(64, k_out), k_out);
    detail::ScopedFilteredScanEf ef_guard(ef_eff_scan);
    detail::ScopedFilteredScanRerank rr_guard(params.rerank_n);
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

        if (regime == FilterRoutingMode::ExactScan || graph_->edgeCount() == 0) {
            scratch.decoded_ids.resize(s_live + 16u);
            const size_t cnt = extractSetBits(allow, N, scratch.decoded_ids.data());
            filteredExactScanImpl(query, dim, scratch.decoded_ids.data(), cnt, k_out, out_ids, out_dists);
            return;
        }
    }

    if (graph_->edgeCount() == 0) {
        // Large-N on-the-fly bitmask with skip_global_graph=True: materialize matching live IDs and exact-scan.
        scratch.decoded_ids.clear();
        for (size_t i = 0; i < N; ++i) {
            const uint32_t iid = static_cast<uint32_t>(i);
            if (graph_->isTombstone(iid)) continue;
            const uint32_t qid = (map_ext && iid < id_to_external_.size()) ? id_to_external_[iid] : iid;
            const bool b = testBit(otf_bits, otf_nbits, qid);
            if (filter.invert ? !b : b) scratch.decoded_ids.push_back(iid);
        }
        if (scratch.decoded_ids.empty()) {
            writeEmptyDense(k_out, out_ids, out_dists);
            return;
        }
        filteredExactScanImpl(query, dim, scratch.decoded_ids.data(), scratch.decoded_ids.size(), k_out, out_ids,
                              out_dists);
        return;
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
    auto push_bounded = [](auto& heap, size_t cap, Entry e) {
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
    if (use_sq4u_beam && !match_res.empty() && params.rerank_n >= 0) {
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
#pragma omp for schedule(dynamic, 1)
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

struct ArcFlareIndex::TagIndexExt {
    size_t n_nodes = 0;
    size_t n_words = 0;
    int sq4u_stride = 0;

    // Dense bitsets for super-heavy tags (>= kHeavyTagThresh docs)
    std::vector<int32_t> tag_to_heavy;
    std::vector<std::vector<uint64_t, AlignedAlloc<uint64_t, 64>>> heavy_bits;

    // Contiguous packed SQ4U arena for small tags (64 < cnt < kTagExactThresh)
    std::vector<int64_t> tag_to_packed_off; // byte offset in small_packed_arena, or -1
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> small_packed_arena;

    // TagSubGraph 64B-aligned colocated adjacency + SQ4U buffer (indexed by subgraph id sid)
    // Layout per node lid: [adj_row (uint32_t[sg.stride]) | pad to 64B | sq4u_code (uint8_t[sq4u_stride])]
    std::vector<size_t> sg_coloc_adj_bytes;
    std::vector<size_t> sg_coloc_stride;
    std::vector<std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>> sg_coloc;
};

namespace {

constexpr size_t kTagExactThresh = 5000u;
constexpr size_t kHeavyTagThresh = 32000u;

template <int STRIDE, class PrepFn, class FallbackFn, class PassFn>
void searchPackedSmallTagSq4u(const uint8_t* __restrict__ packed_base, const uint32_t* __restrict__ plist, size_t cnt,
                              const float* __restrict__ query, int use_dim, int D,
                              const uint16_t* __restrict__ raw_base, bool has_raw, const int8_t* __restrict__ s8_base,
                              size_t s8_stride, bool use_raw_s8, float sq4u_step, int k_out, int ef, int rerank_n,
                              const std::vector<uint32_t>& id_to_external, uint32_t* __restrict__ out_ids,
                              float* __restrict__ out_dists, const uint64_t* __restrict__ heavy_bits,
                              const PassFn* pass_fn, const uint64_t* __restrict__ pf_sig_base, PrepFn&& prep_fn,
                              FallbackFn&& fallback_dist) {
    thread_local std::vector<int8_t, AlignedAlloc<int8_t, 64>> tl_q_sq4u;
    int32_t qq2 = 0;
    prep_fn(query, tl_q_sq4u, qq2);
    const float h2 = (sq4u_step * 0.5f) * (sq4u_step * 0.5f);
    const Sq4uEvalCtx<STRIDE> ec(tl_q_sq4u.data(), qq2, sq4u_step, h2, 0.0);

    const bool skip_rerank = (rerank_n < 0);
    const size_t rr_cap =
        skip_rerank ? static_cast<size_t>(k_out)
                    : static_cast<size_t>((ef > 0 && ef <= 32) ? std::max(k_out * 2, 24) : std::max(k_out * 4, 48));
    const size_t rr_n = std::min<size_t>(cnt, rr_cap);
    using SqEntry = std::pair<int32_t, uint32_t>;
    thread_local std::vector<SqEntry> heap;
    heap.clear();
    heap.reserve(rr_n + 1u);

    auto push_sq = [&](int32_t s, uint32_t iid) {
        if (heap.size() < rr_n) {
            heap.emplace_back(s, iid);
            if (heap.size() == rr_n) std::make_heap(heap.begin(), heap.end());
        } else if (s < heap.front().first || (s == heap.front().first && iid < heap.front().second)) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = {s, iid};
            std::push_heap(heap.begin(), heap.end());
        }
    };

    size_t i = 0;
#if defined(__AVX512BW__) || defined(__AVX2__)
    constexpr size_t kPfDist = (STRIDE <= 32) ? 64u : 32u;
    auto eval_pass_mask8 = [&](size_t base) noexcept -> int {
        if (heavy_bits) {
            int pm = 0;
            for (int b = 0; b < 8; ++b) {
                const uint32_t id = plist[base + static_cast<size_t>(b)];
                pm |= static_cast<int>((heavy_bits[id >> 6] >> (id & 63u)) & 1ULL) << b;
            }
            return pm;
        }
        if (pass_fn) {
            int pm = 0;
            for (int b = 0; b < 8; ++b) {
                const uint32_t id = plist[base + static_cast<size_t>(b)];
                if ((*pass_fn)(id)) pm |= (1 << b);
            }
            return pm;
        }
        return 0xFF;
    };
    auto eval_and_push8 = [&](size_t base, int pass_mask) {
        if (pass_mask == 0) return;
        const __m256i vs8 = ec.eval8_contig_i32(packed_base + base * static_cast<size_t>(STRIDE));
        const int32_t thr = (heap.size() == rr_n) ? heap.front().first : std::numeric_limits<int32_t>::max();
        int mask =
            (thr == std::numeric_limits<int32_t>::max()) ? 0xFF : af_cmpgt_i32_mask8(_mm256_set1_epi32(thr), vs8);
        mask &= pass_mask;
        if (!mask) return;
        alignas(32) int32_t s8[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
        while (mask) {
            const int b = std::countr_zero(static_cast<unsigned>(mask));
            mask &= mask - 1;
            push_sq(s8[b], plist[base + static_cast<size_t>(b)]);
        }
    };

    // 4x8 unrolled contiguous SIMD scan (32 records per iter) with +32..+64 lookahead prefetch.
    for (; i + 32u <= cnt; i += 32u) {
        if (i + kPfDist < cnt) {
            const uint8_t* pf_base = packed_base + (i + kPfDist) * static_cast<size_t>(STRIDE);
            const size_t pf_bytes = std::min<size_t>(cnt - (i + kPfDist), 32u) * static_cast<size_t>(STRIDE);
            for (size_t off = 0; off < pf_bytes; off += 64u) af_pf_l1(pf_base + off);
            if (pf_sig_base) {
                const size_t pf_end = std::min<size_t>(cnt, i + kPfDist + 32u);
                for (size_t pi = i + kPfDist; pi < pf_end; ++pi) af_pf_l1(pf_sig_base + plist[pi]);
            }
        }
        const int pm0 = eval_pass_mask8(i);
        const int pm1 = eval_pass_mask8(i + 8u);
        const int pm2 = eval_pass_mask8(i + 16u);
        const int pm3 = eval_pass_mask8(i + 24u);
        if ((pm0 | pm1 | pm2 | pm3) == 0) continue;
        eval_and_push8(i, pm0);
        eval_and_push8(i + 8u, pm1);
        eval_and_push8(i + 16u, pm2);
        eval_and_push8(i + 24u, pm3);
    }
    for (; i + 8u <= cnt; i += 8u) {
        if (i + kPfDist <= cnt) {
            const uint8_t* pf_base = packed_base + (i + kPfDist) * static_cast<size_t>(STRIDE);
            const size_t pf_bytes = std::min<size_t>(cnt - (i + kPfDist), 8u) * static_cast<size_t>(STRIDE);
            for (size_t off = 0; off < pf_bytes; off += 64u) af_pf_l1(pf_base + off);
            if (pf_sig_base) {
                const size_t pf_end = std::min<size_t>(cnt, i + kPfDist + 8u);
                for (size_t pi = i + kPfDist; pi < pf_end; ++pi) af_pf_l1(pf_sig_base + plist[pi]);
            }
        }
        eval_and_push8(i, eval_pass_mask8(i));
    }
#endif
    for (; i < cnt; ++i) {
        if (i + 4u < cnt) {
            __builtin_prefetch(packed_base + (i + 4u) * static_cast<size_t>(STRIDE), 0, 1);
            if (heavy_bits)
                __builtin_prefetch(heavy_bits + (plist[i + 4u] >> 6), 0, 1);
            else if (pf_sig_base)
                af_pf_l1(pf_sig_base + plist[i + 4u]);
        }
        const uint32_t id = plist[i];
        if (heavy_bits) {
            if (((heavy_bits[id >> 6] >> (id & 63u)) & 1ULL) == 0ULL) continue;
        } else if (pass_fn && !(*pass_fn)(id)) {
            continue;
        }
        const int32_t s = sq4u::S_kernel(packed_base + i * static_cast<size_t>(STRIDE), ec.uq, STRIDE);
        push_sq(s, id);
    }

    const size_t n_rr = heap.size();
    if (n_rr == 0) {
        for (int j = 0; j < k_out; ++j) {
            out_ids[j] = UINT32_MAX;
            if (out_dists) out_dists[j] = std::numeric_limits<float>::max();
        }
        return;
    }

    if (skip_rerank) {
        std::sort(heap.begin(), heap.end());
        writeDirectPoolAndPad(
            static_cast<int>(n_rr), k_out, id_to_external, out_ids, out_dists,
            [&](int j) noexcept { return heap[static_cast<size_t>(j)].second; },
            [&](int j) noexcept { return ec.i32_to_dist1(heap[static_cast<size_t>(j)].first); });
        return;
    }

    thread_local std::vector<std::pair<float, uint32_t>, AlignedAlloc<std::pair<float, uint32_t>, 64>> rr;
    if (use_raw_s8) {
        rerankRawS8AndWriteOut(
            rr, n_rr, k_out, s8_base, s8_stride, id_to_external, out_ids, out_dists,
            [&](size_t j) noexcept { return heap[j].second; }, fallback_dist);
        return;
    }
    rerankExactFp16AndWriteOut(
        rr, n_rr, k_out, query, use_dim, D, raw_base, has_raw, false, id_to_external, out_ids, out_dists,
        [&](size_t j) noexcept { return heap[j].second; },
        [](const float* q, const uint16_t* r0, const uint16_t* r1, const uint16_t* r2, const uint16_t* r3, int dim,
           float* d4) noexcept { l2_sq_f32_fp16_4x(q, r0, r1, r2, r3, dim, d4); },
        [](const float* q, const uint16_t* r, int dim) noexcept { return l2_sq_f32_fp16(q, r, dim); }, fallback_dist);
}

} // namespace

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

    // Pass 1: parallel count per internal document (no shared tag_off_ writes).
#ifdef _OPENMP
#pragma omp parallel for if (n_docs >= 4096u) schedule(static, 1024)
#endif
    for (size_t d = 0; d < n_docs; ++d) {
        const uint32_t iid = ext_to_int(static_cast<uint32_t>(d));
        if (iid >= N) continue;
        const uint64_t s = doc_indptr[d];
        const uint64_t e = doc_indptr[d + 1];
        uint32_t cnt = 0;
        for (uint64_t p = s; p < e; ++p) {
            if (doc_tags[p] < n_tags) ++cnt;
        }
        ti->doc_tag_off_[iid + 1u] = cnt;
    }

    for (size_t i = 1; i <= N; ++i) ti->doc_tag_off_[i] += ti->doc_tag_off_[i - 1u];

    // Pass 2: parallel scatter into doc_tags_, compute node_tag_sig_, and sort each doc's tag list.
    ti->doc_tags_.resize(ti->doc_tag_off_[N]);
#ifdef _OPENMP
#pragma omp parallel for if (n_docs >= 4096u) schedule(static, 1024)
#endif
    for (size_t d = 0; d < n_docs; ++d) {
        const uint32_t iid = ext_to_int(static_cast<uint32_t>(d));
        if (iid >= N) continue;
        const uint64_t s = doc_indptr[d];
        const uint64_t e = doc_indptr[d + 1];
        const uint32_t dst_lo = ti->doc_tag_off_[iid];
        uint32_t dst = dst_lo;
        uint64_t sig = 0ULL;
        for (uint64_t p = s; p < e; ++p) {
            const uint32_t t = doc_tags[p];
            if (t < n_tags) {
                ti->doc_tags_[dst++] = t;
                sig |= TagIndex::tagSig(t);
            }
        }
        ti->node_tag_sig_[iid] = sig;
        if (dst - dst_lo > 1u) {
            std::sort(ti->doc_tags_.begin() + dst_lo, ti->doc_tags_.begin() + dst);
        }
    }

    // Pass 3: build inverted lists in internal ID order [0..N-1] so each posting list is sorted by internal ID.
#ifdef _OPENMP
    const int max_nt = omp_get_max_threads();
    const int max_p = (n_tags > 0) ? std::max(1, static_cast<int>((64ULL << 20) / (n_tags * sizeof(uint32_t)))) : 1;
    const int P = (max_nt > 1 && N >= 4096u && n_tags <= 262144u) ? std::min(max_nt, max_p) : 1;
#else
    const int P = 1;
#endif
    if (P > 1) {
        std::vector<uint32_t> chunk_hist(static_cast<size_t>(P) * n_tags, 0u);
#ifdef _OPENMP
#pragma omp parallel for num_threads(P) schedule(static)
#endif
        for (int c = 0; c < P; ++c) {
            const uint32_t lo_id = static_cast<uint32_t>((static_cast<uint64_t>(c) * N) / static_cast<uint64_t>(P));
            const uint32_t hi_id = static_cast<uint32_t>((static_cast<uint64_t>(c + 1) * N) / static_cast<uint64_t>(P));
            uint32_t* h = chunk_hist.data() + static_cast<size_t>(c) * n_tags;
            for (uint32_t iid = lo_id; iid < hi_id; ++iid) {
                const uint32_t lo = ti->doc_tag_off_[iid];
                const uint32_t hi = ti->doc_tag_off_[iid + 1u];
                for (uint32_t p = lo; p < hi; ++p) ++h[ti->doc_tags_[p]];
            }
        }
#ifdef _OPENMP
#pragma omp parallel for if (n_tags >= 4096u) num_threads(P) schedule(static)
#endif
        for (size_t t = 0; t < n_tags; ++t) {
            uint32_t sum = 0;
            for (int c = 0; c < P; ++c) {
                const size_t idx = static_cast<size_t>(c) * n_tags + t;
                const uint32_t cnt = chunk_hist[idx];
                chunk_hist[idx] = sum;
                sum += cnt;
            }
            ti->tag_off_[t + 1u] = sum;
        }
        for (size_t t = 1; t <= n_tags; ++t) ti->tag_off_[t] += ti->tag_off_[t - 1u];
        ti->tag_ids_.resize(ti->tag_off_[n_tags]);
#ifdef _OPENMP
#pragma omp parallel for num_threads(P) schedule(static)
#endif
        for (int c = 0; c < P; ++c) {
            const uint32_t lo_id = static_cast<uint32_t>((static_cast<uint64_t>(c) * N) / static_cast<uint64_t>(P));
            const uint32_t hi_id = static_cast<uint32_t>((static_cast<uint64_t>(c + 1) * N) / static_cast<uint64_t>(P));
            uint32_t* h = chunk_hist.data() + static_cast<size_t>(c) * n_tags;
            for (uint32_t iid = lo_id; iid < hi_id; ++iid) {
                const uint32_t lo = ti->doc_tag_off_[iid];
                const uint32_t hi = ti->doc_tag_off_[iid + 1u];
                for (uint32_t p = lo; p < hi; ++p) {
                    const uint32_t t = ti->doc_tags_[p];
                    ti->tag_ids_[ti->tag_off_[t] + h[t]++] = iid;
                }
            }
        }
    } else {
        for (uint32_t iid = 0; iid < static_cast<uint32_t>(N); ++iid) {
            const uint32_t lo = ti->doc_tag_off_[iid];
            const uint32_t hi = ti->doc_tag_off_[iid + 1u];
            for (uint32_t p = lo; p < hi; ++p) ++ti->tag_off_[static_cast<size_t>(ti->doc_tags_[p]) + 1u];
        }
        for (size_t t = 1; t <= n_tags; ++t) ti->tag_off_[t] += ti->tag_off_[t - 1u];
        ti->tag_ids_.resize(ti->tag_off_[n_tags]);
        std::vector<uint64_t> tag_cur(ti->tag_off_.begin(), ti->tag_off_.end());
        for (uint32_t iid = 0; iid < static_cast<uint32_t>(N); ++iid) {
            const uint32_t lo = ti->doc_tag_off_[iid];
            const uint32_t hi = ti->doc_tag_off_[iid + 1u];
            for (uint32_t p = lo; p < hi; ++p) {
                const uint32_t t = ti->doc_tags_[p];
                ti->tag_ids_[tag_cur[t]++] = iid;
            }
        }
    }

    tag_index_ = std::move(ti);
    const bool can_sq4u = hasSQ4U() && !is_inner_product_ && !sq4u_rec_.empty() &&
                          (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128);
    if (can_sq4u) {
        buildTagSubGraphs(*tag_index_);
    }

    auto ext = std::make_shared<TagIndexExt>();
    ext->n_nodes = N;
    ext->n_words = (N + 63u) >> 6;
    ext->sq4u_stride = can_sq4u ? sq4u_stride_ : 0;
    populateTagIndexExtBase(*tag_index_, *ext, can_sq4u);

    if (can_sq4u) {
        const size_t stride = static_cast<size_t>(sq4u_stride_);
        const uint8_t* __restrict__ sq4u_base = sq4u_rec_.data();
        // 3. TagSubGraph colocated adjacency + SQ4U packing (sg_coloc).
        //    Only pad adj to 64B when SQ4U stride >= 64 (AVX-512 aligned loads); for stride 16/32
        //    the kernels use unaligned loads so tight packing eliminates wasted cache-line padding
        //    (e.g. M=23, stride=32 -> 96B + 32B = exact 128B [2 CL] instead of 160B [3 CL]).
        const size_t n_subs = tag_index_->subgraphs_.size();
        ext->sg_coloc_adj_bytes.resize(n_subs);
        ext->sg_coloc_stride.resize(n_subs);
        ext->sg_coloc.resize(n_subs);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (size_t sid = 0; sid < n_subs; ++sid) {
            auto& sg = tag_index_->subgraphs_[sid];
            const size_t adj_raw_bytes = static_cast<size_t>(sg.stride) * sizeof(uint32_t);
            const size_t adj_bytes = (stride >= 64u) ? ((adj_raw_bytes + 63u) & ~size_t(63u)) : adj_raw_bytes;
            const size_t coloc_stride = adj_bytes + stride;
            ext->sg_coloc_adj_bytes[sid] = adj_bytes;
            ext->sg_coloc_stride[sid] = coloc_stride;
            auto& buf = ext->sg_coloc[sid];
            buf.assign(static_cast<size_t>(sg.n) * coloc_stride, 0);
            for (uint32_t lid = 0; lid < sg.n; ++lid) {
                if (lid + 8u < sg.n) {
                    const uint8_t* pf = sq4u_base + static_cast<size_t>(sg.gids[lid + 8u]) * stride;
                    for (size_t off = 0; off < stride; off += 64u) af_pf_l1(pf + off);
                }
                uint8_t* dst = buf.data() + static_cast<size_t>(lid) * coloc_stride;
                std::memcpy(dst, sg.adj.data() + static_cast<size_t>(lid) * sg.stride, adj_raw_bytes);
                std::memcpy(dst + adj_bytes, sq4u_base + static_cast<size_t>(sg.gids[lid]) * stride, stride);
            }
            // Free duplicate un-colocated adjacency buffer once packed into sg_coloc.
            std::vector<uint32_t, AlignedAlloc<uint32_t, 64>>().swap(sg.adj);
        }
    }

    tag_index_->ext_ = std::move(ext);
}

__attribute__((noinline, cold)) void ArcFlareIndex::populateTagIndexExtBase(const TagIndex& ti, TagIndexExt& ext,
                                                                            bool can_sq4u) const {
    const size_t n_tags = ti.n_tags;
    // 1. Dense bitsets for super-heavy tags (>= kHeavyTagThresh)
    ext.tag_to_heavy.assign(n_tags, -1);
    std::vector<uint32_t> heavy_tags;
    for (size_t t = 0; t < n_tags; ++t) {
        const size_t cnt = static_cast<size_t>(ti.tag_off_[t + 1u] - ti.tag_off_[t]);
        if (cnt >= kHeavyTagThresh) {
            ext.tag_to_heavy[t] = static_cast<int32_t>(heavy_tags.size());
            heavy_tags.push_back(static_cast<uint32_t>(t));
        }
    }
    ext.heavy_bits.resize(heavy_tags.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (size_t hi = 0; hi < heavy_tags.size(); ++hi) {
        const uint32_t t = heavy_tags[hi];
        auto& bits = ext.heavy_bits[hi];
        bits.assign(ext.n_words, 0ULL);
        const uint64_t lo = ti.tag_off_[t];
        const uint64_t hi_off = ti.tag_off_[t + 1u];
        const uint32_t* plist = ti.tag_ids_.data() + lo;
        const size_t cnt = static_cast<size_t>(hi_off - lo);
        for (size_t i = 0; i < cnt; ++i) {
            const uint32_t id = plist[i];
            bits[id >> 6] |= (1ULL << (id & 63u));
        }
    }

    // 2. Contiguous packed SQ4U arena for small tags (64 < cnt < kTagExactThresh)
    if (can_sq4u && !sq4u_rec_.empty() && sq4u_stride_ > 0) {
        const size_t stride = static_cast<size_t>(sq4u_stride_);
        ext.tag_to_packed_off.assign(n_tags, -1);
        std::vector<uint32_t> small_tags;
        size_t total_bytes = 0;
        for (size_t t = 0; t < n_tags; ++t) {
            const size_t cnt = static_cast<size_t>(ti.tag_off_[t + 1u] - ti.tag_off_[t]);
            if (cnt > 64u && cnt < kTagExactThresh) {
                ext.tag_to_packed_off[t] = static_cast<int64_t>(total_bytes);
                small_tags.push_back(static_cast<uint32_t>(t));
                const size_t bytes = (cnt * stride + 63u) & ~size_t(63u);
                total_bytes += bytes;
            }
        }
        ext.small_packed_arena.resize(total_bytes, 0);
        const uint8_t* __restrict__ sq4u_base = sq4u_rec_.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
        for (size_t si = 0; si < small_tags.size(); ++si) {
            const uint32_t t = small_tags[si];
            const uint64_t lo = ti.tag_off_[t];
            const uint64_t hi_off = ti.tag_off_[t + 1u];
            const size_t cnt = static_cast<size_t>(hi_off - lo);
            const uint32_t* plist = ti.tag_ids_.data() + lo;
            uint8_t* dst = ext.small_packed_arena.data() + ext.tag_to_packed_off[t];
            for (size_t i = 0; i < cnt; ++i) {
                if (i + 8u < cnt) {
                    const uint8_t* pf = sq4u_base + static_cast<size_t>(plist[i + 8u]) * stride;
                    for (size_t off = 0; off < stride; off += 64u) af_pf_l1(pf + off);
                }
                std::memcpy(dst + i * stride, sq4u_base + static_cast<size_t>(plist[i]) * stride, stride);
            }
        }
    }
}

__attribute__((noinline, cold)) void ArcFlareIndex::saveTagIndex(const std::string& dir) const {
    const std::string path = dir + "/mt_tags.bin";
    if (!tag_index_ || !graph_) {
        io::remove_if_exists(path);
        return;
    }
    const auto& ti = *tag_index_;
    io::AtomicOutFile out(path, "saveTagIndex", size_t{1} << 20);
    std::ofstream& file = out.stream();
    detail::StreamHash hash;
    detail::HashingOutBuf hashing(file.rdbuf(), hash);
    std::ostream os(&hashing);

    auto wr = [&](const auto& v) { io::write_pod(os, v); };
    auto wr_vec = [&](const auto& vec) {
        const uint64_t n = static_cast<uint64_t>(vec.size());
        wr(n);
        if (n > 0) io::write_span(os, vec.data(), static_cast<size_t>(n));
    };

    constexpr uint32_t kMagic = 0x47544641u; // "AFTG"
    constexpr uint32_t kVer = 1u;
    const uint64_t n = static_cast<uint64_t>(graph_->size());
    const uint64_t fp = rawFingerprint();
    wr(kMagic);
    wr(kVer);
    wr(n);
    wr(fp);
    wr(static_cast<uint64_t>(ti.n_docs));
    wr(static_cast<uint64_t>(ti.n_tags));

    wr_vec(ti.tag_off_);
    wr_vec(ti.tag_ids_);
    wr_vec(ti.doc_tag_off_);
    wr_vec(ti.doc_tags_);
    wr_vec(ti.node_tag_sig_);
    wr_vec(ti.tag_to_sub_);

    const uint64_t n_subs = static_cast<uint64_t>(ti.subgraphs_.size());
    const int32_t saved_sq4u_stride = ti.ext_ ? ti.ext_->sq4u_stride : 0;
    wr(n_subs);
    wr(saved_sq4u_stride);
    for (size_t sid = 0; sid < ti.subgraphs_.size(); ++sid) {
        const auto& sg = ti.subgraphs_[sid];
        wr(sg.n);
        wr(sg.M);
        wr(sg.stride);
        wr(sg.entry);
        const uint64_t gids_off =
            sg.gids ? static_cast<uint64_t>(sg.gids - ti.tag_ids_.data()) : std::numeric_limits<uint64_t>::max();
        wr(gids_off);
        wr_vec(sg.adj);
        if (ti.ext_ && sid < ti.ext_->sg_coloc.size()) {
            wr(static_cast<uint64_t>(ti.ext_->sg_coloc_adj_bytes[sid]));
            wr(static_cast<uint64_t>(ti.ext_->sg_coloc_stride[sid]));
            wr_vec(ti.ext_->sg_coloc[sid]);
        } else {
            const uint64_t zero = 0;
            wr(zero);
            wr(zero);
            wr(zero);
        }
    }

    os.flush();
    if (!os) throw std::runtime_error("saveTagIndex: write error on " + path);
    const uint64_t digest = hash.finish();
    io::write_pod(file, digest);
    out.commit();
}

__attribute__((noinline, cold)) void ArcFlareIndex::loadTagIndex(const std::string& dir) {
    tag_index_.reset();
    const std::string path = dir + "/mt_tags.bin";
    if (!std::filesystem::exists(path)) return;
    if (!graph_) throw std::runtime_error("loadTagIndex: graph not initialized");

    io::BufferedIn bio(path, std::ios::binary, size_t{1} << 20);
    std::ifstream& file = bio.stream;
    if (!file) throw std::runtime_error("loadTagIndex: cannot open " + path);
    detail::StreamHash hash;
    detail::HashingInBuf hashing(file.rdbuf(), hash);
    std::istream is(&hashing);

    auto rd = [&](auto& v) -> bool { return io::read_pod(is, v); };
    auto rd_vec = [&](auto& vec, uint64_t max_elems = (uint64_t{1} << 34)) -> bool {
        uint64_t n = 0;
        if (!rd(n) || n > max_elems || n > vec.max_size()) return false;
        vec.resize(static_cast<size_t>(n));
        if (n == 0) return true;
        return io::read_span(is, vec.data(), static_cast<size_t>(n));
    };

    uint32_t magic = 0, ver = 0;
    uint64_t n = 0, fp = 0, n_docs = 0, n_tags = 0;
    if (!rd(magic) || !rd(ver) || !rd(n) || !rd(fp) || !rd(n_docs) || !rd(n_tags)) {
        throw std::runtime_error("loadTagIndex: truncated header in " + path);
    }
    if (magic != 0x47544641u || ver != 1u) {
        throw std::runtime_error("loadTagIndex: invalid magic/version in " + path);
    }
    if (n != static_cast<uint64_t>(graph_->size())) {
        throw std::runtime_error("loadTagIndex: node count mismatch in " + path);
    }
    if (fp != rawFingerprint()) {
        throw std::runtime_error("loadTagIndex: raw fingerprint mismatch in " + path);
    }

    auto ti = std::make_unique<TagIndex>();
    ti->n_docs = static_cast<size_t>(n_docs);
    ti->n_tags = static_cast<size_t>(n_tags);
    if (!rd_vec(ti->tag_off_) || !rd_vec(ti->tag_ids_) || !rd_vec(ti->doc_tag_off_) || !rd_vec(ti->doc_tags_) ||
        !rd_vec(ti->node_tag_sig_) || !rd_vec(ti->tag_to_sub_)) {
        throw std::runtime_error("loadTagIndex: corrupt CSR arrays in " + path);
    }
    if (ti->tag_off_.size() != static_cast<size_t>(n_tags) + 1u ||
        ti->doc_tag_off_.size() != static_cast<size_t>(n) + 1u || ti->node_tag_sig_.size() != static_cast<size_t>(n)) {
        throw std::runtime_error("loadTagIndex: CSR dimension mismatch in " + path);
    }

    uint64_t n_subs = 0;
    int32_t saved_sq4u_stride = 0;
    if (!rd(n_subs) || !rd(saved_sq4u_stride) || n_subs > ti->n_tags + 1u) {
        throw std::runtime_error("loadTagIndex: invalid subgraph count in " + path);
    }
    ti->subgraphs_.resize(static_cast<size_t>(n_subs));
    std::vector<size_t> coloc_adj_bytes(static_cast<size_t>(n_subs), 0);
    std::vector<size_t> coloc_stride(static_cast<size_t>(n_subs), 0);
    std::vector<std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>> coloc(static_cast<size_t>(n_subs));

    for (size_t sid = 0; sid < static_cast<size_t>(n_subs); ++sid) {
        auto& sg = ti->subgraphs_[sid];
        uint64_t gids_off = 0, cab = 0, cs = 0;
        if (!rd(sg.n) || !rd(sg.M) || !rd(sg.stride) || !rd(sg.entry) || !rd(gids_off) || !rd_vec(sg.adj) || !rd(cab) ||
            !rd(cs) || !rd_vec(coloc[sid])) {
            throw std::runtime_error("loadTagIndex: corrupt subgraph in " + path);
        }
        if (gids_off != std::numeric_limits<uint64_t>::max()) {
            if (gids_off > ti->tag_ids_.size() || sg.n > ti->tag_ids_.size() - gids_off) {
                throw std::runtime_error("loadTagIndex: subgraph gids offset out of bounds in " + path);
            }
            sg.gids = ti->tag_ids_.data() + gids_off;
        } else {
            sg.gids = nullptr;
        }
        coloc_adj_bytes[sid] = static_cast<size_t>(cab);
        coloc_stride[sid] = static_cast<size_t>(cs);
    }

    uint64_t stored_digest = 0;
    if (!io::read_pod(file, stored_digest) || file.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("loadTagIndex: missing/corrupt trailer in " + path);
    }
    if (hash.finish() != stored_digest) {
        throw std::runtime_error("loadTagIndex: checksum mismatch in " + path);
    }

    const size_t N = static_cast<size_t>(n);
    if (N > 0 && n_docs > 0 && n_tags > 0) {
        const bool can_sq4u = hasSQ4U() && !is_inner_product_ && !sq4u_rec_.empty() &&
                              (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128);
        auto ext = std::make_shared<TagIndexExt>();
        ext->n_nodes = N;
        ext->n_words = (N + 63u) >> 6;
        ext->sq4u_stride = can_sq4u ? sq4u_stride_ : 0;
        populateTagIndexExtBase(*ti, *ext, can_sq4u);
        if (can_sq4u && saved_sq4u_stride == ext->sq4u_stride && n_subs > 0) {
            ext->sg_coloc_adj_bytes = std::move(coloc_adj_bytes);
            ext->sg_coloc_stride = std::move(coloc_stride);
            ext->sg_coloc = std::move(coloc);
        }
        ti->ext_ = std::move(ext);
    }
    tag_index_ = std::move(ti);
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
        sg.M = (cnt >= 200000u) ? 31u : 23u;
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
            return l2_sq_s8_s8(sv, su, D);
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

    auto build_one_node = [&]<int STRIDE>(
                              TagIndex::TagSubGraph& sg, std::vector<PaddedMutex>* locks, int ef_c, size_t keep_cap,
                              float alpha, uint32_t u, VisitedHashTable& vis_ht, std::vector<uint64_t>& vis,
                              std::vector<uint32_t>& dirty, std::vector<int8_t, AlignedAlloc<int8_t, 64>>& qbuf,
                              IntBeamPool& ilp, std::vector<std::pair<int32_t, uint32_t>>& cands,
                              std::vector<std::pair<float, uint32_t>>& exact_cands, std::vector<uint32_t>& pruned) {
        const uint32_t n = sg.n;
        const size_t n_words = (static_cast<size_t>(n) + 63u) >> 6;
        const bool use_ht = (n >= 32768u);
        if (use_ht) {
            vis_ht.reset(2048, n);
        } else if (vis.size() < n_words) {
            vis.assign(n_words, 0ULL);
        }
        bool vis_spilled = !use_ht;
        LocalVisGuard vguard{vis, dirty};

        auto check_vis = [&](uint32_t id) noexcept -> bool {
            if (!vis_spilled) {
                if (vis_ht.can_fit(1)) return vis_ht.check_and_mark(id);
                if (vis.size() < n_words) vis.assign(n_words, 0ULL);
                if (vis_ht.epoch_mode_) {
                    const uint32_t g = vis_ht.gen_;
                    for (uint32_t v : vis_ht.table_) {
                        if ((v >> 24) == g) {
                            const uint32_t vid = v & 0x00FFFFFFu;
                            const uint32_t w = vid >> 6;
                            const uint64_t m = 1ULL << (vid & 63u);
                            if (vis[w] == 0ULL) dirty.push_back(w);
                            vis[w] |= m;
                        }
                    }
                } else {
                    for (uint32_t vid : vis_ht.table_) {
                        if (vid != VisitedHashTable::kEmpty) {
                            const uint32_t w = vid >> 6;
                            const uint64_t m = 1ULL << (vid & 63u);
                            if (vis[w] == 0ULL) dirty.push_back(w);
                            vis[w] |= m;
                        }
                    }
                }
                vis_spilled = true;
            }
            return checkAndMarkLocalVis(id, vis, dirty);
        };

        const uint32_t u_gid = sg.gids[u];
        // Reuse pre-encoded sq4u_rec_ directly (zero SRHT/PCA/FP16 decode, thread-safe, 0 extra RAM).
        qbuf.resize(static_cast<size_t>(STRIDE) * 2u);
        int32_t qq2 = 0;
        unpackSq4uRecToQperm<STRIDE>(sq4u_base + static_cast<size_t>(u_gid) * STRIDE, qbuf.data(), qq2);
        const Sq4uEvalCtx<STRIDE> ec(qbuf.data(), qq2, sq4u_step_, sq4u_h2, 0.0);

        ilp.reset(ef_c);
        cands.clear();
        check_vis(u);

        auto seed_node = [&](uint32_t sid) {
            if (sid < n && !check_vis(sid)) {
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

        constexpr int kRecCl = (STRIDE + 63) / 64;
        uint32_t unvis_ids[32];
        const uint8_t* unvis_ptrs[32];

        while (ilp.has_next()) {
            const uint32_t x = ilp.pop();
            if (ilp.cur_ < ilp.size_) {
                const uint32_t nxt = IntBeamPool::rawid(ilp.ids_[ilp.cur_]);
                af_pf_l1(sg.adj.data() + static_cast<size_t>(nxt) * sg.stride);
            }
            uint32_t* row = sg.adj.data() + static_cast<size_t>(x) * sg.stride;
            uint32_t local_nbrs[32];
            uint32_t deg = 0;
            if (locks) {
                // Lock-free atomic relaxed snapshot of in-place progressive Vamana row.
                deg = std::min(std::atomic_ref<uint32_t>(row[0]).load(std::memory_order_acquire), std::min(sg.M, 32u));
                for (uint32_t j = 0; j < deg; ++j)
                    local_nbrs[j] = std::atomic_ref<uint32_t>(row[1u + j]).load(std::memory_order_relaxed);
            } else {
                deg = std::min(row[0], std::min(sg.M, 32u));
            }
            const uint32_t* nbrs = locks ? local_nbrs : (row + 1u);

            int ucnt = 0;
            for (uint32_t j = 0; j < deg; ++j) {
                if (j + 4u < deg) {
                    const uint32_t pf_nb = nbrs[j + 4u];
                    if (pf_nb < n) __builtin_prefetch(sq4u_base + static_cast<size_t>(sg.gids[pf_nb]) * STRIDE, 0, 1);
                }
                const uint32_t nb = nbrs[j];
                if (nb < n && !check_vis(nb)) {
                    const uint8_t* vp = sq4u_base + static_cast<size_t>(sg.gids[nb]) * STRIDE;
                    if (ucnt < 16) {
                        for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                    }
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

        uint32_t* urow = sg.adj.data() + static_cast<size_t>(u) * sg.stride;
        // Retain nearest keep_cap plus strided long-range visited candidates and existing neighbors
        // so alpha-RNG RobustPrune always sees cross-cluster bridge candidates.
        exact_cands.clear();
        const size_t rem = cands.size() - keep_n;
        constexpr size_t kExtraLong = 64u;
        const size_t extra_n = std::min<size_t>(rem, kExtraLong);
        exact_cands.reserve(keep_n + extra_n + sg.M);
        for (size_t ci = 0; ci < keep_n; ++ci) {
            if (fast_u8 && ci + 4u < keep_n) {
                const uint32_t pf_gid = sg.gids[cands[ci + 4u].second];
                const int8_t* pf_ptr = s8_base + static_cast<size_t>(pf_gid) * s8_pad;
                af_pf_l1(pf_ptr);
                if (D > 64) af_pf_l1(pf_ptr + 64);
            }
            const uint32_t c = cands[ci].second;
            if (c != u) exact_cands.emplace_back(fast_dist(u_gid, sg.gids[c]), c);
        }
        for (size_t ei = 0; ei < extra_n; ++ei) {
            const uint32_t c = cands[keep_n + (ei * rem) / extra_n].second;
            if (c != u) exact_cands.emplace_back(fast_dist(u_gid, sg.gids[c]), c);
        }
        {
            const uint32_t cur_deg =
                locks ? std::min(std::atomic_ref<uint32_t>(urow[0]).load(std::memory_order_acquire), sg.M)
                      : std::min(urow[0], sg.M);
            for (uint32_t j = 0; j < cur_deg; ++j) {
                const uint32_t nb =
                    locks ? std::atomic_ref<uint32_t>(urow[1u + j]).load(std::memory_order_relaxed) : urow[1u + j];
                if (nb < n && nb != u) exact_cands.emplace_back(fast_dist(u_gid, sg.gids[nb]), nb);
            }
        }
        std::sort(exact_cands.begin(), exact_cands.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
        });
        exact_cands.erase(std::unique(exact_cands.begin(), exact_cands.end(),
                                      [](const auto& a, const auto& b) { return a.second == b.second; }),
                          exact_cands.end());

        // alpha-RNG RobustPrune in ascending d_uc order
        pruned.clear();
        for (size_t ci = 0; ci < exact_cands.size() && pruned.size() < sg.M; ++ci) {
            if (fast_u8 && ci + 1u < exact_cands.size()) {
                const int8_t* pf_ptr = s8_base + static_cast<size_t>(sg.gids[exact_cands[ci + 1u].second]) * s8_pad;
                af_pf_l1(pf_ptr);
                if (D > 64) af_pf_l1(pf_ptr + 64);
            }
            const float d_uc = exact_cands[ci].first;
            const uint32_t c = exact_cands[ci].second;
            bool occl = false;
            if (fast_u8 && !pruned.empty()) {
                const int8_t* pf_p0 = s8_base + static_cast<size_t>(sg.gids[pruned[0]]) * s8_pad;
                af_pf_l1(pf_p0);
                if (D > 64) af_pf_l1(pf_p0 + 64);
            }
            for (size_t pi = 0; pi < pruned.size(); ++pi) {
                if (fast_u8 && pi + 1u < pruned.size()) {
                    const int8_t* pf_p = s8_base + static_cast<size_t>(sg.gids[pruned[pi + 1u]]) * s8_pad;
                    af_pf_l1(pf_p);
                    if (D > 64) af_pf_l1(pf_p + 64);
                }
                const float d_pc = fast_dist(sg.gids[pruned[pi]], sg.gids[c]);
                if (alpha * d_pc < d_uc) {
                    occl = true;
                    break;
                }
            }
            if (!occl) pruned.push_back(c);
        }
        if (pruned.empty() && !exact_cands.empty()) pruned.push_back(exact_cands[0].second);

        const uint32_t new_deg = static_cast<uint32_t>(pruned.size());
        if (locks) {
            std::lock_guard<std::mutex> lk((*locks)[u & 4095u].m);
            for (uint32_t j = 0; j < new_deg; ++j)
                std::atomic_ref<uint32_t>(urow[1u + j]).store(pruned[j], std::memory_order_relaxed);
            std::atomic_ref<uint32_t>(urow[0]).store(new_deg, std::memory_order_release);
        } else {
            urow[0] = new_deg;
            std::memcpy(urow + 1u, pruned.data(), new_deg * sizeof(uint32_t));
        }

        // Attach reverse edges in-place while preserving alpha-RNG diversity when a neighbor list is full.
        auto try_replace_full = [&](uint32_t v_gid, uint32_t vdeg, auto read_nb, auto write_nb) {
            const float d_vu = fast_dist(v_gid, u_gid);
            int occl_j = -1;
            float best_occl_d = -1.0f;
            int worst_j = -1;
            float worst_d = -1.0f;
            for (uint32_t j = 0; j < vdeg; ++j) {
                const uint32_t p = read_nb(j);
                if (p >= n) continue;
                const float d_vp = fast_dist(v_gid, sg.gids[p]);
                const float d_pu = fast_dist(sg.gids[p], u_gid);
                if (d_vp <= d_vu && alpha * d_pu < d_vu) return;
                if (d_vu < d_vp && alpha * d_pu < d_vp && d_vp > best_occl_d) {
                    occl_j = static_cast<int>(j);
                    best_occl_d = d_vp;
                }
                if (d_vp > worst_d) {
                    worst_j = static_cast<int>(j);
                    worst_d = d_vp;
                }
            }
            if (occl_j >= 0) {
                write_nb(static_cast<uint32_t>(occl_j), u);
            } else if (worst_j >= 0 && d_vu < worst_d) {
                write_nb(static_cast<uint32_t>(worst_j), u);
            }
        };
        for (uint32_t v : pruned) {
            const uint32_t v_gid = sg.gids[v];
            uint32_t* vrow = sg.adj.data() + static_cast<size_t>(v) * sg.stride;
            if (locks) {
                std::lock_guard<std::mutex> lk((*locks)[v & 4095u].m);
                const uint32_t vdeg =
                    std::min(std::atomic_ref<uint32_t>(vrow[0]).load(std::memory_order_relaxed), sg.M);
                bool dup = false;
                for (uint32_t j = 0; j < vdeg; ++j) {
                    if (std::atomic_ref<uint32_t>(vrow[1u + j]).load(std::memory_order_relaxed) == u) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                if (vdeg < sg.M) {
                    std::atomic_ref<uint32_t>(vrow[1u + vdeg]).store(u, std::memory_order_relaxed);
                    std::atomic_ref<uint32_t>(vrow[0]).store(vdeg + 1u, std::memory_order_release);
                } else if (sg.M > 0) {
                    try_replace_full(
                        v_gid, vdeg,
                        [&](uint32_t j) noexcept {
                            return std::atomic_ref<uint32_t>(vrow[1u + j]).load(std::memory_order_relaxed);
                        },
                        [&](uint32_t j, uint32_t val) noexcept {
                            std::atomic_ref<uint32_t>(vrow[1u + j]).store(val, std::memory_order_relaxed);
                        });
                }
            } else {
                const uint32_t vdeg = std::min(vrow[0], sg.M);
                bool dup = false;
                for (uint32_t j = 0; j < vdeg; ++j) {
                    if (vrow[1u + j] == u) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                if (vdeg < sg.M) {
                    vrow[1u + vdeg] = u;
                    vrow[0] = vdeg + 1u;
                } else if (sg.M > 0) {
                    try_replace_full(
                        v_gid, vdeg, [&](uint32_t j) noexcept { return vrow[1u + j]; },
                        [&](uint32_t j, uint32_t val) noexcept { vrow[1u + j] = val; });
                }
            }
        }
    };

    auto run_for_stride = [&]<int STRIDE>() {
    // sg.gids is sorted by BFS-reordered internal ID; shuffle visit order per pass to keep cross-cluster edges.
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (size_t si = 0; si < small_subs.size(); ++si) {
            auto& sg = ti.subgraphs_[small_subs[si]];
            VisitedHashTable vis_ht;
            std::vector<uint64_t> vis;
            std::vector<uint32_t> dirty;
            std::vector<int8_t, AlignedAlloc<int8_t, 64>> qbuf;
            IntBeamPool ilp;
            std::vector<std::pair<int32_t, uint32_t>> cands;
            std::vector<std::pair<float, uint32_t>> exact_cands;
            std::vector<uint32_t> pruned;
            std::vector<uint32_t> order(sg.n);
            std::iota(order.begin(), order.end(), 0u);
            for (int pass = 0; pass < 2; ++pass) {
                const int ef_c = (pass == 0) ? 64 : 96;
                const size_t keep_cap = (pass == 0) ? 48u : 64u;
                const float alpha = (pass == 0) ? 1.0f : 1.2f;
                std::mt19937_64 rng(0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(small_subs[si]) << 32) ^
                                    static_cast<uint64_t>(pass));
                std::shuffle(order.begin(), order.end(), rng);
                for (uint32_t idx_u = 0; idx_u < sg.n; ++idx_u) {
                    build_one_node.template operator()<STRIDE>(sg, nullptr, ef_c, keep_cap, alpha, order[idx_u], vis_ht,
                                                               vis, dirty, qbuf, ilp, cands, exact_cands, pruned);
                }
            }
        }

        if (!large_subs.empty()) {
            std::vector<PaddedMutex> locks(4096);
            for (uint32_t sid : large_subs) {
                auto& sg = ti.subgraphs_[sid];
                std::vector<uint32_t> order(sg.n);
                std::iota(order.begin(), order.end(), 0u);
                for (int pass = 0; pass < 2; ++pass) {
                    const int ef_c = (pass == 0) ? 32 : 64;
                    const size_t keep_cap = (pass == 0) ? 32u : 48u;
                    const float alpha = (pass == 0) ? 1.0f : 1.2f;
                    std::mt19937_64 rng(0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(sid) << 32) ^
                                        static_cast<uint64_t>(pass));
                    std::shuffle(order.begin(), order.end(), rng);
#ifdef _OPENMP
#pragma omp parallel
#endif
                    {
                        VisitedHashTable vis_ht;
                        std::vector<uint64_t> vis;
                        std::vector<uint32_t> dirty;
                        std::vector<int8_t, AlignedAlloc<int8_t, 64>> qbuf;
                        IntBeamPool ilp;
                        std::vector<std::pair<int32_t, uint32_t>> cands;
                        std::vector<std::pair<float, uint32_t>> exact_cands;
                        std::vector<uint32_t> pruned;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 256)
#endif
                        for (uint32_t idx_u = 0; idx_u < sg.n; ++idx_u) {
                            build_one_node.template operator()<STRIDE>(sg, &locks, ef_c, keep_cap, alpha, order[idx_u],
                                                                       vis_ht, vis, dirty, qbuf, ilp, cands,
                                                                       exact_cands, pruned);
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

    const auto* ext = tag_index_ ? tag_index_->ext_.get() : nullptr;
    const size_t sid = tag_index_ ? static_cast<size_t>(&sg - tag_index_->subgraphs_.data()) : SIZE_MAX;
    const bool has_coloc =
        ext && sid < ext->sg_coloc.size() && ext->sq4u_stride == STRIDE && !ext->sg_coloc[sid].empty();
    const uint8_t* __restrict__ coloc_base = has_coloc ? ext->sg_coloc[sid].data() : nullptr;
    const size_t coloc_adj_bytes = has_coloc ? ext->sg_coloc_adj_bytes[sid] : 0u;
    const size_t coloc_stride = has_coloc ? ext->sg_coloc_stride[sid] : 0u;
    const uint8_t* __restrict__ sq4u_base = sq4u_rec_.data();
    const uint32_t* __restrict__ gids = sg.gids;
    const uint32_t* __restrict__ adj = sg.adj.data();
    const uint32_t stride = sg.stride;

    const size_t vis_words = (static_cast<size_t>(n) + 63u) >> 6;
    const bool use_ht = (n >= 32768u && ef <= 64);
    if (use_ht)
        ctx.vis_ht.reset(2048, n);
    else
        clear_dirty_vis_bitset(vis_words, ctx.vis, ctx.vis_dirty);
    bool vis_spilled = !use_ht;
    VisDirtyGuard vis_guard{vis_words, ctx, vis_spilled};

    auto check_vis = [&](uint32_t id) noexcept -> bool {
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

    auto node_sq4u = [&](uint32_t lid) noexcept -> const uint8_t* {
        return has_coloc ? (coloc_base + static_cast<size_t>(lid) * coloc_stride + coloc_adj_bytes)
                         : (sq4u_base + static_cast<size_t>(gids[lid]) * STRIDE);
    };
    auto node_row = [&](uint32_t lid) noexcept -> const uint32_t* {
        return has_coloc ? reinterpret_cast<const uint32_t*>(coloc_base + static_cast<size_t>(lid) * coloc_stride)
                         : (adj + static_cast<size_t>(lid) * stride);
    };

    ctx.ilp.reset(ef);
    auto seed_lid = [&](uint32_t lid) {
        if (lid < n && !check_vis(lid)) {
            const int32_t s = sq4u::S_kernel(node_sq4u(lid), ec.uq, STRIDE);
            ctx.ilp.insert(lid, s);
        }
    };
    seed_lid(sg.entry);
    if (n > 8u) {
        for (uint32_t i = 1; i <= 4; ++i) seed_lid((n * i) / 5u);
    }

    constexpr int kRecCl = (STRIDE + 63) / 64;
    constexpr int kPopCap = (STRIDE <= 32) ? 4 : ((STRIDE <= 64) ? 3 : 2);
    uint32_t unvis_ids[128];
    const uint8_t* unvis_ptrs[128];

    while (ctx.ilp.has_next()) {
        uint32_t pop_ids[4];
        int m = 0;
        while (m < kPopCap && ctx.ilp.has_next()) pop_ids[m++] = ctx.ilp.pop();
        if (ctx.ilp.cur_ < ctx.ilp.size_) {
            const uint32_t nxt = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]);
            const uint32_t* nrow = node_row(nxt);
            af_pf_l1(nrow);
            if (coloc_adj_bytes > 64u) af_pf_l1(reinterpret_cast<const uint8_t*>(nrow) + 64);
            if constexpr (STRIDE <= 64) {
                if (ctx.ilp.cur_ + 1 < ctx.ilp.size_) {
                    const uint32_t nxt2 = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_ + 1]);
                    af_pf_l1(node_row(nxt2));
                }
            }
        }
        int ucnt = 0;
        for (int b = 0; b < m; ++b) {
            const uint32_t* row = node_row(pop_ids[b]);
            const uint32_t deg = row[0];
            for (uint32_t j = 1; j <= deg; ++j) {
                if (j + 4 <= deg) {
                    const uint32_t pf_nb = row[j + 4];
                    if (pf_nb < n) {
                        __builtin_prefetch(node_sq4u(pf_nb), 0, 1);
                        if constexpr (STRIDE <= 64) {
                            __builtin_prefetch(node_row(pf_nb), 0, 1);
                        }
                    }
                }
                const uint32_t nb = row[j];
                if (nb < n && !check_vis(nb)) {
                    const uint8_t* vp = node_sq4u(nb);
                    if (ucnt < 16) {
                        for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                    }
                    if (ucnt < 128) {
                        unvis_ids[ucnt] = nb;
                        unvis_ptrs[ucnt] = vp;
                        ++ucnt;
                    }
                }
            }
        }
        if (ucnt > 0)
            sq4u_score_unvis_lp<STRIDE, 0, true, IntBeamPool, false>(ec, unvis_ids, unvis_ptrs, ucnt, ctx.ilp);
    }

    if (params.rerank_n < 0) {
        writeDirectPoolAndPad(
            ctx.ilp.size_, k_out, id_to_external_, out_ids, out_dists,
            [&](int i) noexcept { return gids[IntBeamPool::rawid(ctx.ilp.ids_[i])]; },
            [&](int i) noexcept { return ec.i32_to_dist1(ctx.ilp.dists_[i]); });
        return;
    }
    const int rr_n = std::min(ctx.ilp.size_, std::max(params.rerank_n, std::max(k_out * 2, std::clamp(ef, 24, 96))));
    auto& rr = ctx.ensureFilterScratch().match_res;
    const bool use_raw_s8 = !use_ip && !is_angular_ && has_raw_u8_ && !raw_s8_.empty() && raw_u8_dpad_ > 0 &&
                            rawNodeCount() >= graph_->size();
    if (use_raw_s8) {
        rerankRawS8AndWriteOut(
            rr, static_cast<size_t>(rr_n), k_out, raw_s8_.data(), static_cast<size_t>(raw_u8_dpad_), id_to_external_,
            out_ids, out_dists, [&](size_t i) noexcept { return gids[IntBeamPool::rawid(ctx.ilp.ids_[i])]; },
            [&](uint32_t id) { return evalRawS8Float(id, query); });
        return;
    }
    rerankExactFp16AndWriteOut(
        rr, static_cast<size_t>(rr_n), k_out, query, use_dim, D, raw_base, has_raw, false, id_to_external_, out_ids,
        out_dists, [&](size_t i) noexcept { return gids[IntBeamPool::rawid(ctx.ilp.ids_[i])]; },
        [](const float* q, const uint16_t* r0, const uint16_t* r1, const uint16_t* r2, const uint16_t* r3, int dim,
           float* d4) noexcept { l2_sq_f32_fp16_4x(q, r0, r1, r2, r3, dim, d4); },
        [](const float* q, const uint16_t* r, int dim) noexcept { return l2_sq_f32_fp16(q, r, dim); },
        [&](uint32_t id) { return evalExactStoreDist(query, id, nullptr); });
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
    const int ef_nav = std::clamp(ef_match * 4, ef_match, 2048);
    const int D = prop_.dimension;
    const int use_dim = (dim > 0 && dim < D) ? dim : D;
    const bool has_raw = !raw_flat_.empty();
    const uint16_t* __restrict__ raw_base = has_raw ? raw_flat_.data() : nullptr;

    int32_t sq4u_qq2 = 0;
    prepareSq4uQueryFloat(query, ctx.q_sq4u, sq4u_qq2);
    const float sq4u_h2 = (sq4u_step_ * 0.5f) * (sq4u_step_ * 0.5f);
    const Sq4uEvalCtx<STRIDE> ec(ctx.q_sq4u.data(), sq4u_qq2, sq4u_step_, sq4u_h2, 0.0);

    const auto* ext = tag_index_ ? tag_index_->ext_.get() : nullptr;
    const size_t sid = tag_index_ ? static_cast<size_t>(&sg - tag_index_->subgraphs_.data()) : SIZE_MAX;
    const bool has_coloc =
        ext && sid < ext->sg_coloc.size() && ext->sq4u_stride == STRIDE && !ext->sg_coloc[sid].empty();
    const uint8_t* __restrict__ coloc_base = has_coloc ? ext->sg_coloc[sid].data() : nullptr;
    const size_t coloc_adj_bytes = has_coloc ? ext->sg_coloc_adj_bytes[sid] : 0u;
    const size_t coloc_stride = has_coloc ? ext->sg_coloc_stride[sid] : 0u;
    const uint8_t* __restrict__ sq4u_base = sq4u_rec_.data();
    const uint32_t* __restrict__ gids = sg.gids;
    const uint32_t* __restrict__ adj = sg.adj.data();
    const uint32_t stride = sg.stride;

    const size_t vis_words = (static_cast<size_t>(n) + 63u) >> 6;
    const bool use_ht = (n >= 32768u && ef_match <= 64);
    if (use_ht)
        ctx.vis_ht.reset(2048, n);
    else
        clear_dirty_vis_bitset(vis_words, ctx.vis, ctx.vis_dirty);
    bool vis_spilled = !use_ht;
    VisDirtyGuard vis_guard{vis_words, ctx, vis_spilled};

    auto check_vis = [&](uint32_t id) noexcept -> bool {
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

    auto node_sq4u = [&](uint32_t lid) noexcept -> const uint8_t* {
        return has_coloc ? (coloc_base + static_cast<size_t>(lid) * coloc_stride + coloc_adj_bytes)
                         : (sq4u_base + static_cast<size_t>(gids[lid]) * STRIDE);
    };
    auto node_row = [&](uint32_t lid) noexcept -> const uint32_t* {
        return has_coloc ? reinterpret_cast<const uint32_t*>(coloc_base + static_cast<size_t>(lid) * coloc_stride)
                         : (adj + static_cast<size_t>(lid) * stride);
    };

    ctx.ilp.reset(ef_nav);
    thread_local IntBeamPool tl_match_ilp;
    tl_match_ilp.reset(ef_match);

    auto seed_lid = [&](uint32_t lid) {
        if (lid < n && !check_vis(lid)) {
            const uint32_t gid = gids[lid];
            const int32_t s = sq4u::S_kernel(node_sq4u(lid), ec.uq, STRIDE);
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
        if (ctx.ilp.cur_ < ctx.ilp.size_) af_pf_l1(node_row(IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_])));

        const uint32_t* row = node_row(x);
        const uint32_t deg = row[0];
        int ucnt = 0;
        int bcnt = 0;
        for (uint32_t j = 1; j <= deg; ++j) {
            if (pf_sig_base && j + 8 <= deg) af_pf_l1(pf_sig_base + gids[row[j + 8]]);
            if (j + 4 <= deg) {
                const uint32_t pf_nb = row[j + 4];
                if (pf_nb < n) __builtin_prefetch(node_sq4u(pf_nb), 0, 1);
            }
            const uint32_t nb = row[j];
            if (nb >= n || check_vis(nb)) continue;
            const uint32_t gid = gids[nb];
            const uint8_t* vp = node_sq4u(nb);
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
                const uint32_t* brow = node_row(bridges[bi]);
                const uint32_t bdeg = brow[0];
                for (uint32_t bj = 1; bj <= bdeg && ucnt < 64; ++bj) {
                    const uint32_t g = brow[bj];
                    if (g >= n || check_vis(g)) continue;
                    const uint32_t ggid = gids[g];
                    if (test_pass(ggid)) {
                        unvis_ids[ucnt] = g;
                        unvis_ptrs[ucnt] = node_sq4u(g);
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
            if (test_pass(gid) && !check_vis(lid)) {
                const int32_t s = sq4u::S_kernel(node_sq4u(lid), ec.uq, STRIDE);
                tl_match_ilp.insert(lid, s);
            }
        }
    }

    if (params.rerank_n < 0) {
        writeDirectPoolAndPad(
            tl_match_ilp.size_, k_out, id_to_external_, out_ids, out_dists,
            [&](int i) noexcept { return gids[IntBeamPool::rawid(tl_match_ilp.ids_[i])]; },
            [&](int i) noexcept { return ec.i32_to_dist1(tl_match_ilp.dists_[i]); });
        return;
    }
    const int rr_n =
        std::min(tl_match_ilp.size_, std::max(params.rerank_n, std::max(k_out * 2, std::clamp(ef_match, 24, 96))));
    auto& rr = ctx.ensureFilterScratch().match_res;
    const bool use_raw_s8 = !is_angular_ && !is_inner_product_ && has_raw_u8_ && !raw_s8_.empty() && raw_u8_dpad_ > 0 &&
                            rawNodeCount() >= graph_->size();
    if (use_raw_s8) {
        rerankRawS8AndWriteOut(
            rr, static_cast<size_t>(rr_n), k_out, raw_s8_.data(), static_cast<size_t>(raw_u8_dpad_), id_to_external_,
            out_ids, out_dists, [&](size_t i) noexcept { return gids[IntBeamPool::rawid(tl_match_ilp.ids_[i])]; },
            [&](uint32_t id) { return evalRawS8Float(id, query); });
        return;
    }
    rerankExactFp16AndWriteOut(
        rr, static_cast<size_t>(rr_n), k_out, query, use_dim, D, raw_base, has_raw, false, id_to_external_, out_ids,
        out_dists, [&](size_t i) noexcept { return gids[IntBeamPool::rawid(tl_match_ilp.ids_[i])]; },
        [](const float* q, const uint16_t* r0, const uint16_t* r1, const uint16_t* r2, const uint16_t* r3, int dim,
           float* d4) noexcept { l2_sq_f32_fp16_4x(q, r0, r1, r2, r3, dim, d4); },
        [](const float* q, const uint16_t* r, int dim) noexcept { return l2_sq_f32_fp16(q, r, dim); },
        [&](uint32_t id) { return evalExactStoreDist(query, id, nullptr); });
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
    const bool has_global_graph = (graph_->edgeCount() > 0);
    if (n_qtags == 0 || !q_tags) {
        if (!has_global_graph) {
            // skip_global_graph=True: global CSR is empty, exact-scan all live nodes instead of searchFlat.
            auto& scratch0 = ctx.ensureFilterScratch();
            const int ef0 = std::max(params.ef > 0 ? params.ef : std::max(64, k_out), k_out);
            detail::ScopedFilteredScanEf ef0_guard(ef0);
            detail::ScopedFilteredScanRerank rr0_guard(params.rerank_n);
            scratch0.decoded_ids.clear();
            scratch0.decoded_ids.reserve(n_live);
            for (size_t i = 0; i < N; ++i) {
                const uint32_t iid = static_cast<uint32_t>(i);
                if (!graph_->isTombstone(iid)) scratch0.decoded_ids.push_back(iid);
            }
            filteredExactScanImpl(query, dim, scratch0.decoded_ids.data(), scratch0.decoded_ids.size(), k_out, out_ids,
                                  out_dists);
            return;
        }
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
    const auto* ext = ti.ext_.get();
    auto& scratch = ctx.ensureFilterScratch();
    const bool map_ext = !id_to_external_.empty();
    const int ef_eff = std::max(params.ef > 0 ? params.ef : std::max(64, k_out), k_out);
    detail::ScopedFilteredScanEf ef_guard(ef_eff);
    detail::ScopedFilteredScanRerank rr_guard(params.rerank_n);
    const bool use_raw_s8 = !is_angular_ && !is_inner_product_ && has_raw_u8_ && !raw_s8_.empty() && raw_u8_dpad_ > 0 &&
                            rawNodeCount() >= graph_->size();
    const int8_t* __restrict__ s8_base = use_raw_s8 ? raw_s8_.data() : nullptr;
    const size_t s8_stride = use_raw_s8 ? static_cast<size_t>(raw_u8_dpad_) : 0u;

    auto dispatch_packed_small = [&]<class PassFn>(const uint8_t* packed_ptr, const uint32_t* plist, size_t cnt,
                                                   const uint64_t* heavy_bs, const PassFn* pass_fn,
                                                   const uint64_t* pf_sig_base) {
        const int D = prop_.dimension;
        const int use_dim = (dim > 0 && dim < D) ? dim : D;
        const bool has_raw = !raw_flat_.empty();
        const uint16_t* __restrict__ raw_base = has_raw ? raw_flat_.data() : nullptr;
        auto prep_fn = [&](const float* q, std::vector<int8_t, AlignedAlloc<int8_t, 64>>& qbuf, int32_t& qq2) {
            prepareSq4uQueryFloat(q, qbuf, qq2);
        };
        auto fb_fn = [&](uint32_t id) {
            return use_raw_s8 ? evalRawS8Float(id, query) : evalExactStoreDist(query, id, nullptr);
        };
        if (sq4u_stride_ == 16)
            searchPackedSmallTagSq4u<16>(packed_ptr, plist, cnt, query, use_dim, D, raw_base, has_raw, s8_base,
                                         s8_stride, use_raw_s8, sq4u_step_, k_out, ef_eff, params.rerank_n,
                                         id_to_external_, out_ids, out_dists, heavy_bs, pass_fn, pf_sig_base, prep_fn,
                                         fb_fn);
        else if (sq4u_stride_ == 32)
            searchPackedSmallTagSq4u<32>(packed_ptr, plist, cnt, query, use_dim, D, raw_base, has_raw, s8_base,
                                         s8_stride, use_raw_s8, sq4u_step_, k_out, ef_eff, params.rerank_n,
                                         id_to_external_, out_ids, out_dists, heavy_bs, pass_fn, pf_sig_base, prep_fn,
                                         fb_fn);
        else if (sq4u_stride_ == 64)
            searchPackedSmallTagSq4u<64>(packed_ptr, plist, cnt, query, use_dim, D, raw_base, has_raw, s8_base,
                                         s8_stride, use_raw_s8, sq4u_step_, k_out, ef_eff, params.rerank_n,
                                         id_to_external_, out_ids, out_dists, heavy_bs, pass_fn, pf_sig_base, prep_fn,
                                         fb_fn);
        else
            searchPackedSmallTagSq4u<128>(packed_ptr, plist, cnt, query, use_dim, D, raw_base, has_raw, s8_base,
                                          s8_stride, use_raw_s8, sq4u_step_, k_out, ef_eff, params.rerank_n,
                                          id_to_external_, out_ids, out_dists, heavy_bs, pass_fn, pf_sig_base, prep_fn,
                                          fb_fn);
    };

    auto dispatch_sq4u = [&](FilterRoutingMode regime, size_t s_live, double sel, const auto& test_pass,
                             const uint32_t* seed_ids, size_t n_seed_ids) {
        if (!has_global_graph) {
            // skip_global_graph=True: seed_ids holds the full matching posting/intersection list here.
            filteredExactScanImpl(query, dim, seed_ids, n_seed_ids, k_out, out_ids, out_dists);
            return;
        }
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
            if (cnt > 64u && use_sq4u_beam && ext && ext->sq4u_stride == sq4u_stride_ &&
                t0 < ext->tag_to_packed_off.size() && ext->tag_to_packed_off[t0] >= 0) {
                auto always_true = [](uint32_t) noexcept -> bool { return true; };
                dispatch_packed_small(ext->small_packed_arena.data() + ext->tag_to_packed_off[t0], plist, cnt, nullptr,
                                      static_cast<decltype(&always_true)>(nullptr), nullptr);
                return;
            }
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
        const int32_t hid0 = (ext && t0 < ext->tag_to_heavy.size()) ? ext->tag_to_heavy[t0] : -1;
        if (hid0 >= 0) {
            const uint64_t* bs0 = ext->heavy_bits[static_cast<size_t>(hid0)].data();
            auto test_fn = [bs0](uint32_t iid) noexcept -> bool {
                return ((bs0[iid >> 6] >> (iid & 63u)) & 1ULL) != 0ULL;
            };
            dispatch_sq4u(regime, cnt, sel, test_fn, plist, cnt);
            return;
        }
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

    const uint64_t* heavy_ptrs[16]{};
    size_t n_heavy_rest = 0;
    const uint64_t* heavy_rest_ptrs[16]{};
    uint32_t non_heavy_rest[16]{};
    size_t n_non_heavy_rest = 0;
    uint64_t non_heavy_qsig = 0ULL;

    for (size_t i = 0; i < nt; ++i) {
        const uint32_t t = sorted_tags[i];
        const int32_t hid = (ext && t < ext->tag_to_heavy.size()) ? ext->tag_to_heavy[t] : -1;
        heavy_ptrs[i] = (hid >= 0) ? ext->heavy_bits[static_cast<size_t>(hid)].data() : nullptr;
        if (i > 0) {
            if (heavy_ptrs[i]) {
                heavy_rest_ptrs[n_heavy_rest++] = heavy_ptrs[i];
            } else {
                non_heavy_rest[n_non_heavy_rest++] = t;
                non_heavy_qsig |= TagIndex::tagSig(t);
            }
        }
    }

    auto test_rest = [&](uint32_t iid) noexcept -> bool {
        const size_t w = iid >> 6;
        const uint64_t m = 1ULL << (iid & 63u);
        for (size_t i = 0; i < n_heavy_rest; ++i) {
            if ((heavy_rest_ptrs[i][w] & m) == 0ULL) return false;
        }
        if (n_non_heavy_rest == 0) return true;
        return ti.nodeHasAllTags(iid, non_heavy_rest, n_non_heavy_rest, non_heavy_qsig);
    };

    const uint64_t qsig0 = TagIndex::tagSig(t_small) | non_heavy_qsig;
    auto test_all = [&](uint32_t iid) noexcept -> bool {
        if (heavy_ptrs[0]) {
            if (((heavy_ptrs[0][iid >> 6] >> (iid & 63u)) & 1ULL) == 0ULL) return false;
            return test_rest(iid);
        }
        if (!test_rest(iid)) return false;
        return ti.nodeHasTag(iid, t_small, TagIndex::tagSig(t_small));
    };
    (void)qsig0;

    if (small_cnt < kTagExactThresh || !use_sq4u_beam) {
        if (nt == 2 && small_cnt > 64u && use_sq4u_beam && ext && ext->sq4u_stride == sq4u_stride_ &&
            t_small < ext->tag_to_packed_off.size() && ext->tag_to_packed_off[t_small] >= 0) {
            const uint8_t* packed_ptr = ext->small_packed_arena.data() + ext->tag_to_packed_off[t_small];
            if (heavy_ptrs[1] != nullptr) {
                auto unused_pred = [](uint32_t) noexcept -> bool { return true; };
                dispatch_packed_small(packed_ptr, plist, small_cnt, heavy_ptrs[1],
                                      static_cast<decltype(&unused_pred)>(nullptr), nullptr);
                return;
            }
            const uint32_t t1 = sorted_tags[1];
            const uint64_t sig1 = TagIndex::tagSig(t1);
            auto pass_fn = [&](uint32_t id) noexcept -> bool { return ti.nodeHasTag(id, t1, sig1); };
            dispatch_packed_small(packed_ptr, plist, small_cnt, nullptr, &pass_fn, ti.node_tag_sig_.data());
            return;
        }
        if (nt == 2 && heavy_ptrs[1] == nullptr) {
            const uint32_t t1 = sorted_tags[1];
            const uint64_t p1_lo = ti.tag_off_[t1];
            const uint64_t p1_hi = ti.tag_off_[t1 + 1u];
            scratch.decoded_ids.resize(small_cnt);
            const size_t m_cnt = intersectSortedU32(plist, small_cnt, ti.tag_ids_.data() + p1_lo,
                                                    static_cast<size_t>(p1_hi - p1_lo), scratch.decoded_ids.data());
            if (m_cnt == 0) {
                writeEmptyDense(k_out, out_ids, out_dists);
                return;
            }
            filteredExactScanImpl(query, dim, scratch.decoded_ids.data(), m_cnt, k_out, out_ids, out_dists);
            return;
        }
        scratch.decoded_ids.clear();
        for (size_t i = 0; i < small_cnt; ++i) {
            if (n_non_heavy_rest > 0 && i + 16 < small_cnt) af_pf_l1(ti.node_tag_sig_.data() + plist[i + 16]);
            const uint32_t iid = plist[i];
            if (test_rest(iid)) scratch.decoded_ids.push_back(iid);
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
        if (nt == 2 && heavy_ptrs[1] == nullptr && small_cnt <= 32768u) {
            const uint32_t t1 = sorted_tags[1];
            const uint64_t p1_lo = ti.tag_off_[t1];
            const uint64_t p1_hi = ti.tag_off_[t1 + 1u];
            scratch.decoded_ids.resize(small_cnt);
            const size_t m_cnt = intersectSortedU32(plist, small_cnt, ti.tag_ids_.data() + p1_lo,
                                                    static_cast<size_t>(p1_hi - p1_lo), scratch.decoded_ids.data());
            if (m_cnt == 0) {
                writeEmptyDense(k_out, out_ids, out_dists);
                return;
            }
            if (m_cnt <= kTagExactThresh || !use_sq4u_beam) {
                filteredExactScanImpl(query, dim, scratch.decoded_ids.data(), m_cnt, k_out, out_ids, out_dists);
                return;
            }
        }
        uint32_t local_seeds[16];
        size_t n_local_seeds = 0;
        const size_t step = std::max<size_t>(1u, small_cnt / 256u);
        size_t sampled = 0;
        size_t hits = 0;
        for (size_t i = 0; i < small_cnt && sampled < 256u; i += step, ++sampled) {
            if (n_non_heavy_rest > 0 && i + step * 8u < small_cnt)
                af_pf_l1(ti.node_tag_sig_.data() + plist[i + step * 8u]);
            const uint32_t gid = plist[i];
            if (test_rest(gid)) {
                ++hits;
                if (n_local_seeds < 16u) local_seeds[n_local_seeds++] = static_cast<uint32_t>(i);
                if (n_local_seeds == 16u && sampled >= 64u) break;
            }
        }
        const size_t est_inter =
            (hits == 0) ? 0u
                        : static_cast<size_t>(static_cast<double>(small_cnt) * (static_cast<double>(hits) / sampled));
        if (est_inter <= 2048u && small_cnt <= 65536u &&
            !(nt == 2 && heavy_ptrs[1] == nullptr && small_cnt <= 32768u)) {
            scratch.decoded_ids.clear();
            for (size_t i = 0; i < small_cnt; ++i) {
                if (n_non_heavy_rest > 0 && i + 16 < small_cnt) af_pf_l1(ti.node_tag_sig_.data() + plist[i + 16]);
                const uint32_t gid = plist[i];
                if (test_rest(gid)) scratch.decoded_ids.push_back(gid);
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
        const uint64_t* pf_sig = (n_non_heavy_rest > 0) ? ti.node_tag_sig_.data() : nullptr;
        auto dispatch_sub = [&]<int STRIDE>() {
            if (n_non_heavy_rest == 0) {
                searchTagSubGraphFiltered<STRIDE>(sg, query, dim, params, ctx, test_rest, local_seeds, n_local_seeds,
                                                  pf_sig, out_ids, out_dists);
            } else {
                searchTagSubGraphFiltered<STRIDE>(sg, query, dim, params, ctx, test_all, local_seeds, n_local_seeds,
                                                  pf_sig, out_ids, out_dists);
            }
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
        size_t m_cnt = 0;
        if (nt == 2 && heavy_ptrs[1] == nullptr) {
            const uint32_t t1 = sorted_tags[1];
            const uint64_t p1_lo = ti.tag_off_[t1];
            const uint64_t p1_hi = ti.tag_off_[t1 + 1u];
            scratch.decoded_ids.resize(small_cnt);
            m_cnt = intersectSortedU32(plist, small_cnt, ti.tag_ids_.data() + p1_lo, static_cast<size_t>(p1_hi - p1_lo),
                                       scratch.decoded_ids.data());
        } else {
            scratch.decoded_ids.clear();
            for (size_t i = 0; i < small_cnt; ++i) {
                if (n_non_heavy_rest > 0 && i + 16 < small_cnt) af_pf_l1(ti.node_tag_sig_.data() + plist[i + 16]);
                const uint32_t iid = plist[i];
                if (test_rest(iid)) scratch.decoded_ids.push_back(iid);
            }
            m_cnt = scratch.decoded_ids.size();
        }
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
        if (test_rest(iid)) {
            ++hits;
            if (n_local_seeds < 16u) local_seeds[n_local_seeds++] = iid;
        }
    }
    if (hits == 0) {
        const size_t step2 = std::max<size_t>(1u, small_cnt / 2048u);
        for (size_t i = 0; i < small_cnt && n_local_seeds < 16u; i += step2) {
            const uint32_t iid = plist[i];
            if (test_rest(iid)) local_seeds[n_local_seeds++] = iid;
        }
    }
    const size_t est_inter =
        (hits == 0) ? 0u : static_cast<size_t>(static_cast<double>(small_cnt) * (static_cast<double>(hits) / sampled));
    if (est_inter <= kTagExactThresh || !has_global_graph) {
        scratch.decoded_ids.clear();
        for (size_t i = 0; i < small_cnt; ++i) {
            const uint32_t iid = plist[i];
            if (test_rest(iid)) scratch.decoded_ids.push_back(iid);
        }
        const size_t m_cnt = scratch.decoded_ids.size();
        if (m_cnt == 0) {
            writeEmptyDense(k_out, out_ids, out_dists);
            return;
        }
        if (m_cnt <= kTagExactThresh || !has_global_graph) {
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
    if (graph_->edgeCount() > 0 && params.sq4u && sq4u_stride_ > 0 && sq4u_stride_ <= 64) ensureSq4uNbrBlocks();

    const bool can_interleave =
        tag_index_ != nullptr && hasSQ4U() && !is_inner_product_ && !sq4u_rec_.empty() && params.sq4u &&
        (sq4u_stride_ == 16 || sq4u_stride_ == 32 || sq4u_stride_ == 64 || sq4u_stride_ == 128) && graph_->size() > 0 &&
        graph_->activeCount() > 0;

    struct InterleaveSlot {
        int q = 0;
        const TagIndex::TagSubGraph* sg = nullptr;
        size_t sid = 0;
        bool is_2tag = false;
        uint32_t t_other = 0;
        uint64_t sig_other = 0;
        const uint64_t* heavy_other = nullptr;
        uint32_t local_seeds[16]{};
        size_t n_local_seeds = 0;
        bool active = false;
        bool vis_spilled = false;
        size_t vis_words = 0;
        size_t exp = 0;
        size_t max_exp = 0;
        int ef_match = 0;
        int ucnt = 0;
        int bcnt = 0;
        uint32_t unvis_ids[128]{};
        const uint8_t* unvis_ptrs[128]{};
        uint32_t bridges[8]{};
        const uint8_t* bridge_ptrs[8]{};
    };

    const int D = prop_.dimension;
    const int use_dim = (dim > 0 && dim < D) ? dim : D;
    const bool has_raw = !raw_flat_.empty();
    const uint16_t* __restrict__ raw_base = has_raw ? raw_flat_.data() : nullptr;
    const uint8_t* __restrict__ sq4u_base = sq4u_rec_.data();
    const float sq4u_h2 = (sq4u_step_ * 0.5f) * (sq4u_step_ * 0.5f);

    auto run_interleaved = [&]<int STRIDE>(InterleaveSlot* slots, int g_cnt, SearchContext* ctxs,
                                           IntBeamPool* match_ilps) {
        const auto& ti = *tag_index_;
        const auto* ext = ti.ext_.get();
        const uint64_t* pf_sig_base = ti.node_tag_sig_.data();
        constexpr int kRecCl = (STRIDE + 63) / 64;

        std::array<std::optional<Sq4uEvalCtx<STRIDE>>, 4> ecs;
        std::array<const uint8_t*, 4> coloc_bases{};
        std::array<size_t, 4> coloc_adj_bytes{};
        std::array<size_t, 4> coloc_strides{};

        auto check_vis = [&](int s, uint32_t id) noexcept -> bool {
            SearchContext& ctx = ctxs[s];
            InterleaveSlot& sl = slots[s];
            if (!sl.vis_spilled) {
                if (ctx.vis_ht.can_fit(1)) return ctx.vis_ht.check_and_mark(id);
                ctx.vis_ht.spill_to_bitset_dirty(sl.vis_words, ctx.vis, ctx.vis_dirty);
                sl.vis_spilled = true;
            }
            const uint64_t w = id >> 6;
            const uint64_t m = 1ULL << (id & 63u);
            if ((ctx.vis[w] & m) != 0ULL) return true;
            ctx.vis[w] |= m;
            ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63u);
            return false;
        };

        auto node_sq4u = [&](int s, uint32_t lid) noexcept -> const uint8_t* {
            if (coloc_bases[s])
                return coloc_bases[s] + static_cast<size_t>(lid) * coloc_strides[s] + coloc_adj_bytes[s];
            return sq4u_base + static_cast<size_t>(slots[s].sg->gids[lid]) * STRIDE;
        };

        auto node_row = [&](int s, uint32_t lid) noexcept -> const uint32_t* {
            if (coloc_bases[s])
                return reinterpret_cast<const uint32_t*>(coloc_bases[s] + static_cast<size_t>(lid) * coloc_strides[s]);
            return slots[s].sg->adj.data() + static_cast<size_t>(lid) * slots[s].sg->stride;
        };

        auto test_other = [&](int s, uint32_t gid) noexcept -> bool {
            const InterleaveSlot& sl = slots[s];
            if (sl.heavy_other) return ((sl.heavy_other[gid >> 6] >> (gid & 63u)) & 1ULL) != 0ULL;
            return ti.nodeHasTag(gid, sl.t_other, sl.sig_other);
        };

        // Initialize all slots in the group
        for (int s = 0; s < g_cnt; ++s) {
            InterleaveSlot& sl = slots[s];
            SearchContext& ctx = ctxs[s];
            const auto& sg = *sl.sg;
            const uint32_t n = sg.n;
            const float* query = queries + static_cast<size_t>(sl.q) * static_cast<size_t>(dim);

            const bool has_coloc =
                ext && sl.sid < ext->sg_coloc.size() && ext->sq4u_stride == STRIDE && !ext->sg_coloc[sl.sid].empty();
            coloc_bases[s] = has_coloc ? ext->sg_coloc[sl.sid].data() : nullptr;
            coloc_adj_bytes[s] = has_coloc ? ext->sg_coloc_adj_bytes[sl.sid] : 0u;
            coloc_strides[s] = has_coloc ? ext->sg_coloc_stride[sl.sid] : 0u;

            int32_t sq4u_qq2 = 0;
            prepareSq4uQueryFloat(query, ctx.q_sq4u, sq4u_qq2);
            ecs[s].emplace(ctx.q_sq4u.data(), sq4u_qq2, sq4u_step_, sq4u_h2, 0.0);

            sl.ef_match = std::max(params.ef > 0 ? params.ef : std::max(64, k_out), k_out);
            const int ef_nav = sl.is_2tag ? std::clamp(sl.ef_match * 4, sl.ef_match, 2048) : sl.ef_match;
            sl.max_exp = static_cast<size_t>(ef_nav) * 6u;
            sl.exp = 0;

            sl.vis_words = (static_cast<size_t>(n) + 63u) >> 6;
            const bool use_ht = (n >= 32768u && sl.ef_match <= 64);
            if (use_ht)
                ctx.vis_ht.reset(2048, n);
            else
                clear_dirty_vis_bitset(sl.vis_words, ctx.vis, ctx.vis_dirty);
            sl.vis_spilled = !use_ht;

            ctx.ilp.reset(ef_nav);
            if (sl.is_2tag) match_ilps[s].reset(sl.ef_match);

            auto seed_lid = [&](uint32_t lid) {
                if (lid < n && !check_vis(s, lid)) {
                    const int32_t sc = sq4u::S_kernel(node_sq4u(s, lid), ecs[s]->uq, STRIDE);
                    ctx.ilp.insert(lid, sc);
                    if (sl.is_2tag && test_other(s, sg.gids[lid])) match_ilps[s].insert(lid, sc);
                }
            };
            if (sl.is_2tag && sl.n_local_seeds > 0) {
                for (size_t i = 0; i < sl.n_local_seeds; ++i) seed_lid(sl.local_seeds[i]);
            }
            seed_lid(sg.entry);
            if (n > 8u) {
                for (uint32_t i = 1; i <= 4; ++i) seed_lid((n * i) / 5u);
            }
            sl.active = true;
        }

        auto score_into_dual = [&](int s, const uint32_t* u_lids, const uint8_t* const* u_ptrs, int u_cnt,
                                   bool also_match) {
            if (u_cnt <= 0) return;
            SearchContext& ctx = ctxs[s];
            IntBeamPool& m_ilp = match_ilps[s];
            const Sq4uEvalCtx<STRIDE>& ec = *ecs[s];
            const int ef_m = slots[s].ef_match;
            int ui = 0;
            int32_t m_thr = (also_match && m_ilp.size_ == m_ilp.capacity_) ? m_ilp.dists_[m_ilp.size_ - 1]
                                                                           : std::numeric_limits<int32_t>::max();
            int32_t n_thr = (ctx.ilp.size_ == ctx.ilp.capacity_) ? ctx.ilp.dists_[ctx.ilp.size_ - 1]
                                                                 : std::numeric_limits<int32_t>::max();
            (void)ef_m;
#if defined(__AVX512BW__) || defined(__AVX2__)
            for (; ui + 8 <= u_cnt; ui += 8) {
                const __m256i vs8 = ec.eval8_ptrs_i32(u_ptrs, ui);
                alignas(32) int32_t s8[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
                const int32_t thr = also_match ? std::max(m_thr, n_thr) : n_thr;
                int mask = (thr == std::numeric_limits<int32_t>::max())
                               ? 0xFF
                               : af_cmpgt_i32_mask8(_mm256_set1_epi32(thr), vs8);
                while (mask) {
                    const int idx = std::countr_zero(static_cast<unsigned>(mask));
                    mask &= mask - 1;
                    const uint32_t lid = u_lids[ui + idx];
                    const int32_t sv = s8[idx];
                    if (also_match && sv < m_thr && m_ilp.insert(lid, sv)) {
                        m_thr = (m_ilp.size_ == m_ilp.capacity_) ? m_ilp.dists_[m_ilp.size_ - 1]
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
                if (also_match && sv < m_thr && m_ilp.insert(lid, sv)) {
                    m_thr = (m_ilp.size_ == m_ilp.capacity_) ? m_ilp.dists_[m_ilp.size_ - 1]
                                                             : std::numeric_limits<int32_t>::max();
                }
                if (sv < n_thr && ctx.ilp.insert(lid, sv)) {
                    n_thr = (ctx.ilp.size_ == ctx.ilp.capacity_) ? ctx.ilp.dists_[ctx.ilp.size_ - 1]
                                                                 : std::numeric_limits<int32_t>::max();
                }
            }
        };

        // Interleaved beam search loop: Stage A (pop + mark visited + prefetch) -> Stage B (score)
        for (;;) {
            bool any_active = false;
            // Stage A
            for (int s = 0; s < g_cnt; ++s) {
                InterleaveSlot& sl = slots[s];
                if (!sl.active) continue;
                SearchContext& ctx = ctxs[s];
                if (!ctx.ilp.has_next()) {
                    sl.active = false;
                    continue;
                }
                const auto& sg = *sl.sg;
                const uint32_t n = sg.n;
                const uint32_t* __restrict__ gids = sg.gids;

                if (!sl.is_2tag) {
                    any_active = true;
                    constexpr int kPopCap = (STRIDE <= 32) ? 4 : ((STRIDE <= 64) ? 3 : 2);
                    uint32_t pop_ids[4];
                    int m = 0;
                    while (m < kPopCap && ctx.ilp.has_next()) pop_ids[m++] = ctx.ilp.pop();
                    if (ctx.ilp.cur_ < ctx.ilp.size_) {
                        const uint32_t nxt = IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_]);
                        const uint32_t* nrow = node_row(s, nxt);
                        af_pf_l1(nrow);
                        if (coloc_adj_bytes[s] > 64u) af_pf_l1(reinterpret_cast<const uint8_t*>(nrow) + 64);
                        if constexpr (STRIDE <= 64) {
                            if (ctx.ilp.cur_ + 1 < ctx.ilp.size_) {
                                af_pf_l1(node_row(s, IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_ + 1])));
                            }
                        }
                    }
                    int ucnt = 0;
                    for (int b = 0; b < m; ++b) {
                        const uint32_t* row = node_row(s, pop_ids[b]);
                        const uint32_t deg = row[0];
                        for (uint32_t j = 1; j <= deg; ++j) {
                            if (j + 4 <= deg) {
                                const uint32_t pf_nb = row[j + 4];
                                if (pf_nb < n) {
                                    __builtin_prefetch(node_sq4u(s, pf_nb), 0, 1);
                                    if constexpr (STRIDE <= 64) {
                                        __builtin_prefetch(node_row(s, pf_nb), 0, 1);
                                    }
                                }
                            }
                            const uint32_t nb = row[j];
                            if (nb < n && !check_vis(s, nb)) {
                                const uint8_t* vp = node_sq4u(s, nb);
                                if (ucnt < 16) {
                                    for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                                }
                                if (ucnt < 128) {
                                    sl.unvis_ids[ucnt] = nb;
                                    sl.unvis_ptrs[ucnt] = vp;
                                    ++ucnt;
                                }
                            }
                        }
                    }
                    sl.ucnt = ucnt;
                } else {
                    if (sl.exp >= sl.max_exp) {
                        sl.active = false;
                        continue;
                    }
                    const int32_t dx = ctx.ilp.dists_[ctx.ilp.cur_];
                    if (match_ilps[s].size_ >= sl.ef_match && dx > match_ilps[s].dists_[sl.ef_match - 1]) {
                        sl.active = false;
                        continue;
                    }
                    any_active = true;
                    const uint32_t x = ctx.ilp.pop();
                    ++sl.exp;
                    if (ctx.ilp.cur_ < ctx.ilp.size_) {
                        af_pf_l1(node_row(s, IntBeamPool::rawid(ctx.ilp.ids_[ctx.ilp.cur_])));
                    }
                    const uint32_t* row = node_row(s, x);
                    const uint32_t deg = row[0];
                    int ucnt = 0;
                    int bcnt = 0;
                    const bool pf_sig = !sl.heavy_other;
                    for (uint32_t j = 1; j <= deg; ++j) {
                        if (pf_sig && j + 8 <= deg) af_pf_l1(pf_sig_base + gids[row[j + 8]]);
                        if (j + 4 <= deg) {
                            const uint32_t pf_nb = row[j + 4];
                            if (pf_nb < n) __builtin_prefetch(node_sq4u(s, pf_nb), 0, 1);
                        }
                        const uint32_t nb = row[j];
                        if (nb >= n || check_vis(s, nb)) continue;
                        const uint32_t gid = gids[nb];
                        const uint8_t* vp = node_sq4u(s, nb);
                        if (test_other(s, gid)) {
                            if (ucnt < 96) {
                                if (ucnt < 16) {
                                    for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                                }
                                sl.unvis_ids[ucnt] = nb;
                                sl.unvis_ptrs[ucnt] = vp;
                                ++ucnt;
                            }
                        } else if (bcnt < 6) {
                            sl.bridges[bcnt] = nb;
                            sl.bridge_ptrs[bcnt] = vp;
                            ++bcnt;
                        }
                    }
                    if (ucnt < 2 && bcnt > 0) {
                        for (int bi = 0; bi < bcnt && ucnt < 64; ++bi) {
                            const uint32_t* brow = node_row(s, sl.bridges[bi]);
                            const uint32_t bdeg = brow[0];
                            for (uint32_t bj = 1; bj <= bdeg && ucnt < 64; ++bj) {
                                const uint32_t g = brow[bj];
                                if (g >= n || check_vis(s, g)) continue;
                                if (test_other(s, gids[g])) {
                                    const uint8_t* vp = node_sq4u(s, g);
                                    if (ucnt < 16) {
                                        for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                                    }
                                    sl.unvis_ids[ucnt] = g;
                                    sl.unvis_ptrs[ucnt] = vp;
                                    ++ucnt;
                                }
                            }
                        }
                    }
                    sl.ucnt = ucnt;
                    sl.bcnt = bcnt;
                }
            }
            if (!any_active) break;

            // Stage B
            for (int s = 0; s < g_cnt; ++s) {
                InterleaveSlot& sl = slots[s];
                if (!sl.active) continue;
                if (!sl.is_2tag) {
                    if (sl.ucnt > 0) {
                        sq4u_score_unvis_lp<STRIDE, 0, true, IntBeamPool, false>(*ecs[s], sl.unvis_ids, sl.unvis_ptrs,
                                                                                 sl.ucnt, ctxs[s].ilp);
                    }
                } else {
                    score_into_dual(s, sl.unvis_ids, sl.unvis_ptrs, sl.ucnt, true);
                    if (sl.bcnt > 0 && (match_ilps[s].size_ < sl.ef_match || sl.ucnt < 2)) {
                        score_into_dual(s, sl.bridges, sl.bridge_ptrs, sl.bcnt, false);
                    }
                }
            }
        }

        // Finalize, fallback scan (if 2-tag underfilled), rerank, and clear visited bitsets
        for (int s = 0; s < g_cnt; ++s) {
            InterleaveSlot& sl = slots[s];
            SearchContext& ctx = ctxs[s];
            const auto& sg = *sl.sg;
            const uint32_t n = sg.n;
            const uint32_t* __restrict__ gids = sg.gids;
            const float* query = queries + static_cast<size_t>(sl.q) * static_cast<size_t>(dim);
            uint32_t* q_out_ids = out_ids + static_cast<size_t>(sl.q) * static_cast<size_t>(k_out);
            float* q_out_dists =
                out_dists ? (out_dists + static_cast<size_t>(sl.q) * static_cast<size_t>(k_out)) : nullptr;

            if (sl.is_2tag && match_ilps[s].size_ < k_out) {
                const bool pf_sig = !sl.heavy_other;
                for (uint32_t lid = 0; lid < n; ++lid) {
                    if (pf_sig && lid + 16u < n) af_pf_l1(pf_sig_base + gids[lid + 16u]);
                    const uint32_t gid = gids[lid];
                    if (test_other(s, gid) && !check_vis(s, lid)) {
                        const int32_t sc = sq4u::S_kernel(node_sq4u(s, lid), ecs[s]->uq, STRIDE);
                        match_ilps[s].insert(lid, sc);
                    }
                }
            }

            if (sl.vis_spilled) clear_dirty_vis_bitset(sl.vis_words, ctx.vis, ctx.vis_dirty);

            const IntBeamPool& pool = sl.is_2tag ? match_ilps[s] : ctx.ilp;
            if (params.rerank_n < 0) {
                writeDirectPoolAndPad(
                    pool.size_, k_out, id_to_external_, q_out_ids, q_out_dists,
                    [&](int i) noexcept { return gids[IntBeamPool::rawid(pool.ids_[i])]; },
                    [&](int i) noexcept { return ecs[s]->i32_to_dist1(pool.dists_[i]); });
                continue;
            }
            const int rr_n =
                std::min(pool.size_, std::max(params.rerank_n, std::max(k_out * 2, std::clamp(sl.ef_match, 24, 96))));
            auto& rr = ctx.ensureFilterScratch().match_res;
            const bool use_raw_s8 = !is_angular_ && !is_inner_product_ && has_raw_u8_ && !raw_s8_.empty() &&
                                    raw_u8_dpad_ > 0 && rawNodeCount() >= graph_->size();
            if (use_raw_s8) {
                rerankRawS8AndWriteOut(
                    rr, static_cast<size_t>(rr_n), k_out, raw_s8_.data(), static_cast<size_t>(raw_u8_dpad_),
                    id_to_external_, q_out_ids, q_out_dists,
                    [&](size_t i) noexcept { return gids[IntBeamPool::rawid(pool.ids_[i])]; },
                    [&](uint32_t id) { return evalRawS8Float(id, query); });
                continue;
            }
            rerankExactFp16AndWriteOut(
                rr, static_cast<size_t>(rr_n), k_out, query, use_dim, D, raw_base, has_raw, false, id_to_external_,
                q_out_ids, q_out_dists, [&](size_t i) noexcept { return gids[IntBeamPool::rawid(pool.ids_[i])]; },
                [](const float* q, const uint16_t* r0, const uint16_t* r1, const uint16_t* r2, const uint16_t* r3,
                   int dim_v, float* d4) noexcept { l2_sq_f32_fp16_4x(q, r0, r1, r2, r3, dim_v, d4); },
                [](const float* q, const uint16_t* r, int dim_v) noexcept { return l2_sq_f32_fp16(q, r, dim_v); },
                [&](uint32_t id) { return evalExactStoreDist(query, id, nullptr); });
        }
    };

    std::vector<int> q_ord;
    if (can_interleave && nq >= 16 && q_indptr != nullptr && q_tags != nullptr) {
        struct BatchSortKey {
            uint32_t primary_tag;
            uint32_t primary_cnt;
            uint32_t n_tags;
            int q;
        };
        const auto& ti = *tag_index_;
        std::vector<BatchSortKey> keys(static_cast<size_t>(nq));
        for (int q = 0; q < nq; ++q) {
            const uint64_t s = q_indptr[q];
            const uint64_t e = q_indptr[q + 1];
            const size_t n_qtags = static_cast<size_t>(e - s);
            uint32_t p_tag = UINT32_MAX;
            uint32_t p_cnt = UINT32_MAX;
            for (size_t i = 0; i < n_qtags; ++i) {
                const uint32_t t = q_tags[s + i];
                if (t < ti.n_tags) {
                    const uint64_t cnt64 = ti.tag_off_[t + 1u] - ti.tag_off_[t];
                    const uint32_t cnt = (cnt64 >= UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(cnt64);
                    if (cnt < p_cnt || (cnt == p_cnt && t < p_tag)) {
                        p_cnt = cnt;
                        p_tag = t;
                    }
                }
            }
            keys[static_cast<size_t>(q)] =
                BatchSortKey{p_tag, p_cnt, static_cast<uint32_t>(std::min<size_t>(n_qtags, UINT32_MAX)), q};
        }
        std::sort(keys.begin(), keys.end(), [](const BatchSortKey& a, const BatchSortKey& b) {
            if (a.primary_cnt != b.primary_cnt) return a.primary_cnt > b.primary_cnt;
            if (a.primary_tag != b.primary_tag) return a.primary_tag < b.primary_tag;
            if (a.n_tags != b.n_tags) return a.n_tags < b.n_tags;
            return a.q < b.q;
        });
        q_ord.resize(static_cast<size_t>(nq));
        for (int i = 0; i < nq; ++i) q_ord[static_cast<size_t>(i)] = keys[static_cast<size_t>(i)].q;
    }

    auto process_group = [&](int g_begin, int g_end, SearchContext* ctxs, IntBeamPool* match_ilps) {
        if (!can_interleave || (g_end - g_begin) < 2) {
            for (int idx = g_begin; idx < g_end; ++idx) {
                const int q = q_ord.empty() ? idx : q_ord[static_cast<size_t>(idx)];
                const uint64_t s = q_indptr ? q_indptr[q] : 0ULL;
                const uint64_t e = q_indptr ? q_indptr[q + 1] : 0ULL;
                searchFilteredTagsLocked(queries + static_cast<size_t>(q) * static_cast<size_t>(dim), dim,
                                         q_tags ? (q_tags + s) : nullptr, static_cast<size_t>(e - s), params, ctxs[0],
                                         out_ids + static_cast<size_t>(q) * static_cast<size_t>(k_out),
                                         out_dists ? (out_dists + static_cast<size_t>(q) * static_cast<size_t>(k_out))
                                                   : nullptr);
            }
            return;
        }

        const auto& ti = *tag_index_;
        const auto* ext = ti.ext_.get();
        InterleaveSlot slots[4];
        int g_cnt = 0;

        for (int idx = g_begin; idx < g_end; ++idx) {
            const int q = q_ord.empty() ? idx : q_ord[static_cast<size_t>(idx)];
            const uint64_t s = q_indptr ? q_indptr[q] : 0ULL;
            const uint64_t e = q_indptr ? q_indptr[q + 1] : 0ULL;
            const size_t n_qtags = static_cast<size_t>(e - s);
            const uint32_t* qt = q_tags ? (q_tags + s) : nullptr;
            bool queued = false;

            if (n_qtags == 1 && qt && qt[0] < ti.n_tags) {
                const uint32_t t0 = qt[0];
                const size_t cnt = static_cast<size_t>(ti.tag_off_[t0 + 1u] - ti.tag_off_[t0]);
                const int32_t sid = (cnt >= kTagExactThresh && t0 < ti.tag_to_sub_.size()) ? ti.tag_to_sub_[t0] : -1;
                if (sid >= 0) {
                    InterleaveSlot& sl = slots[g_cnt++];
                    sl.q = q;
                    sl.sg = &ti.subgraphs_[static_cast<size_t>(sid)];
                    sl.sid = static_cast<size_t>(sid);
                    sl.is_2tag = false;
                    sl.n_local_seeds = 0;
                    queued = true;
                }
            } else if (n_qtags == 2 && qt && qt[0] < ti.n_tags && qt[1] < ti.n_tags) {
                const uint32_t t0 = qt[0];
                const uint32_t t1 = qt[1];
                const size_t c0 = static_cast<size_t>(ti.tag_off_[t0 + 1u] - ti.tag_off_[t0]);
                const size_t c1 = static_cast<size_t>(ti.tag_off_[t1 + 1u] - ti.tag_off_[t1]);
                const uint32_t t_small = (c0 <= c1) ? t0 : t1;
                const uint32_t t_other = (c0 <= c1) ? t1 : t0;
                const size_t small_cnt = (c0 <= c1) ? c0 : c1;
                const int32_t sid =
                    (small_cnt >= kTagExactThresh && t_small < ti.tag_to_sub_.size()) ? ti.tag_to_sub_[t_small] : -1;
                if (sid >= 0) {
                    const int32_t hid_other =
                        (ext && t_other < ext->tag_to_heavy.size()) ? ext->tag_to_heavy[t_other] : -1;
                    const uint64_t* heavy_other =
                        (hid_other >= 0) ? ext->heavy_bits[static_cast<size_t>(hid_other)].data() : nullptr;
                    if (heavy_other != nullptr || small_cnt > 32768u) {
                        const uint32_t* plist = ti.tag_ids_.data() + ti.tag_off_[t_small];
                        const uint64_t sig_other = TagIndex::tagSig(t_other);
                        InterleaveSlot& sl = slots[g_cnt];
                        sl.n_local_seeds = 0;
                        const size_t step = std::max<size_t>(1u, small_cnt / 256u);
                        size_t sampled = 0;
                        size_t hits = 0;
                        for (size_t i = 0; i < small_cnt && sampled < 256u; i += step, ++sampled) {
                            if (!heavy_other && i + step * 8u < small_cnt)
                                af_pf_l1(ti.node_tag_sig_.data() + plist[i + step * 8u]);
                            const uint32_t gid = plist[i];
                            const bool pass = heavy_other ? (((heavy_other[gid >> 6] >> (gid & 63u)) & 1ULL) != 0ULL)
                                                          : ti.nodeHasTag(gid, t_other, sig_other);
                            if (pass) {
                                ++hits;
                                if (sl.n_local_seeds < 16u)
                                    sl.local_seeds[sl.n_local_seeds++] = static_cast<uint32_t>(i);
                                if (sl.n_local_seeds == 16u && sampled >= 64u) break;
                            }
                        }
                        const size_t est_inter = (hits == 0)
                                                     ? 0u
                                                     : static_cast<size_t>(static_cast<double>(small_cnt) *
                                                                           (static_cast<double>(hits) / sampled));
                        if (!(est_inter <= 2048u && small_cnt <= 65536u)) {
                            sl.q = q;
                            sl.sg = &ti.subgraphs_[static_cast<size_t>(sid)];
                            sl.sid = static_cast<size_t>(sid);
                            sl.is_2tag = true;
                            sl.t_other = t_other;
                            sl.sig_other = sig_other;
                            sl.heavy_other = heavy_other;
                            ++g_cnt;
                            queued = true;
                        }
                    }
                }
            }

            if (!queued) {
                searchFilteredTagsLocked(queries + static_cast<size_t>(q) * static_cast<size_t>(dim), dim, qt, n_qtags,
                                         params, ctxs[0], out_ids + static_cast<size_t>(q) * static_cast<size_t>(k_out),
                                         out_dists ? (out_dists + static_cast<size_t>(q) * static_cast<size_t>(k_out))
                                                   : nullptr);
            }
        }

        if (g_cnt == 0) return;
        if (g_cnt == 1) {
            const int q = slots[0].q;
            const uint64_t s = q_indptr ? q_indptr[q] : 0ULL;
            const uint64_t e = q_indptr ? q_indptr[q + 1] : 0ULL;
            searchFilteredTagsLocked(queries + static_cast<size_t>(q) * static_cast<size_t>(dim), dim,
                                     q_tags ? (q_tags + s) : nullptr, static_cast<size_t>(e - s), params, ctxs[0],
                                     out_ids + static_cast<size_t>(q) * static_cast<size_t>(k_out),
                                     out_dists ? (out_dists + static_cast<size_t>(q) * static_cast<size_t>(k_out))
                                               : nullptr);
            return;
        }

        if (sq4u_stride_ == 16)
            run_interleaved.template operator()<16>(slots, g_cnt, ctxs, match_ilps);
        else if (sq4u_stride_ == 32)
            run_interleaved.template operator()<32>(slots, g_cnt, ctxs, match_ilps);
        else if (sq4u_stride_ == 64)
            run_interleaved.template operator()<64>(slots, g_cnt, ctxs, match_ilps);
        else
            run_interleaved.template operator()<128>(slots, g_cnt, ctxs, match_ilps);
    };

    const int n_groups = (nq + 3) / 4;
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
    {
        thread_local std::array<SearchContext, 4> tl_ctxs;
        thread_local std::array<IntBeamPool, 4> tl_match_ilps;
#pragma omp for schedule(dynamic, 1)
        for (int gb = 0; gb < n_groups; ++gb) {
            const int q_base = gb * 4;
            const int q_end = std::min(q_base + 4, nq);
            process_group(q_base, q_end, tl_ctxs.data(), tl_match_ilps.data());
        }
    }
#else
    (void)nt;
    thread_local std::array<SearchContext, 4> tl_ctxs;
    thread_local std::array<IntBeamPool, 4> tl_match_ilps;
    for (int gb = 0; gb < n_groups; ++gb) {
        const int q_base = gb * 4;
        const int q_end = std::min(q_base + 4, nq);
        process_group(q_base, q_end, tl_ctxs.data(), tl_match_ilps.data());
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
    auto push_bounded = [](auto& heap, size_t cap, Entry e) {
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
#pragma omp for schedule(dynamic, 1)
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
