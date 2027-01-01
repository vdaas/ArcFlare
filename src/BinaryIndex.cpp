// src/BinaryIndex.cpp
// Native HNSW implementation for packed binary vectors under exact Hamming distance.
#include "arcflare/BinaryIndex.hpp"
#include "arcflare/BinaryIO.hpp"
#include "arcflare/HammingSIMD.hpp"
#include "arcflare/HnswUpper.hpp"
#include "arcflare/SearchContext.hpp"
#include "StreamHashInternal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE__)
#include <xmmintrin.h>
#endif

namespace ArcFlare {

namespace {

struct DistId {
    uint32_t dist;
    uint32_t id;
};

struct MinDistIdCmp {
    bool operator()(const DistId& a, const DistId& b) const noexcept { return a.dist > b.dist; }
};

struct MaxDistIdCmp {
    bool operator()(const DistId& a, const DistId& b) const noexcept { return a.dist < b.dist; }
};

struct VisitedGen {
    std::vector<uint16_t> marks;
    uint16_t gen = 1;

    void prepare(size_t n) {
        if (marks.size() < n) {
            marks.assign(n, 0);
            gen = 1;
            return;
        }
        ++gen;
        if (gen == 0) {
            std::fill(marks.begin(), marks.end(), uint16_t{0});
            gen = 1;
        }
    }

    bool testAndSet(uint32_t id) noexcept {
        if (marks[id] == gen) return false;
        marks[id] = gen;
        return true;
    }
};

inline VisitedGen& tlsVisited() {
    thread_local VisitedGen vt;
    return vt;
}

inline void prefetchCode(const void* p) noexcept {
#if defined(__AVX512F__)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#elif defined(__AVX2__) || defined(__SSE__)
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T1);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 1);
#else
    (void)p;
#endif
}

template <size_t CODE_CL>
inline __attribute__((always_inline)) void prefetchCodeLines(const uint64_t* p, size_t code_cl) noexcept {
    const char* cp = reinterpret_cast<const char*>(p);
    if constexpr (CODE_CL > 0) {
        for (size_t cl = 0; cl < CODE_CL; ++cl) prefetchCode(cp + 64 * cl);
    } else {
        for (size_t cl = 0; cl < code_cl; ++cl) prefetchCode(cp + 64 * cl);
    }
}

inline __attribute__((always_inline)) void prefetchL0List(const uint32_t* l0_base, uint32_t id,
                                                          size_t l0_stride) noexcept {
    const char* lp = reinterpret_cast<const char*>(l0_base + static_cast<size_t>(id) * l0_stride);
    const size_t ncl = std::min<size_t>(4, (l0_stride * sizeof(uint32_t) + 63) / 64);
    for (size_t cl = 0; cl < ncl; ++cl) prefetchCode(lp + 64 * cl);
}

struct BinarySearchCtx {
    IntBeamPool lp;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> vis;
    std::vector<uint64_t> vis_dirty;
    VisitedHashTable vis_ht;
};

inline std::vector<BinarySearchCtx>& get_tl_binary_ctxs(size_t n) {
    thread_local std::vector<BinarySearchCtx> tl_ctxs;
    if (tl_ctxs.size() < n) tl_ctxs.resize(n);
    return tl_ctxs;
}

inline __attribute__((always_inline)) void reset_binary_visited(BinarySearchCtx& ctx, bool use_ht, size_t ht_cap,
                                                                size_t vis_words, size_t max_n) {
    if (use_ht) {
        ctx.vis_ht.reset(ht_cap, max_n);
        return;
    }
    clear_dirty_vis_bitset(vis_words, ctx.vis, ctx.vis_dirty);
}

inline __attribute__((always_inline)) void mark_binary_vis_dirty(uint32_t id,
                                                                 std::vector<uint64_t, AlignedAlloc<uint64_t, 64>>& vis,
                                                                 std::vector<uint64_t>& vis_dirty) noexcept {
    const uint64_t w = id >> 6;
    vis[w] |= 1ULL << (id & 63);
    vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
}

template <size_t SW_T, int PF_AHEAD>
inline __attribute__((always_inline)) void score_unvis_hamming_lp(const uint64_t* q_ptr, size_t sw, size_t code_cl,
                                                                  const uint32_t* unvis_ids,
                                                                  const uint64_t* const* unvis_ptrs, uint32_t nu,
                                                                  IntBeamPool& lp) {
    constexpr size_t kCodeCl = (SW_T > 0) ? ((SW_T * sizeof(uint64_t) + 63) / 64) : 0;
    const size_t eff_sw = (SW_T > 0) ? SW_T : sw;
    const size_t eff_cl = (kCodeCl > 0) ? kCodeCl : code_cl;
    auto pf_ahead_n = [&](uint32_t base, uint32_t count) __attribute__((always_inline)) {
        if constexpr (PF_AHEAD > 0) {
            const uint32_t pf_start = base + static_cast<uint32_t>(PF_AHEAD);
            const uint32_t pf_end = std::min(nu, pf_start + count);
            for (uint32_t pi = pf_start; pi < pf_end; ++pi) {
                prefetchCodeLines<kCodeCl>(unvis_ptrs[pi], eff_cl);
            }
        }
    };

    uint32_t j = 0;
#if (defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)) || defined(__AVX2__)
    while (j + 8 <= nu && lp.size_ < lp.capacity_) {
        pf_ahead_n(j, 8);
        const __m256i vd8 =
            hammingDist8x_i32(q_ptr, unvis_ptrs[j], unvis_ptrs[j + 1], unvis_ptrs[j + 2], unvis_ptrs[j + 3],
                              unvis_ptrs[j + 4], unvis_ptrs[j + 5], unvis_ptrs[j + 6], unvis_ptrs[j + 7], eff_sw);
        alignas(32) int32_t d8[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(d8), vd8);
        lp.insert8(unvis_ids + j, d8);
        j += 8;
    }
    if (lp.size_ >= lp.capacity_) {
        int32_t d_thr = lp.dists_[lp.size_ - 1];
        for (; j + 8 <= nu; j += 8) {
            pf_ahead_n(j, 8);
            const __m256i vd8 =
                hammingDist8x_i32(q_ptr, unvis_ptrs[j], unvis_ptrs[j + 1], unvis_ptrs[j + 2], unvis_ptrs[j + 3],
                                  unvis_ptrs[j + 4], unvis_ptrs[j + 5], unvis_ptrs[j + 6], unvis_ptrs[j + 7], eff_sw);
            int mask = af_cmpgt_i32_mask8(_mm256_set1_epi32(d_thr), vd8);
            if (!mask) continue;
            alignas(32) int32_t s8[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vd8);
            while (mask) {
                const int idx = std::countr_zero(static_cast<unsigned>(mask));
                mask &= mask - 1;
                const int32_t dv = s8[idx];
                if (dv < d_thr && lp.insert(unvis_ids[j + static_cast<uint32_t>(idx)], dv)) {
                    d_thr = lp.dists_[lp.size_ - 1];
                }
            }
        }
        if (j + 4 <= nu) {
            const __m128i vd4 = hammingDist4x_i32(q_ptr, unvis_ptrs[j], unvis_ptrs[j + 1], unvis_ptrs[j + 2],
                                                  unvis_ptrs[j + 3], eff_sw);
            int mask = af_cmpgt_i32_mask4(_mm_set1_epi32(d_thr), vd4);
            if (mask) {
                alignas(16) int32_t s4[4];
                _mm_store_si128(reinterpret_cast<__m128i*>(s4), vd4);
                while (mask) {
                    const int idx = std::countr_zero(static_cast<unsigned>(mask));
                    mask &= mask - 1;
                    const int32_t dv = s4[idx];
                    if (dv < d_thr && lp.insert(unvis_ids[j + static_cast<uint32_t>(idx)], dv)) {
                        d_thr = lp.dists_[lp.size_ - 1];
                    }
                }
            }
            j += 4;
        }
    } else if (j + 4 <= nu) {
        const __m128i vd4 =
            hammingDist4x_i32(q_ptr, unvis_ptrs[j], unvis_ptrs[j + 1], unvis_ptrs[j + 2], unvis_ptrs[j + 3], eff_sw);
        alignas(16) int32_t d4[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(d4), vd4);
        for (uint32_t m = 0; m < 4; ++m) lp.insert(unvis_ids[j + m], d4[m]);
        j += 4;
    }
#else
    for (; j + 4 <= nu; j += 4) {
        pf_ahead_n(j, 4);
        alignas(16) uint32_t d4[4];
        hammingDist4x(q_ptr, unvis_ptrs[j], unvis_ptrs[j + 1], unvis_ptrs[j + 2], unvis_ptrs[j + 3], eff_sw, d4);
        for (uint32_t m = 0; m < 4; ++m) lp.insert(unvis_ids[j + m], static_cast<int32_t>(d4[m]));
    }
#endif
    for (; j < nu; ++j) {
        const uint32_t d = hammingDist(q_ptr, unvis_ptrs[j], eff_sw);
        lp.insert(unvis_ids[j], static_cast<int32_t>(d));
    }
}

struct BinaryView {
    size_t num_bytes;
    size_t stride_words;
    size_t n;
    size_t live_count;
    size_t l0_stride;
    size_t up_stride;
    uint32_t entry_point;
    int max_level;
    const uint64_t* codes;
    const uint32_t* l0;
    const std::vector<uint32_t>* up;
    const uint8_t* deleted;
    const uint32_t* i2e;
    const uint64_t* upper_codes;
    const uint32_t* gid_to_up_uid;
    const uint32_t* up_uid_to_gid;
    const uint32_t* up_off;
    const uint32_t* up_nbrs;
};

template <size_t SW_T>
inline __attribute__((always_inline)) std::pair<uint32_t, uint32_t> descend_binary_upper(const BinaryView& v,
                                                                                         const uint64_t* q_ptr,
                                                                                         size_t sw,
                                                                                         size_t code_cl) noexcept {
    constexpr size_t kCodeCl = (SW_T > 0) ? ((SW_T * sizeof(uint64_t) + 63) / 64) : 0;
    const size_t eff_sw = (SW_T > 0) ? SW_T : sw;
    const size_t eff_cl = (kCodeCl > 0) ? kCodeCl : code_cl;
    if (v.max_level >= 1 && v.upper_codes != nullptr) {
        uint32_t cur_uid = v.gid_to_up_uid[v.entry_point];
        uint32_t cur_dist = hammingDist(q_ptr, v.upper_codes + static_cast<size_t>(cur_uid) * eff_sw, eff_sw);
        for (int lev = v.max_level; lev >= 1; --lev) {
            bool changed = true;
            while (changed) {
                changed = false;
                const size_t slot =
                    static_cast<size_t>(cur_uid) * static_cast<size_t>(v.max_level) + static_cast<size_t>(lev - 1);
                const uint32_t off = v.up_off[slot];
                const uint32_t deg = v.up_off[slot + 1] - off;
                const uint32_t* nbrs = v.up_nbrs + off;
                uint32_t j = 0;
#if (defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)) || defined(__AVX2__)
                for (; j + 8 <= deg; j += 8) {
                    if (j + 16 <= deg) {
                        for (uint32_t p = 8; p < 16; ++p) {
                            prefetchCodeLines<kCodeCl>(v.upper_codes + static_cast<size_t>(nbrs[j + p]) * eff_sw,
                                                       eff_cl);
                        }
                    }
                    const __m256i vd8 =
                        hammingDist8x_i32(q_ptr, v.upper_codes + static_cast<size_t>(nbrs[j]) * eff_sw,
                                          v.upper_codes + static_cast<size_t>(nbrs[j + 1]) * eff_sw,
                                          v.upper_codes + static_cast<size_t>(nbrs[j + 2]) * eff_sw,
                                          v.upper_codes + static_cast<size_t>(nbrs[j + 3]) * eff_sw,
                                          v.upper_codes + static_cast<size_t>(nbrs[j + 4]) * eff_sw,
                                          v.upper_codes + static_cast<size_t>(nbrs[j + 5]) * eff_sw,
                                          v.upper_codes + static_cast<size_t>(nbrs[j + 6]) * eff_sw,
                                          v.upper_codes + static_cast<size_t>(nbrs[j + 7]) * eff_sw, eff_sw);
                    int mask = af_cmpgt_i32_mask8(_mm256_set1_epi32(static_cast<int32_t>(cur_dist)), vd8);
                    if (mask) {
                        alignas(32) int32_t s8[8];
                        _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vd8);
                        while (mask) {
                            const int idx = std::countr_zero(static_cast<unsigned>(mask));
                            mask &= mask - 1;
                            const uint32_t d = static_cast<uint32_t>(s8[idx]);
                            if (d < cur_dist) {
                                cur_dist = d;
                                cur_uid = nbrs[j + static_cast<uint32_t>(idx)];
                                changed = true;
                            }
                        }
                    }
                }
                if (j + 4 <= deg) {
                    const __m128i vd4 =
                        hammingDist4x_i32(q_ptr, v.upper_codes + static_cast<size_t>(nbrs[j]) * eff_sw,
                                          v.upper_codes + static_cast<size_t>(nbrs[j + 1]) * eff_sw,
                                          v.upper_codes + static_cast<size_t>(nbrs[j + 2]) * eff_sw,
                                          v.upper_codes + static_cast<size_t>(nbrs[j + 3]) * eff_sw, eff_sw);
                    int mask = af_cmpgt_i32_mask4(_mm_set1_epi32(static_cast<int32_t>(cur_dist)), vd4);
                    if (mask) {
                        alignas(16) int32_t s4[4];
                        _mm_store_si128(reinterpret_cast<__m128i*>(s4), vd4);
                        while (mask) {
                            const int idx = std::countr_zero(static_cast<unsigned>(mask));
                            mask &= mask - 1;
                            const uint32_t d = static_cast<uint32_t>(s4[idx]);
                            if (d < cur_dist) {
                                cur_dist = d;
                                cur_uid = nbrs[j + static_cast<uint32_t>(idx)];
                                changed = true;
                            }
                        }
                    }
                    j += 4;
                }
#endif
                for (; j < deg; ++j) {
                    if (j + 2 < deg) {
                        prefetchCodeLines<kCodeCl>(v.upper_codes + static_cast<size_t>(nbrs[j + 2]) * eff_sw, eff_cl);
                    }
                    const uint32_t nb_uid = nbrs[j];
                    const uint32_t d = hammingDist(q_ptr, v.upper_codes + static_cast<size_t>(nb_uid) * eff_sw, eff_sw);
                    if (d < cur_dist) {
                        cur_dist = d;
                        cur_uid = nb_uid;
                        changed = true;
                    }
                }
            }
        }
        return {v.up_uid_to_gid[cur_uid], cur_dist};
    }

    uint32_t cur_obj = v.entry_point;
    uint32_t cur_dist = hammingDist(q_ptr, v.codes + static_cast<size_t>(cur_obj) * eff_sw, eff_sw);
    for (int lev = v.max_level; lev >= 1; --lev) {
        bool changed = true;
        while (changed) {
            changed = false;
            const uint32_t* lst = v.up[cur_obj].data() + static_cast<size_t>(lev - 1) * v.up_stride;
            const uint32_t deg = lst[0];
            for (uint32_t j = 1; j <= deg; ++j) {
                if (j + 2 <= deg)
                    prefetchCodeLines<kCodeCl>(v.codes + static_cast<size_t>(lst[j + 2]) * eff_sw, eff_cl);
                const uint32_t nb = lst[j];
                const uint32_t d = hammingDist(q_ptr, v.codes + static_cast<size_t>(nb) * eff_sw, eff_sw);
                if (d < cur_dist) {
                    cur_dist = d;
                    cur_obj = nb;
                    changed = true;
                }
            }
        }
    }
    return {cur_obj, cur_dist};
}

inline __attribute__((always_inline)) int finalize_binary_pool(const BinaryView& v, const IntBeamPool& lp, int k,
                                                               int64_t* out_ids, uint32_t* out_dists) {
    if (v.live_count == v.n) {
        const int out_n = std::min(k, lp.size_);
        for (int i = 0; i < out_n; ++i) {
            const uint32_t iid = IntBeamPool::rawid(lp.ids_[i]);
            out_ids[i] = static_cast<int64_t>(v.i2e[iid]);
            if (out_dists) out_dists[i] = static_cast<uint32_t>(lp.dists_[i]);
        }
        for (int i = out_n; i < k; ++i) {
            out_ids[i] = -1;
            if (out_dists) out_dists[i] = std::numeric_limits<uint32_t>::max();
        }
        return out_n;
    }

    thread_local std::vector<DistId> valid;
    valid.clear();
    valid.reserve(static_cast<size_t>(lp.size_));
    for (int i = 0; i < lp.size_; ++i) {
        const uint32_t iid = IntBeamPool::rawid(lp.ids_[i]);
        if (!v.deleted[iid]) {
            valid.push_back({static_cast<uint32_t>(lp.dists_[i]), v.i2e[iid]});
        }
    }
    const int out_n = std::min(k, static_cast<int>(valid.size()));
    for (int i = 0; i < out_n; ++i) {
        out_ids[i] = static_cast<int64_t>(valid[static_cast<size_t>(i)].id);
        if (out_dists) out_dists[i] = valid[static_cast<size_t>(i)].dist;
    }
    for (int i = out_n; i < k; ++i) {
        out_ids[i] = -1;
        if (out_dists) out_dists[i] = std::numeric_limits<uint32_t>::max();
    }
    return out_n;
}

template <size_t SW_T, bool USE_TERM_EPS>
__attribute__((noinline)) int search_binary_single_impl(const BinaryView& v, const uint8_t* query, int k, int ef,
                                                        int64_t* out_ids, uint32_t* out_dists, float term_eps) {
    constexpr size_t kCodeCl = (SW_T > 0) ? ((SW_T * sizeof(uint64_t) + 63) / 64) : 0;
    const size_t sw = (SW_T > 0) ? SW_T : v.stride_words;
    const size_t code_cl = (kCodeCl > 0) ? kCodeCl : ((sw * sizeof(uint64_t) + 63) / 64);

    alignas(64) std::array<uint64_t, 256> stack_q{};
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> heap_q;
    uint64_t* q_ptr = stack_q.data();
    if (sw > stack_q.size()) {
        heap_q.assign(sw, 0);
        q_ptr = heap_q.data();
    }
    q_ptr[sw - 1] = 0;
    std::memcpy(q_ptr, query, v.num_bytes);

    const size_t eff_ef = static_cast<size_t>(std::max(k, ef));
    const auto [cur_obj, cur_dist] = descend_binary_upper<SW_T>(v, q_ptr, sw, code_cl);

    BinarySearchCtx& ctx = get_tl_binary_ctxs(1)[0];
    const size_t vis_words = (v.n + 63) / 64;
    bool use_ht = (vis_words >= 8192ULL && eff_ef <= 32);
    const size_t ht_cap = (eff_ef <= 24) ? 2048 : 4096;
    reset_binary_visited(ctx, use_ht, ht_cap, vis_words, v.n);
    if (use_ht)
        ctx.vis_ht.check_and_mark(cur_obj);
    else
        mark_binary_vis_dirty(cur_obj, ctx.vis, ctx.vis_dirty);

    IntBeamPool& lp = ctx.lp;
    lp.reset(static_cast<int>(eff_ef));
    lp.insert(cur_obj, static_cast<int32_t>(cur_dist));

    const float term_scale = (term_eps > 0.0f) ? (1.0f + term_eps) : 1.0f;
    const uint32_t* const l0_base = v.l0;
    const uint64_t* const codes_base = v.codes;
    alignas(64) uint32_t unvis_ids[256];
    alignas(64) const uint64_t* unvis_ptrs[256];

    while (lp.has_next()) {
        if constexpr (USE_TERM_EPS) {
            if (lp.size_ >= k &&
                static_cast<float>(lp.dists_[lp.cur_]) > static_cast<float>(lp.dists_[k - 1]) * term_scale)
                break;
        }
        const uint32_t cur_id = lp.pop();
        uint32_t pf2_pred = UINT32_MAX;
        if (lp.cur_ < lp.size_) {
            const uint32_t nxt = IntBeamPool::rawid(lp.ids_[lp.cur_]);
            pf2_pred = nxt;
            prefetchL0List(l0_base, nxt, v.l0_stride);
            if (const int64_t nxt2 = lp.next_unchecked_after(lp.cur_ + 1); nxt2 >= 0) {
                prefetchL0List(l0_base, static_cast<uint32_t>(nxt2), v.l0_stride);
            }
        }

        const uint32_t* lst = l0_base + static_cast<size_t>(cur_id) * v.l0_stride;
        const uint32_t deg = std::min<uint32_t>(lst[0], 256u);
        const uint32_t* nbrs = lst + 1;
        if (deg > 0) {
            if (use_ht && !ctx.vis_ht.can_fit(deg)) [[unlikely]] {
                ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                use_ht = false;
            }
            uint32_t nu = 0;
            if (!use_ht) {
                uint64_t* __restrict vis_p = ctx.vis.data();
                uint64_t* __restrict dirty_p = ctx.vis_dirty.data();
                const bool pf_vis = (ctx.vis.size() > 16384);
                for (uint32_t j = 0; j < deg; ++j) {
                    if (pf_vis && j + 8 < deg) {
                        __builtin_prefetch(vis_p + (nbrs[j + 8] >> 6), 1, 1);
                    }
                    const uint32_t nb = nbrs[j];
                    const uint64_t w = nb >> 6;
                    const uint64_t bit = 1ULL << (nb & 63);
                    const uint64_t prev = vis_p[w];
                    vis_p[w] = prev | bit;
                    const uint32_t is_new = static_cast<uint32_t>((prev & bit) == 0);
                    unvis_ids[nu] = nb;
                    unvis_ptrs[nu] = codes_base + static_cast<size_t>(nb) * sw;
                    nu += is_new;
                }
                for (uint32_t i = 0; i < nu; ++i) {
                    const uint32_t nb = unvis_ids[i];
                    dirty_p[nb >> 15] |= 1ULL << ((nb >> 9) & 63);
                }
            } else {
                const bool ht_epoch = ctx.vis_ht.epoch_mode_;
                for (uint32_t j = 0; j < deg; ++j) {
                    const uint32_t nb = nbrs[j];
                    if (ht_epoch ? ctx.vis_ht.check_and_mark_epoch(nb) : ctx.vis_ht.check_and_mark_large(nb)) continue;
                    unvis_ids[nu] = nb;
                    unvis_ptrs[nu] = codes_base + static_cast<size_t>(nb) * sw;
                    ++nu;
                }
            }

            constexpr uint32_t kPfCap = 8;
            const uint32_t pf_n = std::min(nu, kPfCap);
            for (uint32_t i = 0; i < pf_n; ++i) {
                prefetchCodeLines<kCodeCl>(unvis_ptrs[i], code_cl);
            }
            score_unvis_hamming_lp<SW_T, kPfCap>(q_ptr, sw, code_cl, unvis_ids, unvis_ptrs, nu, lp);
        }

        if (lp.cur_ < lp.size_) {
            const uint32_t nf = IntBeamPool::rawid(lp.ids_[lp.cur_]);
            if (nf != pf2_pred) prefetchL0List(l0_base, nf, v.l0_stride);
        }
    }

    return finalize_binary_pool(v, lp, k, out_ids, out_dists);
}

template <int G, size_t SW_T, bool USE_TERM_EPS>
__attribute__((noinline)) void run_binary_batch_interleaved(const BinaryView& v, const uint8_t* queries, size_t nq,
                                                            int k, int ef, int64_t* out_ids, uint32_t* out_dists,
                                                            int n_threads, float term_eps) {
#ifndef _OPENMP
    (void)n_threads;
#endif
    constexpr size_t kCodeCl = (SW_T > 0) ? ((SW_T * sizeof(uint64_t) + 63) / 64) : 0;
    const size_t sw = (SW_T > 0) ? SW_T : v.stride_words;
    const size_t code_cl = (kCodeCl > 0) ? kCodeCl : ((sw * sizeof(uint64_t) + 63) / 64);
    const size_t eff_ef = static_cast<size_t>(std::max(k, ef));
    const float term_scale = (term_eps > 0.0f) ? (1.0f + term_eps) : 1.0f;
    const size_t vis_words = (v.n + 63) / 64;
    const bool ht_eligible = (vis_words >= 8192ULL && eff_ef <= 32);
    const size_t ht_cap = (eff_ef <= 24) ? 2048 : 4096;
    const uint32_t* const l0_base = v.l0;
    const uint64_t* const codes_base = v.codes;

    constexpr size_t kTile = 32;
    const size_t n_tiles = (nq + kTile - 1) / kTile;

    struct Slot {
        size_t qi = 0;
        alignas(64) std::array<uint64_t, 256> q_stack{};
        std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> q_heap;
        uint64_t* q_ptr = nullptr;
        uint32_t cur_x = 0;
        uint32_t pf_pred = UINT32_MAX;
        uint32_t nu = 0;
        bool use_ht = false;
        bool active = false;
        alignas(64) uint32_t unvis_ids[256] = {};
        alignas(64) const uint64_t* unvis_ptrs[256] = {};
    };

#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads) if (n_threads > 1 && nq > 1)
#endif
    {
        std::vector<BinarySearchCtx>& ctxs = get_tl_binary_ctxs(G);
        std::array<Slot, G> sl;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (size_t ti = 0; ti < n_tiles; ++ti) {
            const size_t q0 = ti * kTile;
            const size_t b = std::min(kTile, nq - q0);
            size_t next_bi = 0;
            int active_cnt = 0;

            auto finish_slot = [&](int s) __attribute__((always_inline)) {
                const size_t qi = sl[s].qi;
                finalize_binary_pool(v, ctxs[s].lp, k, out_ids + qi * static_cast<size_t>(k),
                                     out_dists ? out_dists + qi * static_cast<size_t>(k) : nullptr);
            };

            auto advance_slot = [&](int s) __attribute__((always_inline)) -> bool {
                IntBeamPool& lp = ctxs[s].lp;
                if (!lp.has_next()) return false;
                if constexpr (USE_TERM_EPS) {
                    if (lp.size_ >= k &&
                        static_cast<float>(lp.dists_[lp.cur_]) > static_cast<float>(lp.dists_[k - 1]) * term_scale)
                        return false;
                }
                const uint32_t x = lp.pop();
                sl[s].cur_x = x;
                if (x != sl[s].pf_pred) prefetchL0List(l0_base, x, v.l0_stride);
                if (lp.cur_ < lp.size_) {
                    const uint32_t nxt = IntBeamPool::rawid(lp.ids_[lp.cur_]);
                    sl[s].pf_pred = nxt;
                    prefetchL0List(l0_base, nxt, v.l0_stride);
                } else {
                    sl[s].pf_pred = UINT32_MAX;
                }
                return true;
            };

            auto init_slot = [&](int s) -> bool {
                while (next_bi < b) {
                    const size_t qi = q0 + (next_bi++);
                    Slot& st = sl[s];
                    BinarySearchCtx& ctx = ctxs[s];
                    st.qi = qi;
                    st.pf_pred = UINT32_MAX;
                    st.nu = 0;
                    st.use_ht = ht_eligible;

                    if (sw > st.q_stack.size()) {
                        st.q_heap.assign(sw, 0);
                        st.q_ptr = st.q_heap.data();
                    } else {
                        st.q_ptr = st.q_stack.data();
                    }
                    st.q_ptr[sw - 1] = 0;
                    std::memcpy(st.q_ptr, queries + qi * v.num_bytes, v.num_bytes);

                    const auto [cur_obj, cur_dist] = descend_binary_upper<SW_T>(v, st.q_ptr, sw, code_cl);

                    reset_binary_visited(ctx, st.use_ht, ht_cap, vis_words, v.n);
                    if (st.use_ht)
                        ctx.vis_ht.check_and_mark(cur_obj);
                    else
                        mark_binary_vis_dirty(cur_obj, ctx.vis, ctx.vis_dirty);
                    ctx.lp.reset(static_cast<int>(eff_ef));
                    ctx.lp.insert(cur_obj, static_cast<int32_t>(cur_dist));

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
                    BinarySearchCtx& ctx = ctxs[s];
                    const uint32_t* lst = l0_base + static_cast<size_t>(st.cur_x) * v.l0_stride;
                    const uint32_t deg = std::min<uint32_t>(lst[0], 256u);
                    const uint32_t* nbrs = lst + 1;
                    st.nu = 0;
                    if (deg == 0) continue;
                    if (st.use_ht && !ctx.vis_ht.can_fit(deg)) [[unlikely]] {
                        ctx.vis_ht.spill_to_bitset_dirty(vis_words, ctx.vis, ctx.vis_dirty);
                        st.use_ht = false;
                    }
                    if (!st.use_ht) {
                        uint64_t* __restrict vis_p = ctx.vis.data();
                        uint64_t* __restrict dirty_p = ctx.vis_dirty.data();
                        const bool pf_vis = (ctx.vis.size() > 16384);
                        for (uint32_t j = 0; j < deg; ++j) {
                            if (pf_vis && j + 8 < deg) {
                                __builtin_prefetch(vis_p + (nbrs[j + 8] >> 6), 1, 1);
                            }
                            const uint32_t nb = nbrs[j];
                            const uint64_t w = nb >> 6;
                            const uint64_t bit = 1ULL << (nb & 63);
                            const uint64_t prev = vis_p[w];
                            vis_p[w] = prev | bit;
                            if ((prev & bit) == 0) {
                                dirty_p[w >> 9] |= 1ULL << ((w >> 3) & 63);
                                const uint64_t* vp = codes_base + static_cast<size_t>(nb) * sw;
                                if (st.nu < 8) prefetchCodeLines<kCodeCl>(vp, code_cl);
                                st.unvis_ids[st.nu] = nb;
                                st.unvis_ptrs[st.nu] = vp;
                                ++st.nu;
                            }
                        }
                    } else {
                        const bool ht_epoch = ctx.vis_ht.epoch_mode_;
                        for (uint32_t j = 0; j < deg; ++j) {
                            const uint32_t nb = nbrs[j];
                            if (ht_epoch ? ctx.vis_ht.check_and_mark_epoch(nb) : ctx.vis_ht.check_and_mark_large(nb))
                                continue;
                            const uint64_t* vp = codes_base + static_cast<size_t>(nb) * sw;
                            if (st.nu < 8) prefetchCodeLines<kCodeCl>(vp, code_cl);
                            st.unvis_ids[st.nu] = nb;
                            st.unvis_ptrs[st.nu] = vp;
                            ++st.nu;
                        }
                    }
                }

                for (int s = 0; s < G; ++s) {
                    if (!sl[s].active || sl[s].nu == 0) continue;
                    score_unvis_hamming_lp<SW_T, 8>(sl[s].q_ptr, sw, code_cl, sl[s].unvis_ids, sl[s].unvis_ptrs,
                                                    sl[s].nu, ctxs[s].lp);
                    sl[s].nu = 0;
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

// Standard HNSW RNG heuristic pruning with optional alpha relaxation and keep_pruned backfill.
void selectNeighborsHeuristic(const uint64_t* codes, size_t stride_words, std::vector<DistId>& cands, size_t max_m,
                              float alpha, bool keep_pruned, std::vector<uint32_t>& out) {
    out.clear();
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(),
              [](const DistId& a, const DistId& b) { return a.dist < b.dist || (a.dist == b.dist && a.id < b.id); });
    if (cands.size() <= max_m) {
        for (const auto& c : cands) out.push_back(c.id);
        return;
    }

    std::vector<DistId> discarded;
    const bool use_alpha = (alpha > 1.0f);
    for (const auto& c : cands) {
        if (out.size() >= max_m) break;
        const uint64_t* c_ptr = codes + static_cast<size_t>(c.id) * stride_words;
        bool good = true;
        for (uint32_t sel_id : out) {
            const uint32_t d_cs = hammingDist(c_ptr, codes + static_cast<size_t>(sel_id) * stride_words, stride_words);
            if (use_alpha) {
                if (static_cast<float>(d_cs) * alpha < static_cast<float>(c.dist)) {
                    good = false;
                    break;
                }
            } else if (d_cs < c.dist) {
                good = false;
                break;
            }
        }
        if (good) {
            out.push_back(c.id);
        } else if (keep_pruned) {
            discarded.push_back(c);
        }
    }
    if (keep_pruned) {
        for (const auto& d : discarded) {
            if (out.size() >= max_m) break;
            out.push_back(d.id);
        }
    }
}

constexpr size_t kNumLocks = 4096;

struct alignas(64) PaddedMutex {
    std::mutex mu;
};

} // namespace

BinaryIndex::BinaryIndex(size_t num_bytes) : num_bytes_(num_bytes), stride_words_((num_bytes + 7) / 8) {
    if (num_bytes == 0) {
        throw std::invalid_argument("BinaryIndex: num_bytes must be positive");
    }
}

void BinaryIndex::packVector(const uint8_t* src, uint64_t* dst) const noexcept {
    dst[stride_words_ - 1] = 0;
    std::memcpy(dst, src, num_bytes_);
}

void BinaryIndex::build(const uint8_t* data, size_t n, const BinaryBuildParams& params) {
    std::unique_lock<std::shared_mutex> lk(rw_mu_);
    if (n > 0 && data == nullptr) {
        throw std::invalid_argument("BinaryIndex::build: data pointer is null");
    }
    if (params.M < 2) {
        throw std::invalid_argument("BinaryIndex::build: M must be >= 2");
    }
    if (!(params.alpha >= 1.0f)) {
        throw std::invalid_argument("BinaryIndex::build: alpha must be >= 1.0");
    }

    M_ = params.M;
    M_upper_ = params.M_upper > 0 ? std::max(2, params.M_upper) : M_;
    M0_ = params.M0 > 0 ? std::max(2, params.M0) : 2 * M_;
    efc_ = std::max(params.ef_construction, M_);
    alpha_ = params.alpha;
    keep_pruned_ = params.keep_pruned;
    seed_ = params.seed;

    // l0_ row: [deg, nbr_0..nbr_{M0-1}, pad...] 64B-aligned
    l0_stride_ = (static_cast<size_t>(M0_) + 1 + 15) & ~size_t{15};
    up_stride_ = static_cast<size_t>(M_upper_) + 1;

    n_ = n;
    live_count_ = n;
    max_level_ = -1;
    entry_point_ = 0;

    codes_.assign(n * stride_words_, 0);
    l0_.assign(n * l0_stride_, 0);
    levels_.assign(n, 0);
    up_.assign(n, {});
    deleted_.assign(n, 0);
    internal_to_external_.resize(n);
    external_to_internal_.resize(n);

    if (n == 0) return;

    for (size_t i = 0; i < n; ++i) {
        packVector(data + i * num_bytes_, codePtrMut(static_cast<uint32_t>(i)));
        internal_to_external_[i] = static_cast<uint32_t>(i);
        external_to_internal_[i] = static_cast<uint32_t>(i);
        const int lev = HnswUpper::drawLevel(seed_, static_cast<uint32_t>(i), static_cast<uint32_t>(M_upper_));
        levels_[i] = static_cast<uint8_t>(lev);
        if (lev > 0) {
            up_[i].assign(static_cast<size_t>(lev) * up_stride_, 0);
        }
    }

    // Initialize node 0 as initial entry point
    entry_point_ = 0;
    max_level_ = static_cast<int>(levels_[0]);
    if (n == 1) return;

    int n_threads = params.n_threads;
#ifdef _OPENMP
    if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
    n_threads = 1;
#endif
    n_threads = std::max(1, n_threads);

    std::vector<PaddedMutex> locks(n_threads > 1 ? kNumLocks : 0);
    std::mutex ep_mu;
    std::atomic<uint32_t> atomic_ep{entry_point_};
    std::atomic<int> atomic_max_lev{max_level_};

    auto get_list_ptr = [&](uint32_t node, int level) noexcept -> uint32_t* {
        if (level == 0) return l0_.data() + static_cast<size_t>(node) * l0_stride_;
        return up_[node].data() + static_cast<size_t>(level - 1) * up_stride_;
    };

    auto search_layer_build = [&](const uint64_t* q_ptr, uint32_t enter_id, int level, int ef, VisitedGen& vt,
                                  std::vector<DistId>& out_cands) {
        out_cands.clear();
        vt.prepare(n_);
        vt.testAndSet(enter_id);

        const uint32_t d0 = hammingDist(q_ptr, codePtr(enter_id), stride_words_);
        std::priority_queue<DistId, std::vector<DistId>, MinDistIdCmp> cand_min;
        std::priority_queue<DistId, std::vector<DistId>, MaxDistIdCmp> top_max;
        cand_min.push({d0, enter_id});
        top_max.push({d0, enter_id});

        std::vector<uint32_t> nbr_buf;
        while (!cand_min.empty()) {
            const DistId cur = cand_min.top();
            cand_min.pop();
            if (cur.dist > top_max.top().dist && static_cast<int>(top_max.size()) >= ef) break;

            nbr_buf.clear();
            if (n_threads > 1) {
                std::lock_guard<std::mutex> lk(locks[cur.id & (kNumLocks - 1)].mu);
                const uint32_t* lst = get_list_ptr(cur.id, level);
                const uint32_t deg = lst[0];
                nbr_buf.assign(lst + 1, lst + 1 + deg);
            } else {
                const uint32_t* lst = get_list_ptr(cur.id, level);
                const uint32_t deg = lst[0];
                nbr_buf.assign(lst + 1, lst + 1 + deg);
            }

            for (uint32_t nb : nbr_buf) {
                if (!vt.testAndSet(nb)) continue;
                const uint32_t d = hammingDist(q_ptr, codePtr(nb), stride_words_);
                if (static_cast<int>(top_max.size()) < ef || d < top_max.top().dist) {
                    cand_min.push({d, nb});
                    top_max.push({d, nb});
                    if (static_cast<int>(top_max.size()) > ef) top_max.pop();
                }
            }
        }
        while (!top_max.empty()) {
            out_cands.push_back(top_max.top());
            top_max.pop();
        }
    };

    auto insert_one = [&](uint32_t id, VisitedGen& vt, std::vector<DistId>& cands, std::vector<uint32_t>& selected,
                          std::vector<DistId>& rev_cands, std::vector<uint32_t>& rev_selected) {
        const uint64_t* q_ptr = codePtr(id);
        const int cur_lev = static_cast<int>(levels_[id]);
        uint32_t ep = (n_threads > 1) ? atomic_ep.load(std::memory_order_acquire) : entry_point_;
        int max_l = (n_threads > 1) ? atomic_max_lev.load(std::memory_order_acquire) : max_level_;

        uint32_t cur_obj = ep;
        uint32_t cur_dist = hammingDist(q_ptr, codePtr(cur_obj), stride_words_);

        std::vector<uint32_t> nbr_buf;
        for (int lev = max_l; lev > cur_lev; --lev) {
            bool changed = true;
            while (changed) {
                changed = false;
                nbr_buf.clear();
                if (n_threads > 1) {
                    std::lock_guard<std::mutex> lk(locks[cur_obj & (kNumLocks - 1)].mu);
                    const uint32_t* lst = get_list_ptr(cur_obj, lev);
                    nbr_buf.assign(lst + 1, lst + 1 + lst[0]);
                } else {
                    const uint32_t* lst = get_list_ptr(cur_obj, lev);
                    nbr_buf.assign(lst + 1, lst + 1 + lst[0]);
                }
                for (uint32_t nb : nbr_buf) {
                    const uint32_t d = hammingDist(q_ptr, codePtr(nb), stride_words_);
                    if (d < cur_dist) {
                        cur_dist = d;
                        cur_obj = nb;
                        changed = true;
                    }
                }
            }
        }

        const int top_lev = std::min(cur_lev, max_l);
        for (int lev = top_lev; lev >= 0; --lev) {
            search_layer_build(q_ptr, cur_obj, lev, efc_, vt, cands);
            const size_t max_m = (lev == 0) ? static_cast<size_t>(M0_) : static_cast<size_t>(M_upper_);
            selectNeighborsHeuristic(codes_.data(), stride_words_, cands, max_m, alpha_, keep_pruned_, selected);

            if (!selected.empty()) {
                cur_obj = selected[0];
            }

            // Write forward list for `id`
            {
                std::unique_lock<std::mutex> lk;
                if (n_threads > 1) lk = std::unique_lock<std::mutex>(locks[id & (kNumLocks - 1)].mu);
                uint32_t* lst = get_list_ptr(id, lev);
                lst[0] = static_cast<uint32_t>(selected.size());
                std::memcpy(lst + 1, selected.data(), selected.size() * sizeof(uint32_t));
            }

            // Add reverse edges
            for (uint32_t nb : selected) {
                std::unique_lock<std::mutex> lk;
                if (n_threads > 1) lk = std::unique_lock<std::mutex>(locks[nb & (kNumLocks - 1)].mu);
                uint32_t* lst = get_list_ptr(nb, lev);
                const uint32_t deg = lst[0];
                bool already = false;
                for (uint32_t j = 1; j <= deg; ++j) {
                    if (lst[j] == id) {
                        already = true;
                        break;
                    }
                }
                if (already) continue;
                if (deg < max_m) {
                    lst[deg + 1] = id;
                    lst[0] = deg + 1;
                } else {
                    rev_cands.clear();
                    const uint64_t* nb_ptr = codePtr(nb);
                    rev_cands.push_back({hammingDist(nb_ptr, q_ptr, stride_words_), id});
                    for (uint32_t j = 1; j <= deg; ++j) {
                        const uint32_t other = lst[j];
                        rev_cands.push_back({hammingDist(nb_ptr, codePtr(other), stride_words_), other});
                    }
                    selectNeighborsHeuristic(codes_.data(), stride_words_, rev_cands, max_m, alpha_, keep_pruned_,
                                             rev_selected);
                    lst[0] = static_cast<uint32_t>(rev_selected.size());
                    std::memcpy(lst + 1, rev_selected.data(), rev_selected.size() * sizeof(uint32_t));
                }
            }
        }

        if (cur_lev > max_l) {
            if (n_threads > 1) {
                std::lock_guard<std::mutex> lk(ep_mu);
                if (cur_lev > atomic_max_lev.load(std::memory_order_relaxed)) {
                    atomic_ep.store(id, std::memory_order_release);
                    atomic_max_lev.store(cur_lev, std::memory_order_release);
                }
            } else {
                entry_point_ = id;
                max_level_ = cur_lev;
            }
        }
    };

    if (n_threads == 1) {
        VisitedGen vt;
        std::vector<DistId> cands, rev_cands;
        std::vector<uint32_t> selected, rev_selected;
        for (size_t i = 1; i < n; ++i) {
            insert_one(static_cast<uint32_t>(i), vt, cands, selected, rev_cands, rev_selected);
        }
    } else {
#ifdef _OPENMP
#pragma omp parallel num_threads(n_threads)
        {
            VisitedGen vt;
            std::vector<DistId> cands, rev_cands;
            std::vector<uint32_t> selected, rev_selected;
#pragma omp for schedule(dynamic, 64)
            for (size_t i = 1; i < n; ++i) {
                insert_one(static_cast<uint32_t>(i), vt, cands, selected, rev_cands, rev_selected);
            }
        }
        entry_point_ = atomic_ep.load(std::memory_order_relaxed);
        max_level_ = atomic_max_lev.load(std::memory_order_relaxed);
#endif
    }

    if (params.reorder && n > 2) {
        reorderGorder();
    }
    rebuildSearchCaches();
}

void BinaryIndex::clearSearchCaches() noexcept {
    upper_codes_.clear();
    gid_to_up_uid_.clear();
    up_uid_to_gid_.clear();
    up_off_.clear();
    up_nbrs_.clear();
}

void BinaryIndex::rebuildSearchCaches() {
    clearSearchCaches();
    if (n_ == 0) return;

    // Compact upper-layer codes + flat upper neighbor lists indexed by dense upper ID.
    if (max_level_ >= 1) {
        gid_to_up_uid_.assign(n_, UINT32_MAX);
        up_uid_to_gid_.reserve(n_ / std::max(1, M_upper_) + 16);
        for (size_t i = 0; i < n_; ++i) {
            if (levels_[i] > 0) {
                gid_to_up_uid_[i] = static_cast<uint32_t>(up_uid_to_gid_.size());
                up_uid_to_gid_.push_back(static_cast<uint32_t>(i));
            }
        }
        const size_t n_up = up_uid_to_gid_.size();
        if (n_up > 0 && gid_to_up_uid_[entry_point_] != UINT32_MAX) {
            upper_codes_.resize(n_up * stride_words_);
            for (size_t uid = 0; uid < n_up; ++uid) {
                const uint32_t gid = up_uid_to_gid_[uid];
                std::memcpy(upper_codes_.data() + uid * stride_words_, codePtr(gid), stride_words_ * sizeof(uint64_t));
            }
            const size_t slots = n_up * static_cast<size_t>(max_level_);
            up_off_.resize(slots + 1);
            uint32_t up_total = 0;
            for (size_t uid = 0; uid < n_up; ++uid) {
                const uint32_t gid = up_uid_to_gid_[uid];
                const int node_lev = static_cast<int>(levels_[gid]);
                for (int lev = 1; lev <= max_level_; ++lev) {
                    up_off_[uid * static_cast<size_t>(max_level_) + static_cast<size_t>(lev - 1)] = up_total;
                    if (lev <= node_lev) {
                        const uint32_t* lst = up_[gid].data() + static_cast<size_t>(lev - 1) * up_stride_;
                        up_total += lst[0];
                    }
                }
            }
            up_off_[slots] = up_total;
            up_nbrs_.resize(up_total);
            for (size_t uid = 0; uid < n_up; ++uid) {
                const uint32_t gid = up_uid_to_gid_[uid];
                const int node_lev = static_cast<int>(levels_[gid]);
                for (int lev = 1; lev <= node_lev; ++lev) {
                    const uint32_t* lst = up_[gid].data() + static_cast<size_t>(lev - 1) * up_stride_;
                    const uint32_t deg = lst[0];
                    const uint32_t off = up_off_[uid * static_cast<size_t>(max_level_) + static_cast<size_t>(lev - 1)];
                    for (uint32_t j = 0; j < deg; ++j) {
                        up_nbrs_[off + j] = gid_to_up_uid_[lst[j + 1]];
                    }
                }
            }
        } else {
            gid_to_up_uid_.clear();
            up_uid_to_gid_.clear();
        }
    }
}

void BinaryIndex::reorderGorder() {
    const size_t n = n_;
    constexpr int W = 5;
    std::vector<uint32_t> new_to_old;
    new_to_old.reserve(n);
    std::vector<uint8_t> placed(n, 0);

    uint32_t seed = entry_point_;
    uint32_t best_deg = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(n); ++i) {
        const uint32_t d = l0_[static_cast<size_t>(i) * l0_stride_];
        if (d > best_deg) {
            best_deg = d;
            seed = i;
        }
    }

    std::vector<uint8_t> gain(n, 0);
    std::vector<uint32_t> buckets[W + 1];
    for (int g = 1; g <= W; ++g) buckets[g].reserve(256);

    auto add_to_window = [&](uint32_t x) {
        const uint32_t* lst = l0_.data() + static_cast<size_t>(x) * l0_stride_;
        const uint32_t deg = lst[0];
        for (uint32_t j = 1; j <= deg; ++j) {
            const uint32_t u = lst[j];
            if (u >= n || placed[u]) continue;
            const uint8_t ng = static_cast<uint8_t>(gain[u] + 1);
            gain[u] = ng;
            if (ng <= W) buckets[ng].push_back(u);
        }
    };
    auto remove_from_window = [&](uint32_t x) {
        const uint32_t* lst = l0_.data() + static_cast<size_t>(x) * l0_stride_;
        const uint32_t deg = lst[0];
        for (uint32_t j = 1; j <= deg; ++j) {
            const uint32_t u = lst[j];
            if (u >= n || placed[u]) continue;
            const uint8_t g = gain[u];
            if (g > 0) {
                const uint8_t ng = static_cast<uint8_t>(g - 1);
                gain[u] = ng;
                if (ng > 0) buckets[ng].push_back(u);
            }
        }
    };

    uint32_t win[W];
    int win_sz = 0, win_pos = 0;
    uint32_t scan_cursor = 0;

    placed[seed] = 1;
    new_to_old.push_back(seed);
    add_to_window(seed);
    win[win_pos] = seed;
    win_pos = (win_pos + 1) % W;
    ++win_sz;

    for (size_t step = 1; step < n; ++step) {
        uint32_t best = UINT32_MAX;
        for (int g = W; g >= 1 && best == UINT32_MAX; --g) {
            auto& b = buckets[g];
            while (!b.empty()) {
                const uint32_t c = b.back();
                b.pop_back();
                if (!placed[c] && gain[c] == g) {
                    best = c;
                    break;
                }
            }
        }
        if (best == UINT32_MAX) {
            while (scan_cursor < static_cast<uint32_t>(n) && placed[scan_cursor]) ++scan_cursor;
            best = scan_cursor;
        }
        placed[best] = 1;
        new_to_old.push_back(best);
        if (win_sz == W) {
            remove_from_window(win[win_pos]);
        } else {
            ++win_sz;
        }
        win[win_pos] = best;
        win_pos = (win_pos + 1) % W;
        add_to_window(best);
    }

    std::vector<uint32_t> old_to_new(n);
    for (size_t ni = 0; ni < n; ++ni) {
        old_to_new[new_to_old[ni]] = static_cast<uint32_t>(ni);
    }

    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> new_codes(n * stride_words_, 0);
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> new_l0(n * l0_stride_, 0);
    std::vector<uint8_t> new_levels(n, 0);
    std::vector<std::vector<uint32_t>> new_up(n);
    std::vector<uint8_t> new_deleted(n, 0);
    std::vector<uint32_t> new_i2e(n);

    for (size_t ni = 0; ni < n; ++ni) {
        const uint32_t oi = new_to_old[ni];
        std::memcpy(new_codes.data() + ni * stride_words_, codes_.data() + static_cast<size_t>(oi) * stride_words_,
                    stride_words_ * sizeof(uint64_t));
        new_levels[ni] = levels_[oi];
        new_deleted[ni] = deleted_[oi];
        const uint32_t ext = internal_to_external_[oi];
        new_i2e[ni] = ext;
        external_to_internal_[ext] = static_cast<uint32_t>(ni);

        const uint32_t* old_lst = l0_.data() + static_cast<size_t>(oi) * l0_stride_;
        uint32_t* new_lst = new_l0.data() + ni * l0_stride_;
        const uint32_t deg = old_lst[0];
        new_lst[0] = deg;
        for (uint32_t j = 1; j <= deg; ++j) {
            new_lst[j] = old_to_new[old_lst[j]];
        }

        if (levels_[oi] > 0) {
            new_up[ni].resize(up_[oi].size(), 0);
            for (int lev = 1; lev <= static_cast<int>(levels_[oi]); ++lev) {
                const uint32_t* ol = up_[oi].data() + static_cast<size_t>(lev - 1) * up_stride_;
                uint32_t* nl = new_up[ni].data() + static_cast<size_t>(lev - 1) * up_stride_;
                const uint32_t udeg = ol[0];
                nl[0] = udeg;
                for (uint32_t j = 1; j <= udeg; ++j) {
                    nl[j] = old_to_new[ol[j]];
                }
            }
        }
    }

    codes_.swap(new_codes);
    l0_.swap(new_l0);
    levels_.swap(new_levels);
    up_.swap(new_up);
    deleted_.swap(new_deleted);
    internal_to_external_.swap(new_i2e);
    entry_point_ = old_to_new[entry_point_];
}

void BinaryIndex::reorderBFS() {
    const size_t n = n_;
    std::vector<uint32_t> new_to_old;
    new_to_old.reserve(n);
    std::vector<uint8_t> vis(n, 0);
    std::vector<uint32_t> q;
    q.reserve(n);

    auto push_bfs = [&](uint32_t start) {
        if (vis[start]) return;
        vis[start] = 1;
        size_t head = q.size();
        q.push_back(start);
        while (head < q.size()) {
            const uint32_t u = q[head++];
            new_to_old.push_back(u);
            const uint32_t* lst = l0_.data() + static_cast<size_t>(u) * l0_stride_;
            const uint32_t deg = lst[0];
            for (uint32_t j = 1; j <= deg; ++j) {
                const uint32_t nb = lst[j];
                if (!vis[nb]) {
                    vis[nb] = 1;
                    q.push_back(nb);
                }
            }
        }
    };

    push_bfs(entry_point_);
    for (size_t i = 0; i < n; ++i) {
        if (!vis[i]) push_bfs(static_cast<uint32_t>(i));
    }

    std::vector<uint32_t> old_to_new(n);
    for (size_t ni = 0; ni < n; ++ni) {
        old_to_new[new_to_old[ni]] = static_cast<uint32_t>(ni);
    }

    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> new_codes(n * stride_words_, 0);
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> new_l0(n * l0_stride_, 0);
    std::vector<uint8_t> new_levels(n, 0);
    std::vector<std::vector<uint32_t>> new_up(n);
    std::vector<uint8_t> new_deleted(n, 0);
    std::vector<uint32_t> new_i2e(n);

    for (size_t ni = 0; ni < n; ++ni) {
        const uint32_t oi = new_to_old[ni];
        std::memcpy(new_codes.data() + ni * stride_words_, codes_.data() + static_cast<size_t>(oi) * stride_words_,
                    stride_words_ * sizeof(uint64_t));
        new_levels[ni] = levels_[oi];
        new_deleted[ni] = deleted_[oi];
        const uint32_t ext = internal_to_external_[oi];
        new_i2e[ni] = ext;
        external_to_internal_[ext] = static_cast<uint32_t>(ni);

        const uint32_t* old_lst = l0_.data() + static_cast<size_t>(oi) * l0_stride_;
        uint32_t* new_lst = new_l0.data() + ni * l0_stride_;
        const uint32_t deg = old_lst[0];
        new_lst[0] = deg;
        for (uint32_t j = 1; j <= deg; ++j) {
            new_lst[j] = old_to_new[old_lst[j]];
        }

        if (levels_[oi] > 0) {
            new_up[ni].resize(up_[oi].size(), 0);
            for (int lev = 1; lev <= static_cast<int>(levels_[oi]); ++lev) {
                const uint32_t* ol = up_[oi].data() + static_cast<size_t>(lev - 1) * up_stride_;
                uint32_t* nl = new_up[ni].data() + static_cast<size_t>(lev - 1) * up_stride_;
                const uint32_t udeg = ol[0];
                nl[0] = udeg;
                for (uint32_t j = 1; j <= udeg; ++j) {
                    nl[j] = old_to_new[ol[j]];
                }
            }
        }
    }

    codes_.swap(new_codes);
    l0_.swap(new_l0);
    levels_.swap(new_levels);
    up_.swap(new_up);
    deleted_.swap(new_deleted);
    internal_to_external_.swap(new_i2e);
    entry_point_ = old_to_new[entry_point_];
}

uint32_t BinaryIndex::insert(const uint8_t* vec) {
    std::unique_lock<std::shared_mutex> lk(rw_mu_);
    return insertLocked(vec, static_cast<uint32_t>(external_to_internal_.size()), false);
}

uint32_t BinaryIndex::insertLocked(const uint8_t* vec, uint32_t ext_id, bool reuse_ext_id) {
    if (vec == nullptr) {
        throw std::invalid_argument("BinaryIndex::insert: vec pointer is null");
    }
    clearSearchCaches();
    if (l0_stride_ == 0) {
        l0_stride_ = (static_cast<size_t>(M0_) + 1 + 15) & ~size_t{15};
        up_stride_ = static_cast<size_t>(M_upper_) + 1;
    }

    const uint32_t id = static_cast<uint32_t>(n_);
    const int cur_lev = HnswUpper::drawLevel(seed_, id, static_cast<uint32_t>(M_upper_));

    codes_.resize((n_ + 1) * stride_words_, 0);
    packVector(vec, codePtrMut(id));
    l0_.resize((n_ + 1) * l0_stride_, 0);
    levels_.push_back(static_cast<uint8_t>(cur_lev));
    up_.emplace_back(cur_lev > 0 ? static_cast<size_t>(cur_lev) * up_stride_ : 0, 0);
    deleted_.push_back(0);
    internal_to_external_.push_back(ext_id);
    if (reuse_ext_id) {
        external_to_internal_[ext_id] = id;
    } else {
        external_to_internal_.push_back(id);
    }
    ++n_;
    ++live_count_;

    if (n_ == 1) {
        entry_point_ = 0;
        max_level_ = cur_lev;
        return ext_id;
    }

    auto get_list_ptr = [&](uint32_t node, int level) noexcept -> uint32_t* {
        if (level == 0) return l0_.data() + static_cast<size_t>(node) * l0_stride_;
        return up_[node].data() + static_cast<size_t>(level - 1) * up_stride_;
    };

    const uint64_t* q_ptr = codePtr(id);
    uint32_t cur_obj = entry_point_;
    uint32_t cur_dist = hammingDist(q_ptr, codePtr(cur_obj), stride_words_);

    for (int lev = max_level_; lev > cur_lev; --lev) {
        bool changed = true;
        while (changed) {
            changed = false;
            const uint32_t* lst = get_list_ptr(cur_obj, lev);
            const uint32_t deg = lst[0];
            for (uint32_t j = 1; j <= deg; ++j) {
                const uint32_t nb = lst[j];
                const uint32_t d = hammingDist(q_ptr, codePtr(nb), stride_words_);
                if (d < cur_dist) {
                    cur_dist = d;
                    cur_obj = nb;
                    changed = true;
                }
            }
        }
    }

    VisitedGen& vt = tlsVisited();
    std::vector<DistId> cands, rev_cands;
    std::vector<uint32_t> selected, rev_selected;
    const int top_lev = std::min(cur_lev, max_level_);

    for (int lev = top_lev; lev >= 0; --lev) {
        cands.clear();
        vt.prepare(n_);
        vt.testAndSet(cur_obj);
        const uint32_t d0 = hammingDist(q_ptr, codePtr(cur_obj), stride_words_);
        std::priority_queue<DistId, std::vector<DistId>, MinDistIdCmp> cand_min;
        std::priority_queue<DistId, std::vector<DistId>, MaxDistIdCmp> top_max;
        cand_min.push({d0, cur_obj});
        top_max.push({d0, cur_obj});

        while (!cand_min.empty()) {
            const DistId cur = cand_min.top();
            cand_min.pop();
            if (cur.dist > top_max.top().dist && static_cast<int>(top_max.size()) >= efc_) break;
            const uint32_t* lst = get_list_ptr(cur.id, lev);
            const uint32_t deg = lst[0];
            for (uint32_t j = 1; j <= deg; ++j) {
                const uint32_t nb = lst[j];
                if (!vt.testAndSet(nb)) continue;
                const uint32_t d = hammingDist(q_ptr, codePtr(nb), stride_words_);
                if (static_cast<int>(top_max.size()) < efc_ || d < top_max.top().dist) {
                    cand_min.push({d, nb});
                    top_max.push({d, nb});
                    if (static_cast<int>(top_max.size()) > efc_) top_max.pop();
                }
            }
        }
        while (!top_max.empty()) {
            cands.push_back(top_max.top());
            top_max.pop();
        }

        const size_t max_m = (lev == 0) ? static_cast<size_t>(M0_) : static_cast<size_t>(M_upper_);
        selectNeighborsHeuristic(codes_.data(), stride_words_, cands, max_m, alpha_, keep_pruned_, selected);
        if (!selected.empty()) cur_obj = selected[0];

        uint32_t* fwd = get_list_ptr(id, lev);
        fwd[0] = static_cast<uint32_t>(selected.size());
        std::memcpy(fwd + 1, selected.data(), selected.size() * sizeof(uint32_t));

        for (uint32_t nb : selected) {
            uint32_t* lst = get_list_ptr(nb, lev);
            const uint32_t deg = lst[0];
            bool already = false;
            for (uint32_t j = 1; j <= deg; ++j) {
                if (lst[j] == id) {
                    already = true;
                    break;
                }
            }
            if (already) continue;
            if (deg < max_m) {
                lst[deg + 1] = id;
                lst[0] = deg + 1;
            } else {
                rev_cands.clear();
                const uint64_t* nb_ptr = codePtr(nb);
                rev_cands.push_back({hammingDist(nb_ptr, q_ptr, stride_words_), id});
                for (uint32_t j = 1; j <= deg; ++j) {
                    const uint32_t other = lst[j];
                    rev_cands.push_back({hammingDist(nb_ptr, codePtr(other), stride_words_), other});
                }
                selectNeighborsHeuristic(codes_.data(), stride_words_, rev_cands, max_m, alpha_, keep_pruned_,
                                         rev_selected);
                lst[0] = static_cast<uint32_t>(rev_selected.size());
                std::memcpy(lst + 1, rev_selected.data(), rev_selected.size() * sizeof(uint32_t));
            }
        }
    }

    if (cur_lev > max_level_) {
        entry_point_ = id;
        max_level_ = cur_lev;
    }
    return ext_id;
}

bool BinaryIndex::remove(uint32_t ext_id) {
    std::unique_lock<std::shared_mutex> lk(rw_mu_);
    if (ext_id >= external_to_internal_.size()) return false;
    const uint32_t iid = external_to_internal_[ext_id];
    if (deleted_[iid]) return false;
    deleted_[iid] = 1;
    --live_count_;
    return true;
}

__attribute__((noinline, cold)) bool BinaryIndex::update(uint32_t ext_id, const uint8_t* vec) {
    if (vec == nullptr) {
        throw std::invalid_argument("BinaryIndex::update: vec pointer is null");
    }
    std::unique_lock<std::shared_mutex> lk(rw_mu_);
    if (ext_id >= external_to_internal_.size()) return false;
    const uint32_t old_iid = external_to_internal_[ext_id];
    if (old_iid >= n_ || deleted_[old_iid]) return false;
    deleted_[old_iid] = 1;
    --live_count_;
    insertLocked(vec, ext_id, true);
    return true;
}

__attribute__((noinline, cold)) void BinaryIndex::flush() {
    std::unique_lock<std::shared_mutex> lk(rw_mu_);
    if (n_ > 0)
        rebuildSearchCaches();
    else
        clearSearchCaches();
}

int BinaryIndex::searchSingle1T(const uint8_t* query, int k, int ef, int64_t* out_ids, uint32_t* out_dists,
                                float term_eps) const {
    std::shared_lock<std::shared_mutex> lk(rw_mu_);
    if (k <= 0) return 0;
    if (n_ == 0 || live_count_ == 0) {
        std::fill_n(out_ids, k, int64_t{-1});
        if (out_dists) std::fill_n(out_dists, k, std::numeric_limits<uint32_t>::max());
        return 0;
    }
    const int want_k = static_cast<int>(std::min<size_t>(static_cast<size_t>(k), live_count_));
    auto run_once = [&](int use_ef) -> int {
        if (num_bytes_ <= (1u << 20)) {
            const BinaryView v{num_bytes_,
                               stride_words_,
                               n_,
                               live_count_,
                               l0_stride_,
                               up_stride_,
                               entry_point_,
                               max_level_,
                               codes_.data(),
                               l0_.data(),
                               up_.data(),
                               deleted_.data(),
                               internal_to_external_.data(),
                               upper_codes_.empty() ? nullptr : upper_codes_.data(),
                               gid_to_up_uid_.empty() ? nullptr : gid_to_up_uid_.data(),
                               up_uid_to_gid_.empty() ? nullptr : up_uid_to_gid_.data(),
                               up_off_.empty() ? nullptr : up_off_.data(),
                               up_nbrs_.empty() ? nullptr : up_nbrs_.data()};
            auto call_sw = [&]<size_t SW_T>() -> int {
                if (term_eps > 0.0f) [[unlikely]] {
                    return search_binary_single_impl<SW_T, true>(v, query, k, use_ef, out_ids, out_dists, term_eps);
                }
                return search_binary_single_impl<SW_T, false>(v, query, k, use_ef, out_ids, out_dists, term_eps);
            };
            if (stride_words_ == 4) return call_sw.template operator()<4>();
            if (stride_words_ == 8) return call_sw.template operator()<8>();
            if (stride_words_ == 12) return call_sw.template operator()<12>();
            if (stride_words_ == 16) return call_sw.template operator()<16>();
            return call_sw.template operator()<0>();
        }
        return -1;
    };
    int got = run_once(ef);
    if (got >= 0) {
        if (got < want_k && live_count_ < n_) {
            const int widened =
                std::min<int>(static_cast<int>(n_), std::max(ef * 2, ef + static_cast<int>(n_ - live_count_)));
            if (widened > ef) got = run_once(widened);
        }
        return got;
    }

    alignas(64) std::array<uint64_t, 256> stack_q{};
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> heap_q;
    uint64_t* q_ptr = stack_q.data();
    if (stride_words_ > stack_q.size()) {
        heap_q.assign(stride_words_, 0);
        q_ptr = heap_q.data();
    }
    packVector(query, q_ptr);

    const size_t eff_ef = static_cast<size_t>(std::max(k, ef));
    uint32_t cur_obj = entry_point_;
    uint32_t cur_dist = hammingDist(q_ptr, codePtr(cur_obj), stride_words_);

    for (int lev = max_level_; lev >= 1; --lev) {
        bool changed = true;
        while (changed) {
            changed = false;
            const uint32_t* lst = up_[cur_obj].data() + static_cast<size_t>(lev - 1) * up_stride_;
            const uint32_t deg = lst[0];
            for (uint32_t j = 1; j <= deg; ++j) {
                if (j + 2 <= deg) prefetchCode(codePtr(lst[j + 2]));
                const uint32_t nb = lst[j];
                const uint32_t d = hammingDist(q_ptr, codePtr(nb), stride_words_);
                if (d < cur_dist) {
                    cur_dist = d;
                    cur_obj = nb;
                    changed = true;
                }
            }
        }
    }

    VisitedGen& vt = tlsVisited();
    vt.prepare(n_);
    vt.testAndSet(cur_obj);

    thread_local std::vector<DistId> cand_heap;
    thread_local std::vector<DistId> top_heap;
    cand_heap.clear();
    top_heap.clear();

    cand_heap.push_back({cur_dist, cur_obj});
    top_heap.push_back({cur_dist, cur_obj});

    const float term_scale = (term_eps > 0.0f) ? (1.0f + term_eps) : 1.0f;
    const uint32_t* l0_base = l0_.data();
    const uint64_t* codes_base = codes_.data();
    const size_t sw = stride_words_;
    uint32_t unvis[256];

    auto push_cand = [&](uint32_t id, uint32_t d) noexcept {
        if (top_heap.size() < eff_ef || d < top_heap[0].dist) {
            const DistId item{d, id};
            cand_heap.push_back(item);
            std::push_heap(cand_heap.begin(), cand_heap.end(), MinDistIdCmp{});
            top_heap.push_back(item);
            std::push_heap(top_heap.begin(), top_heap.end(), MaxDistIdCmp{});
            if (top_heap.size() > eff_ef) {
                std::pop_heap(top_heap.begin(), top_heap.end(), MaxDistIdCmp{});
                top_heap.pop_back();
            }
        }
    };

    while (!cand_heap.empty()) {
        std::pop_heap(cand_heap.begin(), cand_heap.end(), MinDistIdCmp{});
        const DistId cur = cand_heap.back();
        cand_heap.pop_back();

        if (top_heap.size() >= eff_ef) {
            const uint32_t bound = top_heap[0].dist;
            if (term_eps > 0.0f) {
                if (static_cast<float>(cur.dist) > static_cast<float>(bound) * term_scale) break;
            } else {
                if (cur.dist > bound) break;
            }
        }

        const uint32_t* lst = l0_base + static_cast<size_t>(cur.id) * l0_stride_;
        const uint32_t deg = lst[0];
        uint32_t nu = 0;
        for (uint32_t j = 1; j <= deg; ++j) {
            const uint32_t nb = lst[j];
            if (vt.testAndSet(nb)) {
                prefetchCode(codes_base + static_cast<size_t>(nb) * sw);
                if (nu < 256) {
                    unvis[nu++] = nb;
                }
            }
        }

        uint32_t j = 0;
#if (defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)) || defined(__AVX2__)
        for (; j + 8 <= nu; j += 8) {
            if (j + 16 <= nu) {
                for (uint32_t p = 8; p < 16; ++p) prefetchCode(codes_base + static_cast<size_t>(unvis[j + p]) * sw);
            }
            uint32_t d8[8];
            const uint32_t id0 = unvis[j], id1 = unvis[j + 1], id2 = unvis[j + 2], id3 = unvis[j + 3];
            const uint32_t id4 = unvis[j + 4], id5 = unvis[j + 5], id6 = unvis[j + 6], id7 = unvis[j + 7];
            hammingDist8x(q_ptr, codes_base + static_cast<size_t>(id0) * sw, codes_base + static_cast<size_t>(id1) * sw,
                          codes_base + static_cast<size_t>(id2) * sw, codes_base + static_cast<size_t>(id3) * sw,
                          codes_base + static_cast<size_t>(id4) * sw, codes_base + static_cast<size_t>(id5) * sw,
                          codes_base + static_cast<size_t>(id6) * sw, codes_base + static_cast<size_t>(id7) * sw, sw,
                          d8);
            push_cand(id0, d8[0]);
            push_cand(id1, d8[1]);
            push_cand(id2, d8[2]);
            push_cand(id3, d8[3]);
            push_cand(id4, d8[4]);
            push_cand(id5, d8[5]);
            push_cand(id6, d8[6]);
            push_cand(id7, d8[7]);
        }
#endif
        for (; j + 4 <= nu; j += 4) {
            if (j + 8 <= nu) {
                prefetchCode(codes_base + static_cast<size_t>(unvis[j + 4]) * sw);
                prefetchCode(codes_base + static_cast<size_t>(unvis[j + 5]) * sw);
                prefetchCode(codes_base + static_cast<size_t>(unvis[j + 6]) * sw);
                prefetchCode(codes_base + static_cast<size_t>(unvis[j + 7]) * sw);
            }
            uint32_t d4[4];
            const uint32_t id0 = unvis[j], id1 = unvis[j + 1], id2 = unvis[j + 2], id3 = unvis[j + 3];
            hammingDist4x(q_ptr, codes_base + static_cast<size_t>(id0) * sw, codes_base + static_cast<size_t>(id1) * sw,
                          codes_base + static_cast<size_t>(id2) * sw, codes_base + static_cast<size_t>(id3) * sw, sw,
                          d4);
            push_cand(id0, d4[0]);
            push_cand(id1, d4[1]);
            push_cand(id2, d4[2]);
            push_cand(id3, d4[3]);
        }
        for (; j < nu; ++j) {
            const uint32_t nb = unvis[j];
            const uint32_t d = hammingDist(q_ptr, codes_base + static_cast<size_t>(nb) * sw, sw);
            push_cand(nb, d);
        }
    }

    // Filter tombstones & map to external IDs
    size_t write_idx = 0;
    for (size_t i = 0; i < top_heap.size(); ++i) {
        const uint32_t iid = top_heap[i].id;
        if (!deleted_[iid]) {
            top_heap[write_idx++] = {top_heap[i].dist, internal_to_external_[iid]};
        }
    }
    top_heap.resize(write_idx);

    const int out_n = std::min(k, static_cast<int>(top_heap.size()));
    if (out_n > 0) {
        auto cmp = [](const DistId& a, const DistId& b) {
            return a.dist < b.dist || (a.dist == b.dist && a.id < b.id);
        };
        if (out_n < static_cast<int>(top_heap.size())) {
            std::partial_sort(top_heap.begin(), top_heap.begin() + out_n, top_heap.end(), cmp);
        } else {
            std::sort(top_heap.begin(), top_heap.end(), cmp);
        }
        for (int i = 0; i < out_n; ++i) {
            out_ids[i] = static_cast<int64_t>(top_heap[i].id);
            if (out_dists) out_dists[i] = top_heap[i].dist;
        }
    }
    for (int i = out_n; i < k; ++i) {
        out_ids[i] = -1;
        if (out_dists) out_dists[i] = std::numeric_limits<uint32_t>::max();
    }
    return out_n;
}

void BinaryIndex::searchBatch(const uint8_t* queries, size_t nq, int k, int ef, int64_t* out_ids, uint32_t* out_dists,
                              int n_threads, float term_eps) const {
    std::shared_lock<std::shared_mutex> lk(rw_mu_);
    if (nq == 0 || k <= 0) return;
#ifdef _OPENMP
    if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
    (void)n_threads;
    n_threads = 1;
#endif
    if (num_bytes_ <= (1u << 20) && n_ > 0 && live_count_ > 0) {
        const BinaryView v{num_bytes_,
                           stride_words_,
                           n_,
                           live_count_,
                           l0_stride_,
                           up_stride_,
                           entry_point_,
                           max_level_,
                           codes_.data(),
                           l0_.data(),
                           up_.data(),
                           deleted_.data(),
                           internal_to_external_.data(),
                           upper_codes_.empty() ? nullptr : upper_codes_.data(),
                           gid_to_up_uid_.empty() ? nullptr : gid_to_up_uid_.data(),
                           up_uid_to_gid_.empty() ? nullptr : up_uid_to_gid_.data(),
                           up_off_.empty() ? nullptr : up_off_.data(),
                           up_nbrs_.empty() ? nullptr : up_nbrs_.data()};
        if (nq >= 2 && (n_ >= 500000 || n_threads <= 1)) {
            auto launch = [&]<size_t SW_T>() {
                if (term_eps > 0.0f) [[unlikely]] {
                    run_binary_batch_interleaved<2, SW_T, true>(v, queries, nq, k, ef, out_ids, out_dists, n_threads,
                                                                term_eps);
                } else {
                    run_binary_batch_interleaved<2, SW_T, false>(v, queries, nq, k, ef, out_ids, out_dists, n_threads,
                                                                 term_eps);
                }
            };
            if (stride_words_ == 4)
                launch.template operator()<4>();
            else if (stride_words_ == 8)
                launch.template operator()<8>();
            else if (stride_words_ == 12)
                launch.template operator()<12>();
            else if (stride_words_ == 16)
                launch.template operator()<16>();
            else
                launch.template operator()<0>();
            return;
        }
        const int want_k = static_cast<int>(std::min<size_t>(static_cast<size_t>(k), live_count_));
        const int widened =
            (live_count_ < n_)
                ? std::min<int>(static_cast<int>(n_), std::max(ef * 2, ef + static_cast<int>(n_ - live_count_)))
                : ef;
        auto run_one_locked = [&]<size_t SW_T>(size_t qi) {
            const uint8_t* qp = queries + qi * num_bytes_;
            int64_t* ids_p = out_ids + qi * static_cast<size_t>(k);
            uint32_t* dists_p = out_dists ? out_dists + qi * static_cast<size_t>(k) : nullptr;
            int got = (term_eps > 0.0f)
                          ? search_binary_single_impl<SW_T, true>(v, qp, k, ef, ids_p, dists_p, term_eps)
                          : search_binary_single_impl<SW_T, false>(v, qp, k, ef, ids_p, dists_p, term_eps);
            if (got < want_k && widened > ef) [[unlikely]] {
                got = (term_eps > 0.0f)
                          ? search_binary_single_impl<SW_T, true>(v, qp, k, widened, ids_p, dists_p, term_eps)
                          : search_binary_single_impl<SW_T, false>(v, qp, k, widened, ids_p, dists_p, term_eps);
            }
        };
        auto run_batch_locked = [&]<size_t SW_T>() {
            if (n_threads <= 1 || nq <= 1) {
                for (size_t i = 0; i < nq; ++i) run_one_locked.template operator()<SW_T>(i);
                return;
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) num_threads(n_threads)
            for (size_t i = 0; i < nq; ++i) run_one_locked.template operator()<SW_T>(i);
#endif
        };
        if (stride_words_ == 4)
            run_batch_locked.template operator()<4>();
        else if (stride_words_ == 8)
            run_batch_locked.template operator()<8>();
        else if (stride_words_ == 12)
            run_batch_locked.template operator()<12>();
        else if (stride_words_ == 16)
            run_batch_locked.template operator()<16>();
        else
            run_batch_locked.template operator()<0>();
        return;
    }
    if (n_threads <= 1 || nq <= 1) {
        for (size_t i = 0; i < nq; ++i) {
            searchSingle1T(queries + i * num_bytes_, k, ef, out_ids + i * static_cast<size_t>(k),
                           out_dists ? out_dists + i * static_cast<size_t>(k) : nullptr, term_eps);
        }
        return;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) num_threads(n_threads)
    for (size_t i = 0; i < nq; ++i) {
        searchSingle1T(queries + i * num_bytes_, k, ef, out_ids + i * static_cast<size_t>(k),
                       out_dists ? out_dists + i * static_cast<size_t>(k) : nullptr, term_eps);
    }
#endif
}

static constexpr char kBinaryChecksumMagic[8] = {'A', 'F', 'B', 'N', 'C', 'S', 'U', 'M'};
static constexpr size_t kBinaryChecksumTrailerBytes = sizeof(kBinaryChecksumMagic) + sizeof(uint64_t);

__attribute__((noinline, cold)) void BinaryIndex::save(const std::string& path) const {
    std::shared_lock<std::shared_mutex> lk(rw_mu_);
    io::AtomicOutFile out(path, "BinaryIndex::save", size_t{1} << 20);
    std::ofstream& file = out.stream();
    detail::StreamHash hash;
    detail::HashingOutBuf hashing(file.rdbuf(), hash);
    std::ostream os(&hashing);

    const char magic[8] = {'A', 'F', 'B', 'N', '0', '0', '0', '1'};
    os.write(magic, 8);
    auto wr = [&](const auto& v) { os.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    wr(num_bytes_);
    wr(stride_words_);
    wr(n_);
    wr(live_count_);
    wr(M_);
    wr(M0_);
    wr(M_upper_);
    wr(efc_);
    wr(alpha_);
    wr(keep_pruned_);
    wr(seed_);
    wr(l0_stride_);
    wr(up_stride_);
    wr(entry_point_);
    wr(max_level_);
    if (n_ > 0) {
        os.write(reinterpret_cast<const char*>(codes_.data()),
                 static_cast<std::streamsize>(codes_.size() * sizeof(uint64_t)));
        os.write(reinterpret_cast<const char*>(l0_.data()),
                 static_cast<std::streamsize>(l0_.size() * sizeof(uint32_t)));
        os.write(reinterpret_cast<const char*>(levels_.data()), static_cast<std::streamsize>(levels_.size()));
        os.write(reinterpret_cast<const char*>(deleted_.data()), static_cast<std::streamsize>(deleted_.size()));
        os.write(reinterpret_cast<const char*>(internal_to_external_.data()),
                 static_cast<std::streamsize>(internal_to_external_.size() * sizeof(uint32_t)));
        const uint64_t ext_sz = external_to_internal_.size();
        wr(ext_sz);
        os.write(reinterpret_cast<const char*>(external_to_internal_.data()),
                 static_cast<std::streamsize>(ext_sz * sizeof(uint32_t)));
        for (size_t i = 0; i < n_; ++i) {
            if (levels_[i] > 0) {
                os.write(reinterpret_cast<const char*>(up_[i].data()),
                         static_cast<std::streamsize>(up_[i].size() * sizeof(uint32_t)));
            }
        }
    }
    os.write(kBinaryChecksumMagic, sizeof(kBinaryChecksumMagic));
    os.flush();
    const uint64_t digest = hash.finish();
    io::write_pod(file, digest);
    if (!os || !file) throw std::runtime_error("BinaryIndex::save: write error on " + path);
    out.commit();
    io::fsync_dir(std::filesystem::path(path).parent_path());
}

__attribute__((noinline, cold)) void BinaryIndex::load(const std::string& path) {
    std::unique_lock<std::shared_mutex> lk(rw_mu_);
    io::BufferedIn bio(path, std::ios::binary, size_t{1} << 20);
    std::ifstream& file = bio.stream;
    if (!file) throw std::runtime_error("BinaryIndex::load: failed to open " + path);
    detail::StreamHash hash;
    detail::HashingInBuf hashing(file.rdbuf(), hash);
    std::istream ifs(&hashing);

    char magic[8]{};
    ifs.read(magic, 8);
    if (std::memcmp(magic, "AFBN0001", 8) != 0) {
        throw std::runtime_error("BinaryIndex::load: invalid magic in " + path);
    }
    auto rd = [&](auto& v) { ifs.read(reinterpret_cast<char*>(&v), sizeof(v)); };
    rd(num_bytes_);
    rd(stride_words_);
    rd(n_);
    rd(live_count_);
    rd(M_);
    rd(M0_);
    rd(M_upper_);
    rd(efc_);
    rd(alpha_);
    rd(keep_pruned_);
    rd(seed_);
    rd(l0_stride_);
    rd(up_stride_);
    rd(entry_point_);
    rd(max_level_);
    if (n_ > 0) {
        codes_.resize(n_ * stride_words_);
        l0_.resize(n_ * l0_stride_);
        levels_.resize(n_);
        deleted_.resize(n_);
        internal_to_external_.resize(n_);
        up_.assign(n_, {});
        ifs.read(reinterpret_cast<char*>(codes_.data()),
                 static_cast<std::streamsize>(codes_.size() * sizeof(uint64_t)));
        ifs.read(reinterpret_cast<char*>(l0_.data()), static_cast<std::streamsize>(l0_.size() * sizeof(uint32_t)));
        ifs.read(reinterpret_cast<char*>(levels_.data()), static_cast<std::streamsize>(levels_.size()));
        ifs.read(reinterpret_cast<char*>(deleted_.data()), static_cast<std::streamsize>(deleted_.size()));
        ifs.read(reinterpret_cast<char*>(internal_to_external_.data()),
                 static_cast<std::streamsize>(internal_to_external_.size() * sizeof(uint32_t)));
        uint64_t ext_sz = 0;
        rd(ext_sz);
        external_to_internal_.resize(ext_sz);
        ifs.read(reinterpret_cast<char*>(external_to_internal_.data()),
                 static_cast<std::streamsize>(ext_sz * sizeof(uint32_t)));
        for (size_t i = 0; i < n_; ++i) {
            if (levels_[i] > 0) {
                up_[i].resize(static_cast<size_t>(levels_[i]) * up_stride_);
                ifs.read(reinterpret_cast<char*>(up_[i].data()),
                         static_cast<std::streamsize>(up_[i].size() * sizeof(uint32_t)));
            }
        }
    } else {
        codes_.clear();
        l0_.clear();
        levels_.clear();
        deleted_.clear();
        internal_to_external_.clear();
        external_to_internal_.clear();
        up_.clear();
    }
    if (!ifs) throw std::runtime_error("BinaryIndex::load: read error on " + path);

    char trailer[kBinaryChecksumTrailerBytes + 1];
    file.read(trailer, sizeof(trailer));
    const size_t extra = static_cast<size_t>(file.gcount());
    if (extra != 0) {
        if (extra != kBinaryChecksumTrailerBytes ||
            std::memcmp(trailer, kBinaryChecksumMagic, sizeof(kBinaryChecksumMagic)) != 0) {
            throw std::runtime_error("BinaryIndex::load: unexpected trailing bytes or corrupt trailer in " + path);
        }
        hash.update(trailer, sizeof(kBinaryChecksumMagic));
        uint64_t stored = 0;
        std::memcpy(&stored, trailer + sizeof(kBinaryChecksumMagic), sizeof(stored));
        if (hash.finish() != stored) {
            throw std::runtime_error("BinaryIndex::load: checksum mismatch, file is corrupt: " + path);
        }
    }

    if (n_ > 0)
        rebuildSearchCaches();
    else
        clearSearchCaches();
}

} // namespace ArcFlare
