#pragma once
// src/IndexSearchInternal.hpp — Internal beam kernels and search helpers.
#include "arcflare/Compiler.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/QueryNorm.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/Sq42u.hpp"
#include "IndexInternal.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ArcFlare {

inline int safe_cap_mul(int a, int b) {
    if (a <= 0 || b <= 0) return 0;
    const int64_t p = static_cast<int64_t>(a) * static_cast<int64_t>(b);
    return static_cast<int>(std::min<int64_t>(p, std::numeric_limits<int>::max() - 17));
}

namespace detail {

inline __attribute__((always_inline)) void mark_vis_dirty(uint32_t id,
                                                          std::vector<uint64_t, AlignedAlloc<uint64_t, 64>>& vis,
                                                          std::vector<uint64_t>& vis_dirty) noexcept {
    const uint64_t w = id >> 6;
    vis[w] |= 1ULL << (id & 63);
    vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
}

inline std::vector<SearchContext>& get_tl_batch_ctxs(size_t n) {
    static thread_local std::vector<SearchContext> tl_ctxs;
    if (tl_ctxs.size() < n) tl_ctxs.resize(n);
    return tl_ctxs;
}

inline __attribute__((always_inline)) void af_pf_l1(const void* p) noexcept {
#if defined(__AVX512F__)
    __builtin_prefetch(p, 0, 3);
#else
    __builtin_prefetch(p, 0, 1);
#endif
}
#if defined(__AVX2__)
inline __attribute__((always_inline)) void insert8_filtered_lp_vec(BeamPool& lp, const uint32_t* ids, __m256 vd) {
    alignas(32) float d8[8];
    if (lp.size_ == lp.capacity_) {
        const __m256 vw = _mm256_set1_ps(lp.dists_[lp.size_ - 1]);
        const int mask = af_cmplt_mask8(vd, vw);
        if (!mask) return;
        _mm256_store_ps(d8, vd);
        if (std::popcount(static_cast<unsigned>(mask)) <= 3) {
            int m = mask;
            while (m) {
                const int idx = std::countr_zero(static_cast<unsigned>(m));
                m &= m - 1;
                if (d8[idx] < lp.dists_[lp.size_ - 1]) lp.insert(ids[idx], d8[idx]);
            }
            return;
        }
    } else {
        _mm256_store_ps(d8, vd);
    }
    lp.insert8_sorted_unchecked(ids, d8);
}

inline __attribute__((always_inline)) void insert4_filtered_lp_vec(BeamPool& lp, const uint32_t* ids, __m128 vd4) {
    alignas(16) float d4[4];
    if (lp.size_ == lp.capacity_) {
        const __m128 vw4 = _mm_set1_ps(lp.dists_[lp.size_ - 1]);
        int m = af_cmplt_mask4(vd4, vw4);
        if (!m) return;
        _mm_store_ps(d4, vd4);
        while (m) {
            const int idx = std::countr_zero(static_cast<unsigned>(m));
            m &= m - 1;
            if (d4[idx] < lp.dists_[lp.size_ - 1]) lp.insert(ids[idx], d4[idx]);
        }
        return;
    }
    _mm_store_ps(d4, vd4);
    for (int j = 0; j < 4; ++j) lp.insert(ids[j], d4[j]);
}

inline __attribute__((always_inline)) void insert8_filtered_ilp_vec(IntBeamPool& lp, const uint32_t* ids, __m256i vd) {
    alignas(32) int32_t d8[8];
    if (lp.size_ == lp.capacity_) {
        const int32_t w = lp.dists_[lp.size_ - 1];
        const int mask = af_cmpgt_i32_mask8(_mm256_set1_epi32(w), vd);
        if (!mask) return;
        _mm256_store_si256(reinterpret_cast<__m256i*>(d8), vd);
        if (std::popcount(static_cast<unsigned>(mask)) <= 3) {
            int m = mask;
            while (m) {
                const int idx = std::countr_zero(static_cast<unsigned>(m));
                m &= m - 1;
                if (d8[idx] < lp.dists_[lp.size_ - 1]) lp.insert(ids[idx], d8[idx]);
            }
            return;
        }
    } else {
        _mm256_store_si256(reinterpret_cast<__m256i*>(d8), vd);
    }
    lp.insert8_sorted_unchecked(ids, d8);
}

inline __attribute__((always_inline)) void insert4_filtered_ilp_vec(IntBeamPool& lp, const uint32_t* ids, __m128i vd4) {
    alignas(16) int32_t d4[4];
    if (lp.size_ == lp.capacity_) {
        const int32_t w = lp.dists_[lp.size_ - 1];
        int m = af_cmpgt_i32_mask4(_mm_set1_epi32(w), vd4);
        if (!m) return;
        _mm_store_si128(reinterpret_cast<__m128i*>(d4), vd4);
        while (m) {
            const int idx = std::countr_zero(static_cast<unsigned>(m));
            m &= m - 1;
            if (d4[idx] < lp.dists_[lp.size_ - 1]) lp.insert(ids[idx], d4[idx]);
        }
        return;
    }
    _mm_store_si128(reinterpret_cast<__m128i*>(d4), vd4);
    for (int j = 0; j < 4; ++j) lp.insert(ids[j], d4[j]);
}
#endif

inline __attribute__((always_inline)) void insert4_filtered_lp(BeamPool& lp, const uint32_t* ids, const float* d4) {
#if defined(__AVX2__)
    if (lp.size_ == lp.capacity_) {
        const __m128 vw4 = _mm_set1_ps(lp.dists_[lp.size_ - 1]);
        int m = af_cmplt_mask4(_mm_loadu_ps(d4), vw4);
        while (m) {
            const int idx = std::countr_zero(static_cast<unsigned>(m));
            m &= m - 1;
            lp.insert(ids[idx], d4[idx]);
        }
        return;
    }
#endif
    for (int j = 0; j < 4; ++j) lp.insert(ids[j], d4[j]);
}

inline __attribute__((always_inline)) int trim_trailing_zeros_dim(const float* q_ptr, int Draw) noexcept {
    int d = Draw;
    while (d > 0 && q_ptr[d - 1] == 0.0f) --d;
    return (d > 0) ? d : Draw;
}

inline __attribute__((always_inline)) bool can_use_direct_pool(size_t refine_n, int lp_ef) noexcept {
    return refine_n <= static_cast<size_t>(lp_ef) ||
           (lp_ef >= 64 && refine_n <= static_cast<size_t>(lp_ef) * 2 && refine_n <= 1024);
}

inline __attribute__((always_inline)) int select_multipop_k(int ef_req, int base_k) noexcept {
    return (ef_req >= 32) ? base_k : ((ef_req >= 24) ? 2 : 1);
}

inline __attribute__((always_inline)) size_t sq4u_ht_cap_for_graph(bool coloc, int lp_ef, size_t avg_deg) noexcept {
    (void)lp_ef;
    (void)avg_deg;
    return coloc ? 1024 : 2048;
}

inline __attribute__((always_inline)) bool sq4u_ht_eligible(bool coloc, size_t vis_words, int lp_ef, int ef_req,
                                                            size_t avg_deg) noexcept {
    if (coloc) {
        const bool ef_ok = (ef_req > 0 && ef_req <= 64);
        return (vis_words >= 4096ULL) && (lp_ef <= 64 || ef_ok);
    }
    const size_t deg = (avg_deg > 0) ? avg_deg : 32ULL;
    const int eff_ef = (ef_req > 0) ? std::min(ef_req, lp_ef) : lp_ef;
    const bool fits_ht = static_cast<size_t>(eff_ef) * deg <= 768ULL;
    return (vis_words >= 8192ULL) && (lp_ef <= 24 || (ef_req > 0 && ef_req <= 32 && fits_ht));
}

// Unified SQ4U L2 SIMD evaluator shared across beam search, coloc scan, and interleaved batch.
// STRIDE <= 128 uses fast int16 lanes; 64B-multiple STRIDE in (128, 1024] uses int32 lanes (zero saturation).
template <int STRIDE> struct Sq4uEvalCtx {
    static_assert(STRIDE <= 128 || (STRIDE <= 1024 && (STRIDE % 64 == 0)),
                  "Sq4uEvalCtx requires STRIDE <= 128 or 64B-multiple <= 1024");
    const int8_t* uq;
    int32_t qq2;
    float step;
    float h2;
    double inv_4h2;
#if defined(__AVX512BW__)
    __m512i m0F5;
#if !defined(__AVX512VNNI__)
    __m512i ones5;
#endif
    __m512i q_a0, q_a1;
    struct EmptyQTail {};
    struct Align64M512 {
        __m512i v;
    };
    [[no_unique_address]] std::conditional_t<(STRIDE == 128 || STRIDE == 192 || STRIDE == 256), Align64M512, EmptyQTail>
        q_a2{}, q_a3{};
    [[no_unique_address]] std::conditional_t<(STRIDE == 192 || STRIDE == 256), Align64M512, EmptyQTail> q_a4{}, q_a5{};
    [[no_unique_address]] std::conditional_t<(STRIDE == 256), Align64M512, EmptyQTail> q_a6{}, q_a7{};
#elif defined(__AVX2__)
    __m256i m0F, ones;
    __m256i q_b[STRIDE >= 128 ? 1 : (STRIDE == 64 ? 4 : 2)];
#endif

    Sq4uEvalCtx() = default;

    __attribute__((always_inline)) inline Sq4uEvalCtx(const int8_t* uq_, int32_t qq2_, float step_, float h2_,
                                                      double inv_4h2_)
        : uq(AF_ASSUME_ALIGNED(uq_, 64)), qq2(qq2_), step(step_), h2(h2_), inv_4h2(inv_4h2_) {
#if defined(__AVX512BW__)
        m0F5 = _mm512_set1_epi8(0x0F);
#if !defined(__AVX512VNNI__)
        ones5 = _mm512_set1_epi16(1);
#endif
        if constexpr (STRIDE == 16) {
            q_a0 = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(uq)));
            q_a1 = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(uq + 16)));
        } else if constexpr (STRIDE == 32) {
            q_a0 = _mm512_broadcast_i64x4(_mm256_load_si256(reinterpret_cast<const __m256i*>(uq)));
            q_a1 = _mm512_broadcast_i64x4(_mm256_load_si256(reinterpret_cast<const __m256i*>(uq + 32)));
        } else if constexpr (STRIDE == 64) {
            q_a0 = _mm512_load_si512(reinterpret_cast<const void*>(uq));
            q_a1 = _mm512_load_si512(reinterpret_cast<const void*>(uq + 64));
        } else if constexpr (STRIDE == 128) {
            q_a0 = _mm512_load_si512(reinterpret_cast<const void*>(uq));
            q_a1 = _mm512_load_si512(reinterpret_cast<const void*>(uq + 64));
            q_a2.v = _mm512_load_si512(reinterpret_cast<const void*>(uq + 128));
            q_a3.v = _mm512_load_si512(reinterpret_cast<const void*>(uq + 192));
        } else if constexpr (STRIDE == 192) {
            q_a0 = _mm512_load_si512(reinterpret_cast<const void*>(uq));
            q_a1 = _mm512_load_si512(reinterpret_cast<const void*>(uq + 64));
            q_a2.v = _mm512_load_si512(reinterpret_cast<const void*>(uq + 128));
            q_a3.v = _mm512_load_si512(reinterpret_cast<const void*>(uq + 192));
            q_a4.v = _mm512_load_si512(reinterpret_cast<const void*>(uq + 256));
            q_a5.v = _mm512_load_si512(reinterpret_cast<const void*>(uq + 320));
        } else if constexpr (STRIDE == 256) {
            q_a0 = _mm512_load_si512(reinterpret_cast<const void*>(uq));
            q_a1 = _mm512_load_si512(reinterpret_cast<const void*>(uq + 64));
            q_a2.v = _mm512_load_si512(reinterpret_cast<const void*>(uq + 128));
            q_a3.v = _mm512_load_si512(reinterpret_cast<const void*>(uq + 192));
            q_a4.v = _mm512_load_si512(reinterpret_cast<const void*>(uq + 256));
            q_a5.v = _mm512_load_si512(reinterpret_cast<const void*>(uq + 320));
            q_a6.v = _mm512_load_si512(reinterpret_cast<const void*>(uq + 384));
            q_a7.v = _mm512_load_si512(reinterpret_cast<const void*>(uq + 448));
        }
#elif defined(__AVX2__)
        m0F = _mm256_set1_epi8(0x0F);
        ones = _mm256_set1_epi16(1);
        if constexpr (STRIDE == 16) {
            q_b[0] = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(uq)));
            q_b[1] = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(uq + 16)));
        } else if constexpr (STRIDE <= 64) {
            constexpr int nchunks = STRIDE / 32;
            for (int c = 0; c < nchunks; ++c) {
                q_b[2 * c] = _mm256_load_si256(reinterpret_cast<const __m256i*>(uq + 64 * c));
                q_b[2 * c + 1] = _mm256_load_si256(reinterpret_cast<const __m256i*>(uq + 64 * c + 32));
            }
        }
#endif
    }

    __attribute__((always_inline)) inline float i32_to_dist1(int32_t s) const noexcept {
        return h2 * static_cast<float>(qq2 + 4 * s);
    }

#if defined(__AVX512BW__) || defined(__AVX2__)
    __attribute__((always_inline)) inline __m128 i32_to_dist4(__m128i vs) const {
        const __m128i arg = _mm_add_epi32(_mm_set1_epi32(qq2), _mm_slli_epi32(vs, 2));
        return _mm_mul_ps(_mm_set1_ps(h2), _mm_cvtepi32_ps(arg));
    }

    __attribute__((always_inline)) inline __m256 i32_to_dist8(__m256i vs8) const {
        const __m256i arg = _mm256_add_epi32(_mm256_set1_epi32(qq2), _mm256_slli_epi32(vs8, 2));
        return _mm256_mul_ps(_mm256_set1_ps(h2), _mm256_cvtepi32_ps(arg));
    }
#endif

#if defined(__AVX512BW__)
    __attribute__((always_inline)) inline __m512i eval_pair5_i16(__m512i v, __m512i qe, __m512i qo) const {
        const __m512i lo = _mm512_and_si512(v, m0F5);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        const __m512i a = _mm512_maddubs_epi16(lo, _mm512_sub_epi8(lo, qe));
        const __m512i b = _mm512_maddubs_epi16(hi, _mm512_sub_epi8(hi, qo));
        return _mm512_add_epi16(a, b);
    }
    __attribute__((always_inline)) inline __m512i eval_pair5(__m512i v, __m512i qe, __m512i qo) const {
#if defined(__AVX512VNNI__)
        const __m512i lo = _mm512_and_si512(v, m0F5);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, _mm512_sub_epi8(lo, qe));
        return _mm512_dpbusd_epi32(p, hi, _mm512_sub_epi8(hi, qo));
#else
        return _mm512_madd_epi16(eval_pair5_i16(v, qe, qo), ones5);
#endif
    }
    __attribute__((always_inline)) inline __m512i eval_pair5_acc(__m512i p, __m512i v, __m512i qe, __m512i qo) const {
#if defined(__AVX512VNNI__)
        const __m512i lo = _mm512_and_si512(v, m0F5);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        p = _mm512_dpbusd_epi32(p, lo, _mm512_sub_epi8(lo, qe));
        return _mm512_dpbusd_epi32(p, hi, _mm512_sub_epi8(hi, qo));
#else
        return _mm512_add_epi32(p, eval_pair5(v, qe, qo));
#endif
    }
#elif defined(__AVX2__)
    __attribute__((always_inline)) inline __m256i eval_pair2_i16(__m256i v, __m256i qe, __m256i qo) const {
        const __m256i lo = _mm256_and_si256(v, m0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        const __m256i a = _mm256_maddubs_epi16(lo, _mm256_sub_epi8(lo, qe));
        const __m256i b = _mm256_maddubs_epi16(hi, _mm256_sub_epi8(hi, qo));
        return _mm256_add_epi16(a, b);
    }
    __attribute__((always_inline)) inline __m256i eval_pair2(__m256i v, __m256i qe, __m256i qo) const {
        return _mm256_madd_epi16(eval_pair2_i16(v, qe, qo), ones);
    }
#endif

#if defined(__AVX512BW__) || defined(__AVX2__)
    __attribute__((always_inline)) inline __m128i eval4_ptrs_i32(const uint8_t* const* ptrs, int k) const {
#if defined(__AVX512BW__)
        if constexpr (STRIDE == 16) {
            __m512i v = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k])));
            v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 1])), 1);
            v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 2])), 2);
            v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 3])), 3);
            return sq4u::detail::hsum_128lanes_avx512_vec(eval_pair5(v, q_a0, q_a1));
        } else if constexpr (STRIDE == 32) {
            __m512i v01 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k])));
            v01 = _mm512_inserti64x4(v01, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 1])), 1);
            __m512i v23 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 2])));
            v23 = _mm512_inserti64x4(v23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 3])), 1);
            const __m512i t01 = eval_pair5(v01, q_a0, q_a1);
            const __m512i t23 = eval_pair5(v23, q_a0, q_a1);
            return hsum4_i32_avx2_vec(_mm512_castsi512_si256(t01), _mm512_extracti64x4_epi64(t01, 1),
                                      _mm512_castsi512_si256(t23), _mm512_extracti64x4_epi64(t23, 1));
        } else if constexpr (STRIDE == 64) {
            return hsum4_i32_avx512_vec(eval_pair5(_mm512_load_si512(AF_ASSUME_ALIGNED(ptrs[k], 64)), q_a0, q_a1),
                                        eval_pair5(_mm512_load_si512(AF_ASSUME_ALIGNED(ptrs[k + 1], 64)), q_a0, q_a1),
                                        eval_pair5(_mm512_load_si512(AF_ASSUME_ALIGNED(ptrs[k + 2], 64)), q_a0, q_a1),
                                        eval_pair5(_mm512_load_si512(AF_ASSUME_ALIGNED(ptrs[k + 3], 64)), q_a0, q_a1));
        } else if constexpr (STRIDE == 128) {
            auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m512i {
                const uint8_t* ap = AF_ASSUME_ALIGNED(ptr, 64);
#if defined(__AVX512VNNI__)
                return eval_pair5_acc(eval_pair5(_mm512_load_si512(ap), q_a0, q_a1), _mm512_load_si512(ap + 64), q_a2.v,
                                      q_a3.v);
#else
                const __m512i s = _mm512_add_epi16(eval_pair5_i16(_mm512_load_si512(ap), q_a0, q_a1),
                                                   eval_pair5_i16(_mm512_load_si512(ap + 64), q_a2.v, q_a3.v));
                return _mm512_madd_epi16(s, ones5);
#endif
            };
            return hsum4_i32_avx512_vec(eval_u128(ptrs[k]), eval_u128(ptrs[k + 1]), eval_u128(ptrs[k + 2]),
                                        eval_u128(ptrs[k + 3]));
        } else {
            return eval4_highd_avx512(ptrs[k], ptrs[k + 1], ptrs[k + 2], ptrs[k + 3]);
        }
#else
        if constexpr (STRIDE == 16) {
            const __m256i v01 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k]))),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 1])), 1);
            const __m256i v23 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 2]))),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 3])), 1);
            const __m256i p01 = eval_pair2(v01, q_b[0], q_b[1]);
            const __m256i p23 = eval_pair2(v23, q_b[0], q_b[1]);
            const __m256i u01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p01, p23), _mm256_unpackhi_epi32(p01, p23));
            const __m256i u23 = _mm256_add_epi32(u01, _mm256_shuffle_epi32(u01, _MM_SHUFFLE(1, 0, 3, 2)));
            return _mm_unpacklo_epi32(_mm256_castsi256_si128(u23), _mm256_extracti128_si256(u23, 1));
        } else if constexpr (STRIDE == 32) {
            return hsum4_i32_avx2_vec(
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k])), q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 1])), q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 2])), q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 3])), q_b[0], q_b[1]));
        } else if constexpr (STRIDE == 64) {
            const uint8_t* p0 = ptrs[k];
            const uint8_t* p1 = ptrs[k + 1];
            const uint8_t* p2 = ptrs[k + 2];
            const uint8_t* p3 = ptrs[k + 3];
            const __m256i s0 = _mm256_add_epi16(
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)), q_b[0], q_b[1]),
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 32)), q_b[2], q_b[3]));
            const __m256i s1 = _mm256_add_epi16(
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)), q_b[0], q_b[1]),
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 32)), q_b[2], q_b[3]));
            const __m256i s2 = _mm256_add_epi16(
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2)), q_b[0], q_b[1]),
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + 32)), q_b[2], q_b[3]));
            const __m256i s3 = _mm256_add_epi16(
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3)), q_b[0], q_b[1]),
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + 32)), q_b[2], q_b[3]));
            return hsum4_i32_avx2_vec(_mm256_madd_epi16(s0, ones), _mm256_madd_epi16(s1, ones),
                                      _mm256_madd_epi16(s2, ones), _mm256_madd_epi16(s3, ones));
        } else if constexpr (STRIDE == 128) {
            const uint8_t* p0 = ptrs[k];
            const uint8_t* p1 = ptrs[k + 1];
            const uint8_t* p2 = ptrs[k + 2];
            const uint8_t* p3 = ptrs[k + 3];
            const __m256i qe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq));
            const __m256i qo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32));
            __m256i s0 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)), qe0, qo0);
            __m256i s1 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)), qe0, qo0);
            __m256i s2 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2)), qe0, qo0);
            __m256i s3 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3)), qe0, qo0);
            for (int c = 1; c < 4; ++c) {
                const __m256i qe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64 * c));
                const __m256i qo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64 * c + 32));
                const int off = 32 * c;
                s0 = _mm256_add_epi16(
                    s0, eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off)), qe, qo));
                s1 = _mm256_add_epi16(
                    s1, eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off)), qe, qo));
                s2 = _mm256_add_epi16(
                    s2, eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off)), qe, qo));
                s3 = _mm256_add_epi16(
                    s3, eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off)), qe, qo));
            }
            return hsum4_i32_avx2_vec(_mm256_madd_epi16(s0, ones), _mm256_madd_epi16(s1, ones),
                                      _mm256_madd_epi16(s2, ones), _mm256_madd_epi16(s3, ones));
        } else {
            return eval4_highd_avx2(ptrs[k], ptrs[k + 1], ptrs[k + 2], ptrs[k + 3]);
        }
#endif
    }

    __attribute__((always_inline)) inline __m128i eval4_contig_i32(const uint8_t* p) const {
#if defined(__AVX512BW__)
        if constexpr (STRIDE == 16) {
            return sq4u::detail::hsum_128lanes_avx512_vec(
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)), q_a0, q_a1));
        } else if constexpr (STRIDE == 32) {
            const __m512i t01 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)), q_a0, q_a1);
            const __m512i t23 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 64)), q_a0, q_a1);
            return hsum4_i32_avx2_vec(_mm512_castsi512_si256(t01), _mm512_extracti64x4_epi64(t01, 1),
                                      _mm512_castsi512_si256(t23), _mm512_extracti64x4_epi64(t23, 1));
        } else if constexpr (STRIDE == 64) {
            const uint8_t* ap = AF_ASSUME_ALIGNED(p, 64);
            return hsum4_i32_avx512_vec(eval_pair5(_mm512_load_si512(ap), q_a0, q_a1),
                                        eval_pair5(_mm512_load_si512(ap + 64), q_a0, q_a1),
                                        eval_pair5(_mm512_load_si512(ap + 128), q_a0, q_a1),
                                        eval_pair5(_mm512_load_si512(ap + 192), q_a0, q_a1));
        } else if constexpr (STRIDE == 128) {
            auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m512i {
                const uint8_t* ap = AF_ASSUME_ALIGNED(ptr, 64);
#if defined(__AVX512VNNI__)
                return eval_pair5_acc(eval_pair5(_mm512_load_si512(ap), q_a0, q_a1), _mm512_load_si512(ap + 64), q_a2.v,
                                      q_a3.v);
#else
                const __m512i s = _mm512_add_epi16(eval_pair5_i16(_mm512_load_si512(ap), q_a0, q_a1),
                                                   eval_pair5_i16(_mm512_load_si512(ap + 64), q_a2.v, q_a3.v));
                return _mm512_madd_epi16(s, ones5);
#endif
            };
            return hsum4_i32_avx512_vec(eval_u128(p), eval_u128(p + 128), eval_u128(p + 256), eval_u128(p + 384));
        } else {
            return eval4_highd_avx512(p, p + STRIDE, p + 2 * STRIDE, p + 3 * STRIDE);
        }
#else
        if constexpr (STRIDE == 16) {
            const __m256i p01 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), q_b[0], q_b[1]);
            const __m256i p23 =
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)), q_b[0], q_b[1]);
            const __m256i u01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p01, p23), _mm256_unpackhi_epi32(p01, p23));
            const __m256i u23 = _mm256_add_epi32(u01, _mm256_shuffle_epi32(u01, _MM_SHUFFLE(1, 0, 3, 2)));
            return _mm_unpacklo_epi32(_mm256_castsi256_si128(u23), _mm256_extracti128_si256(u23, 1));
        } else if constexpr (STRIDE == 32) {
            return hsum4_i32_avx2_vec(
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)), q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64)), q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 96)), q_b[0], q_b[1]));
        } else if constexpr (STRIDE == 64) {
            const __m256i s0 = _mm256_add_epi16(
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), q_b[0], q_b[1]),
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)), q_b[2], q_b[3]));
            const __m256i s1 = _mm256_add_epi16(
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64)), q_b[0], q_b[1]),
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 96)), q_b[2], q_b[3]));
            const __m256i s2 = _mm256_add_epi16(
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128)), q_b[0], q_b[1]),
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 160)), q_b[2], q_b[3]));
            const __m256i s3 = _mm256_add_epi16(
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 192)), q_b[0], q_b[1]),
                eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 224)), q_b[2], q_b[3]));
            return hsum4_i32_avx2_vec(_mm256_madd_epi16(s0, ones), _mm256_madd_epi16(s1, ones),
                                      _mm256_madd_epi16(s2, ones), _mm256_madd_epi16(s3, ones));
        } else if constexpr (STRIDE == 128) {
            __m256i s0, s1, s2, s3;
            for (int c = 0; c < 4; ++c) {
                const __m256i qe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64 * c));
                const __m256i qo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64 * c + 32));
                const int off = 32 * c;
                const __m256i a0 =
                    eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + off)), qe, qo);
                const __m256i a1 =
                    eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + STRIDE + off)), qe, qo);
                const __m256i a2 =
                    eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2 * STRIDE + off)), qe, qo);
                const __m256i a3 =
                    eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 3 * STRIDE + off)), qe, qo);
                if (c == 0) {
                    s0 = a0;
                    s1 = a1;
                    s2 = a2;
                    s3 = a3;
                } else {
                    s0 = _mm256_add_epi16(s0, a0);
                    s1 = _mm256_add_epi16(s1, a1);
                    s2 = _mm256_add_epi16(s2, a2);
                    s3 = _mm256_add_epi16(s3, a3);
                }
            }
            return hsum4_i32_avx2_vec(_mm256_madd_epi16(s0, ones), _mm256_madd_epi16(s1, ones),
                                      _mm256_madd_epi16(s2, ones), _mm256_madd_epi16(s3, ones));
        } else {
            return eval4_highd_avx2(p, p + STRIDE, p + 2 * STRIDE, p + 3 * STRIDE);
        }
#endif
    }

#if defined(__AVX512BW__)
    // High-D (STRIDE > 128, 64B-multiple <= 1024) int32-accumulated 4-row / 8-row kernels (zero int16 saturation).
    __attribute__((always_inline)) inline __m128i eval4_highd_avx512(const uint8_t* p0, const uint8_t* p1,
                                                                     const uint8_t* p2, const uint8_t* p3) const {
        const uint8_t* ap0 = AF_ASSUME_ALIGNED(p0, 64);
        const uint8_t* ap1 = AF_ASSUME_ALIGNED(p1, 64);
        const uint8_t* ap2 = AF_ASSUME_ALIGNED(p2, 64);
        const uint8_t* ap3 = AF_ASSUME_ALIGNED(p3, 64);
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        auto step_c = [&](int off, __m512i qe, __m512i qo) __attribute__((always_inline)) {
            a0 = eval_pair5_acc(a0, _mm512_load_si512(ap0 + off), qe, qo);
            a1 = eval_pair5_acc(a1, _mm512_load_si512(ap1 + off), qe, qo);
            a2 = eval_pair5_acc(a2, _mm512_load_si512(ap2 + off), qe, qo);
            a3 = eval_pair5_acc(a3, _mm512_load_si512(ap3 + off), qe, qo);
        };
        if constexpr (STRIDE == 192) {
            step_c(0, q_a0, q_a1);
            step_c(64, q_a2.v, q_a3.v);
            step_c(128, q_a4.v, q_a5.v);
        } else if constexpr (STRIDE == 256) {
            step_c(0, q_a0, q_a1);
            step_c(64, q_a2.v, q_a3.v);
            step_c(128, q_a4.v, q_a5.v);
            step_c(192, q_a6.v, q_a7.v);
        } else {
            constexpr int n64 = STRIDE / 64;
            for (int c = 0; c < n64; ++c) {
                const __m512i qe = _mm512_load_si512(reinterpret_cast<const void*>(uq + 128 * c));
                const __m512i qo = _mm512_load_si512(reinterpret_cast<const void*>(uq + 128 * c + 64));
                step_c(64 * c, qe, qo);
            }
        }
        return hsum4_i32_avx512_vec(a0, a1, a2, a3);
    }

    __attribute__((always_inline)) inline __m256i eval8_highd_avx512(const uint8_t* p0, const uint8_t* p1,
                                                                     const uint8_t* p2, const uint8_t* p3,
                                                                     const uint8_t* p4, const uint8_t* p5,
                                                                     const uint8_t* p6, const uint8_t* p7) const {
        const uint8_t* ap0 = AF_ASSUME_ALIGNED(p0, 64);
        const uint8_t* ap1 = AF_ASSUME_ALIGNED(p1, 64);
        const uint8_t* ap2 = AF_ASSUME_ALIGNED(p2, 64);
        const uint8_t* ap3 = AF_ASSUME_ALIGNED(p3, 64);
        const uint8_t* ap4 = AF_ASSUME_ALIGNED(p4, 64);
        const uint8_t* ap5 = AF_ASSUME_ALIGNED(p5, 64);
        const uint8_t* ap6 = AF_ASSUME_ALIGNED(p6, 64);
        const uint8_t* ap7 = AF_ASSUME_ALIGNED(p7, 64);
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
        __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
        auto step_c = [&](int off, __m512i qe, __m512i qo) __attribute__((always_inline)) {
            a0 = eval_pair5_acc(a0, _mm512_load_si512(ap0 + off), qe, qo);
            a1 = eval_pair5_acc(a1, _mm512_load_si512(ap1 + off), qe, qo);
            a2 = eval_pair5_acc(a2, _mm512_load_si512(ap2 + off), qe, qo);
            a3 = eval_pair5_acc(a3, _mm512_load_si512(ap3 + off), qe, qo);
            a4 = eval_pair5_acc(a4, _mm512_load_si512(ap4 + off), qe, qo);
            a5 = eval_pair5_acc(a5, _mm512_load_si512(ap5 + off), qe, qo);
            a6 = eval_pair5_acc(a6, _mm512_load_si512(ap6 + off), qe, qo);
            a7 = eval_pair5_acc(a7, _mm512_load_si512(ap7 + off), qe, qo);
        };
        if constexpr (STRIDE == 192) {
            step_c(0, q_a0, q_a1);
            step_c(64, q_a2.v, q_a3.v);
            step_c(128, q_a4.v, q_a5.v);
        } else if constexpr (STRIDE == 256) {
            step_c(0, q_a0, q_a1);
            step_c(64, q_a2.v, q_a3.v);
            step_c(128, q_a4.v, q_a5.v);
            step_c(192, q_a6.v, q_a7.v);
        } else {
            constexpr int n64 = STRIDE / 64;
            for (int c = 0; c < n64; ++c) {
                const __m512i qe = _mm512_load_si512(reinterpret_cast<const void*>(uq + 128 * c));
                const __m512i qo = _mm512_load_si512(reinterpret_cast<const void*>(uq + 128 * c + 64));
                step_c(64 * c, qe, qo);
            }
        }
        return _mm256_set_m128i(hsum4_i32_avx512_vec(a4, a5, a6, a7), hsum4_i32_avx512_vec(a0, a1, a2, a3));
    }

    __attribute__((always_inline)) inline __m256i eval8_s128_avx512(const uint8_t* p0, const uint8_t* p1,
                                                                    const uint8_t* p2, const uint8_t* p3,
                                                                    const uint8_t* p4, const uint8_t* p5,
                                                                    const uint8_t* p6, const uint8_t* p7) const {
        const uint8_t* ap0 = AF_ASSUME_ALIGNED(p0, 64);
        const uint8_t* ap1 = AF_ASSUME_ALIGNED(p1, 64);
        const uint8_t* ap2 = AF_ASSUME_ALIGNED(p2, 64);
        const uint8_t* ap3 = AF_ASSUME_ALIGNED(p3, 64);
        const uint8_t* ap4 = AF_ASSUME_ALIGNED(p4, 64);
        const uint8_t* ap5 = AF_ASSUME_ALIGNED(p5, 64);
        const uint8_t* ap6 = AF_ASSUME_ALIGNED(p6, 64);
        const uint8_t* ap7 = AF_ASSUME_ALIGNED(p7, 64);
#if defined(__AVX512VNNI__)
        __m512i a0 = eval_pair5(_mm512_load_si512(ap0), q_a0, q_a1);
        __m512i a1 = eval_pair5(_mm512_load_si512(ap1), q_a0, q_a1);
        __m512i a2 = eval_pair5(_mm512_load_si512(ap2), q_a0, q_a1);
        __m512i a3 = eval_pair5(_mm512_load_si512(ap3), q_a0, q_a1);
        __m512i a4 = eval_pair5(_mm512_load_si512(ap4), q_a0, q_a1);
        __m512i a5 = eval_pair5(_mm512_load_si512(ap5), q_a0, q_a1);
        __m512i a6 = eval_pair5(_mm512_load_si512(ap6), q_a0, q_a1);
        __m512i a7 = eval_pair5(_mm512_load_si512(ap7), q_a0, q_a1);
        a0 = eval_pair5_acc(a0, _mm512_load_si512(ap0 + 64), q_a2.v, q_a3.v);
        a1 = eval_pair5_acc(a1, _mm512_load_si512(ap1 + 64), q_a2.v, q_a3.v);
        a2 = eval_pair5_acc(a2, _mm512_load_si512(ap2 + 64), q_a2.v, q_a3.v);
        a3 = eval_pair5_acc(a3, _mm512_load_si512(ap3 + 64), q_a2.v, q_a3.v);
        a4 = eval_pair5_acc(a4, _mm512_load_si512(ap4 + 64), q_a2.v, q_a3.v);
        a5 = eval_pair5_acc(a5, _mm512_load_si512(ap5 + 64), q_a2.v, q_a3.v);
        a6 = eval_pair5_acc(a6, _mm512_load_si512(ap6 + 64), q_a2.v, q_a3.v);
        a7 = eval_pair5_acc(a7, _mm512_load_si512(ap7 + 64), q_a2.v, q_a3.v);
#else
        const __m512i s0 = eval_pair5_i16(_mm512_load_si512(ap0), q_a0, q_a1);
        const __m512i s1 = eval_pair5_i16(_mm512_load_si512(ap1), q_a0, q_a1);
        const __m512i s2 = eval_pair5_i16(_mm512_load_si512(ap2), q_a0, q_a1);
        const __m512i s3 = eval_pair5_i16(_mm512_load_si512(ap3), q_a0, q_a1);
        const __m512i s4 = eval_pair5_i16(_mm512_load_si512(ap4), q_a0, q_a1);
        const __m512i s5 = eval_pair5_i16(_mm512_load_si512(ap5), q_a0, q_a1);
        const __m512i s6 = eval_pair5_i16(_mm512_load_si512(ap6), q_a0, q_a1);
        const __m512i s7 = eval_pair5_i16(_mm512_load_si512(ap7), q_a0, q_a1);
        const __m512i a0 =
            _mm512_madd_epi16(_mm512_add_epi16(s0, eval_pair5_i16(_mm512_load_si512(ap0 + 64), q_a2.v, q_a3.v)), ones5);
        const __m512i a1 =
            _mm512_madd_epi16(_mm512_add_epi16(s1, eval_pair5_i16(_mm512_load_si512(ap1 + 64), q_a2.v, q_a3.v)), ones5);
        const __m512i a2 =
            _mm512_madd_epi16(_mm512_add_epi16(s2, eval_pair5_i16(_mm512_load_si512(ap2 + 64), q_a2.v, q_a3.v)), ones5);
        const __m512i a3 =
            _mm512_madd_epi16(_mm512_add_epi16(s3, eval_pair5_i16(_mm512_load_si512(ap3 + 64), q_a2.v, q_a3.v)), ones5);
        const __m512i a4 =
            _mm512_madd_epi16(_mm512_add_epi16(s4, eval_pair5_i16(_mm512_load_si512(ap4 + 64), q_a2.v, q_a3.v)), ones5);
        const __m512i a5 =
            _mm512_madd_epi16(_mm512_add_epi16(s5, eval_pair5_i16(_mm512_load_si512(ap5 + 64), q_a2.v, q_a3.v)), ones5);
        const __m512i a6 =
            _mm512_madd_epi16(_mm512_add_epi16(s6, eval_pair5_i16(_mm512_load_si512(ap6 + 64), q_a2.v, q_a3.v)), ones5);
        const __m512i a7 =
            _mm512_madd_epi16(_mm512_add_epi16(s7, eval_pair5_i16(_mm512_load_si512(ap7 + 64), q_a2.v, q_a3.v)), ones5);
#endif
        return _mm256_set_m128i(hsum4_i32_avx512_vec(a4, a5, a6, a7), hsum4_i32_avx512_vec(a0, a1, a2, a3));
    }

    __attribute__((always_inline)) static inline __m256i hsum8_256lanes_avx512(__m512i t01, __m512i t23, __m512i t45,
                                                                               __m512i t67) {
        const __m512i u0 = _mm512_add_epi32(_mm512_unpacklo_epi32(t01, t23), _mm512_unpackhi_epi32(t01, t23));
        const __m512i u1 = _mm512_add_epi32(_mm512_unpacklo_epi32(t45, t67), _mm512_unpackhi_epi32(t45, t67));
        const __m512i s = _mm512_add_epi32(_mm512_unpacklo_epi64(u0, u1), _mm512_unpackhi_epi64(u0, u1));
        const __m256i lo = _mm512_castsi512_si256(s);
        const __m256i hi = _mm512_extracti64x4_epi64(s, 1);
        const __m256i sum =
            _mm256_add_epi32(_mm256_permute2x128_si256(lo, hi, 0x20), _mm256_permute2x128_si256(lo, hi, 0x31));
        return _mm256_permutevar8x32_epi32(sum, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    }
#elif defined(__AVX2__)
    __attribute__((always_inline)) inline __m128i eval4_highd_avx2(const uint8_t* p0, const uint8_t* p1,
                                                                   const uint8_t* p2, const uint8_t* p3) const {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        constexpr int n32 = STRIDE / 32;
        for (int c = 0; c < n32; ++c) {
            const __m256i qe = _mm256_load_si256(reinterpret_cast<const __m256i*>(uq + 64 * c));
            const __m256i qo = _mm256_load_si256(reinterpret_cast<const __m256i*>(uq + 64 * c + 32));
            const int off = 32 * c;
            a0 = _mm256_add_epi32(a0,
                                  eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off)), qe, qo));
            a1 = _mm256_add_epi32(a1,
                                  eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off)), qe, qo));
            a2 = _mm256_add_epi32(a2,
                                  eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off)), qe, qo));
            a3 = _mm256_add_epi32(a3,
                                  eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off)), qe, qo));
        }
        return hsum4_i32_avx2_vec(a0, a1, a2, a3);
    }

    __attribute__((always_inline)) inline __m256i eval8_s128_avx2(const uint8_t* p0, const uint8_t* p1,
                                                                  const uint8_t* p2, const uint8_t* p3,
                                                                  const uint8_t* p4, const uint8_t* p5,
                                                                  const uint8_t* p6, const uint8_t* p7) const {
        const __m256i qe0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq));
        const __m256i qo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32));
        __m256i s0 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)), qe0, qo0);
        __m256i s1 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)), qe0, qo0);
        __m256i s2 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2)), qe0, qo0);
        __m256i s3 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3)), qe0, qo0);
        __m256i s4 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4)), qe0, qo0);
        __m256i s5 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5)), qe0, qo0);
        __m256i s6 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6)), qe0, qo0);
        __m256i s7 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7)), qe0, qo0);
        for (int c = 1; c < 4; ++c) {
            const __m256i qe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64 * c));
            const __m256i qo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64 * c + 32));
            const int off = 32 * c;
            s0 = _mm256_add_epi16(
                s0, eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + off)), qe, qo));
            s1 = _mm256_add_epi16(
                s1, eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + off)), qe, qo));
            s2 = _mm256_add_epi16(
                s2, eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + off)), qe, qo));
            s3 = _mm256_add_epi16(
                s3, eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + off)), qe, qo));
            s4 = _mm256_add_epi16(
                s4, eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + off)), qe, qo));
            s5 = _mm256_add_epi16(
                s5, eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + off)), qe, qo));
            s6 = _mm256_add_epi16(
                s6, eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + off)), qe, qo));
            s7 = _mm256_add_epi16(
                s7, eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + off)), qe, qo));
        }
        return _mm256_set_m128i(hsum4_i32_avx2_vec(_mm256_madd_epi16(s4, ones), _mm256_madd_epi16(s5, ones),
                                                   _mm256_madd_epi16(s6, ones), _mm256_madd_epi16(s7, ones)),
                                hsum4_i32_avx2_vec(_mm256_madd_epi16(s0, ones), _mm256_madd_epi16(s1, ones),
                                                   _mm256_madd_epi16(s2, ones), _mm256_madd_epi16(s3, ones)));
    }
#endif

    __attribute__((always_inline)) inline __m256i eval8_contig_i32(const uint8_t* p) const {
#if defined(__AVX512BW__)
        if constexpr (STRIDE == 16) {
            const __m512i p0 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)), q_a0, q_a1);
            const __m512i p1 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 64)), q_a0, q_a1);
            const __m512i u = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
            const __m512i v = _mm512_add_epi32(u, _mm512_shuffle_epi32(u, _MM_PERM_BADC));
            return _mm512_castsi512_si256(
                _mm512_permutexvar_epi32(_mm512_load_si512(sq4u::detail::kLanePerm8.data()), v));
        } else if constexpr (STRIDE == 32) {
            const __m512i t01 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)), q_a0, q_a1);
            const __m512i t23 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 64)), q_a0, q_a1);
            const __m512i t45 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 128)), q_a0, q_a1);
            const __m512i t67 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 192)), q_a0, q_a1);
            return hsum8_256lanes_avx512(t01, t23, t45, t67);
        } else if constexpr (STRIDE == 128) {
            return eval8_s128_avx512(p, p + 128, p + 256, p + 384, p + 512, p + 640, p + 768, p + 896);
        } else if constexpr (STRIDE > 128) {
            return eval8_highd_avx512(p, p + STRIDE, p + 2 * STRIDE, p + 3 * STRIDE, p + 4 * STRIDE, p + 5 * STRIDE,
                                      p + 6 * STRIDE, p + 7 * STRIDE);
        }
#elif defined(__AVX2__)
        if constexpr (STRIDE == 16) {
            const __m256i p01 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), q_b[0], q_b[1]);
            const __m256i p23 =
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)), q_b[0], q_b[1]);
            const __m256i p45 =
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64)), q_b[0], q_b[1]);
            const __m256i p67 =
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 96)), q_b[0], q_b[1]);
            const __m256i u0 = _mm256_add_epi32(_mm256_unpacklo_epi32(p01, p23), _mm256_unpackhi_epi32(p01, p23));
            const __m256i u1 = _mm256_add_epi32(_mm256_unpacklo_epi32(p45, p67), _mm256_unpackhi_epi32(p45, p67));
            const __m256i s = _mm256_add_epi32(_mm256_unpacklo_epi64(u0, u1), _mm256_unpackhi_epi64(u0, u1));
            return _mm256_permutevar8x32_epi32(s, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        } else if constexpr (STRIDE == 128) {
            return eval8_s128_avx2(p, p + 128, p + 256, p + 384, p + 512, p + 640, p + 768, p + 896);
        }
#endif
        return _mm256_set_m128i(eval4_contig_i32(p + static_cast<size_t>(4) * STRIDE), eval4_contig_i32(p));
    }

    __attribute__((always_inline)) inline __m256i eval8_ptrs_i32(const uint8_t* const* ptrs, int k) const {
#if defined(__AVX512BW__)
        if constexpr (STRIDE == 16) {
            auto load4 = [&](int off) __attribute__((always_inline)) -> __m512i {
                __m512i v = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[off])));
                v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[off + 1])), 1);
                v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[off + 2])), 2);
                return _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[off + 3])), 3);
            };
            const __m512i p0 = eval_pair5(load4(k), q_a0, q_a1);
            const __m512i p1 = eval_pair5(load4(k + 4), q_a0, q_a1);
            const __m512i u = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
            const __m512i v = _mm512_add_epi32(u, _mm512_shuffle_epi32(u, _MM_PERM_BADC));
            return _mm512_castsi512_si256(
                _mm512_permutexvar_epi32(_mm512_load_si512(sq4u::detail::kLanePerm8.data()), v));
        } else if constexpr (STRIDE == 32) {
            auto load2 = [&](int off) __attribute__((always_inline)) -> __m512i {
                __m512i v = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[off])));
                return _mm512_inserti64x4(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[off + 1])), 1);
            };
            return hsum8_256lanes_avx512(eval_pair5(load2(k), q_a0, q_a1), eval_pair5(load2(k + 2), q_a0, q_a1),
                                         eval_pair5(load2(k + 4), q_a0, q_a1), eval_pair5(load2(k + 6), q_a0, q_a1));
        } else if constexpr (STRIDE == 128) {
            return eval8_s128_avx512(ptrs[k], ptrs[k + 1], ptrs[k + 2], ptrs[k + 3], ptrs[k + 4], ptrs[k + 5],
                                     ptrs[k + 6], ptrs[k + 7]);
        } else if constexpr (STRIDE > 128) {
            return eval8_highd_avx512(ptrs[k], ptrs[k + 1], ptrs[k + 2], ptrs[k + 3], ptrs[k + 4], ptrs[k + 5],
                                      ptrs[k + 6], ptrs[k + 7]);
        }
#elif defined(__AVX2__)
        if constexpr (STRIDE == 16) {
            auto load2 = [&](int off) __attribute__((always_inline)) -> __m256i {
                return _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[off]))),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[off + 1])), 1);
            };
            const __m256i p01 = eval_pair2(load2(k), q_b[0], q_b[1]);
            const __m256i p23 = eval_pair2(load2(k + 2), q_b[0], q_b[1]);
            const __m256i p45 = eval_pair2(load2(k + 4), q_b[0], q_b[1]);
            const __m256i p67 = eval_pair2(load2(k + 6), q_b[0], q_b[1]);
            const __m256i u0 = _mm256_add_epi32(_mm256_unpacklo_epi32(p01, p23), _mm256_unpackhi_epi32(p01, p23));
            const __m256i u1 = _mm256_add_epi32(_mm256_unpacklo_epi32(p45, p67), _mm256_unpackhi_epi32(p45, p67));
            const __m256i s = _mm256_add_epi32(_mm256_unpacklo_epi64(u0, u1), _mm256_unpackhi_epi64(u0, u1));
            return _mm256_permutevar8x32_epi32(s, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        } else if constexpr (STRIDE == 128) {
            return eval8_s128_avx2(ptrs[k], ptrs[k + 1], ptrs[k + 2], ptrs[k + 3], ptrs[k + 4], ptrs[k + 5],
                                   ptrs[k + 6], ptrs[k + 7]);
        }
#endif
        return _mm256_set_m128i(eval4_ptrs_i32(ptrs, k + 4), eval4_ptrs_i32(ptrs, k));
    }

#if defined(__AVX512BW__)
    __attribute__((always_inline)) inline __m512i eval16_contig_i32(const uint8_t* p) const {
        if constexpr (STRIDE == 16) {
            const __m512i p0 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)), q_a0, q_a1);
            const __m512i p1 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 64)), q_a0, q_a1);
            const __m512i p2 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 128)), q_a0, q_a1);
            const __m512i p3 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 192)), q_a0, q_a1);
            const __m512i u01 = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
            const __m512i u23 = _mm512_add_epi32(_mm512_unpacklo_epi32(p2, p3), _mm512_unpackhi_epi32(p2, p3));
            const __m512i sum = _mm512_add_epi32(_mm512_unpacklo_epi64(u01, u23), _mm512_unpackhi_epi64(u01, u23));
            return _mm512_permutexvar_epi32(_mm512_load_si512(sq4u::detail::kLanePerm16.data()), sum);
        } else if constexpr (STRIDE == 32) {
            const __m512i t01 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)), q_a0, q_a1);
            const __m512i t23 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 64)), q_a0, q_a1);
            const __m512i t45 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 128)), q_a0, q_a1);
            const __m512i t67 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 192)), q_a0, q_a1);
            const __m512i t89 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 256)), q_a0, q_a1);
            const __m512i tAB = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 320)), q_a0, q_a1);
            const __m512i tCD = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 384)), q_a0, q_a1);
            const __m512i tEF = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 448)), q_a0, q_a1);
            const __m512i u0 = _mm512_add_epi32(_mm512_unpacklo_epi32(t01, t23), _mm512_unpackhi_epi32(t01, t23));
            const __m512i u1 = _mm512_add_epi32(_mm512_unpacklo_epi32(t45, t67), _mm512_unpackhi_epi32(t45, t67));
            const __m512i u2 = _mm512_add_epi32(_mm512_unpacklo_epi32(t89, tAB), _mm512_unpackhi_epi32(t89, tAB));
            const __m512i u3 = _mm512_add_epi32(_mm512_unpacklo_epi32(tCD, tEF), _mm512_unpackhi_epi32(tCD, tEF));
            const __m512i s_lo = _mm512_add_epi32(_mm512_unpacklo_epi64(u0, u1), _mm512_unpackhi_epi64(u0, u1));
            const __m512i s_hi = _mm512_add_epi32(_mm512_unpacklo_epi64(u2, u3), _mm512_unpackhi_epi64(u2, u3));
            const __m512i ev = _mm512_shuffle_i32x4(s_lo, s_hi, _MM_SHUFFLE(2, 0, 2, 0));
            const __m512i od = _mm512_shuffle_i32x4(s_lo, s_hi, _MM_SHUFFLE(3, 1, 3, 1));
            const __m512i tot = _mm512_add_epi32(ev, od);
            const __m512i perm = _mm512_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);
            return _mm512_permutexvar_epi32(perm, tot);
        } else {
            const __m256i lo = eval8_contig_i32(p);
            const __m256i hi = eval8_contig_i32(p + static_cast<size_t>(8) * STRIDE);
            return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        }
    }
#endif
#endif
};

inline __attribute__((always_inline)) int32_t sq4u_s_thresh(float worst_d, int32_t qq2, double inv_4h2) noexcept {
    if (!(worst_d < 1e30f) || !(inv_4h2 > 0.0)) return std::numeric_limits<int32_t>::max();
    const double raw = static_cast<double>(worst_d) * inv_4h2 - static_cast<double>(qq2) * 0.25;
    if (raw >= 2147483640.0) return std::numeric_limits<int32_t>::max();
    if (raw <= -2147483640.0) return std::numeric_limits<int32_t>::min();
    return static_cast<int32_t>(std::floor(raw)) + 1;
}

// ---------------------------------------------------------------------------
// SQ2U / SQ42U evaluator sharing IntBeamPool, COLOC, and HnswUpper descent.
// Computes exact Q10 combined score S_comb = w_hi * S_hi + w_lo * S_lo
// (safe int64 intermediate with saturation clamp to int32 range).
// ---------------------------------------------------------------------------
struct Sq42uEvalCtx {
    const int8_t* uq = nullptr;
    sq42u::LayoutSpec sp{};
    int32_t w_hi = 1024;
    int32_t w_lo = 0;
    int32_t qq2_hi = 0;
    int32_t qq2_lo = 0;
    float step_hi = 0.f;
    float step_lo = 0.f;

    __attribute__((always_inline)) inline int32_t eval1_i32(const uint8_t* rec) const noexcept {
        return sq42u::S42u_kernel_q10(rec, uq, sp, w_hi, w_lo);
    }

    __attribute__((always_inline)) inline void eval4_i32(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2,
                                                         const uint8_t* p3, int32_t out4[4]) const noexcept {
        sq42u::S42u_4x_kernel_q10(p0, p1, p2, p3, uq, sp, w_hi, w_lo, out4);
    }

    __attribute__((always_inline)) inline void eval8_contig_i32(const uint8_t* p, int32_t out8[8]) const noexcept {
        if (sp.d_hi == 0) [[likely]] {
            sq42u::S2u_8x_contig(p, sp.lo_bytes, uq, out8);
            return;
        }
        const size_t st = static_cast<size_t>(sp.stride);
        eval4_i32(p, p + st, p + 2 * st, p + 3 * st, out8);
        eval4_i32(p + 4 * st, p + 5 * st, p + 6 * st, p + 7 * st, out8 + 4);
    }

#if defined(__AVX512BW__) || defined(__AVX2__)
    __attribute__((always_inline)) inline __m256i eval8_contig_i32_vec(const uint8_t* p) const noexcept {
        if (sp.d_hi == 0) [[likely]] {
            return sq42u::S2u_8x_contig_vec(p, sp.lo_bytes, uq);
        }
        const size_t st = static_cast<size_t>(sp.stride);
        alignas(32) int32_t s8[8];
        eval4_i32(p, p + st, p + 2 * st, p + 3 * st, s8);
        eval4_i32(p + 4 * st, p + 5 * st, p + 6 * st, p + 7 * st, s8 + 4);
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(s8));
    }
#endif

    __attribute__((always_inline)) inline void eval_n_ptrs_i32(const uint8_t* const* ptrs, int n,
                                                               int32_t* out) const noexcept {
        int i = 0;
        for (; i + 4 <= n; i += 4) eval4_i32(ptrs[i], ptrs[i + 1], ptrs[i + 2], ptrs[i + 3], out + i);
        for (; i < n; ++i) out[i] = eval1_i32(ptrs[i]);
    }

    __attribute__((always_inline)) inline float i32_to_dist1(int32_t s_comb) const noexcept {
        if (sp.d_hi == 0) return sq42u::dist_from_S_2b(s_comb, qq2_lo, step_lo);
        if (sp.d_lo == 0) return sq4u::dist_from_S(s_comb, qq2_hi, step_hi);
        const int64_t qconst = static_cast<int64_t>(w_hi) * static_cast<int64_t>(qq2_hi) +
                               static_cast<int64_t>(w_lo) * static_cast<int64_t>(qq2_lo);
        return sq42u::dist_from_S_comb(s_comb, qconst, step_hi, step_lo);
    }
};

inline __attribute__((always_inline)) void sq42u_score_n_ctx_i32(const Sq42uEvalCtx& ec, const uint8_t* __restrict base,
                                                                 const uint32_t* __restrict ids, int n,
                                                                 int32_t* __restrict out) {
    const size_t st = static_cast<size_t>(ec.sp.stride);
    const int rec_cl = std::min(4, (ec.sp.stride + 63) / 64);
    int k = 0;
    for (; k + 4 <= n; k += 4) {
        const int pf_end = std::min(n, k + 8);
        for (int pi = k + 4; pi < pf_end; ++pi) {
            const uint8_t* vp = base + static_cast<size_t>(ids[pi]) * st;
            for (int cl = 0; cl < rec_cl; ++cl) af_pf_l1(vp + 64 * cl);
        }
        ec.eval4_i32(base + static_cast<size_t>(ids[k]) * st, base + static_cast<size_t>(ids[k + 1]) * st,
                     base + static_cast<size_t>(ids[k + 2]) * st, base + static_cast<size_t>(ids[k + 3]) * st, out + k);
    }
    for (; k < n; ++k) {
        out[k] = ec.eval1_i32(base + static_cast<size_t>(ids[k]) * st);
    }
}

__attribute__((noinline)) inline HnswUpper::DescendResultI32 sq42u_descend_dense_i32(const HnswUpper& hnsw_upper,
                                                                                     const uint8_t* up_base,
                                                                                     const Sq42uEvalCtx& ec) {
    const size_t st = static_cast<size_t>(ec.sp.stride);
    const int rec_cl = std::min(4, (ec.sp.stride + 63) / 64);
    auto pf_fn = [&](uint32_t uid) {
        const uint8_t* p = up_base + static_cast<size_t>(uid) * st;
        for (int cl = 0; cl < rec_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
    };
    auto s1 = [&](uint32_t uid) -> int32_t { return ec.eval1_i32(up_base + static_cast<size_t>(uid) * st); };
    auto sN = [&](const uint32_t* uids, int cnt, int32_t* out)
                  __attribute__((always_inline)) { sq42u_score_n_ctx_i32(ec, up_base, uids, cnt, out); };
    return hnsw_upper.descendDenseBatchI32<false>(s1, sN, pf_fn);
}

inline __attribute__((always_inline)) void sq42u_score_unvis_ilp(
    const Sq42uEvalCtx& ec, const uint32_t* u_ids, const uint8_t* const* u_ptrs, int u_cnt, IntBeamPool& lp,
    int32_t ext_s_thr = std::numeric_limits<int32_t>::max()) {
    const bool has_ext = (ext_s_thr < std::numeric_limits<int32_t>::max());
    const int rec_cl = std::min(4, (ec.sp.stride + 63) / 64);
    int i = 0;
    alignas(16) int32_t s4[4];
    for (; i + 4 <= u_cnt; i += 4) {
        const int pf_end = std::min(u_cnt, i + 8);
        for (int pi = i + 4; pi < pf_end; ++pi) {
            const uint8_t* vp = u_ptrs[pi];
            for (int cl = 0; cl < rec_cl; ++cl) af_pf_l1(vp + 64 * cl);
        }
        ec.eval4_i32(u_ptrs[i], u_ptrs[i + 1], u_ptrs[i + 2], u_ptrs[i + 3], s4);
        if (has_ext) {
            if (s4[0] < ext_s_thr) lp.insert(u_ids[i], s4[0]);
            if (s4[1] < ext_s_thr) lp.insert(u_ids[i + 1], s4[1]);
            if (s4[2] < ext_s_thr) lp.insert(u_ids[i + 2], s4[2]);
            if (s4[3] < ext_s_thr) lp.insert(u_ids[i + 3], s4[3]);
        } else {
            lp.insert(u_ids[i], s4[0]);
            lp.insert(u_ids[i + 1], s4[1]);
            lp.insert(u_ids[i + 2], s4[2]);
            lp.insert(u_ids[i + 3], s4[3]);
        }
    }
    for (; i < u_cnt; ++i) {
        const int32_t sv = ec.eval1_i32(u_ptrs[i]);
        if (has_ext && sv >= ext_s_thr) continue;
        lp.insert(u_ids[i], sv);
    }
}

inline __attribute__((always_inline)) uint64_t sq42u_score_coloc_sbv_ilp(
    const Sq42uEvalCtx& ec, const uint32_t* u_ids, const uint8_t* u_blk, size_t u_cnt, size_t N, IntBeamPool& lp,
    bool use_ht, VisitedHashTable& vis_ht, std::vector<uint64_t, AlignedAlloc<uint64_t, 64>>& vis,
    std::vector<uint64_t>& vis_dirty, int32_t ext_s_thr = std::numeric_limits<int32_t>::max()) {
    const size_t st = static_cast<size_t>(ec.sp.stride);
    const bool ht_epoch = vis_ht.epoch_mode_;
    const bool has_ext = (ext_s_thr < std::numeric_limits<int32_t>::max());
    uint64_t scored = 0;
    size_t ni = 0;

    auto check_mark_only = [&](uint32_t u) __attribute__((always_inline)) -> bool {
        if (u >= N) [[unlikely]]
            return false;
        if (use_ht) {
            if (ht_epoch ? vis_ht.check_and_mark_epoch(u) : vis_ht.check_and_mark_large(u)) return false;
        } else {
            const uint64_t w = u >> 6;
            const uint64_t bit = 1ULL << (u & 63);
            if (vis[w] & bit) return false;
            vis[w] |= bit;
            vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
        }
        return true;
    };

    int32_t s_thr = std::numeric_limits<int32_t>::max();
    auto update_s_thr = [&]() __attribute__((always_inline)) {
        if (has_ext) {
            s_thr = (lp.size_ == lp.capacity_) ? std::min(lp.dists_[lp.size_ - 1], ext_s_thr) : ext_s_thr;
        } else {
            s_thr = lp.dists_[lp.size_ - 1];
        }
    };

    if (ec.sp.d_hi == 0 && st > 128) {
        // Compact2b wide-stride (>128B): Visited-Before-Score (VBS) + 8-wide pointer batching
        // avoids streaming 3..8 cache lines per already-visited neighbor from L3/DRAM.
        uint32_t b_ids[8];
        const uint8_t* b_ptrs[8];
        int b_cnt = 0;
        const size_t pf_bytes = std::min<size_t>(st, 512);
        auto flush8 = [&]() __attribute__((always_inline)) {
#if defined(__AVX512BW__) || defined(__AVX2__)
            const __m256i vs8 = sq42u::S2u_8x_kernel_vec(b_ptrs[0], b_ptrs[1], b_ptrs[2], b_ptrs[3], b_ptrs[4],
                                                         b_ptrs[5], b_ptrs[6], b_ptrs[7], ec.uq, ec.sp.lo_bytes);
            scored += 8;
            if (!has_ext && lp.size_ < lp.capacity_) {
                alignas(32) int32_t s8[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
                for (int j = 0; j < 8; ++j) lp.insert(b_ids[j], s8[j]);
                if (lp.size_ == lp.capacity_) update_s_thr();
            } else {
                if (s_thr == std::numeric_limits<int32_t>::max()) update_s_thr();
                int mask = af_cmpgt_i32_mask8(_mm256_set1_epi32(s_thr), vs8);
                if (!mask) return;
                alignas(32) int32_t s8[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
                while (mask) {
                    const int idx = std::countr_zero(static_cast<unsigned>(mask));
                    mask &= mask - 1;
                    const int32_t sv = s8[idx];
                    if (sv < s_thr && lp.insert(b_ids[idx], sv)) update_s_thr();
                }
            }
#else
            alignas(16) int32_t s4[4];
            for (int base = 0; base < 8; base += 4) {
                ec.eval4_i32(b_ptrs[base], b_ptrs[base + 1], b_ptrs[base + 2], b_ptrs[base + 3], s4);
                scored += 4;
                for (int j = 0; j < 4; ++j) {
                    const int32_t sv = s4[j];
                    if (!has_ext && lp.size_ < lp.capacity_) {
                        lp.insert(b_ids[base + j], sv);
                        if (lp.size_ == lp.capacity_) update_s_thr();
                    } else {
                        if (s_thr == std::numeric_limits<int32_t>::max()) update_s_thr();
                        if (sv < s_thr && lp.insert(b_ids[base + j], sv)) update_s_thr();
                    }
                }
            }
#endif
        };

        if (has_ext) update_s_thr();
        for (; ni < u_cnt; ++ni) {
            const uint32_t u = u_ids[ni];
            if (!check_mark_only(u)) continue;
            const uint8_t* p = u_blk + ni * st;
            for (size_t off = 0; off < pf_bytes; off += 64) __builtin_prefetch(p + off, 0, 1);
            b_ids[b_cnt] = u;
            b_ptrs[b_cnt] = p;
            if (++b_cnt == 8) {
                flush8();
                b_cnt = 0;
            }
        }
        int base = 0;
        if (b_cnt >= 4) {
            alignas(16) int32_t s4[4];
            ec.eval4_i32(b_ptrs[0], b_ptrs[1], b_ptrs[2], b_ptrs[3], s4);
            scored += 4;
            for (int j = 0; j < 4; ++j) {
                const int32_t sv = s4[j];
                if (!has_ext && lp.size_ < lp.capacity_) {
                    lp.insert(b_ids[j], sv);
                    if (lp.size_ == lp.capacity_) update_s_thr();
                } else {
                    if (s_thr == std::numeric_limits<int32_t>::max()) update_s_thr();
                    if (sv < s_thr && lp.insert(b_ids[j], sv)) update_s_thr();
                }
            }
            base = 4;
        }
        for (int j = base; j < b_cnt; ++j) {
            const int32_t sv = ec.eval1_i32(b_ptrs[j]);
            ++scored;
            if (!has_ext && lp.size_ < lp.capacity_) {
                lp.insert(b_ids[j], sv);
                if (lp.size_ == lp.capacity_) update_s_thr();
            } else {
                if (s_thr == std::numeric_limits<int32_t>::max()) update_s_thr();
                if (sv < s_thr && lp.insert(b_ids[j], sv)) update_s_thr();
            }
        }
        return scored;
    }

    if (ec.sp.d_hi == 0) {
        // Compact2b narrow-stride (<=128B): true Score-Before-Visited (SBV) with 8-wide SIMD kernel.
#if defined(__AVX512BW__) || defined(__AVX2__)
        if (!has_ext) {
            while (ni + 8 <= u_cnt && lp.size_ < lp.capacity_) {
                const uint8_t* p = u_blk + ni * st;
                if (ni + 16 < u_cnt) af_pf_l1(p + 8 * st);
                const __m256i vs8 = ec.eval8_contig_i32_vec(p);
                alignas(32) int32_t s8[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
                for (int j = 0; j < 8; ++j) {
                    const uint32_t u = u_ids[ni + static_cast<size_t>(j)];
                    if (check_mark_only(u)) lp.insert(u, s8[j]);
                }
                scored += 8;
                ni += 8;
            }
        }
#endif
        if (!has_ext) {
            while (ni < u_cnt && lp.size_ < lp.capacity_) {
                const uint32_t u = u_ids[ni];
                if (check_mark_only(u)) {
                    lp.insert(u, ec.eval1_i32(u_blk + ni * st));
                    ++scored;
                }
                ++ni;
            }
        }
        if (ni >= u_cnt) return scored;

        update_s_thr();
#if defined(__AVX512BW__) || defined(__AVX2__)
        for (; ni + 8 <= u_cnt; ni += 8) {
            const uint8_t* p = u_blk + ni * st;
            if (ni + 16 < u_cnt) af_pf_l1(p + 8 * st);
            const __m256i vs8 = ec.eval8_contig_i32_vec(p);
            scored += 8;
            int mask = af_cmpgt_i32_mask8(_mm256_set1_epi32(s_thr), vs8);
            if (!mask) continue;
            alignas(32) int32_t s8[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
            while (mask) {
                const int idx = std::countr_zero(static_cast<unsigned>(mask));
                mask &= mask - 1;
                const int32_t sv = s8[idx];
                const uint32_t u = u_ids[ni + static_cast<size_t>(idx)];
                if (sv < s_thr && check_mark_only(u) && lp.insert(u, sv)) update_s_thr();
            }
        }
        if (ni + 4 <= u_cnt) {
            const uint8_t* p = u_blk + ni * st;
            alignas(16) int32_t s4[4];
            ec.eval4_i32(p, p + st, p + 2 * st, p + 3 * st, s4);
            scored += 4;
            const __m128i vs4 = _mm_load_si128(reinterpret_cast<const __m128i*>(s4));
            int m4 = af_cmpgt_i32_mask4(_mm_set1_epi32(s_thr), vs4);
            while (m4) {
                const int idx = std::countr_zero(static_cast<unsigned>(m4));
                m4 &= m4 - 1;
                const int32_t sv = s4[idx];
                const uint32_t u = u_ids[ni + static_cast<size_t>(idx)];
                if (sv < s_thr && check_mark_only(u) && lp.insert(u, sv)) update_s_thr();
            }
            ni += 4;
        }
#endif
        for (; ni < u_cnt; ++ni) {
            const int32_t sv = ec.eval1_i32(u_blk + ni * st);
            ++scored;
            const uint32_t u = u_ids[ni];
            if (sv < s_thr && check_mark_only(u) && lp.insert(u, sv)) update_s_thr();
        }
        return scored;
    }

    // Mixed42b / Uniform4b wide-stride (>128B): Visited-Before-Score (VBS) with 4-wide batches.
    if (st > 128) {
        alignas(16) int32_t s4[4];
        uint32_t b_ids[4];
        const uint8_t* b_ptrs[4];
        int b_cnt = 0;
        const size_t pf_bytes = std::min<size_t>(st, 512);
        if (has_ext) update_s_thr();
        for (; ni < u_cnt; ++ni) {
            const uint32_t u = u_ids[ni];
            if (!check_mark_only(u)) continue;
            const uint8_t* p = u_blk + ni * st;
            for (size_t off = 0; off < pf_bytes; off += 64) __builtin_prefetch(p + off, 0, 1);
            b_ids[b_cnt] = u;
            b_ptrs[b_cnt] = p;
            if (++b_cnt == 4) {
                ec.eval4_i32(b_ptrs[0], b_ptrs[1], b_ptrs[2], b_ptrs[3], s4);
                scored += 4;
                for (int j = 0; j < 4; ++j) {
                    const int32_t sv = s4[j];
                    if (!has_ext && lp.size_ < lp.capacity_) {
                        lp.insert(b_ids[j], sv);
                        if (lp.size_ == lp.capacity_) update_s_thr();
                    } else {
                        if (s_thr == std::numeric_limits<int32_t>::max()) update_s_thr();
                        if (sv < s_thr && lp.insert(b_ids[j], sv)) update_s_thr();
                    }
                }
                b_cnt = 0;
            }
        }
        for (int j = 0; j < b_cnt; ++j) {
            const int32_t sv = ec.eval1_i32(b_ptrs[j]);
            ++scored;
            if (!has_ext && lp.size_ < lp.capacity_) {
                lp.insert(b_ids[j], sv);
                if (lp.size_ == lp.capacity_) update_s_thr();
            } else {
                if (s_thr == std::numeric_limits<int32_t>::max()) update_s_thr();
                if (sv < s_thr && lp.insert(b_ids[j], sv)) update_s_thr();
            }
        }
        return scored;
    }

    // Mixed42b / Uniform4b narrow-stride (<=128B): fill phase, then 4-wide SBV steady state.
    alignas(16) int32_t s4[4];
    if (!has_ext) {
        uint32_t b_ids[4];
        const uint8_t* b_ptrs[4];
        int b_cnt = 0;
        while (ni < u_cnt && lp.size_ < lp.capacity_) {
            if (ni + 8 < u_cnt) af_pf_l1(u_blk + (ni + 8) * st);
            const uint32_t u = u_ids[ni];
            const uint8_t* p = u_blk + ni * st;
            ++ni;
            if (!check_mark_only(u)) continue;
            b_ids[b_cnt] = u;
            b_ptrs[b_cnt] = p;
            if (++b_cnt == 4) {
                ec.eval4_i32(b_ptrs[0], b_ptrs[1], b_ptrs[2], b_ptrs[3], s4);
                lp.insert(b_ids[0], s4[0]);
                lp.insert(b_ids[1], s4[1]);
                lp.insert(b_ids[2], s4[2]);
                lp.insert(b_ids[3], s4[3]);
                scored += 4;
                b_cnt = 0;
            }
        }
        for (int j = 0; j < b_cnt; ++j) {
            lp.insert(b_ids[j], ec.eval1_i32(b_ptrs[j]));
            ++scored;
        }
    }
    if (ni >= u_cnt) return scored;

    update_s_thr();
    for (; ni + 4 <= u_cnt; ni += 4) {
        const uint8_t* p = u_blk + ni * st;
        if (ni + 12 < u_cnt) af_pf_l1(p + 8 * st);
        ec.eval4_i32(p, p + st, p + 2 * st, p + 3 * st, s4);
        scored += 4;
        for (int j = 0; j < 4; ++j) {
            const int32_t sv = s4[j];
            if (sv < s_thr) {
                const uint32_t u = u_ids[ni + static_cast<size_t>(j)];
                if (check_mark_only(u) && lp.insert(u, sv)) update_s_thr();
            }
        }
    }
    for (; ni < u_cnt; ++ni) {
        const int32_t sv = ec.eval1_i32(u_blk + ni * st);
        ++scored;
        const uint32_t u = u_ids[ni];
        if (sv < s_thr && check_mark_only(u) && lp.insert(u, sv)) update_s_thr();
    }
    return scored;
}

__attribute__((always_inline)) inline const float* prepare_query_norm_pad(const float* query, int qdim, int D,
                                                                          size_t qpad_dim, bool is_angular,
                                                                          SearchContext& ctx) {
    if (ctx.q_padded.size() != qpad_dim) ctx.q_padded.resize(qpad_dim);
    normalize_and_pad_query(query, qdim, D, qpad_dim, is_angular, ctx.q_padded.data());
    return ctx.q_padded.data();
}

__attribute__((always_inline)) inline void reset_visited_for_query(SearchContext& ctx, bool use_ht, size_t ht_cap,
                                                                   size_t vis_words, size_t max_n = SIZE_MAX) {
    if (use_ht) {
        ctx.vis_ht.reset(ht_cap, max_n);
        return;
    }
    clear_dirty_vis_bitset(vis_words, ctx.vis, ctx.vis_dirty);
}

__attribute__((always_inline)) inline bool check_no_improve(const BeamPool& lp, int k_out, int no_improve_limit,
                                                            float& d_k_prev, int& no_improve_cnt) {
    if (k_out > 0 && lp.size_ >= k_out) {
        const float d_k_cur = lp.dists_[k_out - 1];
        if (d_k_cur < d_k_prev - 1e-8f) {
            d_k_prev = d_k_cur;
            no_improve_cnt = 0;
        } else if (++no_improve_cnt >= no_improve_limit) {
            return true;
        }
    }
    return false;
}

__attribute__((always_inline)) inline bool check_no_improve_i32(const IntBeamPool& lp, int k_out, int no_improve_limit,
                                                                int32_t& d_k_prev, int& no_improve_cnt) {
    if (k_out > 0 && lp.size_ >= k_out) {
        const int32_t d_k_cur = lp.dists_[k_out - 1];
        if (d_k_cur < d_k_prev) {
            d_k_prev = d_k_cur;
            no_improve_cnt = 0;
        } else if (++no_improve_cnt >= no_improve_limit) {
            return true;
        }
    }
    return false;
}

inline void transform_bapq_saq(const float* x_rot, int D, int M_PQ, int D_sub, const std::vector<int>& bapq_perm,
                               const std::vector<float>& saq_rots, std::vector<float>& tmp_bapq,
                               std::vector<float>& out_saq, const float*& q_out) {
    q_out = x_rot;
    if (!bapq_perm.empty()) {
        tmp_bapq.resize(static_cast<size_t>(D));
        for (int d = 0; d < D; ++d) tmp_bapq[d] = x_rot[bapq_perm[d]];
        q_out = tmp_bapq.data();
    }
    if (!saq_rots.empty()) {
        out_saq.resize(static_cast<size_t>(D));
        for (int s = 0; s < M_PQ; ++s) {
            const float* R_T = saq_rots.data() + static_cast<size_t>(s) * D_sub * D_sub;
            const float* in = q_out + s * D_sub;
            float* out = out_saq.data() + s * D_sub;
            for (int j = 0; j < D_sub; ++j) {
                float acc = 0.f;
                for (int k = 0; k < D_sub; ++k) acc += R_T[j * D_sub + k] * in[k];
                out[j] = acc;
            }
        }
        q_out = out_saq.data();
    }
}

inline __attribute__((always_inline)) void emit_sorted_topk(std::vector<SearchResult>& final_results, int k_out,
                                                            bool take_sqrt, const std::vector<uint32_t>& id_to_external,
                                                            uint32_t* flat_ids, float* flat_dists) {
    const size_t fn = final_results.size();
    const bool has_ext = !id_to_external.empty();
    const size_t ext_n = id_to_external.size();
    if (has_ext) {
        for (size_t i = 0; i < fn; ++i) {
            const uint32_t rid = final_results[i].id;
            if (rid < ext_n) __builtin_prefetch(id_to_external.data() + rid, 0, 1);
        }
    }
    if (flat_ids) {
        const size_t got = std::min(fn, static_cast<size_t>(k_out));
        for (size_t i = 0; i < got; ++i) {
            const uint32_t rid = final_results[i].id;
            flat_ids[i] = (has_ext && rid < ext_n) ? id_to_external[rid] : rid;
            if (flat_dists) flat_dists[i] = final_results[i].distance;
        }
        if (flat_dists && take_sqrt) {
            size_t i = 0;
#if defined(__AVX512F__)
            const __m512 vzero16 = _mm512_setzero_ps();
            for (; i + 16 <= got; i += 16) {
                const __m512 v = _mm512_max_ps(_mm512_loadu_ps(flat_dists + i), vzero16);
                _mm512_storeu_ps(flat_dists + i, _mm512_sqrt_ps(v));
            }
#endif
#if defined(__AVX2__)
            const __m256 vzero8 = _mm256_setzero_ps();
            for (; i + 8 <= got; i += 8) {
                const __m256 v = _mm256_max_ps(_mm256_loadu_ps(flat_dists + i), vzero8);
                _mm256_storeu_ps(flat_dists + i, _mm256_sqrt_ps(v));
            }
#endif
            for (; i < got; ++i) {
                flat_dists[i] = std::sqrt(std::max(0.f, flat_dists[i]));
            }
        }
        for (size_t i = got; i < static_cast<size_t>(k_out); ++i) {
            flat_ids[i] = UINT32_MAX;
            if (flat_dists) flat_dists[i] = std::numeric_limits<float>::max();
        }
        return;
    }
    if (take_sqrt) {
        for (size_t i = 0; i < fn; ++i) final_results[i].distance = std::sqrt(std::max(0.f, final_results[i].distance));
    }
    if (has_ext) {
        for (auto& r : final_results)
            if (r.id < ext_n) r.id = id_to_external[r.id];
    }
}

inline __attribute__((always_inline)) void finalize_topk_results(std::vector<SearchResult>& final_results, int k_out,
                                                                 bool take_sqrt,
                                                                 const std::vector<uint32_t>& id_to_external,
                                                                 uint32_t* flat_ids, float* flat_dists,
                                                                 bool unique_guaranteed = false) {
    if (k_out <= 0) {
        final_results.clear();
        return;
    }
    size_t out_n = std::min(static_cast<size_t>(k_out), final_results.size());
    auto dist_cmp = [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; };
    std::partial_sort(final_results.begin(), final_results.begin() + out_n, final_results.end(), dist_cmp);
    bool need_dedup = !unique_guaranteed && (out_n > 64);
    if (!unique_guaranteed) {
        for (size_t i = 0; !need_dedup && i < out_n; ++i) {
            for (size_t j = i + 1; j < out_n; ++j) {
                if (final_results[i].id == final_results[j].id) {
                    need_dedup = true;
                    break;
                }
            }
        }
    }
    if (need_dedup) [[unlikely]] {
        std::sort(final_results.begin(), final_results.end(), [](const SearchResult& a, const SearchResult& b) {
            return a.id < b.id || (a.id == b.id && a.distance < b.distance);
        });
        size_t w = 0;
        for (size_t i = 0; i < final_results.size(); ++i) {
            if (w == 0 || final_results[i].id != final_results[w - 1].id) final_results[w++] = final_results[i];
        }
        final_results.resize(w);
        out_n = std::min(static_cast<size_t>(k_out), final_results.size());
        std::partial_sort(final_results.begin(), final_results.begin() + out_n, final_results.end(), dist_cmp);
    }
    final_results.resize(out_n);
    emit_sorted_topk(final_results, k_out, take_sqrt, id_to_external, flat_ids, flat_dists);
}

template <int STRIDE>
inline __attribute__((always_inline)) void sq4u_score_n_ctx_i32(const Sq4uEvalCtx<STRIDE>& ec,
                                                                const uint8_t* __restrict base,
                                                                const uint32_t* __restrict ids, int n,
                                                                int32_t* __restrict out) {
    int k = 0;
#if defined(__AVX512BW__) || defined(__AVX2__)
    for (; k + 8 <= n; k += 8) {
        alignas(64) const uint8_t* p8[8] = {base + static_cast<size_t>(ids[k]) * static_cast<size_t>(STRIDE),
                                            base + static_cast<size_t>(ids[k + 1]) * static_cast<size_t>(STRIDE),
                                            base + static_cast<size_t>(ids[k + 2]) * static_cast<size_t>(STRIDE),
                                            base + static_cast<size_t>(ids[k + 3]) * static_cast<size_t>(STRIDE),
                                            base + static_cast<size_t>(ids[k + 4]) * static_cast<size_t>(STRIDE),
                                            base + static_cast<size_t>(ids[k + 5]) * static_cast<size_t>(STRIDE),
                                            base + static_cast<size_t>(ids[k + 6]) * static_cast<size_t>(STRIDE),
                                            base + static_cast<size_t>(ids[k + 7]) * static_cast<size_t>(STRIDE)};
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + k), ec.eval8_ptrs_i32(p8, 0));
    }
    for (; k + 4 <= n; k += 4) {
        alignas(32) const uint8_t* p4[4] = {base + static_cast<size_t>(ids[k]) * static_cast<size_t>(STRIDE),
                                            base + static_cast<size_t>(ids[k + 1]) * static_cast<size_t>(STRIDE),
                                            base + static_cast<size_t>(ids[k + 2]) * static_cast<size_t>(STRIDE),
                                            base + static_cast<size_t>(ids[k + 3]) * static_cast<size_t>(STRIDE)};
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + k), ec.eval4_ptrs_i32(p4, 0));
    }
#endif
    for (; k < n; ++k) {
        const uint8_t* vp = base + static_cast<size_t>(ids[k]) * static_cast<size_t>(STRIDE);
        out[k] = sq4u::S_kernel(vp, ec.uq, STRIDE);
    }
}

template <int STRIDE, int PF_AHEAD = 0, bool INT_SCORE = false, class PoolT = BeamPool, bool HAS_EXT_THR = false>
inline __attribute__((always_inline)) void sq4u_score_unvis_lp(
    const Sq4uEvalCtx<STRIDE>& ec, const uint32_t* u_ids, const uint8_t* const* u_ptrs, int u_cnt, PoolT& lp,
    int32_t ext_s_thr = std::numeric_limits<int32_t>::max()) {
    constexpr bool kIsIntPool = std::is_same_v<PoolT, IntBeamPool>;
    if (u_cnt <= 0) return;
    constexpr int kRecCl = (STRIDE + 63) / 64;
    auto pf_ahead_8 = [&](int ui_base) __attribute__((always_inline)) {
        if constexpr (PF_AHEAD > 0) {
            const int pf_start = ui_base + PF_AHEAD;
            const int pf_end = std::min(u_cnt, pf_start + 8);
            for (int pi = pf_start; pi < pf_end; ++pi) {
                const uint8_t* vp = u_ptrs[pi];
                if constexpr (kRecCl > 4) {
                    for (int c = 0; c < 4; ++c) af_pf_l1(vp + 64 * c);
                    for (int c = 4; c < kRecCl; ++c) __builtin_prefetch(vp + 64 * c, 0, 2);
                } else {
                    for (int c = 0; c < kRecCl; ++c) af_pf_l1(vp + 64 * c);
                }
            }
        }
    };
    (void)pf_ahead_8;
    const bool bypass_fill = HAS_EXT_THR && kIsIntPool && (ext_s_thr < std::numeric_limits<int32_t>::max());
    (void)bypass_fill;
    int ui = 0;
#if defined(__AVX512BW__) || defined(__AVX2__)
    if (!bypass_fill) {
        while (ui + 8 <= u_cnt && lp.size_ < lp.capacity_) {
            pf_ahead_8(ui);
            const __m256i vs8 = ec.eval8_ptrs_i32(u_ptrs, ui);
            if constexpr (kIsIntPool) {
                insert8_filtered_ilp_vec(lp, u_ids + ui, vs8);
            } else {
                insert8_filtered_lp_vec(lp, u_ids + ui, INT_SCORE ? _mm256_cvtepi32_ps(vs8) : ec.i32_to_dist8(vs8));
            }
            ui += 8;
        }
    }
    if (lp.size_ == lp.capacity_ || bypass_fill) {
        int32_t s_thr;
        if constexpr (HAS_EXT_THR && kIsIntPool) {
            s_thr = (lp.size_ == lp.capacity_) ? std::min(lp.dists_[lp.size_ - 1], ext_s_thr) : ext_s_thr;
        } else {
            s_thr = kIsIntPool ? lp.dists_[lp.size_ - 1]
                               : (INT_SCORE ? static_cast<int32_t>(lp.dists_[lp.size_ - 1])
                                            : sq4u_s_thresh(lp.dists_[lp.size_ - 1], ec.qq2, ec.inv_4h2));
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
                if constexpr (kIsIntPool) {
                    const int32_t sv = s8[idx];
                    if (sv < s_thr && lp.insert(u_ids[ui + idx], sv)) {
                        if constexpr (HAS_EXT_THR) {
                            s_thr =
                                (lp.size_ == lp.capacity_) ? std::min(lp.dists_[lp.size_ - 1], ext_s_thr) : ext_s_thr;
                        } else {
                            s_thr = lp.dists_[lp.size_ - 1];
                        }
                    }
                } else if constexpr (INT_SCORE) {
                    const int32_t sv = s8[idx];
                    if (sv < s_thr && lp.insert(u_ids[ui + idx], static_cast<float>(sv))) {
                        s_thr = static_cast<int32_t>(lp.dists_[lp.size_ - 1]);
                    }
                } else {
                    const float d = ec.i32_to_dist1(s8[idx]);
                    if (d < lp.dists_[lp.size_ - 1] && lp.insert(u_ids[ui + idx], d)) {
                        s_thr = sq4u_s_thresh(lp.dists_[lp.size_ - 1], ec.qq2, ec.inv_4h2);
                    }
                }
            }
        }
        if constexpr (HAS_EXT_THR && kIsIntPool) {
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
                            s_thr =
                                (lp.size_ == lp.capacity_) ? std::min(lp.dists_[lp.size_ - 1], ext_s_thr) : ext_s_thr;
                        }
                    }
                }
                ui += 4;
            }
            for (; ui < u_cnt; ++ui) {
                const int32_t sv = sq4u::S_kernel(u_ptrs[ui], ec.uq, STRIDE);
                if (sv < s_thr && lp.insert(u_ids[ui], sv)) {
                    s_thr = (lp.size_ == lp.capacity_) ? std::min(lp.dists_[lp.size_ - 1], ext_s_thr) : ext_s_thr;
                }
            }
            return;
        }
    }
#endif
#if defined(__AVX512BW__) || defined(__AVX2__)
    if (ui + 4 <= u_cnt) {
        const __m128i vs4 = ec.eval4_ptrs_i32(u_ptrs, ui);
        if constexpr (kIsIntPool) {
            insert4_filtered_ilp_vec(lp, u_ids + ui, vs4);
        } else {
            insert4_filtered_lp_vec(lp, u_ids + ui, INT_SCORE ? _mm_cvtepi32_ps(vs4) : ec.i32_to_dist4(vs4));
        }
        ui += 4;
    }
#endif
    for (; ui < u_cnt; ++ui) {
        const int32_t sv = sq4u::S_kernel(u_ptrs[ui], ec.uq, STRIDE);
        if constexpr (kIsIntPool) {
            if constexpr (HAS_EXT_THR) {
                if (sv < ext_s_thr) lp.insert(u_ids[ui], sv);
            } else {
                lp.insert(u_ids[ui], sv);
            }
        } else {
            lp.insert(u_ids[ui], INT_SCORE ? static_cast<float>(sv) : sq4u::dist_from_S(sv, ec.qq2, ec.step));
        }
    }
}

template <int STRIDE>
__attribute__((noinline)) static HnswUpper::DescendResultI32 sq4u_descend_dense_i32(const HnswUpper& hnsw_upper,
                                                                                    const uint8_t* up_base,
                                                                                    const Sq4uEvalCtx<STRIDE>& ec) {
    constexpr int sq4u_cl = ((STRIDE + 63) / 64) > 4 ? 4 : ((STRIDE + 63) / 64);
    auto pf_sq4u = [&](uint32_t uid) {
        const uint8_t* p = up_base + static_cast<size_t>(uid) * STRIDE;
        for (int cl = 0; cl < sq4u_cl; ++cl) __builtin_prefetch(p + 64 * cl, 0, 1);
    };
    auto sq4u_s1 = [&](uint32_t uid) -> int32_t {
        return sq4u::S_kernel(up_base + static_cast<size_t>(uid) * STRIDE, ec.uq, STRIDE);
    };
    auto sq4u_sN = [&](const uint32_t* uids, int cnt, int32_t* out)
                       __attribute__((always_inline)) { sq4u_score_n_ctx_i32<STRIDE>(ec, up_base, uids, cnt, out); };
    return hnsw_upper.descendDenseBatchI32<false>(sq4u_s1, sq4u_sN, pf_sq4u);
}

template <int STRIDE, bool STREAM_PF = true, bool INT_SCORE = false, class PoolT = BeamPool, bool HAS_EXT_THR = false>
inline __attribute__((always_inline)) uint64_t sq4u_score_coloc_sbv_lp(
    const Sq4uEvalCtx<STRIDE>& ec, const uint32_t* u_ids, const uint8_t* u_blk, size_t u_cnt, size_t N, PoolT& lp,
    bool use_ht, VisitedHashTable& vis_ht, std::vector<uint64_t, AlignedAlloc<uint64_t, 64>>& vis,
    std::vector<uint64_t>& vis_dirty, int32_t ext_s_thr = std::numeric_limits<int32_t>::max()) {
    constexpr bool kIsIntPool = std::is_same_v<PoolT, IntBeamPool>;
    size_t ni = 0;
    uint64_t scored = 0;
    const bool ht_epoch = vis_ht.epoch_mode_;
    auto check_mark_only = [&](uint32_t u) __attribute__((always_inline)) -> bool {
        if (u >= N) [[unlikely]]
            return false;
        if (use_ht) {
            if (ht_epoch ? vis_ht.check_and_mark_epoch(u) : vis_ht.check_and_mark_large(u)) return false;
        } else {
            const uint64_t w = u >> 6;
            const uint64_t bit = 1ULL << (u & 63);
            if (vis[w] & bit) return false;
            vis[w] |= bit;
            vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
        }
        return true;
    };
    auto check_mark_insert = [&](uint32_t u, auto dist) __attribute__((always_inline)) -> bool {
        if (!check_mark_only(u)) return false;
        return lp.insert(u, dist);
    };

    const bool bypass_fill = HAS_EXT_THR && kIsIntPool && (ext_s_thr < std::numeric_limits<int32_t>::max());
#if defined(__AVX512BW__) || defined(__AVX2__)
    if (!bypass_fill) {
        while (ni + 8 <= u_cnt && lp.size_ < lp.capacity_) {
            const uint8_t* p = u_blk + ni * static_cast<size_t>(STRIDE);
            if constexpr (STREAM_PF) {
                if constexpr (STRIDE > 128) {
                    if (ni + 10 < u_cnt) {
                        const uint8_t* pf_p = p + static_cast<size_t>(2) * STRIDE;
                        constexpr size_t pf_bytes =
                            (static_cast<size_t>(2) * STRIDE < 1024) ? (static_cast<size_t>(2) * STRIDE) : 1024;
                        for (size_t off = 0; off < pf_bytes; off += 64) __builtin_prefetch(pf_p + off, 0, 1);
                    }
                } else if (ni + 16 < u_cnt) {
                    const uint8_t* pf_p = p + static_cast<size_t>(8) * STRIDE;
                    constexpr size_t pf_bytes =
                        (static_cast<size_t>(8) * STRIDE < 512) ? (static_cast<size_t>(8) * STRIDE) : 512;
                    for (size_t off = 0; off < pf_bytes; off += 64) __builtin_prefetch(pf_p + off, 0, 1);
                }
            }
            const __m256i vs8 = ec.eval8_contig_i32(p);
            if constexpr (kIsIntPool) {
                alignas(32) int32_t s8[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
                for (int j = 0; j < 8; ++j) {
                    const uint32_t u = u_ids[ni + static_cast<size_t>(j)];
                    if (check_mark_only(u)) lp.insert(u, s8[j]);
                }
            } else {
                const __m256 vd8 = INT_SCORE ? _mm256_cvtepi32_ps(vs8) : ec.i32_to_dist8(vs8);
                alignas(32) float d8[8];
                _mm256_store_ps(d8, vd8);
                for (int j = 0; j < 8; ++j) {
                    const uint32_t u = u_ids[ni + static_cast<size_t>(j)];
                    if (check_mark_only(u)) lp.insert(u, d8[j]);
                }
            }
            scored += 8;
            ni += 8;
        }
    }
#endif
    if (!bypass_fill) {
        while (ni < u_cnt && lp.size_ < lp.capacity_) {
            const uint32_t u = u_ids[ni];
            if (check_mark_only(u)) {
                const uint8_t* vp = u_blk + ni * static_cast<size_t>(STRIDE);
                const int32_t sv = sq4u::S_kernel(vp, ec.uq, STRIDE);
                if constexpr (kIsIntPool) {
                    lp.insert(u, sv);
                } else {
                    lp.insert(u, INT_SCORE ? static_cast<float>(sv) : sq4u::dist_from_S(sv, ec.qq2, ec.step));
                }
                ++scored;
            }
            ++ni;
        }
    }
    if (ni >= u_cnt) return scored;

    int32_t s_thr;
    if constexpr (HAS_EXT_THR && kIsIntPool) {
        s_thr = (lp.size_ == lp.capacity_) ? std::min(lp.dists_[lp.size_ - 1], ext_s_thr) : ext_s_thr;
    } else {
        s_thr = kIsIntPool ? lp.dists_[lp.size_ - 1]
                           : (INT_SCORE ? static_cast<int32_t>(lp.dists_[lp.size_ - 1])
                                        : sq4u_s_thresh(lp.dists_[lp.size_ - 1], ec.qq2, ec.inv_4h2));
    }
    auto update_int_thr = [&]() __attribute__((always_inline)) {
        if constexpr (HAS_EXT_THR) {
            s_thr = (lp.size_ == lp.capacity_) ? std::min(lp.dists_[lp.size_ - 1], ext_s_thr) : ext_s_thr;
        } else {
            s_thr = lp.dists_[lp.size_ - 1];
        }
    };
#if defined(__AVX512BW__)
    if constexpr (STRIDE <= 32 || (!STREAM_PF && STRIDE <= 64)) {
        for (; ni + 16 <= u_cnt; ni += 16) {
            const uint8_t* p = u_blk + ni * static_cast<size_t>(STRIDE);
            if constexpr (STREAM_PF) {
                if (ni + 32 < u_cnt) {
                    const uint8_t* pf_p = p + static_cast<size_t>(16) * STRIDE;
                    constexpr size_t pf_bytes =
                        (static_cast<size_t>(16) * STRIDE < 512) ? (static_cast<size_t>(16) * STRIDE) : 512;
                    for (size_t off = 0; off < pf_bytes; off += 64) __builtin_prefetch(pf_p + off, 0, 1);
                }
            }
            const __m512i vs16 = ec.eval16_contig_i32(p);
            scored += 16;
            uint32_t mask = static_cast<uint32_t>(_mm512_cmpgt_epi32_mask(_mm512_set1_epi32(s_thr), vs16));
            if (!mask) continue;
            alignas(64) int32_t s16[16];
            _mm512_store_si512(s16, vs16);
            while (mask) {
                const int idx = std::countr_zero(static_cast<unsigned>(mask));
                mask &= mask - 1;
                if constexpr (kIsIntPool) {
                    const int32_t sv = s16[idx];
                    if (sv < s_thr && check_mark_insert(u_ids[ni + static_cast<size_t>(idx)], sv)) {
                        update_int_thr();
                    }
                } else if constexpr (INT_SCORE) {
                    const int32_t sv = s16[idx];
                    if (sv < s_thr && check_mark_insert(u_ids[ni + static_cast<size_t>(idx)], static_cast<float>(sv))) {
                        s_thr = static_cast<int32_t>(lp.dists_[lp.size_ - 1]);
                    }
                } else {
                    const float dist_u = ec.i32_to_dist1(s16[idx]);
                    if (dist_u >= lp.dists_[lp.size_ - 1]) continue;
                    if (check_mark_insert(u_ids[ni + static_cast<size_t>(idx)], dist_u)) {
                        s_thr = sq4u_s_thresh(lp.dists_[lp.size_ - 1], ec.qq2, ec.inv_4h2);
                    }
                }
            }
        }
    }
#endif
#if defined(__AVX512BW__) || defined(__AVX2__)
    for (; ni + 8 <= u_cnt; ni += 8) {
        const uint8_t* p = u_blk + ni * static_cast<size_t>(STRIDE);
        if constexpr (STREAM_PF) {
            if constexpr (STRIDE > 128) {
                if (ni + 10 < u_cnt) {
                    const uint8_t* pf_p = p + static_cast<size_t>(2) * STRIDE;
                    constexpr size_t pf_bytes =
                        (static_cast<size_t>(2) * STRIDE < 1024) ? (static_cast<size_t>(2) * STRIDE) : 1024;
                    for (size_t off = 0; off < pf_bytes; off += 64) __builtin_prefetch(pf_p + off, 0, 1);
                }
            } else if (ni + 16 < u_cnt) {
                const uint8_t* pf_p = p + static_cast<size_t>(8) * STRIDE;
                constexpr size_t pf_bytes =
                    (static_cast<size_t>(8) * STRIDE < 512) ? (static_cast<size_t>(8) * STRIDE) : 512;
                for (size_t off = 0; off < pf_bytes; off += 64) __builtin_prefetch(pf_p + off, 0, 1);
            }
        }
        const __m256i vs8 = ec.eval8_contig_i32(p);
        scored += 8;
        int mask = af_cmpgt_i32_mask8(_mm256_set1_epi32(s_thr), vs8);
        if (!mask) continue;
        alignas(32) int32_t s8[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
        while (mask) {
            const int idx = std::countr_zero(static_cast<unsigned>(mask));
            mask &= mask - 1;
            if constexpr (kIsIntPool) {
                const int32_t sv = s8[idx];
                if (sv < s_thr && check_mark_insert(u_ids[ni + static_cast<size_t>(idx)], sv)) {
                    update_int_thr();
                }
            } else if constexpr (INT_SCORE) {
                const int32_t sv = s8[idx];
                if (sv < s_thr && check_mark_insert(u_ids[ni + static_cast<size_t>(idx)], static_cast<float>(sv))) {
                    s_thr = static_cast<int32_t>(lp.dists_[lp.size_ - 1]);
                }
            } else {
                const float dist_u = ec.i32_to_dist1(s8[idx]);
                if (dist_u >= lp.dists_[lp.size_ - 1]) continue;
                if (check_mark_insert(u_ids[ni + static_cast<size_t>(idx)], dist_u)) {
                    s_thr = sq4u_s_thresh(lp.dists_[lp.size_ - 1], ec.qq2, ec.inv_4h2);
                }
            }
        }
    }
#endif
#if defined(__AVX512BW__) || defined(__AVX2__)
    if (ni + 4 <= u_cnt) {
        const __m128i s4 = ec.eval4_contig_i32(u_blk + ni * static_cast<size_t>(STRIDE));
        scored += 4;
        if constexpr (kIsIntPool) {
            const __m128i vw4 = _mm_set1_epi32(s_thr);
            int m4 = af_cmpgt_i32_mask4(vw4, s4);
            if (m4) {
                alignas(16) int32_t d4[4];
                _mm_store_si128(reinterpret_cast<__m128i*>(d4), s4);
                while (m4) {
                    const int idx = std::countr_zero(static_cast<unsigned>(m4));
                    m4 &= m4 - 1;
                    const int32_t sv = d4[idx];
                    if (sv < s_thr && check_mark_insert(u_ids[ni + static_cast<size_t>(idx)], sv)) {
                        update_int_thr();
                    }
                }
            }
        } else {
            const __m128 vd4 = INT_SCORE ? _mm_cvtepi32_ps(s4) : ec.i32_to_dist4(s4);
            const __m128 vw4 = _mm_set1_ps(lp.dists_[lp.size_ - 1]);
            int m4 = af_cmplt_mask4(vd4, vw4);
            if (m4) {
                alignas(16) float d4[4];
                _mm_store_ps(d4, vd4);
                while (m4) {
                    const int idx = std::countr_zero(static_cast<unsigned>(m4));
                    m4 &= m4 - 1;
                    const float dist_u = d4[idx];
                    if (dist_u >= lp.dists_[lp.size_ - 1]) continue;
                    check_mark_insert(u_ids[ni + static_cast<size_t>(idx)], dist_u);
                }
            }
        }
        ni += 4;
    }
#endif
    for (; ni < u_cnt; ++ni) {
        const uint8_t* vp = u_blk + ni * static_cast<size_t>(STRIDE);
        const int32_t sv = sq4u::S_kernel(vp, ec.uq, STRIDE);
        ++scored;
        if constexpr (kIsIntPool) {
            if (sv < s_thr && check_mark_insert(u_ids[ni], sv)) {
                update_int_thr();
            }
        } else {
            const float d = INT_SCORE ? static_cast<float>(sv) : sq4u::dist_from_S(sv, ec.qq2, ec.step);
            if (d < lp.dists_[lp.size_ - 1]) check_mark_insert(u_ids[ni], d);
        }
    }
    return scored;
}

template <int STRIDE, bool STREAM_PF = true>
__attribute__((noinline, cold)) static uint64_t sq4u_score_coloc_sbv_lp_float(
    const Sq4uEvalCtx<STRIDE>& ec, const uint32_t* u_ids, const uint8_t* u_blk, size_t u_cnt, size_t N, BeamPool& lp,
    bool use_ht, VisitedHashTable& vis_ht, std::vector<uint64_t, AlignedAlloc<uint64_t, 64>>& vis,
    std::vector<uint64_t>& vis_dirty) {
    return sq4u_score_coloc_sbv_lp<STRIDE, STREAM_PF, false>(ec, u_ids, u_blk, u_cnt, N, lp, use_ht, vis_ht, vis,
                                                             vis_dirty);
}

inline __attribute__((always_inline)) int32_t pdsq8_dot_1x(const uint8_t* p, const int8_t* q_pd_i8, int pd_dmain) {
    AF_ASSUME(pd_dmain > 0 && (pd_dmain & 63) == 0);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (pd_dmain == 64) {
        return _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                           _mm512_load_si512(reinterpret_cast<const void*>(p)),
                                                           _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8))));
    }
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

inline __attribute__((always_inline)) void pdsq8_dot_4x_ptrs(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2,
                                                             const uint8_t* p3, const int8_t* q_pd_i8, int pd_dmain,
                                                             int32_t out[4]) {
    AF_ASSUME(pd_dmain > 0 && (pd_dmain & 63) == 0);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    if (pd_dmain == 64) {
        const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8));
        a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0)), vq);
        a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1)), vq);
        a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2)), vq);
        a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3)), vq);
    } else {
        for (int off = 0; off < pd_dmain; off += 64) {
            const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off));
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), vq);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), vq);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), vq);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), vq);
        }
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
    for (int off = 0; off < pd_dmain; off += 64) {
        const __m256i vq0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off));
        const __m256i vq1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off + 32));
        auto step64 = [&](const uint8_t* ptr, __m256i& acc) __attribute__((always_inline)) {
            const __m256i m0 =
                _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + off)), vq0);
            const __m256i m1 =
                _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + off + 32)), vq1);
            acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_madd_epi16(m0, ones), _mm256_madd_epi16(m1, ones)));
        };
        step64(p0, a0);
        step64(p1, a1);
        step64(p2, a2);
        step64(p3, a3);
    }
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), hsum4_i32_avx2_vec(a0, a1, a2, a3));
#else
    out[0] = pdsq8_dot_1x(p0, q_pd_i8, pd_dmain);
    out[1] = pdsq8_dot_1x(p1, q_pd_i8, pd_dmain);
    out[2] = pdsq8_dot_1x(p2, q_pd_i8, pd_dmain);
    out[3] = pdsq8_dot_1x(p3, q_pd_i8, pd_dmain);
#endif
}

inline __attribute__((always_inline)) void pdsq8_dot_8x_ptrs(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2,
                                                             const uint8_t* p3, const uint8_t* p4, const uint8_t* p5,
                                                             const uint8_t* p6, const uint8_t* p7,
                                                             const int8_t* q_pd_i8, int pd_dmain, int32_t out[8]) {
    AF_ASSUME(pd_dmain > 0 && (pd_dmain & 63) == 0);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
    __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
    if (pd_dmain == 64) {
        const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8));
        a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0)), vq);
        a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1)), vq);
        a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2)), vq);
        a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3)), vq);
        a4 = _mm512_dpbusd_epi32(a4, _mm512_load_si512(reinterpret_cast<const void*>(p4)), vq);
        a5 = _mm512_dpbusd_epi32(a5, _mm512_load_si512(reinterpret_cast<const void*>(p5)), vq);
        a6 = _mm512_dpbusd_epi32(a6, _mm512_load_si512(reinterpret_cast<const void*>(p6)), vq);
        a7 = _mm512_dpbusd_epi32(a7, _mm512_load_si512(reinterpret_cast<const void*>(p7)), vq);
    } else {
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
    }
    const __m128i s_lo = hsum4_i32_avx512_vec(a0, a1, a2, a3);
    const __m128i s_hi = hsum4_i32_avx512_vec(a4, a5, a6, a7);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_set_m128i(s_hi, s_lo));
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
    const __m128i s_lo = hsum4_i32_avx512_vec(a0, a1, a2, a3);
    const __m128i s_hi = hsum4_i32_avx512_vec(a4, a5, a6, a7);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_set_m128i(s_hi, s_lo));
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
    const __m128i s_lo = hsum4_i32_avx2_vec(a0, a1, a2, a3);
    const __m128i s_hi = hsum4_i32_avx2_vec(a4, a5, a6, a7);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_set_m128i(s_hi, s_lo));
#else
    pdsq8_dot_4x_ptrs(p0, p1, p2, p3, q_pd_i8, pd_dmain, out);
    pdsq8_dot_4x_ptrs(p4, p5, p6, p7, q_pd_i8, pd_dmain, out + 4);
#endif
}

inline void pdsq8_eval_4x_ptrs(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3,
                               const int8_t* q_pd_i8, int pd_dmain, float pdsq8_bias, float pdsq8_scale, float out[4]) {
    alignas(16) int32_t s4_arr[4];
    pdsq8_dot_4x_ptrs(p0, p1, p2, p3, q_pd_i8, pd_dmain, s4_arr);
#if defined(__AVX512BW__) || defined(__AVX2__)
    const __m128i s4 = _mm_load_si128(reinterpret_cast<const __m128i*>(s4_arr));
    const __m128 vb = _mm_set1_ps(pdsq8_bias);
    const __m128 vs = _mm_set1_ps(pdsq8_scale);
    _mm_storeu_ps(out, _mm_sub_ps(vb, _mm_mul_ps(vs, _mm_cvtepi32_ps(s4))));
#else
    for (int j = 0; j < 4; ++j) out[j] = pdsq8_bias - pdsq8_scale * static_cast<float>(s4_arr[j]);
#endif
}

inline void pdsq8_eval_8x_ptrs(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3,
                               const uint8_t* p4, const uint8_t* p5, const uint8_t* p6, const uint8_t* p7,
                               const int8_t* q_pd_i8, int pd_dmain, float pdsq8_bias, float pdsq8_scale, float out[8]) {
    alignas(32) int32_t s8_arr[8];
    pdsq8_dot_8x_ptrs(p0, p1, p2, p3, p4, p5, p6, p7, q_pd_i8, pd_dmain, s8_arr);
#if defined(__AVX512BW__) || defined(__AVX2__)
    const __m256i vs8 = _mm256_load_si256(reinterpret_cast<const __m256i*>(s8_arr));
    const __m256 vb = _mm256_set1_ps(pdsq8_bias);
    const __m256 vs = _mm256_set1_ps(pdsq8_scale);
    _mm256_storeu_ps(out, _mm256_sub_ps(vb, _mm256_mul_ps(vs, _mm256_cvtepi32_ps(vs8))));
#else
    for (int j = 0; j < 8; ++j) out[j] = pdsq8_bias - pdsq8_scale * static_cast<float>(s8_arr[j]);
#endif
}

template <bool NEED_BIAS = true>
inline bool prepare_pdsq8_query(const float* __restrict q_ptr, int d_act, const float* __restrict pd_lo,
                                const float* __restrict pd_step, int pd_kmax, int8_t* __restrict q_pd_i8,
                                float& out_bias, float& out_scale) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (d_act == 64) {
        const __m512 vq0 = _mm512_loadu_ps(q_ptr);
        const __m512 vq1 = _mm512_loadu_ps(q_ptr + 16);
        const __m512 vq2 = _mm512_loadu_ps(q_ptr + 32);
        const __m512 vq3 = _mm512_loadu_ps(q_ptr + 48);
        __m512 vbias = _mm512_setzero_ps();
        if constexpr (NEED_BIAS) {
            vbias = _mm512_mul_ps(vq0, _mm512_loadu_ps(pd_lo));
            vbias = _mm512_fmadd_ps(vq1, _mm512_loadu_ps(pd_lo + 16), vbias);
            vbias = _mm512_fmadd_ps(vq2, _mm512_loadu_ps(pd_lo + 32), vbias);
            vbias = _mm512_fmadd_ps(vq3, _mm512_loadu_ps(pd_lo + 48), vbias);
        }
        const __m512 vw0 = _mm512_mul_ps(vq0, _mm512_loadu_ps(pd_step));
        const __m512 vw1 = _mm512_mul_ps(vq1, _mm512_loadu_ps(pd_step + 16));
        const __m512 vw2 = _mm512_mul_ps(vq2, _mm512_loadu_ps(pd_step + 32));
        const __m512 vw3 = _mm512_mul_ps(vq3, _mm512_loadu_ps(pd_step + 48));
        const __m512 vmax = _mm512_max_ps(_mm512_max_ps(_mm512_abs_ps(vw0), _mm512_abs_ps(vw1)),
                                          _mm512_max_ps(_mm512_abs_ps(vw2), _mm512_abs_ps(vw3)));
        const float q_max = _mm512_reduce_max_ps(vmax);
        if (!(q_max > 1e-20f)) return false;
        const float fkmax = static_cast<float>(pd_kmax);
        const float inv_qs = fkmax / q_max;
        const __m512 vinv = _mm512_set1_ps(inv_qs);
        const __m512i vlo = _mm512_set1_epi32(-pd_kmax);
        const __m512i vhi = _mm512_set1_epi32(pd_kmax);
        auto quant16 = [&](__m512 vw, int off) __attribute__((always_inline)) {
            const __m512i vi =
                _mm512_max_epi32(vlo, _mm512_min_epi32(vhi, _mm512_cvtps_epi32(_mm512_mul_ps(vw, vinv))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q_pd_i8 + off), _mm512_cvtepi32_epi8(vi));
        };
        quant16(vw0, 0);
        quant16(vw1, 16);
        quant16(vw2, 32);
        quant16(vw3, 48);
        if constexpr (NEED_BIAS) {
            const float q_bias = _mm512_reduce_add_ps(vbias);
            out_bias = 2.0f * (1.0f - q_bias);
        } else {
            out_bias = 0.0f;
        }
        out_scale = 2.0f * (q_max / fkmax);
        return true;
    }
    if (d_act == 128) {
        const __m512 vq0 = _mm512_loadu_ps(q_ptr);
        const __m512 vq1 = _mm512_loadu_ps(q_ptr + 16);
        const __m512 vq2 = _mm512_loadu_ps(q_ptr + 32);
        const __m512 vq3 = _mm512_loadu_ps(q_ptr + 48);
        const __m512 vq4 = _mm512_loadu_ps(q_ptr + 64);
        const __m512 vq5 = _mm512_loadu_ps(q_ptr + 80);
        const __m512 vq6 = _mm512_loadu_ps(q_ptr + 96);
        const __m512 vq7 = _mm512_loadu_ps(q_ptr + 112);
        __m512 vbias0 = _mm512_setzero_ps();
        __m512 vbias1 = _mm512_setzero_ps();
        if constexpr (NEED_BIAS) {
            vbias0 = _mm512_mul_ps(vq0, _mm512_loadu_ps(pd_lo));
            vbias1 = _mm512_mul_ps(vq1, _mm512_loadu_ps(pd_lo + 16));
            vbias0 = _mm512_fmadd_ps(vq2, _mm512_loadu_ps(pd_lo + 32), vbias0);
            vbias1 = _mm512_fmadd_ps(vq3, _mm512_loadu_ps(pd_lo + 48), vbias1);
            vbias0 = _mm512_fmadd_ps(vq4, _mm512_loadu_ps(pd_lo + 64), vbias0);
            vbias1 = _mm512_fmadd_ps(vq5, _mm512_loadu_ps(pd_lo + 80), vbias1);
            vbias0 = _mm512_fmadd_ps(vq6, _mm512_loadu_ps(pd_lo + 96), vbias0);
            vbias1 = _mm512_fmadd_ps(vq7, _mm512_loadu_ps(pd_lo + 112), vbias1);
        }
        const __m512 vw0 = _mm512_mul_ps(vq0, _mm512_loadu_ps(pd_step));
        const __m512 vw1 = _mm512_mul_ps(vq1, _mm512_loadu_ps(pd_step + 16));
        const __m512 vw2 = _mm512_mul_ps(vq2, _mm512_loadu_ps(pd_step + 32));
        const __m512 vw3 = _mm512_mul_ps(vq3, _mm512_loadu_ps(pd_step + 48));
        const __m512 vw4 = _mm512_mul_ps(vq4, _mm512_loadu_ps(pd_step + 64));
        const __m512 vw5 = _mm512_mul_ps(vq5, _mm512_loadu_ps(pd_step + 80));
        const __m512 vw6 = _mm512_mul_ps(vq6, _mm512_loadu_ps(pd_step + 96));
        const __m512 vw7 = _mm512_mul_ps(vq7, _mm512_loadu_ps(pd_step + 112));
        const __m512 vmax0 = _mm512_max_ps(_mm512_max_ps(_mm512_abs_ps(vw0), _mm512_abs_ps(vw1)),
                                           _mm512_max_ps(_mm512_abs_ps(vw2), _mm512_abs_ps(vw3)));
        const __m512 vmax1 = _mm512_max_ps(_mm512_max_ps(_mm512_abs_ps(vw4), _mm512_abs_ps(vw5)),
                                           _mm512_max_ps(_mm512_abs_ps(vw6), _mm512_abs_ps(vw7)));
        const float q_max = _mm512_reduce_max_ps(_mm512_max_ps(vmax0, vmax1));
        if (!(q_max > 1e-20f)) return false;
        const float fkmax = static_cast<float>(pd_kmax);
        const float inv_qs = fkmax / q_max;
        const __m512 vinv = _mm512_set1_ps(inv_qs);
        const __m512i vlo = _mm512_set1_epi32(-pd_kmax);
        const __m512i vhi = _mm512_set1_epi32(pd_kmax);
        auto quant16 = [&](__m512 vw, int off) __attribute__((always_inline)) {
            const __m512i vi =
                _mm512_max_epi32(vlo, _mm512_min_epi32(vhi, _mm512_cvtps_epi32(_mm512_mul_ps(vw, vinv))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q_pd_i8 + off), _mm512_cvtepi32_epi8(vi));
        };
        quant16(vw0, 0);
        quant16(vw1, 16);
        quant16(vw2, 32);
        quant16(vw3, 48);
        quant16(vw4, 64);
        quant16(vw5, 80);
        quant16(vw6, 96);
        quant16(vw7, 112);
        if constexpr (NEED_BIAS) {
            const float q_bias = _mm512_reduce_add_ps(_mm512_add_ps(vbias0, vbias1));
            out_bias = 2.0f * (1.0f - q_bias);
        } else {
            out_bias = 0.0f;
        }
        out_scale = 2.0f * (q_max / fkmax);
        return true;
    }
#elif defined(__AVX2__) && defined(__FMA__)
    if (d_act == 64) {
        const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        const __m256 vq0 = _mm256_loadu_ps(q_ptr);
        const __m256 vq1 = _mm256_loadu_ps(q_ptr + 8);
        const __m256 vq2 = _mm256_loadu_ps(q_ptr + 16);
        const __m256 vq3 = _mm256_loadu_ps(q_ptr + 24);
        const __m256 vq4 = _mm256_loadu_ps(q_ptr + 32);
        const __m256 vq5 = _mm256_loadu_ps(q_ptr + 40);
        const __m256 vq6 = _mm256_loadu_ps(q_ptr + 48);
        const __m256 vq7 = _mm256_loadu_ps(q_ptr + 56);
        __m256 vb0 = _mm256_setzero_ps();
        __m256 vb1 = _mm256_setzero_ps();
        if constexpr (NEED_BIAS) {
            vb0 = _mm256_mul_ps(vq0, _mm256_loadu_ps(pd_lo));
            vb1 = _mm256_mul_ps(vq1, _mm256_loadu_ps(pd_lo + 8));
            vb0 = _mm256_fmadd_ps(vq2, _mm256_loadu_ps(pd_lo + 16), vb0);
            vb1 = _mm256_fmadd_ps(vq3, _mm256_loadu_ps(pd_lo + 24), vb1);
            vb0 = _mm256_fmadd_ps(vq4, _mm256_loadu_ps(pd_lo + 32), vb0);
            vb1 = _mm256_fmadd_ps(vq5, _mm256_loadu_ps(pd_lo + 40), vb1);
            vb0 = _mm256_fmadd_ps(vq6, _mm256_loadu_ps(pd_lo + 48), vb0);
            vb1 = _mm256_fmadd_ps(vq7, _mm256_loadu_ps(pd_lo + 56), vb1);
        }
        const __m256 vw0 = _mm256_mul_ps(vq0, _mm256_loadu_ps(pd_step));
        const __m256 vw1 = _mm256_mul_ps(vq1, _mm256_loadu_ps(pd_step + 8));
        const __m256 vw2 = _mm256_mul_ps(vq2, _mm256_loadu_ps(pd_step + 16));
        const __m256 vw3 = _mm256_mul_ps(vq3, _mm256_loadu_ps(pd_step + 24));
        const __m256 vw4 = _mm256_mul_ps(vq4, _mm256_loadu_ps(pd_step + 32));
        const __m256 vw5 = _mm256_mul_ps(vq5, _mm256_loadu_ps(pd_step + 40));
        const __m256 vw6 = _mm256_mul_ps(vq6, _mm256_loadu_ps(pd_step + 48));
        const __m256 vw7 = _mm256_mul_ps(vq7, _mm256_loadu_ps(pd_step + 56));
        __m256 vmax = _mm256_max_ps(_mm256_and_ps(vw0, vabs), _mm256_and_ps(vw1, vabs));
        vmax = _mm256_max_ps(vmax, _mm256_max_ps(_mm256_and_ps(vw2, vabs), _mm256_and_ps(vw3, vabs)));
        vmax = _mm256_max_ps(vmax, _mm256_max_ps(_mm256_and_ps(vw4, vabs), _mm256_and_ps(vw5, vabs)));
        vmax = _mm256_max_ps(vmax, _mm256_max_ps(_mm256_and_ps(vw6, vabs), _mm256_and_ps(vw7, vabs)));
        const float q_max = hmax_ps_avx2(vmax);
        if (!(q_max > 1e-20f)) return false;
        const float fkmax = static_cast<float>(pd_kmax);
        const float inv_qs = fkmax / q_max;
        const __m256 vinv = _mm256_set1_ps(inv_qs);
        const __m256i vlo = _mm256_set1_epi32(-pd_kmax);
        const __m256i vhi = _mm256_set1_epi32(pd_kmax);
        auto quant8 = [&](__m256 vw, int off) __attribute__((always_inline)) {
            const __m256i vi =
                _mm256_max_epi32(vlo, _mm256_min_epi32(vhi, _mm256_cvtps_epi32(_mm256_mul_ps(vw, vinv))));
            const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(vi), _mm256_extracti128_si256(vi, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(q_pd_i8 + off), _mm_packs_epi16(p16, p16));
        };
        quant8(vw0, 0);
        quant8(vw1, 8);
        quant8(vw2, 16);
        quant8(vw3, 24);
        quant8(vw4, 32);
        quant8(vw5, 40);
        quant8(vw6, 48);
        quant8(vw7, 56);
        if constexpr (NEED_BIAS) {
            const float q_bias = hsum_ps_avx2(_mm256_add_ps(vb0, vb1));
            out_bias = 2.0f * (1.0f - q_bias);
        } else {
            out_bias = 0.0f;
        }
        out_scale = 2.0f * (q_max / fkmax);
        return true;
    }
#endif
    alignas(64) float qt[256];
    float q_bias = 0.0f;
    float q_max = 0.0f;
    int j = 0;
#if defined(__AVX512F__)
    {
        __m512 vbias = _mm512_setzero_ps();
        __m512 vmax = _mm512_setzero_ps();
        for (; j + 16 <= d_act; j += 16) {
            const __m512 vq = _mm512_loadu_ps(q_ptr + j);
            if constexpr (NEED_BIAS) {
                const __m512 vl = _mm512_loadu_ps(pd_lo + j);
                vbias = _mm512_fmadd_ps(vq, vl, vbias);
            }
            const __m512 vs = _mm512_loadu_ps(pd_step + j);
            const __m512 vw = _mm512_mul_ps(vq, vs);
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
            if constexpr (NEED_BIAS) {
                const __m256 vl = _mm256_loadu_ps(pd_lo + j);
                vbias = _mm256_fmadd_ps(vq, vl, vbias);
            }
            const __m256 vs = _mm256_loadu_ps(pd_step + j);
            const __m256 vw = _mm256_mul_ps(vq, vs);
            _mm256_store_ps(qt + j, vw);
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(vw, vabs));
        }
        if constexpr (NEED_BIAS) q_bias += hsum_ps_avx2(vbias);
        const float fmx = hmax_ps_avx2(vmax);
        if (fmx > q_max) q_max = fmx;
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
    if constexpr (NEED_BIAS) {
        out_bias = 2.0f * (1.0f - q_bias);
    } else {
        out_bias = 0.0f;
    }
    out_scale = 2.0f * (q_max / fkmax);
    return true;
}

template <bool USE_HT, int PD_DMAIN_T = 0>
inline __attribute__((always_inline)) int pdsq8_collect_unvis(
    const uint32_t* __restrict pd_ids, size_t chunk_start, size_t chunk_end, size_t N,
    const uint8_t* __restrict pd_base, int pd_dmain_arg, int pd_cl, VisitedHashTable& vis_ht,
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>>& vis, std::vector<uint64_t>& vis_dirty,
    uint32_t* __restrict unvis_ids, const uint8_t** __restrict unvis_ptrs) {
    constexpr int kPdCl = (PD_DMAIN_T > 0) ? (PD_DMAIN_T / 64) : 0;
    const int n_cl = (kPdCl > 0) ? kPdCl : pd_cl;
    const int pd_dmain = (PD_DMAIN_T > 0) ? PD_DMAIN_T : pd_dmain_arg;
    int unvis_cnt = 0;
    if constexpr (!USE_HT) {
        uint64_t* __restrict vis_p = vis.data();
        uint64_t* __restrict dirty_p = vis_dirty.data();
        const bool pf_vis = (vis.size() > 16384);
        for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
            if (pf_vis && ni + 8 < chunk_end) {
                const uint32_t pid = pd_ids[ni + 8];
                if (pid < N) __builtin_prefetch(vis_p + (pid >> 6), 1, 1);
            }
            const uint32_t u = pd_ids[ni];
            if (u >= N) [[unlikely]]
                continue;
            const uint64_t w = u >> 6;
            const uint64_t bit = 1ULL << (u & 63);
            const uint64_t prev = vis_p[w];
            vis_p[w] = prev | bit;
            const int is_new = ((prev & bit) == 0);
            unvis_ids[unvis_cnt] = u;
            unvis_ptrs[unvis_cnt] = pd_base + static_cast<size_t>(u) * static_cast<size_t>(pd_dmain);
            unvis_cnt += is_new;
        }
        for (int i = 0; i < unvis_cnt; ++i) {
            const uint32_t u = unvis_ids[i];
            dirty_p[u >> 15] |= 1ULL << ((u >> 9) & 63);
        }
        const int pf_n = std::min(unvis_cnt, 16);
        for (int i = 0; i < pf_n; ++i) {
            const uint8_t* vp = unvis_ptrs[i];
            for (int cl = 0; cl < n_cl; ++cl) af_pf_l1(vp + 64 * cl);
        }
    } else {
        const bool ht_epoch = vis_ht.epoch_mode_;
        for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
            const uint32_t u = pd_ids[ni];
            if (u >= N) [[unlikely]]
                continue;
            if (ht_epoch ? vis_ht.check_and_mark_epoch(u) : vis_ht.check_and_mark_large(u)) continue;
            const uint8_t* vp = pd_base + static_cast<size_t>(u) * static_cast<size_t>(pd_dmain);
            if (unvis_cnt < 16) {
                for (int cl = 0; cl < n_cl; ++cl) af_pf_l1(vp + 64 * cl);
            }
            unvis_ids[unvis_cnt] = u;
            unvis_ptrs[unvis_cnt] = vp;
            ++unvis_cnt;
        }
    }
    return unvis_cnt;
}

inline __attribute__((always_inline)) int32_t pdsq8_s_thresh(float worst_d, float bias, double inv_scale) noexcept {
    if (!(worst_d < 1e30f) || !(inv_scale > 0.0)) return std::numeric_limits<int32_t>::min();
    const double raw = (static_cast<double>(bias) - static_cast<double>(worst_d)) * inv_scale;
    if (raw >= 2147483640.0) return std::numeric_limits<int32_t>::max();
    if (raw <= -2147483640.0) return std::numeric_limits<int32_t>::min();
    return static_cast<int32_t>(std::floor(raw)) - 1;
}

template <int PD_DMAIN, bool INT_SCORE = false, int PF_AHEAD = 0>
inline __attribute__((always_inline)) void pdsq8_score_unvis_fixed(const int8_t* q_pd_i8, float pdsq8_bias,
                                                                   float pdsq8_scale, const uint32_t* unvis_ids,
                                                                   const uint8_t* const* unvis_ptrs, int unvis_cnt,
                                                                   BeamPool& lp) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr int n64 = PD_DMAIN / 64;
    __m512i vq_pinned[n64 <= 8 ? n64 : 1];
    if constexpr (n64 <= 8) {
        for (int b = 0; b < n64; ++b) vq_pinned[b] = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + b * 64));
    }
    auto get_qv = [&](int b) __attribute__((always_inline)) -> __m512i {
        if constexpr (n64 <= 8)
            return vq_pinned[b];
        else
            return _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + b * 64));
    };
    auto eval4_i32 = [&](const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3)
                         __attribute__((always_inline)) -> __m128i {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        for (int b = 0; b < n64; ++b) {
            const int off = b * 64;
            const __m512i qv = get_qv(b);
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), qv);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), qv);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), qv);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), qv);
        }
        return hsum4_i32_avx512_vec(a0, a1, a2, a3);
    };
    auto eval8_i32 = [&](const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3, const uint8_t* p4,
                         const uint8_t* p5, const uint8_t* p6, const uint8_t* p7)
                         __attribute__((always_inline)) -> __m256i {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
        __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
        for (int b = 0; b < n64; ++b) {
            const int off = b * 64;
            const __m512i qv = get_qv(b);
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), qv);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), qv);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), qv);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), qv);
            a4 = _mm512_dpbusd_epi32(a4, _mm512_load_si512(reinterpret_cast<const void*>(p4 + off)), qv);
            a5 = _mm512_dpbusd_epi32(a5, _mm512_load_si512(reinterpret_cast<const void*>(p5 + off)), qv);
            a6 = _mm512_dpbusd_epi32(a6, _mm512_load_si512(reinterpret_cast<const void*>(p6 + off)), qv);
            a7 = _mm512_dpbusd_epi32(a7, _mm512_load_si512(reinterpret_cast<const void*>(p7 + off)), qv);
        }
        return _mm256_set_m128i(hsum4_i32_avx512_vec(a4, a5, a6, a7), hsum4_i32_avx512_vec(a0, a1, a2, a3));
    };
#elif defined(__AVX512BW__)
    const __m512i ones5 = _mm512_set1_epi16(1);
    constexpr int n64 = PD_DMAIN / 64;
    __m512i vq_pinned[n64 <= 8 ? n64 : 1];
    if constexpr (n64 <= 8) {
        for (int b = 0; b < n64; ++b) vq_pinned[b] = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + b * 64));
    }
    auto get_qv = [&](int b) __attribute__((always_inline)) -> __m512i {
        if constexpr (n64 <= 8)
            return vq_pinned[b];
        else
            return _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + b * 64));
    };
    auto eval4_i32 = [&](const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3)
                         __attribute__((always_inline)) -> __m128i {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        for (int b = 0; b < n64; ++b) {
            const int off = b * 64;
            const __m512i qv = get_qv(b);
            a0 = _mm512_add_epi32(
                a0, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), qv), ones5));
            a1 = _mm512_add_epi32(
                a1, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), qv), ones5));
            a2 = _mm512_add_epi32(
                a2, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), qv), ones5));
            a3 = _mm512_add_epi32(
                a3, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), qv), ones5));
        }
        return hsum4_i32_avx512_vec(a0, a1, a2, a3);
    };
    auto eval8_i32 = [&](const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3, const uint8_t* p4,
                         const uint8_t* p5, const uint8_t* p6, const uint8_t* p7)
                         __attribute__((always_inline)) -> __m256i {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
        __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
        for (int b = 0; b < n64; ++b) {
            const int off = b * 64;
            const __m512i qv = get_qv(b);
            a0 = _mm512_add_epi32(
                a0, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), qv), ones5));
            a1 = _mm512_add_epi32(
                a1, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), qv), ones5));
            a2 = _mm512_add_epi32(
                a2, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), qv), ones5));
            a3 = _mm512_add_epi32(
                a3, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), qv), ones5));
            a4 = _mm512_add_epi32(
                a4, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p4 + off)), qv), ones5));
            a5 = _mm512_add_epi32(
                a5, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p5 + off)), qv), ones5));
            a6 = _mm512_add_epi32(
                a6, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p6 + off)), qv), ones5));
            a7 = _mm512_add_epi32(
                a7, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p7 + off)), qv), ones5));
        }
        return _mm256_set_m128i(hsum4_i32_avx512_vec(a4, a5, a6, a7), hsum4_i32_avx512_vec(a0, a1, a2, a3));
    };
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    constexpr int n32 = PD_DMAIN / 32;
    __m256i vq_pinned[n32 <= 2 ? n32 : 1];
    if constexpr (n32 <= 2) {
        for (int b = 0; b < n32; ++b)
            vq_pinned[b] = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + b * 32));
    }
    auto eval4_i32 = [&](const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3)
                         __attribute__((always_inline)) -> __m128i {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        for (int b = 0; b < n32; ++b) {
            __m256i vq;
            if constexpr (n32 <= 2)
                vq = vq_pinned[b];
            else
                vq = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + b * 32));
            const int off = b * 32;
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
        return hsum4_i32_avx2_vec(a0, a1, a2, a3);
    };
    auto eval8_i32 = [&](const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3, const uint8_t* p4,
                         const uint8_t* p5, const uint8_t* p6, const uint8_t* p7)
                         __attribute__((always_inline)) -> __m256i {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
        __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
        for (int b = 0; b < n32; ++b) {
            __m256i vq;
            if constexpr (n32 <= 2)
                vq = vq_pinned[b];
            else
                vq = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + b * 32));
            const int off = b * 32;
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
        return _mm256_set_m128i(hsum4_i32_avx2_vec(a4, a5, a6, a7), hsum4_i32_avx2_vec(a0, a1, a2, a3));
    };
#endif
#if defined(__AVX512BW__) || defined(__AVX2__)
    const __m256 vbias8 = _mm256_set1_ps(pdsq8_bias);
    const __m256 vscale8 = _mm256_set1_ps(pdsq8_scale);
    int ui = 0;
    alignas(32) float d8[8];
    while (ui + 8 <= unvis_cnt && lp.size_ < lp.capacity_) {
        if constexpr (PF_AHEAD > 0) {
            constexpr int pd_cl = PD_DMAIN / 64;
            const int pf_end = std::min(unvis_cnt, ui + PF_AHEAD + 8);
            for (int pi = ui + PF_AHEAD; pi < pf_end; ++pi) {
                const uint8_t* vp = unvis_ptrs[pi];
                for (int cl = 0; cl < pd_cl; ++cl) af_pf_l1(vp + 64 * cl);
            }
        }
        const __m256i vs8 = eval8_i32(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                                      unvis_ptrs[ui + 4], unvis_ptrs[ui + 5], unvis_ptrs[ui + 6], unvis_ptrs[ui + 7]);
        const __m256 vd8 = INT_SCORE ? _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_setzero_si256(), vs8)) :
#if defined(__FMA__)
                                     _mm256_fnmadd_ps(vscale8, _mm256_cvtepi32_ps(vs8), vbias8);
#else
                                     _mm256_sub_ps(vbias8, _mm256_mul_ps(vscale8, _mm256_cvtepi32_ps(vs8)));
#endif
        _mm256_store_ps(d8, vd8);
        lp.insert8(unvis_ids + ui, d8);
        ui += 8;
    }
    if (lp.size_ >= lp.capacity_) {
        const double inv_scale = (!INT_SCORE && pdsq8_scale > 0.0f) ? (1.0 / static_cast<double>(pdsq8_scale)) : 0.0;
        int32_t s_thr = INT_SCORE ? -static_cast<int32_t>(lp.dists_[lp.size_ - 1])
                                  : pdsq8_s_thresh(lp.dists_[lp.size_ - 1], pdsq8_bias, inv_scale);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if constexpr (PD_DMAIN == 64) {
            for (; ui + 16 <= unvis_cnt; ui += 16) {
                if constexpr (PF_AHEAD > 0) {
                    const int pf_end = std::min(unvis_cnt, ui + PF_AHEAD + 16);
                    for (int pi = ui + PF_AHEAD; pi < pf_end; ++pi) af_pf_l1(unvis_ptrs[pi]);
                }
                __m512i a0 =
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                        _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui])), vq_pinned[0]);
                __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 1])),
                                                 vq_pinned[0]);
                __m512i a2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 2])),
                                                 vq_pinned[0]);
                __m512i a3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 3])),
                                                 vq_pinned[0]);
                __m512i a4 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 4])),
                                                 vq_pinned[0]);
                __m512i a5 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 5])),
                                                 vq_pinned[0]);
                __m512i a6 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 6])),
                                                 vq_pinned[0]);
                __m512i a7 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 7])),
                                                 vq_pinned[0]);
                __m512i a8 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 8])),
                                                 vq_pinned[0]);
                __m512i a9 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 9])),
                                                 vq_pinned[0]);
                __m512i a10 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                  _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 10])),
                                                  vq_pinned[0]);
                __m512i a11 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                  _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 11])),
                                                  vq_pinned[0]);
                __m512i a12 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                  _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 12])),
                                                  vq_pinned[0]);
                __m512i a13 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                  _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 13])),
                                                  vq_pinned[0]);
                __m512i a14 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                  _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 14])),
                                                  vq_pinned[0]);
                __m512i a15 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                  _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 15])),
                                                  vq_pinned[0]);
                const __m256i lo8 =
                    _mm256_set_m128i(hsum4_i32_avx512_vec(a4, a5, a6, a7), hsum4_i32_avx512_vec(a0, a1, a2, a3));
                const __m256i hi8 =
                    _mm256_set_m128i(hsum4_i32_avx512_vec(a12, a13, a14, a15), hsum4_i32_avx512_vec(a8, a9, a10, a11));
                const __m512i vs16 = _mm512_inserti64x4(_mm512_castsi256_si512(lo8), hi8, 1);
                uint32_t mask = static_cast<uint32_t>(_mm512_cmpgt_epi32_mask(vs16, _mm512_set1_epi32(s_thr)));
                if (!mask) continue;
                alignas(64) int32_t s16[16];
                _mm512_store_si512(s16, vs16);
                while (mask) {
                    const int idx = std::countr_zero(static_cast<unsigned>(mask));
                    mask &= mask - 1;
                    if constexpr (INT_SCORE) {
                        const int32_t sv = s16[idx];
                        if (sv > s_thr && lp.insert(unvis_ids[ui + idx], static_cast<float>(-sv))) {
                            s_thr = -static_cast<int32_t>(lp.dists_[lp.size_ - 1]);
                        }
                    } else {
                        const float dist_u = pdsq8_bias - pdsq8_scale * static_cast<float>(s16[idx]);
                        if (dist_u < lp.dists_[lp.size_ - 1] && lp.insert(unvis_ids[ui + idx], dist_u)) {
                            s_thr = pdsq8_s_thresh(lp.dists_[lp.size_ - 1], pdsq8_bias, inv_scale);
                        }
                    }
                }
            }
        }
#endif
        for (; ui + 8 <= unvis_cnt; ui += 8) {
            if constexpr (PF_AHEAD > 0) {
                constexpr int pd_cl = PD_DMAIN / 64;
                const int pf_end = std::min(unvis_cnt, ui + PF_AHEAD + 8);
                for (int pi = ui + PF_AHEAD; pi < pf_end; ++pi) {
                    const uint8_t* vp = unvis_ptrs[pi];
                    for (int cl = 0; cl < pd_cl; ++cl) af_pf_l1(vp + 64 * cl);
                }
            }
            const __m256i vs8 =
                eval8_i32(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                          unvis_ptrs[ui + 4], unvis_ptrs[ui + 5], unvis_ptrs[ui + 6], unvis_ptrs[ui + 7]);
            int mask = af_cmpgt_i32_mask8(vs8, _mm256_set1_epi32(s_thr));
            if (!mask) continue;
            alignas(32) int32_t s8[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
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
            const __m128i vs4 = eval4_i32(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3]);
            int m4 = af_cmpgt_i32_mask4(vs4, _mm_set1_epi32(s_thr));
            if (m4) {
                alignas(16) int32_t s4[4];
                _mm_store_si128(reinterpret_cast<__m128i*>(s4), vs4);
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
            }
            ui += 4;
        }
    } else if (ui + 4 <= unvis_cnt) {
        const __m128i s4 = eval4_i32(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3]);
        const __m128 vd4 = INT_SCORE ? _mm_cvtepi32_ps(_mm_sub_epi32(_mm_setzero_si128(), s4))
                                     : _mm_sub_ps(_mm256_castps256_ps128(vbias8),
                                                  _mm_mul_ps(_mm256_castps256_ps128(vscale8), _mm_cvtepi32_ps(s4)));
        _mm_store_ps(d8, vd4);
        for (int j = 0; j < 4; ++j) lp.insert(unvis_ids[ui + j], d8[j]);
        ui += 4;
    }
    for (; ui < unvis_cnt; ++ui) {
        const int32_t sv = pdsq8_dot_1x(unvis_ptrs[ui], q_pd_i8, PD_DMAIN);
        const float d = INT_SCORE ? static_cast<float>(-sv) : (pdsq8_bias - pdsq8_scale * static_cast<float>(sv));
        lp.insert(unvis_ids[ui], d);
    }
#endif
}

template <int PD_DMAIN, int PF_AHEAD = 0>
inline __attribute__((always_inline)) void pdsq8_score_unvis_ilp_fixed(const int8_t* q_pd_i8, const uint32_t* unvis_ids,
                                                                       const uint8_t* const* unvis_ptrs, int unvis_cnt,
                                                                       IntBeamPool& lp) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr int n64 = PD_DMAIN / 64;
    constexpr int pd_cl = (n64 < 8) ? n64 : 8;
    __m512i vq_pinned[n64 <= 8 ? n64 : 1];
    if constexpr (n64 <= 8) {
        for (int b = 0; b < n64; ++b) vq_pinned[b] = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + b * 64));
    }
    auto get_qv = [&](int b) __attribute__((always_inline)) -> __m512i {
        if constexpr (n64 <= 8)
            return vq_pinned[b];
        else
            return _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + b * 64));
    };
    auto eval4_i32 = [&](const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3)
                         __attribute__((always_inline)) -> __m128i {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        for (int b = 0; b < n64; ++b) {
            const int off = b * 64;
            const __m512i qv = get_qv(b);
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), qv);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), qv);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), qv);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), qv);
        }
        return hsum4_i32_avx512_vec(a0, a1, a2, a3);
    };
    auto eval8_i32 = [&](const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3, const uint8_t* p4,
                         const uint8_t* p5, const uint8_t* p6, const uint8_t* p7)
                         __attribute__((always_inline)) -> __m256i {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
        __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
        for (int b = 0; b < n64; ++b) {
            const int off = b * 64;
            const __m512i qv = get_qv(b);
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), qv);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), qv);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), qv);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), qv);
            a4 = _mm512_dpbusd_epi32(a4, _mm512_load_si512(reinterpret_cast<const void*>(p4 + off)), qv);
            a5 = _mm512_dpbusd_epi32(a5, _mm512_load_si512(reinterpret_cast<const void*>(p5 + off)), qv);
            a6 = _mm512_dpbusd_epi32(a6, _mm512_load_si512(reinterpret_cast<const void*>(p6 + off)), qv);
            a7 = _mm512_dpbusd_epi32(a7, _mm512_load_si512(reinterpret_cast<const void*>(p7 + off)), qv);
        }
        return _mm256_set_m128i(hsum4_i32_avx512_vec(a4, a5, a6, a7), hsum4_i32_avx512_vec(a0, a1, a2, a3));
    };
#elif defined(__AVX512BW__) || defined(__AVX2__)
    constexpr int pd_cl = ((PD_DMAIN / 64) < 8) ? (PD_DMAIN / 64) : 8;
    auto eval4_i32 = [&](const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3)
                         __attribute__((always_inline)) -> __m128i {
        alignas(16) int32_t s4[4];
        pdsq8_dot_4x_ptrs(p0, p1, p2, p3, q_pd_i8, PD_DMAIN, s4);
        return _mm_load_si128(reinterpret_cast<const __m128i*>(s4));
    };
    auto eval8_i32 = [&](const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3, const uint8_t* p4,
                         const uint8_t* p5, const uint8_t* p6, const uint8_t* p7)
                         __attribute__((always_inline)) -> __m256i {
        alignas(32) int32_t s8[8];
        pdsq8_dot_8x_ptrs(p0, p1, p2, p3, p4, p5, p6, p7, q_pd_i8, PD_DMAIN, s8);
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(s8));
    };
#endif
    int ui = 0;
#if defined(__AVX512BW__) || defined(__AVX2__)
    auto pf_ahead_8 = [&](int ui_base) __attribute__((always_inline)) {
        if constexpr (PF_AHEAD > 0) {
            const int pf_end = std::min(unvis_cnt, ui_base + PF_AHEAD + 8);
            for (int pi = ui_base + PF_AHEAD; pi < pf_end; ++pi) {
                const uint8_t* vp = unvis_ptrs[pi];
                for (int cl = 0; cl < pd_cl; ++cl) af_pf_l1(vp + 64 * cl);
            }
        }
    };
    if constexpr (PD_DMAIN == 64) {
        while (ui + 8 <= unvis_cnt && lp.size_ < lp.capacity_) {
            pf_ahead_8(ui);
            const __m256i vs8 =
                eval8_i32(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                          unvis_ptrs[ui + 4], unvis_ptrs[ui + 5], unvis_ptrs[ui + 6], unvis_ptrs[ui + 7]);
            const __m256i vd8 = _mm256_sub_epi32(_mm256_setzero_si256(), vs8);
            alignas(32) int32_t d8[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(d8), vd8);
            lp.insert8(unvis_ids + ui, d8);
            ui += 8;
        }
        if (lp.size_ >= lp.capacity_) {
            auto neg_thr = [](int32_t d) __attribute__((always_inline)) -> int32_t {
                return (d == std::numeric_limits<int32_t>::min()) ? std::numeric_limits<int32_t>::max() : -d;
            };
            int32_t s_thr = neg_thr(lp.dists_[lp.size_ - 1]);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
            for (; ui + 16 <= unvis_cnt; ui += 16) {
                if constexpr (PF_AHEAD > 0) {
                    const int pf_end = std::min(unvis_cnt, ui + PF_AHEAD + 16);
                    for (int pi = ui + PF_AHEAD; pi < pf_end; ++pi) af_pf_l1(unvis_ptrs[pi]);
                }
                __m512i a0 =
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                        _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui])), vq_pinned[0]);
                __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 1])),
                                                 vq_pinned[0]);
                __m512i a2 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 2])),
                                                 vq_pinned[0]);
                __m512i a3 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 3])),
                                                 vq_pinned[0]);
                __m512i a4 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 4])),
                                                 vq_pinned[0]);
                __m512i a5 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 5])),
                                                 vq_pinned[0]);
                __m512i a6 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 6])),
                                                 vq_pinned[0]);
                __m512i a7 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 7])),
                                                 vq_pinned[0]);
                __m512i a8 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 8])),
                                                 vq_pinned[0]);
                __m512i a9 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                 _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 9])),
                                                 vq_pinned[0]);
                __m512i a10 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                  _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 10])),
                                                  vq_pinned[0]);
                __m512i a11 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                  _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 11])),
                                                  vq_pinned[0]);
                __m512i a12 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                  _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 12])),
                                                  vq_pinned[0]);
                __m512i a13 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                  _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 13])),
                                                  vq_pinned[0]);
                __m512i a14 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                  _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 14])),
                                                  vq_pinned[0]);
                __m512i a15 = _mm512_dpbusd_epi32(_mm512_setzero_si512(),
                                                  _mm512_load_si512(reinterpret_cast<const void*>(unvis_ptrs[ui + 15])),
                                                  vq_pinned[0]);
                const __m256i lo8 =
                    _mm256_set_m128i(hsum4_i32_avx512_vec(a4, a5, a6, a7), hsum4_i32_avx512_vec(a0, a1, a2, a3));
                const __m256i hi8 =
                    _mm256_set_m128i(hsum4_i32_avx512_vec(a12, a13, a14, a15), hsum4_i32_avx512_vec(a8, a9, a10, a11));
                const __m512i vs16 = _mm512_inserti64x4(_mm512_castsi256_si512(lo8), hi8, 1);
                uint32_t mask = static_cast<uint32_t>(_mm512_cmpgt_epi32_mask(vs16, _mm512_set1_epi32(s_thr)));
                if (!mask) continue;
                alignas(64) int32_t s16[16];
                _mm512_store_si512(s16, vs16);
                while (mask) {
                    const int idx = std::countr_zero(static_cast<unsigned>(mask));
                    mask &= mask - 1;
                    const int32_t sv = s16[idx];
                    if (sv > s_thr && lp.insert(unvis_ids[ui + idx], -sv)) {
                        s_thr = neg_thr(lp.dists_[lp.size_ - 1]);
                    }
                }
            }
#endif
            for (; ui + 8 <= unvis_cnt; ui += 8) {
                pf_ahead_8(ui);
                const __m256i vs8 =
                    eval8_i32(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                              unvis_ptrs[ui + 4], unvis_ptrs[ui + 5], unvis_ptrs[ui + 6], unvis_ptrs[ui + 7]);
                int mask = af_cmpgt_i32_mask8(vs8, _mm256_set1_epi32(s_thr));
                if (!mask) continue;
                alignas(32) int32_t s8[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
                while (mask) {
                    const int idx = std::countr_zero(static_cast<unsigned>(mask));
                    mask &= mask - 1;
                    const int32_t sv = s8[idx];
                    if (sv > s_thr && lp.insert(unvis_ids[ui + idx], -sv)) {
                        s_thr = neg_thr(lp.dists_[lp.size_ - 1]);
                    }
                }
            }
            if (ui + 4 <= unvis_cnt) {
                const __m128i vs4 =
                    eval4_i32(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3]);
                int m4 = af_cmpgt_i32_mask4(vs4, _mm_set1_epi32(s_thr));
                if (m4) {
                    alignas(16) int32_t s4[4];
                    _mm_store_si128(reinterpret_cast<__m128i*>(s4), vs4);
                    while (m4) {
                        const int idx = std::countr_zero(static_cast<unsigned>(m4));
                        m4 &= m4 - 1;
                        const int32_t sv = s4[idx];
                        if (sv > s_thr && lp.insert(unvis_ids[ui + idx], -sv)) {
                            s_thr = neg_thr(lp.dists_[lp.size_ - 1]);
                        }
                    }
                }
                ui += 4;
            }
            for (; ui < unvis_cnt; ++ui) {
                const int32_t sv = pdsq8_dot_1x(unvis_ptrs[ui], q_pd_i8, PD_DMAIN);
                if (sv > s_thr && lp.insert(unvis_ids[ui], -sv)) {
                    s_thr = neg_thr(lp.dists_[lp.size_ - 1]);
                }
            }
            return;
        }
        if (ui + 4 <= unvis_cnt) {
            const __m128i vd4 = _mm_sub_epi32(_mm_setzero_si128(), eval4_i32(unvis_ptrs[ui], unvis_ptrs[ui + 1],
                                                                             unvis_ptrs[ui + 2], unvis_ptrs[ui + 3]));
            insert4_filtered_ilp_vec(lp, unvis_ids + ui, vd4);
            ui += 4;
        }
    } else {
        for (; ui + 8 <= unvis_cnt; ui += 8) {
            pf_ahead_8(ui);
            const __m256i vd8 = _mm256_sub_epi32(_mm256_setzero_si256(),
                                                 eval8_i32(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2],
                                                           unvis_ptrs[ui + 3], unvis_ptrs[ui + 4], unvis_ptrs[ui + 5],
                                                           unvis_ptrs[ui + 6], unvis_ptrs[ui + 7]));
            insert8_filtered_ilp_vec(lp, unvis_ids + ui, vd8);
        }
        if (ui + 4 <= unvis_cnt) {
            const __m128i vd4 = _mm_sub_epi32(_mm_setzero_si128(), eval4_i32(unvis_ptrs[ui], unvis_ptrs[ui + 1],
                                                                             unvis_ptrs[ui + 2], unvis_ptrs[ui + 3]));
            insert4_filtered_ilp_vec(lp, unvis_ids + ui, vd4);
            ui += 4;
        }
    }
#endif
    for (; ui < unvis_cnt; ++ui) {
        lp.insert(unvis_ids[ui], -pdsq8_dot_1x(unvis_ptrs[ui], q_pd_i8, PD_DMAIN));
    }
}

template <int PD_DMAIN, bool STREAM_PF = true>
inline __attribute__((always_inline)) uint64_t pdsq8_score_coloc_sbv_ilp_fixed(
    const int8_t* q_pd_i8, const uint32_t* u_ids, const uint8_t* u_blk, size_t u_cnt, size_t N, IntBeamPool& lp,
    bool use_ht, VisitedHashTable& vis_ht, std::vector<uint64_t, AlignedAlloc<uint64_t, 64>>& vis,
    std::vector<uint64_t>& vis_dirty) {
    static_assert(PD_DMAIN == 64 || PD_DMAIN == 128, "pdsq8_score_coloc_sbv_ilp_fixed requires PD_DMAIN == 64 or 128");
    constexpr size_t kStride = static_cast<size_t>(PD_DMAIN);
    size_t ni = 0;
    uint64_t scored = 0;
    const bool ht_epoch = vis_ht.epoch_mode_;
    auto check_mark_only = [&](uint32_t u) __attribute__((always_inline)) -> bool {
        if (u >= N) [[unlikely]]
            return false;
        if (use_ht) {
            if (ht_epoch ? vis_ht.check_and_mark_epoch(u) : vis_ht.check_and_mark_large(u)) return false;
        } else {
            const uint64_t w = u >> 6;
            const uint64_t bit = 1ULL << (u & 63);
            if (vis[w] & bit) return false;
            vis[w] |= bit;
            vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
        }
        return true;
    };
    auto neg_thr = [](int32_t d) __attribute__((always_inline)) -> int32_t {
        return (d == std::numeric_limits<int32_t>::min()) ? std::numeric_limits<int32_t>::max() : -d;
    };

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr int n64 = PD_DMAIN / 64;
    __m512i vq_pinned[n64];
    for (int b = 0; b < n64; ++b) vq_pinned[b] = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + b * 64));
    auto eval8_contig_i32 = [&](const uint8_t* p) __attribute__((always_inline)) -> __m256i {
        if constexpr (PD_DMAIN == 64) {
            const __m512i z = _mm512_setzero_si512();
            const __m512i vq0 = vq_pinned[0];
            __m512i a0 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 0 * kStride)), vq0);
            __m512i a1 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 1 * kStride)), vq0);
            __m512i a2 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 2 * kStride)), vq0);
            __m512i a3 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 3 * kStride)), vq0);
            __m512i a4 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 4 * kStride)), vq0);
            __m512i a5 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 5 * kStride)), vq0);
            __m512i a6 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 6 * kStride)), vq0);
            __m512i a7 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 7 * kStride)), vq0);
            return _mm256_set_m128i(hsum4_i32_avx512_vec(a4, a5, a6, a7), hsum4_i32_avx512_vec(a0, a1, a2, a3));
        } else if constexpr (PD_DMAIN == 128) {
            const __m512i z = _mm512_setzero_si512();
            const __m512i vq0 = vq_pinned[0];
            const __m512i vq1 = vq_pinned[1];
            __m512i a0 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 0 * kStride)), vq0);
            __m512i a1 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 1 * kStride)), vq0);
            __m512i a2 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 2 * kStride)), vq0);
            __m512i a3 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 3 * kStride)), vq0);
            __m512i a4 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 4 * kStride)), vq0);
            __m512i a5 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 5 * kStride)), vq0);
            __m512i a6 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 6 * kStride)), vq0);
            __m512i a7 = _mm512_dpbusd_epi32(z, _mm512_load_si512(reinterpret_cast<const void*>(p + 7 * kStride)), vq0);
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p + 0 * kStride + 64)), vq1);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p + 1 * kStride + 64)), vq1);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p + 2 * kStride + 64)), vq1);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p + 3 * kStride + 64)), vq1);
            a4 = _mm512_dpbusd_epi32(a4, _mm512_load_si512(reinterpret_cast<const void*>(p + 4 * kStride + 64)), vq1);
            a5 = _mm512_dpbusd_epi32(a5, _mm512_load_si512(reinterpret_cast<const void*>(p + 5 * kStride + 64)), vq1);
            a6 = _mm512_dpbusd_epi32(a6, _mm512_load_si512(reinterpret_cast<const void*>(p + 6 * kStride + 64)), vq1);
            a7 = _mm512_dpbusd_epi32(a7, _mm512_load_si512(reinterpret_cast<const void*>(p + 7 * kStride + 64)), vq1);
            return _mm256_set_m128i(hsum4_i32_avx512_vec(a4, a5, a6, a7), hsum4_i32_avx512_vec(a0, a1, a2, a3));
        }
    };
#elif defined(__AVX512BW__)
    constexpr int n64 = PD_DMAIN / 64;
    const __m512i ones = _mm512_set1_epi16(1);
    auto eval8_contig_i32 = [&](const uint8_t* p) __attribute__((always_inline)) -> __m256i {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
        __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
        for (int b = 0; b < n64; ++b) {
            const size_t off = static_cast<size_t>(b) * 64;
            const __m512i qv = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off));
            auto step = [&](const uint8_t* ptr, __m512i& acc) __attribute__((always_inline)) {
                acc = _mm512_add_epi32(
                    acc, _mm512_madd_epi16(
                             _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(ptr)), qv), ones));
            };
            step(p + 0 * kStride + off, a0);
            step(p + 1 * kStride + off, a1);
            step(p + 2 * kStride + off, a2);
            step(p + 3 * kStride + off, a3);
            step(p + 4 * kStride + off, a4);
            step(p + 5 * kStride + off, a5);
            step(p + 6 * kStride + off, a6);
            step(p + 7 * kStride + off, a7);
        }
        return _mm256_set_m128i(hsum4_i32_avx512_vec(a4, a5, a6, a7), hsum4_i32_avx512_vec(a0, a1, a2, a3));
    };
#elif defined(__AVX2__)
    constexpr int n32 = PD_DMAIN / 32;
    const __m256i ones = _mm256_set1_epi16(1);
    auto eval8_contig_i32 = [&](const uint8_t* p) __attribute__((always_inline)) -> __m256i {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
        __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
        for (int b = 0; b < n32; ++b) {
            const size_t off = static_cast<size_t>(b) * 32;
            const __m256i qv = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off));
            auto step = [&](const uint8_t* ptr, __m256i& acc) __attribute__((always_inline)) {
                const __m256i m = _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ptr)), qv);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(m, ones));
            };
            step(p + 0 * kStride + off, a0);
            step(p + 1 * kStride + off, a1);
            step(p + 2 * kStride + off, a2);
            step(p + 3 * kStride + off, a3);
            step(p + 4 * kStride + off, a4);
            step(p + 5 * kStride + off, a5);
            step(p + 6 * kStride + off, a6);
            step(p + 7 * kStride + off, a7);
        }
        return _mm256_set_m128i(hsum4_i32_avx2_vec(a4, a5, a6, a7), hsum4_i32_avx2_vec(a0, a1, a2, a3));
    };
#endif

#if defined(__AVX512BW__) || defined(__AVX2__)
    auto stream_pf = [&](const uint8_t* p, size_t ni_cur) __attribute__((always_inline)) {
        if constexpr (STREAM_PF) {
            if (ni_cur + 16 < u_cnt) {
                const uint8_t* pf_p = p + static_cast<size_t>(8) * kStride;
                constexpr size_t pf_bytes =
                    (static_cast<size_t>(8) * kStride < 512) ? (static_cast<size_t>(8) * kStride) : 512;
                for (size_t off = 0; off < pf_bytes; off += 64) __builtin_prefetch(pf_p + off, 0, 1);
            }
        }
    };

    while (ni + 8 <= u_cnt && lp.size_ < lp.capacity_) {
        const uint8_t* p = u_blk + ni * kStride;
        stream_pf(p, ni);
        const __m256i vs8 = eval8_contig_i32(p);
        alignas(32) int32_t s8[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
        for (int j = 0; j < 8; ++j) {
            const uint32_t u = u_ids[ni + static_cast<size_t>(j)];
            if (check_mark_only(u)) lp.insert(u, -s8[j]);
        }
        scored += 8;
        ni += 8;
    }
#endif
    while (ni < u_cnt && lp.size_ < lp.capacity_) {
        const uint32_t u = u_ids[ni];
        if (check_mark_only(u)) {
            const int32_t sv = pdsq8_dot_1x(u_blk + ni * kStride, q_pd_i8, PD_DMAIN);
            lp.insert(u, -sv);
            ++scored;
        }
        ++ni;
    }
    if (ni >= u_cnt) return scored;

    int32_t s_thr = neg_thr(lp.dists_[lp.size_ - 1]);
#if defined(__AVX512BW__) || defined(__AVX2__)
    for (; ni + 8 <= u_cnt; ni += 8) {
        const uint8_t* p = u_blk + ni * kStride;
        stream_pf(p, ni);
        const __m256i vs8 = eval8_contig_i32(p);
        int mask = af_cmpgt_i32_mask8(vs8, _mm256_set1_epi32(s_thr));
        scored += 8;
        if (!mask) continue;
        alignas(32) int32_t s8[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(s8), vs8);
        while (mask) {
            const int idx = std::countr_zero(static_cast<unsigned>(mask));
            mask &= mask - 1;
            const int32_t sv = s8[idx];
            const uint32_t u = u_ids[ni + static_cast<size_t>(idx)];
            if (sv > s_thr && check_mark_only(u) && lp.insert(u, -sv)) {
                s_thr = neg_thr(lp.dists_[lp.size_ - 1]);
            }
        }
    }
#endif
    for (; ni < u_cnt; ++ni) {
        const int32_t sv = pdsq8_dot_1x(u_blk + ni * kStride, q_pd_i8, PD_DMAIN);
        ++scored;
        const uint32_t u = u_ids[ni];
        if (sv > s_thr && check_mark_only(u) && lp.insert(u, -sv)) {
            s_thr = neg_thr(lp.dists_[lp.size_ - 1]);
        }
    }
    return scored;
}

template <int PD_DMAIN_T = 0, bool STREAM_PF = true>
inline __attribute__((always_inline)) uint64_t
pdsq8_score_coloc_sbv_ilp(int pd_dmain, const int8_t* q_pd_i8, const uint32_t* u_ids, const uint8_t* u_blk,
                          size_t u_cnt, size_t N, IntBeamPool& lp, bool use_ht, VisitedHashTable& vis_ht,
                          std::vector<uint64_t, AlignedAlloc<uint64_t, 64>>& vis, std::vector<uint64_t>& vis_dirty) {
    if constexpr (PD_DMAIN_T == 64 || PD_DMAIN_T == 128) {
        return pdsq8_score_coloc_sbv_ilp_fixed<PD_DMAIN_T, STREAM_PF>(q_pd_i8, u_ids, u_blk, u_cnt, N, lp, use_ht,
                                                                      vis_ht, vis, vis_dirty);
    } else {
        switch (pd_dmain) {
        case 64:
            return pdsq8_score_coloc_sbv_ilp_fixed<64, STREAM_PF>(q_pd_i8, u_ids, u_blk, u_cnt, N, lp, use_ht, vis_ht,
                                                                  vis, vis_dirty);
        case 128:
            return pdsq8_score_coloc_sbv_ilp_fixed<128, STREAM_PF>(q_pd_i8, u_ids, u_blk, u_cnt, N, lp, use_ht, vis_ht,
                                                                   vis, vis_dirty);
        default:
            return 0;
        }
    }
}

template <bool INT_SCORE = false>
inline __attribute__((always_inline)) void pdsq8_score_unvis_lp(int pd_dmain, const int8_t* q_pd_i8, float pdsq8_bias,
                                                                float pdsq8_scale, const uint32_t* unvis_ids,
                                                                const uint8_t* const* unvis_ptrs, int unvis_cnt,
                                                                BeamPool& lp) {
#if defined(__AVX512BW__) || defined(__AVX2__)
    if (pd_dmain == 64) {
        pdsq8_score_unvis_fixed<64, INT_SCORE>(q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids, unvis_ptrs, unvis_cnt, lp);
        return;
    }
    if (pd_dmain == 128) {
        pdsq8_score_unvis_fixed<128, INT_SCORE>(q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids, unvis_ptrs, unvis_cnt, lp);
        return;
    }
    if (pd_dmain == 192) {
        pdsq8_score_unvis_fixed<192, INT_SCORE>(q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids, unvis_ptrs, unvis_cnt, lp);
        return;
    }
    if (pd_dmain == 256) {
        pdsq8_score_unvis_fixed<256, INT_SCORE>(q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids, unvis_ptrs, unvis_cnt, lp);
        return;
    }
    af_unreachable();
#endif
    int ui = 0;
    alignas(32) float d8[8];
    const float eff_bias = INT_SCORE ? 0.0f : pdsq8_bias;
    const float eff_scale = INT_SCORE ? 1.0f : pdsq8_scale;
    for (; ui + 8 <= unvis_cnt; ui += 8) {
        pdsq8_eval_8x_ptrs(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                           unvis_ptrs[ui + 4], unvis_ptrs[ui + 5], unvis_ptrs[ui + 6], unvis_ptrs[ui + 7], q_pd_i8,
                           pd_dmain, eff_bias, eff_scale, d8);
        lp.insert8(unvis_ids + ui, d8);
    }
    if (ui + 4 <= unvis_cnt) {
        alignas(16) float d4[4];
        pdsq8_eval_4x_ptrs(unvis_ptrs[ui], unvis_ptrs[ui + 1], unvis_ptrs[ui + 2], unvis_ptrs[ui + 3], q_pd_i8,
                           pd_dmain, eff_bias, eff_scale, d4);
        insert4_filtered_lp(lp, unvis_ids + ui, d4);
        ui += 4;
    }
    for (; ui < unvis_cnt; ++ui) {
        const int32_t sv = pdsq8_dot_1x(unvis_ptrs[ui], q_pd_i8, pd_dmain);
        const float d = INT_SCORE ? static_cast<float>(-sv) : (pdsq8_bias - pdsq8_scale * static_cast<float>(sv));
        lp.insert(unvis_ids[ui], d);
    }
}
template <bool INT_SCORE = false>
__attribute__((noinline)) static HnswUpper::DescendResult pdsq8_descend_upper(
    const HnswUpper& hnsw_upper, const std::vector<uint32_t>& entry_points,
    const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& raw_pdsq8_codes,
    const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& upper_pdsq8_codes, size_t N, int pd_dmain,
    const int8_t* q_pd_i8, float pdsq8_bias, float pdsq8_scale) {
    const uint8_t* const pd_base = raw_pdsq8_codes.data();
    const int pd_seed_cl = std::min(4, pd_dmain / 64);
    auto alive_id = [&](uint32_t id) __attribute__((always_inline)) { return id < N; };
    auto pd_d1_raw = [&](uint32_t id) __attribute__((always_inline)) -> float {
        if (id < N)
            return pdsq8_bias - pdsq8_scale * static_cast<float>(pdsq8_dot_1x(
                                                  pd_base + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain),
                                                  q_pd_i8, pd_dmain));
        return std::numeric_limits<float>::infinity();
    };
    const size_t up_pd_bytes =
        hnsw_upper.hasDense() ? hnsw_upper.dense().uid_to_gid.size() * static_cast<size_t>(pd_dmain) : 0;
    auto make_pd_dN = [&](const uint8_t* base, auto d1_fn) __attribute__((always_inline)) {
        return [=](const uint32_t* ids, int cnt, float* out) __attribute__((always_inline)) {
            int k = 0;
            for (; k + 8 <= cnt; k += 8) {
                pdsq8_eval_8x_ptrs(base + static_cast<size_t>(ids[k]) * pd_dmain,
                                   base + static_cast<size_t>(ids[k + 1]) * pd_dmain,
                                   base + static_cast<size_t>(ids[k + 2]) * pd_dmain,
                                   base + static_cast<size_t>(ids[k + 3]) * pd_dmain,
                                   base + static_cast<size_t>(ids[k + 4]) * pd_dmain,
                                   base + static_cast<size_t>(ids[k + 5]) * pd_dmain,
                                   base + static_cast<size_t>(ids[k + 6]) * pd_dmain,
                                   base + static_cast<size_t>(ids[k + 7]) * pd_dmain, q_pd_i8, pd_dmain, pdsq8_bias,
                                   pdsq8_scale, out + k);
            }
            if (k + 4 <= cnt) {
                pdsq8_eval_4x_ptrs(base + static_cast<size_t>(ids[k]) * pd_dmain,
                                   base + static_cast<size_t>(ids[k + 1]) * pd_dmain,
                                   base + static_cast<size_t>(ids[k + 2]) * pd_dmain,
                                   base + static_cast<size_t>(ids[k + 3]) * pd_dmain, q_pd_i8, pd_dmain, pdsq8_bias,
                                   pdsq8_scale, out + k);
                k += 4;
            }
            for (; k < cnt; ++k) out[k] = d1_fn(ids[k]);
        };
    };
    HnswUpper::DescendResult r;
    if (up_pd_bytes > 0 && up_pd_bytes <= (16ULL << 20) && upper_pdsq8_codes.size() >= up_pd_bytes) {
        const uint8_t* const up_base = upper_pdsq8_codes.data();
        auto pd_s1 = [&](uint32_t uid) __attribute__((always_inline)) -> int32_t {
            return pdsq8_dot_1x(up_base + static_cast<size_t>(uid) * static_cast<size_t>(pd_dmain), q_pd_i8, pd_dmain);
        };
        auto pf_pd = [&](uint32_t uid) __attribute__((always_inline)) {
            const uint8_t* ptr = up_base + static_cast<size_t>(uid) * static_cast<size_t>(pd_dmain);
            for (int cl = 0; cl < pd_seed_cl; ++cl) __builtin_prefetch(ptr + 64 * cl, 0, 1);
        };
        auto pd_sN = [&](const uint32_t* ids, int cnt, int32_t* out) __attribute__((always_inline)) {
            int k = 0;
            for (; k + 8 <= cnt; k += 8) {
                pdsq8_dot_8x_ptrs(up_base + static_cast<size_t>(ids[k]) * pd_dmain,
                                  up_base + static_cast<size_t>(ids[k + 1]) * pd_dmain,
                                  up_base + static_cast<size_t>(ids[k + 2]) * pd_dmain,
                                  up_base + static_cast<size_t>(ids[k + 3]) * pd_dmain,
                                  up_base + static_cast<size_t>(ids[k + 4]) * pd_dmain,
                                  up_base + static_cast<size_t>(ids[k + 5]) * pd_dmain,
                                  up_base + static_cast<size_t>(ids[k + 6]) * pd_dmain,
                                  up_base + static_cast<size_t>(ids[k + 7]) * pd_dmain, q_pd_i8, pd_dmain, out + k);
            }
            for (; k + 4 <= cnt; k += 4) {
                pdsq8_dot_4x_ptrs(up_base + static_cast<size_t>(ids[k]) * pd_dmain,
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
            const int32_t sv = pdsq8_dot_1x(ptr, q_pd_i8, pd_dmain);
            return INT_SCORE ? static_cast<float>(-sv) : (pdsq8_bias - pdsq8_scale * static_cast<float>(sv));
        };
        auto pd_dN = make_pd_dN(pd_base, pd_d1_raw);
        if constexpr (INT_SCORE) {
            auto pd_dN_int = [&](const uint32_t* ids, int cnt, float* out) __attribute__((always_inline)) {
                for (int k = 0; k < cnt; ++k) out[k] = pd_d1_int(ids[k]);
            };
            r = hnsw_upper.descendBatch(pd_d1_int, pd_dN_int, pf_pd, alive_id);
        } else {
            r = hnsw_upper.descendBatch(pd_d1_raw, pd_dN, pf_pd, alive_id);
        }
    }
    if (r.id == HnswUpper::kNone) {
        float bd = std::numeric_limits<float>::infinity();
        for (uint32_t ep : entry_points) {
            if (ep >= N) continue;
            const float d =
                INT_SCORE ? static_cast<float>(-pdsq8_dot_1x(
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
            r.dist = INT_SCORE ? static_cast<float>(-pdsq8_dot_1x(pd_base, q_pd_i8, pd_dmain)) : pd_d1_raw(0);
        }
    }
    return r;
}
} // namespace detail
using namespace detail;

} // namespace ArcFlare
