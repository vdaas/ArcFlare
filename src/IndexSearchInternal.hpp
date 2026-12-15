#pragma once
// src/Index.cpp — Hot search paths, SIMD beam kernels, and query dispatch.
#include "arcflare/Index.hpp"
#include "arcflare/QueryNorm.hpp"
#include "arcflare/SearchContext.hpp"
#include "IndexInternal.hpp"

#include <algorithm>
#include <atomic>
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

inline __attribute__((always_inline)) void mark_vis_dirty(
    uint32_t id, std::vector<uint64_t>& vis, std::vector<uint64_t>& vis_dirty) noexcept
{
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
#if defined(__AVX512VL__)
        const int mask = static_cast<int>(_mm256_cmp_ps_mask(vd, vw, _CMP_LT_OQ));
#else
        const int mask = _mm256_movemask_ps(_mm256_cmp_ps(vd, vw, _CMP_LT_OQ));
#endif
        if (!mask) return;
        _mm256_store_ps(d8, vd);
        if (__builtin_popcount(static_cast<unsigned>(mask)) <= 3) {
            int m = mask;
            while (m) {
                const int idx = __builtin_ctz(m);
                m &= m - 1;
                if (d8[idx] < lp.dists_[lp.size_ - 1])
                    lp.insert(ids[idx], d8[idx]);
            }
            return;
        }
    } else {
        _mm256_store_ps(d8, vd);
    }
    lp.insert8(ids, d8);
}

inline __attribute__((always_inline)) void insert4_filtered_lp_vec(BeamPool& lp, const uint32_t* ids, __m128 vd4) {
    alignas(16) float d4[4];
    if (lp.size_ == lp.capacity_) {
        const __m128 vw4 = _mm_set1_ps(lp.dists_[lp.size_ - 1]);
#if defined(__AVX512VL__)
        int m = static_cast<int>(_mm_cmp_ps_mask(vd4, vw4, _CMP_LT_OQ));
#else
        int m = _mm_movemask_ps(_mm_cmp_ps(vd4, vw4, _CMP_LT_OQ));
#endif
        if (!m) return;
        _mm_store_ps(d4, vd4);
        while (m) {
            const int idx = __builtin_ctz(m);
            m &= m - 1;
            if (d4[idx] < lp.dists_[lp.size_ - 1])
                lp.insert(ids[idx], d4[idx]);
        }
        return;
    }
    _mm_store_ps(d4, vd4);
    for (int j = 0; j < 4; ++j) lp.insert(ids[j], d4[j]);
}
#endif

inline __attribute__((always_inline)) void insert8_filtered_lp(BeamPool& lp, const uint32_t* ids, const float* dists) {
#if defined(__AVX2__)
    if (lp.size_ == lp.capacity_) {
        const __m256 vd = _mm256_loadu_ps(dists);
        const __m256 vw = _mm256_set1_ps(lp.dists_[lp.size_ - 1]);
        const int mask  = _mm256_movemask_ps(_mm256_cmp_ps(vd, vw, _CMP_LT_OQ));
        if (!mask) return;
        if (__builtin_popcount(static_cast<unsigned>(mask)) <= 3) {
            int m = mask;
            while (m) {
                const int idx = __builtin_ctz(m);
                m &= m - 1;
                lp.insert(ids[idx], dists[idx]);
            }
            return;
        }
    }
#endif
    lp.insert8(ids, dists);
}

inline __attribute__((always_inline)) void insert4_filtered_lp(BeamPool& lp, const uint32_t* ids, const float* d4) {
#if defined(__AVX2__)
    if (lp.size_ == lp.capacity_) {
        const __m128 vw4 = _mm_set1_ps(lp.dists_[lp.size_ - 1]);
        int m = _mm_movemask_ps(_mm_cmp_ps(_mm_loadu_ps(d4), vw4, _CMP_LT_OQ));
        while (m) {
            const int idx = __builtin_ctz(m);
            m &= m - 1;
            lp.insert(ids[idx], d4[idx]);
        }
        return;
    }
#endif
    for (int j = 0; j < 4; ++j) lp.insert(ids[j], d4[j]);
}

// Unified SQ4U L2 SIMD evaluator shared across beam search, coloc scan, and interleaved batch.
template <int STRIDE>
struct Sq4uEvalCtx {
    const int8_t* uq;
    int32_t qq2;
    float step;
    float h2;
#if defined(__AVX512BW__)
    __m512i m0F5;
#if !defined(__AVX512VNNI__)
    __m512i ones5;
#endif
    __m512i q_a0, q_a1, q_a2, q_a3;
#elif defined(__AVX2__)
    __m256i m0F, ones;
    __m256i q_b[STRIDE <= 64 ? 4 : 4];
#endif

    __attribute__((always_inline)) inline Sq4uEvalCtx(const int8_t* uq_, int32_t qq2_, float step_)
        : uq(uq_), qq2(qq2_), step(step_), h2((step_ * 0.5f) * (step_ * 0.5f)) {
#if defined(__AVX512BW__)
        m0F5 = _mm512_set1_epi8(0x0F);
#if !defined(__AVX512VNNI__)
        ones5 = _mm512_set1_epi16(1);
#endif
        if constexpr (STRIDE == 16) {
            q_a0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq)));
            q_a1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq + 16)));
            q_a2 = _mm512_set_epi32(0,0,0,0, 0,0,0,0, 0,0,0,0, 12,8,4,0);
            q_a3 = _mm512_setzero_si512();
        } else if constexpr (STRIDE == 32) {
            q_a0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq)));
            q_a1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 32)));
            q_a2 = _mm512_set_epi32(0,0,0,0, 0,0,0,0, 0,0,0,0, 24,16,8,0);
            q_a3 = _mm512_setzero_si512();
        } else if constexpr (STRIDE == 64) {
            q_a0 = _mm512_loadu_si512(reinterpret_cast<const void*>(uq));
            q_a1 = _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 64));
            q_a2 = q_a3 = _mm512_setzero_si512();
        } else {
            q_a0 = _mm512_loadu_si512(reinterpret_cast<const void*>(uq));
            q_a1 = _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 64));
            q_a2 = _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 128));
            q_a3 = _mm512_loadu_si512(reinterpret_cast<const void*>(uq + 192));
        }
#elif defined(__AVX2__)
        m0F  = _mm256_set1_epi8(0x0F);
        ones = _mm256_set1_epi16(1);
        if constexpr (STRIDE == 16) {
            q_b[0] = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq)));
            q_b[1] = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(uq + 16)));
        } else {
            constexpr int nchunks = (STRIDE <= 64) ? (STRIDE / 32) : 2;
            for (int c = 0; c < nchunks; ++c) {
                q_b[2 * c]     = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64 * c));
                q_b[2 * c + 1] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 64 * c + 32));
            }
        }
#endif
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
    __attribute__((always_inline)) inline __m512i eval_pair5(__m512i v, __m512i qe, __m512i qo) const {
        const __m512i lo = _mm512_and_si512(v, m0F5);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        const __m512i we = _mm512_sub_epi8(lo, qe);
        const __m512i wo = _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
        __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, we);
        return _mm512_dpbusd_epi32(p, hi, wo);
#else
        const __m512i a = _mm512_maddubs_epi16(lo, we);
        const __m512i b = _mm512_maddubs_epi16(hi, wo);
        return _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5);
#endif
    }
    __attribute__((always_inline)) inline __m512i eval_pair5_acc(__m512i p, __m512i v, __m512i qe, __m512i qo) const {
        const __m512i lo = _mm512_and_si512(v, m0F5);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        const __m512i we = _mm512_sub_epi8(lo, qe);
        const __m512i wo = _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
        p = _mm512_dpbusd_epi32(p, lo, we);
        return _mm512_dpbusd_epi32(p, hi, wo);
#else
        const __m512i a = _mm512_maddubs_epi16(lo, we);
        const __m512i b = _mm512_maddubs_epi16(hi, wo);
        return _mm512_add_epi32(p, _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5));
#endif
    }
#elif defined(__AVX2__)
    __attribute__((always_inline)) inline __m256i eval_pair2_i16(__m256i v, __m256i qe, __m256i qo) const {
        const __m256i lo = _mm256_and_si256(v, m0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        const __m256i a  = _mm256_maddubs_epi16(lo, _mm256_sub_epi8(lo, qe));
        const __m256i b  = _mm256_maddubs_epi16(hi, _mm256_sub_epi8(hi, qo));
        return _mm256_add_epi16(a, b);
    }
    __attribute__((always_inline)) inline __m256i eval_pair2(__m256i v, __m256i qe, __m256i qo) const {
        return _mm256_madd_epi16(eval_pair2_i16(v, qe, qo), ones);
    }
#endif

#if defined(__AVX512BW__) || defined(__AVX2__)
    __attribute__((always_inline)) inline __m128 eval4(const uint8_t* const* ptrs, int k) const {
        return i32_to_dist4(eval4_ptrs_i32(ptrs, k));
    }

    __attribute__((always_inline)) inline __m128i eval4_ptrs_i32(const uint8_t* const* ptrs, int k) const {
#if defined(__AVX512BW__)
        if constexpr (STRIDE == 16) {
            __m512i v = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k])));
            v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 1])), 1);
            v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 2])), 2);
            v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[k + 3])), 3);
            __m512i t = eval_pair5(v, q_a0, q_a1);
            t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_CDAB));
            t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_BADC));
            return _mm512_castsi512_si128(_mm512_permutexvar_epi32(q_a2, t));
        } else if constexpr (STRIDE == 32) {
            __m512i v01 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k])));
            v01 = _mm512_inserti64x4(v01, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 1])), 1);
            __m512i v23 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 2])));
            v23 = _mm512_inserti64x4(v23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 3])), 1);
            const __m512i t01 = eval_pair5(v01, q_a0, q_a1);
            const __m512i t23 = eval_pair5(v23, q_a0, q_a1);
            return hsum4_i32_avx2_vec(
                _mm512_castsi512_si256(t01), _mm512_extracti64x4_epi64(t01, 1),
                _mm512_castsi512_si256(t23), _mm512_extracti64x4_epi64(t23, 1));
        } else if constexpr (STRIDE == 64) {
            return hsum4_i32_avx512_vec(
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[k])),     q_a0, q_a1),
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[k + 1])), q_a0, q_a1),
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[k + 2])), q_a0, q_a1),
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[k + 3])), q_a0, q_a1));
        } else {
            auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m512i {
                const __m512i p = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptr)), q_a0, q_a1);
                return eval_pair5_acc(p, _mm512_loadu_si512(reinterpret_cast<const void*>(ptr + 64)), q_a2, q_a3);
            };
            return hsum4_i32_avx512_vec(eval_u128(ptrs[k]), eval_u128(ptrs[k + 1]),
                                          eval_u128(ptrs[k + 2]), eval_u128(ptrs[k + 3]));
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
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k])),     q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 1])), q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 2])), q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptrs[k + 3])), q_b[0], q_b[1]));
        } else if constexpr (STRIDE == 64) {
            auto eval_u64 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                const __m256i s16 = _mm256_add_epi16(
                    eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      q_b[0], q_b[1]),
                    eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), q_b[2], q_b[3]));
                return _mm256_madd_epi16(s16, ones);
            };
            return hsum4_i32_avx2_vec(eval_u64(ptrs[k]), eval_u64(ptrs[k + 1]),
                                      eval_u64(ptrs[k + 2]), eval_u64(ptrs[k + 3]));
        } else {
            auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                const __m256i p0 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      q_b[0], q_b[1]);
                const __m256i p1 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), q_b[2], q_b[3]);
                const __m256i p2 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 64)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 128)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 160)));
                const __m256i p3 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 96)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 192)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 224)));
                return _mm256_madd_epi16(_mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3)), ones);
            };
            return hsum4_i32_avx2_vec(eval_u128(ptrs[k]), eval_u128(ptrs[k + 1]),
                                      eval_u128(ptrs[k + 2]), eval_u128(ptrs[k + 3]));
        }
#endif
    }

    __attribute__((always_inline)) inline __m128i eval4_contig_i32(const uint8_t* p) const {
#if defined(__AVX512BW__)
        if constexpr (STRIDE == 16) {
            __m512i t = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)), q_a0, q_a1);
            t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_CDAB));
            t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_BADC));
            return _mm512_castsi512_si128(_mm512_permutexvar_epi32(q_a2, t));
        } else if constexpr (STRIDE == 32) {
            const __m512i t01 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)),      q_a0, q_a1);
            const __m512i t23 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 64)), q_a0, q_a1);
            return hsum4_i32_avx2_vec(
                _mm512_castsi512_si256(t01), _mm512_extracti64x4_epi64(t01, 1),
                _mm512_castsi512_si256(t23), _mm512_extracti64x4_epi64(t23, 1));
        } else if constexpr (STRIDE == 64) {
            return hsum4_i32_avx512_vec(
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p)),       q_a0, q_a1),
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 64)),  q_a0, q_a1),
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 128)), q_a0, q_a1),
                eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 192)), q_a0, q_a1));
        } else {
            auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m512i {
                const __m512i p0 = eval_pair5(_mm512_loadu_si512(reinterpret_cast<const void*>(ptr)), q_a0, q_a1);
                return eval_pair5_acc(p0, _mm512_loadu_si512(reinterpret_cast<const void*>(ptr + 64)), q_a2, q_a3);
            };
            return hsum4_i32_avx512_vec(eval_u128(p), eval_u128(p + 128), eval_u128(p + 256), eval_u128(p + 384));
        }
#else
        if constexpr (STRIDE == 16) {
            const __m256i p01 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)),      q_b[0], q_b[1]);
            const __m256i p23 = eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)), q_b[0], q_b[1]);
            const __m256i u01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p01, p23), _mm256_unpackhi_epi32(p01, p23));
            const __m256i u23 = _mm256_add_epi32(u01, _mm256_shuffle_epi32(u01, _MM_SHUFFLE(1, 0, 3, 2)));
            return _mm_unpacklo_epi32(_mm256_castsi256_si128(u23), _mm256_extracti128_si256(u23, 1));
        } else if constexpr (STRIDE == 32) {
            return hsum4_i32_avx2_vec(
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)),      q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)), q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64)), q_b[0], q_b[1]),
                eval_pair2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 96)), q_b[0], q_b[1]));
        } else if constexpr (STRIDE == 64) {
            auto eval_u64 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                const __m256i s16 = _mm256_add_epi16(
                    eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      q_b[0], q_b[1]),
                    eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), q_b[2], q_b[3]));
                return _mm256_madd_epi16(s16, ones);
            };
            return hsum4_i32_avx2_vec(eval_u64(p), eval_u64(p + 64), eval_u64(p + 128), eval_u64(p + 192));
        } else {
            auto eval_u128 = [&](const uint8_t* ptr) __attribute__((always_inline)) -> __m256i {
                const __m256i p0 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)),      q_b[0], q_b[1]);
                const __m256i p1 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 32)), q_b[2], q_b[3]);
                const __m256i p2 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 64)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 128)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 160)));
                const __m256i p3 = eval_pair2_i16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 96)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 192)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + 224)));
                return _mm256_madd_epi16(_mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3)), ones);
            };
            return hsum4_i32_avx2_vec(eval_u128(p), eval_u128(p + 128), eval_u128(p + 256), eval_u128(p + 384));
        }
#endif
    }
#endif
};

#if defined(__AVX2__) && defined(_OPENMP)
__attribute__((always_inline)) inline bool should_use_scan_global(int n_probe) {
    static const int env_global = []() -> int {
        const char* s = getenv("AF_SCAN_GLOBAL");
        return s ? atoi(s) : -1;
    }();
    return (env_global >= 0) ? (env_global != 0) : (n_probe > 0);
}
#endif

__attribute__((always_inline)) inline const float* prepare_query_norm_pad(
    const float* query, int qdim, int D, size_t qpad_dim, bool is_angular, SearchContext& ctx)
{
    if (ctx.q_padded.size() != qpad_dim) ctx.q_padded.resize(qpad_dim);
    normalize_and_pad_query(query, qdim, D, qpad_dim, is_angular, ctx.q_padded.data());
    return ctx.q_padded.data();
}

__attribute__((always_inline)) inline void reset_visited_for_query(
    SearchContext& ctx, bool use_ht, size_t ht_cap, size_t vis_words, size_t max_n = SIZE_MAX)
{
    if (use_ht) {
        ctx.vis_ht.reset(ht_cap, max_n);
        return;
    }
    const size_t dirty_words = ((vis_words + 7) / 8 + 63) / 64;
    if (ctx.vis.size() != vis_words) {
        ctx.vis.assign(vis_words, 0ULL);
        ctx.vis_dirty.assign(dirty_words, 0ULL);
    } else {
        if (ctx.vis_dirty.size() != dirty_words) ctx.vis_dirty.assign(dirty_words, 0ULL);
        for (size_t di = 0; di < ctx.vis_dirty.size(); ++di) {
            uint64_t dm = ctx.vis_dirty[di];
            if (!dm) continue;
            ctx.vis_dirty[di] = 0ULL;
            while (dm) {
                const int b = __builtin_ctzll(dm);
                dm &= dm - 1;
                const size_t wbase = (di * 64 + static_cast<size_t>(b)) * 8;
                const size_t cnt = std::min<size_t>(8, vis_words - wbase);
                std::memset(&ctx.vis[wbase], 0, cnt * sizeof(uint64_t));
            }
        }
    }
}

__attribute__((always_inline)) inline bool check_no_improve(
    const BeamPool& lp, int k_out, int no_improve_limit, float& d_k_prev, int& no_improve_cnt)
{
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

inline void transform_bapq_saq(
    const float* x_rot, int D, int M_PQ, int D_sub,
    const std::vector<int>& bapq_perm, const std::vector<float>& saq_rots,
    std::vector<float>& tmp_bapq, std::vector<float>& out_saq, const float*& q_out)
{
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
            const float* in  = q_out + s * D_sub;
            float*       out = out_saq.data() + s * D_sub;
            for (int j = 0; j < D_sub; ++j) {
                float acc = 0.f;
                for (int k = 0; k < D_sub; ++k) acc += R_T[j * D_sub + k] * in[k];
                out[j] = acc;
            }
        }
        q_out = out_saq.data();
    }
}

inline __attribute__((always_inline)) void emit_sorted_topk(
    std::vector<SearchResult>& final_results,
    int k_out, bool take_sqrt, const std::vector<uint32_t>& id_to_external,
    uint32_t* flat_ids, float* flat_dists)
{
    if (take_sqrt)
        for (auto& r : final_results) r.distance = std::sqrt(std::max(0.f, r.distance));
    if (!id_to_external.empty())
        for (auto& r : final_results)
            if (r.id < id_to_external.size()) r.id = id_to_external[r.id];
    if (flat_ids && flat_dists) {
        const int got = static_cast<int>(final_results.size());
        for (int i = 0; i < got && i < k_out; ++i) {
            flat_ids[i]   = final_results[i].id;
            flat_dists[i] = final_results[i].distance;
        }
        for (int i = got; i < k_out; ++i) {
            flat_ids[i]   = UINT32_MAX;
            flat_dists[i] = std::numeric_limits<float>::max();
        }
    }
}

inline __attribute__((always_inline)) void finalize_topk_results(
    std::vector<SearchResult>& final_results,
    int k_out, bool take_sqrt, const std::vector<uint32_t>& id_to_external,
    uint32_t* flat_ids, float* flat_dists, bool unique_guaranteed = false)
{
    if (k_out <= 0) {
        final_results.clear();
        return;
    }
    size_t out_n = std::min(static_cast<size_t>(k_out), final_results.size());
    auto dist_cmp = [](const SearchResult& a, const SearchResult& b) {
        return a.distance < b.distance;
    };
    std::partial_sort(final_results.begin(), final_results.begin() + out_n,
                      final_results.end(), dist_cmp);
    bool need_dedup = !unique_guaranteed && (out_n > 64);
    if (!unique_guaranteed) {
        for (size_t i = 0; !need_dedup && i < out_n; ++i) {
            for (size_t j = i + 1; j < out_n; ++j) {
                if (final_results[i].id == final_results[j].id) { need_dedup = true; break; }
            }
        }
    }
    if (need_dedup) [[unlikely]] {
        std::sort(final_results.begin(), final_results.end(),
            [](const SearchResult& a, const SearchResult& b) {
                return a.id < b.id || (a.id == b.id && a.distance < b.distance);
            });
        size_t w = 0;
        for (size_t i = 0; i < final_results.size(); ++i) {
            if (w == 0 || final_results[i].id != final_results[w - 1].id)
                final_results[w++] = final_results[i];
        }
        final_results.resize(w);
        out_n = std::min(static_cast<size_t>(k_out), final_results.size());
        std::partial_sort(final_results.begin(), final_results.begin() + out_n,
                          final_results.end(), dist_cmp);
    }
    final_results.resize(out_n);
    emit_sorted_topk(final_results, k_out, take_sqrt, id_to_external, flat_ids, flat_dists);
}

template <int STRIDE>
inline __attribute__((always_inline)) void sq4u_dist_n_ctx(
    const Sq4uEvalCtx<STRIDE>& ec, const uint8_t* __restrict base,
    const uint32_t* __restrict ids, int n, float* __restrict out)
{
    int k = 0;
#if defined(__AVX512BW__) || defined(__AVX2__)
    for (; k + 4 <= n; k += 4) {
        const uint8_t* p4[4] = {
            base + static_cast<size_t>(ids[k])     * static_cast<size_t>(STRIDE),
            base + static_cast<size_t>(ids[k + 1]) * static_cast<size_t>(STRIDE),
            base + static_cast<size_t>(ids[k + 2]) * static_cast<size_t>(STRIDE),
            base + static_cast<size_t>(ids[k + 3]) * static_cast<size_t>(STRIDE)
        };
        _mm_storeu_ps(out + k, ec.eval4(p4, 0));
    }
#endif
    for (; k < n; ++k) {
        const uint8_t* vp = base + static_cast<size_t>(ids[k]) * static_cast<size_t>(STRIDE);
        out[k] = sq4u::dist_from_S(sq4u::S_kernel(vp, ec.uq, STRIDE), ec.qq2, ec.step);
    }
}

template <int STRIDE>
inline __attribute__((always_inline)) void sq4u_score_unvis_lp(
    const Sq4uEvalCtx<STRIDE>& ec,
    const uint32_t* u_ids, const uint8_t* const* u_ptrs, int u_cnt,
    BeamPool& lp)
{
    if (u_cnt <= 0) return;
    int ui = 0;
#if defined(__AVX512BW__) || defined(__AVX2__)
    for (; ui + 8 <= u_cnt; ui += 8) {
        const __m128i s_lo = ec.eval4_ptrs_i32(u_ptrs, ui);
        const __m128i s_hi = ec.eval4_ptrs_i32(u_ptrs, ui + 4);
        insert8_filtered_lp_vec(lp, u_ids + ui, ec.i32_to_dist8(_mm256_set_m128i(s_hi, s_lo)));
    }
    if (ui + 4 <= u_cnt) {
        insert4_filtered_lp_vec(lp, u_ids + ui, ec.eval4(u_ptrs, ui));
        ui += 4;
    }
#endif
    for (; ui < u_cnt; ++ui) {
        lp.insert(u_ids[ui], sq4u::dist_from_S(sq4u::S_kernel(u_ptrs[ui], ec.uq, STRIDE), ec.qq2, ec.step));
    }
}

template <int STRIDE, bool USE_HT = false, bool STREAM_PF = true>
inline __attribute__((always_inline)) uint64_t sq4u_score_coloc_sbv_lp(
    const Sq4uEvalCtx<STRIDE>& ec,
    const uint32_t* u_ids, const uint8_t* u_blk, size_t u_cnt, size_t N,
    BeamPool& lp, VisitedHashTable& vis_ht,
    std::vector<uint64_t>& vis, std::vector<uint64_t>& vis_dirty)
{
    size_t ni = 0;
    uint64_t scored = 0;
    auto check_mark_insert = [&](uint32_t u, float dist) __attribute__((always_inline)) {
        if (u >= N) [[unlikely]] return;
        if constexpr (USE_HT) {
            if (vis_ht.check_and_mark(u)) return;
        } else {
            const uint64_t w = u >> 6;
            const uint64_t bit = 1ULL << (u & 63);
            if (vis[w] & bit) return;
            vis[w] |= bit;
            vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
        }
        lp.insert(u, dist);
    };

    while (ni < u_cnt && lp.size_ < lp.capacity_) {
        const uint32_t u = u_ids[ni];
        if (u < N) [[likely]] {
            bool already = false;
            if constexpr (USE_HT) {
                already = vis_ht.check_and_mark(u);
            } else {
                const uint64_t w = u >> 6;
                const uint64_t bit = 1ULL << (u & 63);
                if (vis[w] & bit) {
                    already = true;
                } else {
                    vis[w] |= bit;
                    vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                }
            }
            if (!already) {
                const uint8_t* vp = u_blk + ni * static_cast<size_t>(STRIDE);
                const float d = sq4u::dist_from_S(sq4u::S_kernel(vp, ec.uq, STRIDE), ec.qq2, ec.step);
                lp.insert(u, d);
                ++scored;
            }
        }
        ++ni;
    }
    if (ni >= u_cnt) return scored;

#if defined(__AVX512BW__) || defined(__AVX2__)
    for (; ni + 8 <= u_cnt; ni += 8) {
        const uint8_t* p = u_blk + ni * static_cast<size_t>(STRIDE);
        if constexpr (STREAM_PF) {
            if (ni + 16 < u_cnt) {
                const uint8_t* pf_p = p + static_cast<size_t>(8) * STRIDE;
                constexpr size_t pf_bytes = (static_cast<size_t>(8) * STRIDE < 512) ? (static_cast<size_t>(8) * STRIDE) : 512;
                for (size_t off = 0; off < pf_bytes; off += 64)
                    __builtin_prefetch(pf_p + off, 0, 1);
            }
        }
        const __m128i s_lo = ec.eval4_contig_i32(p);
        const __m128i s_hi = ec.eval4_contig_i32(p + static_cast<size_t>(4) * STRIDE);
        const __m256 vd8   = ec.i32_to_dist8(_mm256_set_m128i(s_hi, s_lo));
        const __m256 vw8   = _mm256_set1_ps(lp.dists_[lp.size_ - 1]);
        scored += 8;
#if defined(__AVX512VL__)
        int mask = static_cast<int>(_mm256_cmp_ps_mask(vd8, vw8, _CMP_LT_OQ));
#else
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(vd8, vw8, _CMP_LT_OQ));
#endif
        if (!mask) continue;
        alignas(32) float d8[8];
        _mm256_store_ps(d8, vd8);
        while (mask) {
            const int idx = __builtin_ctz(mask);
            mask &= mask - 1;
            const float dist_u = d8[idx];
            if (dist_u >= lp.dists_[lp.size_ - 1]) continue;
            check_mark_insert(u_ids[ni + static_cast<size_t>(idx)], dist_u);
        }
    }
    if (ni + 4 <= u_cnt) {
        const __m128i s4  = ec.eval4_contig_i32(u_blk + ni * static_cast<size_t>(STRIDE));
        const __m128  vd4 = ec.i32_to_dist4(s4);
        const __m128  vw4 = _mm_set1_ps(lp.dists_[lp.size_ - 1]);
#if defined(__AVX512VL__)
        int m4 = static_cast<int>(_mm_cmp_ps_mask(vd4, vw4, _CMP_LT_OQ));
#else
        int m4 = _mm_movemask_ps(_mm_cmp_ps(vd4, vw4, _CMP_LT_OQ));
#endif
        scored += 4;
        if (m4) {
            alignas(16) float d4[4];
            _mm_store_ps(d4, vd4);
            while (m4) {
                const int idx = __builtin_ctz(m4);
                m4 &= m4 - 1;
                const float dist_u = d4[idx];
                if (dist_u >= lp.dists_[lp.size_ - 1]) continue;
                check_mark_insert(u_ids[ni + static_cast<size_t>(idx)], dist_u);
            }
        }
        ni += 4;
    }
#endif
    for (; ni < u_cnt; ++ni) {
        const uint8_t* vp = u_blk + ni * static_cast<size_t>(STRIDE);
        const float d = sq4u::dist_from_S(sq4u::S_kernel(vp, ec.uq, STRIDE), ec.qq2, ec.step);
        ++scored;
        if (d < lp.dists_[lp.size_ - 1]) check_mark_insert(u_ids[ni], d);
    }
    return scored;
}

inline __attribute__((always_inline)) int32_t pdsq8_dot_1x(const uint8_t* p, const int8_t* q_pd_i8, int pd_dmain) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (pd_dmain == 64) {
        return _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(
            _mm512_setzero_si512(),
            _mm512_load_si512(reinterpret_cast<const void*>(p)),
            _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8))));
    }
    __m512i acc = _mm512_setzero_si512();
    for (int off = 0; off < pd_dmain; off += 64) {
        acc = _mm512_dpbusd_epi32(
            acc,
            _mm512_load_si512(reinterpret_cast<const void*>(p + off)),
            _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off)));
    }
    return _mm512_reduce_add_epi32(acc);
#elif defined(__AVX512BW__)
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i acc = _mm512_setzero_si512();
    for (int off = 0; off < pd_dmain; off += 64) {
        const __m512i m = _mm512_maddubs_epi16(
            _mm512_load_si512(reinterpret_cast<const void*>(p + off)),
            _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off)));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(m, ones));
    }
    return _mm512_reduce_add_epi32(acc);
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    for (int off = 0; off < pd_dmain; off += 64) {
        const __m256i m0 = _mm256_maddubs_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(p + off)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off)));
        const __m256i m1 = _mm256_maddubs_epi16(
            _mm256_load_si256(reinterpret_cast<const __m256i*>(p + off + 32)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off + 32)));
        acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_madd_epi16(m0, ones),
                                                     _mm256_madd_epi16(m1, ones)));
    }
    return hsum_i32_avx2(acc);
#else
    int32_t dot = 0;
    for (int j = 0; j < pd_dmain; ++j)
        dot += static_cast<int32_t>(p[j]) * static_cast<int32_t>(q_pd_i8[j]);
    return dot;
#endif
}

inline void pdsq8_eval_4x_ptrs(const uint8_t* p0, const uint8_t* p1,
                               const uint8_t* p2, const uint8_t* p3,
                               const int8_t* q_pd_i8, int pd_dmain,
                               float pdsq8_bias, float pdsq8_scale,
                               float out[4]) {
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
    const __m128i s4 = hsum4_i32_avx512_vec(a0, a1, a2, a3);
    const __m128 vb = _mm_set1_ps(pdsq8_bias);
    const __m128 vs = _mm_set1_ps(pdsq8_scale);
    const __m128 vd = _mm_sub_ps(vb, _mm_mul_ps(vs, _mm_cvtepi32_ps(s4)));
    _mm_storeu_ps(out, vd);
#elif defined(__AVX512BW__)
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    for (int off = 0; off < pd_dmain; off += 64) {
        const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off));
        a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), vq), ones));
        a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), vq), ones));
        a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), vq), ones));
        a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), vq), ones));
    }
    const __m128i s4 = hsum4_i32_avx512_vec(a0, a1, a2, a3);
    const __m128 vb = _mm_set1_ps(pdsq8_bias);
    const __m128 vs = _mm_set1_ps(pdsq8_scale);
    const __m128 vd = _mm_sub_ps(vb, _mm_mul_ps(vs, _mm_cvtepi32_ps(s4)));
    _mm_storeu_ps(out, vd);
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    for (int off = 0; off < pd_dmain; off += 64) {
        const __m256i vq0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off));
        const __m256i vq1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off + 32));
        auto step64 = [&](const uint8_t* ptr, __m256i& acc) __attribute__((always_inline)) {
            const __m256i m0 = _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + off)),      vq0);
            const __m256i m1 = _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(ptr + off + 32)), vq1);
            acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_madd_epi16(m0, ones), _mm256_madd_epi16(m1, ones)));
        };
        step64(p0, a0); step64(p1, a1); step64(p2, a2); step64(p3, a3);
    }
    const __m128i s4 = hsum4_i32_avx2_vec(a0, a1, a2, a3);
    const __m128 vb = _mm_set1_ps(pdsq8_bias);
    const __m128 vs = _mm_set1_ps(pdsq8_scale);
    const __m128 vd = _mm_sub_ps(vb, _mm_mul_ps(vs, _mm_cvtepi32_ps(s4)));
    _mm_storeu_ps(out, vd);
#else
    for (int j = 0; j < 4; ++j) {
        const uint8_t* pj = (j == 0) ? p0 : (j == 1) ? p1 : (j == 2) ? p2 : p3;
        out[j] = pdsq8_bias - pdsq8_scale * static_cast<float>(pdsq8_dot_1x(pj, q_pd_i8, pd_dmain));
    }
#endif
}

inline void pdsq8_eval_8x_ptrs(const uint8_t* p0, const uint8_t* p1,
                               const uint8_t* p2, const uint8_t* p3,
                               const uint8_t* p4, const uint8_t* p5,
                               const uint8_t* p6, const uint8_t* p7,
                               const int8_t* q_pd_i8, int pd_dmain,
                               float pdsq8_bias, float pdsq8_scale,
                               float out[8]) {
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
    const __m256i vs8  = _mm256_set_m128i(s_hi, s_lo);
    const __m256 vb = _mm256_set1_ps(pdsq8_bias);
    const __m256 vs = _mm256_set1_ps(pdsq8_scale);
    const __m256 vd = _mm256_sub_ps(vb, _mm256_mul_ps(vs, _mm256_cvtepi32_ps(vs8)));
    _mm256_storeu_ps(out, vd);
#elif defined(__AVX512BW__)
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
    __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
    for (int off = 0; off < pd_dmain; off += 64) {
        const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + off));
        a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), vq), ones));
        a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), vq), ones));
        a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), vq), ones));
        a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), vq), ones));
        a4 = _mm512_add_epi32(a4, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p4 + off)), vq), ones));
        a5 = _mm512_add_epi32(a5, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p5 + off)), vq), ones));
        a6 = _mm512_add_epi32(a6, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p6 + off)), vq), ones));
        a7 = _mm512_add_epi32(a7, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p7 + off)), vq), ones));
    }
    const __m128i s_lo = hsum4_i32_avx512_vec(a0, a1, a2, a3);
    const __m128i s_hi = hsum4_i32_avx512_vec(a4, a5, a6, a7);
    const __m256i vs8  = _mm256_set_m128i(s_hi, s_lo);
    const __m256 vb = _mm256_set1_ps(pdsq8_bias);
    const __m256 vs = _mm256_set1_ps(pdsq8_scale);
    const __m256 vd = _mm256_sub_ps(vb, _mm256_mul_ps(vs, _mm256_cvtepi32_ps(vs8)));
    _mm256_storeu_ps(out, vd);
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
    __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
    for (int off = 0; off < pd_dmain; off += 32) {
        const __m256i vq = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + off));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + off)), vq), ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + off)), vq), ones));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + off)), vq), ones));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + off)), vq), ones));
        a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p4 + off)), vq), ones));
        a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p5 + off)), vq), ones));
        a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p6 + off)), vq), ones));
        a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p7 + off)), vq), ones));
    }
    const __m128i s_lo = hsum4_i32_avx2_vec(a0, a1, a2, a3);
    const __m128i s_hi = hsum4_i32_avx2_vec(a4, a5, a6, a7);
    const __m256i vs8  = _mm256_set_m128i(s_hi, s_lo);
    const __m256 vb = _mm256_set1_ps(pdsq8_bias);
    const __m256 vs = _mm256_set1_ps(pdsq8_scale);
    const __m256 vd = _mm256_sub_ps(vb, _mm256_mul_ps(vs, _mm256_cvtepi32_ps(vs8)));
    _mm256_storeu_ps(out, vd);
#else
    pdsq8_eval_4x_ptrs(p0, p1, p2, p3, q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out);
    pdsq8_eval_4x_ptrs(p4, p5, p6, p7, q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + 4);
#endif
}

inline bool prepare_pdsq8_query(const float* __restrict q_ptr, int d_act,
                                const float* __restrict pd_lo,
                                const float* __restrict pd_step,
                                int pd_kmax,
                                int8_t* __restrict q_pd_i8,
                                float& out_bias, float& out_scale) {
    alignas(64) float qt[256];
    float q_bias = 0.0f;
    float q_max = 0.0f;
    int j = 0;
#if defined(__AVX512F__)
    {
        __m512 vbias = _mm512_setzero_ps();
        __m512 vmax  = _mm512_setzero_ps();
        for (; j + 16 <= d_act; j += 16) {
            const __m512 vq = _mm512_loadu_ps(q_ptr + j);
            const __m512 vl = _mm512_loadu_ps(pd_lo + j);
            const __m512 vs = _mm512_loadu_ps(pd_step + j);
            vbias = _mm512_fmadd_ps(vq, vl, vbias);
            const __m512 vw = _mm512_mul_ps(vq, vs);
            _mm512_store_ps(qt + j, vw);
            vmax = _mm512_max_ps(vmax, _mm512_abs_ps(vw));
        }
        q_bias += _mm512_reduce_add_ps(vbias);
        q_max = std::max(q_max, _mm512_reduce_max_ps(vmax));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    {
        __m256 vbias = _mm256_setzero_ps();
        __m256 vmax  = _mm256_setzero_ps();
        const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        for (; j + 8 <= d_act; j += 8) {
            const __m256 vq = _mm256_loadu_ps(q_ptr + j);
            const __m256 vl = _mm256_loadu_ps(pd_lo + j);
            const __m256 vs = _mm256_loadu_ps(pd_step + j);
            vbias = _mm256_fmadd_ps(vq, vl, vbias);
            const __m256 vw = _mm256_mul_ps(vq, vs);
            _mm256_store_ps(qt + j, vw);
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(vw, vabs));
        }
        q_bias += hsum_ps_avx2(vbias);
        __m128 mx = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        mx = _mm_max_ps(mx, _mm_movehl_ps(mx, mx));
        mx = _mm_max_ss(mx, _mm_shuffle_ps(mx, mx, 1));
        const float fmx = _mm_cvtss_f32(mx);
        if (fmx > q_max) q_max = fmx;
    }
#endif
    for (; j < d_act; ++j) {
        const float qv = q_ptr[j];
        q_bias += qv * pd_lo[j];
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
            const __m512i vi = _mm512_max_epi32(vlo, _mm512_min_epi32(vhi,
                _mm512_cvtps_epi32(_mm512_roundscale_ps(vw, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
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
            const __m256i vi = _mm256_max_epi32(vlo, _mm256_min_epi32(vhi,
                _mm256_cvtps_epi32(_mm256_round_ps(vw, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
            const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(vi), _mm256_extracti128_si256(vi, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(q_pd_i8 + k), _mm_packs_epi16(p16, p16));
        }
    }
#endif
    for (; k < d_act; ++k) {
        const long qv = std::lround(static_cast<double>(qt[k]) * static_cast<double>(inv_qs));
        q_pd_i8[k] = static_cast<int8_t>(std::clamp<long>(qv, -pd_kmax, pd_kmax));
    }
    out_bias  = 2.0f * (1.0f - q_bias);
    out_scale = 2.0f * (q_max / fkmax);
    return true;
}

template <bool USE_HT>
inline __attribute__((always_inline)) int pdsq8_collect_unvis(
    const uint32_t* __restrict pd_ids, size_t chunk_start, size_t chunk_end,
    size_t N, const uint8_t* __restrict pd_base, int pd_dmain, int pd_cl,
    VisitedHashTable& vis_ht, std::vector<uint64_t>& vis, std::vector<uint64_t>& vis_dirty,
    uint32_t* __restrict unvis_ids, const uint8_t** __restrict unvis_ptrs)
{
    int unvis_cnt = 0;
    for (size_t ni = chunk_start; ni < chunk_end; ++ni) {
        const uint32_t u = pd_ids[ni];
        if (u >= N) [[unlikely]] continue;
        if constexpr (USE_HT) {
            if (vis_ht.check_and_mark(u)) continue;
        } else {
            const uint64_t w = u >> 6;
            const uint64_t bit = 1ULL << (u & 63);
            if (vis[w] & bit) continue;
            vis[w] |= bit;
            vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
        }
        const uint8_t* vp = pd_base + static_cast<size_t>(u) * static_cast<size_t>(pd_dmain);
        for (int cl = 0; cl < pd_cl; ++cl) __builtin_prefetch(vp + 64 * cl, 0, 1);
        unvis_ids[unvis_cnt]  = u;
        unvis_ptrs[unvis_cnt] = vp;
        ++unvis_cnt;
    }
    return unvis_cnt;
}

template <int PD_DMAIN>
inline __attribute__((always_inline)) void pdsq8_score_unvis_fixed(
    const int8_t* q_pd_i8, float pdsq8_bias, float pdsq8_scale,
    const uint32_t* unvis_ids, const uint8_t* const* unvis_ptrs, int unvis_cnt,
    BeamPool& lp)
{
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    constexpr int n64 = PD_DMAIN / 64;
    __m512i vq[n64];
    for (int b = 0; b < n64; ++b)
        vq[b] = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + b * 64));
    auto eval4_i32 = [&](const uint8_t* p0, const uint8_t* p1,
                         const uint8_t* p2, const uint8_t* p3) __attribute__((always_inline)) -> __m128i {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        for (int b = 0; b < n64; ++b) {
            const int off = b * 64;
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), vq[b]);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), vq[b]);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), vq[b]);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), vq[b]);
        }
        return hsum4_i32_avx512_vec(a0, a1, a2, a3);
    };
    auto eval8_i32 = [&](const uint8_t* p0, const uint8_t* p1,
                         const uint8_t* p2, const uint8_t* p3,
                         const uint8_t* p4, const uint8_t* p5,
                         const uint8_t* p6, const uint8_t* p7) __attribute__((always_inline)) -> __m256i {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
        __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
        for (int b = 0; b < n64; ++b) {
            const int off = b * 64;
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), vq[b]);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), vq[b]);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), vq[b]);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), vq[b]);
            a4 = _mm512_dpbusd_epi32(a4, _mm512_load_si512(reinterpret_cast<const void*>(p4 + off)), vq[b]);
            a5 = _mm512_dpbusd_epi32(a5, _mm512_load_si512(reinterpret_cast<const void*>(p5 + off)), vq[b]);
            a6 = _mm512_dpbusd_epi32(a6, _mm512_load_si512(reinterpret_cast<const void*>(p6 + off)), vq[b]);
            a7 = _mm512_dpbusd_epi32(a7, _mm512_load_si512(reinterpret_cast<const void*>(p7 + off)), vq[b]);
        }
        return _mm256_set_m128i(hsum4_i32_avx512_vec(a4, a5, a6, a7),
                                hsum4_i32_avx512_vec(a0, a1, a2, a3));
    };
#elif defined(__AVX512BW__)
    const __m512i ones5 = _mm512_set1_epi16(1);
    constexpr int n64 = PD_DMAIN / 64;
    __m512i vq[n64];
    for (int b = 0; b < n64; ++b)
        vq[b] = _mm512_load_si512(reinterpret_cast<const void*>(q_pd_i8 + b * 64));
    auto eval4_i32 = [&](const uint8_t* p0, const uint8_t* p1,
                         const uint8_t* p2, const uint8_t* p3) __attribute__((always_inline)) -> __m128i {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        for (int b = 0; b < n64; ++b) {
            const int off = b * 64;
            a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), vq[b]), ones5));
            a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), vq[b]), ones5));
            a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), vq[b]), ones5));
            a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), vq[b]), ones5));
        }
        return hsum4_i32_avx512_vec(a0, a1, a2, a3);
    };
    auto eval8_i32 = [&](const uint8_t* p0, const uint8_t* p1,
                         const uint8_t* p2, const uint8_t* p3,
                         const uint8_t* p4, const uint8_t* p5,
                         const uint8_t* p6, const uint8_t* p7) __attribute__((always_inline)) -> __m256i {
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
        __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
        for (int b = 0; b < n64; ++b) {
            const int off = b * 64;
            a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p0 + off)), vq[b]), ones5));
            a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p1 + off)), vq[b]), ones5));
            a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p2 + off)), vq[b]), ones5));
            a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p3 + off)), vq[b]), ones5));
            a4 = _mm512_add_epi32(a4, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p4 + off)), vq[b]), ones5));
            a5 = _mm512_add_epi32(a5, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p5 + off)), vq[b]), ones5));
            a6 = _mm512_add_epi32(a6, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p6 + off)), vq[b]), ones5));
            a7 = _mm512_add_epi32(a7, _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p7 + off)), vq[b]), ones5));
        }
        return _mm256_set_m128i(hsum4_i32_avx512_vec(a4, a5, a6, a7),
                                hsum4_i32_avx512_vec(a0, a1, a2, a3));
    };
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    constexpr int n32 = PD_DMAIN / 32;
    __m256i vq_pinned[n32 <= 4 ? n32 : 1];
    if constexpr (n32 <= 4) {
        for (int b = 0; b < n32; ++b)
            vq_pinned[b] = _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + b * 32));
    }
    auto eval4_i32 = [&](const uint8_t* p0, const uint8_t* p1,
                         const uint8_t* p2, const uint8_t* p3) __attribute__((always_inline)) -> __m128i {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        for (int b = 0; b < n32; ++b) {
            const __m256i vq = (n32 <= 4) ? vq_pinned[b]
                                          : _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + b * 32));
            const int off = b * 32;
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + off)), vq), ones));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + off)), vq), ones));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + off)), vq), ones));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + off)), vq), ones));
        }
        return hsum4_i32_avx2_vec(a0, a1, a2, a3);
    };
    auto eval8_i32 = [&](const uint8_t* p0, const uint8_t* p1,
                         const uint8_t* p2, const uint8_t* p3,
                         const uint8_t* p4, const uint8_t* p5,
                         const uint8_t* p6, const uint8_t* p7) __attribute__((always_inline)) -> __m256i {
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
        __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
        for (int b = 0; b < n32; ++b) {
            const __m256i vq = (n32 <= 4) ? vq_pinned[b]
                                          : _mm256_load_si256(reinterpret_cast<const __m256i*>(q_pd_i8 + b * 32));
            const int off = b * 32;
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + off)), vq), ones));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + off)), vq), ones));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + off)), vq), ones));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + off)), vq), ones));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p4 + off)), vq), ones));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p5 + off)), vq), ones));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p6 + off)), vq), ones));
            a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p7 + off)), vq), ones));
        }
        return _mm256_set_m128i(hsum4_i32_avx2_vec(a4, a5, a6, a7),
                                hsum4_i32_avx2_vec(a0, a1, a2, a3));
    };
#endif
#if defined(__AVX512BW__) || defined(__AVX2__)
    const __m256 vbias8  = _mm256_set1_ps(pdsq8_bias);
    const __m256 vscale8 = _mm256_set1_ps(pdsq8_scale);
    int ui = 0;
    alignas(32) float d8[8];
    for (; ui + 8 <= unvis_cnt; ui += 8) {
        const __m256i vs8 = eval8_i32(unvis_ptrs[ui],     unvis_ptrs[ui + 1],
                                      unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                                      unvis_ptrs[ui + 4], unvis_ptrs[ui + 5],
                                      unvis_ptrs[ui + 6], unvis_ptrs[ui + 7]);
        const __m256 vsum = _mm256_cvtepi32_ps(vs8);
#if defined(__FMA__)
        const __m256 vd8 = _mm256_fnmadd_ps(vscale8, vsum, vbias8);
#else
        const __m256 vd8 = _mm256_sub_ps(vbias8, _mm256_mul_ps(vscale8, vsum));
#endif
        if (lp.size_ >= lp.capacity_) {
            const __m256 vw8 = _mm256_set1_ps(lp.dists_[lp.size_ - 1]);
#if defined(__AVX512F__) && defined(__AVX512VL__)
            int mask = static_cast<int>(_mm256_cmp_ps_mask(vd8, vw8, _CMP_LT_OQ));
#else
            int mask = _mm256_movemask_ps(_mm256_cmp_ps(vd8, vw8, _CMP_LT_OQ));
#endif
            if (!mask) continue;
            _mm256_store_ps(d8, vd8);
            while (mask) {
                const int idx = __builtin_ctz(mask);
                mask &= mask - 1;
                const float dist_u = d8[idx];
                if (dist_u < lp.dists_[lp.size_ - 1])
                    lp.insert(unvis_ids[ui + idx], dist_u);
            }
        } else {
            _mm256_store_ps(d8, vd8);
            lp.insert8(unvis_ids + ui, d8);
        }
    }
    if (ui + 4 <= unvis_cnt) {
        const __m128i s4  = eval4_i32(unvis_ptrs[ui],     unvis_ptrs[ui + 1],
                                      unvis_ptrs[ui + 2], unvis_ptrs[ui + 3]);
        const __m128  vd4 = _mm_sub_ps(_mm256_castps256_ps128(vbias8),
                                       _mm_mul_ps(_mm256_castps256_ps128(vscale8), _mm_cvtepi32_ps(s4)));
        if (lp.size_ >= lp.capacity_) {
            const __m128 vw4 = _mm_set1_ps(lp.dists_[lp.size_ - 1]);
#if defined(__AVX512F__) && defined(__AVX512VL__)
            int m4 = static_cast<int>(_mm_cmp_ps_mask(vd4, vw4, _CMP_LT_OQ));
#else
            int m4 = _mm_movemask_ps(_mm_cmp_ps(vd4, vw4, _CMP_LT_OQ));
#endif
            if (m4) {
                _mm_store_ps(d8, vd4);
                while (m4) {
                    const int idx = __builtin_ctz(m4);
                    m4 &= m4 - 1;
                    const float dist_u = d8[idx];
                    if (dist_u < lp.dists_[lp.size_ - 1])
                        lp.insert(unvis_ids[ui + idx], dist_u);
                }
            }
        } else {
            _mm_store_ps(d8, vd4);
            for (int j = 0; j < 4; ++j) lp.insert(unvis_ids[ui + j], d8[j]);
        }
        ui += 4;
    }
    for (; ui < unvis_cnt; ++ui) {
        const float d = pdsq8_bias - pdsq8_scale * static_cast<float>(
            pdsq8_dot_1x(unvis_ptrs[ui], q_pd_i8, PD_DMAIN));
        lp.insert(unvis_ids[ui], d);
    }
#endif
}

inline __attribute__((always_inline)) void pdsq8_score_unvis_lp(
    int pd_dmain, const int8_t* q_pd_i8, float pdsq8_bias, float pdsq8_scale,
    const uint32_t* unvis_ids, const uint8_t* const* unvis_ptrs, int unvis_cnt,
    BeamPool& lp)
{
#if (defined(__AVX512VNNI__) && defined(__AVX512BW__)) || defined(__AVX2__)
    if (pd_dmain == 64) {
        pdsq8_score_unvis_fixed<64>(q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids, unvis_ptrs, unvis_cnt, lp);
        return;
    }
    if (pd_dmain == 128) {
        pdsq8_score_unvis_fixed<128>(q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids, unvis_ptrs, unvis_cnt, lp);
        return;
    }
    if (pd_dmain == 256) {
        pdsq8_score_unvis_fixed<256>(q_pd_i8, pdsq8_bias, pdsq8_scale, unvis_ids, unvis_ptrs, unvis_cnt, lp);
        return;
    }
#endif
    int ui = 0;
    alignas(32) float d8[8];
    for (; ui + 8 <= unvis_cnt; ui += 8) {
        pdsq8_eval_8x_ptrs(unvis_ptrs[ui],     unvis_ptrs[ui + 1],
                           unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                           unvis_ptrs[ui + 4], unvis_ptrs[ui + 5],
                           unvis_ptrs[ui + 6], unvis_ptrs[ui + 7],
                           q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, d8);
        insert8_filtered_lp(lp, unvis_ids + ui, d8);
    }
    if (ui + 4 <= unvis_cnt) {
        float d4[4];
        pdsq8_eval_4x_ptrs(unvis_ptrs[ui],     unvis_ptrs[ui + 1],
                           unvis_ptrs[ui + 2], unvis_ptrs[ui + 3],
                           q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, d4);
        insert4_filtered_lp(lp, unvis_ids + ui, d4);
        ui += 4;
    }
    for (; ui < unvis_cnt; ++ui) {
        const float d = pdsq8_bias - pdsq8_scale * static_cast<float>(
            pdsq8_dot_1x(unvis_ptrs[ui], q_pd_i8, pd_dmain));
        lp.insert(unvis_ids[ui], d);
    }
}
template <bool EVAL8>
inline __attribute__((always_inline)) HnswUpper::DescendResult pdsq8_descend_upper(
    const HnswUpper& hnsw_upper,
    const std::vector<uint32_t>& entry_points,
    const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& raw_pdsq8_codes,
    const std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& upper_pdsq8_codes,
    size_t N, int pd_dmain, const int8_t* q_pd_i8, float pdsq8_bias, float pdsq8_scale)
{
    const uint8_t* const pd_base = raw_pdsq8_codes.data();
    const int pd_seed_cl = std::min(4, pd_dmain / 64);
    auto alive_id = [&](uint32_t id) __attribute__((always_inline)) { return id < N; };
    auto pd_d1_raw = [&](uint32_t id) __attribute__((always_inline)) -> float {
        if (id < N)
            return pdsq8_bias - pdsq8_scale * static_cast<float>(
                pdsq8_dot_1x(pd_base + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain),
                             q_pd_i8, pd_dmain));
        return std::numeric_limits<float>::infinity();
    };
    const size_t up_pd_bytes = hnsw_upper.hasDense()
        ? hnsw_upper.dense().uid_to_gid.size() * static_cast<size_t>(pd_dmain)
        : 0;
    HnswUpper::DescendResult r;
    if (up_pd_bytes > 0 && up_pd_bytes <= (16ULL << 20) && upper_pdsq8_codes.size() >= up_pd_bytes) {
        const uint8_t* const up_base = upper_pdsq8_codes.data();
        auto pd_d1 = [&](uint32_t uid) __attribute__((always_inline)) -> float {
            return pdsq8_bias - pdsq8_scale * static_cast<float>(
                pdsq8_dot_1x(up_base + static_cast<size_t>(uid) * static_cast<size_t>(pd_dmain),
                             q_pd_i8, pd_dmain));
        };
        auto pf_pd = [&](uint32_t uid) __attribute__((always_inline)) {
            const uint8_t* ptr = up_base + static_cast<size_t>(uid) * static_cast<size_t>(pd_dmain);
            for (int cl = 0; cl < pd_seed_cl; ++cl) __builtin_prefetch(ptr + 64 * cl, 0, 1);
        };
        auto pd_dN = [&](const uint32_t* uids, int cnt, float* out) __attribute__((always_inline)) {
            int k = 0;
            if constexpr (EVAL8) {
                for (; k + 8 <= cnt; k += 8) {
                    pdsq8_eval_8x_ptrs(
                        up_base + static_cast<size_t>(uids[k])     * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 1]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 2]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 3]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 4]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 5]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 6]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 7]) * pd_dmain,
                        q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
                }
                if (k + 4 <= cnt) {
                    pdsq8_eval_4x_ptrs(
                        up_base + static_cast<size_t>(uids[k])     * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 1]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 2]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 3]) * pd_dmain,
                        q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
                    k += 4;
                }
            } else {
                for (; k + 4 <= cnt; k += 4) {
                    pdsq8_eval_4x_ptrs(
                        up_base + static_cast<size_t>(uids[k])     * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 1]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 2]) * pd_dmain,
                        up_base + static_cast<size_t>(uids[k + 3]) * pd_dmain,
                        q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
                }
            }
            for (; k < cnt; ++k) out[k] = pd_d1(uids[k]);
        };
        r = hnsw_upper.descendDenseBatch(pd_d1, pd_dN, pf_pd);
    } else {
        auto pf_pd = [&](uint32_t id) __attribute__((always_inline)) {
            if (id < N) {
                const uint8_t* ptr = pd_base + static_cast<size_t>(id) * static_cast<size_t>(pd_dmain);
                for (int cl = 0; cl < pd_seed_cl; ++cl) __builtin_prefetch(ptr + 64 * cl, 0, 1);
            }
        };
        auto pd_dN = [&](const uint32_t* ids, int cnt, float* out) __attribute__((always_inline)) {
            int k = 0;
            if constexpr (EVAL8) {
                for (; k + 8 <= cnt; k += 8) {
                    pdsq8_eval_8x_ptrs(
                        pd_base + static_cast<size_t>(ids[k])     * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 1]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 2]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 3]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 4]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 5]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 6]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 7]) * pd_dmain,
                        q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
                }
                if (k + 4 <= cnt) {
                    pdsq8_eval_4x_ptrs(
                        pd_base + static_cast<size_t>(ids[k])     * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 1]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 2]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 3]) * pd_dmain,
                        q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
                    k += 4;
                }
            } else {
                for (; k + 4 <= cnt; k += 4) {
                    pdsq8_eval_4x_ptrs(
                        pd_base + static_cast<size_t>(ids[k])     * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 1]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 2]) * pd_dmain,
                        pd_base + static_cast<size_t>(ids[k + 3]) * pd_dmain,
                        q_pd_i8, pd_dmain, pdsq8_bias, pdsq8_scale, out + k);
                }
            }
            for (; k < cnt; ++k) out[k] = pd_d1_raw(ids[k]);
        };
        r = hnsw_upper.descendBatch(pd_d1_raw, pd_dN, pf_pd, alive_id);
    }
    if (r.id == HnswUpper::kNone) {
        float bd = std::numeric_limits<float>::infinity();
        for (uint32_t ep : entry_points) {
            if (ep >= N) continue;
            const float d = pd_d1_raw(ep);
            if (d < bd) { bd = d; r.id = ep; r.dist = d; }
        }
        if (r.id == HnswUpper::kNone && N > 0) { r.id = 0; r.dist = pd_d1_raw(0); }
    }
    return r;
}
}  // namespace detail
using namespace detail;

}  // namespace ArcFlare
