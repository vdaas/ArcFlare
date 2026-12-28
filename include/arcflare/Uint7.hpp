// include/arcflare/Uint7.hpp
// Per-dataset / per-dim affine UINT7 quantization ([0, 127] stored in 64B-aligned uint8_t)
// and exact SIMD L2^2 kernels (AVX-512BW 64B/iter, AVX2 32B/iter, SSE2 16B/iter, scalar).
#pragma once

#include "arcflare/AlignedAlloc.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__) || (defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD))
#include <immintrin.h>
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
#include <arm_neon.h>
#endif

namespace ArcFlare::u7 {

enum class ResidualMode : uint8_t {
    Exact = 0,
    Aligned64 = 1,
    Aligned32 = 2,
    Aligned16 = 3,
};

constexpr int stride_for(int D) noexcept {
    return (D > 0) ? (((D + 63) / 64) * 64) : 0;
}

inline const char* kernel_isa_name() noexcept {
#if defined(__AVX512BW__)
    return "avx512bw";
#elif defined(__AVX2__)
    return "avx2";
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    return "sse2";
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
#if defined(__ARM_FEATURE_DOTPROD)
    return "neon_dotprod";
#else
    return "neon";
#endif
#else
    return "scalar";
#endif
}

namespace detail {

#if defined(__AVX2__) && !defined(__AVX512BW__)
inline __attribute__((always_inline)) uint32_t hsum_u32_avx2(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return static_cast<uint32_t>(_mm_cvtsi128_si32(s));
}
#endif

#if defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD) && !defined(__AVX2__) && !defined(__AVX512BW__)
inline __attribute__((always_inline)) uint32_t hsum_u32_sse2(__m128i v) noexcept {
    __m128i s = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return static_cast<uint32_t>(_mm_cvtsi128_si32(s));
}
#endif

} // namespace detail

inline uint32_t l2_sq_u7_ref(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int D) noexcept {
    uint32_t sum = 0;
    for (int i = 0; i < D; ++i) {
        const int32_t d = static_cast<int32_t>(a[i]) - static_cast<int32_t>(b[i]);
        sum += static_cast<uint32_t>(d * d);
    }
    return sum;
}

template <int STRIDE = 0,
          ResidualMode MODE = (STRIDE > 0 && (STRIDE % 64) == 0 ? ResidualMode::Aligned64 : ResidualMode::Exact)>
inline __attribute__((always_inline)) uint32_t l2_sq_u7_u7_t(const uint8_t* __restrict__ a,
                                                             const uint8_t* __restrict__ b, int D) noexcept {
    const int N = (STRIDE > 0) ? STRIDE : D;
    uint32_t sum = 0;
    int i = 0;

#if defined(__AVX512BW__)
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i acc = _mm512_setzero_si512();
    for (; i + 64 <= N; i += 64) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        // Safe for a, b in [0, 127]: (a - b) in [-127, 127] (never -128), d^2 + d'^2 <= 32258 <= 32767.
        const __m512i d = _mm512_abs_epi8(_mm512_sub_epi8(va, vb));
        const __m512i sq16 = _mm512_maddubs_epi16(d, d);
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(sq16, ones));
    }
    sum = static_cast<uint32_t>(_mm512_reduce_add_epi32(acc));
    if constexpr (MODE != ResidualMode::Aligned64) {
        for (; i < N; ++i) {
            const int32_t d = static_cast<int32_t>(a[i]) - static_cast<int32_t>(b[i]);
            sum += static_cast<uint32_t>(d * d);
        }
    }
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    for (; i + 32 <= N; i += 32) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i d = _mm256_abs_epi8(_mm256_sub_epi8(va, vb));
        const __m256i sq16 = _mm256_maddubs_epi16(d, d);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(sq16, ones));
    }
    sum = detail::hsum_u32_avx2(acc);
    if constexpr (MODE != ResidualMode::Aligned64 && MODE != ResidualMode::Aligned32) {
        for (; i < N; ++i) {
            const int32_t d = static_cast<int32_t>(a[i]) - static_cast<int32_t>(b[i]);
            sum += static_cast<uint32_t>(d * d);
        }
    }
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    const __m128i zero = _mm_setzero_si128();
    __m128i acc = _mm_setzero_si128();
    for (; i + 16 <= N; i += 16) {
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        // SSE2 lacks _mm_abs_epi8 (SSSE3): |a - b| = max_epu8(a, b) - min_epu8(a, b).
        const __m128i d = _mm_sub_epi8(_mm_max_epu8(va, vb), _mm_min_epu8(va, vb));
        const __m128i d_lo = _mm_unpacklo_epi8(d, zero);
        const __m128i d_hi = _mm_unpackhi_epi8(d, zero);
        acc = _mm_add_epi32(acc, _mm_madd_epi16(d_lo, d_lo));
        acc = _mm_add_epi32(acc, _mm_madd_epi16(d_hi, d_hi));
    }
    sum = detail::hsum_u32_sse2(acc);
    if constexpr (MODE == ResidualMode::Exact) {
        for (; i < N; ++i) {
            const int32_t d = static_cast<int32_t>(a[i]) - static_cast<int32_t>(b[i]);
            sum += static_cast<uint32_t>(d * d);
        }
    }
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    uint32x4_t acc = vdupq_n_u32(0);
    for (; i + 16 <= N; i += 16) {
        const uint8x16_t d = vabdq_u8(vld1q_u8(a + i), vld1q_u8(b + i));
#if defined(__ARM_FEATURE_DOTPROD)
        acc = vdotq_u32(acc, d, d);
#else
        acc = vpadalq_u16(acc, vmull_u8(vget_low_u8(d), vget_low_u8(d)));
        acc = vpadalq_u16(acc, vmull_u8(vget_high_u8(d), vget_high_u8(d)));
#endif
    }
    sum = vaddvq_u32(acc);
    if constexpr (MODE == ResidualMode::Exact) {
        for (; i < N; ++i) {
            const int32_t d = static_cast<int32_t>(a[i]) - static_cast<int32_t>(b[i]);
            sum += static_cast<uint32_t>(d * d);
        }
    }
#else
    for (; i < N; ++i) {
        const int32_t d = static_cast<int32_t>(a[i]) - static_cast<int32_t>(b[i]);
        sum += static_cast<uint32_t>(d * d);
    }
#endif
    return sum;
}

inline uint32_t l2_sq_u7_u7(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int D) noexcept {
    return l2_sq_u7_u7_t<0, ResidualMode::Exact>(a, b, D);
}

template <int STRIDE = 0,
          ResidualMode MODE = (STRIDE > 0 && (STRIDE % 64) == 0 ? ResidualMode::Aligned64 : ResidualMode::Exact)>
inline __attribute__((always_inline)) void l2_sq_u7_4x_t(const uint8_t* __restrict__ q, const uint8_t* __restrict__ p0,
                                                         const uint8_t* __restrict__ p1, const uint8_t* __restrict__ p2,
                                                         const uint8_t* __restrict__ p3, int D,
                                                         uint32_t* __restrict__ out4) noexcept {
    const int N = (STRIDE > 0) ? STRIDE : D;
    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;

#if defined(__AVX512BW__)
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512();
    __m512i acc3 = _mm512_setzero_si512();
    for (; i + 64 <= N; i += 64) {
        const __m512i vq = _mm512_loadu_si512(q + i);
        const __m512i d0 = _mm512_abs_epi8(_mm512_sub_epi8(vq, _mm512_loadu_si512(p0 + i)));
        const __m512i d1 = _mm512_abs_epi8(_mm512_sub_epi8(vq, _mm512_loadu_si512(p1 + i)));
        const __m512i d2 = _mm512_abs_epi8(_mm512_sub_epi8(vq, _mm512_loadu_si512(p2 + i)));
        const __m512i d3 = _mm512_abs_epi8(_mm512_sub_epi8(vq, _mm512_loadu_si512(p3 + i)));
        acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(_mm512_maddubs_epi16(d0, d0), ones));
        acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(_mm512_maddubs_epi16(d1, d1), ones));
        acc2 = _mm512_add_epi32(acc2, _mm512_madd_epi16(_mm512_maddubs_epi16(d2, d2), ones));
        acc3 = _mm512_add_epi32(acc3, _mm512_madd_epi16(_mm512_maddubs_epi16(d3, d3), ones));
    }
    s0 = static_cast<uint32_t>(_mm512_reduce_add_epi32(acc0));
    s1 = static_cast<uint32_t>(_mm512_reduce_add_epi32(acc1));
    s2 = static_cast<uint32_t>(_mm512_reduce_add_epi32(acc2));
    s3 = static_cast<uint32_t>(_mm512_reduce_add_epi32(acc3));
    if constexpr (MODE != ResidualMode::Aligned64) {
        for (; i < N; ++i) {
            const int32_t qv = static_cast<int32_t>(q[i]);
            const int32_t d0 = qv - static_cast<int32_t>(p0[i]);
            const int32_t d1 = qv - static_cast<int32_t>(p1[i]);
            const int32_t d2 = qv - static_cast<int32_t>(p2[i]);
            const int32_t d3 = qv - static_cast<int32_t>(p3[i]);
            s0 += static_cast<uint32_t>(d0 * d0);
            s1 += static_cast<uint32_t>(d1 * d1);
            s2 += static_cast<uint32_t>(d2 * d2);
            s3 += static_cast<uint32_t>(d3 * d3);
        }
    }
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();
    for (; i + 32 <= N; i += 32) {
        const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i));
        const __m256i d0 =
            _mm256_abs_epi8(_mm256_sub_epi8(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i))));
        const __m256i d1 =
            _mm256_abs_epi8(_mm256_sub_epi8(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i))));
        const __m256i d2 =
            _mm256_abs_epi8(_mm256_sub_epi8(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + i))));
        const __m256i d3 =
            _mm256_abs_epi8(_mm256_sub_epi8(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + i))));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(d0, d0), ones));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(d1, d1), ones));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(d2, d2), ones));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(d3, d3), ones));
    }
    s0 = detail::hsum_u32_avx2(acc0);
    s1 = detail::hsum_u32_avx2(acc1);
    s2 = detail::hsum_u32_avx2(acc2);
    s3 = detail::hsum_u32_avx2(acc3);
    if constexpr (MODE != ResidualMode::Aligned64 && MODE != ResidualMode::Aligned32) {
        for (; i < N; ++i) {
            const int32_t qv = static_cast<int32_t>(q[i]);
            const int32_t d0 = qv - static_cast<int32_t>(p0[i]);
            const int32_t d1 = qv - static_cast<int32_t>(p1[i]);
            const int32_t d2 = qv - static_cast<int32_t>(p2[i]);
            const int32_t d3 = qv - static_cast<int32_t>(p3[i]);
            s0 += static_cast<uint32_t>(d0 * d0);
            s1 += static_cast<uint32_t>(d1 * d1);
            s2 += static_cast<uint32_t>(d2 * d2);
            s3 += static_cast<uint32_t>(d3 * d3);
        }
    }
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    const __m128i zero = _mm_setzero_si128();
    __m128i acc0 = _mm_setzero_si128();
    __m128i acc1 = _mm_setzero_si128();
    __m128i acc2 = _mm_setzero_si128();
    __m128i acc3 = _mm_setzero_si128();
    for (; i + 16 <= N; i += 16) {
        const __m128i vq = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + i));
        const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i));
        const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i));
        const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i));
        const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i));
        const __m128i d0 = _mm_sub_epi8(_mm_max_epu8(vq, v0), _mm_min_epu8(vq, v0));
        const __m128i d1 = _mm_sub_epi8(_mm_max_epu8(vq, v1), _mm_min_epu8(vq, v1));
        const __m128i d2 = _mm_sub_epi8(_mm_max_epu8(vq, v2), _mm_min_epu8(vq, v2));
        const __m128i d3 = _mm_sub_epi8(_mm_max_epu8(vq, v3), _mm_min_epu8(vq, v3));
        const __m128i d0l = _mm_unpacklo_epi8(d0, zero), d0h = _mm_unpackhi_epi8(d0, zero);
        const __m128i d1l = _mm_unpacklo_epi8(d1, zero), d1h = _mm_unpackhi_epi8(d1, zero);
        const __m128i d2l = _mm_unpacklo_epi8(d2, zero), d2h = _mm_unpackhi_epi8(d2, zero);
        const __m128i d3l = _mm_unpacklo_epi8(d3, zero), d3h = _mm_unpackhi_epi8(d3, zero);
        acc0 = _mm_add_epi32(acc0, _mm_add_epi32(_mm_madd_epi16(d0l, d0l), _mm_madd_epi16(d0h, d0h)));
        acc1 = _mm_add_epi32(acc1, _mm_add_epi32(_mm_madd_epi16(d1l, d1l), _mm_madd_epi16(d1h, d1h)));
        acc2 = _mm_add_epi32(acc2, _mm_add_epi32(_mm_madd_epi16(d2l, d2l), _mm_madd_epi16(d2h, d2h)));
        acc3 = _mm_add_epi32(acc3, _mm_add_epi32(_mm_madd_epi16(d3l, d3l), _mm_madd_epi16(d3h, d3h)));
    }
    s0 = detail::hsum_u32_sse2(acc0);
    s1 = detail::hsum_u32_sse2(acc1);
    s2 = detail::hsum_u32_sse2(acc2);
    s3 = detail::hsum_u32_sse2(acc3);
    if constexpr (MODE == ResidualMode::Exact) {
        for (; i < N; ++i) {
            const int32_t qv = static_cast<int32_t>(q[i]);
            const int32_t d0 = qv - static_cast<int32_t>(p0[i]);
            const int32_t d1 = qv - static_cast<int32_t>(p1[i]);
            const int32_t d2 = qv - static_cast<int32_t>(p2[i]);
            const int32_t d3 = qv - static_cast<int32_t>(p3[i]);
            s0 += static_cast<uint32_t>(d0 * d0);
            s1 += static_cast<uint32_t>(d1 * d1);
            s2 += static_cast<uint32_t>(d2 * d2);
            s3 += static_cast<uint32_t>(d3 * d3);
        }
    }
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    uint32x4_t acc0 = vdupq_n_u32(0), acc1 = vdupq_n_u32(0);
    uint32x4_t acc2 = vdupq_n_u32(0), acc3 = vdupq_n_u32(0);
    for (; i + 16 <= N; i += 16) {
        const uint8x16_t vq = vld1q_u8(q + i);
        const uint8x16_t d0 = vabdq_u8(vq, vld1q_u8(p0 + i));
        const uint8x16_t d1 = vabdq_u8(vq, vld1q_u8(p1 + i));
        const uint8x16_t d2 = vabdq_u8(vq, vld1q_u8(p2 + i));
        const uint8x16_t d3 = vabdq_u8(vq, vld1q_u8(p3 + i));
#if defined(__ARM_FEATURE_DOTPROD)
        acc0 = vdotq_u32(acc0, d0, d0);
        acc1 = vdotq_u32(acc1, d1, d1);
        acc2 = vdotq_u32(acc2, d2, d2);
        acc3 = vdotq_u32(acc3, d3, d3);
#else
        acc0 = vpadalq_u16(acc0, vmull_u8(vget_low_u8(d0), vget_low_u8(d0)));
        acc0 = vpadalq_u16(acc0, vmull_u8(vget_high_u8(d0), vget_high_u8(d0)));
        acc1 = vpadalq_u16(acc1, vmull_u8(vget_low_u8(d1), vget_low_u8(d1)));
        acc1 = vpadalq_u16(acc1, vmull_u8(vget_high_u8(d1), vget_high_u8(d1)));
        acc2 = vpadalq_u16(acc2, vmull_u8(vget_low_u8(d2), vget_low_u8(d2)));
        acc2 = vpadalq_u16(acc2, vmull_u8(vget_high_u8(d2), vget_high_u8(d2)));
        acc3 = vpadalq_u16(acc3, vmull_u8(vget_low_u8(d3), vget_low_u8(d3)));
        acc3 = vpadalq_u16(acc3, vmull_u8(vget_high_u8(d3), vget_high_u8(d3)));
#endif
    }
    s0 = vaddvq_u32(acc0);
    s1 = vaddvq_u32(acc1);
    s2 = vaddvq_u32(acc2);
    s3 = vaddvq_u32(acc3);
    if constexpr (MODE == ResidualMode::Exact) {
        for (; i < N; ++i) {
            const int32_t qv = static_cast<int32_t>(q[i]);
            const int32_t d0 = qv - static_cast<int32_t>(p0[i]);
            const int32_t d1 = qv - static_cast<int32_t>(p1[i]);
            const int32_t d2 = qv - static_cast<int32_t>(p2[i]);
            const int32_t d3 = qv - static_cast<int32_t>(p3[i]);
            s0 += static_cast<uint32_t>(d0 * d0);
            s1 += static_cast<uint32_t>(d1 * d1);
            s2 += static_cast<uint32_t>(d2 * d2);
            s3 += static_cast<uint32_t>(d3 * d3);
        }
    }
#else
    for (; i < N; ++i) {
        const int32_t qv = static_cast<int32_t>(q[i]);
        const int32_t d0 = qv - static_cast<int32_t>(p0[i]);
        const int32_t d1 = qv - static_cast<int32_t>(p1[i]);
        const int32_t d2 = qv - static_cast<int32_t>(p2[i]);
        const int32_t d3 = qv - static_cast<int32_t>(p3[i]);
        s0 += static_cast<uint32_t>(d0 * d0);
        s1 += static_cast<uint32_t>(d1 * d1);
        s2 += static_cast<uint32_t>(d2 * d2);
        s3 += static_cast<uint32_t>(d3 * d3);
    }
#endif
    out4[0] = s0;
    out4[1] = s1;
    out4[2] = s2;
    out4[3] = s3;
}

inline void l2_sq_u7_4x(const uint8_t* __restrict__ q, const uint8_t* __restrict__ p0, const uint8_t* __restrict__ p1,
                        const uint8_t* __restrict__ p2, const uint8_t* __restrict__ p3, int D,
                        uint32_t* __restrict__ out4) noexcept {
    l2_sq_u7_4x_t<0, ResidualMode::Exact>(q, p0, p1, p2, p3, D, out4);
}

inline void quantize_u7_per_dim(const float* __restrict__ src, int D, int stride, const float* __restrict__ lo,
                                const float* __restrict__ inv_scale, uint8_t* __restrict__ dst) noexcept {
    int j = 0;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i v127 = _mm512_set1_epi32(127);
    for (; j + 16 <= D; j += 16) {
        const __m512 v = _mm512_loadu_ps(src + j);
        const __m512 scaled = _mm512_mul_ps(_mm512_sub_ps(v, _mm512_loadu_ps(lo + j)), _mm512_loadu_ps(inv_scale + j));
        __m512i qi = _mm512_cvtps_epi32(scaled);
        qi = _mm512_min_epi32(v127, _mm512_max_epi32(vzero, qi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + j), _mm512_cvtusepi32_epi8(qi));
    }
#elif defined(__AVX2__)
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i v127 = _mm256_set1_epi32(127);
    for (; j + 8 <= D; j += 8) {
        const __m256 v = _mm256_loadu_ps(src + j);
        const __m256 scaled = _mm256_mul_ps(_mm256_sub_ps(v, _mm256_loadu_ps(lo + j)), _mm256_loadu_ps(inv_scale + j));
        __m256i qi = _mm256_cvtps_epi32(scaled);
        qi = _mm256_min_epi32(v127, _mm256_max_epi32(vzero, qi));
        const __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
        const __m128i p8 = _mm_packus_epi16(p16, p16);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + j), p8);
    }
#endif
    for (; j < D; ++j) {
        const int q = static_cast<int>(std::lround((src[j] - lo[j]) * inv_scale[j]));
        dst[j] = static_cast<uint8_t>(std::clamp(q, 0, 127));
    }
    if (stride > D) {
        std::memset(dst + D, 0, static_cast<size_t>(stride - D));
    }
}

inline void quantize_u7_per_dataset(const float* __restrict__ src, int D, int stride, float lo, float inv_scale,
                                    uint8_t* __restrict__ dst) noexcept {
    int j = 0;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512 vlo = _mm512_set1_ps(lo);
    const __m512 vinv = _mm512_set1_ps(inv_scale);
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i v127 = _mm512_set1_epi32(127);
    for (; j + 16 <= D; j += 16) {
        const __m512 scaled = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(src + j), vlo), vinv);
        __m512i qi = _mm512_cvtps_epi32(scaled);
        qi = _mm512_min_epi32(v127, _mm512_max_epi32(vzero, qi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + j), _mm512_cvtusepi32_epi8(qi));
    }
#elif defined(__AVX2__)
    const __m256 vlo = _mm256_set1_ps(lo);
    const __m256 vinv = _mm256_set1_ps(inv_scale);
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i v127 = _mm256_set1_epi32(127);
    for (; j + 8 <= D; j += 8) {
        const __m256 scaled = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(src + j), vlo), vinv);
        __m256i qi = _mm256_cvtps_epi32(scaled);
        qi = _mm256_min_epi32(v127, _mm256_max_epi32(vzero, qi));
        const __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
        const __m128i p8 = _mm_packus_epi16(p16, p16);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + j), p8);
    }
#endif
    for (; j < D; ++j) {
        const int q = static_cast<int>(std::lround((src[j] - lo) * inv_scale));
        dst[j] = static_cast<uint8_t>(std::clamp(q, 0, 127));
    }
    if (stride > D) {
        std::memset(dst + D, 0, static_cast<size_t>(stride - D));
    }
}

inline void fit_u7_per_dim(const float* data, size_t n, int D, std::vector<float>& out_min,
                           std::vector<float>& out_scale, std::vector<float>& out_inv_scale) {
    out_min.assign(static_cast<size_t>(D), std::numeric_limits<float>::max());
    out_scale.assign(static_cast<size_t>(D), 0.0f);
    out_inv_scale.assign(static_cast<size_t>(D), 0.0f);
    if (n == 0 || D <= 0) return;

    std::vector<float> hi(static_cast<size_t>(D), std::numeric_limits<float>::lowest());
    for (size_t i = 0; i < n; ++i) {
        const float* row = data + i * static_cast<size_t>(D);
        for (int j = 0; j < D; ++j) {
            if (row[j] < out_min[j]) out_min[j] = row[j];
            if (row[j] > hi[j]) hi[j] = row[j];
        }
    }
    for (int j = 0; j < D; ++j) {
        const float span = hi[j] - out_min[j];
        if (span > 0.0f) {
            out_scale[j] = span / 127.0f;
            out_inv_scale[j] = 127.0f / span;
        } else {
            out_scale[j] = 0.0f;
            out_inv_scale[j] = 0.0f;
        }
    }
}

inline void encode_u7_dataset_per_dim(const float* data, size_t n, int D, int stride, const float* lo,
                                      const float* inv_scale,
                                      std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& out_codes) {
    out_codes.assign(n * static_cast<size_t>(stride), uint8_t(0));
    for (size_t i = 0; i < n; ++i) {
        quantize_u7_per_dim(data + i * static_cast<size_t>(D), D, stride, lo, inv_scale,
                            out_codes.data() + i * static_cast<size_t>(stride));
    }
}

} // namespace ArcFlare::u7

namespace ArcFlare {

class SoAGraph;
struct HnswUpper;
class QuantizedMedoidRouter;
struct SearchParameters;
struct SearchContext;

namespace detail {

struct Uint7IndexView {
    SoAGraph* graph = nullptr;
    const HnswUpper* hnsw_upper = nullptr;
    const QuantizedMedoidRouter* medoid_router = nullptr;
    const uint8_t* uint7_codes = nullptr;
    const float* uint7_min = nullptr;
    const float* uint7_inv_scale = nullptr;
    const uint16_t* raw_flat = nullptr;
    size_t raw_flat_size = 0;
    const uint32_t* entry_points = nullptr;
    size_t n_entry_points = 0;
    const uint32_t* id_to_external = nullptr;
    size_t n_id_to_external = 0;
    int prop_dim = 0;
    int uint7_stride = 0;
    bool is_angular = false;
    bool is_inner_product = false;
    int n_threads_default = 0;
    const void* fallback_ctx = nullptr;
    float (*fallback_exact)(const void* ctx, const float* q_ptr, uint32_t id) noexcept = nullptr;
};

void searchUint7(const Uint7IndexView& view, const float* query, int dim, const SearchParameters& params,
                 SearchContext& ctx, uint32_t* out_ids, float* out_dists);

void searchBatchUint7(const Uint7IndexView& view, const float* queries, int nq, int dim, const SearchParameters& params,
                      int n_threads, uint32_t* out_ids, float* out_dists);

} // namespace detail
} // namespace ArcFlare
