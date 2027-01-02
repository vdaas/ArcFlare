// include/arcflare/HammingSIMD.hpp
// Exact bitwise Hamming distance kernels for packed binary vectors (uint64_t words).
// Tail bytes beyond num_bytes in the final word MUST be zero-padded by the caller.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
#include <emmintrin.h>
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
#include <arm_neon.h>
#elif defined(__wasm_simd128__) && !defined(ARCFLARE_DISABLE_SIMD)
#include <wasm_simd128.h>
#endif

namespace ArcFlare {

namespace detail {

inline uint32_t hamming_scalar_tail(const uint64_t* __restrict__ a, const uint64_t* __restrict__ b, size_t start,
                                    size_t words) noexcept {
    uint64_t total = 0;
    for (size_t i = start; i < words; ++i) {
        total += static_cast<uint64_t>(std::popcount(a[i] ^ b[i]));
    }
    return static_cast<uint32_t>(total);
}

#if defined(__AVX2__) && !(defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__))
// Harley-Seal / PSHUFB nibble-LUT popcount for large word counts on AVX2.
inline uint32_t hamming_avx2_lut(const uint64_t* __restrict__ a, const uint64_t* __restrict__ b,
                                 size_t words) noexcept {
    const __m256i lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2,
                                         2, 3, 2, 3, 3, 4);
    const __m256i low_mask = _mm256_set1_epi8(0x0f);
    __m256i total = _mm256_setzero_si256();
    size_t i = 0;
    while (i + 4 <= words) {
        __m256i local = _mm256_setzero_si256();
        // Accumulate up to 8 iterations (max byte sum 8*8 = 64 < 255) before sad_epu8.
        for (int k = 0; k < 8 && i + 4 <= words; ++k, i += 4) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            const __m256i x = _mm256_xor_si256(va, vb);
            const __m256i lo = _mm256_and_si256(x, low_mask);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), low_mask);
            const __m256i p = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
            local = _mm256_add_epi8(local, p);
        }
        total = _mm256_add_epi64(total, _mm256_sad_epu8(local, _mm256_setzero_si256()));
    }
    const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(total), _mm256_extracti128_si256(total, 1));
    uint64_t sum = static_cast<uint64_t>(_mm_cvtsi128_si64(s2)) +
                   static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(s2, s2)));
    for (; i < words; ++i) {
        sum += static_cast<uint64_t>(std::popcount(a[i] ^ b[i]));
    }
    return static_cast<uint32_t>(sum);
}
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD) && !(defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__))
// 128-bit XOR + 64-bit lane popcount fallback for SSE2 targets without AVX2/VPOPCNTDQ.
inline uint32_t hamming_sse2(const uint64_t* __restrict__ a, const uint64_t* __restrict__ b, size_t words) noexcept {
    uint64_t sum0 = 0, sum1 = 0;
    size_t i = 0;
    for (; i + 4 <= words; i += 4) {
        const __m128i x0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        const __m128i x1 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 2)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 2)));
        sum0 +=
            static_cast<uint64_t>(std::popcount(static_cast<uint64_t>(_mm_cvtsi128_si64(x0)))) +
            static_cast<uint64_t>(std::popcount(static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(x0, x0)))));
        sum1 +=
            static_cast<uint64_t>(std::popcount(static_cast<uint64_t>(_mm_cvtsi128_si64(x1)))) +
            static_cast<uint64_t>(std::popcount(static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(x1, x1)))));
    }
    if (i + 2 <= words) {
        const __m128i x = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)),
                                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        sum0 +=
            static_cast<uint64_t>(std::popcount(static_cast<uint64_t>(_mm_cvtsi128_si64(x)))) +
            static_cast<uint64_t>(std::popcount(static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(x, x)))));
        i += 2;
    }
    uint64_t total = sum0 + sum1;
    for (; i < words; ++i) {
        total += static_cast<uint64_t>(std::popcount(a[i] ^ b[i]));
    }
    return static_cast<uint32_t>(total);
}
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
inline uint32_t hamming_neon(const uint64_t* __restrict__ a, const uint64_t* __restrict__ b, size_t words) noexcept {
    const uint8_t* __restrict__ pa = reinterpret_cast<const uint8_t*>(a);
    const uint8_t* __restrict__ pb = reinterpret_cast<const uint8_t*>(b);
    const size_t nbytes = words * sizeof(uint64_t);
    uint32x4_t acc32 = vdupq_n_u32(0);
    size_t i = 0;
    for (; i + 64 <= nbytes; i += 64) {
        const uint8x16_t c0 = vcntq_u8(veorq_u8(vld1q_u8(pa + i), vld1q_u8(pb + i)));
        const uint8x16_t c1 = vcntq_u8(veorq_u8(vld1q_u8(pa + i + 16), vld1q_u8(pb + i + 16)));
        const uint8x16_t c2 = vcntq_u8(veorq_u8(vld1q_u8(pa + i + 32), vld1q_u8(pb + i + 32)));
        const uint8x16_t c3 = vcntq_u8(veorq_u8(vld1q_u8(pa + i + 48), vld1q_u8(pb + i + 48)));
        uint16x8_t s16 = vpaddlq_u8(c0);
        s16 = vpadalq_u8(s16, c1);
        s16 = vpadalq_u8(s16, c2);
        s16 = vpadalq_u8(s16, c3);
        acc32 = vpadalq_u16(acc32, s16);
    }
    for (; i + 16 <= nbytes; i += 16) {
        const uint8x16_t c = vcntq_u8(veorq_u8(vld1q_u8(pa + i), vld1q_u8(pb + i)));
        acc32 = vpadalq_u16(acc32, vpaddlq_u8(c));
    }
    uint32_t total = vaddvq_u32(acc32);
    for (size_t w = i / sizeof(uint64_t); w < words; ++w) {
        total += static_cast<uint32_t>(std::popcount(a[w] ^ b[w]));
    }
    return total;
}
#elif defined(__wasm_simd128__) && !defined(ARCFLARE_DISABLE_SIMD)
inline uint32_t hamming_wasm_simd128(const uint64_t* __restrict__ a, const uint64_t* __restrict__ b,
                                     size_t words) noexcept {
    const uint8_t* __restrict__ pa = reinterpret_cast<const uint8_t*>(a);
    const uint8_t* __restrict__ pb = reinterpret_cast<const uint8_t*>(b);
    const size_t nbytes = words * sizeof(uint64_t);
    v128_t acc32 = wasm_i32x4_splat(0);
    size_t i = 0;
    for (; i + 64 <= nbytes; i += 64) {
        const v128_t c0 = wasm_i8x16_popcnt(wasm_v128_xor(wasm_v128_load(pa + i), wasm_v128_load(pb + i)));
        const v128_t c1 = wasm_i8x16_popcnt(wasm_v128_xor(wasm_v128_load(pa + i + 16), wasm_v128_load(pb + i + 16)));
        const v128_t c2 = wasm_i8x16_popcnt(wasm_v128_xor(wasm_v128_load(pa + i + 32), wasm_v128_load(pb + i + 32)));
        const v128_t c3 = wasm_i8x16_popcnt(wasm_v128_xor(wasm_v128_load(pa + i + 48), wasm_v128_load(pb + i + 48)));
        const v128_t s16 =
            wasm_i16x8_add(wasm_i16x8_add(wasm_u16x8_extadd_pairwise_u8x16(c0), wasm_u16x8_extadd_pairwise_u8x16(c1)),
                           wasm_i16x8_add(wasm_u16x8_extadd_pairwise_u8x16(c2), wasm_u16x8_extadd_pairwise_u8x16(c3)));
        acc32 = wasm_i32x4_add(acc32, wasm_u32x4_extadd_pairwise_u16x8(s16));
    }
    for (; i + 16 <= nbytes; i += 16) {
        const v128_t c = wasm_i8x16_popcnt(wasm_v128_xor(wasm_v128_load(pa + i), wasm_v128_load(pb + i)));
        acc32 = wasm_i32x4_add(acc32, wasm_u32x4_extadd_pairwise_u16x8(wasm_u16x8_extadd_pairwise_u8x16(c)));
    }
    uint32_t total = static_cast<uint32_t>(wasm_i32x4_extract_lane(acc32, 0)) +
                     static_cast<uint32_t>(wasm_i32x4_extract_lane(acc32, 1)) +
                     static_cast<uint32_t>(wasm_i32x4_extract_lane(acc32, 2)) +
                     static_cast<uint32_t>(wasm_i32x4_extract_lane(acc32, 3));
    for (size_t w = i / sizeof(uint64_t); w < words; ++w) {
        total += static_cast<uint32_t>(std::popcount(a[w] ^ b[w]));
    }
    return total;
}
#endif

} // namespace detail

#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)

namespace detail {

inline __m128i hsum4_u64_avx512_to_i32(__m512i a0, __m512i a1, __m512i a2, __m512i a3) noexcept {
    const __m256i b0 = _mm256_add_epi64(_mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1));
    const __m256i b1 = _mm256_add_epi64(_mm512_castsi512_si256(a1), _mm512_extracti64x4_epi64(a1, 1));
    const __m256i b2 = _mm256_add_epi64(_mm512_castsi512_si256(a2), _mm512_extracti64x4_epi64(a2, 1));
    const __m256i b3 = _mm256_add_epi64(_mm512_castsi512_si256(a3), _mm512_extracti64x4_epi64(a3, 1));
    const __m256i t01 = _mm256_add_epi64(_mm256_unpacklo_epi64(b0, b1), _mm256_unpackhi_epi64(b0, b1));
    const __m256i t23 = _mm256_add_epi64(_mm256_unpacklo_epi64(b2, b3), _mm256_unpackhi_epi64(b2, b3));
    const __m128i s01 = _mm_add_epi64(_mm256_castsi256_si128(t01), _mm256_extracti128_si256(t01, 1));
    const __m128i s23 = _mm_add_epi64(_mm256_castsi256_si128(t23), _mm256_extracti128_si256(t23, 1));
#if defined(__AVX512VL__)
    return _mm256_cvtepi64_epi32(_mm256_set_m128i(s23, s01));
#else
    return _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(s01), _mm_castsi128_ps(s23), _MM_SHUFFLE(2, 0, 2, 0)));
#endif
}

} // namespace detail

inline uint32_t hammingDist(const uint64_t* __restrict__ a, const uint64_t* __restrict__ b, size_t words) noexcept {
    if (words == 8) {
        const __m512i va = _mm512_loadu_si512(a);
        const __m512i vb = _mm512_loadu_si512(b);
        return static_cast<uint32_t>(_mm512_reduce_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(va, vb))));
    }
#if defined(__AVX512VL__)
    if (words == 12) {
        const __m512i va0 = _mm512_loadu_si512(a);
        const __m512i vb0 = _mm512_loadu_si512(b);
        const __m512i p0 = _mm512_popcnt_epi64(_mm512_xor_si512(va0, vb0));
        const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 8));
        const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 8));
        const __m256i p1 = _mm256_popcnt_epi64(_mm256_xor_si256(va1, vb1));
        const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
        const uint64_t hi = static_cast<uint64_t>(_mm_cvtsi128_si64(s2)) +
                            static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(s2, s2)));
        return static_cast<uint32_t>(static_cast<uint64_t>(_mm512_reduce_add_epi64(p0)) + hi);
    }
#endif
    if (words == 16) {
        const __m512i p0 = _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512(a), _mm512_loadu_si512(b)));
        const __m512i p1 = _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512(a + 8), _mm512_loadu_si512(b + 8)));
        return static_cast<uint32_t>(_mm512_reduce_add_epi64(_mm512_add_epi64(p0, p1)));
    }
    __m512i acc = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 8 <= words; i += 8) {
        const __m512i va = _mm512_loadu_si512(a + i);
        const __m512i vb = _mm512_loadu_si512(b + i);
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(va, vb)));
    }
    uint64_t total = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc));
#if defined(__AVX512VL__)
    if (i + 4 <= words) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i pop = _mm256_popcnt_epi64(_mm256_xor_si256(va, vb));
        const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(pop), _mm256_extracti128_si256(pop, 1));
        total += static_cast<uint64_t>(_mm_cvtsi128_si64(s2)) +
                 static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(s2, s2)));
        i += 4;
    }
#endif
    return static_cast<uint32_t>(total) + detail::hamming_scalar_tail(a, b, i, words);
}

inline __m128i hammingDist4x_i32(const uint64_t* __restrict__ q, const uint64_t* __restrict__ v0,
                                 const uint64_t* __restrict__ v1, const uint64_t* __restrict__ v2,
                                 const uint64_t* __restrict__ v3, size_t words) noexcept {
    if (words == 8) {
        const __m512i vq = _mm512_loadu_si512(q);
        const __m512i a0 = _mm512_popcnt_epi64(_mm512_xor_si512(vq, _mm512_loadu_si512(v0)));
        const __m512i a1 = _mm512_popcnt_epi64(_mm512_xor_si512(vq, _mm512_loadu_si512(v1)));
        const __m512i a2 = _mm512_popcnt_epi64(_mm512_xor_si512(vq, _mm512_loadu_si512(v2)));
        const __m512i a3 = _mm512_popcnt_epi64(_mm512_xor_si512(vq, _mm512_loadu_si512(v3)));
        return detail::hsum4_u64_avx512_to_i32(a0, a1, a2, a3);
    }
#if defined(__AVX512VL__)
    if (words == 12) {
        const __m512i vq0 = _mm512_loadu_si512(q);
        const __m256i vq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 8));
        auto eval12 = [&](const uint64_t* vp) noexcept -> __m512i {
            const __m512i p0 = _mm512_popcnt_epi64(_mm512_xor_si512(vq0, _mm512_loadu_si512(vp)));
            const __m256i p1 = _mm256_popcnt_epi64(
                _mm256_xor_si256(vq1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + 8))));
            return _mm512_add_epi64(p0, _mm512_zextsi256_si512(p1));
        };
        return detail::hsum4_u64_avx512_to_i32(eval12(v0), eval12(v1), eval12(v2), eval12(v3));
    }
#endif
    if (words == 16) {
        const __m512i vq0 = _mm512_loadu_si512(q);
        const __m512i vq1 = _mm512_loadu_si512(q + 8);
        const __m512i a0 = _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(vq0, _mm512_loadu_si512(v0))),
                                            _mm512_popcnt_epi64(_mm512_xor_si512(vq1, _mm512_loadu_si512(v0 + 8))));
        const __m512i a1 = _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(vq0, _mm512_loadu_si512(v1))),
                                            _mm512_popcnt_epi64(_mm512_xor_si512(vq1, _mm512_loadu_si512(v1 + 8))));
        const __m512i a2 = _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(vq0, _mm512_loadu_si512(v2))),
                                            _mm512_popcnt_epi64(_mm512_xor_si512(vq1, _mm512_loadu_si512(v2 + 8))));
        const __m512i a3 = _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(vq0, _mm512_loadu_si512(v3))),
                                            _mm512_popcnt_epi64(_mm512_xor_si512(vq1, _mm512_loadu_si512(v3 + 8))));
        return detail::hsum4_u64_avx512_to_i32(a0, a1, a2, a3);
    }
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512();
    __m512i acc3 = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 8 <= words; i += 8) {
        const __m512i vq = _mm512_loadu_si512(q + i);
        acc0 = _mm512_add_epi64(acc0, _mm512_popcnt_epi64(_mm512_xor_si512(vq, _mm512_loadu_si512(v0 + i))));
        acc1 = _mm512_add_epi64(acc1, _mm512_popcnt_epi64(_mm512_xor_si512(vq, _mm512_loadu_si512(v1 + i))));
        acc2 = _mm512_add_epi64(acc2, _mm512_popcnt_epi64(_mm512_xor_si512(vq, _mm512_loadu_si512(v2 + i))));
        acc3 = _mm512_add_epi64(acc3, _mm512_popcnt_epi64(_mm512_xor_si512(vq, _mm512_loadu_si512(v3 + i))));
    }
#if defined(__AVX512VL__)
    if (i + 4 <= words) {
        const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i));
        acc0 = _mm512_add_epi64(acc0, _mm512_zextsi256_si512(_mm256_popcnt_epi64(_mm256_xor_si256(
                                          vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v0 + i))))));
        acc1 = _mm512_add_epi64(acc1, _mm512_zextsi256_si512(_mm256_popcnt_epi64(_mm256_xor_si256(
                                          vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v1 + i))))));
        acc2 = _mm512_add_epi64(acc2, _mm512_zextsi256_si512(_mm256_popcnt_epi64(_mm256_xor_si256(
                                          vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v2 + i))))));
        acc3 = _mm512_add_epi64(acc3, _mm512_zextsi256_si512(_mm256_popcnt_epi64(_mm256_xor_si256(
                                          vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v3 + i))))));
        i += 4;
    }
#endif
    __m128i res = detail::hsum4_u64_avx512_to_i32(acc0, acc1, acc2, acc3);
    if (i < words) {
        uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (; i < words; ++i) {
            const uint64_t qw = q[i];
            t0 += static_cast<uint32_t>(std::popcount(qw ^ v0[i]));
            t1 += static_cast<uint32_t>(std::popcount(qw ^ v1[i]));
            t2 += static_cast<uint32_t>(std::popcount(qw ^ v2[i]));
            t3 += static_cast<uint32_t>(std::popcount(qw ^ v3[i]));
        }
        res = _mm_add_epi32(res, _mm_setr_epi32(static_cast<int32_t>(t0), static_cast<int32_t>(t1),
                                                static_cast<int32_t>(t2), static_cast<int32_t>(t3)));
    }
    return res;
}

inline void hammingDist4x(const uint64_t* __restrict__ q, const uint64_t* __restrict__ v0,
                          const uint64_t* __restrict__ v1, const uint64_t* __restrict__ v2,
                          const uint64_t* __restrict__ v3, size_t words, uint32_t out[4]) noexcept {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), hammingDist4x_i32(q, v0, v1, v2, v3, words));
}

inline __m256i hammingDist8x_i32(const uint64_t* __restrict__ q, const uint64_t* __restrict__ v0,
                                 const uint64_t* __restrict__ v1, const uint64_t* __restrict__ v2,
                                 const uint64_t* __restrict__ v3, const uint64_t* __restrict__ v4,
                                 const uint64_t* __restrict__ v5, const uint64_t* __restrict__ v6,
                                 const uint64_t* __restrict__ v7, size_t words) noexcept {
    const __m128i lo = hammingDist4x_i32(q, v0, v1, v2, v3, words);
    const __m128i hi = hammingDist4x_i32(q, v4, v5, v6, v7, words);
    return _mm256_set_m128i(hi, lo);
}

inline void hammingDist8x(const uint64_t* __restrict__ q, const uint64_t* __restrict__ v0,
                          const uint64_t* __restrict__ v1, const uint64_t* __restrict__ v2,
                          const uint64_t* __restrict__ v3, const uint64_t* __restrict__ v4,
                          const uint64_t* __restrict__ v5, const uint64_t* __restrict__ v6,
                          const uint64_t* __restrict__ v7, size_t words, uint32_t out[8]) noexcept {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), hammingDist8x_i32(q, v0, v1, v2, v3, v4, v5, v6, v7, words));
}

#else

inline uint32_t hammingDist(const uint64_t* __restrict__ a, const uint64_t* __restrict__ b, size_t words) noexcept {
#if defined(__AVX2__)
    if (words > 16) {
        return detail::hamming_avx2_lut(a, b, words);
    }
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    if (words >= 4) {
        return detail::hamming_sse2(a, b, words);
    }
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    if (words >= 2) {
        return detail::hamming_neon(a, b, words);
    }
#elif defined(__wasm_simd128__) && !defined(ARCFLARE_DISABLE_SIMD)
    if (words >= 2) {
        return detail::hamming_wasm_simd128(a, b, words);
    }
#endif
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    size_t i = 0;
    for (; i + 4 <= words; i += 4) {
        s0 += static_cast<uint64_t>(std::popcount(a[i] ^ b[i]));
        s1 += static_cast<uint64_t>(std::popcount(a[i + 1] ^ b[i + 1]));
        s2 += static_cast<uint64_t>(std::popcount(a[i + 2] ^ b[i + 2]));
        s3 += static_cast<uint64_t>(std::popcount(a[i + 3] ^ b[i + 3]));
    }
    uint64_t total = (s0 + s1) + (s2 + s3);
    for (; i < words; ++i) {
        total += static_cast<uint64_t>(std::popcount(a[i] ^ b[i]));
    }
    return static_cast<uint32_t>(total);
}

inline void hammingDist4x(const uint64_t* __restrict__ q, const uint64_t* __restrict__ v0,
                          const uint64_t* __restrict__ v1, const uint64_t* __restrict__ v2,
                          const uint64_t* __restrict__ v3, size_t words, uint32_t out[4]) noexcept {
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (size_t i = 0; i < words; ++i) {
        const uint64_t qw = q[i];
        s0 += static_cast<uint64_t>(std::popcount(qw ^ v0[i]));
        s1 += static_cast<uint64_t>(std::popcount(qw ^ v1[i]));
        s2 += static_cast<uint64_t>(std::popcount(qw ^ v2[i]));
        s3 += static_cast<uint64_t>(std::popcount(qw ^ v3[i]));
    }
    out[0] = static_cast<uint32_t>(s0);
    out[1] = static_cast<uint32_t>(s1);
    out[2] = static_cast<uint32_t>(s2);
    out[3] = static_cast<uint32_t>(s3);
}

inline void hammingDist8x(const uint64_t* __restrict__ q, const uint64_t* __restrict__ v0,
                          const uint64_t* __restrict__ v1, const uint64_t* __restrict__ v2,
                          const uint64_t* __restrict__ v3, const uint64_t* __restrict__ v4,
                          const uint64_t* __restrict__ v5, const uint64_t* __restrict__ v6,
                          const uint64_t* __restrict__ v7, size_t words, uint32_t out[8]) noexcept {
    hammingDist4x(q, v0, v1, v2, v3, words, out);
    hammingDist4x(q, v4, v5, v6, v7, words, out + 4);
}

#if defined(__AVX2__) || (defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD))
inline __m128i hammingDist4x_i32(const uint64_t* __restrict__ q, const uint64_t* __restrict__ v0,
                                 const uint64_t* __restrict__ v1, const uint64_t* __restrict__ v2,
                                 const uint64_t* __restrict__ v3, size_t words) noexcept {
    alignas(16) uint32_t out[4];
    hammingDist4x(q, v0, v1, v2, v3, words, out);
    return _mm_load_si128(reinterpret_cast<const __m128i*>(out));
}
#endif

#if defined(__AVX2__)
inline __m256i hammingDist8x_i32(const uint64_t* __restrict__ q, const uint64_t* __restrict__ v0,
                                 const uint64_t* __restrict__ v1, const uint64_t* __restrict__ v2,
                                 const uint64_t* __restrict__ v3, const uint64_t* __restrict__ v4,
                                 const uint64_t* __restrict__ v5, const uint64_t* __restrict__ v6,
                                 const uint64_t* __restrict__ v7, size_t words) noexcept {
    alignas(32) uint32_t out[8];
    hammingDist8x(q, v0, v1, v2, v3, v4, v5, v6, v7, words, out);
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(out));
}
#endif

#endif

} // namespace ArcFlare
