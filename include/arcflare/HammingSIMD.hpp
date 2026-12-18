// include/arcflare/HammingSIMD.hpp
// Exact bitwise Hamming distance kernels for packed binary vectors (uint64_t words).
// Tail bytes beyond num_bytes in the final word MUST be zero-padded by the caller.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

#if defined(__AVX512F__) || defined(__AVX2__)
#  include <immintrin.h>
#endif

namespace ArcFlare {

namespace detail {

inline uint32_t hamming_scalar_tail(const uint64_t* __restrict__ a,
                                    const uint64_t* __restrict__ b,
                                    size_t start,
                                    size_t words) noexcept {
    uint64_t total = 0;
    for (size_t i = start; i < words; ++i) {
        total += static_cast<uint64_t>(std::popcount(a[i] ^ b[i]));
    }
    return static_cast<uint32_t>(total);
}

#if defined(__AVX2__) && !(defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__))
// Harley-Seal / PSHUFB nibble-LUT popcount for large word counts on AVX2.
inline uint32_t hamming_avx2_lut(const uint64_t* __restrict__ a,
                                 const uint64_t* __restrict__ b,
                                 size_t words) noexcept {
    const __m256i lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low_mask = _mm256_set1_epi8(0x0f);
    __m256i total = _mm256_setzero_si256();
    size_t i = 0;
    while (i + 4 <= words) {
        __m256i local = _mm256_setzero_si256();
        // Accumulate up to 8 iterations (max byte sum 8*8 = 64 < 255) before sad_epu8.
        for (int k = 0; k < 8 && i + 4 <= words; ++k, i += 4) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            const __m256i x  = _mm256_xor_si256(va, vb);
            const __m256i lo = _mm256_and_si256(x, low_mask);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), low_mask);
            const __m256i p  = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo),
                                               _mm256_shuffle_epi8(lut, hi));
            local = _mm256_add_epi8(local, p);
        }
        total = _mm256_add_epi64(total, _mm256_sad_epu8(local, _mm256_setzero_si256()));
    }
    const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(total),
                                     _mm256_extracti128_si256(total, 1));
    uint64_t sum = static_cast<uint64_t>(_mm_cvtsi128_si64(s2))
                 + static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(s2, s2)));
    for (; i < words; ++i) {
        sum += static_cast<uint64_t>(std::popcount(a[i] ^ b[i]));
    }
    return static_cast<uint32_t>(sum);
}
#endif

}  // namespace detail

#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)

inline uint32_t hammingDist(const uint64_t* __restrict__ a,
                            const uint64_t* __restrict__ b,
                            size_t words) noexcept {
    if (words == 8) {
        const __m512i va = _mm512_loadu_si512(a);
        const __m512i vb = _mm512_loadu_si512(b);
        return static_cast<uint32_t>(_mm512_reduce_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(va, vb))));
    }
#if defined(__AVX512VL__)
    if (words == 12) {
        const __m512i va0 = _mm512_loadu_si512(a);
        const __m512i vb0 = _mm512_loadu_si512(b);
        const __m512i p0  = _mm512_popcnt_epi64(_mm512_xor_si512(va0, vb0));
        const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 8));
        const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 8));
        const __m256i p1  = _mm256_popcnt_epi64(_mm256_xor_si256(va1, vb1));
        const __m128i s2  = _mm_add_epi64(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
        const uint64_t hi = static_cast<uint64_t>(_mm_cvtsi128_si64(s2))
                          + static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(s2, s2)));
        return static_cast<uint32_t>(static_cast<uint64_t>(_mm512_reduce_add_epi64(p0)) + hi);
    }
#endif
    if (words == 16) {
        const __m512i p0 = _mm512_popcnt_epi64(_mm512_xor_si512(_mm512_loadu_si512(a),     _mm512_loadu_si512(b)));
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
        const __m128i s2  = _mm_add_epi64(_mm256_castsi256_si128(pop), _mm256_extracti128_si256(pop, 1));
        total += static_cast<uint64_t>(_mm_cvtsi128_si64(s2))
               + static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(s2, s2)));
        i += 4;
    }
#endif
    return static_cast<uint32_t>(total) + detail::hamming_scalar_tail(a, b, i, words);
}

inline void hammingDist4x(const uint64_t* __restrict__ q,
                          const uint64_t* __restrict__ v0,
                          const uint64_t* __restrict__ v1,
                          const uint64_t* __restrict__ v2,
                          const uint64_t* __restrict__ v3,
                          size_t words,
                          uint32_t out[4]) noexcept {
#if defined(__AVX512VL__)
    if (words == 12) {
        const __m512i vq0 = _mm512_loadu_si512(q);
        const __m256i vq1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + 8));
        auto eval12 = [&](const uint64_t* vp) noexcept -> uint32_t {
            const __m512i p0 = _mm512_popcnt_epi64(_mm512_xor_si512(vq0, _mm512_loadu_si512(vp)));
            const __m256i p1 = _mm256_popcnt_epi64(_mm256_xor_si256(vq1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vp + 8))));
            const __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
            const uint64_t hi = static_cast<uint64_t>(_mm_cvtsi128_si64(s2))
                              + static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(s2, s2)));
            return static_cast<uint32_t>(static_cast<uint64_t>(_mm512_reduce_add_epi64(p0)) + hi);
        };
        out[0] = eval12(v0);
        out[1] = eval12(v1);
        out[2] = eval12(v2);
        out[3] = eval12(v3);
        return;
    }
#endif
    if (words == 16) {
        const __m512i vq0 = _mm512_loadu_si512(q);
        const __m512i vq1 = _mm512_loadu_si512(q + 8);
        auto eval16 = [&](const uint64_t* vp) noexcept -> uint32_t {
            const __m512i p0 = _mm512_popcnt_epi64(_mm512_xor_si512(vq0, _mm512_loadu_si512(vp)));
            const __m512i p1 = _mm512_popcnt_epi64(_mm512_xor_si512(vq1, _mm512_loadu_si512(vp + 8)));
            return static_cast<uint32_t>(_mm512_reduce_add_epi64(_mm512_add_epi64(p0, p1)));
        };
        out[0] = eval16(v0);
        out[1] = eval16(v1);
        out[2] = eval16(v2);
        out[3] = eval16(v3);
        return;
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
    uint64_t s0 = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc0));
    uint64_t s1 = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc1));
    uint64_t s2 = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc2));
    uint64_t s3 = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc3));
#if defined(__AVX512VL__)
    if (i + 4 <= words) {
        const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i));
        auto red256 = [](const __m256i x) noexcept -> uint64_t {
            const __m256i p = _mm256_popcnt_epi64(x);
            const __m128i h = _mm_add_epi64(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
            return static_cast<uint64_t>(_mm_cvtsi128_si64(h))
                 + static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(h, h)));
        };
        s0 += red256(_mm256_xor_si256(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v0 + i))));
        s1 += red256(_mm256_xor_si256(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v1 + i))));
        s2 += red256(_mm256_xor_si256(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v2 + i))));
        s3 += red256(_mm256_xor_si256(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v3 + i))));
        i += 4;
    }
#endif
    for (; i < words; ++i) {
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

#else

inline uint32_t hammingDist(const uint64_t* __restrict__ a,
                            const uint64_t* __restrict__ b,
                            size_t words) noexcept {
#if defined(__AVX2__)
    if (words > 16) {
        return detail::hamming_avx2_lut(a, b, words);
    }
#endif
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    size_t i = 0;
    for (; i + 4 <= words; i += 4) {
        s0 += static_cast<uint64_t>(std::popcount(a[i]     ^ b[i]));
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

inline void hammingDist4x(const uint64_t* __restrict__ q,
                          const uint64_t* __restrict__ v0,
                          const uint64_t* __restrict__ v1,
                          const uint64_t* __restrict__ v2,
                          const uint64_t* __restrict__ v3,
                          size_t words,
                          uint32_t out[4]) noexcept {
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

#endif

}  // namespace ArcFlare
