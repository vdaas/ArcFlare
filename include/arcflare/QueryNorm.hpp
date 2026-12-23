// include/arcflare/QueryNorm.hpp
//
// Shared constants/helpers for L2-normalizing vectors with a very small norm (Angular / Cosine metrics).
#pragma once
#include "arcflare/VectorRecord.hpp"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif

namespace ArcFlare {

// Angular queries are normalized when the fp32 sum of squares exceeds this. It used to be 1e-12f, which left
// queries with |q| < 1e-6 unnormalized (reported distances wrong, ranking fine). Only the value of the compared
// constant changed, not the emitted instructions. At 1e-30 (|q| > 1e-15) the squares stay normal fp32 numbers,
// so 1/sqrt(norm2) is as accurate as for ordinary queries. A query below that (and the zero query) is left as is.
inline constexpr float kQueryNormSqMin = 1e-30f;

// 1/|v| computed in double (a float sum of squares underflows for |v| < ~1e-19). Returns 0 for a zero vector or any
// non-finite component, in which case the caller stores / uses the vector as it is. Build and insertBatch use this
// for vectors whose fp32 |v|^2 < 1e-12 so that a tiny non-zero vector is normalized instead of stored as zeros
// (a zero row is a hole: fixHoleTombstones() tombstones it on load()).
[[nodiscard]] inline double tiny_inv_norm(const float* v, size_t n) noexcept {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!(std::fabs(v[i]) <= FLT_MAX)) return 0.0;
        s += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    }
    return s > 0.0 ? 1.0 / std::sqrt(s) : 0.0;
}

// Decode a single fp16 row into fp32 using F16C/AVX-512 when available.
inline void decode_fp16_row(const uint16_t* __restrict__ src, float* __restrict__ dst, int D) noexcept {
    int j = 0;
#if defined(__AVX512F__)
    for (; j + 16 <= D; j += 16) {
        _mm512_storeu_ps(dst + j, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + j))));
    }
#endif
#if defined(__AVX2__) && defined(__F16C__)
    for (; j + 8 <= D; j += 8) {
        _mm256_storeu_ps(dst + j, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + j))));
    }
    for (; j < D; ++j) dst[j] = _cvtsh_ss(src[j]);
#else
    for (; j < D; ++j) dst[j] = fp16_to_float(src[j]);
#endif
}

// Copy src[0..min(qdim, D)) into dst[0..pad_dim) zero-padded, normalizing when is_angular and |q|^2 > kQueryNormSqMin.
inline void normalize_and_pad_query(const float* src, int qdim, int D, size_t pad_dim, bool is_angular,
                                    float* dst) noexcept {
    const int n = std::min(qdim, D);
    if (pad_dim > static_cast<size_t>(n)) {
        std::memset(dst + n, 0, (pad_dim - static_cast<size_t>(n)) * sizeof(float));
    }
    if (is_angular) {
        float norm_sq = 0.0f;
        int j = 0;
#if defined(__AVX512F__)
        __m512 vn = _mm512_setzero_ps();
        for (; j + 16 <= n; j += 16) {
            const __m512 v = _mm512_loadu_ps(src + j);
            vn = _mm512_fmadd_ps(v, v, vn);
        }
        norm_sq = _mm512_reduce_add_ps(vn);
#elif defined(__AVX2__)
        __m256 vn = _mm256_setzero_ps();
        for (; j + 8 <= n; j += 8) {
            const __m256 v = _mm256_loadu_ps(src + j);
#if defined(__FMA__)
            vn = _mm256_fmadd_ps(v, v, vn);
#else
            vn = _mm256_add_ps(_mm256_mul_ps(v, v), vn);
#endif
        }
        const __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(vn), _mm256_extractf128_ps(vn, 1));
        const __m128 s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
        norm_sq = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
#endif
        for (; j < n; ++j) norm_sq += src[j] * src[j];
        if (norm_sq > kQueryNormSqMin) {
            const float inv = 1.0f / std::sqrt(norm_sq);
            int k = 0;
#if defined(__AVX512F__)
            const __m512 vi5 = _mm512_set1_ps(inv);
            for (; k + 16 <= n; k += 16) _mm512_storeu_ps(dst + k, _mm512_mul_ps(_mm512_loadu_ps(src + k), vi5));
#elif defined(__AVX2__)
            const __m256 vi2 = _mm256_set1_ps(inv);
            for (; k + 8 <= n; k += 8) _mm256_storeu_ps(dst + k, _mm256_mul_ps(_mm256_loadu_ps(src + k), vi2));
#endif
            for (; k < n; ++k) dst[k] = src[k] * inv;
            return;
        }
    }
    if (n > 0) std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
}

// Encode a single fp32 row into fp16, applying L2 normalization when is_angular.
// Tiny non-zero angular vectors (|v|^2 < 1e-12) fall back to double-precision tiny_inv_norm;
// true zero or non-finite angular vectors are stored as zeros.
inline void encode_fp16_row(const float* src, int D, bool is_angular, uint16_t* dst) noexcept {
    if (is_angular) {
        float norm_sq = 0.0f;
        int j = 0;
#if defined(__AVX512F__)
        __m512 vn = _mm512_setzero_ps();
        for (; j + 16 <= D; j += 16) {
            const __m512 v = _mm512_loadu_ps(src + j);
            vn = _mm512_fmadd_ps(v, v, vn);
        }
        norm_sq = _mm512_reduce_add_ps(vn);
#elif defined(__AVX2__)
        __m256 vn = _mm256_setzero_ps();
        for (; j + 8 <= D; j += 8) {
            const __m256 v = _mm256_loadu_ps(src + j);
#if defined(__FMA__)
            vn = _mm256_fmadd_ps(v, v, vn);
#else
            vn = _mm256_add_ps(_mm256_mul_ps(v, v), vn);
#endif
        }
        const __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(vn), _mm256_extractf128_ps(vn, 1));
        const __m128 s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
        norm_sq = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));
#endif
        for (; j < D; ++j) norm_sq += src[j] * src[j];
        if (norm_sq < 1e-12f) [[unlikely]] {
            const double inv = tiny_inv_norm(src, static_cast<size_t>(D));
            for (int k = 0; k < D; ++k) {
                dst[k] = inv > 0.0 ? float_to_fp16(static_cast<float>(src[k] * inv)) : uint16_t(0);
            }
            return;
        }
        const float inv = 1.0f / std::sqrt(norm_sq);
        int k = 0;
#if defined(__AVX512F__)
        const __m512 vi5 = _mm512_set1_ps(inv);
        for (; k + 16 <= D; k += 16) {
            const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(src + k), vi5);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k),
                                _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
#elif defined(__AVX2__) && defined(__F16C__)
        const __m256 vi2 = _mm256_set1_ps(inv);
        for (; k + 8 <= D; k += 8) {
            const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(src + k), vi2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + k),
                             _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
#endif
        for (; k < D; ++k) dst[k] = float_to_fp16(src[k] * inv);
        return;
    }
    int j = 0;
#if defined(__AVX512F__)
    for (; j + 16 <= D; j += 16) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + j),
                            _mm512_cvtps_ph(_mm512_loadu_ps(src + j), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
#elif defined(__AVX2__) && defined(__F16C__)
    for (; j + 8 <= D; j += 8) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + j),
                         _mm256_cvtps_ph(_mm256_loadu_ps(src + j), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
#endif
    for (; j < D; ++j) dst[j] = float_to_fp16(src[j]);
}

} // namespace ArcFlare
