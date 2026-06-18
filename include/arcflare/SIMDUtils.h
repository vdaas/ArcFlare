// include/arcflare/SIMDUtils.h
// Low-level SIMD utility functions used throughout ArcFlare.
//
// Provides:
//   l2_sq()          — float32 squared L2 distance, 3-tier SIMD dispatch
//   l2_sq_f32_fp16() — fp32 query vs fp16-packed vector, used for exact reranking
//
// The fp16 path exists because ArcFlare stores raw flat vectors in fp16 (VectorRecord::raw_flat_)
// to halve memory footprint; the F16C instruction converts on-the-fly during distance computation.
#pragma once
#include "arcflare/VectorRecord.h"
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__AVX__)
#  include <immintrin.h>
#endif

namespace ArcFlare {

// Squared L2 distance between two float32 vectors of dimension D.
// ISA dispatch (compile-time): AVX-512F (2-acc, 32 floats/iter) > AVX2+FMA (4-acc, 32 floats/iter) > scalar.
inline float l2_sq(const float* __restrict__ a, const float* __restrict__ b, int D) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);
    }
    for (; i + 16 <= D; i += 16) {
        __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
    float r = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < D; ++i) { float d = a[i] - b[i]; r += d * d; }
    return r;
#elif defined(__AVX2__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
        s2 = _mm256_fmadd_ps(d2, d2, s2);
        s3 = _mm256_fmadd_ps(d3, d3, s3);
    }
    for (; i + 8 <= D; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        s0 = _mm256_fmadd_ps(d, d, s0);
    }
    float tail = 0.f;
    for (; i < D; ++i) { float d = a[i] - b[i]; tail += d * d; }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 lo  = _mm256_castps256_ps128(acc);
    __m128 hi  = _mm256_extractf128_ps(acc, 1);
    __m128 s   = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s) + tail;
#else
    float r = 0.f;
    for (int i = 0; i < D; ++i) { float d = a[i] - b[i]; r += d * d; }
    return r;
#endif
}

// Squared L2 between float32 query `a` and fp16-packed database vector `x` (dimension D).
// Used for exact reranking against the fp16 raw_flat_ store.
// AVX-512F: _mm512_cvtph_ps converts 16 fp16 per instruction (2× throughput vs AVX2 path).
// F16C path: _mm256_cvtph_ps converts 8 fp16 values per instruction; scalar fallback via fp16_to_float().
// The ~0.1% precision loss from fp16 is acceptable for ranking (comparison-only; not used as a final score).
inline float l2_sq_f32_fp16(const float* __restrict__ a,
                            const uint16_t* __restrict__ x, int D) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        __m512 xb0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i)));
        __m512 xb1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16)));
        __m512 d0  = _mm512_sub_ps(_mm512_loadu_ps(a + i),      xb0);
        __m512 d1  = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), xb1);
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);
    }
    for (; i + 16 <= D; i += 16) {
        __m512 xb = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i)));
        __m512 d  = _mm512_sub_ps(_mm512_loadu_ps(a + i), xb);
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
    float r = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < D; ++i) { float d = a[i] - fp16_to_float(x[i]); r += d * d; }
    return r;
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        __m256 xb0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i)));
        __m256 xb1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 8)));
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),     xb0);
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), xb1);
        s0 = _mm256_fmadd_ps(d0, d0, s0); s1 = _mm256_fmadd_ps(d1, d1, s1);
    }
    for (; i + 8 <= D; i += 8) {
        __m256 xb = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i)));
        __m256 d  = _mm256_sub_ps(_mm256_loadu_ps(a + i), xb);
        s0 = _mm256_fmadd_ps(d, d, s0);
    }
    __m256 acc = _mm256_add_ps(s0, s1);
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float r = _mm_cvtss_f32(s);
    for (; i < D; ++i) { float d=a[i]-fp16_to_float(x[i]); r+=d*d; }
    return r;
#else
    float r = 0.f;
    for (int i = 0; i < D; ++i) { float d=a[i]-fp16_to_float(x[i]); r+=d*d; }
    return r;
#endif
}

// 4-way batch squared L2: float32 query vs four fp16 DB vectors simultaneously.
// Amortises the query load across 4 DB vectors.
// AVX-512F: 16 fp16/iter per vector (2× width vs AVX2).
// AVX2+F16C: 8 fp16/iter, 4 independent accumulators sharing one query load.
// out[0..3] receive the four squared distances.
inline void l2_sq_f32_fp16_4x(const float* __restrict__ q,
                               const uint16_t* __restrict__ x0,
                               const uint16_t* __restrict__ x1,
                               const uint16_t* __restrict__ x2,
                               const uint16_t* __restrict__ x3,
                               int D, float* __restrict__ out) {
#if defined(__AVX512F__)
    out[0] = out[1] = out[2] = out[3] = 0.f;
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        __m512 qv  = _mm512_loadu_ps(q + i);
        __m512 d0  = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))));
        __m512 d1  = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))));
        __m512 d2  = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))));
        __m512 d3  = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))));
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2);
        s3 = _mm512_fmadd_ps(d3, d3, s3);
    }
    out[0] = _mm512_reduce_add_ps(s0);
    out[1] = _mm512_reduce_add_ps(s1);
    out[2] = _mm512_reduce_add_ps(s2);
    out[3] = _mm512_reduce_add_ps(s3);
    for (; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]); out[0] += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]); out[1] += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]); out[2] += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]); out[3] += e3 * e3;
    }
#elif defined(__AVX2__) && defined(__F16C__)
    // One query YMM load amortised across 4 fp16 DB vectors per 8-element chunk.
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= D; i += 8) {
        __m256 qv = _mm256_loadu_ps(q + i);
        __m256 d;
        d = _mm256_sub_ps(qv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i)))); s0 = _mm256_fmadd_ps(d, d, s0);
        d = _mm256_sub_ps(qv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i)))); s1 = _mm256_fmadd_ps(d, d, s1);
        d = _mm256_sub_ps(qv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i)))); s2 = _mm256_fmadd_ps(d, d, s2);
        d = _mm256_sub_ps(qv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i)))); s3 = _mm256_fmadd_ps(d, d, s3);
    }
    auto hsum256 = [](const __m256 v) -> float {
        __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    };
    out[0] = hsum256(s0); out[1] = hsum256(s1);
    out[2] = hsum256(s2); out[3] = hsum256(s3);
    for (; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]); out[0] += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]); out[1] += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]); out[2] += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]); out[3] += e3 * e3;
    }
#else
    out[0] = out[1] = out[2] = out[3] = 0.f;
    for (int i = 0; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]); out[0] += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]); out[1] += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]); out[2] += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]); out[3] += e3 * e3;
    }
#endif
}

} // namespace ArcFlare
