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
#include "arcflare/VectorRecord.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__AVX__)
#  include <immintrin.h>
#endif

namespace ArcFlare {

#if defined(__AVX2__)
// Parallel horizontal sum of 4 AVX2 float vectors -> out[0..3].
inline void hsum4_ps_avx2(__m256 q0, __m256 q1, __m256 q2, __m256 q3, float* __restrict__ out) {
    const __m256 h01 = _mm256_hadd_ps(q0, q1);
    const __m256 h23 = _mm256_hadd_ps(q2, q3);
    const __m256 h = _mm256_hadd_ps(h01, h23);
    const __m128 sum = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
    _mm_storeu_ps(out, sum);
}
#endif

#if defined(__AVX512F__)
// Parallel horizontal sum of 4 AVX-512 float vectors -> out[0..3].
inline void hsum4_ps_avx512(__m512 s0, __m512 s1, __m512 s2, __m512 s3, float* __restrict__ out) {
    const __m256 q0 = _mm256_add_ps(_mm512_castps512_ps256(s0), _mm512_extractf32x8_ps(s0, 1));
    const __m256 q1 = _mm256_add_ps(_mm512_castps512_ps256(s1), _mm512_extractf32x8_ps(s1, 1));
    const __m256 q2 = _mm256_add_ps(_mm512_castps512_ps256(s2), _mm512_extractf32x8_ps(s2, 1));
    const __m256 q3 = _mm256_add_ps(_mm512_castps512_ps256(s3), _mm512_extractf32x8_ps(s3, 1));
    hsum4_ps_avx2(q0, q1, q2, q3, out);
}
#endif

// Squared L2 distance between two float32 vectors of dimension D.
// ISA dispatch (compile-time): AVX-512F (8-acc, 128 floats/iter) > AVX2+FMA (4-acc, 32 floats/iter) > scalar.
inline float l2_sq(const float* __restrict__ a, const float* __restrict__ b, int D) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    __m512 s4 = _mm512_setzero_ps(), s5 = _mm512_setzero_ps();
    __m512 s6 = _mm512_setzero_ps(), s7 = _mm512_setzero_ps();
    int i = 0;
    // 8-acc: 128 floats/iter — 8 chains × 0.5cy/FMA = 4cy/iter = FMA latency → 100% util.
    // D=960: 7 full iters (896) then 1×64-element fallback (64) = 960 exact. No scalar tail.
    for (; i + 128 <= D; i += 128) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),       _mm512_loadu_ps(b + i));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),  _mm512_loadu_ps(b + i + 16));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32),  _mm512_loadu_ps(b + i + 32));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48),  _mm512_loadu_ps(b + i + 48));
        __m512 d4 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 64),  _mm512_loadu_ps(b + i + 64));
        __m512 d5 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 80),  _mm512_loadu_ps(b + i + 80));
        __m512 d6 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 96),  _mm512_loadu_ps(b + i + 96));
        __m512 d7 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 112), _mm512_loadu_ps(b + i + 112));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2); s3 = _mm512_fmadd_ps(d3, d3, s3);
        s4 = _mm512_fmadd_ps(d4, d4, s4); s5 = _mm512_fmadd_ps(d5, d5, s5);
        s6 = _mm512_fmadd_ps(d6, d6, s6); s7 = _mm512_fmadd_ps(d7, d7, s7);
    }
    // Fold upper 4 accumulators into lower 4 before the smaller-tile fallback loops.
    s0 = _mm512_add_ps(s0, s4); s1 = _mm512_add_ps(s1, s5);
    s2 = _mm512_add_ps(s2, s6); s3 = _mm512_add_ps(s3, s7);
    for (; i + 64 <= D; i += 64) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2); s3 = _mm512_fmadd_ps(d3, d3, s3);
    }
    for (; i + 32 <= D; i += 32) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
    }
    for (; i + 16 <= D; i += 16) {
        __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
    // Masked tail: D % 16 != 0. maskz_loadu_ps zeroes non-loaded lanes →
    // d=0 for those lanes → fmadd(0,0,s0)=s0, no spurious contribution.
    if (i < D) {
        __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
        __m512 d = _mm512_sub_ps(_mm512_maskz_loadu_ps(mask, a + i),
                                 _mm512_maskz_loadu_ps(mask, b + i));
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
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
    { __m128 t4=_mm_setzero_ps();
      for (; i+4<=D; i+=4)
        { __m128 dd=_mm_sub_ps(_mm_loadu_ps(a+i),_mm_loadu_ps(b+i)); t4=_mm_fmadd_ps(dd,dd,t4); }
      t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
      tail=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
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

// Inner product between two float32 vectors of dimension D.
inline float ip_f32(const float* __restrict__ a, const float* __restrict__ b, int D) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    for (; i + 16 <= D; i += 16)
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    if (i < D) {
        __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
        s0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, a + i),
                             _mm512_maskz_loadu_ps(mask, b + i), s0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= D; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float tail = 0.f;
    for (; i < D; ++i) tail += a[i] * b[i];
    __m256 acc = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s) + tail;
#else
    float r = 0.f;
    for (int i = 0; i < D; ++i) r += a[i] * b[i];
    return r;
#endif
}

// Squared L2 between float32 query `a` and fp16-packed database vector `x` (dimension D).
// Used for exact reranking against the fp16 raw_flat_ store.
// AVX-512F: 8-acc 128 fp16/iter (D=960: 7 full iters + 1×64 fallback = 960 exact). 100% FMA util.
//           On Zen4: vcvtph2ps 2/cycle + FMA 2/cycle → both pipes saturated with 8 chains.
// F16C path: 4-acc 32 fp16/iter (D=960: 30 iters exact). Same FMA-chain depth benefit.
// The ~0.1% precision loss from fp16 is acceptable for ranking (comparison-only; not used as a final score).
inline float l2_sq_f32_fp16(const float* __restrict__ a,
                            const uint16_t* __restrict__ x, int D) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    __m512 s4 = _mm512_setzero_ps(), s5 = _mm512_setzero_ps();
    __m512 s6 = _mm512_setzero_ps(), s7 = _mm512_setzero_ps();
    int i = 0;
    // 8-acc: 128 fp16/iter — D=960: 7 full iters (896) + 1×64-element fallback = 960 exact.
    for (; i + 128 <= D; i += 128) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 32))));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 48))));
        __m512 d4 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 64),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 64))));
        __m512 d5 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 80),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 80))));
        __m512 d6 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 96),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 96))));
        __m512 d7 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 112),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 112))));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2); s3 = _mm512_fmadd_ps(d3, d3, s3);
        s4 = _mm512_fmadd_ps(d4, d4, s4); s5 = _mm512_fmadd_ps(d5, d5, s5);
        s6 = _mm512_fmadd_ps(d6, d6, s6); s7 = _mm512_fmadd_ps(d7, d7, s7);
    }
    s0 = _mm512_add_ps(s0, s4); s1 = _mm512_add_ps(s1, s5);
    s2 = _mm512_add_ps(s2, s6); s3 = _mm512_add_ps(s3, s7);
    for (; i + 64 <= D; i += 64) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 32))));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 48))));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2); s3 = _mm512_fmadd_ps(d3, d3, s3);
    }
    for (; i + 32 <= D; i += 32) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
    }
    for (; i + 16 <= D; i += 16) {
        __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                       _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    if (i < D) {
        const __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
        const __m512 d = _mm512_sub_ps(
            _mm512_maskz_loadu_ps(mask, a + i),
            _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x + i)));
        s0 = _mm512_fmadd_ps(d, d, s0);
        i = D;
    }
#endif
    float r = _mm512_reduce_add_ps(
        _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
    for (; i < D; ++i) { float d = a[i] - fp16_to_float(x[i]); r += d * d; }
    return r;
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    // 4-acc: 32 fp16/iter — D=960 is exactly divisible by 32 (30 iterations, no residual).
    for (; i + 32 <= D; i += 32) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 8))));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 16))));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 24))));
        s0 = _mm256_fmadd_ps(d0, d0, s0); s1 = _mm256_fmadd_ps(d1, d1, s1);
        s2 = _mm256_fmadd_ps(d2, d2, s2); s3 = _mm256_fmadd_ps(d3, d3, s3);
    }
    for (; i + 16 <= D; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 8))));
        s0 = _mm256_fmadd_ps(d0, d0, s0); s1 = _mm256_fmadd_ps(d1, d1, s1);
    }
    for (; i + 8 <= D; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i),
                       _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))));
        s0 = _mm256_fmadd_ps(d, d, s0);
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float r = _mm_cvtss_f32(s);
    for (; i < D; ++i) { float d = a[i] - _cvtsh_ss(x[i]); r += d * d; }
    return r;
#else
    float r = 0.f;
    for (int i = 0; i < D; ++i) { float d=a[i]-fp16_to_float(x[i]); r+=d*d; }
    return r;
#endif
}

// l2_sq_f32_fp16_thresh: squared L2 with early-exit at the D/2 midpoint.
// Returns FLT_MAX immediately when the partial sum over the first D/2 dimensions
// already exceeds `threshold`.  Sound (no false pruning): squared L2 terms ≥ 0, so
//   partial_sum(0..D/2-1) > threshold  ⟹  full_sum > threshold.
// Used in angular post-beam expansion where the current k-th fp16 distance is the threshold.
// AVX-512F: midpoint check after floor(D/2/128)*128 full iterations (384 dims for D=960, 40%).
// F16C:     midpoint check after floor(D/2/32)*32  full iterations (480 dims for D=960, 50%).
inline float l2_sq_f32_fp16_thresh(const float* __restrict__ a,
                                    const uint16_t* __restrict__ x, int D, float threshold) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    __m512 s4 = _mm512_setzero_ps(), s5 = _mm512_setzero_ps();
    __m512 s6 = _mm512_setzero_ps(), s7 = _mm512_setzero_ps();
    int i = 0;
    const int half = D / 2;
    // First half: 8-acc loop up to the largest multiple of 128 ≤ half.
    for (; i + 128 <= half; i += 128) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 32))));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 48))));
        __m512 d4 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 64),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 64))));
        __m512 d5 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 80),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 80))));
        __m512 d6 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 96),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 96))));
        __m512 d7 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 112),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 112))));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2); s3 = _mm512_fmadd_ps(d3, d3, s3);
        s4 = _mm512_fmadd_ps(d4, d4, s4); s5 = _mm512_fmadd_ps(d5, d5, s5);
        s6 = _mm512_fmadd_ps(d6, d6, s6); s7 = _mm512_fmadd_ps(d7, d7, s7);
    }
    // Fold 8→4 accumulators before midpoint check.
    s0 = _mm512_add_ps(s0, s4); s1 = _mm512_add_ps(s1, s5);
    s2 = _mm512_add_ps(s2, s6); s3 = _mm512_add_ps(s3, s7);
    for (; i + 64 <= half; i += 64) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 32))));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 48))));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2); s3 = _mm512_fmadd_ps(d3, d3, s3);
    }
    for (; i + 32 <= half; i += 32) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
    }
    for (; i + 16 <= half; i += 16) {
        __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                       _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
    // Scalar tail (remaining dims in [i, half)).
    float partial_tail = 0.f;
    for (int j = i; j < half; ++j) { float d = a[j] - fp16_to_float(x[j]); partial_tail += d * d; }
    float partial = _mm512_reduce_add_ps(
        _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3))) + partial_tail;
    if (partial > threshold) return std::numeric_limits<float>::max();
    // Second half: fresh 8-acc from dim half onwards.
    i = half;
    s0 = _mm512_setzero_ps(); s1 = _mm512_setzero_ps();
    s2 = _mm512_setzero_ps(); s3 = _mm512_setzero_ps();
    s4 = _mm512_setzero_ps(); s5 = _mm512_setzero_ps();
    s6 = _mm512_setzero_ps(); s7 = _mm512_setzero_ps();
    for (; i + 128 <= D; i += 128) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 32))));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 48))));
        __m512 d4 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 64),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 64))));
        __m512 d5 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 80),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 80))));
        __m512 d6 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 96),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 96))));
        __m512 d7 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 112),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 112))));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2); s3 = _mm512_fmadd_ps(d3, d3, s3);
        s4 = _mm512_fmadd_ps(d4, d4, s4); s5 = _mm512_fmadd_ps(d5, d5, s5);
        s6 = _mm512_fmadd_ps(d6, d6, s6); s7 = _mm512_fmadd_ps(d7, d7, s7);
    }
    s0 = _mm512_add_ps(s0, s4); s1 = _mm512_add_ps(s1, s5);
    s2 = _mm512_add_ps(s2, s6); s3 = _mm512_add_ps(s3, s7);
    for (; i + 64 <= D; i += 64) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 32))));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 48))));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2); s3 = _mm512_fmadd_ps(d3, d3, s3);
    }
    for (; i + 32 <= D; i += 32) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
    }
    for (; i + 16 <= D; i += 16) {
        __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                       _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
    float r = partial + _mm512_reduce_add_ps(
        _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
    for (; i < D; ++i) { float d = a[i] - fp16_to_float(x[i]); r += d * d; }
    return r;
#elif defined(__AVX2__) && defined(__F16C__)
    const int half = D / 2;
    // First half: 4-acc loop up to nearest 32 boundary, then scalar tail.
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= half; i += 32) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 8))));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 16))));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 24))));
        s0 = _mm256_fmadd_ps(d0, d0, s0); s1 = _mm256_fmadd_ps(d1, d1, s1);
        s2 = _mm256_fmadd_ps(d2, d2, s2); s3 = _mm256_fmadd_ps(d3, d3, s3);
    }
    __m256 acc1 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 lo1 = _mm256_castps256_ps128(acc1), hi1 = _mm256_extractf128_ps(acc1, 1);
    __m128 sv1 = _mm_add_ps(lo1, hi1);
    sv1 = _mm_add_ps(sv1, _mm_movehl_ps(sv1, sv1));
    sv1 = _mm_add_ss(sv1, _mm_shuffle_ps(sv1, sv1, 1));
    float partial = _mm_cvtss_f32(sv1);
    for (int j = i; j < half; ++j) { float d = a[j] - fp16_to_float(x[j]); partial += d * d; }
    if (partial > threshold) return std::numeric_limits<float>::max();
    // Second half: fresh accumulators from dim half onwards.
    i = half;
    s0 = _mm256_setzero_ps(); s1 = _mm256_setzero_ps();
    s2 = _mm256_setzero_ps(); s3 = _mm256_setzero_ps();
    for (; i + 32 <= D; i += 32) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 8))));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 16))));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 24))));
        s0 = _mm256_fmadd_ps(d0, d0, s0); s1 = _mm256_fmadd_ps(d1, d1, s1);
        s2 = _mm256_fmadd_ps(d2, d2, s2); s3 = _mm256_fmadd_ps(d3, d3, s3);
    }
    for (; i + 16 <= D; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8),
                        _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 8))));
        s0 = _mm256_fmadd_ps(d0, d0, s0); s1 = _mm256_fmadd_ps(d1, d1, s1);
    }
    for (; i + 8 <= D; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i),
                       _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))));
        s0 = _mm256_fmadd_ps(d, d, s0);
    }
    __m256 acc2 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 lo2 = _mm256_castps256_ps128(acc2), hi2 = _mm256_extractf128_ps(acc2, 1);
    __m128 sv2 = _mm_add_ps(lo2, hi2);
    sv2 = _mm_add_ps(sv2, _mm_movehl_ps(sv2, sv2));
    sv2 = _mm_add_ss(sv2, _mm_shuffle_ps(sv2, sv2, 1));
    float r = partial + _mm_cvtss_f32(sv2);
    for (; i < D; ++i) { float d = a[i] - fp16_to_float(x[i]); r += d * d; }
    return r;
#else
    float r = 0.f;
    for (int i = 0; i < D / 2; ++i) { float d = a[i] - fp16_to_float(x[i]); r += d * d; }
    if (r > threshold) return std::numeric_limits<float>::max();
    for (int i = D / 2; i < D; ++i) { float d = a[i] - fp16_to_float(x[i]); r += d * d; }
    return r;
#endif
}

// Sound progressive early-exit squared L2: checks cumulative sum every 64 dims and returns
// FLT_MAX as soon as partial_sum > threshold. Exact for non-negative squared terms.
inline float l2_sq_f32_fp16_prog(const float* __restrict__ a,
                                  const uint16_t* __restrict__ x, int D, float threshold) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 64 <= D; i += 64) {
        const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                              _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                              _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        const __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32),
                              _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 32))));
        const __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48),
                              _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 48))));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2); s3 = _mm512_fmadd_ps(d3, d3, s3);
        if (i + 64 < D) {
            const float partial = _mm512_reduce_add_ps(
                _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
            if (partial > threshold) return std::numeric_limits<float>::max();
        }
    }
    for (; i + 32 <= D; i += 32) {
        const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                              _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                              _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
    }
    for (; i + 16 <= D; i += 16) {
        const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
    float r = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
    for (; i < D; ++i) { float d = a[i] - fp16_to_float(x[i]); r += d * d; }
    return r;
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    auto hsum8 = [](__m256 v) __attribute__((always_inline)) -> float {
        const __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
        __m128 sv = _mm_add_ps(lo, hi);
        sv = _mm_add_ps(sv, _mm_movehl_ps(sv, sv));
        sv = _mm_add_ss(sv, _mm_shuffle_ps(sv, sv, 1));
        return _mm_cvtss_f32(sv);
    };
    for (; i + 32 <= D; i += 32) {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i),
                              _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8),
                              _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 8))));
        const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16),
                              _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 16))));
        const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24),
                              _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 24))));
        s0 = _mm256_fmadd_ps(d0, d0, s0); s1 = _mm256_fmadd_ps(d1, d1, s1);
        s2 = _mm256_fmadd_ps(d2, d2, s2); s3 = _mm256_fmadd_ps(d3, d3, s3);
        if (((i + 32) & 63) == 0 && i + 32 < D) {
            const float partial = hsum8(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
            if (partial > threshold) return std::numeric_limits<float>::max();
        }
    }
    for (; i + 8 <= D; i += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i),
                             _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))));
        s0 = _mm256_fmadd_ps(d, d, s0);
    }
    float r = hsum8(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < D; ++i) { float d = a[i] - fp16_to_float(x[i]); r += d * d; }
    return r;
#else
    float r = 0.f;
    for (int i = 0; i < D; ++i) {
        const float d = a[i] - fp16_to_float(x[i]);
        r += d * d;
        if (((i + 1) & 63) == 0 && i + 1 < D && r > threshold)
            return std::numeric_limits<float>::max();
    }
    return r;
#endif
}

// Sound progressive early-exit squared L2 returning FLT_MAX when cumulative sum at any
// 256-dim checkpoint exceeds threshold (exact lower bound since all squared terms >= 0).
inline float l2_sq_f32_fp16_early_exit(const float* __restrict__ a,
                                        const uint16_t* __restrict__ x, int D, float threshold) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 256 <= D; i += 256) {
        for (int k = 0; k < 256; k += 64) {
            const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i + k),
                                  _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + k))));
            const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + k + 16),
                                  _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + k + 16))));
            const __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + k + 32),
                                  _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + k + 32))));
            const __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + k + 48),
                                  _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + k + 48))));
            s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
            s2 = _mm512_fmadd_ps(d2, d2, s2); s3 = _mm512_fmadd_ps(d3, d3, s3);
        }
        if (i + 256 < D) {
            const float partial = _mm512_reduce_add_ps(
                _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
            if (partial > threshold) return std::numeric_limits<float>::max();
        }
    }
    for (; i + 64 <= D; i += 64) {
        const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                              _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                              _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        const __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32),
                              _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 32))));
        const __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48),
                              _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 48))));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2); s3 = _mm512_fmadd_ps(d3, d3, s3);
    }
    for (; i + 16 <= D; i += 16) {
        const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
    float r = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
    for (; i < D; ++i) { float d = a[i] - fp16_to_float(x[i]); r += d * d; }
    return r;
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    auto hsum8 = [](__m256 v) __attribute__((always_inline)) -> float {
        const __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
        __m128 sv = _mm_add_ps(lo, hi);
        sv = _mm_add_ps(sv, _mm_movehl_ps(sv, sv));
        sv = _mm_add_ss(sv, _mm_shuffle_ps(sv, sv, 1));
        return _mm_cvtss_f32(sv);
    };
    for (; i + 256 <= D; i += 256) {
        for (int k = 0; k < 256; k += 32) {
            const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i + k),
                                  _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + k))));
            const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + k + 8),
                                  _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + k + 8))));
            const __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + k + 16),
                                  _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + k + 16))));
            const __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + k + 24),
                                  _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + k + 24))));
            s0 = _mm256_fmadd_ps(d0, d0, s0); s1 = _mm256_fmadd_ps(d1, d1, s1);
            s2 = _mm256_fmadd_ps(d2, d2, s2); s3 = _mm256_fmadd_ps(d3, d3, s3);
        }
        if (i + 256 < D) {
            const float partial = hsum8(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
            if (partial > threshold) return std::numeric_limits<float>::max();
        }
    }
    for (; i + 8 <= D; i += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i),
                             _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))));
        s0 = _mm256_fmadd_ps(d, d, s0);
    }
    float r = hsum8(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < D; ++i) { float d = a[i] - fp16_to_float(x[i]); r += d * d; }
    return r;
#else
    float r = 0.f;
    for (int i = 0; i < D; ++i) {
        const float d = a[i] - fp16_to_float(x[i]);
        r += d * d;
        if (((i + 1) & 255) == 0 && i + 1 < D && r > threshold)
            return std::numeric_limits<float>::max();
    }
    return r;
#endif
}

// 4-way batch squared L2: float32 query vs four fp16 DB vectors simultaneously.
// Amortises the query load across 4 DB vectors.
// AVX-512F: 2x-unrolled, 32 fp16/iter per vector (8 acc, D=960: 30 iters exact).
// AVX2+F16C: 2x-unrolled, 16 fp16/iter per vector (8 acc, D=960: 60 iters exact).
// 8 independent FMA chains per ISA tier hides the 4-cycle FMA latency.
// out[0..3] receive the four squared distances.
inline void l2_sq_f32_fp16_4x(const float* __restrict__ q,
                               const uint16_t* __restrict__ x0,
                               const uint16_t* __restrict__ x1,
                               const uint16_t* __restrict__ x2,
                               const uint16_t* __restrict__ x3,
                               int D, float* __restrict__ out) {
#if defined(__AVX512F__)
    out[0] = out[1] = out[2] = out[3] = 0.f;
    // 8 accumulators (s*a + s*b) — two independent chains per output distance.
    // D=960 is exactly divisible by 32 (30 iterations, no residual 16-element block).
    __m512 s0a = _mm512_setzero_ps(), s0b = _mm512_setzero_ps();
    __m512 s1a = _mm512_setzero_ps(), s1b = _mm512_setzero_ps();
    __m512 s2a = _mm512_setzero_ps(), s2b = _mm512_setzero_ps();
    __m512 s3a = _mm512_setzero_ps(), s3b = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        __m512 qv0 = _mm512_loadu_ps(q + i);
        __m512 qv1 = _mm512_loadu_ps(q + i + 16);
        __m512 d;
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))));      s0a = _mm512_fmadd_ps(d, d, s0a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i + 16)))); s0b = _mm512_fmadd_ps(d, d, s0b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))));      s1a = _mm512_fmadd_ps(d, d, s1a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i + 16)))); s1b = _mm512_fmadd_ps(d, d, s1b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))));      s2a = _mm512_fmadd_ps(d, d, s2a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i + 16)))); s2b = _mm512_fmadd_ps(d, d, s2b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))));      s3a = _mm512_fmadd_ps(d, d, s3a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i + 16)))); s3b = _mm512_fmadd_ps(d, d, s3b);
    }
    __m512 s0 = _mm512_add_ps(s0a, s0b), s1 = _mm512_add_ps(s1a, s1b);
    __m512 s2 = _mm512_add_ps(s2a, s2b), s3 = _mm512_add_ps(s3a, s3b);
    for (; i + 16 <= D; i += 16) {
        __m512 qv = _mm512_loadu_ps(q + i);
        __m512 d;
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i)))); s0 = _mm512_fmadd_ps(d, d, s0);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i)))); s1 = _mm512_fmadd_ps(d, d, s1);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i)))); s2 = _mm512_fmadd_ps(d, d, s2);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i)))); s3 = _mm512_fmadd_ps(d, d, s3);
    }
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    if (i < D) {
        const __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
        const __m512 qv = _mm512_maskz_loadu_ps(mask, q + i);
        __m512 d;
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x0 + i))); s0 = _mm512_fmadd_ps(d, d, s0);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x1 + i))); s1 = _mm512_fmadd_ps(d, d, s1);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x2 + i))); s2 = _mm512_fmadd_ps(d, d, s2);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x3 + i))); s3 = _mm512_fmadd_ps(d, d, s3);
        i = D;
    }
#endif
    hsum4_ps_avx512(s0, s1, s2, s3, out);
    for (; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]); out[0] += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]); out[1] += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]); out[2] += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]); out[3] += e3 * e3;
    }
#elif defined(__AVX2__) && defined(__F16C__)
    // 8 accumulators (s*a + s*b): 2 query YMM loads per 16-element iter, 8 cvtph per iter.
    // D=960 is exactly divisible by 16 (60 iterations, no scalar tail).
    __m256 s0a = _mm256_setzero_ps(), s0b = _mm256_setzero_ps();
    __m256 s1a = _mm256_setzero_ps(), s1b = _mm256_setzero_ps();
    __m256 s2a = _mm256_setzero_ps(), s2b = _mm256_setzero_ps();
    __m256 s3a = _mm256_setzero_ps(), s3b = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        __m256 qv0 = _mm256_loadu_ps(q + i);
        __m256 qv1 = _mm256_loadu_ps(q + i + 8);
        __m256 d;
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i))));     s0a = _mm256_fmadd_ps(d, d, s0a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i + 8)))); s0b = _mm256_fmadd_ps(d, d, s0b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i))));     s1a = _mm256_fmadd_ps(d, d, s1a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i + 8)))); s1b = _mm256_fmadd_ps(d, d, s1b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i))));     s2a = _mm256_fmadd_ps(d, d, s2a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i + 8)))); s2b = _mm256_fmadd_ps(d, d, s2b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i))));     s3a = _mm256_fmadd_ps(d, d, s3a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i + 8)))); s3b = _mm256_fmadd_ps(d, d, s3b);
    }
    hsum4_ps_avx2(_mm256_add_ps(s0a, s0b), _mm256_add_ps(s1a, s1b),
                  _mm256_add_ps(s2a, s2b), _mm256_add_ps(s3a, s3b), out);
    for (; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - _cvtsh_ss(x0[i]); out[0] += e0 * e0;
        float e1 = qa - _cvtsh_ss(x1[i]); out[1] += e1 * e1;
        float e2 = qa - _cvtsh_ss(x2[i]); out[2] += e2 * e2;
        float e3 = qa - _cvtsh_ss(x3[i]); out[3] += e3 * e3;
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

// Inner product between float32 query and fp16-packed DB vector.
// Returns Σ q[i] * fp16_to_float(x[i])  (cosine/angular exact rerank numerator).
// AVX-512F: 8-acc 128 fp16/iter — D=256: 2 iters exact; D=960: 7 full + 1×64.
// F16C:     4-acc  32 fp16/iter — D=256: 8 iters exact; D=960: 30 iters exact.
inline float ip_f32_fp16(const float* __restrict__ q,
                          const uint16_t* __restrict__ x, int D) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    __m512 s4 = _mm512_setzero_ps(), s5 = _mm512_setzero_ps();
    __m512 s6 = _mm512_setzero_ps(), s7 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 128 <= D; i += 128) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))),       s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 16),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))),  s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 32),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 32))),  s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 48),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 48))),  s3);
        s4 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 64),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 64))),  s4);
        s5 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 80),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 80))),  s5);
        s6 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 96),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 96))),  s6);
        s7 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 112),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 112))), s7);
    }
    s0 = _mm512_add_ps(s0, s4); s1 = _mm512_add_ps(s1, s5);
    s2 = _mm512_add_ps(s2, s6); s3 = _mm512_add_ps(s3, s7);
    for (; i + 64 <= D; i += 64) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))),      s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 16),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 32),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 32))), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 48),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 48))), s3);
    }
    for (; i + 32 <= D; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))),      s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 16),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))), s1);
    }
    for (; i + 16 <= D; i += 16)
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))), s0);
    if (i < D) {
        __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
        s0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, q + i),
                             _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x + i)), s0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i),
                             _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8),
                             _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 8))),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 16),
                             _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 16))), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 24),
                             _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 24))), s3);
    }
    for (; i + 8 <= D; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i),
                             _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))), s0);
    __m256 acc = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float r = _mm_cvtss_f32(s);
    for (; i < D; ++i) r += q[i] * fp16_to_float(x[i]);
    return r;
#else
    float r = 0.f;
    for (int i = 0; i < D; ++i) r += q[i] * fp16_to_float(x[i]);
    return r;
#endif
}

// 4-way batch inner product: float32 query vs four fp16 DB vectors.
// Amortises query loads across 4 vectors (same approach as l2_sq_f32_fp16_4x).
// AVX-512F: 8-acc 2x-unrolled, 32 fp16/iter per vector. F16C: 8-acc, 16 fp16/iter.
// out[0..3] receive the four inner products.
inline void ip_f32_fp16_4x(const float* __restrict__ q,
                             const uint16_t* __restrict__ x0,
                             const uint16_t* __restrict__ x1,
                             const uint16_t* __restrict__ x2,
                             const uint16_t* __restrict__ x3,
                             int D, float* __restrict__ out) {
#if defined(__AVX512F__)
    __m512 s0a = _mm512_setzero_ps(), s0b = _mm512_setzero_ps();
    __m512 s1a = _mm512_setzero_ps(), s1b = _mm512_setzero_ps();
    __m512 s2a = _mm512_setzero_ps(), s2b = _mm512_setzero_ps();
    __m512 s3a = _mm512_setzero_ps(), s3b = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        __m512 qv0 = _mm512_loadu_ps(q + i), qv1 = _mm512_loadu_ps(q + i + 16);
        s0a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))),      s0a);
        s0b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i + 16))), s0b);
        s1a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))),      s1a);
        s1b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i + 16))), s1b);
        s2a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))),      s2a);
        s2b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i + 16))), s2b);
        s3a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))),      s3a);
        s3b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i + 16))), s3b);
    }
    __m512 s0 = _mm512_add_ps(s0a, s0b), s1 = _mm512_add_ps(s1a, s1b);
    __m512 s2 = _mm512_add_ps(s2a, s2b), s3 = _mm512_add_ps(s3a, s3b);
    for (; i + 16 <= D; i += 16) {
        __m512 qv = _mm512_loadu_ps(q + i);
        s0 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))), s0);
        s1 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))), s1);
        s2 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))), s2);
        s3 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))), s3);
    }
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    if (i < D) {
        const __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
        const __m512 qv = _mm512_maskz_loadu_ps(mask, q + i);
        s0 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x0 + i)), s0);
        s1 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x1 + i)), s1);
        s2 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x2 + i)), s2);
        s3 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x3 + i)), s3);
        i = D;
    }
#endif
    hsum4_ps_avx512(s0, s1, s2, s3, out);
    for (; i < D; ++i) {
        float qa = q[i];
        out[0] += qa * fp16_to_float(x0[i]); out[1] += qa * fp16_to_float(x1[i]);
        out[2] += qa * fp16_to_float(x2[i]); out[3] += qa * fp16_to_float(x3[i]);
    }
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 s0a = _mm256_setzero_ps(), s0b = _mm256_setzero_ps();
    __m256 s1a = _mm256_setzero_ps(), s1b = _mm256_setzero_ps();
    __m256 s2a = _mm256_setzero_ps(), s2b = _mm256_setzero_ps();
    __m256 s3a = _mm256_setzero_ps(), s3b = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        __m256 qv0 = _mm256_loadu_ps(q + i), qv1 = _mm256_loadu_ps(q + i + 8);
        s0a = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i))),     s0a);
        s0b = _mm256_fmadd_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i + 8))), s0b);
        s1a = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i))),     s1a);
        s1b = _mm256_fmadd_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i + 8))), s1b);
        s2a = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i))),     s2a);
        s2b = _mm256_fmadd_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i + 8))), s2b);
        s3a = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i))),     s3a);
        s3b = _mm256_fmadd_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i + 8))), s3b);
    }
    hsum4_ps_avx2(_mm256_add_ps(s0a, s0b), _mm256_add_ps(s1a, s1b),
                  _mm256_add_ps(s2a, s2b), _mm256_add_ps(s3a, s3b), out);
    for (; i < D; ++i) {
        float qa = q[i];
        out[0] += qa * fp16_to_float(x0[i]); out[1] += qa * fp16_to_float(x1[i]);
        out[2] += qa * fp16_to_float(x2[i]); out[3] += qa * fp16_to_float(x3[i]);
    }
#else
    out[0] = out[1] = out[2] = out[3] = 0.f;
    for (int i = 0; i < D; ++i) {
        float qa = q[i];
        out[0] += qa * fp16_to_float(x0[i]); out[1] += qa * fp16_to_float(x1[i]);
        out[2] += qa * fp16_to_float(x2[i]); out[3] += qa * fp16_to_float(x3[i]);
    }
#endif
}

// 8-way batch squared L2: float32 query vs eight fp16 DB vectors simultaneously.
// Amortises the query load across 8 DB vectors.
// AVX-512F: 2x-unrolled, 32 fp16/iter per vector (16 acc total).
// AVX2+F16C: 2x-unrolled, 16 fp16/iter per vector (16 acc total, fits 16 YMM).
// out[0..7] receive the eight squared distances.
inline void l2_sq_f32_fp16_8x(const float* __restrict__ q,
                               const uint16_t* __restrict__ x0,
                               const uint16_t* __restrict__ x1,
                               const uint16_t* __restrict__ x2,
                               const uint16_t* __restrict__ x3,
                               const uint16_t* __restrict__ x4,
                               const uint16_t* __restrict__ x5,
                               const uint16_t* __restrict__ x6,
                               const uint16_t* __restrict__ x7,
                               int D, float* __restrict__ out) {
#if defined(__AVX512F__)
    out[0] = out[1] = out[2] = out[3] = 0.f;
    out[4] = out[5] = out[6] = out[7] = 0.f;
    __m512 s0a = _mm512_setzero_ps(), s0b = _mm512_setzero_ps();
    __m512 s1a = _mm512_setzero_ps(), s1b = _mm512_setzero_ps();
    __m512 s2a = _mm512_setzero_ps(), s2b = _mm512_setzero_ps();
    __m512 s3a = _mm512_setzero_ps(), s3b = _mm512_setzero_ps();
    __m512 s4a = _mm512_setzero_ps(), s4b = _mm512_setzero_ps();
    __m512 s5a = _mm512_setzero_ps(), s5b = _mm512_setzero_ps();
    __m512 s6a = _mm512_setzero_ps(), s6b = _mm512_setzero_ps();
    __m512 s7a = _mm512_setzero_ps(), s7b = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        __m512 qv0 = _mm512_loadu_ps(q + i), qv1 = _mm512_loadu_ps(q + i + 16);
        __m512 d;
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))));      s0a = _mm512_fmadd_ps(d, d, s0a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i + 16)))); s0b = _mm512_fmadd_ps(d, d, s0b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))));      s1a = _mm512_fmadd_ps(d, d, s1a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i + 16)))); s1b = _mm512_fmadd_ps(d, d, s1b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))));      s2a = _mm512_fmadd_ps(d, d, s2a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i + 16)))); s2b = _mm512_fmadd_ps(d, d, s2b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))));      s3a = _mm512_fmadd_ps(d, d, s3a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i + 16)))); s3b = _mm512_fmadd_ps(d, d, s3b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i))));      s4a = _mm512_fmadd_ps(d, d, s4a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i + 16)))); s4b = _mm512_fmadd_ps(d, d, s4b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i))));      s5a = _mm512_fmadd_ps(d, d, s5a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i + 16)))); s5b = _mm512_fmadd_ps(d, d, s5b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i))));      s6a = _mm512_fmadd_ps(d, d, s6a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i + 16)))); s6b = _mm512_fmadd_ps(d, d, s6b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i))));      s7a = _mm512_fmadd_ps(d, d, s7a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i + 16)))); s7b = _mm512_fmadd_ps(d, d, s7b);
    }
    __m512 s0 = _mm512_add_ps(s0a, s0b), s1 = _mm512_add_ps(s1a, s1b);
    __m512 s2 = _mm512_add_ps(s2a, s2b), s3 = _mm512_add_ps(s3a, s3b);
    __m512 s4 = _mm512_add_ps(s4a, s4b), s5 = _mm512_add_ps(s5a, s5b);
    __m512 s6 = _mm512_add_ps(s6a, s6b), s7 = _mm512_add_ps(s7a, s7b);
    for (; i + 16 <= D; i += 16) {
        __m512 qv = _mm512_loadu_ps(q + i);
        __m512 d;
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i)))); s0 = _mm512_fmadd_ps(d, d, s0);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i)))); s1 = _mm512_fmadd_ps(d, d, s1);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i)))); s2 = _mm512_fmadd_ps(d, d, s2);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i)))); s3 = _mm512_fmadd_ps(d, d, s3);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i)))); s4 = _mm512_fmadd_ps(d, d, s4);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i)))); s5 = _mm512_fmadd_ps(d, d, s5);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i)))); s6 = _mm512_fmadd_ps(d, d, s6);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i)))); s7 = _mm512_fmadd_ps(d, d, s7);
    }
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    if (i < D) {
        const __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
        const __m512 qv = _mm512_maskz_loadu_ps(mask, q + i);
        __m512 d;
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x0 + i))); s0 = _mm512_fmadd_ps(d, d, s0);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x1 + i))); s1 = _mm512_fmadd_ps(d, d, s1);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x2 + i))); s2 = _mm512_fmadd_ps(d, d, s2);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x3 + i))); s3 = _mm512_fmadd_ps(d, d, s3);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x4 + i))); s4 = _mm512_fmadd_ps(d, d, s4);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x5 + i))); s5 = _mm512_fmadd_ps(d, d, s5);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x6 + i))); s6 = _mm512_fmadd_ps(d, d, s6);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x7 + i))); s7 = _mm512_fmadd_ps(d, d, s7);
        i = D;
    }
#endif
    hsum4_ps_avx512(s0, s1, s2, s3, out);
    hsum4_ps_avx512(s4, s5, s6, s7, out + 4);
    for (; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]); out[0] += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]); out[1] += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]); out[2] += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]); out[3] += e3 * e3;
        float e4 = qa - fp16_to_float(x4[i]); out[4] += e4 * e4;
        float e5 = qa - fp16_to_float(x5[i]); out[5] += e5 * e5;
        float e6 = qa - fp16_to_float(x6[i]); out[6] += e6 * e6;
        float e7 = qa - fp16_to_float(x7[i]); out[7] += e7 * e7;
    }
#elif defined(__AVX2__) && defined(__F16C__)
    // 16 accumulators (s*a + s*b per output): 2 query YMM loads per 16-element iter.
    // D=960 is exactly divisible by 16 (60 iterations, no scalar tail).
    __m256 s0a = _mm256_setzero_ps(), s0b = _mm256_setzero_ps();
    __m256 s1a = _mm256_setzero_ps(), s1b = _mm256_setzero_ps();
    __m256 s2a = _mm256_setzero_ps(), s2b = _mm256_setzero_ps();
    __m256 s3a = _mm256_setzero_ps(), s3b = _mm256_setzero_ps();
    __m256 s4a = _mm256_setzero_ps(), s4b = _mm256_setzero_ps();
    __m256 s5a = _mm256_setzero_ps(), s5b = _mm256_setzero_ps();
    __m256 s6a = _mm256_setzero_ps(), s6b = _mm256_setzero_ps();
    __m256 s7a = _mm256_setzero_ps(), s7b = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        __m256 qv0 = _mm256_loadu_ps(q + i), qv1 = _mm256_loadu_ps(q + i + 8);
        __m256 d;
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i))));     s0a = _mm256_fmadd_ps(d, d, s0a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i + 8)))); s0b = _mm256_fmadd_ps(d, d, s0b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i))));     s1a = _mm256_fmadd_ps(d, d, s1a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i + 8)))); s1b = _mm256_fmadd_ps(d, d, s1b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i))));     s2a = _mm256_fmadd_ps(d, d, s2a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i + 8)))); s2b = _mm256_fmadd_ps(d, d, s2b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i))));     s3a = _mm256_fmadd_ps(d, d, s3a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i + 8)))); s3b = _mm256_fmadd_ps(d, d, s3b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x4 + i))));     s4a = _mm256_fmadd_ps(d, d, s4a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x4 + i + 8)))); s4b = _mm256_fmadd_ps(d, d, s4b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x5 + i))));     s5a = _mm256_fmadd_ps(d, d, s5a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x5 + i + 8)))); s5b = _mm256_fmadd_ps(d, d, s5b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x6 + i))));     s6a = _mm256_fmadd_ps(d, d, s6a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x6 + i + 8)))); s6b = _mm256_fmadd_ps(d, d, s6b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x7 + i))));     s7a = _mm256_fmadd_ps(d, d, s7a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x7 + i + 8)))); s7b = _mm256_fmadd_ps(d, d, s7b);
    }
    hsum4_ps_avx2(_mm256_add_ps(s0a, s0b), _mm256_add_ps(s1a, s1b),
                  _mm256_add_ps(s2a, s2b), _mm256_add_ps(s3a, s3b), out);
    hsum4_ps_avx2(_mm256_add_ps(s4a, s4b), _mm256_add_ps(s5a, s5b),
                  _mm256_add_ps(s6a, s6b), _mm256_add_ps(s7a, s7b), out + 4);
    for (; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - _cvtsh_ss(x0[i]); out[0] += e0 * e0;
        float e1 = qa - _cvtsh_ss(x1[i]); out[1] += e1 * e1;
        float e2 = qa - _cvtsh_ss(x2[i]); out[2] += e2 * e2;
        float e3 = qa - _cvtsh_ss(x3[i]); out[3] += e3 * e3;
        float e4 = qa - _cvtsh_ss(x4[i]); out[4] += e4 * e4;
        float e5 = qa - _cvtsh_ss(x5[i]); out[5] += e5 * e5;
        float e6 = qa - _cvtsh_ss(x6[i]); out[6] += e6 * e6;
        float e7 = qa - _cvtsh_ss(x7[i]); out[7] += e7 * e7;
    }
#else
    out[0] = out[1] = out[2] = out[3] = 0.f;
    out[4] = out[5] = out[6] = out[7] = 0.f;
    for (int i = 0; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]); out[0] += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]); out[1] += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]); out[2] += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]); out[3] += e3 * e3;
        float e4 = qa - fp16_to_float(x4[i]); out[4] += e4 * e4;
        float e5 = qa - fp16_to_float(x5[i]); out[5] += e5 * e5;
        float e6 = qa - fp16_to_float(x6[i]); out[6] += e6 * e6;
        float e7 = qa - fp16_to_float(x7[i]); out[7] += e7 * e7;
    }
#endif
}

// 2-phase 8-way batch L2 with midpoint gate.
// Phase 1 covers [0..D/2): if all 8 partial sums exceed threshold, returns all FLT_MAX.
// Phase 2 covers [D/2..D) for all vectors; dead-vector results are masked to FLT_MAX at output.
// Maximum benefit requires PANORAMA-style transform so first D/2 dims carry most energy.
inline void l2_sq_f32_fp16_8x_thresh(const float* __restrict__ q,
                                      const uint16_t* __restrict__ x0,
                                      const uint16_t* __restrict__ x1,
                                      const uint16_t* __restrict__ x2,
                                      const uint16_t* __restrict__ x3,
                                      const uint16_t* __restrict__ x4,
                                      const uint16_t* __restrict__ x5,
                                      const uint16_t* __restrict__ x6,
                                      const uint16_t* __restrict__ x7,
                                      int D, float threshold, float* __restrict__ out) {
    static constexpr float kInf = std::numeric_limits<float>::max();
    const int half = D / 2;

#if defined(__AVX512F__)
    // ---- Phase 1: [0..half) ----
    __m512 s0a = _mm512_setzero_ps(), s0b = _mm512_setzero_ps();
    __m512 s1a = _mm512_setzero_ps(), s1b = _mm512_setzero_ps();
    __m512 s2a = _mm512_setzero_ps(), s2b = _mm512_setzero_ps();
    __m512 s3a = _mm512_setzero_ps(), s3b = _mm512_setzero_ps();
    __m512 s4a = _mm512_setzero_ps(), s4b = _mm512_setzero_ps();
    __m512 s5a = _mm512_setzero_ps(), s5b = _mm512_setzero_ps();
    __m512 s6a = _mm512_setzero_ps(), s6b = _mm512_setzero_ps();
    __m512 s7a = _mm512_setzero_ps(), s7b = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= half; i += 32) {
        __m512 qv0 = _mm512_loadu_ps(q + i), qv1 = _mm512_loadu_ps(q + i + 16);
        __m512 d;
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))));      s0a = _mm512_fmadd_ps(d, d, s0a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i + 16)))); s0b = _mm512_fmadd_ps(d, d, s0b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))));      s1a = _mm512_fmadd_ps(d, d, s1a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i + 16)))); s1b = _mm512_fmadd_ps(d, d, s1b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))));      s2a = _mm512_fmadd_ps(d, d, s2a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i + 16)))); s2b = _mm512_fmadd_ps(d, d, s2b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))));      s3a = _mm512_fmadd_ps(d, d, s3a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i + 16)))); s3b = _mm512_fmadd_ps(d, d, s3b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i))));      s4a = _mm512_fmadd_ps(d, d, s4a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i + 16)))); s4b = _mm512_fmadd_ps(d, d, s4b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i))));      s5a = _mm512_fmadd_ps(d, d, s5a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i + 16)))); s5b = _mm512_fmadd_ps(d, d, s5b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i))));      s6a = _mm512_fmadd_ps(d, d, s6a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i + 16)))); s6b = _mm512_fmadd_ps(d, d, s6b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i))));      s7a = _mm512_fmadd_ps(d, d, s7a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i + 16)))); s7b = _mm512_fmadd_ps(d, d, s7b);
    }
    __m512 s0 = _mm512_add_ps(s0a, s0b), s1 = _mm512_add_ps(s1a, s1b);
    __m512 s2 = _mm512_add_ps(s2a, s2b), s3 = _mm512_add_ps(s3a, s3b);
    __m512 s4 = _mm512_add_ps(s4a, s4b), s5 = _mm512_add_ps(s5a, s5b);
    __m512 s6 = _mm512_add_ps(s6a, s6b), s7 = _mm512_add_ps(s7a, s7b);
    for (; i + 16 <= half; i += 16) {
        __m512 qv = _mm512_loadu_ps(q + i);
        __m512 d;
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i)))); s0 = _mm512_fmadd_ps(d, d, s0);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i)))); s1 = _mm512_fmadd_ps(d, d, s1);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i)))); s2 = _mm512_fmadd_ps(d, d, s2);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i)))); s3 = _mm512_fmadd_ps(d, d, s3);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i)))); s4 = _mm512_fmadd_ps(d, d, s4);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i)))); s5 = _mm512_fmadd_ps(d, d, s5);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i)))); s6 = _mm512_fmadd_ps(d, d, s6);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i)))); s7 = _mm512_fmadd_ps(d, d, s7);
    }
    float p0 = _mm512_reduce_add_ps(s0), p1 = _mm512_reduce_add_ps(s1);
    float p2 = _mm512_reduce_add_ps(s2), p3 = _mm512_reduce_add_ps(s3);
    float p4 = _mm512_reduce_add_ps(s4), p5 = _mm512_reduce_add_ps(s5);
    float p6 = _mm512_reduce_add_ps(s6), p7 = _mm512_reduce_add_ps(s7);
    for (; i < half; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]); p0 += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]); p1 += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]); p2 += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]); p3 += e3 * e3;
        float e4 = qa - fp16_to_float(x4[i]); p4 += e4 * e4;
        float e5 = qa - fp16_to_float(x5[i]); p5 += e5 * e5;
        float e6 = qa - fp16_to_float(x6[i]); p6 += e6 * e6;
        float e7 = qa - fp16_to_float(x7[i]); p7 += e7 * e7;
    }
    // gate
    const uint8_t alive = ((p0 <= threshold) ? 0x01u : 0u)
                        | ((p1 <= threshold) ? 0x02u : 0u)
                        | ((p2 <= threshold) ? 0x04u : 0u)
                        | ((p3 <= threshold) ? 0x08u : 0u)
                        | ((p4 <= threshold) ? 0x10u : 0u)
                        | ((p5 <= threshold) ? 0x20u : 0u)
                        | ((p6 <= threshold) ? 0x40u : 0u)
                        | ((p7 <= threshold) ? 0x80u : 0u);
    if (!alive) { out[0]=out[1]=out[2]=out[3]=out[4]=out[5]=out[6]=out[7]=kInf; return; }

    // ---- Phase 2: [half..D) ----
    s0a = _mm512_setzero_ps(); s0b = _mm512_setzero_ps();
    s1a = _mm512_setzero_ps(); s1b = _mm512_setzero_ps();
    s2a = _mm512_setzero_ps(); s2b = _mm512_setzero_ps();
    s3a = _mm512_setzero_ps(); s3b = _mm512_setzero_ps();
    s4a = _mm512_setzero_ps(); s4b = _mm512_setzero_ps();
    s5a = _mm512_setzero_ps(); s5b = _mm512_setzero_ps();
    s6a = _mm512_setzero_ps(); s6b = _mm512_setzero_ps();
    s7a = _mm512_setzero_ps(); s7b = _mm512_setzero_ps();
    i = half;
    for (; i + 32 <= D; i += 32) {
        __m512 qv0 = _mm512_loadu_ps(q + i), qv1 = _mm512_loadu_ps(q + i + 16);
        __m512 d;
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))));      s0a = _mm512_fmadd_ps(d, d, s0a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i + 16)))); s0b = _mm512_fmadd_ps(d, d, s0b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))));      s1a = _mm512_fmadd_ps(d, d, s1a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i + 16)))); s1b = _mm512_fmadd_ps(d, d, s1b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))));      s2a = _mm512_fmadd_ps(d, d, s2a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i + 16)))); s2b = _mm512_fmadd_ps(d, d, s2b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))));      s3a = _mm512_fmadd_ps(d, d, s3a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i + 16)))); s3b = _mm512_fmadd_ps(d, d, s3b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i))));      s4a = _mm512_fmadd_ps(d, d, s4a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i + 16)))); s4b = _mm512_fmadd_ps(d, d, s4b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i))));      s5a = _mm512_fmadd_ps(d, d, s5a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i + 16)))); s5b = _mm512_fmadd_ps(d, d, s5b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i))));      s6a = _mm512_fmadd_ps(d, d, s6a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i + 16)))); s6b = _mm512_fmadd_ps(d, d, s6b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i))));      s7a = _mm512_fmadd_ps(d, d, s7a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i + 16)))); s7b = _mm512_fmadd_ps(d, d, s7b);
    }
    s0 = _mm512_add_ps(s0a, s0b); s1 = _mm512_add_ps(s1a, s1b);
    s2 = _mm512_add_ps(s2a, s2b); s3 = _mm512_add_ps(s3a, s3b);
    s4 = _mm512_add_ps(s4a, s4b); s5 = _mm512_add_ps(s5a, s5b);
    s6 = _mm512_add_ps(s6a, s6b); s7 = _mm512_add_ps(s7a, s7b);
    for (; i + 16 <= D; i += 16) {
        __m512 qv = _mm512_loadu_ps(q + i);
        __m512 d;
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i)))); s0 = _mm512_fmadd_ps(d, d, s0);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i)))); s1 = _mm512_fmadd_ps(d, d, s1);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i)))); s2 = _mm512_fmadd_ps(d, d, s2);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i)))); s3 = _mm512_fmadd_ps(d, d, s3);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i)))); s4 = _mm512_fmadd_ps(d, d, s4);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i)))); s5 = _mm512_fmadd_ps(d, d, s5);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i)))); s6 = _mm512_fmadd_ps(d, d, s6);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i)))); s7 = _mm512_fmadd_ps(d, d, s7);
    }
    float r0 = _mm512_reduce_add_ps(s0), r1 = _mm512_reduce_add_ps(s1);
    float r2 = _mm512_reduce_add_ps(s2), r3 = _mm512_reduce_add_ps(s3);
    float r4 = _mm512_reduce_add_ps(s4), r5 = _mm512_reduce_add_ps(s5);
    float r6 = _mm512_reduce_add_ps(s6), r7 = _mm512_reduce_add_ps(s7);
    for (; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]); r0 += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]); r1 += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]); r2 += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]); r3 += e3 * e3;
        float e4 = qa - fp16_to_float(x4[i]); r4 += e4 * e4;
        float e5 = qa - fp16_to_float(x5[i]); r5 += e5 * e5;
        float e6 = qa - fp16_to_float(x6[i]); r6 += e6 * e6;
        float e7 = qa - fp16_to_float(x7[i]); r7 += e7 * e7;
    }
    out[0] = (alive & 0x01u) ? p0 + r0 : kInf;
    out[1] = (alive & 0x02u) ? p1 + r1 : kInf;
    out[2] = (alive & 0x04u) ? p2 + r2 : kInf;
    out[3] = (alive & 0x08u) ? p3 + r3 : kInf;
    out[4] = (alive & 0x10u) ? p4 + r4 : kInf;
    out[5] = (alive & 0x20u) ? p5 + r5 : kInf;
    out[6] = (alive & 0x40u) ? p6 + r6 : kInf;
    out[7] = (alive & 0x80u) ? p7 + r7 : kInf;
#elif defined(__AVX2__) && defined(__F16C__)
    // ---- Phase 1: [0..half) ----
    __m256 s0a = _mm256_setzero_ps(), s0b = _mm256_setzero_ps();
    __m256 s1a = _mm256_setzero_ps(), s1b = _mm256_setzero_ps();
    __m256 s2a = _mm256_setzero_ps(), s2b = _mm256_setzero_ps();
    __m256 s3a = _mm256_setzero_ps(), s3b = _mm256_setzero_ps();
    __m256 s4a = _mm256_setzero_ps(), s4b = _mm256_setzero_ps();
    __m256 s5a = _mm256_setzero_ps(), s5b = _mm256_setzero_ps();
    __m256 s6a = _mm256_setzero_ps(), s6b = _mm256_setzero_ps();
    __m256 s7a = _mm256_setzero_ps(), s7b = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= half; i += 16) {
        __m256 qv0 = _mm256_loadu_ps(q + i), qv1 = _mm256_loadu_ps(q + i + 8);
        __m256 d;
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i))));     s0a = _mm256_fmadd_ps(d, d, s0a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i + 8)))); s0b = _mm256_fmadd_ps(d, d, s0b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i))));     s1a = _mm256_fmadd_ps(d, d, s1a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i + 8)))); s1b = _mm256_fmadd_ps(d, d, s1b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i))));     s2a = _mm256_fmadd_ps(d, d, s2a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i + 8)))); s2b = _mm256_fmadd_ps(d, d, s2b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i))));     s3a = _mm256_fmadd_ps(d, d, s3a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i + 8)))); s3b = _mm256_fmadd_ps(d, d, s3b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x4 + i))));     s4a = _mm256_fmadd_ps(d, d, s4a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x4 + i + 8)))); s4b = _mm256_fmadd_ps(d, d, s4b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x5 + i))));     s5a = _mm256_fmadd_ps(d, d, s5a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x5 + i + 8)))); s5b = _mm256_fmadd_ps(d, d, s5b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x6 + i))));     s6a = _mm256_fmadd_ps(d, d, s6a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x6 + i + 8)))); s6b = _mm256_fmadd_ps(d, d, s6b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x7 + i))));     s7a = _mm256_fmadd_ps(d, d, s7a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x7 + i + 8)))); s7b = _mm256_fmadd_ps(d, d, s7b);
    }
    auto hsum256 = [](const __m256 v) -> float {
        __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    };
    float p0 = hsum256(_mm256_add_ps(s0a, s0b)), p1 = hsum256(_mm256_add_ps(s1a, s1b));
    float p2 = hsum256(_mm256_add_ps(s2a, s2b)), p3 = hsum256(_mm256_add_ps(s3a, s3b));
    float p4 = hsum256(_mm256_add_ps(s4a, s4b)), p5 = hsum256(_mm256_add_ps(s5a, s5b));
    float p6 = hsum256(_mm256_add_ps(s6a, s6b)), p7 = hsum256(_mm256_add_ps(s7a, s7b));
    for (; i < half; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]); p0 += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]); p1 += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]); p2 += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]); p3 += e3 * e3;
        float e4 = qa - fp16_to_float(x4[i]); p4 += e4 * e4;
        float e5 = qa - fp16_to_float(x5[i]); p5 += e5 * e5;
        float e6 = qa - fp16_to_float(x6[i]); p6 += e6 * e6;
        float e7 = qa - fp16_to_float(x7[i]); p7 += e7 * e7;
    }
    // gate
    const uint8_t alive = ((p0 <= threshold) ? 0x01u : 0u)
                        | ((p1 <= threshold) ? 0x02u : 0u)
                        | ((p2 <= threshold) ? 0x04u : 0u)
                        | ((p3 <= threshold) ? 0x08u : 0u)
                        | ((p4 <= threshold) ? 0x10u : 0u)
                        | ((p5 <= threshold) ? 0x20u : 0u)
                        | ((p6 <= threshold) ? 0x40u : 0u)
                        | ((p7 <= threshold) ? 0x80u : 0u);
    if (!alive) { out[0]=out[1]=out[2]=out[3]=out[4]=out[5]=out[6]=out[7]=kInf; return; }

    // ---- Phase 2: [half..D) ----
    s0a = _mm256_setzero_ps(); s0b = _mm256_setzero_ps();
    s1a = _mm256_setzero_ps(); s1b = _mm256_setzero_ps();
    s2a = _mm256_setzero_ps(); s2b = _mm256_setzero_ps();
    s3a = _mm256_setzero_ps(); s3b = _mm256_setzero_ps();
    s4a = _mm256_setzero_ps(); s4b = _mm256_setzero_ps();
    s5a = _mm256_setzero_ps(); s5b = _mm256_setzero_ps();
    s6a = _mm256_setzero_ps(); s6b = _mm256_setzero_ps();
    s7a = _mm256_setzero_ps(); s7b = _mm256_setzero_ps();
    i = half;
    for (; i + 16 <= D; i += 16) {
        __m256 qv0 = _mm256_loadu_ps(q + i), qv1 = _mm256_loadu_ps(q + i + 8);
        __m256 d;
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i))));     s0a = _mm256_fmadd_ps(d, d, s0a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i + 8)))); s0b = _mm256_fmadd_ps(d, d, s0b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i))));     s1a = _mm256_fmadd_ps(d, d, s1a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i + 8)))); s1b = _mm256_fmadd_ps(d, d, s1b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i))));     s2a = _mm256_fmadd_ps(d, d, s2a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i + 8)))); s2b = _mm256_fmadd_ps(d, d, s2b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i))));     s3a = _mm256_fmadd_ps(d, d, s3a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i + 8)))); s3b = _mm256_fmadd_ps(d, d, s3b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x4 + i))));     s4a = _mm256_fmadd_ps(d, d, s4a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x4 + i + 8)))); s4b = _mm256_fmadd_ps(d, d, s4b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x5 + i))));     s5a = _mm256_fmadd_ps(d, d, s5a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x5 + i + 8)))); s5b = _mm256_fmadd_ps(d, d, s5b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x6 + i))));     s6a = _mm256_fmadd_ps(d, d, s6a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x6 + i + 8)))); s6b = _mm256_fmadd_ps(d, d, s6b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x7 + i))));     s7a = _mm256_fmadd_ps(d, d, s7a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x7 + i + 8)))); s7b = _mm256_fmadd_ps(d, d, s7b);
    }
    float r0 = hsum256(_mm256_add_ps(s0a, s0b)), r1 = hsum256(_mm256_add_ps(s1a, s1b));
    float r2 = hsum256(_mm256_add_ps(s2a, s2b)), r3 = hsum256(_mm256_add_ps(s3a, s3b));
    float r4 = hsum256(_mm256_add_ps(s4a, s4b)), r5 = hsum256(_mm256_add_ps(s5a, s5b));
    float r6 = hsum256(_mm256_add_ps(s6a, s6b)), r7 = hsum256(_mm256_add_ps(s7a, s7b));
    for (; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]); r0 += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]); r1 += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]); r2 += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]); r3 += e3 * e3;
        float e4 = qa - fp16_to_float(x4[i]); r4 += e4 * e4;
        float e5 = qa - fp16_to_float(x5[i]); r5 += e5 * e5;
        float e6 = qa - fp16_to_float(x6[i]); r6 += e6 * e6;
        float e7 = qa - fp16_to_float(x7[i]); r7 += e7 * e7;
    }
    out[0] = (alive & 0x01u) ? p0 + r0 : kInf;
    out[1] = (alive & 0x02u) ? p1 + r1 : kInf;
    out[2] = (alive & 0x04u) ? p2 + r2 : kInf;
    out[3] = (alive & 0x08u) ? p3 + r3 : kInf;
    out[4] = (alive & 0x10u) ? p4 + r4 : kInf;
    out[5] = (alive & 0x20u) ? p5 + r5 : kInf;
    out[6] = (alive & 0x40u) ? p6 + r6 : kInf;
    out[7] = (alive & 0x80u) ? p7 + r7 : kInf;
#else
    // scalar fallback
    float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
    float p4 = 0.f, p5 = 0.f, p6 = 0.f, p7 = 0.f;
    for (int i = 0; i < half; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]); p0 += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]); p1 += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]); p2 += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]); p3 += e3 * e3;
        float e4 = qa - fp16_to_float(x4[i]); p4 += e4 * e4;
        float e5 = qa - fp16_to_float(x5[i]); p5 += e5 * e5;
        float e6 = qa - fp16_to_float(x6[i]); p6 += e6 * e6;
        float e7 = qa - fp16_to_float(x7[i]); p7 += e7 * e7;
    }
    const uint8_t alive = ((p0 <= threshold) ? 0x01u : 0u)
                        | ((p1 <= threshold) ? 0x02u : 0u)
                        | ((p2 <= threshold) ? 0x04u : 0u)
                        | ((p3 <= threshold) ? 0x08u : 0u)
                        | ((p4 <= threshold) ? 0x10u : 0u)
                        | ((p5 <= threshold) ? 0x20u : 0u)
                        | ((p6 <= threshold) ? 0x40u : 0u)
                        | ((p7 <= threshold) ? 0x80u : 0u);
    if (!alive) { out[0]=out[1]=out[2]=out[3]=out[4]=out[5]=out[6]=out[7]=kInf; return; }
    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
    float r4 = 0.f, r5 = 0.f, r6 = 0.f, r7 = 0.f;
    for (int i = half; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]); r0 += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]); r1 += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]); r2 += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]); r3 += e3 * e3;
        float e4 = qa - fp16_to_float(x4[i]); r4 += e4 * e4;
        float e5 = qa - fp16_to_float(x5[i]); r5 += e5 * e5;
        float e6 = qa - fp16_to_float(x6[i]); r6 += e6 * e6;
        float e7 = qa - fp16_to_float(x7[i]); r7 += e7 * e7;
    }
    out[0] = (alive & 0x01u) ? p0 + r0 : kInf;
    out[1] = (alive & 0x02u) ? p1 + r1 : kInf;
    out[2] = (alive & 0x04u) ? p2 + r2 : kInf;
    out[3] = (alive & 0x08u) ? p3 + r3 : kInf;
    out[4] = (alive & 0x10u) ? p4 + r4 : kInf;
    out[5] = (alive & 0x20u) ? p5 + r5 : kInf;
    out[6] = (alive & 0x40u) ? p6 + r6 : kInf;
    out[7] = (alive & 0x80u) ? p7 + r7 : kInf;
#endif
}

// 8-way batch inner product: float32 query vs eight fp16 DB vectors.
// Amortises query loads across 8 vectors (same approach as ip_f32_fp16_4x).
// AVX-512F: 2x-unrolled, 32 fp16/iter per vector. F16C: 2x-unrolled, 16 fp16/iter.
// out[0..7] receive the eight inner products.
inline void ip_f32_fp16_8x(const float* __restrict__ q,
                            const uint16_t* __restrict__ x0,
                            const uint16_t* __restrict__ x1,
                            const uint16_t* __restrict__ x2,
                            const uint16_t* __restrict__ x3,
                            const uint16_t* __restrict__ x4,
                            const uint16_t* __restrict__ x5,
                            const uint16_t* __restrict__ x6,
                            const uint16_t* __restrict__ x7,
                            int D, float* __restrict__ out) {
#if defined(__AVX512F__)
    __m512 s0a = _mm512_setzero_ps(), s0b = _mm512_setzero_ps();
    __m512 s1a = _mm512_setzero_ps(), s1b = _mm512_setzero_ps();
    __m512 s2a = _mm512_setzero_ps(), s2b = _mm512_setzero_ps();
    __m512 s3a = _mm512_setzero_ps(), s3b = _mm512_setzero_ps();
    __m512 s4a = _mm512_setzero_ps(), s4b = _mm512_setzero_ps();
    __m512 s5a = _mm512_setzero_ps(), s5b = _mm512_setzero_ps();
    __m512 s6a = _mm512_setzero_ps(), s6b = _mm512_setzero_ps();
    __m512 s7a = _mm512_setzero_ps(), s7b = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        __m512 qv0 = _mm512_loadu_ps(q + i), qv1 = _mm512_loadu_ps(q + i + 16);
        s0a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))),      s0a);
        s0b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i + 16))), s0b);
        s1a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))),      s1a);
        s1b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i + 16))), s1b);
        s2a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))),      s2a);
        s2b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i + 16))), s2b);
        s3a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))),      s3a);
        s3b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i + 16))), s3b);
        s4a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i))),      s4a);
        s4b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i + 16))), s4b);
        s5a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i))),      s5a);
        s5b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i + 16))), s5b);
        s6a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i))),      s6a);
        s6b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i + 16))), s6b);
        s7a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i))),      s7a);
        s7b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i + 16))), s7b);
    }
    __m512 s0 = _mm512_add_ps(s0a, s0b), s1 = _mm512_add_ps(s1a, s1b);
    __m512 s2 = _mm512_add_ps(s2a, s2b), s3 = _mm512_add_ps(s3a, s3b);
    __m512 s4 = _mm512_add_ps(s4a, s4b), s5 = _mm512_add_ps(s5a, s5b);
    __m512 s6 = _mm512_add_ps(s6a, s6b), s7 = _mm512_add_ps(s7a, s7b);
    for (; i + 16 <= D; i += 16) {
        __m512 qv = _mm512_loadu_ps(q + i);
        s0 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))), s0);
        s1 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))), s1);
        s2 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))), s2);
        s3 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))), s3);
        s4 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i))), s4);
        s5 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i))), s5);
        s6 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i))), s6);
        s7 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i))), s7);
    }
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    if (i < D) {
        const __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
        const __m512 qv = _mm512_maskz_loadu_ps(mask, q + i);
        s0 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x0 + i)), s0);
        s1 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x1 + i)), s1);
        s2 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x2 + i)), s2);
        s3 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x3 + i)), s3);
        s4 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x4 + i)), s4);
        s5 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x5 + i)), s5);
        s6 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x6 + i)), s6);
        s7 = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x7 + i)), s7);
        i = D;
    }
#endif
    hsum4_ps_avx512(s0, s1, s2, s3, out);
    hsum4_ps_avx512(s4, s5, s6, s7, out + 4);
    for (; i < D; ++i) {
        float qa = q[i];
        out[0] += qa * fp16_to_float(x0[i]); out[1] += qa * fp16_to_float(x1[i]);
        out[2] += qa * fp16_to_float(x2[i]); out[3] += qa * fp16_to_float(x3[i]);
        out[4] += qa * fp16_to_float(x4[i]); out[5] += qa * fp16_to_float(x5[i]);
        out[6] += qa * fp16_to_float(x6[i]); out[7] += qa * fp16_to_float(x7[i]);
    }
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 s0a = _mm256_setzero_ps(), s0b = _mm256_setzero_ps();
    __m256 s1a = _mm256_setzero_ps(), s1b = _mm256_setzero_ps();
    __m256 s2a = _mm256_setzero_ps(), s2b = _mm256_setzero_ps();
    __m256 s3a = _mm256_setzero_ps(), s3b = _mm256_setzero_ps();
    __m256 s4a = _mm256_setzero_ps(), s4b = _mm256_setzero_ps();
    __m256 s5a = _mm256_setzero_ps(), s5b = _mm256_setzero_ps();
    __m256 s6a = _mm256_setzero_ps(), s6b = _mm256_setzero_ps();
    __m256 s7a = _mm256_setzero_ps(), s7b = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        __m256 qv0 = _mm256_loadu_ps(q + i), qv1 = _mm256_loadu_ps(q + i + 8);
        s0a = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i))),     s0a);
        s0b = _mm256_fmadd_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i + 8))), s0b);
        s1a = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i))),     s1a);
        s1b = _mm256_fmadd_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i + 8))), s1b);
        s2a = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i))),     s2a);
        s2b = _mm256_fmadd_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i + 8))), s2b);
        s3a = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i))),     s3a);
        s3b = _mm256_fmadd_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i + 8))), s3b);
        s4a = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x4 + i))),     s4a);
        s4b = _mm256_fmadd_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x4 + i + 8))), s4b);
        s5a = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x5 + i))),     s5a);
        s5b = _mm256_fmadd_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x5 + i + 8))), s5b);
        s6a = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x6 + i))),     s6a);
        s6b = _mm256_fmadd_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x6 + i + 8))), s6b);
        s7a = _mm256_fmadd_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x7 + i))),     s7a);
        s7b = _mm256_fmadd_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x7 + i + 8))), s7b);
    }
    hsum4_ps_avx2(_mm256_add_ps(s0a, s0b), _mm256_add_ps(s1a, s1b),
                  _mm256_add_ps(s2a, s2b), _mm256_add_ps(s3a, s3b), out);
    hsum4_ps_avx2(_mm256_add_ps(s4a, s4b), _mm256_add_ps(s5a, s5b),
                  _mm256_add_ps(s6a, s6b), _mm256_add_ps(s7a, s7b), out + 4);
    for (; i < D; ++i) {
        float qa = q[i];
        out[0] += qa * fp16_to_float(x0[i]); out[1] += qa * fp16_to_float(x1[i]);
        out[2] += qa * fp16_to_float(x2[i]); out[3] += qa * fp16_to_float(x3[i]);
        out[4] += qa * fp16_to_float(x4[i]); out[5] += qa * fp16_to_float(x5[i]);
        out[6] += qa * fp16_to_float(x6[i]); out[7] += qa * fp16_to_float(x7[i]);
    }
#else
    out[0] = out[1] = out[2] = out[3] = 0.f;
    out[4] = out[5] = out[6] = out[7] = 0.f;
    for (int i = 0; i < D; ++i) {
        float qa = q[i];
        out[0] += qa * fp16_to_float(x0[i]); out[1] += qa * fp16_to_float(x1[i]);
        out[2] += qa * fp16_to_float(x2[i]); out[3] += qa * fp16_to_float(x3[i]);
        out[4] += qa * fp16_to_float(x4[i]); out[5] += qa * fp16_to_float(x5[i]);
        out[6] += qa * fp16_to_float(x6[i]); out[7] += qa * fp16_to_float(x7[i]);
    }
#endif
}

// ============================================================================
// Exact uint8 L2^2 kernels: x_s8[d] = int8_t(int(x_u8[d]) - 128), q_u8[d] in [0, 255].
// Identity: ||q - x||^2 = float(q_nsq + x_nsq - 2 * (dot(q_u8, x_s8) + q_sum128))
// where q_sum128 = 128 * sum(q_u8). Requires d_pad % 64 == 0 with trailing zeros.
// ============================================================================
// Exact uint8 / int8 L2^2 helpers with optional descending-nz permutation and
// effective padded dimension (zero trailing chunks truncated).
// Zero saturation on AVX-512 VNNI, AVX-512BW, AVX2, and scalar for D <= 4096.
// ============================================================================
inline bool try_quantize_query_u8_exact_perm(const float* __restrict__ q, int D, int d_pad,
                                             const uint32_t* __restrict__ perm,
                                             uint8_t* __restrict__ q_u8,
                                             int32_t* __restrict__ q_nsq,
                                             int32_t* __restrict__ q_sum128,
                                             int* __restrict__ out_dpad_eff) {
    int32_t nsq = 0;
    int32_t sum = 0;
    int d = 0;
    if (!perm) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
        {
            const __m512 vzero = _mm512_setzero_ps();
            const __m512 v255  = _mm512_set1_ps(255.0f);
            __m512i vsum = _mm512_setzero_si512();
            __m512i vnsq = _mm512_setzero_si512();
            for (; d + 16 <= D; d += 16) {
                const __m512 vf = _mm512_loadu_ps(q + d);
                const __mmask16 m_ge = _mm512_cmp_ps_mask(vf, vzero, _CMP_GE_OQ);
                const __mmask16 m_le = _mm512_cmp_ps_mask(vf, v255, _CMP_LE_OQ);
                const __m512i vi = _mm512_cvttps_epi32(vf);
                const __mmask16 m_int = _mm512_cmp_ps_mask(_mm512_cvtepi32_ps(vi), vf, _CMP_EQ_OQ);
                if ((m_ge & m_le & m_int) != 0xFFFF) return false;
                vsum = _mm512_add_epi32(vsum, vi);
                vnsq = _mm512_add_epi32(vnsq, _mm512_mullo_epi32(vi, vi));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(q_u8 + d), _mm512_cvtepi32_epi8(vi));
            }
            sum += _mm512_reduce_add_epi32(vsum);
            nsq += _mm512_reduce_add_epi32(vnsq);
        }
#elif defined(__AVX2__)
        {
            const __m256 vzero = _mm256_setzero_ps();
            const __m256 v255  = _mm256_set1_ps(255.0f);
            __m256i vsum = _mm256_setzero_si256();
            __m256i vnsq = _mm256_setzero_si256();
            for (; d + 8 <= D; d += 8) {
                const __m256 vf = _mm256_loadu_ps(q + d);
                const __m256i vi = _mm256_cvttps_epi32(vf);
                const __m256 ok_v = _mm256_and_ps(
                    _mm256_and_ps(_mm256_cmp_ps(vf, vzero, _CMP_GE_OQ),
                                  _mm256_cmp_ps(vf, v255, _CMP_LE_OQ)),
                    _mm256_cmp_ps(_mm256_cvtepi32_ps(vi), vf, _CMP_EQ_OQ));
                if (_mm256_movemask_ps(ok_v) != 0xFF) return false;
                vsum = _mm256_add_epi32(vsum, vi);
                vnsq = _mm256_add_epi32(vnsq, _mm256_mullo_epi32(vi, vi));
                const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(vi), _mm256_extracti128_si256(vi, 1));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(q_u8 + d), _mm_packus_epi16(p16, p16));
            }
            auto hsum8 = [](__m256i v) -> int32_t {
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
                s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
                return _mm_cvtsi128_si32(s);
            };
            sum += hsum8(vsum);
            nsq += hsum8(vnsq);
        }
#endif
        for (; d < D; ++d) {
            const float v = q[d];
            if (!(v >= 0.f && v <= 255.f)) return false;
            const int iv = static_cast<int>(v);
            if (static_cast<float>(iv) != v) return false;
            q_u8[d] = static_cast<uint8_t>(iv);
            nsq += iv * iv;
            sum += iv;
        }
        if (d_pad > D) std::memset(q_u8 + D, 0, static_cast<size_t>(d_pad - D));
        *q_nsq = nsq;
        *q_sum128 = sum * 128;
        if (out_dpad_eff) *out_dpad_eff = d_pad;
        return true;
    }

    int last_nz_d = -1;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    {
        const __m512 vzero = _mm512_setzero_ps();
        const __m512 v255  = _mm512_set1_ps(255.0f);
        __m512i vsum = _mm512_setzero_si512();
        __m512i vnsq = _mm512_setzero_si512();
        for (; d + 16 <= D; d += 16) {
            const __m512 vf = _mm512_i32gather_ps(
                _mm512_loadu_si512(reinterpret_cast<const void*>(perm + d)), q, 4);
            const __mmask16 m_ge = _mm512_cmp_ps_mask(vf, vzero, _CMP_GE_OQ);
            const __mmask16 m_le = _mm512_cmp_ps_mask(vf, v255, _CMP_LE_OQ);
            const __m512i vi = _mm512_cvttps_epi32(vf);
            const __mmask16 m_int = _mm512_cmp_ps_mask(_mm512_cvtepi32_ps(vi), vf, _CMP_EQ_OQ);
            if ((m_ge & m_le & m_int) != 0xFFFF) return false;
            last_nz_d = (_mm512_test_epi32_mask(vi, vi) != 0) ? (d + 15) : last_nz_d;
            vsum = _mm512_add_epi32(vsum, vi);
            vnsq = _mm512_add_epi32(vnsq, _mm512_mullo_epi32(vi, vi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q_u8 + d), _mm512_cvtepi32_epi8(vi));
        }
        sum += _mm512_reduce_add_epi32(vsum);
        nsq += _mm512_reduce_add_epi32(vnsq);
    }
#elif defined(__AVX2__)
    {
        const __m256 vzero = _mm256_setzero_ps();
        const __m256 v255  = _mm256_set1_ps(255.0f);
        __m256i vsum = _mm256_setzero_si256();
        __m256i vnsq = _mm256_setzero_si256();
        for (; d + 8 <= D; d += 8) {
            const __m256 vf = _mm256_i32gather_ps(
                q, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(perm + d)), 4);
            const __m256i vi = _mm256_cvttps_epi32(vf);
            const __m256 ok_v = _mm256_and_ps(
                _mm256_and_ps(_mm256_cmp_ps(vf, vzero, _CMP_GE_OQ),
                              _mm256_cmp_ps(vf, v255, _CMP_LE_OQ)),
                _mm256_cmp_ps(_mm256_cvtepi32_ps(vi), vf, _CMP_EQ_OQ));
            if (_mm256_movemask_ps(ok_v) != 0xFF) return false;
            last_nz_d = (!_mm256_testz_si256(vi, vi)) ? (d + 7) : last_nz_d;
            vsum = _mm256_add_epi32(vsum, vi);
            vnsq = _mm256_add_epi32(vnsq, _mm256_mullo_epi32(vi, vi));
            const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(vi), _mm256_extracti128_si256(vi, 1));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(q_u8 + d), _mm_packus_epi16(p16, p16));
        }
        auto hsum8 = [](__m256i v) -> int32_t {
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            return _mm_cvtsi128_si32(s);
        };
        sum += hsum8(vsum);
        nsq += hsum8(vnsq);
    }
#endif
    for (; d < D; ++d) {
        const float v = q[perm[d]];
        if (!(v >= 0.f && v <= 255.f)) return false;
        const int iv = static_cast<int>(v);
        if (static_cast<float>(iv) != v) return false;
        q_u8[d] = static_cast<uint8_t>(iv);
        if (iv != 0) last_nz_d = d;
        nsq += iv * iv;
        sum += iv;
    }
    if (d_pad > D) std::memset(q_u8 + D, 0, static_cast<size_t>(d_pad - D));
    *q_nsq = nsq;
    *q_sum128 = sum * 128;
    if (out_dpad_eff) {
        const int eff = (last_nz_d < 0) ? 0 : ((last_nz_d + 64) & ~63);
        *out_dpad_eff = std::min(d_pad, eff);
    }
    return true;
}

inline bool try_quantize_query_u8_exact(const float* __restrict__ q, int D, int d_pad,
                                        uint8_t* __restrict__ q_u8,
                                        int32_t* __restrict__ q_nsq,
                                        int32_t* __restrict__ q_sum128) {
    return try_quantize_query_u8_exact_perm(q, D, d_pad, nullptr, q_u8, q_nsq, q_sum128, nullptr);
}

#if defined(__AVX512BW__)
inline __m128i hsum4_i32_avx512_vec(__m512i s0, __m512i s1, __m512i s2, __m512i s3) {
    const __m256i b0 = _mm256_add_epi32(_mm512_castsi512_si256(s0), _mm512_extracti64x4_epi64(s0, 1));
    const __m256i b1 = _mm256_add_epi32(_mm512_castsi512_si256(s1), _mm512_extracti64x4_epi64(s1, 1));
    const __m256i b2 = _mm256_add_epi32(_mm512_castsi512_si256(s2), _mm512_extracti64x4_epi64(s2, 1));
    const __m256i b3 = _mm256_add_epi32(_mm512_castsi512_si256(s3), _mm512_extracti64x4_epi64(s3, 1));
    const __m256i h01 = _mm256_hadd_epi32(b0, b1);
    const __m256i h23 = _mm256_hadd_epi32(b2, b3);
    const __m256i h   = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}
inline void hsum4_i32_avx512(__m512i s0, __m512i s1, __m512i s2, __m512i s3, int32_t out[4]) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), hsum4_i32_avx512_vec(s0, s1, s2, s3));
}
#endif
#if defined(__AVX2__)
inline __m128i hsum4_i32_avx2_vec(__m256i b0, __m256i b1, __m256i b2, __m256i b3) {
    const __m256i h01 = _mm256_hadd_epi32(b0, b1);
    const __m256i h23 = _mm256_hadd_epi32(b2, b3);
    const __m256i h   = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}
inline void hsum4_i32_avx2(__m256i b0, __m256i b1, __m256i b2, __m256i b3, int32_t out[4]) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), hsum4_i32_avx2_vec(b0, b1, b2, b3));
}
#endif

template <bool CHECK_ZERO = false>
inline int32_t dot_u8_s8(const uint8_t* __restrict__ q_u8,
                         const int8_t* __restrict__ x_s8, int d_pad) {
    int32_t dot = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m512i acc = _mm512_setzero_si512();
    if constexpr (!CHECK_ZERO) {
        if (d_pad == 128) {
            const __m512i vq0 = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8));
            const __m512i vq1 = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + 64));
            acc = _mm512_dpbusd_epi32(acc, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x_s8)));
            acc = _mm512_dpbusd_epi32(acc, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x_s8 + 64)));
            return _mm512_reduce_add_epi32(acc);
        }
    }
    for (int i = 0; i + 64 <= d_pad; i += 64) {
        const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i));
        if constexpr (CHECK_ZERO) {
            if (_mm512_test_epi8_mask(vq, vq) == 0) continue;
        }
        acc = _mm512_dpbusd_epi32(
            acc, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x_s8 + i)));
    }
    dot = _mm512_reduce_add_epi32(acc);
#elif defined(__AVX512BW__)
    __m512i acc_lo = _mm512_setzero_si512(), acc_hi = _mm512_setzero_si512();
    const __m512i m7f = _mm512_set1_epi8(0x7F);
    const __m512i m01 = _mm512_set1_epi8(0x01);
    const __m512i ones = _mm512_set1_epi16(1);
    for (int i = 0; i + 64 <= d_pad; i += 64) {
        const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i));
        if constexpr (CHECK_ZERO) {
            if (_mm512_test_epi8_mask(vq, vq) == 0) continue;
        }
        const __m512i vs = _mm512_loadu_si512(reinterpret_cast<const void*>(x_s8 + i));
        const __m512i q_lo = _mm512_and_si512(vq, m7f);
        const __m512i q_hi = _mm512_and_si512(_mm512_srli_epi16(vq, 7), m01);
        acc_lo = _mm512_add_epi32(acc_lo, _mm512_madd_epi16(_mm512_maddubs_epi16(q_lo, vs), ones));
        acc_hi = _mm512_add_epi32(acc_hi, _mm512_madd_epi16(_mm512_maddubs_epi16(q_hi, vs), ones));
    }
    dot = _mm512_reduce_add_epi32(_mm512_add_epi32(acc_lo, _mm512_slli_epi32(acc_hi, 7)));
#elif defined(__AVX2__)
    __m256i acc_lo = _mm256_setzero_si256(), acc_hi = _mm256_setzero_si256();
    const __m256i m7f = _mm256_set1_epi8(0x7F);
    const __m256i m01 = _mm256_set1_epi8(0x01);
    const __m256i ones = _mm256_set1_epi16(1);
    if constexpr (!CHECK_ZERO) {
        if (d_pad == 128) {
            auto step32 = [&](int off) __attribute__((always_inline)) {
                const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + off));
                const __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_s8 + off));
                const __m256i q_lo = _mm256_and_si256(vq, m7f);
                const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(vq, 7), m01);
                acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, vs), ones));
                acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, vs), ones));
            };
            step32(0); step32(32); step32(64); step32(96);
            const __m256i tot = _mm256_add_epi32(acc_lo, _mm256_slli_epi32(acc_hi, 7));
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(tot), _mm256_extracti128_si256(tot, 1));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            return _mm_cvtsi128_si32(s);
        }
    }
    for (int i = 0; i + 32 <= d_pad; i += 32) {
        const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + i));
        if constexpr (CHECK_ZERO) {
            if (_mm256_testz_si256(vq, vq)) continue;
        }
        const __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_s8 + i));
        const __m256i q_lo = _mm256_and_si256(vq, m7f);
        const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(vq, 7), m01);
        acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, vs), ones));
        acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, vs), ones));
    }
    const __m256i tot = _mm256_add_epi32(acc_lo, _mm256_slli_epi32(acc_hi, 7));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(tot), _mm256_extracti128_si256(tot, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    dot = _mm_cvtsi128_si32(s);
#else
    for (int i = 0; i < d_pad; ++i)
        dot += static_cast<int32_t>(q_u8[i]) * static_cast<int32_t>(x_s8[i]);
#endif
    return dot;
}

template <bool CHECK_ZERO = false>
inline float l2_sq_u8_s8(const uint8_t* __restrict__ q_u8, int32_t q_nsq, int32_t q_sum128,
                         const int8_t* __restrict__ x_s8, int32_t x_nsq, int d_pad) {
    const int32_t dot = dot_u8_s8<CHECK_ZERO>(q_u8, x_s8, d_pad);
    return static_cast<float>(q_nsq + x_nsq - 2 * (dot + q_sum128));
}

template <bool CHECK_ZERO = false>
inline void l2_sq_u8_s8_4x(const uint8_t* __restrict__ q_u8, int32_t q_nsq, int32_t q_sum128,
                            const int8_t* __restrict__ x0, const int8_t* __restrict__ x1,
                            const int8_t* __restrict__ x2, const int8_t* __restrict__ x3,
                            const int32_t x_nsq[4], int d_pad, float* __restrict__ out) {
    int32_t dots[4];
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    if constexpr (!CHECK_ZERO) {
        if (d_pad == 128) {
            const __m512i vq0 = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8));
            const __m512i vq1 = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + 64));
            a0 = _mm512_dpbusd_epi32(a0, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x0)));
            a1 = _mm512_dpbusd_epi32(a1, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x1)));
            a2 = _mm512_dpbusd_epi32(a2, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x2)));
            a3 = _mm512_dpbusd_epi32(a3, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x3)));
            a0 = _mm512_dpbusd_epi32(a0, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x0 + 64)));
            a1 = _mm512_dpbusd_epi32(a1, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x1 + 64)));
            a2 = _mm512_dpbusd_epi32(a2, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x2 + 64)));
            a3 = _mm512_dpbusd_epi32(a3, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x3 + 64)));
            hsum4_i32_avx512(a0, a1, a2, a3, dots);
            for (int j = 0; j < 4; ++j)
                out[j] = static_cast<float>(q_nsq + x_nsq[j] - 2 * (dots[j] + q_sum128));
            return;
        }
    }
    for (int i = 0; i + 64 <= d_pad; i += 64) {
        const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i));
        if constexpr (CHECK_ZERO) {
            if (_mm512_test_epi8_mask(vq, vq) == 0) continue;
        }
        a0 = _mm512_dpbusd_epi32(a0, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x0 + i)));
        a1 = _mm512_dpbusd_epi32(a1, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x1 + i)));
        a2 = _mm512_dpbusd_epi32(a2, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x2 + i)));
        a3 = _mm512_dpbusd_epi32(a3, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x3 + i)));
    }
    hsum4_i32_avx512(a0, a1, a2, a3, dots);
#elif defined(__AVX512BW__)
    __m512i lo0 = _mm512_setzero_si512(), lo1 = _mm512_setzero_si512();
    __m512i lo2 = _mm512_setzero_si512(), lo3 = _mm512_setzero_si512();
    __m512i hi0 = _mm512_setzero_si512(), hi1 = _mm512_setzero_si512();
    __m512i hi2 = _mm512_setzero_si512(), hi3 = _mm512_setzero_si512();
    const __m512i m7f = _mm512_set1_epi8(0x7F), m01 = _mm512_set1_epi8(0x01), ones = _mm512_set1_epi16(1);
    for (int i = 0; i + 64 <= d_pad; i += 64) {
        const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i));
        if constexpr (CHECK_ZERO) {
            if (_mm512_test_epi8_mask(vq, vq) == 0) continue;
        }
        const __m512i ql = _mm512_and_si512(vq, m7f);
        const __m512i qh = _mm512_and_si512(_mm512_srli_epi16(vq, 7), m01);
        const __m512i s0 = _mm512_loadu_si512(reinterpret_cast<const void*>(x0 + i));
        const __m512i s1 = _mm512_loadu_si512(reinterpret_cast<const void*>(x1 + i));
        const __m512i s2 = _mm512_loadu_si512(reinterpret_cast<const void*>(x2 + i));
        const __m512i s3 = _mm512_loadu_si512(reinterpret_cast<const void*>(x3 + i));
        lo0 = _mm512_add_epi32(lo0, _mm512_madd_epi16(_mm512_maddubs_epi16(ql, s0), ones));
        lo1 = _mm512_add_epi32(lo1, _mm512_madd_epi16(_mm512_maddubs_epi16(ql, s1), ones));
        lo2 = _mm512_add_epi32(lo2, _mm512_madd_epi16(_mm512_maddubs_epi16(ql, s2), ones));
        lo3 = _mm512_add_epi32(lo3, _mm512_madd_epi16(_mm512_maddubs_epi16(ql, s3), ones));
        hi0 = _mm512_add_epi32(hi0, _mm512_madd_epi16(_mm512_maddubs_epi16(qh, s0), ones));
        hi1 = _mm512_add_epi32(hi1, _mm512_madd_epi16(_mm512_maddubs_epi16(qh, s1), ones));
        hi2 = _mm512_add_epi32(hi2, _mm512_madd_epi16(_mm512_maddubs_epi16(qh, s2), ones));
        hi3 = _mm512_add_epi32(hi3, _mm512_madd_epi16(_mm512_maddubs_epi16(qh, s3), ones));
    }
    hsum4_i32_avx512(
        _mm512_add_epi32(lo0, _mm512_slli_epi32(hi0, 7)),
        _mm512_add_epi32(lo1, _mm512_slli_epi32(hi1, 7)),
        _mm512_add_epi32(lo2, _mm512_slli_epi32(hi2, 7)),
        _mm512_add_epi32(lo3, _mm512_slli_epi32(hi3, 7)), dots);
#elif defined(__AVX2__)
    __m256i lo0 = _mm256_setzero_si256(), lo1 = _mm256_setzero_si256();
    __m256i lo2 = _mm256_setzero_si256(), lo3 = _mm256_setzero_si256();
    __m256i hi0 = _mm256_setzero_si256(), hi1 = _mm256_setzero_si256();
    __m256i hi2 = _mm256_setzero_si256(), hi3 = _mm256_setzero_si256();
    const __m256i m7f = _mm256_set1_epi8(0x7F), m01 = _mm256_set1_epi8(0x01), ones = _mm256_set1_epi16(1);
    auto step32_4x = [&](int off) __attribute__((always_inline)) {
        const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + off));
        const __m256i ql = _mm256_and_si256(vq, m7f);
        const __m256i qh = _mm256_and_si256(_mm256_srli_epi16(vq, 7), m01);
        const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off));
        const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + off));
        const __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2 + off));
        const __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3 + off));
        lo0 = _mm256_add_epi32(lo0, _mm256_madd_epi16(_mm256_maddubs_epi16(ql, s0), ones));
        lo1 = _mm256_add_epi32(lo1, _mm256_madd_epi16(_mm256_maddubs_epi16(ql, s1), ones));
        lo2 = _mm256_add_epi32(lo2, _mm256_madd_epi16(_mm256_maddubs_epi16(ql, s2), ones));
        lo3 = _mm256_add_epi32(lo3, _mm256_madd_epi16(_mm256_maddubs_epi16(ql, s3), ones));
        hi0 = _mm256_add_epi32(hi0, _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s0), ones));
        hi1 = _mm256_add_epi32(hi1, _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s1), ones));
        hi2 = _mm256_add_epi32(hi2, _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s2), ones));
        hi3 = _mm256_add_epi32(hi3, _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s3), ones));
    };
    if constexpr (!CHECK_ZERO) {
        if (d_pad == 128) {
            step32_4x(0); step32_4x(32); step32_4x(64); step32_4x(96);
        } else {
            for (int i = 0; i + 32 <= d_pad; i += 32) step32_4x(i);
        }
    } else {
        for (int i = 0; i + 32 <= d_pad; i += 32) {
            const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + i));
            if (_mm256_testz_si256(vq, vq)) continue;
            step32_4x(i);
        }
    }
    hsum4_i32_avx2(
        _mm256_add_epi32(lo0, _mm256_slli_epi32(hi0, 7)),
        _mm256_add_epi32(lo1, _mm256_slli_epi32(hi1, 7)),
        _mm256_add_epi32(lo2, _mm256_slli_epi32(hi2, 7)),
        _mm256_add_epi32(lo3, _mm256_slli_epi32(hi3, 7)), dots);
#else
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int i = 0; i < d_pad; ++i) {
        const int32_t qv = static_cast<int32_t>(q_u8[i]);
        d0 += qv * static_cast<int32_t>(x0[i]);
        d1 += qv * static_cast<int32_t>(x1[i]);
        d2 += qv * static_cast<int32_t>(x2[i]);
        d3 += qv * static_cast<int32_t>(x3[i]);
    }
    dots[0] = d0; dots[1] = d1; dots[2] = d2; dots[3] = d3;
#endif
    for (int j = 0; j < 4; ++j)
        out[j] = static_cast<float>(q_nsq + x_nsq[j] - 2 * (dots[j] + q_sum128));
}

template <bool CHECK_ZERO = false>
inline void l2_sq_u8_s8_8x(const uint8_t* __restrict__ q_u8, int32_t q_nsq, int32_t q_sum128,
                            const int8_t* const x[8], const int32_t x_nsq[8],
                            int d_pad, float* __restrict__ out) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
    __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
    if constexpr (!CHECK_ZERO) {
        if (d_pad == 128) {
            const __m512i vq0 = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8));
            const __m512i vq1 = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + 64));
            a0 = _mm512_dpbusd_epi32(a0, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x[0])));
            a1 = _mm512_dpbusd_epi32(a1, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x[1])));
            a2 = _mm512_dpbusd_epi32(a2, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x[2])));
            a3 = _mm512_dpbusd_epi32(a3, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x[3])));
            a4 = _mm512_dpbusd_epi32(a4, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x[4])));
            a5 = _mm512_dpbusd_epi32(a5, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x[5])));
            a6 = _mm512_dpbusd_epi32(a6, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x[6])));
            a7 = _mm512_dpbusd_epi32(a7, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x[7])));
            a0 = _mm512_dpbusd_epi32(a0, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x[0] + 64)));
            a1 = _mm512_dpbusd_epi32(a1, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x[1] + 64)));
            a2 = _mm512_dpbusd_epi32(a2, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x[2] + 64)));
            a3 = _mm512_dpbusd_epi32(a3, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x[3] + 64)));
            a4 = _mm512_dpbusd_epi32(a4, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x[4] + 64)));
            a5 = _mm512_dpbusd_epi32(a5, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x[5] + 64)));
            a6 = _mm512_dpbusd_epi32(a6, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x[6] + 64)));
            a7 = _mm512_dpbusd_epi32(a7, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x[7] + 64)));
            int32_t dots[8];
            hsum4_i32_avx512(a0, a1, a2, a3, dots);
            hsum4_i32_avx512(a4, a5, a6, a7, dots + 4);
            for (int j = 0; j < 8; ++j)
                out[j] = static_cast<float>(q_nsq + x_nsq[j] - 2 * (dots[j] + q_sum128));
            return;
        }
    }
    for (int i = 0; i + 64 <= d_pad; i += 64) {
        const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i));
        if constexpr (CHECK_ZERO) {
            if (_mm512_test_epi8_mask(vq, vq) == 0) continue;
        }
        a0 = _mm512_dpbusd_epi32(a0, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[0] + i)));
        a1 = _mm512_dpbusd_epi32(a1, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[1] + i)));
        a2 = _mm512_dpbusd_epi32(a2, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[2] + i)));
        a3 = _mm512_dpbusd_epi32(a3, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[3] + i)));
        a4 = _mm512_dpbusd_epi32(a4, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[4] + i)));
        a5 = _mm512_dpbusd_epi32(a5, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[5] + i)));
        a6 = _mm512_dpbusd_epi32(a6, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[6] + i)));
        a7 = _mm512_dpbusd_epi32(a7, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[7] + i)));
    }
    int32_t dots[8];
    hsum4_i32_avx512(a0, a1, a2, a3, dots);
    hsum4_i32_avx512(a4, a5, a6, a7, dots + 4);
    for (int j = 0; j < 8; ++j)
        out[j] = static_cast<float>(q_nsq + x_nsq[j] - 2 * (dots[j] + q_sum128));
#else
    l2_sq_u8_s8_4x<CHECK_ZERO>(q_u8, q_nsq, q_sum128, x[0], x[1], x[2], x[3], x_nsq, d_pad, out);
    l2_sq_u8_s8_4x<CHECK_ZERO>(q_u8, q_nsq, q_sum128, x[4], x[5], x[6], x[7], x_nsq + 4, d_pad, out + 4);
#endif
}

} // namespace ArcFlare
