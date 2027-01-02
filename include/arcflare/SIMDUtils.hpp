// include/arcflare/SIMDUtils.hpp
// Low-level SIMD utility functions used throughout ArcFlare.
//
// Provides:
//   l2_sq()          — float32 squared L2 distance, 4-tier SIMD dispatch (AVX-512 -> AVX2 -> SSE2 -> scalar)
//   l2_sq_f32_fp16() — fp32 query vs fp16-packed vector, used for exact reranking
//
// The fp16 path exists because ArcFlare stores raw flat vectors in fp16 (ArcFlareIndex::raw_flat_)
// to halve memory footprint; the F16C instruction converts on-the-fly during distance computation.
#pragma once
#include "arcflare/Compiler.hpp"
#include "arcflare/VectorRecord.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__AVX__)
#include <immintrin.h>
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
#include <emmintrin.h>
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
#include <arm_neon.h>
#elif defined(__wasm_simd128__) && !defined(ARCFLARE_DISABLE_SIMD)
#include <wasm_simd128.h>
#endif

namespace ArcFlare {

// Portable spin-wait hint for x86_64 and ARM64.
inline __attribute__((always_inline)) void af_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

#if defined(__wasm_simd128__) && !defined(ARCFLARE_DISABLE_SIMD)
inline __attribute__((always_inline)) float hsum_f32x4(v128_t v) noexcept {
    const v128_t sh1 = wasm_i32x4_shuffle(v, v, 2, 3, 0, 1);
    const v128_t s1 = wasm_f32x4_add(v, sh1);
    const v128_t sh2 = wasm_i32x4_shuffle(s1, s1, 1, 0, 3, 2);
    return wasm_f32x4_extract_lane(wasm_f32x4_add(s1, sh2), 0);
}
inline __attribute__((always_inline)) int32_t hsum_i32x4(v128_t v) noexcept {
    const v128_t sh1 = wasm_i32x4_shuffle(v, v, 2, 3, 0, 1);
    const v128_t s1 = wasm_i32x4_add(v, sh1);
    const v128_t sh2 = wasm_i32x4_shuffle(s1, s1, 1, 0, 3, 2);
    return wasm_i32x4_extract_lane(wasm_i32x4_add(s1, sh2), 0);
}
#endif

// Portable prefetch hints (L1/T0 and L2/T1). Note: af_pf_l1 is defined in IndexSearchInternal.hpp.
inline __attribute__((always_inline)) void af_pf_t0(const void* p) noexcept {
    __builtin_prefetch(p, 0, 3);
}
inline __attribute__((always_inline)) void af_pf_t1(const void* p) noexcept {
    __builtin_prefetch(p, 0, 2);
}

#if defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
#if defined(__FMA__)
inline __attribute__((always_inline)) __m128 af_fmadd128(__m128 a, __m128 b, __m128 c) {
    return _mm_fmadd_ps(a, b, c);
}
inline __attribute__((always_inline)) __m128 af_fnmadd128(__m128 a, __m128 b, __m128 c) {
    return _mm_fnmadd_ps(a, b, c);
}
#else
inline __attribute__((always_inline)) __m128 af_fmadd128(__m128 a, __m128 b, __m128 c) {
    return _mm_add_ps(_mm_mul_ps(a, b), c);
}
inline __attribute__((always_inline)) __m128 af_fnmadd128(__m128 a, __m128 b, __m128 c) {
    return _mm_sub_ps(c, _mm_mul_ps(a, b));
}
#endif
// Horizontal sum helpers (always_inline so zero call overhead in distance kernels).
inline __attribute__((always_inline)) float hsum_ps_sse(__m128 s) {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
inline __attribute__((always_inline)) int32_t hsum_i32_sse(__m128i s) {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
inline __attribute__((always_inline)) int af_cmplt_mask4(__m128 a, __m128 b) {
#if defined(__AVX512VL__)
    return static_cast<int>(_mm_cmp_ps_mask(a, b, _CMP_LT_OQ));
#else
    return _mm_movemask_ps(_mm_cmplt_ps(a, b));
#endif
}
inline __attribute__((always_inline)) int af_cmpgt_i32_mask4(__m128i a, __m128i b) {
#if defined(__AVX512VL__)
    return static_cast<int>(_mm_cmpgt_epi32_mask(a, b));
#else
    return _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(a, b)));
#endif
}
#endif

#if defined(__AVX__)
inline __attribute__((always_inline)) float hsum_ps_avx2(__m256 v) {
    return hsum_ps_sse(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)));
}
inline __attribute__((always_inline)) float hmin_ps_avx2(__m256 v) {
    __m128 m = _mm_min_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_min_ps(m, _mm_movehl_ps(m, m));
    m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}
inline __attribute__((always_inline)) float hmax_ps_avx2(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}
// Parallel horizontal sum of 4 AVX float vectors -> out[0..3] (1-uop unpack+add, avoids microcoded vhaddps).
inline __attribute__((always_inline)) void hsum4_ps_avx2(__m256 q0, __m256 q1, __m256 q2, __m256 q3,
                                                         float* __restrict__ out) {
    const __m256 s01 = _mm256_add_ps(_mm256_unpacklo_ps(q0, q1), _mm256_unpackhi_ps(q0, q1));
    const __m256 s23 = _mm256_add_ps(_mm256_unpacklo_ps(q2, q3), _mm256_unpackhi_ps(q2, q3));
    const __m256 sum =
        _mm256_add_ps(_mm256_castpd_ps(_mm256_unpacklo_pd(_mm256_castps_pd(s01), _mm256_castps_pd(s23))),
                      _mm256_castpd_ps(_mm256_unpackhi_pd(_mm256_castps_pd(s01), _mm256_castps_pd(s23))));
    const __m128 res = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    _mm_storeu_ps(out, res);
}
#if defined(__FMA__)
inline __attribute__((always_inline)) __m256 af_fmadd256(__m256 a, __m256 b, __m256 c) {
    return _mm256_fmadd_ps(a, b, c);
}
inline __attribute__((always_inline)) __m256 af_fnmadd256(__m256 a, __m256 b, __m256 c) {
    return _mm256_fnmadd_ps(a, b, c);
}
inline __attribute__((always_inline)) __m256 af_fmsub256(__m256 a, __m256 b, __m256 c) {
    return _mm256_fmsub_ps(a, b, c);
}
#else
inline __attribute__((always_inline)) __m256 af_fmadd256(__m256 a, __m256 b, __m256 c) {
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
}
inline __attribute__((always_inline)) __m256 af_fnmadd256(__m256 a, __m256 b, __m256 c) {
    return _mm256_sub_ps(c, _mm256_mul_ps(a, b));
}
inline __attribute__((always_inline)) __m256 af_fmsub256(__m256 a, __m256 b, __m256 c) {
    return _mm256_sub_ps(_mm256_mul_ps(a, b), c);
}
#endif
inline __attribute__((always_inline)) int af_cmplt_mask8(__m256 a, __m256 b) {
#if defined(__AVX512VL__)
    return static_cast<int>(_mm256_cmp_ps_mask(a, b, _CMP_LT_OQ));
#else
    return _mm256_movemask_ps(_mm256_cmp_ps(a, b, _CMP_LT_OQ));
#endif
}
inline __attribute__((always_inline)) int af_cmpgt_i32_mask8(__m256i a, __m256i b) {
#if defined(__AVX512VL__)
    return static_cast<int>(_mm256_cmpgt_epi32_mask(a, b));
#else
    return _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(a, b)));
#endif
}
#endif

#if defined(__AVX2__)
inline __attribute__((always_inline)) int32_t hsum_i32_avx2(__m256i v) {
    return hsum_i32_sse(_mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)));
}
#endif

#if defined(__AVX512F__)
// Parallel horizontal sum of 4 AVX-512 float vectors -> out[0..3] (pure AVX-512F, no DQ required).
inline __attribute__((always_inline)) void hsum4_ps_avx512(__m512 s0, __m512 s1, __m512 s2, __m512 s3,
                                                           float* __restrict__ out) {
    const __m256 q0 =
        _mm256_add_ps(_mm512_castps512_ps256(s0), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s0), 1)));
    const __m256 q1 =
        _mm256_add_ps(_mm512_castps512_ps256(s1), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s1), 1)));
    const __m256 q2 =
        _mm256_add_ps(_mm512_castps512_ps256(s2), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s2), 1)));
    const __m256 q3 =
        _mm256_add_ps(_mm512_castps512_ps256(s3), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s3), 1)));
    hsum4_ps_avx2(q0, q1, q2, q3, out);
}
#endif

// Squared L2 distance between two float32 vectors of dimension D.
// ISA dispatch (compile-time, 4-tier): AVX-512F (8-acc, 128 floats/iter) -> AVX2/AVX+FMA (4-acc, 32 floats/iter) ->
// SSE2 (4-acc, 16 floats/iter) -> scalar.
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
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48));
        __m512 d4 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 64), _mm512_loadu_ps(b + i + 64));
        __m512 d5 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 80), _mm512_loadu_ps(b + i + 80));
        __m512 d6 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 96), _mm512_loadu_ps(b + i + 96));
        __m512 d7 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 112), _mm512_loadu_ps(b + i + 112));
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2);
        s3 = _mm512_fmadd_ps(d3, d3, s3);
        s4 = _mm512_fmadd_ps(d4, d4, s4);
        s5 = _mm512_fmadd_ps(d5, d5, s5);
        s6 = _mm512_fmadd_ps(d6, d6, s6);
        s7 = _mm512_fmadd_ps(d7, d7, s7);
    }
    // Fold upper 4 accumulators into lower 4 before the smaller-tile fallback loops.
    s0 = _mm512_add_ps(s0, s4);
    s1 = _mm512_add_ps(s1, s5);
    s2 = _mm512_add_ps(s2, s6);
    s3 = _mm512_add_ps(s3, s7);
    for (; i + 64 <= D; i += 64) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48));
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2);
        s3 = _mm512_fmadd_ps(d3, d3, s3);
    }
    for (; i + 32 <= D; i += 32) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);
    }
    for (; i + 16 <= D; i += 16) {
        __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
    // Masked tail: D % 16 != 0. maskz_loadu_ps zeroes non-loaded lanes →
    // d=0 for those lanes → fmadd(0,0,s0)=s0, no spurious contribution.
    if (i < D) {
        __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
        __m512 d = _mm512_sub_ps(_mm512_maskz_loadu_ps(mask, a + i), _mm512_maskz_loadu_ps(mask, b + i));
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
#elif defined(__AVX__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        s0 = af_fmadd256(d0, d0, s0);
        s1 = af_fmadd256(d1, d1, s1);
        s2 = af_fmadd256(d2, d2, s2);
        s3 = af_fmadd256(d3, d3, s3);
    }
    for (; i + 8 <= D; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        s0 = af_fmadd256(d, d, s0);
    }
    float tail = 0.f;
    {
        __m128 t4 = _mm_setzero_ps();
        for (; i + 4 <= D; i += 4) {
            __m128 dd = _mm_sub_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i));
            t4 = af_fmadd128(dd, dd, t4);
        }
        tail = hsum_ps_sse(t4);
    }
    for (; i < D; ++i) {
        float d = a[i] - b[i];
        tail += d * d;
    }
    return hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3))) + tail;
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    __m128 s0 = _mm_setzero_ps(), s1 = _mm_setzero_ps();
    __m128 s2 = _mm_setzero_ps(), s3 = _mm_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        __m128 d0 = _mm_sub_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i));
        __m128 d1 = _mm_sub_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4));
        __m128 d2 = _mm_sub_ps(_mm_loadu_ps(a + i + 8), _mm_loadu_ps(b + i + 8));
        __m128 d3 = _mm_sub_ps(_mm_loadu_ps(a + i + 12), _mm_loadu_ps(b + i + 12));
        s0 = af_fmadd128(d0, d0, s0);
        s1 = af_fmadd128(d1, d1, s1);
        s2 = af_fmadd128(d2, d2, s2);
        s3 = af_fmadd128(d3, d3, s3);
    }
    s0 = _mm_add_ps(_mm_add_ps(s0, s1), _mm_add_ps(s2, s3));
    for (; i + 4 <= D; i += 4) {
        __m128 d = _mm_sub_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i));
        s0 = af_fmadd128(d, d, s0);
    }
    float tail = 0.f;
    for (; i < D; ++i) {
        float d = a[i] - b[i];
        tail += d * d;
    }
    return hsum_ps_sse(s0) + tail;
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        const float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        const float32x4_t d2 = vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        const float32x4_t d3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        s0 = vfmaq_f32(s0, d0, d0);
        s1 = vfmaq_f32(s1, d1, d1);
        s2 = vfmaq_f32(s2, d2, d2);
        s3 = vfmaq_f32(s3, d3, d3);
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; i + 4 <= D; i += 4) {
        const float32x4_t d = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        s0 = vfmaq_f32(s0, d, d);
    }
    float tail = 0.f;
    for (; i < D; ++i) {
        const float d = a[i] - b[i];
        tail += d * d;
    }
    return vaddvq_f32(s0) + tail;
#elif defined(__wasm_simd128__) && !defined(ARCFLARE_DISABLE_SIMD)
    v128_t s0 = wasm_f32x4_splat(0.0f), s1 = wasm_f32x4_splat(0.0f);
    v128_t s2 = wasm_f32x4_splat(0.0f), s3 = wasm_f32x4_splat(0.0f);
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        const v128_t d0 = wasm_f32x4_sub(wasm_v128_load(a + i), wasm_v128_load(b + i));
        const v128_t d1 = wasm_f32x4_sub(wasm_v128_load(a + i + 4), wasm_v128_load(b + i + 4));
        const v128_t d2 = wasm_f32x4_sub(wasm_v128_load(a + i + 8), wasm_v128_load(b + i + 8));
        const v128_t d3 = wasm_f32x4_sub(wasm_v128_load(a + i + 12), wasm_v128_load(b + i + 12));
        s0 = wasm_f32x4_add(s0, wasm_f32x4_mul(d0, d0));
        s1 = wasm_f32x4_add(s1, wasm_f32x4_mul(d1, d1));
        s2 = wasm_f32x4_add(s2, wasm_f32x4_mul(d2, d2));
        s3 = wasm_f32x4_add(s3, wasm_f32x4_mul(d3, d3));
    }
    s0 = wasm_f32x4_add(wasm_f32x4_add(s0, s1), wasm_f32x4_add(s2, s3));
    for (; i + 4 <= D; i += 4) {
        const v128_t d = wasm_f32x4_sub(wasm_v128_load(a + i), wasm_v128_load(b + i));
        s0 = wasm_f32x4_add(s0, wasm_f32x4_mul(d, d));
    }
    float tail = 0.f;
    for (; i < D; ++i) {
        const float d = a[i] - b[i];
        tail += d * d;
    }
    return hsum_f32x4(s0) + tail;
#else
    float r = 0.f;
    for (int i = 0; i < D; ++i) {
        float d = a[i] - b[i];
        r += d * d;
    }
    return r;
#endif
}

// Inner product between two float32 vectors of dimension D.
inline float ip_f32(const float* __restrict__ a, const float* __restrict__ b, int D) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 64 <= D; i += 64) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3);
    }
    for (; i + 32 <= D; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    for (; i + 16 <= D; i += 16) s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    if (i < D) {
        __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
        s0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, a + i), _mm512_maskz_loadu_ps(mask, b + i), s0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
#elif defined(__AVX__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        s0 = af_fmadd256(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = af_fmadd256(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = af_fmadd256(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = af_fmadd256(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= D; i += 8) s0 = af_fmadd256(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float tail = 0.f;
    {
        __m128 t4 = _mm_setzero_ps();
        for (; i + 4 <= D; i += 4) t4 = af_fmadd128(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i), t4);
        tail = hsum_ps_sse(t4);
    }
    for (; i < D; ++i) tail += a[i] * b[i];
    return hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3))) + tail;
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    __m128 s0 = _mm_setzero_ps(), s1 = _mm_setzero_ps();
    __m128 s2 = _mm_setzero_ps(), s3 = _mm_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        s0 = af_fmadd128(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i), s0);
        s1 = af_fmadd128(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4), s1);
        s2 = af_fmadd128(_mm_loadu_ps(a + i + 8), _mm_loadu_ps(b + i + 8), s2);
        s3 = af_fmadd128(_mm_loadu_ps(a + i + 12), _mm_loadu_ps(b + i + 12), s3);
    }
    s0 = _mm_add_ps(_mm_add_ps(s0, s1), _mm_add_ps(s2, s3));
    for (; i + 4 <= D; i += 4) {
        s0 = af_fmadd128(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i), s0);
    }
    float tail = 0.f;
    for (; i < D; ++i) tail += a[i] * b[i];
    return hsum_ps_sse(s0) + tail;
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; i + 4 <= D; i += 4) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float tail = 0.f;
    for (; i < D; ++i) tail += a[i] * b[i];
    return vaddvq_f32(s0) + tail;
#elif defined(__wasm_simd128__) && !defined(ARCFLARE_DISABLE_SIMD)
    v128_t s0 = wasm_f32x4_splat(0.0f), s1 = wasm_f32x4_splat(0.0f);
    v128_t s2 = wasm_f32x4_splat(0.0f), s3 = wasm_f32x4_splat(0.0f);
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        s0 = wasm_f32x4_add(s0, wasm_f32x4_mul(wasm_v128_load(a + i), wasm_v128_load(b + i)));
        s1 = wasm_f32x4_add(s1, wasm_f32x4_mul(wasm_v128_load(a + i + 4), wasm_v128_load(b + i + 4)));
        s2 = wasm_f32x4_add(s2, wasm_f32x4_mul(wasm_v128_load(a + i + 8), wasm_v128_load(b + i + 8)));
        s3 = wasm_f32x4_add(s3, wasm_f32x4_mul(wasm_v128_load(a + i + 12), wasm_v128_load(b + i + 12)));
    }
    s0 = wasm_f32x4_add(wasm_f32x4_add(s0, s1), wasm_f32x4_add(s2, s3));
    for (; i + 4 <= D; i += 4) {
        s0 = wasm_f32x4_add(s0, wasm_f32x4_mul(wasm_v128_load(a + i), wasm_v128_load(b + i)));
    }
    float tail = 0.f;
    for (; i < D; ++i) tail += a[i] * b[i];
    return hsum_f32x4(s0) + tail;
#else
    float r = 0.f;
    for (int i = 0; i < D; ++i) r += a[i] * b[i];
    return r;
#endif
}

// Squared L2 norm of a float32 vector of dimension D.
inline __attribute__((always_inline)) float norm_sq_f32(const float* __restrict__ a, int D) noexcept {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 64 <= D; i += 64) {
        const __m512 v0 = _mm512_loadu_ps(a + i), v1 = _mm512_loadu_ps(a + i + 16);
        const __m512 v2 = _mm512_loadu_ps(a + i + 32), v3 = _mm512_loadu_ps(a + i + 48);
        s0 = _mm512_fmadd_ps(v0, v0, s0);
        s1 = _mm512_fmadd_ps(v1, v1, s1);
        s2 = _mm512_fmadd_ps(v2, v2, s2);
        s3 = _mm512_fmadd_ps(v3, v3, s3);
    }
    s0 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
    for (; i + 16 <= D; i += 16) {
        const __m512 v = _mm512_loadu_ps(a + i);
        s0 = _mm512_fmadd_ps(v, v, s0);
    }
    if (i < D) {
        const __mmask16 mask = static_cast<__mmask16>((1u << (D - i)) - 1);
        const __m512 v = _mm512_maskz_loadu_ps(mask, a + i);
        s0 = _mm512_fmadd_ps(v, v, s0);
        i = D;
    }
    return _mm512_reduce_add_ps(s0);
#elif defined(__AVX__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        const __m256 v0 = _mm256_loadu_ps(a + i), v1 = _mm256_loadu_ps(a + i + 8);
        const __m256 v2 = _mm256_loadu_ps(a + i + 16), v3 = _mm256_loadu_ps(a + i + 24);
        s0 = af_fmadd256(v0, v0, s0);
        s1 = af_fmadd256(v1, v1, s1);
        s2 = af_fmadd256(v2, v2, s2);
        s3 = af_fmadd256(v3, v3, s3);
    }
    s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    for (; i + 8 <= D; i += 8) {
        const __m256 v = _mm256_loadu_ps(a + i);
        s0 = af_fmadd256(v, v, s0);
    }
    float tail = 0.0f;
    {
        __m128 t4 = _mm_setzero_ps();
        for (; i + 4 <= D; i += 4) {
            const __m128 v = _mm_loadu_ps(a + i);
            t4 = af_fmadd128(v, v, t4);
        }
        tail = hsum_ps_sse(t4);
    }
    for (; i < D; ++i) tail += a[i] * a[i];
    return hsum_ps_avx2(s0) + tail;
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    __m128 s0 = _mm_setzero_ps(), s1 = _mm_setzero_ps();
    __m128 s2 = _mm_setzero_ps(), s3 = _mm_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        const __m128 v0 = _mm_loadu_ps(a + i), v1 = _mm_loadu_ps(a + i + 4);
        const __m128 v2 = _mm_loadu_ps(a + i + 8), v3 = _mm_loadu_ps(a + i + 12);
        s0 = af_fmadd128(v0, v0, s0);
        s1 = af_fmadd128(v1, v1, s1);
        s2 = af_fmadd128(v2, v2, s2);
        s3 = af_fmadd128(v3, v3, s3);
    }
    s0 = _mm_add_ps(_mm_add_ps(s0, s1), _mm_add_ps(s2, s3));
    for (; i + 4 <= D; i += 4) {
        const __m128 v = _mm_loadu_ps(a + i);
        s0 = af_fmadd128(v, v, s0);
    }
    float tail = 0.0f;
    for (; i < D; ++i) tail += a[i] * a[i];
    return hsum_ps_sse(s0) + tail;
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        const float32x4_t v0 = vld1q_f32(a + i), v1 = vld1q_f32(a + i + 4);
        const float32x4_t v2 = vld1q_f32(a + i + 8), v3 = vld1q_f32(a + i + 12);
        s0 = vfmaq_f32(s0, v0, v0);
        s1 = vfmaq_f32(s1, v1, v1);
        s2 = vfmaq_f32(s2, v2, v2);
        s3 = vfmaq_f32(s3, v3, v3);
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    for (; i + 4 <= D; i += 4) {
        const float32x4_t v = vld1q_f32(a + i);
        s0 = vfmaq_f32(s0, v, v);
    }
    float tail = 0.0f;
    for (; i < D; ++i) tail += a[i] * a[i];
    return vaddvq_f32(s0) + tail;
#else
    float r = 0.0f;
    for (int i = 0; i < D; ++i) r += a[i] * a[i];
    return r;
#endif
}

// Exact squared L2 distance between two int8_t vectors of dimension D.
inline __attribute__((always_inline)) float l2_sq_s8_s8(const int8_t* __restrict__ a, const int8_t* __restrict__ b,
                                                        int D) {
    int32_t sum = 0;
    int i = 0;
#if defined(__AVX512BW__)
    __m512i acc = _mm512_setzero_si512();
    for (; i + 32 <= D; i += 32) {
        const __m512i va = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)));
        const __m512i vb = _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        const __m512i d = _mm512_sub_epi16(va, vb);
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(d, d));
    }
    sum = _mm512_reduce_add_epi32(acc);
#elif defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    for (; i + 16 <= D; i += 16) {
        const __m256i va = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        const __m256i vb = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        const __m256i d = _mm256_sub_epi16(va, vb);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(d, d));
    }
    sum = hsum_i32_avx2(acc);
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    __m128i acc = _mm_setzero_si128();
    for (; i + 8 <= D; i += 8) {
        const __m128i raw_a = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + i));
        const __m128i raw_b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + i));
        const __m128i va = _mm_srai_epi16(_mm_unpacklo_epi8(raw_a, raw_a), 8);
        const __m128i vb = _mm_srai_epi16(_mm_unpacklo_epi8(raw_b, raw_b), 8);
        const __m128i d = _mm_sub_epi16(va, vb);
        acc = _mm_add_epi32(acc, _mm_madd_epi16(d, d));
    }
    sum = hsum_i32_sse(acc);
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
    for (; i + 16 <= D; i += 16) {
        const int8x16_t va = vld1q_s8(a + i);
        const int8x16_t vb = vld1q_s8(b + i);
        const int16x8_t dlo = vsubl_s8(vget_low_s8(va), vget_low_s8(vb));
        const int16x8_t dhi = vsubl_s8(vget_high_s8(va), vget_high_s8(vb));
        acc0 = vmlal_s16(acc0, vget_low_s16(dlo), vget_low_s16(dlo));
        acc1 = vmlal_s16(acc1, vget_high_s16(dlo), vget_high_s16(dlo));
        acc0 = vmlal_s16(acc0, vget_low_s16(dhi), vget_low_s16(dhi));
        acc1 = vmlal_s16(acc1, vget_high_s16(dhi), vget_high_s16(dhi));
    }
    sum = vaddvq_s32(vaddq_s32(acc0, acc1));
#elif defined(__wasm_simd128__) && !defined(ARCFLARE_DISABLE_SIMD)
    v128_t acc = wasm_i32x4_splat(0);
    for (; i + 16 <= D; i += 16) {
        const v128_t va = wasm_v128_load(a + i);
        const v128_t vb = wasm_v128_load(b + i);
        const v128_t dlo = wasm_i16x8_sub(wasm_i16x8_extend_low_i8x16(va), wasm_i16x8_extend_low_i8x16(vb));
        const v128_t dhi = wasm_i16x8_sub(wasm_i16x8_extend_high_i8x16(va), wasm_i16x8_extend_high_i8x16(vb));
        acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(dlo, dlo));
        acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(dhi, dhi));
    }
    sum = hsum_i32x4(acc);
#endif
    for (; i < D; ++i) {
        const int32_t d = static_cast<int32_t>(a[i]) - static_cast<int32_t>(b[i]);
        sum += d * d;
    }
    return static_cast<float>(sum);
}

// Squared L2 between float32 query `a` and fp16-packed database vector `x` (dimension D).
// Used for exact reranking against the fp16 raw_flat_ store.
// AVX-512F: 8-acc 128 fp16/iter (D=960: 7 full iters + 1×64 fallback = 960 exact). 100% FMA util.
//           On Zen4: vcvtph2ps 2/cycle + FMA 2/cycle → both pipes saturated with 8 chains.
// F16C path: 4-acc 32 fp16/iter (D=960: 30 iters exact). Same FMA-chain depth benefit.
// The ~0.1% precision loss from fp16 is acceptable for ranking (comparison-only; not used as a final score).
inline float l2_sq_f32_fp16(const float* __restrict__ a, const uint16_t* __restrict__ x, int D) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    __m512 s4 = _mm512_setzero_ps(), s5 = _mm512_setzero_ps();
    __m512 s6 = _mm512_setzero_ps(), s7 = _mm512_setzero_ps();
    int i = 0;
    // 8-acc: 128 fp16/iter — D=960: 7 full iters (896) + 1×64-element fallback = 960 exact.
    for (; i + 128 <= D; i += 128) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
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
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2);
        s3 = _mm512_fmadd_ps(d3, d3, s3);
        s4 = _mm512_fmadd_ps(d4, d4, s4);
        s5 = _mm512_fmadd_ps(d5, d5, s5);
        s6 = _mm512_fmadd_ps(d6, d6, s6);
        s7 = _mm512_fmadd_ps(d7, d7, s7);
    }
    s0 = _mm512_add_ps(s0, s4);
    s1 = _mm512_add_ps(s1, s5);
    s2 = _mm512_add_ps(s2, s6);
    s3 = _mm512_add_ps(s3, s7);
    for (; i + 64 <= D; i += 64) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                                  _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32),
                                  _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 32))));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48),
                                  _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 48))));
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2);
        s3 = _mm512_fmadd_ps(d3, d3, s3);
    }
    for (; i + 32 <= D; i += 32) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                                  _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);
    }
    for (; i + 16 <= D; i += 16) {
        __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    if (i < D) {
        const __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
        const __m512 d =
            _mm512_sub_ps(_mm512_maskz_loadu_ps(mask, a + i), _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x + i)));
        s0 = _mm512_fmadd_ps(d, d, s0);
        i = D;
    }
#endif
    float r = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
    for (; i < D; ++i) {
        float d = a[i] - fp16_to_float(x[i]);
        r += d * d;
    }
    return r;
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    // 4-acc: 32 fp16/iter — D=960 is exactly divisible by 32 (30 iterations, no residual).
    for (; i + 32 <= D; i += 32) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))));
        __m256 d1 =
            _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 8))));
        __m256 d2 =
            _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 16))));
        __m256 d3 =
            _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 24))));
        s0 = af_fmadd256(d0, d0, s0);
        s1 = af_fmadd256(d1, d1, s1);
        s2 = af_fmadd256(d2, d2, s2);
        s3 = af_fmadd256(d3, d3, s3);
    }
    for (; i + 16 <= D; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))));
        __m256 d1 =
            _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 8))));
        s0 = af_fmadd256(d0, d0, s0);
        s1 = af_fmadd256(d1, d1, s1);
    }
    for (; i + 8 <= D; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))));
        s0 = af_fmadd256(d, d, s0);
    }
    float r = hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    if (i + 4 <= D) {
        const __m128 d =
            _mm_sub_ps(_mm_loadu_ps(a + i), _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(x + i))));
        const __m128 sq = _mm_mul_ps(d, d);
        const __m128 sh = _mm_add_ps(sq, _mm_movehl_ps(sq, sq));
        r += _mm_cvtss_f32(_mm_add_ss(sh, _mm_shuffle_ps(sh, sh, 1)));
        i += 4;
    }
    for (; i < D; ++i) {
        float d = a[i] - _cvtsh_ss(x[i]);
        r += d * d;
    }
    return r;
#elif defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE) && !defined(ARCFLARE_DISABLE_SIMD)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= D; i += 8) {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x + i))));
        const float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x + i + 4))));
        s0 = vfmaq_f32(s0, d0, d0);
        s1 = vfmaq_f32(s1, d1, d1);
    }
    if (i + 4 <= D) {
        const float32x4_t d = vsubq_f32(vld1q_f32(a + i), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x + i))));
        s0 = vfmaq_f32(s0, d, d);
        i += 4;
    }
    float r = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < D; ++i) {
        const float d = a[i] - fp16_to_float(x[i]);
        r += d * d;
    }
    return r;
#else
    float r = 0.f;
    for (int i = 0; i < D; ++i) {
        float d = a[i] - fp16_to_float(x[i]);
        r += d * d;
    }
    return r;
#endif
}

// Sound progressive early-exit squared L2 returning FLT_MAX when cumulative sum at any
// 256-dim checkpoint exceeds threshold (exact lower bound since all squared terms >= 0).
inline float l2_sq_f32_fp16_early_exit(const float* __restrict__ a, const uint16_t* __restrict__ x, int D,
                                       float threshold) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    __m512 s4 = _mm512_setzero_ps(), s5 = _mm512_setzero_ps();
    __m512 s6 = _mm512_setzero_ps(), s7 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 256 <= D; i += 256) {
        for (int k = 0; k < 256; k += 128) {
            const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i + k),
                                            _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + k))));
            const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + k + 16),
                                            _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + k + 16))));
            const __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + k + 32),
                                            _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + k + 32))));
            const __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + k + 48),
                                            _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + k + 48))));
            const __m512 d4 = _mm512_sub_ps(_mm512_loadu_ps(a + i + k + 64),
                                            _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + k + 64))));
            const __m512 d5 = _mm512_sub_ps(_mm512_loadu_ps(a + i + k + 80),
                                            _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + k + 80))));
            const __m512 d6 = _mm512_sub_ps(_mm512_loadu_ps(a + i + k + 96),
                                            _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + k + 96))));
            const __m512 d7 = _mm512_sub_ps(_mm512_loadu_ps(a + i + k + 112),
                                            _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + k + 112))));
            s0 = _mm512_fmadd_ps(d0, d0, s0);
            s1 = _mm512_fmadd_ps(d1, d1, s1);
            s2 = _mm512_fmadd_ps(d2, d2, s2);
            s3 = _mm512_fmadd_ps(d3, d3, s3);
            s4 = _mm512_fmadd_ps(d4, d4, s4);
            s5 = _mm512_fmadd_ps(d5, d5, s5);
            s6 = _mm512_fmadd_ps(d6, d6, s6);
            s7 = _mm512_fmadd_ps(d7, d7, s7);
        }
        if (i + 256 < D) {
            const __m512 p0 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
            const __m512 p1 = _mm512_add_ps(_mm512_add_ps(s4, s5), _mm512_add_ps(s6, s7));
            if (_mm512_reduce_add_ps(_mm512_add_ps(p0, p1)) > threshold) return std::numeric_limits<float>::max();
        }
    }
    s0 = _mm512_add_ps(s0, s4);
    s1 = _mm512_add_ps(s1, s5);
    s2 = _mm512_add_ps(s2, s6);
    s3 = _mm512_add_ps(s3, s7);
    for (; i + 64 <= D; i += 64) {
        const __m512 d0 =
            _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16),
                                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))));
        const __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 32),
                                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 32))));
        const __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 48),
                                        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 48))));
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);
        s2 = _mm512_fmadd_ps(d2, d2, s2);
        s3 = _mm512_fmadd_ps(d3, d3, s3);
    }
    for (; i + 16 <= D; i += 16) {
        const __m512 d =
            _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))));
        s0 = _mm512_fmadd_ps(d, d, s0);
    }
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    if (i < D) {
        const __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
        const __m512 d = _mm512_maskz_sub_ps(mask, _mm512_maskz_loadu_ps(mask, a + i),
                                             _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x + i)));
        s0 = _mm512_fmadd_ps(d, d, s0);
        i = D;
    }
#endif
    float r = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
    for (; i < D; ++i) {
        float d = a[i] - fp16_to_float(x[i]);
        r += d * d;
    }
    return r;
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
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
            s0 = af_fmadd256(d0, d0, s0);
            s1 = af_fmadd256(d1, d1, s1);
            s2 = af_fmadd256(d2, d2, s2);
            s3 = af_fmadd256(d3, d3, s3);
        }
        if (i + 256 < D) {
            const float partial = hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
            if (partial > threshold) return std::numeric_limits<float>::max();
        }
    }
    for (; i + 8 <= D; i += 8) {
        const __m256 d =
            _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))));
        s0 = af_fmadd256(d, d, s0);
    }
    float r = hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < D; ++i) {
        float d = a[i] - fp16_to_float(x[i]);
        r += d * d;
    }
    return r;
#else
    float r = 0.f;
    for (int i = 0; i < D; ++i) {
        const float d = a[i] - fp16_to_float(x[i]);
        r += d * d;
        if (((i + 1) & 255) == 0 && i + 1 < D && r > threshold) return std::numeric_limits<float>::max();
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
inline void l2_sq_f32_fp16_4x(const float* __restrict__ q, const uint16_t* __restrict__ x0,
                              const uint16_t* __restrict__ x1, const uint16_t* __restrict__ x2,
                              const uint16_t* __restrict__ x3, int D, float* __restrict__ out) {
#if defined(__AVX512F__)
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
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))));
        s0a = _mm512_fmadd_ps(d, d, s0a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i + 16))));
        s0b = _mm512_fmadd_ps(d, d, s0b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))));
        s1a = _mm512_fmadd_ps(d, d, s1a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i + 16))));
        s1b = _mm512_fmadd_ps(d, d, s1b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))));
        s2a = _mm512_fmadd_ps(d, d, s2a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i + 16))));
        s2b = _mm512_fmadd_ps(d, d, s2b);
        d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))));
        s3a = _mm512_fmadd_ps(d, d, s3a);
        d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i + 16))));
        s3b = _mm512_fmadd_ps(d, d, s3b);
    }
    __m512 s0 = _mm512_add_ps(s0a, s0b), s1 = _mm512_add_ps(s1a, s1b);
    __m512 s2 = _mm512_add_ps(s2a, s2b), s3 = _mm512_add_ps(s3a, s3b);
    for (; i + 16 <= D; i += 16) {
        __m512 qv = _mm512_loadu_ps(q + i);
        __m512 d;
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))));
        s0 = _mm512_fmadd_ps(d, d, s0);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))));
        s1 = _mm512_fmadd_ps(d, d, s1);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))));
        s2 = _mm512_fmadd_ps(d, d, s2);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))));
        s3 = _mm512_fmadd_ps(d, d, s3);
    }
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    if (i < D) {
        const __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
        const __m512 qv = _mm512_maskz_loadu_ps(mask, q + i);
        __m512 d;
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x0 + i)));
        s0 = _mm512_fmadd_ps(d, d, s0);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x1 + i)));
        s1 = _mm512_fmadd_ps(d, d, s1);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x2 + i)));
        s2 = _mm512_fmadd_ps(d, d, s2);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x3 + i)));
        s3 = _mm512_fmadd_ps(d, d, s3);
        i = D;
    }
#endif
    hsum4_ps_avx512(s0, s1, s2, s3, out);
    for (; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]);
        out[0] += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]);
        out[1] += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]);
        out[2] += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]);
        out[3] += e3 * e3;
    }
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 s0a = _mm256_setzero_ps(), s0b = _mm256_setzero_ps();
    __m256 s1a = _mm256_setzero_ps(), s1b = _mm256_setzero_ps();
    __m256 s2a = _mm256_setzero_ps(), s2b = _mm256_setzero_ps();
    __m256 s3a = _mm256_setzero_ps(), s3b = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        const __m256 qv0 = _mm256_loadu_ps(q + i);
        const __m256 qv1 = _mm256_loadu_ps(q + i + 8);
        __m256 d;
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i))));
        s0a = af_fmadd256(d, d, s0a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i + 8))));
        s0b = af_fmadd256(d, d, s0b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i))));
        s1a = af_fmadd256(d, d, s1a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i + 8))));
        s1b = af_fmadd256(d, d, s1b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i))));
        s2a = af_fmadd256(d, d, s2a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i + 8))));
        s2b = af_fmadd256(d, d, s2b);
        d = _mm256_sub_ps(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i))));
        s3a = af_fmadd256(d, d, s3a);
        d = _mm256_sub_ps(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i + 8))));
        s3b = af_fmadd256(d, d, s3b);
    }
    if (i + 8 <= D) {
        const __m256 qv = _mm256_loadu_ps(q + i);
        __m256 d;
        d = _mm256_sub_ps(qv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i))));
        s0a = af_fmadd256(d, d, s0a);
        d = _mm256_sub_ps(qv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i))));
        s1a = af_fmadd256(d, d, s1a);
        d = _mm256_sub_ps(qv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i))));
        s2a = af_fmadd256(d, d, s2a);
        d = _mm256_sub_ps(qv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i))));
        s3a = af_fmadd256(d, d, s3a);
        i += 8;
    }
    if (i + 4 <= D) {
        const __m128 qv = _mm_loadu_ps(q + i);
        __m128 d;
        d = _mm_sub_ps(qv, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(x0 + i))));
        s0a = _mm256_add_ps(s0a, _mm256_zextps128_ps256(_mm_mul_ps(d, d)));
        d = _mm_sub_ps(qv, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(x1 + i))));
        s1a = _mm256_add_ps(s1a, _mm256_zextps128_ps256(_mm_mul_ps(d, d)));
        d = _mm_sub_ps(qv, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(x2 + i))));
        s2a = _mm256_add_ps(s2a, _mm256_zextps128_ps256(_mm_mul_ps(d, d)));
        d = _mm_sub_ps(qv, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(x3 + i))));
        s3a = _mm256_add_ps(s3a, _mm256_zextps128_ps256(_mm_mul_ps(d, d)));
        i += 4;
    }
    hsum4_ps_avx2(_mm256_add_ps(s0a, s0b), _mm256_add_ps(s1a, s1b), _mm256_add_ps(s2a, s2b), _mm256_add_ps(s3a, s3b),
                  out);
    for (; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - _cvtsh_ss(x0[i]);
        out[0] += e0 * e0;
        float e1 = qa - _cvtsh_ss(x1[i]);
        out[1] += e1 * e1;
        float e2 = qa - _cvtsh_ss(x2[i]);
        out[2] += e2 * e2;
        float e3 = qa - _cvtsh_ss(x3[i]);
        out[3] += e3 * e3;
    }
#elif defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE) && !defined(ARCFLARE_DISABLE_SIMD)
    float32x4_t s0a = vdupq_n_f32(0.0f), s0b = vdupq_n_f32(0.0f);
    float32x4_t s1a = vdupq_n_f32(0.0f), s1b = vdupq_n_f32(0.0f);
    float32x4_t s2a = vdupq_n_f32(0.0f), s2b = vdupq_n_f32(0.0f);
    float32x4_t s3a = vdupq_n_f32(0.0f), s3b = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= D; i += 8) {
        const float32x4_t qv0 = vld1q_f32(q + i);
        const float32x4_t qv1 = vld1q_f32(q + i + 4);
        const float32x4_t d0a = vsubq_f32(qv0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x0 + i))));
        const float32x4_t d0b = vsubq_f32(qv1, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x0 + i + 4))));
        const float32x4_t d1a = vsubq_f32(qv0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x1 + i))));
        const float32x4_t d1b = vsubq_f32(qv1, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x1 + i + 4))));
        const float32x4_t d2a = vsubq_f32(qv0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x2 + i))));
        const float32x4_t d2b = vsubq_f32(qv1, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x2 + i + 4))));
        const float32x4_t d3a = vsubq_f32(qv0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x3 + i))));
        const float32x4_t d3b = vsubq_f32(qv1, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x3 + i + 4))));
        s0a = vfmaq_f32(s0a, d0a, d0a);
        s0b = vfmaq_f32(s0b, d0b, d0b);
        s1a = vfmaq_f32(s1a, d1a, d1a);
        s1b = vfmaq_f32(s1b, d1b, d1b);
        s2a = vfmaq_f32(s2a, d2a, d2a);
        s2b = vfmaq_f32(s2b, d2b, d2b);
        s3a = vfmaq_f32(s3a, d3a, d3a);
        s3b = vfmaq_f32(s3b, d3b, d3b);
    }
    if (i + 4 <= D) {
        const float32x4_t qv = vld1q_f32(q + i);
        const float32x4_t d0 = vsubq_f32(qv, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x0 + i))));
        const float32x4_t d1 = vsubq_f32(qv, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x1 + i))));
        const float32x4_t d2 = vsubq_f32(qv, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x2 + i))));
        const float32x4_t d3 = vsubq_f32(qv, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x3 + i))));
        s0a = vfmaq_f32(s0a, d0, d0);
        s1a = vfmaq_f32(s1a, d1, d1);
        s2a = vfmaq_f32(s2a, d2, d2);
        s3a = vfmaq_f32(s3a, d3, d3);
        i += 4;
    }
    out[0] = vaddvq_f32(vaddq_f32(s0a, s0b));
    out[1] = vaddvq_f32(vaddq_f32(s1a, s1b));
    out[2] = vaddvq_f32(vaddq_f32(s2a, s2b));
    out[3] = vaddvq_f32(vaddq_f32(s3a, s3b));
    for (; i < D; ++i) {
        const float qa = q[i];
        const float e0 = qa - fp16_to_float(x0[i]);
        const float e1 = qa - fp16_to_float(x1[i]);
        const float e2 = qa - fp16_to_float(x2[i]);
        const float e3 = qa - fp16_to_float(x3[i]);
        out[0] += e0 * e0;
        out[1] += e1 * e1;
        out[2] += e2 * e2;
        out[3] += e3 * e3;
    }
#else
    out[0] = out[1] = out[2] = out[3] = 0.f;
    for (int i = 0; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]);
        out[0] += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]);
        out[1] += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]);
        out[2] += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]);
        out[3] += e3 * e3;
    }
#endif
}

// Inner product between float32 query and fp16-packed DB vector.
// Returns Σ q[i] * fp16_to_float(x[i])  (cosine/angular exact rerank numerator).
// AVX-512F: 8-acc 128 fp16/iter — D=256: 2 iters exact; D=960: 7 full + 1×64.
// F16C:     4-acc  32 fp16/iter — D=256: 8 iters exact; D=960: 30 iters exact.
inline float ip_f32_fp16(const float* __restrict__ q, const uint16_t* __restrict__ x, int D) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    __m512 s4 = _mm512_setzero_ps(), s5 = _mm512_setzero_ps();
    __m512 s6 = _mm512_setzero_ps(), s7 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 128 <= D; i += 128) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 16),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 32),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 32))), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 48),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 48))), s3);
        s4 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 64),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 64))), s4);
        s5 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 80),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 80))), s5);
        s6 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 96),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 96))), s6);
        s7 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 112),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 112))), s7);
    }
    s0 = _mm512_add_ps(s0, s4);
    s1 = _mm512_add_ps(s1, s5);
    s2 = _mm512_add_ps(s2, s6);
    s3 = _mm512_add_ps(s3, s7);
    for (; i + 64 <= D; i += 64) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 16),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 32),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 32))), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 48),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 48))), s3);
    }
    for (; i + 32 <= D; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i + 16),
                             _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i + 16))), s1);
    }
    for (; i + 16 <= D; i += 16)
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + i), _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x + i))), s0);
    float tail_sum = 0.0f;
    if (i < D) {
#if defined(__AVX512BW__) && defined(__AVX512VL__)
        if (i > 0) {
            __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
            s0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, q + i),
                                 _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x + i)), s0);
        } else {
            for (; i < D; ++i) tail_sum += q[i] * fp16_to_float(x[i]);
        }
#else
        for (; i < D; ++i) tail_sum += q[i] * fp16_to_float(x[i]);
#endif
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3))) + tail_sum;
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        s0 = af_fmadd256(_mm256_loadu_ps(q + i), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))), s0);
        s1 = af_fmadd256(_mm256_loadu_ps(q + i + 8), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 8))), s1);
        s2 = af_fmadd256(_mm256_loadu_ps(q + i + 16), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 16))),
                         s2);
        s3 = af_fmadd256(_mm256_loadu_ps(q + i + 24), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 24))),
                         s3);
    }
    for (; i + 16 <= D; i += 16) {
        s0 = af_fmadd256(_mm256_loadu_ps(q + i), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))), s0);
        s1 = af_fmadd256(_mm256_loadu_ps(q + i + 8), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i + 8))), s1);
    }
    for (; i + 8 <= D; i += 8)
        s0 = af_fmadd256(_mm256_loadu_ps(q + i), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x + i))), s0);
    float r = hsum_ps_avx2(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    if (i + 4 <= D) {
        r += hsum_ps_sse(_mm_mul_ps(_mm_loadu_ps(q + i), _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(x + i)))));
        i += 4;
    }
    for (; i < D; ++i) r += q[i] * fp16_to_float(x[i]);
    return r;
#elif defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE) && !defined(ARCFLARE_DISABLE_SIMD)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= D; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(q + i), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x + i))));
        s1 = vfmaq_f32(s1, vld1q_f32(q + i + 4), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x + i + 4))));
    }
    if (i + 4 <= D) {
        s0 = vfmaq_f32(s0, vld1q_f32(q + i), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x + i))));
        i += 4;
    }
    float r = vaddvq_f32(vaddq_f32(s0, s1));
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
inline void ip_f32_fp16_4x(const float* __restrict__ q, const uint16_t* __restrict__ x0,
                           const uint16_t* __restrict__ x1, const uint16_t* __restrict__ x2,
                           const uint16_t* __restrict__ x3, int D, float* __restrict__ out) {
#if defined(__AVX512F__)
    __m512 s0a = _mm512_setzero_ps(), s0b = _mm512_setzero_ps();
    __m512 s1a = _mm512_setzero_ps(), s1b = _mm512_setzero_ps();
    __m512 s2a = _mm512_setzero_ps(), s2b = _mm512_setzero_ps();
    __m512 s3a = _mm512_setzero_ps(), s3b = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        __m512 qv0 = _mm512_loadu_ps(q + i), qv1 = _mm512_loadu_ps(q + i + 16);
        s0a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))), s0a);
        s0b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i + 16))), s0b);
        s1a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))), s1a);
        s1b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i + 16))), s1b);
        s2a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))), s2a);
        s2b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i + 16))), s2b);
        s3a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))), s3a);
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
    if (i < D && i > 0) {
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
        out[0] += qa * fp16_to_float(x0[i]);
        out[1] += qa * fp16_to_float(x1[i]);
        out[2] += qa * fp16_to_float(x2[i]);
        out[3] += qa * fp16_to_float(x3[i]);
    }
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 s0a = _mm256_setzero_ps(), s0b = _mm256_setzero_ps();
    __m256 s1a = _mm256_setzero_ps(), s1b = _mm256_setzero_ps();
    __m256 s2a = _mm256_setzero_ps(), s2b = _mm256_setzero_ps();
    __m256 s3a = _mm256_setzero_ps(), s3b = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        const __m256 qv0 = _mm256_loadu_ps(q + i), qv1 = _mm256_loadu_ps(q + i + 8);
        s0a = af_fmadd256(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i))), s0a);
        s0b = af_fmadd256(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i + 8))), s0b);
        s1a = af_fmadd256(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i))), s1a);
        s1b = af_fmadd256(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i + 8))), s1b);
        s2a = af_fmadd256(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i))), s2a);
        s2b = af_fmadd256(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i + 8))), s2b);
        s3a = af_fmadd256(qv0, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i))), s3a);
        s3b = af_fmadd256(qv1, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i + 8))), s3b);
    }
    if (i + 8 <= D) {
        const __m256 qv = _mm256_loadu_ps(q + i);
        s0a = af_fmadd256(qv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x0 + i))), s0a);
        s1a = af_fmadd256(qv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x1 + i))), s1a);
        s2a = af_fmadd256(qv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x2 + i))), s2a);
        s3a = af_fmadd256(qv, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(x3 + i))), s3a);
        i += 8;
    }
    if (i + 4 <= D) {
        const __m128 qv = _mm_loadu_ps(q + i);
        s0a = _mm256_add_ps(
            s0a, _mm256_zextps128_ps256(_mm_mul_ps(qv, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(x0 + i))))));
        s1a = _mm256_add_ps(
            s1a, _mm256_zextps128_ps256(_mm_mul_ps(qv, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(x1 + i))))));
        s2a = _mm256_add_ps(
            s2a, _mm256_zextps128_ps256(_mm_mul_ps(qv, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(x2 + i))))));
        s3a = _mm256_add_ps(
            s3a, _mm256_zextps128_ps256(_mm_mul_ps(qv, _mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)(x3 + i))))));
        i += 4;
    }
    hsum4_ps_avx2(_mm256_add_ps(s0a, s0b), _mm256_add_ps(s1a, s1b), _mm256_add_ps(s2a, s2b), _mm256_add_ps(s3a, s3b),
                  out);
    for (; i < D; ++i) {
        float qa = q[i];
        out[0] += qa * _cvtsh_ss(x0[i]);
        out[1] += qa * _cvtsh_ss(x1[i]);
        out[2] += qa * _cvtsh_ss(x2[i]);
        out[3] += qa * _cvtsh_ss(x3[i]);
    }
#elif defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE) && !defined(ARCFLARE_DISABLE_SIMD)
    float32x4_t s0a = vdupq_n_f32(0.0f), s0b = vdupq_n_f32(0.0f);
    float32x4_t s1a = vdupq_n_f32(0.0f), s1b = vdupq_n_f32(0.0f);
    float32x4_t s2a = vdupq_n_f32(0.0f), s2b = vdupq_n_f32(0.0f);
    float32x4_t s3a = vdupq_n_f32(0.0f), s3b = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= D; i += 8) {
        const float32x4_t qv0 = vld1q_f32(q + i);
        const float32x4_t qv1 = vld1q_f32(q + i + 4);
        s0a = vfmaq_f32(s0a, qv0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x0 + i))));
        s0b = vfmaq_f32(s0b, qv1, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x0 + i + 4))));
        s1a = vfmaq_f32(s1a, qv0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x1 + i))));
        s1b = vfmaq_f32(s1b, qv1, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x1 + i + 4))));
        s2a = vfmaq_f32(s2a, qv0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x2 + i))));
        s2b = vfmaq_f32(s2b, qv1, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x2 + i + 4))));
        s3a = vfmaq_f32(s3a, qv0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x3 + i))));
        s3b = vfmaq_f32(s3b, qv1, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x3 + i + 4))));
    }
    if (i + 4 <= D) {
        const float32x4_t qv = vld1q_f32(q + i);
        s0a = vfmaq_f32(s0a, qv, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x0 + i))));
        s1a = vfmaq_f32(s1a, qv, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x1 + i))));
        s2a = vfmaq_f32(s2a, qv, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x2 + i))));
        s3a = vfmaq_f32(s3a, qv, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x3 + i))));
        i += 4;
    }
    out[0] = vaddvq_f32(vaddq_f32(s0a, s0b));
    out[1] = vaddvq_f32(vaddq_f32(s1a, s1b));
    out[2] = vaddvq_f32(vaddq_f32(s2a, s2b));
    out[3] = vaddvq_f32(vaddq_f32(s3a, s3b));
    for (; i < D; ++i) {
        const float qa = q[i];
        out[0] += qa * fp16_to_float(x0[i]);
        out[1] += qa * fp16_to_float(x1[i]);
        out[2] += qa * fp16_to_float(x2[i]);
        out[3] += qa * fp16_to_float(x3[i]);
    }
#else
    out[0] = out[1] = out[2] = out[3] = 0.f;
    for (int i = 0; i < D; ++i) {
        float qa = q[i];
        out[0] += qa * fp16_to_float(x0[i]);
        out[1] += qa * fp16_to_float(x1[i]);
        out[2] += qa * fp16_to_float(x2[i]);
        out[3] += qa * fp16_to_float(x3[i]);
    }
#endif
}

// 8-way batch squared L2: float32 query vs eight fp16 DB vectors simultaneously.
// Amortises the query load across 8 DB vectors.
// AVX-512F: 2x-unrolled, 32 fp16/iter per vector (16 acc total).
// AVX2+F16C: 2x-unrolled, 16 fp16/iter per vector (16 acc total, fits 16 YMM).
// out[0..7] receive the eight squared distances.
inline void l2_sq_f32_fp16_8x(const float* __restrict__ q, const uint16_t* __restrict__ x0,
                              const uint16_t* __restrict__ x1, const uint16_t* __restrict__ x2,
                              const uint16_t* __restrict__ x3, const uint16_t* __restrict__ x4,
                              const uint16_t* __restrict__ x5, const uint16_t* __restrict__ x6,
                              const uint16_t* __restrict__ x7, int D, float* __restrict__ out) {
#if defined(__AVX512F__)
    __m512 s0, s1, s2, s3, s4, s5, s6, s7;
    int i = 0;
    if (D >= 32) {
        __m512 s0a = _mm512_setzero_ps(), s0b = _mm512_setzero_ps();
        __m512 s1a = _mm512_setzero_ps(), s1b = _mm512_setzero_ps();
        __m512 s2a = _mm512_setzero_ps(), s2b = _mm512_setzero_ps();
        __m512 s3a = _mm512_setzero_ps(), s3b = _mm512_setzero_ps();
        __m512 s4a = _mm512_setzero_ps(), s4b = _mm512_setzero_ps();
        __m512 s5a = _mm512_setzero_ps(), s5b = _mm512_setzero_ps();
        __m512 s6a = _mm512_setzero_ps(), s6b = _mm512_setzero_ps();
        __m512 s7a = _mm512_setzero_ps(), s7b = _mm512_setzero_ps();
        for (; i + 32 <= D; i += 32) {
            __m512 qv0 = _mm512_loadu_ps(q + i), qv1 = _mm512_loadu_ps(q + i + 16);
            __m512 d;
            d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))));
            s0a = _mm512_fmadd_ps(d, d, s0a);
            d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i + 16))));
            s0b = _mm512_fmadd_ps(d, d, s0b);
            d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))));
            s1a = _mm512_fmadd_ps(d, d, s1a);
            d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i + 16))));
            s1b = _mm512_fmadd_ps(d, d, s1b);
            d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))));
            s2a = _mm512_fmadd_ps(d, d, s2a);
            d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i + 16))));
            s2b = _mm512_fmadd_ps(d, d, s2b);
            d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))));
            s3a = _mm512_fmadd_ps(d, d, s3a);
            d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i + 16))));
            s3b = _mm512_fmadd_ps(d, d, s3b);
            d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i))));
            s4a = _mm512_fmadd_ps(d, d, s4a);
            d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i + 16))));
            s4b = _mm512_fmadd_ps(d, d, s4b);
            d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i))));
            s5a = _mm512_fmadd_ps(d, d, s5a);
            d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i + 16))));
            s5b = _mm512_fmadd_ps(d, d, s5b);
            d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i))));
            s6a = _mm512_fmadd_ps(d, d, s6a);
            d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i + 16))));
            s6b = _mm512_fmadd_ps(d, d, s6b);
            d = _mm512_sub_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i))));
            s7a = _mm512_fmadd_ps(d, d, s7a);
            d = _mm512_sub_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i + 16))));
            s7b = _mm512_fmadd_ps(d, d, s7b);
        }
        s0 = _mm512_add_ps(s0a, s0b);
        s1 = _mm512_add_ps(s1a, s1b);
        s2 = _mm512_add_ps(s2a, s2b);
        s3 = _mm512_add_ps(s3a, s3b);
        s4 = _mm512_add_ps(s4a, s4b);
        s5 = _mm512_add_ps(s5a, s5b);
        s6 = _mm512_add_ps(s6a, s6b);
        s7 = _mm512_add_ps(s7a, s7b);
    } else {
        s0 = _mm512_setzero_ps();
        s1 = _mm512_setzero_ps();
        s2 = _mm512_setzero_ps();
        s3 = _mm512_setzero_ps();
        s4 = _mm512_setzero_ps();
        s5 = _mm512_setzero_ps();
        s6 = _mm512_setzero_ps();
        s7 = _mm512_setzero_ps();
    }
    for (; i + 16 <= D; i += 16) {
        __m512 qv = _mm512_loadu_ps(q + i);
        __m512 d;
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))));
        s0 = _mm512_fmadd_ps(d, d, s0);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))));
        s1 = _mm512_fmadd_ps(d, d, s1);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))));
        s2 = _mm512_fmadd_ps(d, d, s2);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))));
        s3 = _mm512_fmadd_ps(d, d, s3);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i))));
        s4 = _mm512_fmadd_ps(d, d, s4);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i))));
        s5 = _mm512_fmadd_ps(d, d, s5);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i))));
        s6 = _mm512_fmadd_ps(d, d, s6);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i))));
        s7 = _mm512_fmadd_ps(d, d, s7);
    }
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    if (i < D) {
        const __mmask16 mask = (__mmask16)((1u << (D - i)) - 1);
        const __m512 qv = _mm512_maskz_loadu_ps(mask, q + i);
        __m512 d;
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x0 + i)));
        s0 = _mm512_fmadd_ps(d, d, s0);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x1 + i)));
        s1 = _mm512_fmadd_ps(d, d, s1);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x2 + i)));
        s2 = _mm512_fmadd_ps(d, d, s2);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x3 + i)));
        s3 = _mm512_fmadd_ps(d, d, s3);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x4 + i)));
        s4 = _mm512_fmadd_ps(d, d, s4);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x5 + i)));
        s5 = _mm512_fmadd_ps(d, d, s5);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x6 + i)));
        s6 = _mm512_fmadd_ps(d, d, s6);
        d = _mm512_sub_ps(qv, _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, x7 + i)));
        s7 = _mm512_fmadd_ps(d, d, s7);
        i = D;
    }
#endif
    hsum4_ps_avx512(s0, s1, s2, s3, out);
    hsum4_ps_avx512(s4, s5, s6, s7, out + 4);
    for (; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]);
        out[0] += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]);
        out[1] += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]);
        out[2] += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]);
        out[3] += e3 * e3;
        float e4 = qa - fp16_to_float(x4[i]);
        out[4] += e4 * e4;
        float e5 = qa - fp16_to_float(x5[i]);
        out[5] += e5 * e5;
        float e6 = qa - fp16_to_float(x6[i]);
        out[6] += e6 * e6;
        float e7 = qa - fp16_to_float(x7[i]);
        out[7] += e7 * e7;
    }
#elif (defined(__AVX2__) && defined(__F16C__)) ||                                                                      \
    (defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE) && !defined(ARCFLARE_DISABLE_SIMD))
    l2_sq_f32_fp16_4x(q, x0, x1, x2, x3, D, out);
    l2_sq_f32_fp16_4x(q, x4, x5, x6, x7, D, out + 4);
#else
    out[0] = out[1] = out[2] = out[3] = 0.f;
    out[4] = out[5] = out[6] = out[7] = 0.f;
    for (int i = 0; i < D; ++i) {
        float qa = q[i];
        float e0 = qa - fp16_to_float(x0[i]);
        out[0] += e0 * e0;
        float e1 = qa - fp16_to_float(x1[i]);
        out[1] += e1 * e1;
        float e2 = qa - fp16_to_float(x2[i]);
        out[2] += e2 * e2;
        float e3 = qa - fp16_to_float(x3[i]);
        out[3] += e3 * e3;
        float e4 = qa - fp16_to_float(x4[i]);
        out[4] += e4 * e4;
        float e5 = qa - fp16_to_float(x5[i]);
        out[5] += e5 * e5;
        float e6 = qa - fp16_to_float(x6[i]);
        out[6] += e6 * e6;
        float e7 = qa - fp16_to_float(x7[i]);
        out[7] += e7 * e7;
    }
#endif
}

// 8-way batch inner product: float32 query vs eight fp16 DB vectors.
// Amortises query loads across 8 vectors (same approach as ip_f32_fp16_4x).
// AVX-512F: 2x-unrolled, 32 fp16/iter per vector. F16C: 2x-unrolled, 16 fp16/iter.
// out[0..7] receive the eight inner products.
inline void ip_f32_fp16_8x(const float* __restrict__ q, const uint16_t* __restrict__ x0,
                           const uint16_t* __restrict__ x1, const uint16_t* __restrict__ x2,
                           const uint16_t* __restrict__ x3, const uint16_t* __restrict__ x4,
                           const uint16_t* __restrict__ x5, const uint16_t* __restrict__ x6,
                           const uint16_t* __restrict__ x7, int D, float* __restrict__ out) {
#if defined(__AVX512F__)
    __m512 s0, s1, s2, s3, s4, s5, s6, s7;
    int i = 0;
    if (D >= 32) {
        __m512 s0a = _mm512_setzero_ps(), s0b = _mm512_setzero_ps();
        __m512 s1a = _mm512_setzero_ps(), s1b = _mm512_setzero_ps();
        __m512 s2a = _mm512_setzero_ps(), s2b = _mm512_setzero_ps();
        __m512 s3a = _mm512_setzero_ps(), s3b = _mm512_setzero_ps();
        __m512 s4a = _mm512_setzero_ps(), s4b = _mm512_setzero_ps();
        __m512 s5a = _mm512_setzero_ps(), s5b = _mm512_setzero_ps();
        __m512 s6a = _mm512_setzero_ps(), s6b = _mm512_setzero_ps();
        __m512 s7a = _mm512_setzero_ps(), s7b = _mm512_setzero_ps();
        for (; i + 32 <= D; i += 32) {
            __m512 qv0 = _mm512_loadu_ps(q + i), qv1 = _mm512_loadu_ps(q + i + 16);
            s0a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i))), s0a);
            s0b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x0 + i + 16))), s0b);
            s1a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i))), s1a);
            s1b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x1 + i + 16))), s1b);
            s2a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i))), s2a);
            s2b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x2 + i + 16))), s2b);
            s3a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i))), s3a);
            s3b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x3 + i + 16))), s3b);
            s4a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i))), s4a);
            s4b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x4 + i + 16))), s4b);
            s5a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i))), s5a);
            s5b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x5 + i + 16))), s5b);
            s6a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i))), s6a);
            s6b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x6 + i + 16))), s6b);
            s7a = _mm512_fmadd_ps(qv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i))), s7a);
            s7b = _mm512_fmadd_ps(qv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(x7 + i + 16))), s7b);
        }
        s0 = _mm512_add_ps(s0a, s0b);
        s1 = _mm512_add_ps(s1a, s1b);
        s2 = _mm512_add_ps(s2a, s2b);
        s3 = _mm512_add_ps(s3a, s3b);
        s4 = _mm512_add_ps(s4a, s4b);
        s5 = _mm512_add_ps(s5a, s5b);
        s6 = _mm512_add_ps(s6a, s6b);
        s7 = _mm512_add_ps(s7a, s7b);
    } else {
        s0 = _mm512_setzero_ps();
        s1 = _mm512_setzero_ps();
        s2 = _mm512_setzero_ps();
        s3 = _mm512_setzero_ps();
        s4 = _mm512_setzero_ps();
        s5 = _mm512_setzero_ps();
        s6 = _mm512_setzero_ps();
        s7 = _mm512_setzero_ps();
    }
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
    if (i < D && i > 0) {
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
        out[0] += qa * fp16_to_float(x0[i]);
        out[1] += qa * fp16_to_float(x1[i]);
        out[2] += qa * fp16_to_float(x2[i]);
        out[3] += qa * fp16_to_float(x3[i]);
        out[4] += qa * fp16_to_float(x4[i]);
        out[5] += qa * fp16_to_float(x5[i]);
        out[6] += qa * fp16_to_float(x6[i]);
        out[7] += qa * fp16_to_float(x7[i]);
    }
#elif (defined(__AVX2__) && defined(__F16C__)) ||                                                                      \
    (defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE) && !defined(ARCFLARE_DISABLE_SIMD))
    ip_f32_fp16_4x(q, x0, x1, x2, x3, D, out);
    ip_f32_fp16_4x(q, x4, x5, x6, x7, D, out + 4);
#else
    out[0] = out[1] = out[2] = out[3] = 0.f;
    out[4] = out[5] = out[6] = out[7] = 0.f;
    for (int i = 0; i < D; ++i) {
        float qa = q[i];
        out[0] += qa * fp16_to_float(x0[i]);
        out[1] += qa * fp16_to_float(x1[i]);
        out[2] += qa * fp16_to_float(x2[i]);
        out[3] += qa * fp16_to_float(x3[i]);
        out[4] += qa * fp16_to_float(x4[i]);
        out[5] += qa * fp16_to_float(x5[i]);
        out[6] += qa * fp16_to_float(x6[i]);
        out[7] += qa * fp16_to_float(x7[i]);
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
template <bool HasPerm>
inline bool try_quantize_query_u8_exact_impl(const float* __restrict__ q, int D, int d_pad,
                                             const uint32_t* __restrict__ perm, uint8_t* __restrict__ q_u8,
                                             int32_t* __restrict__ q_nsq, int32_t* __restrict__ q_sum128,
                                             int* __restrict__ out_dpad_eff) {
    int32_t nsq = 0;
    int32_t sum = 0;
    int d = 0;
    int last_nz_d = -1;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    {
        const __m512 vzero = _mm512_setzero_ps();
        const __m512 v255 = _mm512_set1_ps(255.0f);
        __m512i vsum = _mm512_setzero_si512();
        __m512i vnsq = _mm512_setzero_si512();
        for (; d + 16 <= D; d += 16) {
            const __m512 vf =
                HasPerm ? _mm512_i32gather_ps(_mm512_loadu_si512(reinterpret_cast<const void*>(perm + d)), q, 4)
                        : _mm512_loadu_ps(q + d);
            const __mmask16 m_ge = _mm512_cmp_ps_mask(vf, vzero, _CMP_GE_OQ);
            const __mmask16 m_le = _mm512_cmp_ps_mask(vf, v255, _CMP_LE_OQ);
            const __m512i vi = _mm512_cvttps_epi32(vf);
            const __mmask16 m_int = _mm512_cmp_ps_mask(_mm512_cvtepi32_ps(vi), vf, _CMP_EQ_OQ);
            if ((m_ge & m_le & m_int) != 0xFFFF) return false;
            if constexpr (HasPerm) {
                last_nz_d = (_mm512_test_epi32_mask(vi, vi) != 0) ? (d + 15) : last_nz_d;
            }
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
        const __m256 v255 = _mm256_set1_ps(255.0f);
        __m128i vsum = _mm_setzero_si128();
        __m128i vnsq = _mm_setzero_si128();
        for (; d + 8 <= D; d += 8) {
            const __m256 vf = HasPerm ? _mm256_set_ps(q[perm[d + 7]], q[perm[d + 6]], q[perm[d + 5]], q[perm[d + 4]],
                                                      q[perm[d + 3]], q[perm[d + 2]], q[perm[d + 1]], q[perm[d]])
                                      : _mm256_loadu_ps(q + d);
            const __m256i vi = _mm256_cvttps_epi32(vf);
            const __m256 ok_v =
                _mm256_and_ps(_mm256_and_ps(_mm256_cmp_ps(vf, vzero, _CMP_GE_OQ), _mm256_cmp_ps(vf, v255, _CMP_LE_OQ)),
                              _mm256_cmp_ps(_mm256_cvtepi32_ps(vi), vf, _CMP_EQ_OQ));
            if (_mm256_movemask_ps(ok_v) != 0xFF) return false;
            if constexpr (HasPerm) {
                last_nz_d = (!_mm256_testz_si256(vi, vi)) ? (d + 7) : last_nz_d;
            }
            const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(vi), _mm256_extracti128_si256(vi, 1));
            const __m128i p8 = _mm_packus_epi16(p16, _mm_setzero_si128());
            _mm_storel_epi64(reinterpret_cast<__m128i*>(q_u8 + d), p8);
            vsum = _mm_add_epi32(vsum, _mm_sad_epu8(p8, _mm_setzero_si128()));
            vnsq = _mm_add_epi32(vnsq, _mm_madd_epi16(p16, p16));
        }
        sum += _mm_cvtsi128_si32(vsum);
        nsq += hsum_i32_sse(vnsq);
    }
#endif
    for (; d < D; ++d) {
        const float v = HasPerm ? q[perm[d]] : q[d];
        if (!(v >= 0.f && v <= 255.f)) return false;
        const int iv = static_cast<int>(v);
        if (static_cast<float>(iv) != v) return false;
        q_u8[d] = static_cast<uint8_t>(iv);
        if constexpr (HasPerm) {
            if (iv != 0) last_nz_d = d;
        }
        nsq += iv * iv;
        sum += iv;
    }
    if (d_pad > D) std::memset(q_u8 + D, 0, static_cast<size_t>(d_pad - D));
    *q_nsq = nsq;
    *q_sum128 = sum * 128;
    if (out_dpad_eff) {
        if constexpr (HasPerm) {
            const int eff = (last_nz_d < 0) ? 0 : ((last_nz_d + 64) & ~63);
            *out_dpad_eff = std::min(d_pad, eff);
        } else {
            *out_dpad_eff = d_pad;
        }
    }
    return true;
}

inline bool try_quantize_query_u8_exact_perm(const float* __restrict__ q, int D, int d_pad,
                                             const uint32_t* __restrict__ perm, uint8_t* __restrict__ q_u8,
                                             int32_t* __restrict__ q_nsq, int32_t* __restrict__ q_sum128,
                                             int* __restrict__ out_dpad_eff) {
    if (!perm) {
        return try_quantize_query_u8_exact_impl<false>(q, D, d_pad, nullptr, q_u8, q_nsq, q_sum128, out_dpad_eff);
    }
    return try_quantize_query_u8_exact_impl<true>(q, D, d_pad, perm, q_u8, q_nsq, q_sum128, out_dpad_eff);
}

inline bool try_quantize_query_u8_exact(const float* __restrict__ q, int D, int d_pad, uint8_t* __restrict__ q_u8,
                                        int32_t* __restrict__ q_nsq, int32_t* __restrict__ q_sum128) {
    return try_quantize_query_u8_exact_perm(q, D, d_pad, nullptr, q_u8, q_nsq, q_sum128, nullptr);
}

#if defined(__AVX2__)
inline __m128i hsum4_i32_avx2_vec(__m256i b0, __m256i b1, __m256i b2, __m256i b3) {
    const __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(b0, b1), _mm256_unpackhi_epi32(b0, b1));
    const __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(b2, b3), _mm256_unpackhi_epi32(b2, b3));
    const __m256i sum = _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
    return _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
}
inline void hsum4_i32_avx2(__m256i b0, __m256i b1, __m256i b2, __m256i b3, int32_t out[4]) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), hsum4_i32_avx2_vec(b0, b1, b2, b3));
}
#endif
#if defined(__AVX512BW__)
inline __m128i hsum4_i32_avx512_vec(__m512i s0, __m512i s1, __m512i s2, __m512i s3) {
    const __m512i u01 = _mm512_add_epi32(_mm512_unpacklo_epi32(s0, s1), _mm512_unpackhi_epi32(s0, s1));
    const __m512i u23 = _mm512_add_epi32(_mm512_unpacklo_epi32(s2, s3), _mm512_unpackhi_epi32(s2, s3));
    const __m512i sum = _mm512_add_epi32(_mm512_unpacklo_epi64(u01, u23), _mm512_unpackhi_epi64(u01, u23));
    const __m256i s256 = _mm256_add_epi32(_mm512_castsi512_si256(sum), _mm512_extracti64x4_epi64(sum, 1));
    return _mm_add_epi32(_mm256_castsi256_si128(s256), _mm256_extracti128_si256(s256, 1));
}
inline void hsum4_i32_avx512(__m512i s0, __m512i s1, __m512i s2, __m512i s3, int32_t out[4]) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), hsum4_i32_avx512_vec(s0, s1, s2, s3));
}
#endif

template <bool CHECK_ZERO = false>
inline int32_t dot_u8_s8(const uint8_t* __restrict__ q_u8, const int8_t* __restrict__ x_s8, int d_pad) {
    AF_ASSUME(d_pad > 0 && (d_pad & 63) == 0);
    int32_t dot = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
    if constexpr (!CHECK_ZERO) {
        if (d_pad == 128) {
            const __m512i vq0 = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8));
            const __m512i vq1 = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + 64));
            acc0 = _mm512_dpbusd_epi32(acc0, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x_s8)));
            acc1 = _mm512_dpbusd_epi32(acc1, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x_s8 + 64)));
            return _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
        }
    }
    int i = 0;
    for (; i + 128 <= d_pad; i += 128) {
        const __m512i vq0 = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i));
        const __m512i vq1 = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i + 64));
        if constexpr (CHECK_ZERO) {
            if (_mm512_test_epi8_mask(vq0, vq0) != 0)
                acc0 = _mm512_dpbusd_epi32(acc0, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x_s8 + i)));
            if (_mm512_test_epi8_mask(vq1, vq1) != 0)
                acc1 = _mm512_dpbusd_epi32(acc1, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x_s8 + i + 64)));
        } else {
            acc0 = _mm512_dpbusd_epi32(acc0, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(x_s8 + i)));
            acc1 = _mm512_dpbusd_epi32(acc1, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(x_s8 + i + 64)));
        }
    }
    for (; i + 64 <= d_pad; i += 64) {
        const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i));
        if constexpr (CHECK_ZERO) {
            if (_mm512_test_epi8_mask(vq, vq) == 0) continue;
        }
        acc0 = _mm512_dpbusd_epi32(acc0, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x_s8 + i)));
    }
    dot = _mm512_reduce_add_epi32(_mm512_add_epi32(acc0, acc1));
#elif defined(__AVX512BW__)
    __m512i acc_lo = _mm512_setzero_si512(), acc_hi = _mm512_setzero_si512();
    const __m512i m7f = _mm512_set1_epi8(0x7F);
    const __m512i m01 = _mm512_set1_epi8(0x01);
    const __m512i ones = _mm512_set1_epi16(1);
    if (d_pad <= 4064) {
        __m512i acc_hi16 = _mm512_setzero_si512();
        for (int i = 0; i + 64 <= d_pad; i += 64) {
            const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i));
            if constexpr (CHECK_ZERO) {
                if (_mm512_test_epi8_mask(vq, vq) == 0) continue;
            }
            const __m512i vs = _mm512_loadu_si512(reinterpret_cast<const void*>(x_s8 + i));
            const __m512i q_lo = _mm512_and_si512(vq, m7f);
            const __m512i q_hi = _mm512_and_si512(_mm512_srli_epi16(vq, 7), m01);
            acc_lo = _mm512_add_epi32(acc_lo, _mm512_madd_epi16(_mm512_maddubs_epi16(q_lo, vs), ones));
            acc_hi16 = _mm512_add_epi16(acc_hi16, _mm512_maddubs_epi16(q_hi, vs));
        }
        acc_hi = _mm512_madd_epi16(acc_hi16, ones);
    } else {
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
    }
    dot = _mm512_reduce_add_epi32(_mm512_add_epi32(acc_lo, _mm512_slli_epi32(acc_hi, 7)));
#elif defined(__AVX2__)
    __m256i acc_lo = _mm256_setzero_si256(), acc_hi = _mm256_setzero_si256();
    const __m256i m7f = _mm256_set1_epi8(0x7F);
    const __m256i m01 = _mm256_set1_epi8(0x01);
    const __m256i ones = _mm256_set1_epi16(1);
    if constexpr (!CHECK_ZERO) {
        if (d_pad == 128) {
            __m256i acc_hi16 = _mm256_setzero_si256();
            auto step32 = [&](int off) __attribute__((always_inline)) {
                const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + off));
                const __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_s8 + off));
                const __m256i q_lo = _mm256_and_si256(vq, m7f);
                const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(vq, 7), m01);
                acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, vs), ones));
                acc_hi16 = _mm256_add_epi16(acc_hi16, _mm256_maddubs_epi16(q_hi, vs));
            };
            step32(0);
            step32(32);
            step32(64);
            step32(96);
            acc_hi = _mm256_madd_epi16(acc_hi16, ones);
            return hsum_i32_avx2(_mm256_add_epi32(acc_lo, _mm256_slli_epi32(acc_hi, 7)));
        }
    }
    if (d_pad <= 4064) {
        __m256i acc_hi16 = _mm256_setzero_si256();
        for (int i = 0; i + 32 <= d_pad; i += 32) {
            const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + i));
            if constexpr (CHECK_ZERO) {
                if (_mm256_testz_si256(vq, vq)) continue;
            }
            const __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_s8 + i));
            if (_mm256_movemask_epi8(vq) == 0) {
                acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, vs), ones));
            } else {
                const __m256i q_lo = _mm256_and_si256(vq, m7f);
                const __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(vq, 7), m01);
                acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, vs), ones));
                acc_hi16 = _mm256_add_epi16(acc_hi16, _mm256_maddubs_epi16(q_hi, vs));
            }
        }
        acc_hi = _mm256_madd_epi16(acc_hi16, ones);
    } else {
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
    }
    dot = hsum_i32_avx2(_mm256_add_epi32(acc_lo, _mm256_slli_epi32(acc_hi, 7)));
#elif defined(__wasm_simd128__) && !defined(ARCFLARE_DISABLE_SIMD)
    v128_t acc = wasm_i32x4_splat(0);
    int i = 0;
    for (; i + 16 <= d_pad; i += 16) {
        const v128_t vq = wasm_v128_load(q_u8 + i);
        const v128_t vs = wasm_v128_load(x_s8 + i);
        acc =
            wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(wasm_u16x8_extend_low_u8x16(vq), wasm_i16x8_extend_low_i8x16(vs)));
        acc = wasm_i32x4_add(acc,
                             wasm_i32x4_dot_i16x8(wasm_u16x8_extend_high_u8x16(vq), wasm_i16x8_extend_high_i8x16(vs)));
    }
    dot = hsum_i32x4(acc);
    for (; i < d_pad; ++i) dot += static_cast<int32_t>(q_u8[i]) * static_cast<int32_t>(x_s8[i]);
#else
    for (int i = 0; i < d_pad; ++i) dot += static_cast<int32_t>(q_u8[i]) * static_cast<int32_t>(x_s8[i]);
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
                           const int8_t* __restrict__ x0, const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                           const int8_t* __restrict__ x3, const int32_t x_nsq[4], int d_pad, float* __restrict__ out,
                           [[maybe_unused]] bool q_all_le127_known = false,
                           [[maybe_unused]] bool q_all_le127_val = false) {
    AF_ASSUME(d_pad > 0 && (d_pad & 63) == 0);
    int32_t dots[4];
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    (void)q_all_le127_known;
    (void)q_all_le127_val;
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
            const __m128i s4 = hsum4_i32_avx512_vec(a0, a1, a2, a3);
            const __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_nsq));
            const __m128i vsum =
                _mm_add_epi32(_mm_set1_epi32(q_nsq - 2 * q_sum128), _mm_sub_epi32(vx, _mm_slli_epi32(s4, 1)));
            _mm_storeu_ps(out, _mm_cvtepi32_ps(vsum));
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
    const __m128i s4 = hsum4_i32_avx512_vec(a0, a1, a2, a3);
    const __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_nsq));
    const __m128i vsum = _mm_add_epi32(_mm_set1_epi32(q_nsq - 2 * q_sum128), _mm_sub_epi32(vx, _mm_slli_epi32(s4, 1)));
    _mm_storeu_ps(out, _mm_cvtepi32_ps(vsum));
    return;
#elif defined(__AVX512BW__)
    __m512i lo0 = _mm512_setzero_si512(), lo1 = _mm512_setzero_si512();
    __m512i lo2 = _mm512_setzero_si512(), lo3 = _mm512_setzero_si512();
    __m512i hi0 = _mm512_setzero_si512(), hi1 = _mm512_setzero_si512();
    __m512i hi2 = _mm512_setzero_si512(), hi3 = _mm512_setzero_si512();
    const __m512i m7f = _mm512_set1_epi8(0x7F), m01 = _mm512_set1_epi8(0x01), ones = _mm512_set1_epi16(1);
    if (d_pad <= 4064) {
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
            hi0 = _mm512_add_epi16(hi0, _mm512_maddubs_epi16(qh, s0));
            hi1 = _mm512_add_epi16(hi1, _mm512_maddubs_epi16(qh, s1));
            hi2 = _mm512_add_epi16(hi2, _mm512_maddubs_epi16(qh, s2));
            hi3 = _mm512_add_epi16(hi3, _mm512_maddubs_epi16(qh, s3));
        }
        hi0 = _mm512_madd_epi16(hi0, ones);
        hi1 = _mm512_madd_epi16(hi1, ones);
        hi2 = _mm512_madd_epi16(hi2, ones);
        hi3 = _mm512_madd_epi16(hi3, ones);
    } else {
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
    }
    hsum4_i32_avx512(_mm512_add_epi32(lo0, _mm512_slli_epi32(hi0, 7)), _mm512_add_epi32(lo1, _mm512_slli_epi32(hi1, 7)),
                     _mm512_add_epi32(lo2, _mm512_slli_epi32(hi2, 7)), _mm512_add_epi32(lo3, _mm512_slli_epi32(hi3, 7)),
                     dots);
#elif defined(__AVX2__)
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    const __m256i m7f = _mm256_set1_epi8(0x7F), m01 = _mm256_set1_epi8(0x01);
    const __m256i ones = _mm256_set1_epi16(1), v128 = _mm256_set1_epi16(128);
    auto step32_4x_le127 = [&](int off) __attribute__((always_inline)) {
        const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + off));
        const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off));
        const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + off));
        const __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2 + off));
        const __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3 + off));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s0), ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s1), ones));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s2), ones));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s3), ones));
    };
    auto step32_4x_full = [&](int off) __attribute__((always_inline)) {
        const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + off));
        const __m256i ql = _mm256_and_si256(vq, m7f);
        const __m256i qh = _mm256_and_si256(_mm256_srli_epi16(vq, 7), m01);
        const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + off));
        const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + off));
        const __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2 + off));
        const __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3 + off));
        a0 = _mm256_add_epi32(a0, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ql, s0), ones),
                                                   _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s0), v128)));
        a1 = _mm256_add_epi32(a1, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ql, s1), ones),
                                                   _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s1), v128)));
        a2 = _mm256_add_epi32(a2, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ql, s2), ones),
                                                   _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s2), v128)));
        a3 = _mm256_add_epi32(a3, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ql, s3), ones),
                                                   _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s3), v128)));
    };
    auto run_4x_deferred_hi16 = [&](bool check_zero) __attribute__((always_inline)) {
        __m256i h0 = _mm256_setzero_si256(), h1 = _mm256_setzero_si256();
        __m256i h2 = _mm256_setzero_si256(), h3 = _mm256_setzero_si256();
        for (int i = 0; i + 32 <= d_pad; i += 32) {
            const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + i));
            if (check_zero && _mm256_testz_si256(vq, vq)) continue;
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + i));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + i));
            const __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2 + i));
            const __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3 + i));
            if (_mm256_movemask_epi8(vq) == 0) {
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s0), ones));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s1), ones));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s2), ones));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s3), ones));
            } else {
                const __m256i ql = _mm256_and_si256(vq, m7f);
                const __m256i qh = _mm256_and_si256(_mm256_srli_epi16(vq, 7), m01);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(ql, s0), ones));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(ql, s1), ones));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(ql, s2), ones));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(ql, s3), ones));
                h0 = _mm256_add_epi16(h0, _mm256_maddubs_epi16(qh, s0));
                h1 = _mm256_add_epi16(h1, _mm256_maddubs_epi16(qh, s1));
                h2 = _mm256_add_epi16(h2, _mm256_maddubs_epi16(qh, s2));
                h3 = _mm256_add_epi16(h3, _mm256_maddubs_epi16(qh, s3));
            }
        }
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(h0, v128));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(h1, v128));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(h2, v128));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(h3, v128));
    };
    if constexpr (!CHECK_ZERO) {
        bool all_le127 = q_all_le127_val;
        if (!q_all_le127_known) {
            __m256i q_or = _mm256_setzero_si256();
            for (int i = 0; i + 32 <= d_pad; i += 32)
                q_or = _mm256_or_si256(q_or, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + i)));
            all_le127 = (_mm256_movemask_epi8(q_or) == 0);
        }
        if (all_le127) {
            for (int i = 0; i + 32 <= d_pad; i += 32) step32_4x_le127(i);
        } else if (d_pad <= 4064) {
            run_4x_deferred_hi16(false);
        } else {
            for (int i = 0; i + 32 <= d_pad; i += 32) step32_4x_full(i);
        }
    } else if (d_pad <= 4064) {
        run_4x_deferred_hi16(true);
    } else {
        for (int i = 0; i + 32 <= d_pad; i += 32) {
            const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + i));
            if (_mm256_testz_si256(vq, vq)) continue;
            step32_4x_full(i);
        }
    }
    const __m128i s4 = hsum4_i32_avx2_vec(a0, a1, a2, a3);
    const __m128i vx = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_nsq));
    const __m128i vsum = _mm_add_epi32(_mm_set1_epi32(q_nsq - 2 * q_sum128), _mm_sub_epi32(vx, _mm_slli_epi32(s4, 1)));
    _mm_storeu_ps(out, _mm_cvtepi32_ps(vsum));
    return;
#else
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int i = 0; i < d_pad; ++i) {
        const int32_t qv = static_cast<int32_t>(q_u8[i]);
        d0 += qv * static_cast<int32_t>(x0[i]);
        d1 += qv * static_cast<int32_t>(x1[i]);
        d2 += qv * static_cast<int32_t>(x2[i]);
        d3 += qv * static_cast<int32_t>(x3[i]);
    }
    dots[0] = d0;
    dots[1] = d1;
    dots[2] = d2;
    dots[3] = d3;
#endif
    for (int j = 0; j < 4; ++j) out[j] = static_cast<float>(q_nsq + x_nsq[j] - 2 * (dots[j] + q_sum128));
}

#if defined(__AVX2__)
inline __attribute__((always_inline)) void store_l2_u8_8x(__m128i s_lo, __m128i s_hi, int32_t q_nsq, int32_t q_sum128,
                                                          const int32_t x_nsq[8], float* __restrict__ out) noexcept {
    const __m256i vdots = _mm256_set_m128i(s_hi, s_lo);
    const __m256i vxnsq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_nsq));
    const __m256i vsum =
        _mm256_add_epi32(_mm256_set1_epi32(q_nsq - 2 * q_sum128), _mm256_sub_epi32(vxnsq, _mm256_slli_epi32(vdots, 1)));
    _mm256_storeu_ps(out, _mm256_cvtepi32_ps(vsum));
}
#endif

template <bool CHECK_ZERO = false>
inline void l2_sq_u8_s8_8x(const uint8_t* __restrict__ q_u8, int32_t q_nsq, int32_t q_sum128, const int8_t* const x[8],
                           const int32_t x_nsq[8], int d_pad, float* __restrict__ out,
                           [[maybe_unused]] bool q_all_le127_known = false,
                           [[maybe_unused]] bool q_all_le127_val = false) {
    AF_ASSUME(d_pad > 0 && (d_pad & 63) == 0);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    (void)q_all_le127_known;
    (void)q_all_le127_val;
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
            store_l2_u8_8x(hsum4_i32_avx512_vec(a0, a1, a2, a3), hsum4_i32_avx512_vec(a4, a5, a6, a7), q_nsq, q_sum128,
                           x_nsq, out);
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
    store_l2_u8_8x(hsum4_i32_avx512_vec(a0, a1, a2, a3), hsum4_i32_avx512_vec(a4, a5, a6, a7), q_nsq, q_sum128, x_nsq,
                   out);
#elif defined(__AVX512BW__)
    bool all_le127 = q_all_le127_val;
    if (!q_all_le127_known) {
        all_le127 = true;
        const __m512i msb = _mm512_set1_epi8(static_cast<char>(0x80));
        for (int i = 0; i + 64 <= d_pad; i += 64) {
            if (_mm512_test_epi8_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i)), msb) != 0) {
                all_le127 = false;
                break;
            }
        }
    }
    if (all_le127) {
        const __m512i ones = _mm512_set1_epi16(1);
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
        __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
        for (int i = 0; i + 64 <= d_pad; i += 64) {
            const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i));
            if constexpr (CHECK_ZERO) {
                if (_mm512_test_epi8_mask(vq, vq) == 0) continue;
            }
            a0 = _mm512_add_epi32(
                a0, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[0] + i))), ones));
            a1 = _mm512_add_epi32(
                a1, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[1] + i))), ones));
            a2 = _mm512_add_epi32(
                a2, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[2] + i))), ones));
            a3 = _mm512_add_epi32(
                a3, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[3] + i))), ones));
            a4 = _mm512_add_epi32(
                a4, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[4] + i))), ones));
            a5 = _mm512_add_epi32(
                a5, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[5] + i))), ones));
            a6 = _mm512_add_epi32(
                a6, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[6] + i))), ones));
            a7 = _mm512_add_epi32(
                a7, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[7] + i))), ones));
        }
        store_l2_u8_8x(hsum4_i32_avx512_vec(a0, a1, a2, a3), hsum4_i32_avx512_vec(a4, a5, a6, a7), q_nsq, q_sum128,
                       x_nsq, out);
        return;
    } else {
        const __m512i m7f = _mm512_set1_epi8(0x7F), m01 = _mm512_set1_epi8(0x01);
        const __m512i ones = _mm512_set1_epi16(1), v128 = _mm512_set1_epi16(128);
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
        __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
        if (d_pad <= 4064) {
            __m512i h0 = _mm512_setzero_si512(), h1 = _mm512_setzero_si512();
            __m512i h2 = _mm512_setzero_si512(), h3 = _mm512_setzero_si512();
            __m512i h4 = _mm512_setzero_si512(), h5 = _mm512_setzero_si512();
            __m512i h6 = _mm512_setzero_si512(), h7 = _mm512_setzero_si512();
            for (int i = 0; i + 64 <= d_pad; i += 64) {
                const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i));
                if constexpr (CHECK_ZERO) {
                    if (_mm512_test_epi8_mask(vq, vq) == 0) continue;
                }
                const __m512i ql = _mm512_and_si512(vq, m7f);
                const __m512i qh = _mm512_and_si512(_mm512_srli_epi16(vq, 7), m01);
                const __m512i s0 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[0] + i));
                const __m512i s1 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[1] + i));
                const __m512i s2 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[2] + i));
                const __m512i s3 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[3] + i));
                const __m512i s4 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[4] + i));
                const __m512i s5 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[5] + i));
                const __m512i s6 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[6] + i));
                const __m512i s7 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[7] + i));
                a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(_mm512_maddubs_epi16(ql, s0), ones));
                a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(_mm512_maddubs_epi16(ql, s1), ones));
                a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(_mm512_maddubs_epi16(ql, s2), ones));
                a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(_mm512_maddubs_epi16(ql, s3), ones));
                a4 = _mm512_add_epi32(a4, _mm512_madd_epi16(_mm512_maddubs_epi16(ql, s4), ones));
                a5 = _mm512_add_epi32(a5, _mm512_madd_epi16(_mm512_maddubs_epi16(ql, s5), ones));
                a6 = _mm512_add_epi32(a6, _mm512_madd_epi16(_mm512_maddubs_epi16(ql, s6), ones));
                a7 = _mm512_add_epi32(a7, _mm512_madd_epi16(_mm512_maddubs_epi16(ql, s7), ones));
                h0 = _mm512_add_epi16(h0, _mm512_maddubs_epi16(qh, s0));
                h1 = _mm512_add_epi16(h1, _mm512_maddubs_epi16(qh, s1));
                h2 = _mm512_add_epi16(h2, _mm512_maddubs_epi16(qh, s2));
                h3 = _mm512_add_epi16(h3, _mm512_maddubs_epi16(qh, s3));
                h4 = _mm512_add_epi16(h4, _mm512_maddubs_epi16(qh, s4));
                h5 = _mm512_add_epi16(h5, _mm512_maddubs_epi16(qh, s5));
                h6 = _mm512_add_epi16(h6, _mm512_maddubs_epi16(qh, s6));
                h7 = _mm512_add_epi16(h7, _mm512_maddubs_epi16(qh, s7));
            }
            a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(h0, v128));
            a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(h1, v128));
            a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(h2, v128));
            a3 = _mm512_add_epi32(a3, _mm512_madd_epi16(h3, v128));
            a4 = _mm512_add_epi32(a4, _mm512_madd_epi16(h4, v128));
            a5 = _mm512_add_epi32(a5, _mm512_madd_epi16(h5, v128));
            a6 = _mm512_add_epi32(a6, _mm512_madd_epi16(h6, v128));
            a7 = _mm512_add_epi32(a7, _mm512_madd_epi16(h7, v128));
        } else {
            for (int i = 0; i + 64 <= d_pad; i += 64) {
                const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i));
                if constexpr (CHECK_ZERO) {
                    if (_mm512_test_epi8_mask(vq, vq) == 0) continue;
                }
                const __m512i ql = _mm512_and_si512(vq, m7f);
                const __m512i qh = _mm512_and_si512(_mm512_srli_epi16(vq, 7), m01);
                const __m512i s0 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[0] + i));
                const __m512i s1 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[1] + i));
                const __m512i s2 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[2] + i));
                const __m512i s3 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[3] + i));
                const __m512i s4 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[4] + i));
                const __m512i s5 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[5] + i));
                const __m512i s6 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[6] + i));
                const __m512i s7 = _mm512_loadu_si512(reinterpret_cast<const void*>(x[7] + i));
                a0 = _mm512_add_epi32(a0, _mm512_add_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(ql, s0), ones),
                                                           _mm512_madd_epi16(_mm512_maddubs_epi16(qh, s0), v128)));
                a1 = _mm512_add_epi32(a1, _mm512_add_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(ql, s1), ones),
                                                           _mm512_madd_epi16(_mm512_maddubs_epi16(qh, s1), v128)));
                a2 = _mm512_add_epi32(a2, _mm512_add_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(ql, s2), ones),
                                                           _mm512_madd_epi16(_mm512_maddubs_epi16(qh, s2), v128)));
                a3 = _mm512_add_epi32(a3, _mm512_add_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(ql, s3), ones),
                                                           _mm512_madd_epi16(_mm512_maddubs_epi16(qh, s3), v128)));
                a4 = _mm512_add_epi32(a4, _mm512_add_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(ql, s4), ones),
                                                           _mm512_madd_epi16(_mm512_maddubs_epi16(qh, s4), v128)));
                a5 = _mm512_add_epi32(a5, _mm512_add_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(ql, s5), ones),
                                                           _mm512_madd_epi16(_mm512_maddubs_epi16(qh, s5), v128)));
                a6 = _mm512_add_epi32(a6, _mm512_add_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(ql, s6), ones),
                                                           _mm512_madd_epi16(_mm512_maddubs_epi16(qh, s6), v128)));
                a7 = _mm512_add_epi32(a7, _mm512_add_epi32(_mm512_madd_epi16(_mm512_maddubs_epi16(ql, s7), ones),
                                                           _mm512_madd_epi16(_mm512_maddubs_epi16(qh, s7), v128)));
            }
        }
        store_l2_u8_8x(hsum4_i32_avx512_vec(a0, a1, a2, a3), hsum4_i32_avx512_vec(a4, a5, a6, a7), q_nsq, q_sum128,
                       x_nsq, out);
    }
#elif defined(__AVX2__)
    bool all_le127 = q_all_le127_val;
    if (!q_all_le127_known) {
        __m256i q_or = _mm256_setzero_si256();
        for (int i = 0; i + 32 <= d_pad; i += 32)
            q_or = _mm256_or_si256(q_or, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + i)));
        all_le127 = (_mm256_movemask_epi8(q_or) == 0);
    }
    if (all_le127) {
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
        __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
        for (int i = 0; i + 32 <= d_pad; i += 32) {
            const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + i));
            if constexpr (CHECK_ZERO) {
                if (_mm256_testz_si256(vq, vq)) continue;
            }
            a0 = _mm256_add_epi32(
                a0,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[0] + i))), ones));
            a1 = _mm256_add_epi32(
                a1,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[1] + i))), ones));
            a2 = _mm256_add_epi32(
                a2,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[2] + i))), ones));
            a3 = _mm256_add_epi32(
                a3,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[3] + i))), ones));
            a4 = _mm256_add_epi32(
                a4,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[4] + i))), ones));
            a5 = _mm256_add_epi32(
                a5,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[5] + i))), ones));
            a6 = _mm256_add_epi32(
                a6,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[6] + i))), ones));
            a7 = _mm256_add_epi32(
                a7,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(vq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[7] + i))), ones));
        }
        store_l2_u8_8x(hsum4_i32_avx2_vec(a0, a1, a2, a3), hsum4_i32_avx2_vec(a4, a5, a6, a7), q_nsq, q_sum128, x_nsq,
                       out);
        return;
    } else {
        const __m256i m7f = _mm256_set1_epi8(0x7F), m01 = _mm256_set1_epi8(0x01);
        const __m256i ones = _mm256_set1_epi16(1), v128 = _mm256_set1_epi16(128);
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
        __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
        for (int i = 0; i + 32 <= d_pad; i += 32) {
            const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + i));
            if constexpr (CHECK_ZERO) {
                if (_mm256_testz_si256(vq, vq)) continue;
            }
            const __m256i s0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[0] + i));
            const __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[1] + i));
            const __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[2] + i));
            const __m256i s3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[3] + i));
            const __m256i s4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[4] + i));
            const __m256i s5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[5] + i));
            const __m256i s6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[6] + i));
            const __m256i s7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[7] + i));
            if (_mm256_movemask_epi8(vq) == 0) {
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s0), ones));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s1), ones));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s2), ones));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s3), ones));
                a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s4), ones));
                a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s5), ones));
                a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s6), ones));
                a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_maddubs_epi16(vq, s7), ones));
            } else {
                const __m256i ql = _mm256_and_si256(vq, m7f);
                const __m256i qh = _mm256_and_si256(_mm256_srli_epi16(vq, 7), m01);
                a0 = _mm256_add_epi32(a0, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ql, s0), ones),
                                                           _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s0), v128)));
                a1 = _mm256_add_epi32(a1, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ql, s1), ones),
                                                           _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s1), v128)));
                a2 = _mm256_add_epi32(a2, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ql, s2), ones),
                                                           _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s2), v128)));
                a3 = _mm256_add_epi32(a3, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ql, s3), ones),
                                                           _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s3), v128)));
                a4 = _mm256_add_epi32(a4, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ql, s4), ones),
                                                           _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s4), v128)));
                a5 = _mm256_add_epi32(a5, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ql, s5), ones),
                                                           _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s5), v128)));
                a6 = _mm256_add_epi32(a6, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ql, s6), ones),
                                                           _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s6), v128)));
                a7 = _mm256_add_epi32(a7, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ql, s7), ones),
                                                           _mm256_madd_epi16(_mm256_maddubs_epi16(qh, s7), v128)));
            }
        }
        store_l2_u8_8x(hsum4_i32_avx2_vec(a0, a1, a2, a3), hsum4_i32_avx2_vec(a4, a5, a6, a7), q_nsq, q_sum128, x_nsq,
                       out);
    }
#else
    l2_sq_u8_s8_4x<CHECK_ZERO>(q_u8, q_nsq, q_sum128, x[0], x[1], x[2], x[3], x_nsq, d_pad, out);
    l2_sq_u8_s8_4x<CHECK_ZERO>(q_u8, q_nsq, q_sum128, x[4], x[5], x[6], x[7], x_nsq + 4, d_pad, out + 4);
#endif
}

template <bool CHECK_ZERO = false>
inline void l2_sq_u8_s8_16x(const uint8_t* __restrict__ q_u8, int32_t q_nsq, int32_t q_sum128,
                            const int8_t* const x[16], const int32_t* __restrict__ x_nsq, int d_pad,
                            float* __restrict__ out, bool q_all_le127_known = false, bool q_all_le127_val = false) {
    AF_ASSUME(d_pad > 0 && (d_pad & 63) == 0);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    (void)q_all_le127_known;
    (void)q_all_le127_val;
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
    __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
    __m512i a8 = _mm512_setzero_si512(), a9 = _mm512_setzero_si512();
    __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512();
    __m512i a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();
    __m512i a14 = _mm512_setzero_si512(), a15 = _mm512_setzero_si512();
    if constexpr (!CHECK_ZERO) {
        if (d_pad == 128) {
            const __m512i vq0 = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8));
            const __m512i vq1 = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + 64));
            auto eval8_d128 = [&](const int8_t* const* xp, __m128i& lo4, __m128i& hi4) __attribute__((always_inline)) {
                __m512i b0 = _mm512_setzero_si512(), b1 = _mm512_setzero_si512();
                __m512i b2 = _mm512_setzero_si512(), b3 = _mm512_setzero_si512();
                __m512i b4 = _mm512_setzero_si512(), b5 = _mm512_setzero_si512();
                __m512i b6 = _mm512_setzero_si512(), b7 = _mm512_setzero_si512();
                b0 = _mm512_dpbusd_epi32(b0, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[0])));
                b0 = _mm512_dpbusd_epi32(b0, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[0] + 64)));
                b1 = _mm512_dpbusd_epi32(b1, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[1])));
                b1 = _mm512_dpbusd_epi32(b1, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[1] + 64)));
                b2 = _mm512_dpbusd_epi32(b2, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[2])));
                b2 = _mm512_dpbusd_epi32(b2, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[2] + 64)));
                b3 = _mm512_dpbusd_epi32(b3, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[3])));
                b3 = _mm512_dpbusd_epi32(b3, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[3] + 64)));
                b4 = _mm512_dpbusd_epi32(b4, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[4])));
                b4 = _mm512_dpbusd_epi32(b4, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[4] + 64)));
                b5 = _mm512_dpbusd_epi32(b5, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[5])));
                b5 = _mm512_dpbusd_epi32(b5, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[5] + 64)));
                b6 = _mm512_dpbusd_epi32(b6, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[6])));
                b6 = _mm512_dpbusd_epi32(b6, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[6] + 64)));
                b7 = _mm512_dpbusd_epi32(b7, vq0, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[7])));
                b7 = _mm512_dpbusd_epi32(b7, vq1, _mm512_loadu_si512(reinterpret_cast<const void*>(xp[7] + 64)));
                lo4 = hsum4_i32_avx512_vec(b0, b1, b2, b3);
                hi4 = hsum4_i32_avx512_vec(b4, b5, b6, b7);
            };
            __m128i s0, s1, s2, s3;
            eval8_d128(x, s0, s1);
            eval8_d128(x + 8, s2, s3);
            const __m512i vdots =
                _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set_m128i(s1, s0)), _mm256_set_m128i(s3, s2), 1);
            const __m512i vxnsq = _mm512_loadu_si512(reinterpret_cast<const void*>(x_nsq));
            const __m512i vsum = _mm512_add_epi32(_mm512_set1_epi32(q_nsq - 2 * q_sum128),
                                                  _mm512_sub_epi32(vxnsq, _mm512_slli_epi32(vdots, 1)));
            _mm512_storeu_ps(out, _mm512_cvtepi32_ps(vsum));
            return;
        } else {
            for (int i = 0; i + 64 <= d_pad; i += 64) {
                const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i));
                a0 = _mm512_dpbusd_epi32(a0, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[0] + i)));
                a1 = _mm512_dpbusd_epi32(a1, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[1] + i)));
                a2 = _mm512_dpbusd_epi32(a2, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[2] + i)));
                a3 = _mm512_dpbusd_epi32(a3, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[3] + i)));
                a4 = _mm512_dpbusd_epi32(a4, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[4] + i)));
                a5 = _mm512_dpbusd_epi32(a5, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[5] + i)));
                a6 = _mm512_dpbusd_epi32(a6, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[6] + i)));
                a7 = _mm512_dpbusd_epi32(a7, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[7] + i)));
                a8 = _mm512_dpbusd_epi32(a8, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[8] + i)));
                a9 = _mm512_dpbusd_epi32(a9, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[9] + i)));
                a10 = _mm512_dpbusd_epi32(a10, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[10] + i)));
                a11 = _mm512_dpbusd_epi32(a11, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[11] + i)));
                a12 = _mm512_dpbusd_epi32(a12, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[12] + i)));
                a13 = _mm512_dpbusd_epi32(a13, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[13] + i)));
                a14 = _mm512_dpbusd_epi32(a14, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[14] + i)));
                a15 = _mm512_dpbusd_epi32(a15, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[15] + i)));
            }
        }
    } else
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
            a8 = _mm512_dpbusd_epi32(a8, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[8] + i)));
            a9 = _mm512_dpbusd_epi32(a9, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[9] + i)));
            a10 = _mm512_dpbusd_epi32(a10, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[10] + i)));
            a11 = _mm512_dpbusd_epi32(a11, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[11] + i)));
            a12 = _mm512_dpbusd_epi32(a12, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[12] + i)));
            a13 = _mm512_dpbusd_epi32(a13, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[13] + i)));
            a14 = _mm512_dpbusd_epi32(a14, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[14] + i)));
            a15 = _mm512_dpbusd_epi32(a15, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(x[15] + i)));
        }
    const __m128i s0 = hsum4_i32_avx512_vec(a0, a1, a2, a3);
    const __m128i s1 = hsum4_i32_avx512_vec(a4, a5, a6, a7);
    const __m128i s2 = hsum4_i32_avx512_vec(a8, a9, a10, a11);
    const __m128i s3 = hsum4_i32_avx512_vec(a12, a13, a14, a15);
    const __m512i vdots =
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set_m128i(s1, s0)), _mm256_set_m128i(s3, s2), 1);
    const __m512i vxnsq = _mm512_loadu_si512(reinterpret_cast<const void*>(x_nsq));
    const __m512i vsum =
        _mm512_add_epi32(_mm512_set1_epi32(q_nsq - 2 * q_sum128), _mm512_sub_epi32(vxnsq, _mm512_slli_epi32(vdots, 1)));
    _mm512_storeu_ps(out, _mm512_cvtepi32_ps(vsum));
#else
    l2_sq_u8_s8_8x<CHECK_ZERO>(q_u8, q_nsq, q_sum128, x, x_nsq, d_pad, out, q_all_le127_known, q_all_le127_val);
    l2_sq_u8_s8_8x<CHECK_ZERO>(q_u8, q_nsq, q_sum128, x + 8, x_nsq + 8, d_pad, out + 8, q_all_le127_known,
                               q_all_le127_val);
#endif
}

inline bool u8_all_le127(const uint8_t* __restrict__ q_u8, int d_pad) noexcept {
#if defined(__AVX512BW__)
    const __m512i msb = _mm512_set1_epi8(static_cast<char>(0x80));
    int i = 0;
    for (; i + 64 <= d_pad; i += 64) {
        if (_mm512_test_epi8_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(q_u8 + i)), msb) != 0) return false;
    }
    for (; i < d_pad; ++i) {
        if (q_u8[i] > 127) return false;
    }
    return true;
#elif defined(__AVX2__)
    __m256i q_or = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= d_pad; i += 32)
        q_or = _mm256_or_si256(q_or, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_u8 + i)));
    if (_mm256_movemask_epi8(q_or) != 0) return false;
    for (; i < d_pad; ++i) {
        if (q_u8[i] > 127) return false;
    }
    return true;
#else
    for (int i = 0; i < d_pad; ++i) {
        if (q_u8[i] > 127) return false;
    }
    return true;
#endif
}

[[nodiscard]] inline __attribute__((always_inline)) float eval_fp16_metric(const float* __restrict__ q,
                                                                           const uint16_t* __restrict__ vp, int D,
                                                                           bool is_angular,
                                                                           bool is_inner_product) noexcept {
    if (is_inner_product) [[unlikely]]
        return -ip_f32_fp16(q, vp, D);
    if (is_angular) {
        const float d2 = 2.0f - 2.0f * ip_f32_fp16(q, vp, D);
        return d2 > 0.0f ? d2 : 0.0f;
    }
    return l2_sq_f32_fp16(q, vp, D);
}

inline __attribute__((always_inline)) void eval_fp16_metric_4x(
    const float* __restrict__ q, const uint16_t* __restrict__ x0, const uint16_t* __restrict__ x1,
    const uint16_t* __restrict__ x2, const uint16_t* __restrict__ x3, int D, bool is_angular, bool is_inner_product,
    float* __restrict__ out) noexcept {
    if (is_inner_product) [[unlikely]] {
        ip_f32_fp16_4x(q, x0, x1, x2, x3, D, out);
#if defined(__AVX__)
        const __m128 vneg = _mm_set1_ps(-0.0f);
        _mm_storeu_ps(out, _mm_xor_ps(_mm_loadu_ps(out), vneg));
#else
        for (int b = 0; b < 4; ++b) out[b] = -out[b];
#endif
    } else if (is_angular) {
        ip_f32_fp16_4x(q, x0, x1, x2, x3, D, out);
#if defined(__AVX__)
        const __m128 vtwo = _mm_set1_ps(2.0f);
        const __m128 v = af_fnmadd128(vtwo, _mm_loadu_ps(out), vtwo);
        _mm_storeu_ps(out, _mm_max_ps(v, _mm_setzero_ps()));
#else
        for (int b = 0; b < 4; ++b) {
            const float d2 = 2.0f - 2.0f * out[b];
            out[b] = d2 > 0.0f ? d2 : 0.0f;
        }
#endif
    } else {
        l2_sq_f32_fp16_4x(q, x0, x1, x2, x3, D, out);
    }
}

inline __attribute__((always_inline)) void eval_fp16_metric_8x(
    const float* __restrict__ q, const uint16_t* __restrict__ x0, const uint16_t* __restrict__ x1,
    const uint16_t* __restrict__ x2, const uint16_t* __restrict__ x3, const uint16_t* __restrict__ x4,
    const uint16_t* __restrict__ x5, const uint16_t* __restrict__ x6, const uint16_t* __restrict__ x7, int D,
    bool is_angular, bool is_inner_product, float* __restrict__ out) noexcept {
    if (is_inner_product) [[unlikely]] {
        ip_f32_fp16_8x(q, x0, x1, x2, x3, x4, x5, x6, x7, D, out);
#if defined(__AVX2__)
        const __m256 vneg = _mm256_set1_ps(-0.0f);
        _mm256_storeu_ps(out, _mm256_xor_ps(_mm256_loadu_ps(out), vneg));
#else
        for (int b = 0; b < 8; ++b) out[b] = -out[b];
#endif
    } else if (is_angular) {
        ip_f32_fp16_8x(q, x0, x1, x2, x3, x4, x5, x6, x7, D, out);
#if defined(__AVX2__)
        const __m256 vtwo = _mm256_set1_ps(2.0f);
        const __m256 v = af_fnmadd256(vtwo, _mm256_loadu_ps(out), vtwo);
        _mm256_storeu_ps(out, _mm256_max_ps(v, _mm256_setzero_ps()));
#else
        for (int b = 0; b < 8; ++b) {
            const float d2 = 2.0f - 2.0f * out[b];
            out[b] = d2 > 0.0f ? d2 : 0.0f;
        }
#endif
    } else {
        l2_sq_f32_fp16_8x(q, x0, x1, x2, x3, x4, x5, x6, x7, D, out);
    }
}

} // namespace ArcFlare
