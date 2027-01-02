// include/arcflare/Sq4u.hpp
//
// SQ4U: meta-less global-scale 4-bit quantiser. One record = stride bytes of nibble codes
// (sift: 64 B = one cache line), NO per-vector meta.
//
//   decode      x_hat_d = lo_d + step * c_d,   c_d in [0,15]      (lo_d per dim, step global)
//   query       q'_d = q_rot_d - lo_d,  qq_d = clamp(round(2 q'_d / step), -112, 112)   (half-step integer)
//   distance    ||q' - step*c||^2 ~= (step/2)^2 * (sum qq_d^2 + 4 * S),   S = sum_d c_d (c_d - qq_d)   (int32 exact)
//     derivation: (qq - 2c)^2 = qq^2 - 4 qq c + 4 c^2.  Absolute L2^2 (no constant dropped).
//   ranges      c <= 15, |qq| <= 112 => w = c - qq in [-112,127] fits int8; maddubs pair sum <= 3810 < 32767.
//
// Record nibble layout is the same as sq4 (byte[i] = c[2i] | c[2i+1] << 4). The query is stored permuted so the
// kernel needs no nibble interleave: per 32-byte record chunk (16-byte tail chunk) [even dims | odd dims].
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
#include <emmintrin.h>
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
#include <arm_neon.h>
#elif defined(__wasm_simd128__) && !defined(ARCFLARE_DISABLE_SIMD)
#include <wasm_simd128.h>
#endif
#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/Compiler.hpp"
#include "arcflare/SIMDUtils.hpp"

namespace ArcFlare::sq4u {

// Record bytes: 16B multiple (>= ceil(d/2)). d_eff is a power of two, so d_eff>=32 gives exactly d/2 (sift: 64);
// d=1 (the only odd d_eff) needs one byte, rounded up to 16.
inline int stride_for(int d) {
    return (((d + 1) / 2) + 15) & ~15;
}

struct Codebook {
    float step = 0.f;
    std::vector<float> lo;   // d entries
    float sigma_ratio = 0.f; // diagnostic: max per-dim sigma / median per-dim sigma of the training sample
};

// x: row-major [n x d] (SRHT-rotated vectors). Deterministic: lo_d = mean_d - 7.5 step, step chosen from a fixed
// clip grid (box = mean +- clip*sigma_pool) by sample MSE.
inline Codebook train(const float* x, size_t n, int d) {
    Codebook cb;
    cb.lo.assign((size_t)d, 0.f);
    if (n == 0 || d <= 0) return cb;
    std::vector<double> mean((size_t)d, 0.0), var((size_t)d, 0.0);
    for (size_t i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j) mean[j] += x[i * d + j];
    for (int j = 0; j < d; ++j) mean[j] /= (double)n;
    for (size_t i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j) {
            const double t = x[i * d + j] - mean[j];
            var[j] += t * t;
        }
    double pool = 0;
    for (int j = 0; j < d; ++j) {
        pool += var[j];
        var[j] = std::sqrt(var[j] / (double)n);
    }
    const double sigma = std::sqrt(pool / ((double)n * d));
    std::vector<double> sd(var);
    std::sort(sd.begin(), sd.end());
    const double med = sd[sd.size() / 2];
    cb.sigma_ratio = med > 0 ? (float)(sd.back() / med) : 0.f;
    static const double kClip[8] = {2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0};
    alignas(64) float step_g[8], inv_g[8];
    alignas(64) double mse_g[8] = {};
    for (int g = 0; g < 8; ++g) {
        step_g[g] = static_cast<float>(kClip[g] * sigma / 7.5);
        inv_g[g] = (step_g[g] > 0.f) ? (1.f / step_g[g]) : 0.f;
    }
    std::vector<float, AlignedAlloc<float, 64>> mean_f(static_cast<size_t>(d));
    for (int j = 0; j < d; ++j) mean_f[j] = static_cast<float>(mean[j]);
    double m0 = 0, m1 = 0, m2 = 0, m3 = 0, m4 = 0, m5 = 0, m6 = 0, m7 = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : m0, m1, m2, m3, m4, m5, m6, m7)                                                 \
    schedule(static) if (n * static_cast<size_t>(d) >= 65536)
#endif
    for (size_t i = 0; i < n; ++i) {
        const float* xi = x + i * static_cast<size_t>(d);
        double rm[8] = {};
#if defined(__AVX512F__)
        const __m512 vh5 = _mm512_set1_ps(0.5f);
        const __m512 v05 = _mm512_setzero_ps();
        const __m512 v155 = _mm512_set1_ps(15.f);
        const __m512 v755 = _mm512_set1_ps(7.5f);
        for (int g0 = 0; g0 < 8; g0 += 4) {
            __m512 vacc5[4], vs5[4], vinv5[4], voff5[4];
            for (int k = 0; k < 4; ++k) {
                vacc5[k] = _mm512_setzero_ps();
                vs5[k] = _mm512_set1_ps(step_g[g0 + k]);
                vinv5[k] = _mm512_set1_ps(inv_g[g0 + k]);
                voff5[k] = _mm512_mul_ps(v755, vs5[k]);
            }
            int j = 0;
            for (; j + 16 <= d; j += 16) {
                const __m512 xm = _mm512_sub_ps(_mm512_loadu_ps(xi + j), _mm512_loadu_ps(mean_f.data() + j));
                for (int k = 0; k < 4; ++k) {
                    const __m512 diff = _mm512_add_ps(xm, voff5[k]);
                    __m512 c = _mm512_floor_ps(_mm512_fmadd_ps(diff, vinv5[k], vh5));
                    c = _mm512_min_ps(v155, _mm512_max_ps(v05, c));
                    const __m512 err = _mm512_fnmadd_ps(c, vs5[k], diff);
                    vacc5[k] = _mm512_fmadd_ps(err, err, vacc5[k]);
                }
            }
            for (int k = 0; k < 4; ++k) rm[g0 + k] += static_cast<double>(_mm512_reduce_add_ps(vacc5[k]));
        }
        int j = (d & ~15);
#elif defined(__AVX2__)
        const __m256 vh = _mm256_set1_ps(0.5f);
        const __m256 v0 = _mm256_setzero_ps();
        const __m256 v15 = _mm256_set1_ps(15.f);
        const __m256 v75 = _mm256_set1_ps(7.5f);
        for (int g0 = 0; g0 < 8; g0 += 2) {
            __m256 vacc0 = _mm256_setzero_ps(), vacc1 = _mm256_setzero_ps();
            const __m256 vs0 = _mm256_set1_ps(step_g[g0]);
            const __m256 vs1 = _mm256_set1_ps(step_g[g0 + 1]);
            const __m256 vinv0 = _mm256_set1_ps(inv_g[g0]);
            const __m256 vinv1 = _mm256_set1_ps(inv_g[g0 + 1]);
            const __m256 voff0 = _mm256_mul_ps(v75, vs0);
            const __m256 voff1 = _mm256_mul_ps(v75, vs1);
            int j = 0;
            for (; j + 8 <= d; j += 8) {
                const __m256 xm = _mm256_sub_ps(_mm256_loadu_ps(xi + j), _mm256_loadu_ps(mean_f.data() + j));
                const __m256 diff0 = _mm256_add_ps(xm, voff0);
                __m256 c0 = _mm256_floor_ps(af_fmadd256(diff0, vinv0, vh));
                c0 = _mm256_min_ps(v15, _mm256_max_ps(v0, c0));
                const __m256 err0 = af_fnmadd256(c0, vs0, diff0);
                vacc0 = af_fmadd256(err0, err0, vacc0);
                const __m256 diff1 = _mm256_add_ps(xm, voff1);
                __m256 c1 = _mm256_floor_ps(af_fmadd256(diff1, vinv1, vh));
                c1 = _mm256_min_ps(v15, _mm256_max_ps(v0, c1));
                const __m256 err1 = af_fnmadd256(c1, vs1, diff1);
                vacc1 = af_fmadd256(err1, err1, vacc1);
            }
            rm[g0] += static_cast<double>(hsum_ps_avx2(vacc0));
            rm[g0 + 1] += static_cast<double>(hsum_ps_avx2(vacc1));
        }
        int j = (d & ~7);
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
        const __m128 vh = _mm_set1_ps(0.5f);
        const __m128 v0 = _mm_setzero_ps();
        const __m128 v15 = _mm_set1_ps(15.f);
        const __m128 v75 = _mm_set1_ps(7.5f);
        for (int g0 = 0; g0 < 8; g0 += 2) {
            __m128 vacc0 = _mm_setzero_ps(), vacc1 = _mm_setzero_ps();
            const __m128 vs0 = _mm_set1_ps(step_g[g0]);
            const __m128 vs1 = _mm_set1_ps(step_g[g0 + 1]);
            const __m128 vinv0 = _mm_set1_ps(inv_g[g0]);
            const __m128 vinv1 = _mm_set1_ps(inv_g[g0 + 1]);
            const __m128 voff0 = _mm_mul_ps(v75, vs0);
            const __m128 voff1 = _mm_mul_ps(v75, vs1);
            int j = 0;
            for (; j + 4 <= d; j += 4) {
                const __m128 xm = _mm_sub_ps(_mm_loadu_ps(xi + j), _mm_loadu_ps(mean_f.data() + j));
                const __m128 diff0 = _mm_add_ps(xm, voff0);
                const __m128 t0 = _mm_min_ps(v15, _mm_max_ps(v0, af_fmadd128(diff0, vinv0, vh)));
                const __m128 c0 = _mm_cvtepi32_ps(_mm_cvttps_epi32(t0));
                const __m128 err0 = af_fnmadd128(c0, vs0, diff0);
                vacc0 = af_fmadd128(err0, err0, vacc0);
                const __m128 diff1 = _mm_add_ps(xm, voff1);
                const __m128 t1 = _mm_min_ps(v15, _mm_max_ps(v0, af_fmadd128(diff1, vinv1, vh)));
                const __m128 c1 = _mm_cvtepi32_ps(_mm_cvttps_epi32(t1));
                const __m128 err1 = af_fnmadd128(c1, vs1, diff1);
                vacc1 = af_fmadd128(err1, err1, vacc1);
            }
            rm[g0] += static_cast<double>(hsum_ps_sse(vacc0));
            rm[g0 + 1] += static_cast<double>(hsum_ps_sse(vacc1));
        }
        int j = (d & ~3);
#else
        int j = 0;
#endif
        for (; j < d; ++j) {
            const float xm = xi[j] - mean_f[j];
            for (int g = 0; g < 8; ++g) {
                const float diff = xm + 7.5f * step_g[g];
                float c = std::floor(diff * inv_g[g] + 0.5f);
                c = std::min(15.f, std::max(0.f, c));
                const float e = diff - step_g[g] * c;
                rm[g] += static_cast<double>(e) * e;
            }
        }
        m0 += rm[0];
        m1 += rm[1];
        m2 += rm[2];
        m3 += rm[3];
        m4 += rm[4];
        m5 += rm[5];
        m6 += rm[6];
        m7 += rm[7];
    }
    mse_g[0] = m0;
    mse_g[1] = m1;
    mse_g[2] = m2;
    mse_g[3] = m3;
    mse_g[4] = m4;
    mse_g[5] = m5;
    mse_g[6] = m6;
    mse_g[7] = m7;
    double best = -1;
    float best_s = 0.f;
    for (int g = 0; g < 8; ++g) {
        if (!(step_g[g] > 0.f)) continue;
        if (best < 0 || mse_g[g] < best) {
            best = mse_g[g];
            best_s = step_g[g];
        }
    }
    cb.step = best_s;
    for (int j = 0; j < d; ++j) cb.lo[j] = (float)(mean[j] - 7.5 * (double)best_s);
    return cb;
}

inline void encode(const float* x, const float* lo_p, float step, int d, uint8_t* rec, int stride) {
    if (step <= 0.0f) {
        std::memset(rec, 0, static_cast<size_t>(stride));
        return;
    }
#if defined(__AVX512F__) || defined(__AVX2__) || (defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD))
    const int simd_bytes = (d & ~15) >> 1;
    if (simd_bytes < stride) {
        std::memset(rec + simd_bytes, 0, static_cast<size_t>(stride - simd_bytes));
    }
#else
    std::memset(rec, 0, static_cast<size_t>(stride));
#endif
    const float inv = 1.f / step;
    int j = 0;
#if defined(__AVX512F__)
    const __m512 vinv5 = _mm512_set1_ps(inv);
    const __m512 vh5 = _mm512_set1_ps(0.5f);
    const __m512 v05 = _mm512_setzero_ps();
    const __m512 v155 = _mm512_set1_ps(15.f);
    const __m128i mlo5 = _mm_set1_epi16(0x00FF);
    for (; j + 16 <= d; j += 16) {
        const __m512 cf = _mm512_min_ps(
            v155,
            _mm512_max_ps(v05, _mm512_floor_ps(_mm512_fmadd_ps(
                                   _mm512_sub_ps(_mm512_loadu_ps(x + j), _mm512_loadu_ps(lo_p + j)), vinv5, vh5))));
        const __m512i i16 = _mm512_cvttps_epi32(cf);
        const __m128i b16 = _mm512_cvtepi32_epi8(i16);
        const __m128i ev = _mm_and_si128(b16, mlo5);
        const __m128i od = _mm_srli_epi16(b16, 4);
        const __m128i nib =
            _mm_packus_epi16(_mm_or_si128(ev, _mm_and_si128(od, _mm_set1_epi16(0x00F0))), _mm_setzero_si128());
        _mm_storel_epi64(reinterpret_cast<__m128i*>(rec + (j >> 1)), nib);
    }
#elif defined(__AVX2__)
    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256 vh = _mm256_set1_ps(0.5f);
    const __m256 v0 = _mm256_setzero_ps();
    const __m256 v15 = _mm256_set1_ps(15.f);
    const __m128i mlo = _mm_set1_epi16(0x00FF);
    for (; j + 16 <= d; j += 16) {
        const __m256 c0f = _mm256_min_ps(
            v15,
            _mm256_max_ps(
                v0, _mm256_floor_ps(_mm256_add_ps(
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(lo_p + j)), vinv), vh))));
        const __m256 c1f = _mm256_min_ps(
            v15,
            _mm256_max_ps(
                v0, _mm256_floor_ps(_mm256_add_ps(
                        _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + j + 8), _mm256_loadu_ps(lo_p + j + 8)), vinv),
                        vh))));
        const __m256i i0 = _mm256_cvttps_epi32(c0f);
        const __m256i i1 = _mm256_cvttps_epi32(c1f);
        const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        const __m128i b16 = _mm_packus_epi16(p0, p1);
        const __m128i ev = _mm_and_si128(b16, mlo);
        const __m128i od = _mm_srli_epi16(b16, 4);
        const __m128i nib =
            _mm_packus_epi16(_mm_or_si128(ev, _mm_and_si128(od, _mm_set1_epi16(0x00F0))), _mm_setzero_si128());
        _mm_storel_epi64(reinterpret_cast<__m128i*>(rec + (j >> 1)), nib);
    }
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    const __m128 vinv = _mm_set1_ps(inv);
    const __m128 vh = _mm_set1_ps(0.5f);
    const __m128 v0 = _mm_setzero_ps();
    const __m128 v15 = _mm_set1_ps(15.f);
    const __m128i mlo = _mm_set1_epi16(0x00FF);
    for (; j + 16 <= d; j += 16) {
        auto q4 = [&](int off) __attribute__((always_inline)) -> __m128i {
            const __m128 t =
                _mm_add_ps(_mm_mul_ps(_mm_sub_ps(_mm_loadu_ps(x + off), _mm_loadu_ps(lo_p + off)), vinv), vh);
            return _mm_cvttps_epi32(_mm_min_ps(v15, _mm_max_ps(v0, t)));
        };
        const __m128i p0 = _mm_packs_epi32(q4(j), q4(j + 4));
        const __m128i p1 = _mm_packs_epi32(q4(j + 8), q4(j + 12));
        const __m128i b16 = _mm_packus_epi16(p0, p1);
        const __m128i ev = _mm_and_si128(b16, mlo);
        const __m128i od = _mm_srli_epi16(b16, 4);
        const __m128i nib =
            _mm_packus_epi16(_mm_or_si128(ev, _mm_and_si128(od, _mm_set1_epi16(0x00F0))), _mm_setzero_si128());
        _mm_storel_epi64(reinterpret_cast<__m128i*>(rec + (j >> 1)), nib);
    }
#endif
    for (; j < d; ++j) {
        float c = std::floor((x[j] - lo_p[j]) * inv + 0.5f);
        c = std::min(15.f, std::max(0.f, c));
        rec[j >> 1] |= (uint8_t)((unsigned)c << ((j & 1) * 4));
    }
}

inline void encode(const float* x, const Codebook& cb, uint8_t* rec, int stride) {
    encode(x, cb.lo.data(), cb.step, static_cast<int>(cb.lo.size()), rec, stride);
}

inline void decode(const uint8_t* rec, const Codebook& cb, int d, float* out) {
    for (int j = 0; j < d; ++j) out[j] = cb.lo[j] + cb.step * (float)((rec[j >> 1] >> ((j & 1) * 4)) & 15);
}

namespace detail {
#if defined(__AVX2__)
inline int32_t hsum_i32(__m256i v) {
    return ArcFlare::hsum_i32_avx2(v);
}

inline void hsum4_i32_256(__m256i b0, __m256i b1, __m256i b2, __m256i b3, int32_t out4[4]) {
    ArcFlare::hsum4_i32_avx2(b0, b1, b2, b3, out4);
}
#endif

#if defined(__AVX512F__)
inline __m128i hsum_128lanes_avx512_vec(__m512i p) {
    __m512i t = _mm512_add_epi32(p, _mm512_shuffle_epi32(p, _MM_PERM_CDAB));
    t = _mm512_add_epi32(t, _mm512_shuffle_epi32(t, _MM_PERM_BADC));
    const __m512i perm = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 8, 4, 0);
    return _mm512_castsi512_si128(_mm512_permutexvar_epi32(perm, t));
}
inline void hsum_128lanes_avx512(__m512i p, int32_t out4[4]) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out4), hsum_128lanes_avx512_vec(p));
}
#endif

#if defined(__AVX512BW__)
consteval std::array<uint8_t, 64> make_deint_idx(uint8_t offset) {
    std::array<uint8_t, 64> a{};
    for (size_t i = 0; i < 64; ++i) a[i] = static_cast<uint8_t>(2 * i + offset);
    return a;
}
consteval std::array<int32_t, 16> make_lane_perm16() {
    std::array<int32_t, 16> a{};
    for (int col = 0; col < 4; ++col)
        for (int lane = 0; lane < 4; ++lane) a[col * 4 + lane] = lane * 4 + col;
    return a;
}
consteval std::array<int32_t, 16> make_lane_perm8() {
    std::array<int32_t, 16> a{};
    for (int i = 0; i < 4; ++i) {
        a[i] = i * 4;
        a[i + 4] = i * 4 + 1;
    }
    return a;
}
alignas(64) inline constexpr auto kEvenIdx = make_deint_idx(0);
alignas(64) inline constexpr auto kOddIdx = make_deint_idx(1);
alignas(64) inline constexpr auto kLanePerm16 = make_lane_perm16();
alignas(64) inline constexpr auto kLanePerm8 = make_lane_perm8();
#endif

} // namespace detail

// Chunking shared by permute_query and the kernels: 64-byte chunks on AVX-512BW (else 32-byte),
// then 32-byte and at most one 16-byte tail chunk.
// qq (natural order, d entries; dims >= d are 0) -> qperm (2*stride bytes).
inline void permute_query(const int8_t* qq, int d, int stride, int8_t* qperm) {
    AF_ASSUME(stride > 0 && (stride & 15) == 0);
#if defined(__AVX512VBMI__) && defined(__AVX512BW__)
    const __m512i v_even_idx = _mm512_load_si512(detail::kEvenIdx.data());
    const __m512i v_odd_idx = _mm512_load_si512(detail::kOddIdx.data());
#endif
#if defined(__AVX2__)
    const __m256i shuf_deint = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10,
                                                12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
#endif
    for (int o = 0; o < stride;) {
#if defined(__AVX512BW__)
        const int w = (stride - o >= 64) ? 64 : (stride - o >= 32) ? 32 : 16;
#else
        const int w = (stride - o >= 32) ? 32 : 16;
#endif
#if defined(__AVX512VBMI__) && defined(__AVX512BW__)
        if (w == 64 && 2 * (o + 64) <= d) {
            const __m512i a = _mm512_loadu_si512(reinterpret_cast<const void*>(qq + 2 * o));
            const __m512i b = _mm512_loadu_si512(reinterpret_cast<const void*>(qq + 2 * o + 64));
            _mm512_storeu_si512(reinterpret_cast<void*>(qperm + 2 * o), _mm512_permutex2var_epi8(a, v_even_idx, b));
            _mm512_storeu_si512(reinterpret_cast<void*>(qperm + 2 * o + 64), _mm512_permutex2var_epi8(a, v_odd_idx, b));
            o += 64;
            continue;
        }
#endif
#if defined(__AVX2__)
        if (w == 64 && 2 * (o + 64) <= d) {
            const __m256i pa =
                _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qq + 2 * o)), shuf_deint);
            const __m256i pb =
                _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qq + 2 * o + 32)), shuf_deint);
            const __m256i pc =
                _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qq + 2 * o + 64)), shuf_deint);
            const __m256i pd =
                _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qq + 2 * o + 96)), shuf_deint);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qperm + 2 * o),
                                _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(pa, pb), 0xD8));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qperm + 2 * o + 32),
                                _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(pc, pd), 0xD8));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qperm + 2 * o + 64),
                                _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(pa, pb), 0xD8));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qperm + 2 * o + 96),
                                _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(pc, pd), 0xD8));
            o += 64;
            continue;
        } else if (w == 32 && 2 * (o + 32) <= d) {
            const __m256i pa =
                _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qq + 2 * o)), shuf_deint);
            const __m256i pb =
                _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qq + 2 * o + 32)), shuf_deint);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qperm + 2 * o),
                                _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(pa, pb), 0xD8));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qperm + 2 * o + 32),
                                _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(pa, pb), 0xD8));
            o += 32;
            continue;
        } else if (w == 16 && 2 * (o + 16) <= d) {
            const __m128i shuf16 = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
            const __m128i pa = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qq + 2 * o)), shuf16);
            const __m128i pb =
                _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qq + 2 * o + 16)), shuf16);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qperm + 2 * o), _mm_unpacklo_epi64(pa, pb));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qperm + 2 * o + 16), _mm_unpackhi_epi64(pa, pb));
            o += 16;
            continue;
        }
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
        if (w == 16 && 2 * (o + 16) <= d) {
            const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qq + 2 * o));
            const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qq + 2 * o + 16));
            const __m128i ev_a = _mm_srai_epi16(_mm_slli_epi16(a, 8), 8);
            const __m128i ev_b = _mm_srai_epi16(_mm_slli_epi16(b, 8), 8);
            const __m128i od_a = _mm_srai_epi16(a, 8);
            const __m128i od_b = _mm_srai_epi16(b, 8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qperm + 2 * o), _mm_packs_epi16(ev_a, ev_b));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qperm + 2 * o + 16), _mm_packs_epi16(od_a, od_b));
            o += 16;
            continue;
        }
#endif
        for (int i = 0; i < w; ++i) {
            const int e = 2 * (o + i), od = e + 1;
            qperm[2 * o + i] = e < d ? qq[e] : int8_t(0);
            qperm[2 * o + w + i] = od < d ? qq[od] : int8_t(0);
        }
        o += w;
    }
}

// q_rot (d entries) -> qq (optional natural-order copy), qperm (2*stride), qq2 = sum qq^2.
inline void prepare_query(const float* q_rot, int d, const float* lo, float step, int stride, int8_t* qq_nat,
                          int8_t* qperm, int32_t* qq2) {
    const float safe_step = (step > 0.0f) ? step : 1.0f;
    const float k = 2.f / safe_step;
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    if (!qq_nat && d == 2 * stride && (stride == 16 || stride == 32 || (stride % 64 == 0))) {
        const __m512 vk = _mm512_set1_ps(k);
        const __m512 vhalf = _mm512_set1_ps(0.5f);
        const __m512 vmin = _mm512_set1_ps(-112.f);
        const __m512 vmax = _mm512_set1_ps(112.f);
        __m512i vs2 = _mm512_setzero_si512();
        auto q16 = [&](int j) __attribute__((always_inline)) -> __m128i {
            const __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(q_rot + j), _mm512_loadu_ps(lo + j));
            const __m512 fl = _mm512_floor_ps(_mm512_add_ps(_mm512_mul_ps(diff, vk), vhalf));
            const __m512i vi = _mm512_cvttps_epi32(_mm512_min_ps(vmax, _mm512_max_ps(vmin, fl)));
            const __m512i v16 = _mm512_packs_epi32(vi, _mm512_setzero_si512());
            vs2 = _mm512_add_epi32(vs2, _mm512_madd_epi16(v16, v16));
            return _mm512_cvtepi32_epi8(vi);
        };
        if (stride == 16) {
            const __m128i a = q16(0);
            const __m128i b = q16(16);
            const __m128i ev = _mm_load_si128(reinterpret_cast<const __m128i*>(detail::kEvenIdx.data()));
            const __m128i od = _mm_load_si128(reinterpret_cast<const __m128i*>(detail::kOddIdx.data()));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qperm), _mm_permutex2var_epi8(a, ev, b));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qperm + 16), _mm_permutex2var_epi8(a, od, b));
        } else if (stride == 32) {
            const __m256i a = _mm256_set_m128i(q16(16), q16(0));
            const __m256i b = _mm256_set_m128i(q16(48), q16(32));
            const __m256i ev = _mm256_load_si256(reinterpret_cast<const __m256i*>(detail::kEvenIdx.data()));
            const __m256i od = _mm256_load_si256(reinterpret_cast<const __m256i*>(detail::kOddIdx.data()));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qperm), _mm256_permutex2var_epi8(a, ev, b));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qperm + 32), _mm256_permutex2var_epi8(a, od, b));
        } else {
            const __m512i v_even = _mm512_load_si512(detail::kEvenIdx.data());
            const __m512i v_odd = _mm512_load_si512(detail::kOddIdx.data());
            for (int o = 0; o < stride; o += 64) {
                const int j = 2 * o;
                const __m512i a = _mm512_inserti32x4(
                    _mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(q16(j)), q16(j + 16), 1), q16(j + 32),
                                       2),
                    q16(j + 48), 3);
                const __m512i b = _mm512_inserti32x4(
                    _mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(q16(j + 64)), q16(j + 80), 1),
                                       q16(j + 96), 2),
                    q16(j + 112), 3);
                _mm512_storeu_si512(reinterpret_cast<void*>(qperm + j), _mm512_permutex2var_epi8(a, v_even, b));
                _mm512_storeu_si512(reinterpret_cast<void*>(qperm + j + 64), _mm512_permutex2var_epi8(a, v_odd, b));
            }
        }
        *qq2 = _mm512_reduce_add_epi32(vs2);
        return;
    }
#elif defined(__AVX2__) && !defined(__AVX512BW__)
    if (!qq_nat && d == 2 * stride && (stride == 16 || stride % 32 == 0)) {
        const __m256 vk = _mm256_set1_ps(k);
        const __m256 vhalf = _mm256_set1_ps(0.5f);
        const __m256 vmin = _mm256_set1_ps(-112.f);
        const __m256 vmax = _mm256_set1_ps(112.f);
        __m128i vs2 = _mm_setzero_si128();
        auto q8 = [&](int j) __attribute__((always_inline)) -> __m128i {
            const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(q_rot + j), _mm256_loadu_ps(lo + j));
            const __m256 fl = _mm256_floor_ps(_mm256_add_ps(_mm256_mul_ps(diff, vk), vhalf));
            const __m256i vi = _mm256_cvttps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, fl)));
            const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(vi), _mm256_extracti128_si256(vi, 1));
            vs2 = _mm_add_epi32(vs2, _mm_madd_epi16(p16, p16));
            return _mm_packs_epi16(p16, p16);
        };
        if (stride == 16) {
            const __m128i shuf16 = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
            const __m128i a = _mm_shuffle_epi8(_mm_unpacklo_epi64(q8(0), q8(8)), shuf16);
            const __m128i b = _mm_shuffle_epi8(_mm_unpacklo_epi64(q8(16), q8(24)), shuf16);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qperm), _mm_unpacklo_epi64(a, b));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qperm + 16), _mm_unpackhi_epi64(a, b));
        } else {
            const __m256i shuf_deint = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4,
                                                        6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
            for (int o = 0; o < stride; o += 32) {
                const int j = 2 * o;
                const __m128i r0 = q8(j), r1 = q8(j + 8), r2 = q8(j + 16), r3 = q8(j + 24);
                const __m256i v01 = _mm256_set_m128i(_mm_unpacklo_epi64(r2, r3), _mm_unpacklo_epi64(r0, r1));
                const __m256i pa = _mm256_shuffle_epi8(v01, shuf_deint);
                const __m128i r4 = q8(j + 32), r5 = q8(j + 40), r6 = q8(j + 48), r7 = q8(j + 56);
                const __m256i v23 = _mm256_set_m128i(_mm_unpacklo_epi64(r6, r7), _mm_unpacklo_epi64(r4, r5));
                const __m256i pb = _mm256_shuffle_epi8(v23, shuf_deint);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qperm + j),
                                    _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(pa, pb), 0xD8));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(qperm + j + 32),
                                    _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(pa, pb), 0xD8));
            }
        }
        __m128i t = _mm_add_epi32(vs2, _mm_shuffle_epi32(vs2, 0x4E));
        t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
        *qq2 = _mm_cvtsi128_si32(t);
        return;
    }
#endif
    alignas(64) int8_t stack_qq[2048];
    std::vector<int8_t, AlignedAlloc<int8_t, 64>> tmp;
    int8_t* qq = qq_nat;
    if (!qq) {
        if (d <= 2048) {
            qq = stack_qq;
        } else {
            tmp.resize(static_cast<size_t>(d));
            qq = tmp.data();
        }
    }
    int32_t s2 = 0;
    int j = 0;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    {
        const __m512 vk = _mm512_set1_ps(k);
        const __m512 vhalf = _mm512_set1_ps(0.5f);
        const __m512 vmin = _mm512_set1_ps(-112.f);
        const __m512 vmax = _mm512_set1_ps(112.f);
        __m512i vs2 = _mm512_setzero_si512();
        for (; j + 16 <= d; j += 16) {
            const __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(q_rot + j), _mm512_loadu_ps(lo + j));
            const __m512 prod = _mm512_mul_ps(diff, vk);
            const __m512 sh = _mm512_add_ps(prod, vhalf);
            const __m512 fl = _mm512_floor_ps(sh);
            const __m512 cl = _mm512_min_ps(vmax, _mm512_max_ps(vmin, fl));
            const __m512i vi = _mm512_cvttps_epi32(cl);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qq + j), _mm512_cvtepi32_epi8(vi));
            const __m512i v16 = _mm512_packs_epi32(vi, _mm512_setzero_si512());
            vs2 = _mm512_add_epi32(vs2, _mm512_madd_epi16(v16, v16));
        }
        s2 += _mm512_reduce_add_epi32(vs2);
    }
#elif defined(__AVX2__)
    {
        const __m256 vk = _mm256_set1_ps(k);
        const __m256 vhalf = _mm256_set1_ps(0.5f);
        const __m256 vmin = _mm256_set1_ps(-112.f);
        const __m256 vmax = _mm256_set1_ps(112.f);
        __m128i vs2 = _mm_setzero_si128();
        for (; j + 8 <= d; j += 8) {
            const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(q_rot + j), _mm256_loadu_ps(lo + j));
            const __m256 prod = _mm256_mul_ps(diff, vk);
            const __m256 sh = _mm256_add_ps(prod, vhalf);
            const __m256 fl = _mm256_floor_ps(sh);
            const __m256 cl = _mm256_min_ps(vmax, _mm256_max_ps(vmin, fl));
            const __m256i vi = _mm256_cvttps_epi32(cl);
            const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(vi), _mm256_extracti128_si256(vi, 1));
            const __m128i p8 = _mm_packs_epi16(p16, p16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(qq + j), p8);
            vs2 = _mm_add_epi32(vs2, _mm_madd_epi16(p16, p16));
        }
        __m128i t = _mm_add_epi32(vs2, _mm_shuffle_epi32(vs2, 0x4E));
        t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
        s2 += _mm_cvtsi128_si32(t);
    }
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    {
        const __m128 vk = _mm_set1_ps(k);
        const __m128 vhalf = _mm_set1_ps(0.5f);
        const __m128 vmin = _mm_set1_ps(-112.f);
        const __m128 vmax = _mm_set1_ps(112.f);
        __m128i vs2 = _mm_setzero_si128();
        auto q4 = [&](int off) __attribute__((always_inline)) -> __m128i {
            const __m128 diff = _mm_sub_ps(_mm_loadu_ps(q_rot + off), _mm_loadu_ps(lo + off));
            const __m128 sh = _mm_add_ps(_mm_mul_ps(diff, vk), vhalf);
            const __m128 cl = _mm_min_ps(vmax, _mm_max_ps(vmin, sh));
            const __m128i vt = _mm_cvttps_epi32(cl);
            const __m128 ft = _mm_cvtepi32_ps(vt);
            return _mm_add_epi32(vt, _mm_castps_si128(_mm_cmpgt_ps(ft, cl)));
        };
        for (; j + 8 <= d; j += 8) {
            const __m128i p16 = _mm_packs_epi32(q4(j), q4(j + 4));
            const __m128i p8 = _mm_packs_epi16(p16, p16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(qq + j), p8);
            vs2 = _mm_add_epi32(vs2, _mm_madd_epi16(p16, p16));
        }
        s2 += hsum_i32_sse(vs2);
    }
#endif
    for (; j < d; ++j) {
        float v = std::floor((q_rot[j] - lo[j]) * k + 0.5f);
        v = std::min(112.f, std::max(-112.f, v));
        qq[j] = (int8_t)(int)v;
        s2 += (int32_t)qq[j] * qq[j];
    }
    permute_query(qq, d, stride, qperm);
    *qq2 = s2;
}

// Scalar reference, natural order. Exact int32.
inline int32_t S_ref(const uint8_t* rec, const int8_t* qq, int d) {
    int32_t S = 0;
    for (int j = 0; j < d; ++j) {
        const int c = (rec[j >> 1] >> ((j & 1) * 4)) & 15;
        S += c * (c - (int)qq[j]);
    }
    return S;
}

// Both paths convert the exact int32 and multiply in the same order => identical float bits (test K1).
inline float dist_from_S(int32_t S, int32_t qq2, float step) {
    const float h = step * 0.5f;
    return (h * h) * (float)(qq2 + 4 * S);
}
inline float dist_ref(const uint8_t* rec, const int8_t* qq, int d, int32_t qq2, float step) {
    return dist_from_S(S_ref(rec, qq, d), qq2, step);
}

constexpr const char* kernel_isa() {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    return "avx512vnni";
#elif defined(__AVX512BW__)
    return "avx512bw";
#elif defined(__AVX2__)
    return "avx2";
#else
    return "scalar";
#endif
}

namespace detail {

// Core 1-record L2 kernel: S = sum c (c - qq).
inline int32_t S_kernel_impl(const uint8_t* rec, const int8_t* qperm, int stride) {
    AF_ASSUME(stride > 0 && (stride & 15) == 0);
#if defined(__AVX512BW__)
    const __m512i m0F5 = _mm512_set1_epi8(0x0F);
#if !defined(__AVX512VNNI__)
    const __m512i ones5 = _mm512_set1_epi16(1);
#endif
    __m512i acc5 = _mm512_setzero_si512();
    int o = 0;
    for (; o + 64 <= stride; o += 64) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(rec + o));
        const __m512i lo = _mm512_and_si512(v, m0F5);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        const __m512i qe = _mm512_loadu_si512(reinterpret_cast<const void*>(qperm + 2 * o));
        const __m512i qo = _mm512_loadu_si512(reinterpret_cast<const void*>(qperm + 2 * o + 64));
        const __m512i we = _mm512_sub_epi8(lo, qe);
        const __m512i wo = _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
        acc5 = _mm512_dpbusd_epi32(acc5, lo, we);
        acc5 = _mm512_dpbusd_epi32(acc5, hi, wo);
#else
        const __m512i a = _mm512_maddubs_epi16(lo, we);
        const __m512i b = _mm512_maddubs_epi16(hi, wo);
        acc5 = _mm512_add_epi32(acc5, _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5));
#endif
    }
    int32_t S = (o > 0) ? _mm512_reduce_add_epi32(acc5) : 0;
    if (o + 32 <= stride) {
        const __m256i m0F = _mm256_set1_epi8(0x0F);
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rec + o));
        const __m256i lo = _mm256_and_si256(v, m0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        const __m256i qe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 2 * o));
        const __m256i qo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 2 * o + 32));
        const __m256i we = _mm256_sub_epi8(lo, qe);
        const __m256i wo = _mm256_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        __m256i acc2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), lo, we);
        acc2 = _mm256_dpbusd_epi32(acc2, hi, wo);
        S += detail::hsum_i32(acc2);
#else
        const __m256i a = _mm256_maddubs_epi16(lo, we);
        const __m256i b = _mm256_maddubs_epi16(hi, wo);
        S += detail::hsum_i32(_mm256_madd_epi16(_mm256_add_epi16(a, b), _mm256_set1_epi16(1)));
#endif
        o += 32;
    }
    if (o < stride) {
        const __m128i m = _mm_set1_epi8(0x0F);
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rec + o));
        const __m128i lo = _mm_and_si128(v, m), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m);
        const __m128i qe = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 2 * o));
        const __m128i qo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 2 * o + 16));
        const __m128i we = _mm_sub_epi8(lo, qe);
        const __m128i wo = _mm_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        __m128i acc1 = _mm_dpbusd_epi32(_mm_setzero_si128(), lo, we);
        acc1 = _mm_dpbusd_epi32(acc1, hi, wo);
        S += detail::hsum_i32(_mm256_zextsi128_si256(acc1));
#else
        const __m128i a = _mm_maddubs_epi16(lo, we);
        const __m128i b = _mm_maddubs_epi16(hi, wo);
        const __m128i p = _mm_madd_epi16(_mm_add_epi16(a, b), _mm_set1_epi16(1));
        S += detail::hsum_i32(_mm256_zextsi128_si256(p));
#endif
    }
    return S;
#elif defined(__AVX2__)
    const __m256i m0F = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
    auto chunk32_i16 = [&](int off) __attribute__((always_inline)) -> __m256i {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rec + off));
        const __m256i lo = _mm256_and_si256(v, m0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        const __m256i qe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 2 * off));
        const __m256i qo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 2 * off + 32));
        const __m256i a = _mm256_maddubs_epi16(lo, _mm256_sub_epi8(lo, qe));
        const __m256i b = _mm256_maddubs_epi16(hi, _mm256_sub_epi8(hi, qo));
        return _mm256_add_epi16(a, b);
    };
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    int o = 0;
    for (; o + 128 <= stride; o += 128) {
        // Max sum of 4 chunks in int16 = 4 * 7620 = 30480 < 32767 (zero overflow).
        const __m256i s0 = _mm256_add_epi16(chunk32_i16(o), chunk32_i16(o + 32));
        const __m256i s1 = _mm256_add_epi16(chunk32_i16(o + 64), chunk32_i16(o + 96));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_add_epi16(s0, s1), ones));
    }
    for (; o + 64 <= stride; o += 64) {
        const __m256i s16 = _mm256_add_epi16(chunk32_i16(o), chunk32_i16(o + 32));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(s16, ones));
    }
    if (o + 32 <= stride) {
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(chunk32_i16(o), ones));
        o += 32;
    }
    if (o < stride) { // 16-byte tail chunk
        const __m128i m = _mm_set1_epi8(0x0F);
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rec + o));
        const __m128i lo = _mm_and_si128(v, m), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m);
        const __m128i qe = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 2 * o));
        const __m128i qo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 2 * o + 16));
        const __m128i we = _mm_sub_epi8(lo, qe);
        const __m128i wo = _mm_sub_epi8(hi, qo);
        const __m128i a = _mm_maddubs_epi16(lo, we);
        const __m128i b = _mm_maddubs_epi16(hi, wo);
        const __m128i p = _mm_madd_epi16(_mm_add_epi16(a, b), _mm_set1_epi16(1));
        acc0 = _mm256_add_epi32(acc0, _mm256_zextsi128_si256(p));
    }
    return detail::hsum_i32(_mm256_add_epi32(acc0, acc1));
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    const __m128i m0F = _mm_set1_epi8(0x0F);
    const __m128i zero = _mm_setzero_si128();
    __m128i acc = _mm_setzero_si128();
    auto eval16 = [&](const uint8_t* rp, const int8_t* qep, const int8_t* qop) __attribute__((always_inline)) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp));
        const __m128i lo = _mm_and_si128(v, m0F);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), m0F);
        const __m128i qe = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qep));
        const __m128i qo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qop));
        const __m128i lo0 = _mm_unpacklo_epi8(lo, zero);
        const __m128i lo1 = _mm_unpackhi_epi8(lo, zero);
        const __m128i hi0 = _mm_unpacklo_epi8(hi, zero);
        const __m128i hi1 = _mm_unpackhi_epi8(hi, zero);
        const __m128i qe0 = _mm_srai_epi16(_mm_unpacklo_epi8(qe, qe), 8);
        const __m128i qe1 = _mm_srai_epi16(_mm_unpackhi_epi8(qe, qe), 8);
        const __m128i qo0 = _mm_srai_epi16(_mm_unpacklo_epi8(qo, qo), 8);
        const __m128i qo1 = _mm_srai_epi16(_mm_unpackhi_epi8(qo, qo), 8);
        acc = _mm_add_epi32(acc, _mm_madd_epi16(lo0, _mm_sub_epi16(lo0, qe0)));
        acc = _mm_add_epi32(acc, _mm_madd_epi16(lo1, _mm_sub_epi16(lo1, qe1)));
        acc = _mm_add_epi32(acc, _mm_madd_epi16(hi0, _mm_sub_epi16(hi0, qo0)));
        acc = _mm_add_epi32(acc, _mm_madd_epi16(hi1, _mm_sub_epi16(hi1, qo1)));
    };
    int o = 0;
    for (; o + 32 <= stride; o += 32) {
        eval16(rec + o, qperm + 2 * o, qperm + 2 * o + 32);
        eval16(rec + o + 16, qperm + 2 * o + 16, qperm + 2 * o + 48);
    }
    if (o < stride) {
        eval16(rec + o, qperm + 2 * o, qperm + 2 * o + 16);
    }
    return hsum_i32_sse(acc);
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    const uint8x16_t m0F = vdupq_n_u8(0x0F);
    int32x4_t acc = vdupq_n_s32(0);
    auto eval16 = [&](const uint8_t* rp, const int8_t* qep, const int8_t* qop) __attribute__((always_inline)) {
        const uint8x16_t v = vld1q_u8(rp);
        const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(v, m0F));
        const int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(v, 4));
        const int8x16_t qe = vld1q_s8(qep);
        const int8x16_t qo = vld1q_s8(qop);
#if defined(__ARM_FEATURE_DOTPROD)
        acc = vdotq_s32(acc, lo, vsubq_s8(lo, qe));
        acc = vdotq_s32(acc, hi, vsubq_s8(hi, qo));
#else
        const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo));
        const int16x8_t lo1 = vmovl_s8(vget_high_s8(lo));
        const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi));
        const int16x8_t hi1 = vmovl_s8(vget_high_s8(hi));
        const int16x8_t dlo0 = vsubl_s8(vget_low_s8(lo), vget_low_s8(qe));
        const int16x8_t dlo1 = vsubl_s8(vget_high_s8(lo), vget_high_s8(qe));
        const int16x8_t dhi0 = vsubl_s8(vget_low_s8(hi), vget_low_s8(qo));
        const int16x8_t dhi1 = vsubl_s8(vget_high_s8(hi), vget_high_s8(qo));
        acc = vmlal_s16(acc, vget_low_s16(lo0), vget_low_s16(dlo0));
        acc = vmlal_s16(acc, vget_high_s16(lo0), vget_high_s16(dlo0));
        acc = vmlal_s16(acc, vget_low_s16(lo1), vget_low_s16(dlo1));
        acc = vmlal_s16(acc, vget_high_s16(lo1), vget_high_s16(dlo1));
        acc = vmlal_s16(acc, vget_low_s16(hi0), vget_low_s16(dhi0));
        acc = vmlal_s16(acc, vget_high_s16(hi0), vget_high_s16(dhi0));
        acc = vmlal_s16(acc, vget_low_s16(hi1), vget_low_s16(dhi1));
        acc = vmlal_s16(acc, vget_high_s16(hi1), vget_high_s16(dhi1));
#endif
    };
    int o = 0;
    for (; o + 32 <= stride; o += 32) {
        eval16(rec + o, qperm + 2 * o, qperm + 2 * o + 32);
        eval16(rec + o + 16, qperm + 2 * o + 16, qperm + 2 * o + 48);
    }
    if (o < stride) {
        eval16(rec + o, qperm + 2 * o, qperm + 2 * o + 16);
    }
    return vaddvq_s32(acc);
#elif defined(__wasm_simd128__) && !defined(ARCFLARE_DISABLE_SIMD)
    const v128_t m0F = wasm_u8x16_splat(0x0F);
    v128_t acc = wasm_i32x4_splat(0);
    auto eval16 = [&](const uint8_t* rp, const int8_t* qep, const int8_t* qop) __attribute__((always_inline)) {
        const v128_t v = wasm_v128_load(rp);
        const v128_t lo = wasm_v128_and(v, m0F);
        const v128_t hi = wasm_u8x16_shr(v, 4);
        const v128_t qe = wasm_v128_load(qep);
        const v128_t qo = wasm_v128_load(qop);
        const v128_t lo0 = wasm_u16x8_extend_low_u8x16(lo);
        const v128_t lo1 = wasm_u16x8_extend_high_u8x16(lo);
        const v128_t hi0 = wasm_u16x8_extend_low_u8x16(hi);
        const v128_t hi1 = wasm_u16x8_extend_high_u8x16(hi);
        acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(lo0, wasm_i16x8_sub(lo0, wasm_i16x8_extend_low_i8x16(qe))));
        acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(lo1, wasm_i16x8_sub(lo1, wasm_i16x8_extend_high_i8x16(qe))));
        acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(hi0, wasm_i16x8_sub(hi0, wasm_i16x8_extend_low_i8x16(qo))));
        acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(hi1, wasm_i16x8_sub(hi1, wasm_i16x8_extend_high_i8x16(qo))));
    };
    int o = 0;
    for (; o + 32 <= stride; o += 32) {
        eval16(rec + o, qperm + 2 * o, qperm + 2 * o + 32);
        eval16(rec + o + 16, qperm + 2 * o + 16, qperm + 2 * o + 48);
    }
    if (o < stride) {
        eval16(rec + o, qperm + 2 * o, qperm + 2 * o + 16);
    }
    return hsum_i32x4(acc);
#else
    int32_t S = 0;
    for (int o = 0; o < stride;) {
        const int w = (stride - o >= 32) ? 32 : 16;
        for (int i = 0; i < w; ++i) {
            const int c0 = rec[o + i] & 15, c1 = rec[o + i] >> 4;
            S += c0 * (c0 - (int)qperm[2 * o + i]) + c1 * (c1 - (int)qperm[2 * o + w + i]);
        }
        o += w;
    }
    return S;
#endif
}

} // namespace detail

// S = sum c (c - qq) for one record. stride = 16B multiple, qperm from permute_query (2*stride bytes).
inline __attribute__((always_inline)) int32_t S_kernel(const uint8_t* rec, const int8_t* qperm, int stride) {
    return detail::S_kernel_impl(rec, qperm, stride);
}

namespace detail {

// 4-way interleaved L2 kernel: S = sum c (c - qq).
inline __attribute__((always_inline)) void S4x_kernel_impl(
    const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1, const uint8_t* __restrict__ r2,
    const uint8_t* __restrict__ r3, const int8_t* __restrict__ qperm, int stride, int32_t out[4]) {
    AF_ASSUME(stride > 0 && (stride & 15) == 0);
#if defined(__AVX512BW__)
    const __m512i m0F5 = _mm512_set1_epi8(0x0F);
#if !defined(__AVX512VNNI__)
    const __m512i ones5 = _mm512_set1_epi16(1);
#endif
    if (stride == 16) {
        const __m512i qe = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm)));
        const __m512i qo = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 16)));
        __m512i v = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r0)));
        v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1)), 1);
        v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(r2)), 2);
        v = _mm512_inserti32x4(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(r3)), 3);
        const __m512i lo = _mm512_and_si512(v, m0F5);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        const __m512i we = _mm512_sub_epi8(lo, qe);
        const __m512i wo = _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
        __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, we);
        p = _mm512_dpbusd_epi32(p, hi, wo);
#else
        const __m512i a = _mm512_maddubs_epi16(lo, we);
        const __m512i b = _mm512_maddubs_epi16(hi, wo);
        const __m512i p = _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5);
#endif
        detail::hsum_128lanes_avx512(p, out);
        return;
    }
    auto eval64 = [&](const uint8_t* rp, __m512i qe, __m512i qo, __m512i acc)
                      __attribute__((always_inline)) -> __m512i {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(rp));
        const __m512i lo = _mm512_and_si512(v, m0F5);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        const __m512i we = _mm512_sub_epi8(lo, qe);
        const __m512i wo = _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
        acc = _mm512_dpbusd_epi32(acc, lo, we);
        return _mm512_dpbusd_epi32(acc, hi, wo);
#else
        const __m512i a = _mm512_maddubs_epi16(lo, we);
        const __m512i b = _mm512_maddubs_epi16(hi, wo);
        return _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5));
#endif
    };
    auto fold256 = [](__m512i a) __attribute__((always_inline)) -> __m256i {
        return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
    };
    if (stride == 32) {
        const __m512i qe = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm)));
        const __m512i qo = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 32)));
        __m512i v01 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0)));
        v01 = _mm512_inserti64x4(v01, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1)), 1);
        __m512i v23 = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2)));
        v23 = _mm512_inserti64x4(v23, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3)), 1);
        auto eval_pair32 = [&](__m512i v) __attribute__((always_inline)) -> __m512i {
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
        };
        const __m512i p01 = eval_pair32(v01);
        const __m512i p23 = eval_pair32(v23);
        detail::hsum4_i32_256(_mm512_castsi512_si256(p01), _mm512_extracti64x4_epi64(p01, 1),
                              _mm512_castsi512_si256(p23), _mm512_extracti64x4_epi64(p23, 1), out);
        return;
    }
    if (stride == 64) {
        const __m512i qe = _mm512_loadu_si512(reinterpret_cast<const void*>(qperm));
        const __m512i qo = _mm512_loadu_si512(reinterpret_cast<const void*>(qperm + 64));
        const __m512i z = _mm512_setzero_si512();
        const __m512i a0 = eval64(r0, qe, qo, z);
        const __m512i a1 = eval64(r1, qe, qo, z);
        const __m512i a2 = eval64(r2, qe, qo, z);
        const __m512i a3 = eval64(r3, qe, qo, z);
        detail::hsum4_i32_256(fold256(a0), fold256(a1), fold256(a2), fold256(a3), out);
        return;
    }
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    int o = 0;
    for (; o + 64 <= stride; o += 64) {
        const __m512i qe = _mm512_loadu_si512(reinterpret_cast<const void*>(qperm + 2 * o));
        const __m512i qo = _mm512_loadu_si512(reinterpret_cast<const void*>(qperm + 2 * o + 64));
        a0 = eval64(r0 + o, qe, qo, a0);
        a1 = eval64(r1 + o, qe, qo, a1);
        a2 = eval64(r2 + o, qe, qo, a2);
        a3 = eval64(r3 + o, qe, qo, a3);
    }
    __m256i t0 = _mm256_setzero_si256(), t1 = _mm256_setzero_si256();
    __m256i t2 = _mm256_setzero_si256(), t3 = _mm256_setzero_si256();
    if (o + 32 <= stride) {
        const __m256i m0F = _mm256_set1_epi8(0x0F);
#if !(defined(__AVX512VNNI__) && defined(__AVX512VL__))
        const __m256i ones = _mm256_set1_epi16(1);
#endif
        const __m256i qe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 2 * o));
        const __m256i qo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 2 * o + 32));
        auto eval32t = [&](const uint8_t* rp) __attribute__((always_inline)) -> __m256i {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp));
            const __m256i lo = _mm256_and_si256(v, m0F);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
            const __m256i we = _mm256_sub_epi8(lo, qe);
            const __m256i wo = _mm256_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), lo, we);
            return _mm256_dpbusd_epi32(p, hi, wo);
#else
            const __m256i a = _mm256_maddubs_epi16(lo, we);
            const __m256i b = _mm256_maddubs_epi16(hi, wo);
            return _mm256_madd_epi16(_mm256_add_epi16(a, b), ones);
#endif
        };
        t0 = eval32t(r0 + o);
        t1 = eval32t(r1 + o);
        t2 = eval32t(r2 + o);
        t3 = eval32t(r3 + o);
        o += 32;
    }
    if (o < stride) {
        const __m128i m = _mm_set1_epi8(0x0F);
#if !(defined(__AVX512VNNI__) && defined(__AVX512VL__))
        const __m128i o16 = _mm_set1_epi16(1);
#endif
        const __m128i qe = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 2 * o));
        const __m128i qo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 2 * o + 16));
        auto eval16t = [&](const uint8_t* rp) __attribute__((always_inline)) -> __m256i {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp));
            const __m128i lo = _mm_and_si128(v, m), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m);
            const __m128i we = _mm_sub_epi8(lo, qe);
            const __m128i wo = _mm_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            const __m128i p = _mm_dpbusd_epi32(_mm_setzero_si128(), lo, we);
            return _mm256_zextsi128_si256(_mm_dpbusd_epi32(p, hi, wo));
#else
            const __m128i a = _mm_maddubs_epi16(lo, we);
            const __m128i b = _mm_maddubs_epi16(hi, wo);
            return _mm256_zextsi128_si256(_mm_madd_epi16(_mm_add_epi16(a, b), o16));
#endif
        };
        t0 = _mm256_add_epi32(t0, eval16t(r0 + o));
        t1 = _mm256_add_epi32(t1, eval16t(r1 + o));
        t2 = _mm256_add_epi32(t2, eval16t(r2 + o));
        t3 = _mm256_add_epi32(t3, eval16t(r3 + o));
    }
    detail::hsum4_i32_256(_mm256_add_epi32(fold256(a0), t0), _mm256_add_epi32(fold256(a1), t1),
                          _mm256_add_epi32(fold256(a2), t2), _mm256_add_epi32(fold256(a3), t3), out);
#elif defined(__AVX2__)
    const __m256i m0F = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
    auto eval32_vec_i16 = [&](__m256i v, __m256i qe, __m256i qo) __attribute__((always_inline)) -> __m256i {
        const __m256i lo = _mm256_and_si256(v, m0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        const __m256i a = _mm256_maddubs_epi16(lo, _mm256_sub_epi8(lo, qe));
        const __m256i b = _mm256_maddubs_epi16(hi, _mm256_sub_epi8(hi, qo));
        return _mm256_add_epi16(a, b);
    };
    auto eval32_i16 = [&](const uint8_t* rp, __m256i qe, __m256i qo) __attribute__((always_inline)) -> __m256i {
        return eval32_vec_i16(_mm256_loadu_si256((const __m256i*)rp), qe, qo);
    };
    auto eval32 = [&](const uint8_t* rp, __m256i qe, __m256i qo) __attribute__((always_inline)) -> __m256i {
        return _mm256_madd_epi16(eval32_i16(rp, qe, qo), ones);
    };
    if (stride == 16) {
        const __m256i qe = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)qperm));
        const __m256i qo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(qperm + 16)));
        const __m256i v01 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)r0)),
                                                    _mm_loadu_si128((const __m128i*)r1), 1);
        const __m256i v23 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)r2)),
                                                    _mm_loadu_si128((const __m128i*)r3), 1);
        const __m256i p01 = _mm256_madd_epi16(eval32_vec_i16(v01, qe, qo), ones);
        const __m256i p23 = _mm256_madd_epi16(eval32_vec_i16(v23, qe, qo), ones);
        // Parallel 4-way 128-bit horizontal sum: [sum(p0), sum(p1), sum(p2), sum(p3)]
        const __m256i u01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p01, p23), _mm256_unpackhi_epi32(p01, p23));
        const __m256i u23 = _mm256_add_epi32(u01, _mm256_shuffle_epi32(u01, _MM_SHUFFLE(1, 0, 3, 2)));
        const __m128i res = _mm_unpacklo_epi32(_mm256_castsi256_si128(u23), _mm256_extracti128_si256(u23, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out), res);
        return;
    }
    if (stride == 32) {
        const __m256i qe = _mm256_loadu_si256((const __m256i*)qperm);
        const __m256i qo = _mm256_loadu_si256((const __m256i*)(qperm + 32));
        const __m256i b0 = eval32(r0, qe, qo), b1 = eval32(r1, qe, qo);
        const __m256i b2 = eval32(r2, qe, qo), b3 = eval32(r3, qe, qo);
        detail::hsum4_i32_256(b0, b1, b2, b3, out);
        return;
    }
    if (stride == 64) {
        const __m256i qe0 = _mm256_loadu_si256((const __m256i*)qperm);
        const __m256i qo0 = _mm256_loadu_si256((const __m256i*)(qperm + 32));
        const __m256i s0a = eval32_i16(r0, qe0, qo0), s1a = eval32_i16(r1, qe0, qo0);
        const __m256i s2a = eval32_i16(r2, qe0, qo0), s3a = eval32_i16(r3, qe0, qo0);
        const __m256i qe1 = _mm256_loadu_si256((const __m256i*)(qperm + 64));
        const __m256i qo1 = _mm256_loadu_si256((const __m256i*)(qperm + 96));
        const __m256i a0 = _mm256_madd_epi16(_mm256_add_epi16(s0a, eval32_i16(r0 + 32, qe1, qo1)), ones);
        const __m256i a1 = _mm256_madd_epi16(_mm256_add_epi16(s1a, eval32_i16(r1 + 32, qe1, qo1)), ones);
        const __m256i a2 = _mm256_madd_epi16(_mm256_add_epi16(s2a, eval32_i16(r2 + 32, qe1, qo1)), ones);
        const __m256i a3 = _mm256_madd_epi16(_mm256_add_epi16(s3a, eval32_i16(r3 + 32, qe1, qo1)), ones);
        detail::hsum4_i32_256(a0, a1, a2, a3, out);
        return;
    }
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    int o = 0;
    for (; o + 128 <= stride; o += 128) {
        const __m256i qe0 = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o));
        const __m256i qo0 = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 32));
        __m256i s0 = eval32_i16(r0 + o, qe0, qo0), s1 = eval32_i16(r1 + o, qe0, qo0);
        __m256i s2 = eval32_i16(r2 + o, qe0, qo0), s3 = eval32_i16(r3 + o, qe0, qo0);
        const __m256i qe1 = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 64));
        const __m256i qo1 = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 96));
        s0 = _mm256_add_epi16(s0, eval32_i16(r0 + o + 32, qe1, qo1));
        s1 = _mm256_add_epi16(s1, eval32_i16(r1 + o + 32, qe1, qo1));
        s2 = _mm256_add_epi16(s2, eval32_i16(r2 + o + 32, qe1, qo1));
        s3 = _mm256_add_epi16(s3, eval32_i16(r3 + o + 32, qe1, qo1));
        const __m256i qe2 = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 128));
        const __m256i qo2 = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 160));
        s0 = _mm256_add_epi16(s0, eval32_i16(r0 + o + 64, qe2, qo2));
        s1 = _mm256_add_epi16(s1, eval32_i16(r1 + o + 64, qe2, qo2));
        s2 = _mm256_add_epi16(s2, eval32_i16(r2 + o + 64, qe2, qo2));
        s3 = _mm256_add_epi16(s3, eval32_i16(r3 + o + 64, qe2, qo2));
        const __m256i qe3 = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 192));
        const __m256i qo3 = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 224));
        s0 = _mm256_add_epi16(s0, eval32_i16(r0 + o + 96, qe3, qo3));
        s1 = _mm256_add_epi16(s1, eval32_i16(r1 + o + 96, qe3, qo3));
        s2 = _mm256_add_epi16(s2, eval32_i16(r2 + o + 96, qe3, qo3));
        s3 = _mm256_add_epi16(s3, eval32_i16(r3 + o + 96, qe3, qo3));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(s0, ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(s1, ones));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(s2, ones));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(s3, ones));
    }
    for (; o + 64 <= stride; o += 64) {
        const __m256i qe0 = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o));
        const __m256i qo0 = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 32));
        const __m256i s0a = eval32_i16(r0 + o, qe0, qo0), s1a = eval32_i16(r1 + o, qe0, qo0);
        const __m256i s2a = eval32_i16(r2 + o, qe0, qo0), s3a = eval32_i16(r3 + o, qe0, qo0);
        const __m256i qe1 = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 64));
        const __m256i qo1 = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 96));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_add_epi16(s0a, eval32_i16(r0 + o + 32, qe1, qo1)), ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_add_epi16(s1a, eval32_i16(r1 + o + 32, qe1, qo1)), ones));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_add_epi16(s2a, eval32_i16(r2 + o + 32, qe1, qo1)), ones));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_add_epi16(s3a, eval32_i16(r3 + o + 32, qe1, qo1)), ones));
    }
    if (o + 32 <= stride) {
        const __m256i qe = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o));
        const __m256i qo = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 32));
        a0 = _mm256_add_epi32(a0, eval32(r0 + o, qe, qo));
        a1 = _mm256_add_epi32(a1, eval32(r1 + o, qe, qo));
        a2 = _mm256_add_epi32(a2, eval32(r2 + o, qe, qo));
        a3 = _mm256_add_epi32(a3, eval32(r3 + o, qe, qo));
        o += 32;
    }
    if (o < stride) { // 16-byte tail chunk
        const __m128i m = _mm_set1_epi8(0x0F), o16 = _mm_set1_epi16(1);
        const __m128i qe = _mm_loadu_si128((const __m128i*)(qperm + 2 * o));
        const __m128i qo = _mm_loadu_si128((const __m128i*)(qperm + 2 * o + 16));
        auto eval16 = [&](const uint8_t* rp) __attribute__((always_inline)) -> __m256i {
            const __m128i v = _mm_loadu_si128((const __m128i*)rp);
            const __m128i lo = _mm_and_si128(v, m), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m);
            const __m128i we = _mm_sub_epi8(lo, qe);
            const __m128i wo = _mm_sub_epi8(hi, qo);
            const __m128i a = _mm_maddubs_epi16(lo, we);
            const __m128i b = _mm_maddubs_epi16(hi, wo);
            return _mm256_zextsi128_si256(_mm_madd_epi16(_mm_add_epi16(a, b), o16));
        };
        a0 = _mm256_add_epi32(a0, eval16(r0 + o));
        a1 = _mm256_add_epi32(a1, eval16(r1 + o));
        a2 = _mm256_add_epi32(a2, eval16(r2 + o));
        a3 = _mm256_add_epi32(a3, eval16(r3 + o));
    }
    detail::hsum4_i32_256(a0, a1, a2, a3, out);
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    const __m128i m0F = _mm_set1_epi8(0x0F);
    const __m128i zero = _mm_setzero_si128();
    __m128i a0 = _mm_setzero_si128(), a1 = _mm_setzero_si128();
    __m128i a2 = _mm_setzero_si128(), a3 = _mm_setzero_si128();
    auto eval16_4x = [&](int off, const int8_t* qep, const int8_t* qop) __attribute__((always_inline)) {
        const __m128i qe = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qep));
        const __m128i qo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qop));
        const __m128i qe0 = _mm_srai_epi16(_mm_unpacklo_epi8(qe, qe), 8);
        const __m128i qe1 = _mm_srai_epi16(_mm_unpackhi_epi8(qe, qe), 8);
        const __m128i qo0 = _mm_srai_epi16(_mm_unpacklo_epi8(qo, qo), 8);
        const __m128i qo1 = _mm_srai_epi16(_mm_unpackhi_epi8(qo, qo), 8);
        auto eval16 = [&](const uint8_t* rp, __m128i acc) __attribute__((always_inline)) -> __m128i {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp));
            const __m128i lo = _mm_and_si128(v, m0F);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), m0F);
            const __m128i lo0 = _mm_unpacklo_epi8(lo, zero);
            const __m128i lo1 = _mm_unpackhi_epi8(lo, zero);
            const __m128i hi0 = _mm_unpacklo_epi8(hi, zero);
            const __m128i hi1 = _mm_unpackhi_epi8(hi, zero);
            acc = _mm_add_epi32(acc, _mm_madd_epi16(lo0, _mm_sub_epi16(lo0, qe0)));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(lo1, _mm_sub_epi16(lo1, qe1)));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(hi0, _mm_sub_epi16(hi0, qo0)));
            return _mm_add_epi32(acc, _mm_madd_epi16(hi1, _mm_sub_epi16(hi1, qo1)));
        };
        a0 = eval16(r0 + off, a0);
        a1 = eval16(r1 + off, a1);
        a2 = eval16(r2 + off, a2);
        a3 = eval16(r3 + off, a3);
    };
    int o = 0;
    for (; o + 32 <= stride; o += 32) {
        eval16_4x(o, qperm + 2 * o, qperm + 2 * o + 32);
        eval16_4x(o + 16, qperm + 2 * o + 16, qperm + 2 * o + 48);
    }
    if (o < stride) {
        eval16_4x(o, qperm + 2 * o, qperm + 2 * o + 16);
    }
    out[0] = hsum_i32_sse(a0);
    out[1] = hsum_i32_sse(a1);
    out[2] = hsum_i32_sse(a2);
    out[3] = hsum_i32_sse(a3);
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    const uint8x16_t m0F = vdupq_n_u8(0x0F);
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
    int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    auto eval16_4x = [&](int off, const int8_t* qep, const int8_t* qop) __attribute__((always_inline)) {
        const int8x16_t qe = vld1q_s8(qep);
        const int8x16_t qo = vld1q_s8(qop);
#if defined(__ARM_FEATURE_DOTPROD)
        auto eval16 = [&](const uint8_t* rp, int32x4_t acc) __attribute__((always_inline)) -> int32x4_t {
            const uint8x16_t v = vld1q_u8(rp);
            const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(v, m0F));
            const int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(v, 4));
            acc = vdotq_s32(acc, lo, vsubq_s8(lo, qe));
            return vdotq_s32(acc, hi, vsubq_s8(hi, qo));
        };
#else
        auto eval16 = [&](const uint8_t* rp, int32x4_t acc) __attribute__((always_inline)) -> int32x4_t {
            const uint8x16_t v = vld1q_u8(rp);
            const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(v, m0F));
            const int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(v, 4));
            const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo));
            const int16x8_t lo1 = vmovl_s8(vget_high_s8(lo));
            const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi));
            const int16x8_t hi1 = vmovl_s8(vget_high_s8(hi));
            const int16x8_t dlo0 = vsubl_s8(vget_low_s8(lo), vget_low_s8(qe));
            const int16x8_t dlo1 = vsubl_s8(vget_high_s8(lo), vget_high_s8(qe));
            const int16x8_t dhi0 = vsubl_s8(vget_low_s8(hi), vget_low_s8(qo));
            const int16x8_t dhi1 = vsubl_s8(vget_high_s8(hi), vget_high_s8(qo));
            acc = vmlal_s16(acc, vget_low_s16(lo0), vget_low_s16(dlo0));
            acc = vmlal_s16(acc, vget_high_s16(lo0), vget_high_s16(dlo0));
            acc = vmlal_s16(acc, vget_low_s16(lo1), vget_low_s16(dlo1));
            acc = vmlal_s16(acc, vget_high_s16(lo1), vget_high_s16(dlo1));
            acc = vmlal_s16(acc, vget_low_s16(hi0), vget_low_s16(dhi0));
            acc = vmlal_s16(acc, vget_high_s16(hi0), vget_high_s16(dhi0));
            acc = vmlal_s16(acc, vget_low_s16(hi1), vget_low_s16(dhi1));
            return vmlal_s16(acc, vget_high_s16(hi1), vget_high_s16(dhi1));
        };
#endif
        a0 = eval16(r0 + off, a0);
        a1 = eval16(r1 + off, a1);
        a2 = eval16(r2 + off, a2);
        a3 = eval16(r3 + off, a3);
    };
    int o = 0;
    for (; o + 32 <= stride; o += 32) {
        eval16_4x(o, qperm + 2 * o, qperm + 2 * o + 32);
        eval16_4x(o + 16, qperm + 2 * o + 16, qperm + 2 * o + 48);
    }
    if (o < stride) {
        eval16_4x(o, qperm + 2 * o, qperm + 2 * o + 16);
    }
    out[0] = vaddvq_s32(a0);
    out[1] = vaddvq_s32(a1);
    out[2] = vaddvq_s32(a2);
    out[3] = vaddvq_s32(a3);
#elif defined(__wasm_simd128__) && !defined(ARCFLARE_DISABLE_SIMD)
    const v128_t m0F = wasm_u8x16_splat(0x0F);
    v128_t a0 = wasm_i32x4_splat(0), a1 = wasm_i32x4_splat(0);
    v128_t a2 = wasm_i32x4_splat(0), a3 = wasm_i32x4_splat(0);
    auto eval16_4x = [&](int off, const int8_t* qep, const int8_t* qop) __attribute__((always_inline)) {
        const v128_t qe = wasm_v128_load(qep);
        const v128_t qo = wasm_v128_load(qop);
        const v128_t qe0 = wasm_i16x8_extend_low_i8x16(qe);
        const v128_t qe1 = wasm_i16x8_extend_high_i8x16(qe);
        const v128_t qo0 = wasm_i16x8_extend_low_i8x16(qo);
        const v128_t qo1 = wasm_i16x8_extend_high_i8x16(qo);
        auto eval16 = [&](const uint8_t* rp, v128_t acc) __attribute__((always_inline)) -> v128_t {
            const v128_t v = wasm_v128_load(rp);
            const v128_t lo = wasm_v128_and(v, m0F);
            const v128_t hi = wasm_u8x16_shr(v, 4);
            const v128_t lo0 = wasm_u16x8_extend_low_u8x16(lo);
            const v128_t lo1 = wasm_u16x8_extend_high_u8x16(lo);
            const v128_t hi0 = wasm_u16x8_extend_low_u8x16(hi);
            const v128_t hi1 = wasm_u16x8_extend_high_u8x16(hi);
            acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(lo0, wasm_i16x8_sub(lo0, qe0)));
            acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(lo1, wasm_i16x8_sub(lo1, qe1)));
            acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(hi0, wasm_i16x8_sub(hi0, qo0)));
            return wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(hi1, wasm_i16x8_sub(hi1, qo1)));
        };
        a0 = eval16(r0 + off, a0);
        a1 = eval16(r1 + off, a1);
        a2 = eval16(r2 + off, a2);
        a3 = eval16(r3 + off, a3);
    };
    int o = 0;
    for (; o + 32 <= stride; o += 32) {
        eval16_4x(o, qperm + 2 * o, qperm + 2 * o + 32);
        eval16_4x(o + 16, qperm + 2 * o + 16, qperm + 2 * o + 48);
    }
    if (o < stride) {
        eval16_4x(o, qperm + 2 * o, qperm + 2 * o + 16);
    }
    out[0] = hsum_i32x4(a0);
    out[1] = hsum_i32x4(a1);
    out[2] = hsum_i32x4(a2);
    out[3] = hsum_i32x4(a3);
#else
    out[0] = S_kernel_impl(r0, qperm, stride);
    out[1] = S_kernel_impl(r1, qperm, stride);
    out[2] = S_kernel_impl(r2, qperm, stride);
    out[3] = S_kernel_impl(r3, qperm, stride);
#endif
}

} // namespace detail

// 4-way interleaved S = sum c (c - qq): loads qperm once per chunk across 4 records
// (amortizes query bandwidth and hides maddubs+madd latency). Specializes stride==16, 32, 64.
inline void S4x_kernel(const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1, const uint8_t* __restrict__ r2,
                       const uint8_t* __restrict__ r3, const int8_t* __restrict__ qperm, int stride, int32_t out[4]) {
    detail::S4x_kernel_impl(r0, r1, r2, r3, qperm, stride, out);
}

// 4-way contiguous block kernel for co-located neighbor tables (blk + [0..3]*STRIDE contiguous).
// On AVX-512BW, STRIDE==16 loads 4 records in 1 ZMM (64B) and STRIDE==32 in 2 ZMMs (128B),
// eliminating separate lane loads and inserti32x4/inserti64x4 shuffles.
template <int STRIDE>
inline void S4x_contig_kernel(const uint8_t* __restrict__ blk, const int8_t* __restrict__ qperm, int32_t out[4]) {
#if defined(__AVX512BW__)
    if constexpr (STRIDE == 16) {
        const __m512i m0F5 = _mm512_set1_epi8(0x0F);
        const __m512i qe = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm)));
        const __m512i qo = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 16)));
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(blk));
        const __m512i lo = _mm512_and_si512(v, m0F5);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        const __m512i we = _mm512_sub_epi8(lo, qe);
        const __m512i wo = _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
        __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, we);
        p = _mm512_dpbusd_epi32(p, hi, wo);
#else
        const __m512i ones5 = _mm512_set1_epi16(1);
        const __m512i a = _mm512_maddubs_epi16(lo, we);
        const __m512i b = _mm512_maddubs_epi16(hi, wo);
        const __m512i p = _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5);
#endif
        detail::hsum_128lanes_avx512(p, out);
        return;
    } else if constexpr (STRIDE == 32) {
        const __m512i m0F5 = _mm512_set1_epi8(0x0F);
        const __m512i qe = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm)));
        const __m512i qo = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 32)));
        const __m512i v01 = _mm512_loadu_si512(reinterpret_cast<const void*>(blk));
        const __m512i v23 = _mm512_loadu_si512(reinterpret_cast<const void*>(blk + 64));
        auto eval_pair32 = [&](__m512i v) __attribute__((always_inline)) -> __m512i {
            const __m512i lo = _mm512_and_si512(v, m0F5);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
            const __m512i we = _mm512_sub_epi8(lo, qe);
            const __m512i wo = _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
            __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, we);
            return _mm512_dpbusd_epi32(p, hi, wo);
#else
            const __m512i ones5 = _mm512_set1_epi16(1);
            const __m512i a = _mm512_maddubs_epi16(lo, we);
            const __m512i b = _mm512_maddubs_epi16(hi, wo);
            return _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5);
#endif
        };
        const __m512i p01 = eval_pair32(v01);
        const __m512i p23 = eval_pair32(v23);
        detail::hsum4_i32_256(_mm512_castsi512_si256(p01), _mm512_extracti64x4_epi64(p01, 1),
                              _mm512_castsi512_si256(p23), _mm512_extracti64x4_epi64(p23, 1), out);
        return;
    }
#elif defined(__AVX2__)
    if constexpr (STRIDE == 16) {
        const __m256i m0F = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
        const __m256i qe = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm)));
        const __m256i qo = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 16)));
        const __m256i v01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk));
        const __m256i v23 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 32));
        auto eval_pair = [&](__m256i v) __attribute__((always_inline)) -> __m256i {
            const __m256i lo = _mm256_and_si256(v, m0F);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
            const __m256i we = _mm256_sub_epi8(lo, qe);
            const __m256i wo = _mm256_sub_epi8(hi, qo);
            const __m256i a = _mm256_maddubs_epi16(lo, we);
            const __m256i b = _mm256_maddubs_epi16(hi, wo);
            return _mm256_madd_epi16(_mm256_add_epi16(a, b), ones);
        };
        const __m256i p01 = eval_pair(v01);
        const __m256i p23 = eval_pair(v23);
        const __m256i u01 = _mm256_add_epi32(_mm256_unpacklo_epi32(p01, p23), _mm256_unpackhi_epi32(p01, p23));
        const __m256i u23 = _mm256_add_epi32(u01, _mm256_shuffle_epi32(u01, _MM_SHUFFLE(1, 0, 3, 2)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out),
                         _mm_unpacklo_epi32(_mm256_castsi256_si128(u23), _mm256_extracti128_si256(u23, 1)));
        return;
    }
#endif
    detail::S4x_kernel_impl(blk, blk + STRIDE, blk + 2 * STRIDE, blk + 3 * STRIDE, qperm, STRIDE, out);
}

// Squared L2 distance between two encoded SQ4U records: step^2 * sum_d (c_a[d] - c_b[d])^2.
inline float rec_l2_sq(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, int stride, float step) {
    int32_t sum = 0;
    int i = 0;
#if defined(__AVX512BW__)
    const __m512i m0F5 = _mm512_set1_epi8(0x0F);
    const __m512i ones5 = _mm512_set1_epi16(1);
    __m512i acc5 = _mm512_setzero_si512();
    if (stride <= 2304) {
        __m512i sq16 = _mm512_setzero_si512();
        for (; i + 64 <= stride; i += 64) {
            const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
            const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + i));
            const __m512i dlo =
                _mm512_abs_epi8(_mm512_sub_epi8(_mm512_and_si512(va, m0F5), _mm512_and_si512(vb, m0F5)));
            const __m512i dhi = _mm512_abs_epi8(_mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(va, 4), m0F5),
                                                                _mm512_and_si512(_mm512_srli_epi16(vb, 4), m0F5)));
            sq16 = _mm512_add_epi16(sq16,
                                    _mm512_add_epi16(_mm512_maddubs_epi16(dlo, dlo), _mm512_maddubs_epi16(dhi, dhi)));
        }
        acc5 = _mm512_madd_epi16(sq16, ones5);
    } else {
        for (; i + 64 <= stride; i += 64) {
            const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
            const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + i));
            const __m512i dlo =
                _mm512_abs_epi8(_mm512_sub_epi8(_mm512_and_si512(va, m0F5), _mm512_and_si512(vb, m0F5)));
            const __m512i dhi = _mm512_abs_epi8(_mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(va, 4), m0F5),
                                                                _mm512_and_si512(_mm512_srli_epi16(vb, 4), m0F5)));
            const __m512i sq = _mm512_add_epi16(_mm512_maddubs_epi16(dlo, dlo), _mm512_maddubs_epi16(dhi, dhi));
            acc5 = _mm512_add_epi32(acc5, _mm512_madd_epi16(sq, ones5));
        }
    }
    sum = _mm512_reduce_add_epi32(acc5);
#endif
#if defined(__AVX2__)
    if (i + 32 <= stride) {
        const __m256i m0F = _mm256_set1_epi8(0x0F);
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i acc = _mm256_setzero_si256();
        if (stride - i <= 1152) {
            __m256i sq16 = _mm256_setzero_si256();
            for (; i + 32 <= stride; i += 32) {
                const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
                const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
                const __m256i dlo =
                    _mm256_abs_epi8(_mm256_sub_epi8(_mm256_and_si256(va, m0F), _mm256_and_si256(vb, m0F)));
                const __m256i dhi = _mm256_abs_epi8(_mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(va, 4), m0F),
                                                                    _mm256_and_si256(_mm256_srli_epi16(vb, 4), m0F)));
                sq16 = _mm256_add_epi16(
                    sq16, _mm256_add_epi16(_mm256_maddubs_epi16(dlo, dlo), _mm256_maddubs_epi16(dhi, dhi)));
            }
            acc = _mm256_madd_epi16(sq16, ones);
        } else {
            for (; i + 32 <= stride; i += 32) {
                const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
                const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
                const __m256i dlo =
                    _mm256_abs_epi8(_mm256_sub_epi8(_mm256_and_si256(va, m0F), _mm256_and_si256(vb, m0F)));
                const __m256i dhi = _mm256_abs_epi8(_mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(va, 4), m0F),
                                                                    _mm256_and_si256(_mm256_srli_epi16(vb, 4), m0F)));
                const __m256i sq = _mm256_add_epi16(_mm256_maddubs_epi16(dlo, dlo), _mm256_maddubs_epi16(dhi, dhi));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(sq, ones));
            }
        }
        sum += detail::hsum_i32(acc);
    }
    if (i + 16 <= stride) {
        const __m128i m = _mm_set1_epi8(0x0F);
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m128i dlo = _mm_abs_epi8(_mm_sub_epi8(_mm_and_si128(va, m), _mm_and_si128(vb, m)));
        const __m128i dhi = _mm_abs_epi8(
            _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(va, 4), m), _mm_and_si128(_mm_srli_epi16(vb, 4), m)));
        const __m128i sq = _mm_add_epi16(_mm_maddubs_epi16(dlo, dlo), _mm_maddubs_epi16(dhi, dhi));
        const __m128i p = _mm_madd_epi16(sq, _mm_set1_epi16(1));
        sum += detail::hsum_i32(_mm256_zextsi128_si256(p));
        i += 16;
    }
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    if (i + 16 <= stride) {
        const __m128i m = _mm_set1_epi8(0x0F);
        const __m128i zero = _mm_setzero_si128();
        __m128i acc = _mm_setzero_si128();
        for (; i + 16 <= stride; i += 16) {
            const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
            const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
            const __m128i alo = _mm_and_si128(va, m), blo = _mm_and_si128(vb, m);
            const __m128i ahi = _mm_and_si128(_mm_srli_epi16(va, 4), m), bhi = _mm_and_si128(_mm_srli_epi16(vb, 4), m);
            const __m128i dlo0 = _mm_sub_epi16(_mm_unpacklo_epi8(alo, zero), _mm_unpacklo_epi8(blo, zero));
            const __m128i dlo1 = _mm_sub_epi16(_mm_unpackhi_epi8(alo, zero), _mm_unpackhi_epi8(blo, zero));
            const __m128i dhi0 = _mm_sub_epi16(_mm_unpacklo_epi8(ahi, zero), _mm_unpacklo_epi8(bhi, zero));
            const __m128i dhi1 = _mm_sub_epi16(_mm_unpackhi_epi8(ahi, zero), _mm_unpackhi_epi8(bhi, zero));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(dlo0, dlo0));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(dlo1, dlo1));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(dhi0, dhi0));
            acc = _mm_add_epi32(acc, _mm_madd_epi16(dhi1, dhi1));
        }
        sum += hsum_i32_sse(acc);
    }
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    if (i + 16 <= stride) {
        const uint8x16_t m = vdupq_n_u8(0x0F);
        uint32x4_t acc = vdupq_n_u32(0);
        for (; i + 16 <= stride; i += 16) {
            const uint8x16_t va = vld1q_u8(a + i);
            const uint8x16_t vb = vld1q_u8(b + i);
            const uint8x16_t dlo = vabdq_u8(vandq_u8(va, m), vandq_u8(vb, m));
            const uint8x16_t dhi = vabdq_u8(vshrq_n_u8(va, 4), vshrq_n_u8(vb, 4));
#if defined(__ARM_FEATURE_DOTPROD)
            acc = vdotq_u32(acc, dlo, dlo);
            acc = vdotq_u32(acc, dhi, dhi);
#else
            const uint16x8_t sq_lo = vmull_u8(vget_low_u8(dlo), vget_low_u8(dlo));
            const uint16x8_t sq_hi = vmull_u8(vget_high_u8(dlo), vget_high_u8(dlo));
            const uint16x8_t sq_hi2 = vmull_u8(vget_low_u8(dhi), vget_low_u8(dhi));
            const uint16x8_t sq_hi3 = vmull_u8(vget_high_u8(dhi), vget_high_u8(dhi));
            acc = vpadalq_u16(acc, sq_lo);
            acc = vpadalq_u16(acc, sq_hi);
            acc = vpadalq_u16(acc, sq_hi2);
            acc = vpadalq_u16(acc, sq_hi3);
#endif
        }
        sum += static_cast<int32_t>(vaddvq_u32(acc));
    }
#endif
    for (; i < stride; ++i) {
        const int d0 = static_cast<int>(a[i] & 0x0F) - static_cast<int>(b[i] & 0x0F);
        const int d1 = static_cast<int>((a[i] >> 4) & 0x0F) - static_cast<int>((b[i] >> 4) & 0x0F);
        sum += d0 * d0 + d1 * d1;
    }
    return (step * step) * static_cast<float>(sum);
}

} // namespace ArcFlare::sq4u
