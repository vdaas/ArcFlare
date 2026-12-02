// include/arcflare/Sq4u.hpp
//
// SQ4U (D6/B2 stage 2): meta-less global-scale 4-bit quantiser. One record = stride bytes of nibble codes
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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(__AVX2__) || defined(__AVX512F__)
#  include <immintrin.h>
#endif

namespace ArcFlare::sq4u {

// Record bytes: 16B multiple (>= d/2). d_eff is a power of two, so d_eff>=32 gives exactly d/2 (sift: 64).
inline int stride_for(int d) { return ((d / 2) + 15) & ~15; }

struct Codebook {
    float              step = 0.f;
    std::vector<float> lo;            // d entries
    float              sigma_ratio = 0.f;   // diagnostic: max per-dim sigma / median per-dim sigma of the training sample
};

// x: row-major [n x d] (SRHT-rotated vectors). Deterministic: lo_d = mean_d - 7.5 step, step chosen from a fixed
// clip grid (box = mean +- clip*sigma_pool) by sample MSE.
inline Codebook train(const float* x, size_t n, int d) {
    Codebook cb; cb.lo.assign((size_t)d, 0.f);
    if (n == 0 || d <= 0) return cb;
    std::vector<double> mean((size_t)d, 0.0), var((size_t)d, 0.0);
    for (size_t i = 0; i < n; ++i) for (int j = 0; j < d; ++j) mean[j] += x[i * d + j];
    for (int j = 0; j < d; ++j) mean[j] /= (double)n;
    for (size_t i = 0; i < n; ++i) for (int j = 0; j < d; ++j) { const double t = x[i * d + j] - mean[j]; var[j] += t * t; }
    double pool = 0; for (int j = 0; j < d; ++j) { pool += var[j]; var[j] = std::sqrt(var[j] / (double)n); }
    const double sigma = std::sqrt(pool / ((double)n * d));
    std::vector<double> sd(var); std::sort(sd.begin(), sd.end());
    const double med = sd[sd.size() / 2];
    cb.sigma_ratio = med > 0 ? (float)(sd.back() / med) : 0.f;
    static const double kClip[] = {2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0};
    double best = -1; float best_s = 0.f;
    for (double clip : kClip) {
        const float s = (float)(clip * sigma / 7.5);
        if (!(s > 0.f)) continue;
        double mse = 0;
        for (size_t i = 0; i < n; ++i)
            for (int j = 0; j < d; ++j) {
                const float lo = (float)(mean[j] - 7.5 * (double)s);
                float c = std::floor((x[i * d + j] - lo) / s + 0.5f); c = std::min(15.f, std::max(0.f, c));
                const float e = x[i * d + j] - (lo + s * c);
                mse += (double)e * e;
            }
        if (best < 0 || mse < best) { best = mse; best_s = s; }
    }
    cb.step = best_s;
    for (int j = 0; j < d; ++j) cb.lo[j] = (float)(mean[j] - 7.5 * (double)best_s);
    return cb;
}

inline void encode(const float* x, const Codebook& cb, uint8_t* rec, int stride) {
    const int d = (int)cb.lo.size();
    std::memset(rec, 0, (size_t)stride);
    const float inv = 1.f / cb.step;
    for (int j = 0; j < d; ++j) {
        float c = std::floor((x[j] - cb.lo[j]) * inv + 0.5f);
        c = std::min(15.f, std::max(0.f, c));
        rec[j >> 1] |= (uint8_t)((unsigned)c << ((j & 1) * 4));
    }
}

inline void decode(const uint8_t* rec, const Codebook& cb, int d, float* out) {
    for (int j = 0; j < d; ++j) out[j] = cb.lo[j] + cb.step * (float)((rec[j >> 1] >> ((j & 1) * 4)) & 15);
}

#if defined(__AVX2__)
inline int32_t hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
#endif

// Chunking shared by permute_query and the kernels: 64-byte chunks on AVX-512BW (else 32-byte),
// then 32-byte and at most one 16-byte tail chunk.
// qq (natural order, d entries; dims >= d are 0) -> qperm (2*stride bytes).
inline void permute_query(const int8_t* qq, int d, int stride, int8_t* qperm) {
#if defined(__AVX512VBMI__) && defined(__AVX512BW__)
    alignas(64) static constexpr uint8_t kEvenIdx[64] = {
          0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
         32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62,
         64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94,
         96, 98,100,102,104,106,108,110,112,114,116,118,120,122,124,126
    };
    alignas(64) static constexpr uint8_t kOddIdx[64] = {
          1,  3,  5,  7,  9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31,
         33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55, 57, 59, 61, 63,
         65, 67, 69, 71, 73, 75, 77, 79, 81, 83, 85, 87, 89, 91, 93, 95,
         97, 99,101,103,105,107,109,111,113,115,117,119,121,123,125,127
    };
    const __m512i v_even_idx = _mm512_load_si512(kEvenIdx);
    const __m512i v_odd_idx  = _mm512_load_si512(kOddIdx);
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
            _mm512_storeu_si512(reinterpret_cast<void*>(qperm + 2 * o),      _mm512_permutex2var_epi8(a, v_even_idx, b));
            _mm512_storeu_si512(reinterpret_cast<void*>(qperm + 2 * o + 64), _mm512_permutex2var_epi8(a, v_odd_idx,  b));
            o += 64;
            continue;
        }
#endif
        for (int i = 0; i < w; ++i) {
            const int e = 2 * (o + i), od = e + 1;
            qperm[2 * o + i]     = e  < d ? qq[e]  : int8_t(0);
            qperm[2 * o + w + i] = od < d ? qq[od] : int8_t(0);
        }
        o += w;
    }
}

// q_rot (d entries) -> qq (optional natural-order copy), qperm (2*stride), qq2 = sum qq^2.
inline void prepare_query(const float* q_rot, int d, const float* lo, float step, int stride,
                          int8_t* qq_nat, int8_t* qperm, int32_t* qq2) {
    alignas(64) int8_t stack_qq[2048];
    std::vector<int8_t> tmp;
    int8_t* qq = qq_nat;
    if (!qq) {
        if (d <= 2048) {
            qq = stack_qq;
        } else {
            tmp.resize(static_cast<size_t>(d));
            qq = tmp.data();
        }
    }
    const float k = 2.f / step;
    int32_t s2 = 0;
    int j = 0;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    {
        const __m512 vk    = _mm512_set1_ps(k);
        const __m512 vhalf = _mm512_set1_ps(0.5f);
        const __m512 vmin  = _mm512_set1_ps(-112.f);
        const __m512 vmax  = _mm512_set1_ps(112.f);
        __m512i vs2 = _mm512_setzero_si512();
        for (; j + 16 <= d; j += 16) {
            const __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(q_rot + j), _mm512_loadu_ps(lo + j));
            const __m512 prod = _mm512_mul_ps(diff, vk);
            const __m512 sh   = _mm512_add_ps(prod, vhalf);
            const __m512 fl   = _mm512_floor_ps(sh);
            const __m512 cl   = _mm512_min_ps(vmax, _mm512_max_ps(vmin, fl));
            const __m512i vi  = _mm512_cvttps_epi32(cl);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qq + j), _mm512_cvtepi32_epi8(vi));
            vs2 = _mm512_add_epi32(vs2, _mm512_mullo_epi32(vi, vi));
        }
        s2 += _mm512_reduce_add_epi32(vs2);
    }
#elif defined(__AVX2__)
    {
        const __m256 vk    = _mm256_set1_ps(k);
        const __m256 vhalf = _mm256_set1_ps(0.5f);
        const __m256 vmin  = _mm256_set1_ps(-112.f);
        const __m256 vmax  = _mm256_set1_ps(112.f);
        __m256i vs2 = _mm256_setzero_si256();
        for (; j + 8 <= d; j += 8) {
            const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(q_rot + j), _mm256_loadu_ps(lo + j));
            const __m256 prod = _mm256_mul_ps(diff, vk);
            const __m256 sh   = _mm256_add_ps(prod, vhalf);
            const __m256 fl   = _mm256_floor_ps(sh);
            const __m256 cl   = _mm256_min_ps(vmax, _mm256_max_ps(vmin, fl));
            const __m256i vi  = _mm256_cvttps_epi32(cl);
            const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(vi), _mm256_extracti128_si256(vi, 1));
            const __m128i p8  = _mm_packs_epi16(p16, p16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(qq + j), p8);
            vs2 = _mm256_add_epi32(vs2, _mm256_mullo_epi32(vi, vi));
        }
        s2 += hsum_i32(vs2);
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

// Angular inner-product mode: no train/query box clamping; computes 1 - <q_rot, x_hat> via c_d * (-qq_d).
inline void prepare_query_ip(const float* q_rot, int d, const float* lo, float step, int stride,
                             int8_t* qq_nat, int8_t* qperm, float* out_bias, float* out_scale) {
    alignas(64) int8_t stack_qq[2048];
    std::vector<int8_t> tmp;
    int8_t* qq = qq_nat;
    if (!qq) {
        if (d <= 2048) {
            qq = stack_qq;
        } else {
            tmp.resize(static_cast<size_t>(d));
            qq = tmp.data();
        }
    }
    float max_abs = 0.f;
    double q_dot_lo = 0.0;
    for (int j = 0; j < d; ++j) {
        const float qj = q_rot[j];
        const float a  = std::fabs(qj);
        if (a > max_abs) max_abs = a;
        q_dot_lo += static_cast<double>(qj) * static_cast<double>(lo[j]);
    }
    if (!(max_abs > 0.f)) {
        std::memset(qq, 0, static_cast<size_t>(d));
        permute_query(qq, d, stride, qperm);
        *out_bias  = 1.0f;
        *out_scale = 0.0f;
        return;
    }
    const float q_scale = 127.0f / max_abs;
    for (int j = 0; j < d; ++j) {
        long v = std::lround(static_cast<double>(-q_rot[j]) * static_cast<double>(q_scale));
        v = std::max(-127L, std::min(127L, v));
        qq[j] = static_cast<int8_t>(v);
    }
    permute_query(qq, d, stride, qperm);
    *out_bias  = static_cast<float>(1.0 - q_dot_lo);
    *out_scale = step / q_scale;
}

inline int32_t S_ip_ref(const uint8_t* rec, const int8_t* neg_qq, int d) {
    int32_t S = 0;
    for (int j = 0; j < d; ++j) {
        const int c = (rec[j >> 1] >> ((j & 1) * 4)) & 15;
        S += c * static_cast<int>(neg_qq[j]);
    }
    return S;
}

inline float dist_ip_from_S(int32_t S, float bias, float scale) {
    return bias + scale * static_cast<float>(S);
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

// Core 1-record kernel shared by L2 (IPMode=false: c*(c-qq)) and Angular IP (IPMode=true: c*qq).
template <bool IPMode>
inline int32_t S_kernel_impl(const uint8_t* rec, const int8_t* qperm, int stride) {
#if defined(__AVX512BW__)
    const __m512i m0F5 = _mm512_set1_epi8(0x0F);
#if !defined(__AVX512VNNI__)
    const __m512i ones5 = _mm512_set1_epi16(1);
#endif
    __m512i acc5 = _mm512_setzero_si512();
    int o = 0;
    for (; o + 64 <= stride; o += 64) {
        const __m512i v  = _mm512_loadu_si512(reinterpret_cast<const void*>(rec + o));
        const __m512i lo = _mm512_and_si512(v, m0F5);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        const __m512i qe = _mm512_loadu_si512(reinterpret_cast<const void*>(qperm + 2 * o));
        const __m512i qo = _mm512_loadu_si512(reinterpret_cast<const void*>(qperm + 2 * o + 64));
        const __m512i we = IPMode ? qe : _mm512_sub_epi8(lo, qe);
        const __m512i wo = IPMode ? qo : _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
        acc5 = _mm512_dpbusd_epi32(acc5, lo, we);
        acc5 = _mm512_dpbusd_epi32(acc5, hi, wo);
#else
        const __m512i a = _mm512_maddubs_epi16(lo, we);
        const __m512i b = _mm512_maddubs_epi16(hi, wo);
        acc5 = _mm512_add_epi32(acc5, _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5));
#endif
    }
    int32_t S = _mm512_reduce_add_epi32(acc5);
    if (o + 32 <= stride) {
        const __m256i m0F = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
        const __m256i v   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rec + o));
        const __m256i lo  = _mm256_and_si256(v, m0F);
        const __m256i hi  = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        const __m256i qe  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 2 * o));
        const __m256i qo  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 2 * o + 32));
        const __m256i we  = IPMode ? qe : _mm256_sub_epi8(lo, qe);
        const __m256i wo  = IPMode ? qo : _mm256_sub_epi8(hi, qo);
        const __m256i a   = _mm256_maddubs_epi16(lo, we);
        const __m256i b   = _mm256_maddubs_epi16(hi, wo);
        S += hsum_i32(_mm256_madd_epi16(_mm256_add_epi16(a, b), ones));
        o += 32;
    }
    if (o < stride) {
        const __m128i m  = _mm_set1_epi8(0x0F);
        const __m128i v  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rec + o));
        const __m128i lo = _mm_and_si128(v, m), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m);
        const __m128i qe = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 2 * o));
        const __m128i qo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 2 * o + 16));
        const __m128i we = IPMode ? qe : _mm_sub_epi8(lo, qe);
        const __m128i wo = IPMode ? qo : _mm_sub_epi8(hi, qo);
        const __m128i a  = _mm_maddubs_epi16(lo, we);
        const __m128i b  = _mm_maddubs_epi16(hi, wo);
        const __m128i p  = _mm_madd_epi16(_mm_add_epi16(a, b), _mm_set1_epi16(1));
        S += hsum_i32(_mm256_zextsi128_si256(p));
    }
    return S;
#elif defined(__AVX2__)
    const __m256i m0F = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();   // two chains (house latency-hiding pattern)
    int o = 0;
    for (; o + 32 <= stride; o += 32) {
        const __m256i v  = _mm256_loadu_si256((const __m256i*)(rec + o));
        const __m256i lo = _mm256_and_si256(v, m0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        const __m256i qe = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o));
        const __m256i qo = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 32));
        const __m256i we = IPMode ? qe : _mm256_sub_epi8(lo, qe);
        const __m256i wo = IPMode ? qo : _mm256_sub_epi8(hi, qo);
        const __m256i a  = _mm256_maddubs_epi16(lo, we);
        const __m256i b  = _mm256_maddubs_epi16(hi, wo);
        const __m256i p  = _mm256_madd_epi16(_mm256_add_epi16(a, b), ones);
        if ((o & 32) == 0) acc0 = _mm256_add_epi32(acc0, p); else acc1 = _mm256_add_epi32(acc1, p);
    }
    if (o < stride) {   // 16-byte tail chunk
        const __m128i m = _mm_set1_epi8(0x0F);
        const __m128i v  = _mm_loadu_si128((const __m128i*)(rec + o));
        const __m128i lo = _mm_and_si128(v, m), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m);
        const __m128i qe = _mm_loadu_si128((const __m128i*)(qperm + 2 * o));
        const __m128i qo = _mm_loadu_si128((const __m128i*)(qperm + 2 * o + 16));
        const __m128i we = IPMode ? qe : _mm_sub_epi8(lo, qe);
        const __m128i wo = IPMode ? qo : _mm_sub_epi8(hi, qo);
        const __m128i a  = _mm_maddubs_epi16(lo, we);
        const __m128i b  = _mm_maddubs_epi16(hi, wo);
        const __m128i p  = _mm_madd_epi16(_mm_add_epi16(a, b), _mm_set1_epi16(1));
        acc0 = _mm256_add_epi32(acc0, _mm256_zextsi128_si256(p));
    }
    return hsum_i32(_mm256_add_epi32(acc0, acc1));
#else
    int32_t S = 0;
    for (int o = 0; o < stride;) {
        const int w = (stride - o >= 32) ? 32 : 16;
        for (int i = 0; i < w; ++i) {
            const int c0 = rec[o + i] & 15, c1 = rec[o + i] >> 4;
            if constexpr (IPMode) {
                S += c0 * (int)qperm[2 * o + i] + c1 * (int)qperm[2 * o + w + i];
            } else {
                S += c0 * (c0 - (int)qperm[2 * o + i]) + c1 * (c1 - (int)qperm[2 * o + w + i]);
            }
        }
        o += w;
    }
    return S;
#endif
}

// S = sum c (c - qq) for one record. stride = 16B multiple, qperm from permute_query (2*stride bytes).
inline int32_t S_kernel(const uint8_t* rec, const int8_t* qperm, int stride) {
    return S_kernel_impl<false>(rec, qperm, stride);
}

// Angular IP: S = sum c * (-qq) for one record.
inline int32_t S_ip_kernel(const uint8_t* rec, const int8_t* qperm, int stride) {
    return S_kernel_impl<true>(rec, qperm, stride);
}

// 4-way interleaved kernel shared by L2 (IPMode=false) and Angular IP (IPMode=true).
template <bool IPMode>
inline void S4x_kernel_impl(const uint8_t* __restrict__ r0,
                            const uint8_t* __restrict__ r1,
                            const uint8_t* __restrict__ r2,
                            const uint8_t* __restrict__ r3,
                            const int8_t* __restrict__ qperm,
                            int stride,
                            int32_t out[4]) {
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
        const __m512i we = IPMode ? qe : _mm512_sub_epi8(lo, qe);
        const __m512i wo = IPMode ? qo : _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
        __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, we);
        p = _mm512_dpbusd_epi32(p, hi, wo);
#else
        const __m512i a = _mm512_maddubs_epi16(lo, we);
        const __m512i b = _mm512_maddubs_epi16(hi, wo);
        const __m512i p = _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5);
#endif
        const __m256i p_lo = _mm512_castsi512_si256(p);
        const __m256i p_hi = _mm512_extracti64x4_epi64(p, 1);
        const __m256i h1   = _mm256_hadd_epi32(p_lo, p_hi);
        const __m256i h2   = _mm256_hadd_epi32(h1, h1);
        const __m128i vs   = _mm_unpacklo_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out), vs);
        return;
    }
    auto eval64 = [&](const uint8_t* rp, __m512i qe, __m512i qo, __m512i acc) __attribute__((always_inline)) -> __m512i {
        const __m512i v  = _mm512_loadu_si512(reinterpret_cast<const void*>(rp));
        const __m512i lo = _mm512_and_si512(v, m0F5);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        const __m512i we = IPMode ? qe : _mm512_sub_epi8(lo, qe);
        const __m512i wo = IPMode ? qo : _mm512_sub_epi8(hi, qo);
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
    auto hsum4_256 = [](__m256i b0, __m256i b1, __m256i b2, __m256i b3, int32_t out4[4]) __attribute__((always_inline)) {
        const __m256i h01 = _mm256_hadd_epi32(b0, b1);
        const __m256i h23 = _mm256_hadd_epi32(b2, b3);
        const __m256i h   = _mm256_hadd_epi32(h01, h23);
        const __m128i res = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out4), res);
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
            const __m512i we = IPMode ? qe : _mm512_sub_epi8(lo, qe);
            const __m512i wo = IPMode ? qo : _mm512_sub_epi8(hi, qo);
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
        const __m256i h01 = _mm256_hadd_epi32(_mm512_castsi512_si256(p01), _mm512_extracti64x4_epi64(p01, 1));
        const __m256i h23 = _mm256_hadd_epi32(_mm512_castsi512_si256(p23), _mm512_extracti64x4_epi64(p23, 1));
        const __m256i h   = _mm256_hadd_epi32(h01, h23);
        const __m128i res = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out), res);
        return;
    }
    if (stride == 64) {
        const __m512i qe = _mm512_loadu_si512(reinterpret_cast<const void*>(qperm));
        const __m512i qo = _mm512_loadu_si512(reinterpret_cast<const void*>(qperm + 64));
        const __m512i z  = _mm512_setzero_si512();
        const __m512i a0 = eval64(r0, qe, qo, z);
        const __m512i a1 = eval64(r1, qe, qo, z);
        const __m512i a2 = eval64(r2, qe, qo, z);
        const __m512i a3 = eval64(r3, qe, qo, z);
        hsum4_256(fold256(a0), fold256(a1), fold256(a2), fold256(a3), out);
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
        const __m256i m0F = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
        const __m256i qe  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 2 * o));
        const __m256i qo  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 2 * o + 32));
        auto eval32t = [&](const uint8_t* rp) __attribute__((always_inline)) -> __m256i {
            const __m256i v  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp));
            const __m256i lo = _mm256_and_si256(v, m0F);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
            const __m256i we = IPMode ? qe : _mm256_sub_epi8(lo, qe);
            const __m256i wo = IPMode ? qo : _mm256_sub_epi8(hi, qo);
            const __m256i a  = _mm256_maddubs_epi16(lo, we);
            const __m256i b  = _mm256_maddubs_epi16(hi, wo);
            return _mm256_madd_epi16(_mm256_add_epi16(a, b), ones);
        };
        t0 = eval32t(r0 + o); t1 = eval32t(r1 + o);
        t2 = eval32t(r2 + o); t3 = eval32t(r3 + o);
        o += 32;
    }
    if (o < stride) {
        const __m128i m = _mm_set1_epi8(0x0F), o16 = _mm_set1_epi16(1);
        const __m128i qe = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 2 * o));
        const __m128i qo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 2 * o + 16));
        auto eval16t = [&](const uint8_t* rp) __attribute__((always_inline)) -> __m256i {
            const __m128i v  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rp));
            const __m128i lo = _mm_and_si128(v, m), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m);
            const __m128i we = IPMode ? qe : _mm_sub_epi8(lo, qe);
            const __m128i wo = IPMode ? qo : _mm_sub_epi8(hi, qo);
            const __m128i a  = _mm_maddubs_epi16(lo, we);
            const __m128i b  = _mm_maddubs_epi16(hi, wo);
            return _mm256_zextsi128_si256(_mm_madd_epi16(_mm_add_epi16(a, b), o16));
        };
        t0 = _mm256_add_epi32(t0, eval16t(r0 + o));
        t1 = _mm256_add_epi32(t1, eval16t(r1 + o));
        t2 = _mm256_add_epi32(t2, eval16t(r2 + o));
        t3 = _mm256_add_epi32(t3, eval16t(r3 + o));
    }
    hsum4_256(_mm256_add_epi32(fold256(a0), t0),
              _mm256_add_epi32(fold256(a1), t1),
              _mm256_add_epi32(fold256(a2), t2),
              _mm256_add_epi32(fold256(a3), t3),
              out);
#elif defined(__AVX2__)
    const __m256i m0F = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
    auto eval32 = [&](const uint8_t* rp, __m256i qe, __m256i qo) __attribute__((always_inline)) -> __m256i {
        const __m256i v  = _mm256_loadu_si256((const __m256i*)rp);
        const __m256i lo = _mm256_and_si256(v, m0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        const __m256i we = IPMode ? qe : _mm256_sub_epi8(lo, qe);
        const __m256i wo = IPMode ? qo : _mm256_sub_epi8(hi, qo);
        const __m256i a  = _mm256_maddubs_epi16(lo, we);
        const __m256i b  = _mm256_maddubs_epi16(hi, wo);
        return _mm256_madd_epi16(_mm256_add_epi16(a, b), ones);
    };
    if (stride == 16) {
        const __m256i qe = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)qperm));
        const __m256i qo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(qperm + 16)));
        const __m256i v01 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)r0)),
            _mm_loadu_si128((const __m128i*)r1), 1);
        const __m256i v23 = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)r2)),
            _mm_loadu_si128((const __m128i*)r3), 1);
        auto eval_pair = [&](__m256i v) __attribute__((always_inline)) -> __m256i {
            const __m256i lo = _mm256_and_si256(v, m0F);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
            const __m256i we = IPMode ? qe : _mm256_sub_epi8(lo, qe);
            const __m256i wo = IPMode ? qo : _mm256_sub_epi8(hi, qo);
            const __m256i a  = _mm256_maddubs_epi16(lo, we);
            const __m256i b  = _mm256_maddubs_epi16(hi, wo);
            return _mm256_madd_epi16(_mm256_add_epi16(a, b), ones);
        };
        auto hsum128 = [](__m128i s) __attribute__((always_inline)) -> int32_t {
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            return _mm_cvtsi128_si32(s);
        };
        const __m256i p01 = eval_pair(v01);
        const __m256i p23 = eval_pair(v23);
        out[0] = hsum128(_mm256_castsi256_si128(p01));
        out[1] = hsum128(_mm256_extracti128_si256(p01, 1));
        out[2] = hsum128(_mm256_castsi256_si128(p23));
        out[3] = hsum128(_mm256_extracti128_si256(p23, 1));
        return;
    }
    if (stride == 32) {
        const __m256i qe = _mm256_loadu_si256((const __m256i*)qperm);
        const __m256i qo = _mm256_loadu_si256((const __m256i*)(qperm + 32));
        const __m256i b0 = eval32(r0, qe, qo), b1 = eval32(r1, qe, qo);
        const __m256i b2 = eval32(r2, qe, qo), b3 = eval32(r3, qe, qo);
        const __m256i h01 = _mm256_hadd_epi32(b0, b1);
        const __m256i h23 = _mm256_hadd_epi32(b2, b3);
        const __m256i h   = _mm256_hadd_epi32(h01, h23);
        const __m128i res = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out), res);
        return;
    }
    if (stride == 64) {
        const __m256i qe0 = _mm256_loadu_si256((const __m256i*)qperm);
        const __m256i qo0 = _mm256_loadu_si256((const __m256i*)(qperm + 32));
        __m256i a0 = eval32(r0, qe0, qo0), a1 = eval32(r1, qe0, qo0);
        __m256i a2 = eval32(r2, qe0, qo0), a3 = eval32(r3, qe0, qo0);
        const __m256i qe1 = _mm256_loadu_si256((const __m256i*)(qperm + 64));
        const __m256i qo1 = _mm256_loadu_si256((const __m256i*)(qperm + 96));
        a0 = _mm256_add_epi32(a0, eval32(r0 + 32, qe1, qo1));
        a1 = _mm256_add_epi32(a1, eval32(r1 + 32, qe1, qo1));
        a2 = _mm256_add_epi32(a2, eval32(r2 + 32, qe1, qo1));
        a3 = _mm256_add_epi32(a3, eval32(r3 + 32, qe1, qo1));
        out[0] = hsum_i32(a0); out[1] = hsum_i32(a1);
        out[2] = hsum_i32(a2); out[3] = hsum_i32(a3);
        return;
    }
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    int o = 0;
    for (; o + 32 <= stride; o += 32) {
        const __m256i qe = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o));
        const __m256i qo = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 32));
        a0 = _mm256_add_epi32(a0, eval32(r0 + o, qe, qo));
        a1 = _mm256_add_epi32(a1, eval32(r1 + o, qe, qo));
        a2 = _mm256_add_epi32(a2, eval32(r2 + o, qe, qo));
        a3 = _mm256_add_epi32(a3, eval32(r3 + o, qe, qo));
    }
    if (o < stride) {   // 16-byte tail chunk
        const __m128i m = _mm_set1_epi8(0x0F), o16 = _mm_set1_epi16(1);
        const __m128i qe = _mm_loadu_si128((const __m128i*)(qperm + 2 * o));
        const __m128i qo = _mm_loadu_si128((const __m128i*)(qperm + 2 * o + 16));
        auto eval16 = [&](const uint8_t* rp) __attribute__((always_inline)) -> __m256i {
            const __m128i v  = _mm_loadu_si128((const __m128i*)rp);
            const __m128i lo = _mm_and_si128(v, m), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m);
            const __m128i we = IPMode ? qe : _mm_sub_epi8(lo, qe);
            const __m128i wo = IPMode ? qo : _mm_sub_epi8(hi, qo);
            const __m128i a  = _mm_maddubs_epi16(lo, we);
            const __m128i b  = _mm_maddubs_epi16(hi, wo);
            return _mm256_zextsi128_si256(_mm_madd_epi16(_mm_add_epi16(a, b), o16));
        };
        a0 = _mm256_add_epi32(a0, eval16(r0 + o));
        a1 = _mm256_add_epi32(a1, eval16(r1 + o));
        a2 = _mm256_add_epi32(a2, eval16(r2 + o));
        a3 = _mm256_add_epi32(a3, eval16(r3 + o));
    }
    out[0] = hsum_i32(a0); out[1] = hsum_i32(a1);
    out[2] = hsum_i32(a2); out[3] = hsum_i32(a3);
#else
    out[0] = S_kernel_impl<IPMode>(r0, qperm, stride);
    out[1] = S_kernel_impl<IPMode>(r1, qperm, stride);
    out[2] = S_kernel_impl<IPMode>(r2, qperm, stride);
    out[3] = S_kernel_impl<IPMode>(r3, qperm, stride);
#endif
}

// 4-way interleaved S = sum c (c - qq): loads qperm once per chunk across 4 records
// (amortizes query bandwidth and hides maddubs+madd latency). Specializes stride==16, 32, 64.
inline void S4x_kernel(const uint8_t* __restrict__ r0,
                       const uint8_t* __restrict__ r1,
                       const uint8_t* __restrict__ r2,
                       const uint8_t* __restrict__ r3,
                       const int8_t* __restrict__ qperm,
                       int stride,
                       int32_t out[4]) {
    S4x_kernel_impl<false>(r0, r1, r2, r3, qperm, stride, out);
}

// 4-way interleaved Angular IP: S = sum c * (-qq).
inline void S4x_ip_kernel(const uint8_t* __restrict__ r0,
                          const uint8_t* __restrict__ r1,
                          const uint8_t* __restrict__ r2,
                          const uint8_t* __restrict__ r3,
                          const int8_t* __restrict__ qperm,
                          int stride,
                          int32_t out[4]) {
    S4x_kernel_impl<true>(r0, r1, r2, r3, qperm, stride, out);
}

// 4-way contiguous block kernel for co-located neighbor tables (blk + [0..3]*STRIDE contiguous).
// On AVX-512BW, STRIDE==16 loads 4 records in 1 ZMM (64B) and STRIDE==32 in 2 ZMMs (128B),
// eliminating separate lane loads and inserti32x4/inserti64x4 shuffles.
template <int STRIDE, bool IPMode>
inline void S4x_contig_kernel(const uint8_t* __restrict__ blk,
                              const int8_t* __restrict__ qperm,
                              int32_t out[4]) {
#if defined(__AVX512BW__)
    if constexpr (STRIDE == 16) {
        const __m512i m0F5 = _mm512_set1_epi8(0x0F);
        const __m512i qe   = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm)));
        const __m512i qo   = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 16)));
        const __m512i v    = _mm512_loadu_si512(reinterpret_cast<const void*>(blk));
        const __m512i lo   = _mm512_and_si512(v, m0F5);
        const __m512i hi   = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
        const __m512i we   = IPMode ? qe : _mm512_sub_epi8(lo, qe);
        const __m512i wo   = IPMode ? qo : _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
        __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, we);
        p = _mm512_dpbusd_epi32(p, hi, wo);
#else
        const __m512i ones5 = _mm512_set1_epi16(1);
        const __m512i a     = _mm512_maddubs_epi16(lo, we);
        const __m512i b     = _mm512_maddubs_epi16(hi, wo);
        const __m512i p     = _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5);
#endif
        const __m256i p_lo = _mm512_castsi512_si256(p);
        const __m256i p_hi = _mm512_extracti64x4_epi64(p, 1);
        const __m256i h1   = _mm256_hadd_epi32(p_lo, p_hi);
        const __m256i h2   = _mm256_hadd_epi32(h1, h1);
        const __m128i vs   = _mm_unpacklo_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out), vs);
        return;
    } else if constexpr (STRIDE == 32) {
        const __m512i m0F5 = _mm512_set1_epi8(0x0F);
        const __m512i qe   = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm)));
        const __m512i qo   = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 32)));
        const __m512i v01  = _mm512_loadu_si512(reinterpret_cast<const void*>(blk));
        const __m512i v23  = _mm512_loadu_si512(reinterpret_cast<const void*>(blk + 64));
        auto eval_pair32 = [&](__m512i v) __attribute__((always_inline)) -> __m512i {
            const __m512i lo = _mm512_and_si512(v, m0F5);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F5);
            const __m512i we = IPMode ? qe : _mm512_sub_epi8(lo, qe);
            const __m512i wo = IPMode ? qo : _mm512_sub_epi8(hi, qo);
#if defined(__AVX512VNNI__)
            __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), lo, we);
            return _mm512_dpbusd_epi32(p, hi, wo);
#else
            const __m512i ones5 = _mm512_set1_epi16(1);
            const __m512i a     = _mm512_maddubs_epi16(lo, we);
            const __m512i b     = _mm512_maddubs_epi16(hi, wo);
            return _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5);
#endif
        };
        const __m512i p01 = eval_pair32(v01);
        const __m512i p23 = eval_pair32(v23);
        const __m256i h01 = _mm256_hadd_epi32(_mm512_castsi512_si256(p01), _mm512_extracti64x4_epi64(p01, 1));
        const __m256i h23 = _mm256_hadd_epi32(_mm512_castsi512_si256(p23), _mm512_extracti64x4_epi64(p23, 1));
        const __m256i h   = _mm256_hadd_epi32(h01, h23);
        const __m128i res = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out), res);
        return;
    }
#elif defined(__AVX2__)
    if constexpr (STRIDE == 16) {
        const __m256i m0F  = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
        const __m256i qe   = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm)));
        const __m256i qo   = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qperm + 16)));
        const __m256i v01  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk));
        const __m256i v23  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 32));
        auto eval_pair = [&](__m256i v) __attribute__((always_inline)) -> __m256i {
            const __m256i lo = _mm256_and_si256(v, m0F);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
            const __m256i we = IPMode ? qe : _mm256_sub_epi8(lo, qe);
            const __m256i wo = IPMode ? qo : _mm256_sub_epi8(hi, qo);
            const __m256i a  = _mm256_maddubs_epi16(lo, we);
            const __m256i b  = _mm256_maddubs_epi16(hi, wo);
            return _mm256_madd_epi16(_mm256_add_epi16(a, b), ones);
        };
        auto hsum128 = [](__m128i s) __attribute__((always_inline)) -> int32_t {
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            return _mm_cvtsi128_si32(s);
        };
        const __m256i p01 = eval_pair(v01);
        const __m256i p23 = eval_pair(v23);
        out[0] = hsum128(_mm256_castsi256_si128(p01));
        out[1] = hsum128(_mm256_extracti128_si256(p01, 1));
        out[2] = hsum128(_mm256_castsi256_si128(p23));
        out[3] = hsum128(_mm256_extracti128_si256(p23, 1));
        return;
    }
#endif
    S4x_kernel_impl<IPMode>(blk, blk + STRIDE, blk + 2 * STRIDE, blk + 3 * STRIDE, qperm, STRIDE, out);
}

}  // namespace ArcFlare::sq4u
