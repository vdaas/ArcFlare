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
#if defined(__AVX2__)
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

// Chunking shared by permute_query and the kernels: 32-byte chunks, then at most one 16-byte tail chunk.
// qq (natural order, d entries; dims >= d are 0) -> qperm (2*stride bytes).
inline void permute_query(const int8_t* qq, int d, int stride, int8_t* qperm) {
    for (int o = 0; o < stride;) {
        const int w = (stride - o >= 32) ? 32 : 16;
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
    std::vector<int8_t> tmp;
    int8_t* qq = qq_nat;
    if (!qq) { tmp.resize((size_t)d); qq = tmp.data(); }
    const float k = 2.f / step;
    int32_t s2 = 0;
    for (int j = 0; j < d; ++j) {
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

#if defined(__AVX2__)
inline int32_t hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
#endif

constexpr const char* kernel_isa() {
#if defined(__AVX2__)
    return "avx2";
#else
    return "scalar";
#endif
}

// S = sum c (c - qq) for one record. stride = 16B multiple, qperm from permute_query (2*stride bytes).
inline int32_t S_kernel(const uint8_t* rec, const int8_t* qperm, int stride) {
#if defined(__AVX2__)
    const __m256i m0F = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();   // two chains (house latency-hiding pattern)
    int o = 0;
    for (; o + 32 <= stride; o += 32) {
        const __m256i v  = _mm256_loadu_si256((const __m256i*)(rec + o));
        const __m256i lo = _mm256_and_si256(v, m0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        const __m256i qe = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o));
        const __m256i qo = _mm256_loadu_si256((const __m256i*)(qperm + 2 * o + 32));
        const __m256i a  = _mm256_maddubs_epi16(lo, _mm256_sub_epi8(lo, qe));
        const __m256i b  = _mm256_maddubs_epi16(hi, _mm256_sub_epi8(hi, qo));
        const __m256i p  = _mm256_madd_epi16(_mm256_add_epi16(a, b), ones);
        if ((o & 32) == 0) acc0 = _mm256_add_epi32(acc0, p); else acc1 = _mm256_add_epi32(acc1, p);
    }
    if (o < stride) {   // 16-byte tail chunk
        const __m128i m = _mm_set1_epi8(0x0F);
        const __m128i v  = _mm_loadu_si128((const __m128i*)(rec + o));
        const __m128i lo = _mm_and_si128(v, m), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m);
        const __m128i qe = _mm_loadu_si128((const __m128i*)(qperm + 2 * o));
        const __m128i qo = _mm_loadu_si128((const __m128i*)(qperm + 2 * o + 16));
        const __m128i a  = _mm_maddubs_epi16(lo, _mm_sub_epi8(lo, qe));
        const __m128i b  = _mm_maddubs_epi16(hi, _mm_sub_epi8(hi, qo));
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
            S += c0 * (c0 - (int)qperm[2 * o + i]) + c1 * (c1 - (int)qperm[2 * o + w + i]);
        }
        o += w;
    }
    return S;
#endif
}

}  // namespace ArcFlare::sq4u
