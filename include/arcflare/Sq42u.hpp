// include/arcflare/Sq42u.hpp
//
// SQ2U / SQ42U: compact 2-bit and mixed 4-bit/2-bit meta-less global-scale quantizers.
//
// Layouts (16B-aligned contiguous record, NO per-vector metadata):
//   Uniform4b : d dims @ 4b                              (delegates to Sq4u.hpp)
//   Compact2b : d_lo dims @ 2b                           (256D -> 64B = 1 cache line, COLOC=true)
//   Mixed42b  : d_hi dims @ 4b | d_lo dims @ 2b          (64@4b+128@2b -> 64B coloc; 128@4b+256@2b -> 128B)
//
// 2-bit math (mirrors Sq4u.hpp):
//   decode      x_hat_d = lo_d + step_lo * c_d,  c_d in [0,3]
//   query       q'_d = q_rot_d - lo_d,  qq_d = clamp(round(2 q'_d / step_lo), -124, 124)
//   distance    ||q' - step_lo*c||^2 ~= (step_lo/2)^2 * (sum qq_d^2 + 4 * S_lo),
//               S_lo = sum_d c_d * (c_d - qq_d)  (exact int32_t)
//   ranges      c in [0,3], |qq| <= 124 => w = c - qq in [-124,127] fits signed int8;
//               maddubs pair sum in [-744,762], 4-plane sum in [-2976,3048] << INT16_MAX.
//
// Byte layout for 2-bit codes:
//   byte[i] = c[4i] | (c[4i+1] << 2) | (c[4i+2] << 4) | (c[4i+3] << 6)
// Query layout for 2-bit codes matches kernel chunk width (64B on AVX-512BW, else 32B, 16B tail):
//   per w-byte chunk: [plane0 (w B) | plane1 (w B) | plane2 (w B) | plane3 (w B)] = 4*w bytes.
//
// Combined Q10 fixed-point score for Mixed42b (IntBeamPool):
//   h_hi = step_hi/2, h_lo = step_lo/2, h_max = max(h_hi, h_lo)
//   w_hi = clamp(round(1024 * h_hi^2 / h_max^2), 0, 1024)
//   w_lo = clamp(round(1024 * h_lo^2 / h_max^2), 0, 1024)
//   S_comb = w_hi * S_hi + w_lo * S_lo
//   For 128@4b + 256@2b: |S_hi| <= 243,840, |S_lo| <= 97,536
//   => |S_comb| <= 1024*(243840 + 97536) = 349,569,024 (~3.49e8 << INT32_MAX).
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/Compiler.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/Sq4u.hpp"

namespace ArcFlare::sq42u {

enum class Sq4uLayout : uint8_t {
    Uniform4b = 0,
    Compact2b = 1,
    Mixed42b = 2,
    Auto = 3,
};

struct LayoutSpec {
    Sq4uLayout layout = Sq4uLayout::Uniform4b;
    int d_hi = 0;     // 4-bit tier dims
    int d_lo = 0;     // 2-bit tier dims
    int hi_bytes = 0; // bytes for 4-bit tier (16B aligned when > 0)
    int lo_bytes = 0; // bytes for 2-bit tier (16B aligned when > 0)
    int stride = 0;   // total record bytes (hi_bytes + lo_bytes)

    constexpr int udim() const noexcept { return d_hi + d_lo; }
    constexpr bool is_uniform4b() const noexcept { return layout == Sq4uLayout::Uniform4b; }
    constexpr int qperm_hi_bytes() const noexcept { return hi_bytes * 2; }
    constexpr int qperm_lo_bytes() const noexcept { return lo_bytes * 4; }
    constexpr int qperm_bytes() const noexcept { return hi_bytes * 2 + lo_bytes * 4; }
};

inline constexpr int stride_2b_for(int d) noexcept {
    if (d <= 0) return 0;
    return (((d + 3) / 4) + 15) & ~15;
}

inline constexpr int stride_4b_for(int d) noexcept {
    if (d <= 0) return 0;
    return (((d + 1) / 2) + 15) & ~15;
}

inline constexpr LayoutSpec make_spec(Sq4uLayout layout, int d_hi, int d_lo) noexcept {
    LayoutSpec sp;
    sp.layout = layout;
    sp.d_hi = d_hi;
    sp.d_lo = d_lo;
    sp.hi_bytes = stride_4b_for(d_hi);
    sp.lo_bytes = stride_2b_for(d_lo);
    sp.stride = sp.hi_bytes + sp.lo_bytes;
    return sp;
}

// Resolves a requested layout and target projected dimension into exact tier dimensions.
// Keeps Uniform4b unchanged for power-of-two dims; Auto picks Mixed42b for 192/384.
inline constexpr LayoutSpec resolve_layout(Sq4uLayout req, int pca_dim) noexcept {
    if (req == Sq4uLayout::Compact2b) {
        return make_spec(Sq4uLayout::Compact2b, 0, pca_dim);
    }
    if (req == Sq4uLayout::Mixed42b || (req == Sq4uLayout::Auto && (pca_dim == 192 || pca_dim == 384))) {
        if (pca_dim == 192) return make_spec(Sq4uLayout::Mixed42b, 64, 128);
        if (pca_dim == 384) return make_spec(Sq4uLayout::Mixed42b, 128, 256);
        if (pca_dim >= 96 && (pca_dim % 96 == 0)) {
            const int d_hi = pca_dim / 3;
            return make_spec(Sq4uLayout::Mixed42b, d_hi, pca_dim - d_hi);
        }
        int d_hi = (pca_dim / 2) & ~31;
        if (d_hi <= 0) d_hi = pca_dim / 2;
        return make_spec(Sq4uLayout::Mixed42b, d_hi, pca_dim - d_hi);
    }
    if (req == Sq4uLayout::Uniform4b && (pca_dim == 192 || pca_dim == 384)) {
        // Non-power-of-two canonical mixed geometries cannot use single-SRHT Uniform4b.
        return make_spec(Sq4uLayout::Mixed42b, pca_dim / 3, (pca_dim / 3) * 2);
    }
    return make_spec(Sq4uLayout::Uniform4b, pca_dim, 0);
}

inline constexpr int64_t max_abs_S_hi(int d_hi) noexcept {
    return static_cast<int64_t>(d_hi) * 15LL * 127LL;
}

inline constexpr int64_t max_abs_S_lo(int d_lo) noexcept {
    return static_cast<int64_t>(d_lo) * 3LL * 127LL;
}

inline constexpr int64_t max_abs_S_comb_q10(int d_hi, int d_lo) noexcept {
    return 1024LL * (max_abs_S_hi(d_hi) + max_abs_S_lo(d_lo));
}

inline constexpr bool s_comb_fits_i32_exact(int d_hi, int d_lo) noexcept {
    return max_abs_S_comb_q10(d_hi, d_lo) <= static_cast<int64_t>(std::numeric_limits<int32_t>::max());
}

inline void compute_q10_weights(float step_hi, float step_lo, int d_hi, int d_lo, int32_t& w_hi,
                                int32_t& w_lo) noexcept {
    if (d_hi <= 0) {
        w_hi = 0;
        w_lo = 1024;
        return;
    }
    if (d_lo <= 0) {
        w_hi = 1024;
        w_lo = 0;
        return;
    }
    const double h2_hi = static_cast<double>(step_hi) * static_cast<double>(step_hi);
    const double h2_lo = static_cast<double>(step_lo) * static_cast<double>(step_lo);
    const double h2_max = std::max(h2_hi, h2_lo);
    if (!(h2_max > 0.0) || !std::isfinite(h2_max)) {
        w_hi = 1024;
        w_lo = 1024;
        return;
    }
    w_hi = std::clamp<int32_t>(static_cast<int32_t>(std::llround(1024.0 * (h2_hi / h2_max))), 0, 1024);
    w_lo = std::clamp<int32_t>(static_cast<int32_t>(std::llround(1024.0 * (h2_lo / h2_max))), 0, 1024);
    if (w_hi == 0 && h2_hi > 0.0) w_hi = 1;
    if (w_lo == 0 && h2_lo > 0.0) w_lo = 1;
}

inline __attribute__((always_inline)) int32_t combine_q10(int32_t s_hi, int32_t s_lo, int32_t w_hi,
                                                          int32_t w_lo) noexcept {
    const int64_t c = static_cast<int64_t>(w_hi) * static_cast<int64_t>(s_hi) +
                      static_cast<int64_t>(w_lo) * static_cast<int64_t>(s_lo);
    if (c >= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) return std::numeric_limits<int32_t>::max();
    if (c <= static_cast<int64_t>(std::numeric_limits<int32_t>::min())) return std::numeric_limits<int32_t>::min();
    return static_cast<int32_t>(c);
}

inline float dist_from_S_2b(int32_t S_lo, int32_t qq2_lo, float step_lo) noexcept {
    const float h = step_lo * 0.5f;
    return (h * h) * static_cast<float>(qq2_lo + 4 * S_lo);
}

inline float dist_from_S_pair(int32_t S_hi, int32_t S_lo, int32_t qq2_hi, int32_t qq2_lo, float step_hi,
                              float step_lo) noexcept {
    const float h_hi = step_hi * 0.5f;
    const float h_lo = step_lo * 0.5f;
    return (h_hi * h_hi) * static_cast<float>(qq2_hi + 4 * S_hi) +
           (h_lo * h_lo) * static_cast<float>(qq2_lo + 4 * S_lo);
}

inline float dist_from_S_comb(int32_t S_comb, int64_t qconst_comb, float step_hi, float step_lo) noexcept {
    const float h_max = std::max(step_hi, step_lo) * 0.5f;
    const double scale = (static_cast<double>(h_max) * static_cast<double>(h_max)) / 1024.0;
    return static_cast<float>(scale * static_cast<double>(qconst_comb + 4LL * static_cast<int64_t>(S_comb)));
}

// ---------------------------------------------------------------------------
// 2-bit global-scale codebook training, encoding, and decoding.
// ---------------------------------------------------------------------------
struct Codebook2b {
    float step = 0.f;
    std::vector<float> lo; // d_lo entries
    float sigma_ratio = 0.f;
};

inline Codebook2b train_2b(const float* x, size_t n, int d, size_t row_stride = 0, int col_offset = 0) {
    Codebook2b cb;
    cb.lo.assign(static_cast<size_t>(std::max(0, d)), 0.f);
    if (n == 0 || d <= 0) return cb;
    const size_t rs = (row_stride > 0) ? row_stride : static_cast<size_t>(d);
    std::vector<double> mean(static_cast<size_t>(d), 0.0), var(static_cast<size_t>(d), 0.0);
    for (size_t i = 0; i < n; ++i) {
        const float* xi = x + i * rs + col_offset;
        for (int j = 0; j < d; ++j) mean[static_cast<size_t>(j)] += xi[j];
    }
    for (int j = 0; j < d; ++j) mean[static_cast<size_t>(j)] /= static_cast<double>(n);
    for (size_t i = 0; i < n; ++i) {
        const float* xi = x + i * rs + col_offset;
        for (int j = 0; j < d; ++j) {
            const double t = xi[j] - mean[static_cast<size_t>(j)];
            var[static_cast<size_t>(j)] += t * t;
        }
    }
    double pool = 0.0;
    for (int j = 0; j < d; ++j) {
        pool += var[static_cast<size_t>(j)];
        var[static_cast<size_t>(j)] = std::sqrt(var[static_cast<size_t>(j)] / static_cast<double>(n));
    }
    const double sigma = std::sqrt(pool / (static_cast<double>(n) * d));
    std::vector<double> sd(var);
    std::sort(sd.begin(), sd.end());
    const double med = sd[sd.size() / 2];
    cb.sigma_ratio = (med > 0.0) ? static_cast<float>(sd.back() / med) : 0.f;

    static const double kClip[8] = {0.8, 1.0, 1.2, 1.5, 1.8, 2.1, 2.5, 3.0};
    double best_mse = -1.0;
    float best_step = 0.f;
    for (int g = 0; g < 8; ++g) {
        const float step_g = static_cast<float>(kClip[g] * sigma / 1.5);
        if (!(step_g > 0.f)) continue;
        const float inv_g = 1.f / step_g;
        const float off_g = 1.5f * step_g;
        double mse = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const float* xi = x + i * rs + col_offset;
            for (int j = 0; j < d; ++j) {
                const float diff = (xi[j] - static_cast<float>(mean[static_cast<size_t>(j)])) + off_g;
                float c = std::floor(diff * inv_g + 0.5f);
                c = std::min(3.f, std::max(0.f, c));
                const float err = diff - step_g * c;
                mse += static_cast<double>(err) * static_cast<double>(err);
            }
        }
        if (best_mse < 0.0 || mse < best_mse) {
            best_mse = mse;
            best_step = step_g;
        }
    }
    cb.step = best_step;
    for (int j = 0; j < d; ++j) {
        cb.lo[static_cast<size_t>(j)] = static_cast<float>(mean[static_cast<size_t>(j)] - 1.5 * best_step);
    }
    return cb;
}

inline void encode_2b(const float* x, const float* lo_p, float step, int d, uint8_t* rec, int out_bytes) {
    std::memset(rec, 0, static_cast<size_t>(out_bytes));
    if (step <= 0.f || d <= 0) return;
    const float inv = 1.f / step;
    for (int j = 0; j < d; ++j) {
        float c = std::floor((x[j] - lo_p[j]) * inv + 0.5f);
        c = std::min(3.f, std::max(0.f, c));
        rec[j >> 2] |= static_cast<uint8_t>(static_cast<unsigned>(c) << ((j & 3) * 2));
    }
}

inline void decode_2b(const uint8_t* rec, const float* lo_p, float step, int d, float* out) {
    for (int j = 0; j < d; ++j) {
        const int c = (rec[j >> 2] >> ((j & 3) * 2)) & 3;
        out[j] = lo_p[j] + step * static_cast<float>(c);
    }
}

inline void encode_42(const float* x, const LayoutSpec& sp, const float* lo_all, float step_hi, float step_lo,
                      uint8_t* rec) {
    if (sp.hi_bytes > 0) {
        sq4u::encode(x, lo_all, step_hi, sp.d_hi, rec, sp.hi_bytes);
    }
    if (sp.lo_bytes > 0) {
        encode_2b(x + sp.d_hi, lo_all + sp.d_hi, step_lo, sp.d_lo, rec + sp.hi_bytes, sp.lo_bytes);
    }
}

inline void decode_42(const uint8_t* rec, const LayoutSpec& sp, const float* lo_all, float step_hi, float step_lo,
                      float* out) {
    for (int j = 0; j < sp.d_hi; ++j) {
        const int c = (rec[j >> 1] >> ((j & 1) * 4)) & 15;
        out[j] = lo_all[j] + step_hi * static_cast<float>(c);
    }
    if (sp.d_lo > 0) {
        decode_2b(rec + sp.hi_bytes, lo_all + sp.d_hi, step_lo, sp.d_lo, out + sp.d_hi);
    }
}

// ---------------------------------------------------------------------------
// 2-bit query preparation and permutation.
// ---------------------------------------------------------------------------
inline void permute_query_2b(const int8_t* qq, int d, int nbytes, int8_t* qperm) {
    AF_ASSUME(nbytes > 0 && (nbytes & 15) == 0);
    for (int o = 0; o < nbytes;) {
#if defined(__AVX512BW__)
        const int w = (nbytes - o >= 64) ? 64 : (nbytes - o >= 32) ? 32 : 16;
#else
        const int w = (nbytes - o >= 32) ? 32 : 16;
#endif
        int8_t* dst = qperm + 4 * o;
        for (int i = 0; i < w; ++i) {
            const int base = 4 * (o + i);
            dst[i] = (base + 0 < d) ? qq[base + 0] : int8_t(0);
            dst[w + i] = (base + 1 < d) ? qq[base + 1] : int8_t(0);
            dst[2 * w + i] = (base + 2 < d) ? qq[base + 2] : int8_t(0);
            dst[3 * w + i] = (base + 3 < d) ? qq[base + 3] : int8_t(0);
        }
        o += w;
    }
}

inline void prepare_query_2b(const float* q_rot, int d, const float* lo, float step, int nbytes, int8_t* qq_nat,
                             int8_t* qperm, int32_t* qq2) {
    const float safe_step = (step > 0.f) ? step : 1.f;
    const float k = 2.f / safe_step;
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
    for (int j = 0; j < d; ++j) {
        float v = std::floor((q_rot[j] - lo[j]) * k + 0.5f);
        v = std::min(124.f, std::max(-124.f, v));
        const int8_t iv = static_cast<int8_t>(static_cast<int>(v));
        qq[j] = iv;
        s2 += static_cast<int32_t>(iv) * static_cast<int32_t>(iv);
    }
    permute_query_2b(qq, d, nbytes, qperm);
    *qq2 = s2;
}

inline void prepare_query_42(const float* q_rot, const LayoutSpec& sp, const float* lo_all, float step_hi,
                             float step_lo, int8_t* qq_nat_all, int8_t* qperm_all, int32_t* qq2_hi, int32_t* qq2_lo) {
    if (sp.d_hi > 0) {
        sq4u::prepare_query(q_rot, sp.d_hi, lo_all, step_hi, sp.hi_bytes, qq_nat_all, qperm_all, qq2_hi);
    } else if (qq2_hi) {
        *qq2_hi = 0;
    }
    if (sp.d_lo > 0) {
        prepare_query_2b(q_rot + sp.d_hi, sp.d_lo, lo_all + sp.d_hi, step_lo, sp.lo_bytes,
                         qq_nat_all ? (qq_nat_all + sp.d_hi) : nullptr, qperm_all + sp.qperm_hi_bytes(), qq2_lo);
    } else if (qq2_lo) {
        *qq2_lo = 0;
    }
}

// ---------------------------------------------------------------------------
// Scalar references & SIMD 2-bit kernels (strict bit-for-bit parity).
// ---------------------------------------------------------------------------
inline int32_t S2u_ref(const uint8_t* rec, const int8_t* qq, int d) noexcept {
    int32_t S = 0;
    for (int j = 0; j < d; ++j) {
        const int c = (rec[j >> 2] >> ((j & 3) * 2)) & 3;
        S += c * (c - static_cast<int>(qq[j]));
    }
    return S;
}

inline int32_t S2u_kernel(const uint8_t* rec, const int8_t* qperm, int nbytes) noexcept {
    AF_ASSUME(nbytes > 0 && (nbytes & 15) == 0);
#if defined(__AVX512BW__)
    const __m512i m03_5 = _mm512_set1_epi8(0x03);
#if !defined(__AVX512VNNI__)
    const __m512i ones5 = _mm512_set1_epi16(1);
#endif
    __m512i acc5 = _mm512_setzero_si512();
    int o = 0;
    for (; o + 64 <= nbytes; o += 64) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(rec + o));
        const __m512i c0 = _mm512_and_si512(v, m03_5);
        const __m512i c1 = _mm512_and_si512(_mm512_srli_epi16(v, 2), m03_5);
        const __m512i c2 = _mm512_and_si512(_mm512_srli_epi16(v, 4), m03_5);
        const __m512i c3 = _mm512_and_si512(_mm512_srli_epi16(v, 6), m03_5);
        const int8_t* qp = qperm + 4 * o;
        const __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const void*>(qp));
        const __m512i q1 = _mm512_loadu_si512(reinterpret_cast<const void*>(qp + 64));
        const __m512i q2 = _mm512_loadu_si512(reinterpret_cast<const void*>(qp + 128));
        const __m512i q3 = _mm512_loadu_si512(reinterpret_cast<const void*>(qp + 192));
#if defined(__AVX512VNNI__)
        acc5 = _mm512_dpbusd_epi32(acc5, c0, _mm512_sub_epi8(c0, q0));
        acc5 = _mm512_dpbusd_epi32(acc5, c1, _mm512_sub_epi8(c1, q1));
        acc5 = _mm512_dpbusd_epi32(acc5, c2, _mm512_sub_epi8(c2, q2));
        acc5 = _mm512_dpbusd_epi32(acc5, c3, _mm512_sub_epi8(c3, q3));
#else
        const __m512i p01 = _mm512_add_epi16(_mm512_maddubs_epi16(c0, _mm512_sub_epi8(c0, q0)),
                                             _mm512_maddubs_epi16(c1, _mm512_sub_epi8(c1, q1)));
        const __m512i p23 = _mm512_add_epi16(_mm512_maddubs_epi16(c2, _mm512_sub_epi8(c2, q2)),
                                             _mm512_maddubs_epi16(c3, _mm512_sub_epi8(c3, q3)));
        acc5 = _mm512_add_epi32(acc5, _mm512_madd_epi16(_mm512_add_epi16(p01, p23), ones5));
#endif
    }
    int32_t S = (o > 0) ? _mm512_reduce_add_epi32(acc5) : 0;
    if (o + 32 <= nbytes) {
        const __m256i m03 = _mm256_set1_epi8(0x03);
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rec + o));
        const __m256i c0 = _mm256_and_si256(v, m03);
        const __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(v, 2), m03);
        const __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(v, 4), m03);
        const __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(v, 6), m03);
        const int8_t* qp = qperm + 4 * o;
        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp));
        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 32));
        const __m256i q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 64));
        const __m256i q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 96));
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        __m256i a = _mm256_dpbusd_epi32(_mm256_setzero_si256(), c0, _mm256_sub_epi8(c0, q0));
        a = _mm256_dpbusd_epi32(a, c1, _mm256_sub_epi8(c1, q1));
        a = _mm256_dpbusd_epi32(a, c2, _mm256_sub_epi8(c2, q2));
        a = _mm256_dpbusd_epi32(a, c3, _mm256_sub_epi8(c3, q3));
        S += ArcFlare::hsum_i32_avx2(a);
#else
        const __m256i p01 = _mm256_add_epi16(_mm256_maddubs_epi16(c0, _mm256_sub_epi8(c0, q0)),
                                             _mm256_maddubs_epi16(c1, _mm256_sub_epi8(c1, q1)));
        const __m256i p23 = _mm256_add_epi16(_mm256_maddubs_epi16(c2, _mm256_sub_epi8(c2, q2)),
                                             _mm256_maddubs_epi16(c3, _mm256_sub_epi8(c3, q3)));
        S += ArcFlare::hsum_i32_avx2(_mm256_madd_epi16(_mm256_add_epi16(p01, p23), _mm256_set1_epi16(1)));
#endif
        o += 32;
    }
    if (o < nbytes) {
        const __m128i m03 = _mm_set1_epi8(0x03);
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rec + o));
        const __m128i c0 = _mm_and_si128(v, m03);
        const __m128i c1 = _mm_and_si128(_mm_srli_epi16(v, 2), m03);
        const __m128i c2 = _mm_and_si128(_mm_srli_epi16(v, 4), m03);
        const __m128i c3 = _mm_and_si128(_mm_srli_epi16(v, 6), m03);
        const int8_t* qp = qperm + 4 * o;
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + 16));
        const __m128i q2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + 32));
        const __m128i q3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + 48));
        const __m128i p01 =
            _mm_add_epi16(_mm_maddubs_epi16(c0, _mm_sub_epi8(c0, q0)), _mm_maddubs_epi16(c1, _mm_sub_epi8(c1, q1)));
        const __m128i p23 =
            _mm_add_epi16(_mm_maddubs_epi16(c2, _mm_sub_epi8(c2, q2)), _mm_maddubs_epi16(c3, _mm_sub_epi8(c3, q3)));
        const __m128i p = _mm_madd_epi16(_mm_add_epi16(p01, p23), _mm_set1_epi16(1));
        S += ArcFlare::hsum_i32_avx2(_mm256_zextsi128_si256(p));
    }
    return S;
#elif defined(__AVX2__)
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    int o = 0;
    for (; o + 32 <= nbytes; o += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rec + o));
        const __m256i c0 = _mm256_and_si256(v, m03);
        const __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(v, 2), m03);
        const __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(v, 4), m03);
        const __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(v, 6), m03);
        const int8_t* qp = qperm + 4 * o;
        const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp));
        const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 32));
        const __m256i q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 64));
        const __m256i q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qp + 96));
        const __m256i p01 = _mm256_add_epi16(_mm256_maddubs_epi16(c0, _mm256_sub_epi8(c0, q0)),
                                             _mm256_maddubs_epi16(c1, _mm256_sub_epi8(c1, q1)));
        const __m256i p23 = _mm256_add_epi16(_mm256_maddubs_epi16(c2, _mm256_sub_epi8(c2, q2)),
                                             _mm256_maddubs_epi16(c3, _mm256_sub_epi8(c3, q3)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_add_epi16(p01, p23), ones));
    }
    if (o < nbytes) {
        const __m128i m = _mm_set1_epi8(0x03);
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rec + o));
        const __m128i c0 = _mm_and_si128(v, m);
        const __m128i c1 = _mm_and_si128(_mm_srli_epi16(v, 2), m);
        const __m128i c2 = _mm_and_si128(_mm_srli_epi16(v, 4), m);
        const __m128i c3 = _mm_and_si128(_mm_srli_epi16(v, 6), m);
        const int8_t* qp = qperm + 4 * o;
        const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
        const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + 16));
        const __m128i q2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + 32));
        const __m128i q3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp + 48));
        const __m128i p01 =
            _mm_add_epi16(_mm_maddubs_epi16(c0, _mm_sub_epi8(c0, q0)), _mm_maddubs_epi16(c1, _mm_sub_epi8(c1, q1)));
        const __m128i p23 =
            _mm_add_epi16(_mm_maddubs_epi16(c2, _mm_sub_epi8(c2, q2)), _mm_maddubs_epi16(c3, _mm_sub_epi8(c3, q3)));
        const __m128i p = _mm_madd_epi16(_mm_add_epi16(p01, p23), _mm_set1_epi16(1));
        acc = _mm256_add_epi32(acc, _mm256_zextsi128_si256(p));
    }
    return ArcFlare::hsum_i32_avx2(acc);
#else
    int32_t S = 0;
    for (int o = 0; o < nbytes;) {
        const int w = (nbytes - o >= 32) ? 32 : 16;
        const int8_t* qp = qperm + 4 * o;
        for (int i = 0; i < w; ++i) {
            const uint8_t b = rec[o + i];
            const int c0 = b & 3;
            const int c1 = (b >> 2) & 3;
            const int c2 = (b >> 4) & 3;
            const int c3 = (b >> 6) & 3;
            S += c0 * (c0 - static_cast<int>(qp[i]));
            S += c1 * (c1 - static_cast<int>(qp[w + i]));
            S += c2 * (c2 - static_cast<int>(qp[2 * w + i]));
            S += c3 * (c3 - static_cast<int>(qp[3 * w + i]));
        }
        o += w;
    }
    return S;
#endif
}

inline void S2u_4x_kernel(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3,
                          const int8_t* qperm, int nbytes, int32_t out4[4]) noexcept {
    out4[0] = S2u_kernel(p0, qperm, nbytes);
    out4[1] = S2u_kernel(p1, qperm, nbytes);
    out4[2] = S2u_kernel(p2, qperm, nbytes);
    out4[3] = S2u_kernel(p3, qperm, nbytes);
}

inline int32_t S42u_kernel_q10(const uint8_t* rec, const int8_t* qperm, const LayoutSpec& sp, int32_t w_hi,
                               int32_t w_lo) noexcept {
    if (sp.d_hi == 0) return S2u_kernel(rec, qperm, sp.lo_bytes);
    if (sp.d_lo == 0) return sq4u::S_kernel(rec, qperm, sp.hi_bytes);
    const int32_t s_hi = sq4u::S_kernel(rec, qperm, sp.hi_bytes);
    const int32_t s_lo = S2u_kernel(rec + sp.hi_bytes, qperm + sp.qperm_hi_bytes(), sp.lo_bytes);
    return combine_q10(s_hi, s_lo, w_hi, w_lo);
}

// ---------------------------------------------------------------------------
// Tagged footer metadata stored at the tail of ArcFlareIndex::sq4u_lo_ ONLY
// for non-Uniform4b layouts (Compact2b / Mixed42b). Uniform4b leaves
// sq4u_lo_ completely untouched. Automatic RAII cleanup with clearSQ4U().
// ---------------------------------------------------------------------------
inline constexpr uint32_t kSq42uFooterMagic = 0x53513432u; // 'SQ42'
inline constexpr size_t kSq42uFooterFloats = 8;

struct Sq42uMeta {
    Sq4uLayout layout = Sq4uLayout::Uniform4b;
    int d_hi = 0;
    int d_lo = 0;
    float step_hi = 0.f;
    float step_lo = 0.f;
    int32_t w_hi_q10 = 1024;
    int32_t w_lo_q10 = 0;

    constexpr bool is_uniform4b() const noexcept { return layout == Sq4uLayout::Uniform4b; }
    constexpr LayoutSpec spec() const noexcept { return make_spec(layout, d_hi, d_lo); }
};

inline uint32_t footer_checksum(uint32_t layout_u, uint32_t d_hi_u, uint32_t d_lo_u, uint32_t step_lo_bits,
                                uint32_t w_hi_u, uint32_t w_lo_u) noexcept {
    uint32_t h = kSq42uFooterMagic ^ (layout_u * 0x9E3779B1u);
    h ^= (d_hi_u * 0x85EBCA77u) + (d_lo_u * 0xC2B2AE3Du);
    h ^= (step_lo_bits * 0x27D4EB2Fu);
    h ^= (w_hi_u << 16) ^ w_lo_u;
    return h;
}

inline void append_meta_footer(std::vector<float>& lo_vec, const Sq42uMeta& m) {
    if (m.is_uniform4b()) return;
    const uint32_t layout_u = static_cast<uint32_t>(m.layout);
    const uint32_t d_hi_u = static_cast<uint32_t>(m.d_hi);
    const uint32_t d_lo_u = static_cast<uint32_t>(m.d_lo);
    uint32_t step_lo_bits = 0;
    std::memcpy(&step_lo_bits, &m.step_lo, 4);
    const uint32_t w_hi_u = static_cast<uint32_t>(m.w_hi_q10);
    const uint32_t w_lo_u = static_cast<uint32_t>(m.w_lo_q10);
    const uint32_t csum = footer_checksum(layout_u, d_hi_u, d_lo_u, step_lo_bits, w_hi_u, w_lo_u);

    const uint32_t words[kSq42uFooterFloats] = {
        kSq42uFooterMagic, layout_u, d_hi_u, d_lo_u, step_lo_bits, w_hi_u, w_lo_u, csum,
    };
    const size_t base = lo_vec.size();
    lo_vec.resize(base + kSq42uFooterFloats);
    std::memcpy(lo_vec.data() + base, words, sizeof(words));
}

inline Sq42uMeta read_meta(const std::vector<float>& lo_vec, int sq4u_dim, float sq4u_step, int sq4u_stride) noexcept {
    Sq42uMeta m;
    m.layout = Sq4uLayout::Uniform4b;
    m.d_hi = sq4u_dim;
    m.d_lo = 0;
    m.step_hi = sq4u_step;
    m.step_lo = 0.f;
    m.w_hi_q10 = 1024;
    m.w_lo_q10 = 0;
    if (sq4u_dim > 0 && lo_vec.size() == static_cast<size_t>(sq4u_dim) + kSq42uFooterFloats) {
        uint32_t words[kSq42uFooterFloats];
        std::memcpy(words, lo_vec.data() + static_cast<size_t>(sq4u_dim), sizeof(words));
        if (words[0] == kSq42uFooterMagic &&
            words[7] == footer_checksum(words[1], words[2], words[3], words[4], words[5], words[6])) {
            const Sq4uLayout lay = static_cast<Sq4uLayout>(words[1]);
            const int d_hi = static_cast<int>(words[2]);
            const int d_lo = static_cast<int>(words[3]);
            const LayoutSpec sp = make_spec(lay, d_hi, d_lo);
            if ((lay == Sq4uLayout::Compact2b || lay == Sq4uLayout::Mixed42b) && d_hi >= 0 && d_lo >= 0 &&
                sp.udim() == sq4u_dim && sp.stride == sq4u_stride) {
                float step_lo = 0.f;
                std::memcpy(&step_lo, &words[4], 4);
                m.layout = lay;
                m.d_hi = d_hi;
                m.d_lo = d_lo;
                m.step_hi = (d_hi > 0) ? sq4u_step : 0.f;
                m.step_lo = step_lo;
                m.w_hi_q10 = static_cast<int32_t>(words[5]);
                m.w_lo_q10 = static_cast<int32_t>(words[6]);
            }
        }
    }
    return m;
}

// Thread-local scoped build selector so callers/tests can invoke existing
// ArcFlareIndex::buildSQ4U(...) signature with Compact2b / Mixed42b / Auto
// until Index.hpp adds an explicit layout parameter.
inline Sq4uLayout& pending_build_layout_ref() noexcept {
    thread_local Sq4uLayout g_layout = Sq4uLayout::Uniform4b;
    return g_layout;
}

struct ScopedBuildLayout {
    Sq4uLayout prev;
    explicit ScopedBuildLayout(Sq4uLayout layout) noexcept : prev(pending_build_layout_ref()) {
        pending_build_layout_ref() = layout;
    }
    ~ScopedBuildLayout() noexcept { pending_build_layout_ref() = prev; }
    ScopedBuildLayout(const ScopedBuildLayout&) = delete;
    ScopedBuildLayout& operator=(const ScopedBuildLayout&) = delete;
};

constexpr const char* kernel_isa() noexcept {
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

} // namespace ArcFlare::sq42u
