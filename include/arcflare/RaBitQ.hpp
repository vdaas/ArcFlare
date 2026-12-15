// include/arcflare/RaBitQ.hpp
// Extended 1-bit & 2-bit RaBitQ FastScan quantizer, MutableSymBlock32
// (32-neighbor transposed FastScan block with O(1) delete & O(D/8) insert),
// High-D PDX vertical early-exit block, and 2-generation QuantizerRing.
#pragma once

#include "arcflare/AlignedAlloc.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#if defined(__AVX2__) || defined(__AVX512F__)
#  include <immintrin.h>
#endif

namespace ArcFlare::rabitq {

inline const char* kernel_isa() noexcept {
#if defined(__AVX512F__)
    return "avx512";
#elif defined(__AVX2__)
    return "avx2";
#else
    return "scalar";
#endif
}

struct QuantMeta {
    float f_add     = 0.0f;  // ||x_c||^2
    float f_rescale = 0.0f;  // norm_x / (cos_xo * norm_o)
    float f_qbias   = 0.0f;  // multiplier for sum(q_c)
    float err_bound = 0.0f;  // Cauchy-Schwarz error factor: |ip - est_ip| <= err_bound * ||q_c||
};

struct QueryPrep {
    float              q_norm_sq = 0.0f;
    float              q_norm    = 0.0f;
    float              q_sum     = 0.0f;
    float              q_scale   = 0.0f;
    float              q_lo      = 0.0f;
    int                d_pad     = 0;
    int                bits      = 2;
    std::vector<float> q_centered;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> lut;  // [n_groups * 16] uint8 LUT for FastScan
};

inline void prepare_query(const float* q_rot, const float* centroid, int d_pad, int bits, QueryPrep& qp) {
    qp.d_pad = d_pad;
    qp.bits = bits;
    qp.q_centered.resize(static_cast<size_t>(d_pad));
    double nsq = 0.0, qsum = 0.0;
    float qmin = std::numeric_limits<float>::max();
    float qmax = std::numeric_limits<float>::lowest();
    int d = 0;
#if defined(__AVX512F__)
    if (d_pad >= 16) {
        __m512 vmin = _mm512_set1_ps(qmin);
        __m512 vmax = _mm512_set1_ps(qmax);
        __m512d vnsq = _mm512_setzero_pd();
        __m512d vqsm = _mm512_setzero_pd();
        for (; d + 16 <= d_pad; d += 16) {
            __m512 v = _mm512_loadu_ps(q_rot + d);
            if (centroid) v = _mm512_sub_ps(v, _mm512_loadu_ps(centroid + d));
            _mm512_storeu_ps(qp.q_centered.data() + d, v);
            vmin = _mm512_min_ps(vmin, v);
            vmax = _mm512_max_ps(vmax, v);
            const __m512d vd0 = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
            const __m512d vd1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1));
            vnsq = _mm512_add_pd(vnsq, _mm512_add_pd(_mm512_mul_pd(vd0, vd0), _mm512_mul_pd(vd1, vd1)));
            vqsm = _mm512_add_pd(vqsm, _mm512_add_pd(vd0, vd1));
        }
        qmin = std::min(qmin, _mm512_reduce_min_ps(vmin));
        qmax = std::max(qmax, _mm512_reduce_max_ps(vmax));
        nsq += _mm512_reduce_add_pd(vnsq);
        qsum += _mm512_reduce_add_pd(vqsm);
    }
#elif defined(__AVX2__)
    if (d_pad >= 8) {
        __m256 vmin = _mm256_set1_ps(qmin);
        __m256 vmax = _mm256_set1_ps(qmax);
        __m256d vnsq = _mm256_setzero_pd();
        __m256d vqsm = _mm256_setzero_pd();
        for (; d + 8 <= d_pad; d += 8) {
            __m256 v = _mm256_loadu_ps(q_rot + d);
            if (centroid) v = _mm256_sub_ps(v, _mm256_loadu_ps(centroid + d));
            _mm256_storeu_ps(qp.q_centered.data() + d, v);
            vmin = _mm256_min_ps(vmin, v);
            vmax = _mm256_max_ps(vmax, v);
            const __m256d vd0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
            const __m256d vd1 = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
            vnsq = _mm256_add_pd(vnsq, _mm256_add_pd(_mm256_mul_pd(vd0, vd0), _mm256_mul_pd(vd1, vd1)));
            vqsm = _mm256_add_pd(vqsm, _mm256_add_pd(vd0, vd1));
        }
        alignas(32) float mn8[8], mx8[8];
        alignas(32) double d4[4];
        _mm256_store_ps(mn8, vmin);
        _mm256_store_ps(mx8, vmax);
        for (int i = 0; i < 8; ++i) {
            if (mn8[i] < qmin) qmin = mn8[i];
            if (mx8[i] > qmax) qmax = mx8[i];
        }
        _mm256_store_pd(d4, vnsq);
        nsq += d4[0] + d4[1] + d4[2] + d4[3];
        _mm256_store_pd(d4, vqsm);
        qsum += d4[0] + d4[1] + d4[2] + d4[3];
    }
#endif
    for (; d < d_pad; ++d) {
        const float v = q_rot[d] - (centroid ? centroid[d] : 0.0f);
        qp.q_centered[static_cast<size_t>(d)] = v;
        nsq += static_cast<double>(v) * v;
        qsum += static_cast<double>(v);
        if (v < qmin) qmin = v;
        if (v > qmax) qmax = v;
    }
    qp.q_norm_sq = static_cast<float>(nsq);
    qp.q_norm = static_cast<float>(std::sqrt(nsq));
    qp.q_sum = static_cast<float>(qsum);

    // Build 16-entry uint8 LUT per 4-dim group (bits==1) or 2-dim group (bits==2)
    // Quantize each group's sum globally so the total sum across all groups fits in uint16/int32.
    const float span = std::max(qmax - qmin, 1e-8f);
    // Max contribution per group: for bits==1 (4 dims, each 0 or 1), max sum is 4*qmax;
    // for bits==2 (2 dims, each 0..3), max sum is 6*qmax.
    // Keep LUT entries in [0, 255] via per-query global scale on shifted q_c - q_lo:
    qp.q_lo = qmin;
    const float max_g = (bits == 1) ? (4.0f * span) : (6.0f * span);
    qp.q_scale = max_g / 255.0f;
    const float inv_s = (qp.q_scale > 0.0f) ? (1.0f / qp.q_scale) : 0.0f;

    const int grp_dims = (bits == 1) ? 4 : 2;
    const int n_groups = (d_pad + grp_dims - 1) / grp_dims;
    qp.lut.assign(static_cast<size_t>(n_groups) * 16, uint8_t(0));
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* gl = qp.lut.data() + static_cast<size_t>(g) * 16;
        const int base = g * grp_dims;
        if (bits == 1) {
            float w[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < 4; ++k) {
                if (base + k < d_pad) w[k] = qp.q_centered[static_cast<size_t>(base + k)] - qp.q_lo;
            }
            for (int nib = 0; nib < 16; ++nib) {
                float s = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    if ((nib >> k) & 1) s += w[k];
                }
                const int qi = static_cast<int>(std::lround(s * inv_s));
                gl[nib] = static_cast<uint8_t>(std::clamp(qi, 0, 255));
            }
        } else {
            float w0 = (base < d_pad) ? (qp.q_centered[static_cast<size_t>(base)] - qp.q_lo) : 0.0f;
            float w1 = (base + 1 < d_pad) ? (qp.q_centered[static_cast<size_t>(base + 1)] - qp.q_lo) : 0.0f;
            for (int nib = 0; nib < 16; ++nib) {
                const int c0 = nib & 3;
                const int c1 = (nib >> 2) & 3;
                const float s = static_cast<float>(c0) * w0 + static_cast<float>(c1) * w1;
                const int qi = static_cast<int>(std::lround(s * inv_s));
                gl[nib] = static_cast<uint8_t>(std::clamp(qi, 0, 255));
            }
        }
    }
}

inline void encode_vector(const float* x_rot, const float* centroid, int d_pad, int bits,
                          uint8_t* out_code, QuantMeta& meta) {
    const int code_bytes = (bits == 1) ? ((d_pad + 7) / 8) : ((d_pad + 3) / 4);
    std::memset(out_code, 0, static_cast<size_t>(code_bytes));
    static thread_local std::vector<float> tl_xc;
    tl_xc.resize(static_cast<size_t>(d_pad));
    float* xc = tl_xc.data();
    double nsq = 0.0;
    int d = 0;
#if defined(__AVX512F__)
    if (d_pad >= 16) {
        __m512d vnsq = _mm512_setzero_pd();
        for (; d + 16 <= d_pad; d += 16) {
            __m512 v = _mm512_loadu_ps(x_rot + d);
            if (centroid) v = _mm512_sub_ps(v, _mm512_loadu_ps(centroid + d));
            _mm512_storeu_ps(xc + d, v);
            const __m512d vd0 = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
            const __m512d vd1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1));
            vnsq = _mm512_add_pd(vnsq, _mm512_add_pd(_mm512_mul_pd(vd0, vd0), _mm512_mul_pd(vd1, vd1)));
        }
        nsq += _mm512_reduce_add_pd(vnsq);
    }
#elif defined(__AVX2__)
    if (d_pad >= 8) {
        __m256d vnsq = _mm256_setzero_pd();
        for (; d + 8 <= d_pad; d += 8) {
            __m256 v = _mm256_loadu_ps(x_rot + d);
            if (centroid) v = _mm256_sub_ps(v, _mm256_loadu_ps(centroid + d));
            _mm256_storeu_ps(xc + d, v);
            const __m256d vd0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
            const __m256d vd1 = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
            vnsq = _mm256_add_pd(vnsq, _mm256_add_pd(_mm256_mul_pd(vd0, vd0), _mm256_mul_pd(vd1, vd1)));
        }
        alignas(32) double d4[4];
        _mm256_store_pd(d4, vnsq);
        nsq += d4[0] + d4[1] + d4[2] + d4[3];
    }
#endif
    for (; d < d_pad; ++d) {
        const float v = x_rot[d] - (centroid ? centroid[d] : 0.0f);
        xc[static_cast<size_t>(d)] = v;
        nsq += static_cast<double>(v) * v;
    }
    const double norm_x = std::sqrt(nsq);
    meta.f_add = static_cast<float>(nsq);
    if (norm_x < 1e-12) {
        meta.f_rescale = 0.0f;
        meta.f_qbias = 0.0f;
        meta.err_bound = 0.0f;
        return;
    }

    if (bits == 1) {
        double ip_xo = 0.0;
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d_pad));
        int dd = 0;
#if defined(__AVX512F__)
        const __m512 vzero = _mm512_setzero_ps();
        const __m512 vmask_sign = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
        __m512 vabs = _mm512_setzero_ps();
        for (; dd + 16 <= d_pad; dd += 16) {
            const __m512 v = _mm512_loadu_ps(xc + dd);
            const __mmask16 m = _mm512_cmp_ps_mask(v, vzero, _CMP_GE_OQ);
            const uint16_t bits16 = static_cast<uint16_t>(m);
            out_code[dd >> 3]       = static_cast<uint8_t>(bits16 & 0xFFu);
            out_code[(dd >> 3) + 1] = static_cast<uint8_t>(bits16 >> 8);
            vabs = _mm512_add_ps(vabs, _mm512_and_ps(v, vmask_sign));
        }
        ip_xo += static_cast<double>(_mm512_reduce_add_ps(vabs)) * inv_sqrt_d;
#elif defined(__AVX2__)
        const __m256 vzero = _mm256_setzero_ps();
        const __m256 vmask_sign = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 vabs = _mm256_setzero_ps();
        for (; dd + 8 <= d_pad; dd += 8) {
            const __m256 v = _mm256_loadu_ps(xc + dd);
            const __m256 ge = _mm256_cmp_ps(v, vzero, _CMP_GE_OQ);
            out_code[dd >> 3] = static_cast<uint8_t>(_mm256_movemask_ps(ge));
            vabs = _mm256_add_ps(vabs, _mm256_and_ps(v, vmask_sign));
        }
        alignas(32) float a8[8];
        _mm256_store_ps(a8, vabs);
        ip_xo += static_cast<double>(a8[0] + a8[1] + a8[2] + a8[3] + a8[4] + a8[5] + a8[6] + a8[7]) * inv_sqrt_d;
#endif
        for (; dd < d_pad; ++dd) {
            const int b = (xc[static_cast<size_t>(dd)] >= 0.0f) ? 1 : 0;
            if (b) {
                out_code[dd >> 3] |= static_cast<uint8_t>(1u << (dd & 7));
                ip_xo += static_cast<double>(xc[static_cast<size_t>(dd)]) * inv_sqrt_d;
            } else {
                ip_xo -= static_cast<double>(xc[static_cast<size_t>(dd)]) * inv_sqrt_d;
            }
        }
        const double cos_xo = std::max(ip_xo / norm_x, 1e-6);
        const double scale = norm_x / (cos_xo * std::sqrt(static_cast<double>(d_pad)));
        meta.f_rescale = static_cast<float>(2.0 * scale);
        meta.f_qbias   = static_cast<float>(-scale);
        meta.err_bound = static_cast<float>(norm_x * std::sqrt(std::max(0.0, 1.0 - cos_xo * cos_xo)) / cos_xo);
    } else {
        // 2-bit symmetric uniform quantization on x_c / norm_x: levels {-3, -1, +1, +3} -> c in {0, 1, 2, 3}
        // Choose clip grid for best cosine similarity between x_c and o_bar.
        const double inv_norm = 1.0 / norm_x;
        double best_cos = -1.0;
        double best_norm_o = 1.0;
        static thread_local std::vector<uint8_t> tl_best_c, tl_cand;
        tl_best_c.assign(static_cast<size_t>(d_pad), 0);
        tl_cand.resize(static_cast<size_t>(d_pad));
        std::vector<uint8_t>& best_c = tl_best_c;
        std::vector<uint8_t>& cand = tl_cand;
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d_pad));
        for (double mult : {1.5, 2.0, 2.5, 3.0, 3.5}) {
            const double step = mult * inv_sqrt_d;
            double ip = 0.0, ono = 0.0;
            for (int dd = 0; dd < d_pad; ++dd) {
                const double xn = xc[static_cast<size_t>(dd)] * inv_norm;
                int c = static_cast<int>(std::floor(xn / step + 2.0));
                c = std::clamp(c, 0, 3);
                cand[static_cast<size_t>(dd)] = static_cast<uint8_t>(c);
                const double o = static_cast<double>(2 * c - 3);
                ip += static_cast<double>(xc[static_cast<size_t>(dd)]) * o;
                ono += o * o;
            }
            const double norm_o = std::sqrt(std::max(ono, 1e-12));
            const double cos_val = (ip / norm_o) * inv_norm;
            if (cos_val > best_cos) {
                best_cos = cos_val;
                best_norm_o = norm_o;
                best_c.swap(cand);
            }
        }
        for (int d = 0; d < d_pad; ++d) {
            out_code[d >> 2] |= static_cast<uint8_t>((best_c[static_cast<size_t>(d)] & 3u) << ((d & 3) * 2));
        }
        const double cos_xo = std::max(best_cos, 1e-6);
        const double scale = norm_x / (cos_xo * best_norm_o);
        meta.f_rescale = static_cast<float>(2.0 * scale);
        meta.f_qbias   = static_cast<float>(-3.0 * scale);
        meta.err_bound = static_cast<float>(norm_x * std::sqrt(std::max(0.0, 1.0 - cos_xo * cos_xo)) / cos_xo);
    }
}

// FastScan 32 packed vectors: blk_data has [n_groups * 16] bytes where byte[g*16 + (s/2)]
// holds nibble(slot=2k) in low 4 bits and nibble(slot=2k+1) in high 4 bits.
inline void fastscan_32(const uint8_t* __restrict__ blk_data,
                        const uint8_t* __restrict__ lut,
                        int n_groups,
                        int32_t out32[32]) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    __m512i acc_lo = _mm512_setzero_si512();
    __m512i acc_hi = _mm512_setzero_si512();
    const __m512i m0F5 = _mm512_set1_epi8(0x0F);
    int g = 0;
    for (; g + 4 <= n_groups; ) {
        const int ge = std::min(n_groups & ~3, g + 256);
        __m512i u16_lo = _mm512_setzero_si512();
        __m512i u16_hi = _mm512_setzero_si512();
        for (; g < ge; g += 4) {
            const __m512i lut512 = _mm512_loadu_si512(reinterpret_cast<const void*>(lut + static_cast<size_t>(g) * 16));
            const __m512i v512   = _mm512_loadu_si512(reinterpret_cast<const void*>(blk_data + static_cast<size_t>(g) * 16));
            const __m512i r_lo   = _mm512_shuffle_epi8(lut512, _mm512_and_si512(v512, m0F5));
            const __m512i r_hi   = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(v512, 4), m0F5));
            u16_lo = _mm512_add_epi16(u16_lo, _mm512_add_epi16(
                _mm512_cvtepu8_epi16(_mm512_castsi512_si256(r_lo)),
                _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(r_lo, 1))));
            u16_hi = _mm512_add_epi16(u16_hi, _mm512_add_epi16(
                _mm512_cvtepu8_epi16(_mm512_castsi512_si256(r_hi)),
                _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(r_hi, 1))));
        }
        acc_lo = _mm512_add_epi32(acc_lo, _mm512_add_epi32(
            _mm512_cvtepu16_epi32(_mm512_castsi512_si256(u16_lo)),
            _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(u16_lo, 1))));
        acc_hi = _mm512_add_epi32(acc_hi, _mm512_add_epi32(
            _mm512_cvtepu16_epi32(_mm512_castsi512_si256(u16_hi)),
            _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(u16_hi, 1))));
    }
    const __m128i m0F = _mm_set1_epi8(0x0F);
    for (; g < n_groups; ++g) {
        const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + static_cast<size_t>(g) * 16));
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_data + static_cast<size_t>(g) * 16));
        const __m128i r_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(v, m0F));
        const __m128i r_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(v, 4), m0F));
        acc_lo = _mm512_add_epi32(acc_lo, _mm512_cvtepu8_epi32(r_lo));
        acc_hi = _mm512_add_epi32(acc_hi, _mm512_cvtepu8_epi32(r_hi));
    }
    const __m512i il0 = _mm512_unpacklo_epi32(acc_lo, acc_hi);
    const __m512i il1 = _mm512_unpackhi_epi32(acc_lo, acc_hi);
    const __m512i s0 = _mm512_permutex2var_epi64(il0, _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0), il1);
    const __m512i s1 = _mm512_permutex2var_epi64(il0, _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4), il1);
    _mm512_storeu_si512(reinterpret_cast<void*>(out32), s0);
    _mm512_storeu_si512(reinterpret_cast<void*>(out32 + 16), s1);
#elif defined(__AVX2__)
    __m256i acc_lo0 = _mm256_setzero_si256();
    __m256i acc_lo1 = _mm256_setzero_si256();
    __m256i acc_hi0 = _mm256_setzero_si256();
    __m256i acc_hi1 = _mm256_setzero_si256();
    const __m256i m0F2 = _mm256_set1_epi8(0x0F);
    int g = 0;
    for (; g + 2 <= n_groups; ) {
        const int ge = std::min(n_groups & ~1, g + 64);
        __m256i u16_lo = _mm256_setzero_si256();
        __m256i u16_hi = _mm256_setzero_si256();
        for (; g < ge; g += 2) {
            const __m256i lut256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut + static_cast<size_t>(g) * 16));
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk_data + static_cast<size_t>(g) * 16));
            const __m256i r_lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(v, m0F2));
            const __m256i r_hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F2));
            u16_lo = _mm256_add_epi16(u16_lo, _mm256_add_epi16(
                _mm256_cvtepu8_epi16(_mm256_castsi256_si128(r_lo)),
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256(r_lo, 1))));
            u16_hi = _mm256_add_epi16(u16_hi, _mm256_add_epi16(
                _mm256_cvtepu8_epi16(_mm256_castsi256_si128(r_hi)),
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256(r_hi, 1))));
        }
        acc_lo0 = _mm256_add_epi32(acc_lo0, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u16_lo)));
        acc_lo1 = _mm256_add_epi32(acc_lo1, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u16_lo, 1)));
        acc_hi0 = _mm256_add_epi32(acc_hi0, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(u16_hi)));
        acc_hi1 = _mm256_add_epi32(acc_hi1, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u16_hi, 1)));
    }
    if (g < n_groups) {
        const __m128i m0F = _mm_set1_epi8(0x0F);
        const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + static_cast<size_t>(g) * 16));
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_data + static_cast<size_t>(g) * 16));
        const __m128i r_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(v, m0F));
        const __m128i r_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(v, 4), m0F));
        acc_lo0 = _mm256_add_epi32(acc_lo0, _mm256_cvtepu8_epi32(r_lo));
        acc_lo1 = _mm256_add_epi32(acc_lo1, _mm256_cvtepu8_epi32(_mm_srli_si128(r_lo, 8)));
        acc_hi0 = _mm256_add_epi32(acc_hi0, _mm256_cvtepu8_epi32(r_hi));
        acc_hi1 = _mm256_add_epi32(acc_hi1, _mm256_cvtepu8_epi32(_mm_srli_si128(r_hi, 8)));
    }
    const __m256i il0_lo = _mm256_unpacklo_epi32(acc_lo0, acc_hi0);
    const __m256i il0_hi = _mm256_unpackhi_epi32(acc_lo0, acc_hi0);
    const __m256i il1_lo = _mm256_unpacklo_epi32(acc_lo1, acc_hi1);
    const __m256i il1_hi = _mm256_unpackhi_epi32(acc_lo1, acc_hi1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out32),      _mm256_permute2x128_si256(il0_lo, il0_hi, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out32 + 8),  _mm256_permute2x128_si256(il0_lo, il0_hi, 0x31));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out32 + 16), _mm256_permute2x128_si256(il1_lo, il1_hi, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out32 + 24), _mm256_permute2x128_si256(il1_lo, il1_hi, 0x31));
#else
    std::memset(out32, 0, 32 * sizeof(int32_t));
    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* gl = lut + static_cast<size_t>(g) * 16;
        const uint8_t* gb = blk_data + static_cast<size_t>(g) * 16;
        for (int i = 0; i < 16; ++i) {
            out32[2 * i]     += gl[gb[i] & 0x0F];
            out32[2 * i + 1] += gl[(gb[i] >> 4) & 0x0F];
        }
    }
#endif
}

// Single-vector RaBitQ distance (also computes exact unbiased inner product without LUT quantization).
inline void dist_single(const uint8_t* code, const QuantMeta& meta, const QueryPrep& qp,
                        float& out_est, float& out_lb) noexcept {
    double dot_qc = 0.0;
    const float* qc = qp.q_centered.data();
    const int d_pad = qp.d_pad;
    if (qp.bits == 1) {
        int d = 0;
#if defined(__AVX512F__)
        __m512 acc = _mm512_setzero_ps();
        for (; d + 16 <= d_pad; d += 16) {
            uint16_t m16;
            std::memcpy(&m16, code + (d >> 3), 2);
            acc = _mm512_mask_add_ps(acc, static_cast<__mmask16>(m16), acc, _mm512_loadu_ps(qc + d));
        }
        dot_qc += static_cast<double>(_mm512_reduce_add_ps(acc));
#elif defined(__AVX2__)
        __m256 acc = _mm256_setzero_ps();
        const __m256i vshift = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        for (; d + 8 <= d_pad; d += 8) {
            const __m256i vm = _mm256_sllv_epi32(_mm256_set1_epi32(static_cast<int>(code[d >> 3])), vshift);
            acc = _mm256_add_ps(acc, _mm256_and_ps(_mm256_loadu_ps(qc + d), _mm256_castsi256_ps(_mm256_srai_epi32(vm, 31))));
        }
        alignas(32) float a8[8];
        _mm256_store_ps(a8, acc);
        dot_qc += static_cast<double>(a8[0] + a8[1] + a8[2] + a8[3] + a8[4] + a8[5] + a8[6] + a8[7]);
#endif
        for (; d < d_pad; ++d) {
            if ((code[d >> 3] >> (d & 7)) & 1u)
                dot_qc += static_cast<double>(qc[d]);
        }
    } else {
        int d = 0;
#if defined(__AVX512F__)
        __m512 acc = _mm512_setzero_ps();
        const __m512i vshifts = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i v3 = _mm512_set1_epi32(3);
        for (; d + 16 <= d_pad; d += 16) {
            uint32_t w32;
            std::memcpy(&w32, code + (d >> 2), 4);
            const __m512i vc = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(w32)), vshifts), v3);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vc), _mm512_loadu_ps(qc + d), acc);
        }
        dot_qc += static_cast<double>(_mm512_reduce_add_ps(acc));
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 acc = _mm256_setzero_ps();
        const __m256i vshifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i v3 = _mm256_set1_epi32(3);
        for (; d + 8 <= d_pad; d += 8) {
            uint16_t w16;
            std::memcpy(&w16, code + (d >> 2), 2);
            const __m256i vc = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w16)), vshifts), v3);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(vc), _mm256_loadu_ps(qc + d), acc);
        }
        alignas(32) float a8[8];
        _mm256_store_ps(a8, acc);
        dot_qc += static_cast<double>(a8[0] + a8[1] + a8[2] + a8[3] + a8[4] + a8[5] + a8[6] + a8[7]);
#endif
        for (; d < d_pad; ++d) {
            const int c = (code[d >> 2] >> ((d & 3) * 2)) & 3;
            dot_qc += static_cast<double>(c) * static_cast<double>(qc[d]);
        }
    }
    const double est_ip = static_cast<double>(meta.f_rescale) * dot_qc +
                          static_cast<double>(meta.f_qbias) * static_cast<double>(qp.q_sum);
    const double d_est = static_cast<double>(qp.q_norm_sq) + static_cast<double>(meta.f_add) - 2.0 * est_ip;
    out_est = static_cast<float>(d_est);
    out_lb  = static_cast<float>(d_est - 2.0 * static_cast<double>(meta.err_bound) * static_cast<double>(qp.q_norm));
}

// Reconstruct FastScan LUT sum into unbiased distance + lower bound for 1 slot.
inline void dist_from_fastscan(int32_t lut_sum, int code_pop_or_csum,
                               const QuantMeta& meta, const QueryPrep& qp,
                               float& out_est, float& out_lb) noexcept {
    // lut_sum * q_scale ≈ sum_d c_d * (q_d - q_lo) = dot(q_c, c) - q_lo * sum(c)
    const double dot_qc = static_cast<double>(lut_sum) * static_cast<double>(qp.q_scale) +
                          static_cast<double>(qp.q_lo) * static_cast<double>(code_pop_or_csum);
    const double est_ip = static_cast<double>(meta.f_rescale) * dot_qc +
                          static_cast<double>(meta.f_qbias) * static_cast<double>(qp.q_sum);
    const double d_est = static_cast<double>(qp.q_norm_sq) + static_cast<double>(meta.f_add) - 2.0 * est_ip;
    out_est = static_cast<float>(d_est);
    out_lb  = static_cast<float>(d_est - 2.0 * static_cast<double>(meta.err_bound) * static_cast<double>(qp.q_norm));
}

// Mutable 32-neighbor SymphonyQG transposed FastScan block.
struct MutableSymBlock32 {
    int                                             d_pad = 0;
    int                                             bits = 2;
    int                                             n_groups = 0;
    uint32_t                                        valid_mask = 0;
    std::array<uint32_t, 32>                        nbr_ids{};
    std::array<QuantMeta, 32>                       metas{};
    std::array<int32_t, 32>                         csum{};
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> blk_data;

    void init(int dp, int b) {
        d_pad = dp;
        bits = b;
        const int grp_dims = (b == 1) ? 4 : 2;
        n_groups = (dp + grp_dims - 1) / grp_dims;
        valid_mask = 0;
        nbr_ids.fill(UINT32_MAX);
        csum.fill(0);
        blk_data.assign(static_cast<size_t>(n_groups) * 16, uint8_t(0));
    }

    // O(D/8) in-place column update
    void insertSlot(int slot, uint32_t nbr_id, const uint8_t* code, const QuantMeta& meta) noexcept {
        if (slot < 0 || slot >= 32) return;
        nbr_ids[static_cast<size_t>(slot)] = nbr_id;
        metas[static_cast<size_t>(slot)] = meta;
        const int byte_idx = slot >> 1;
        const int shift = (slot & 1) * 4;
        const uint8_t keep_mask = static_cast<uint8_t>(0xF0u >> shift);
        int32_t cs = 0;
        if (bits == 1) {
            for (int g = 0; g < n_groups; ++g) {
                uint8_t nib = 0;
                const int base = g * 4;
                for (int k = 0; k < 4; ++k) {
                    const int d = base + k;
                    if (d < d_pad && ((code[d >> 3] >> (d & 7)) & 1u)) {
                        nib |= static_cast<uint8_t>(1u << k);
                        ++cs;
                    }
                }
                uint8_t& dst = blk_data[static_cast<size_t>(g) * 16 + byte_idx];
                dst = static_cast<uint8_t>((dst & keep_mask) | (nib << shift));
            }
        } else {
            for (int g = 0; g < n_groups; ++g) {
                const int base = g * 2;
                const int c0 = (base < d_pad) ? ((code[base >> 2] >> ((base & 3) * 2)) & 3) : 0;
                const int c1 = (base + 1 < d_pad) ? ((code[(base + 1) >> 2] >> (((base + 1) & 3) * 2)) & 3) : 0;
                cs += c0 + c1;
                const uint8_t nib = static_cast<uint8_t>(c0 | (c1 << 2));
                uint8_t& dst = blk_data[static_cast<size_t>(g) * 16 + byte_idx];
                dst = static_cast<uint8_t>((dst & keep_mask) | (nib << shift));
            }
        }
        csum[static_cast<size_t>(slot)] = cs;
        valid_mask |= (uint32_t{1} << slot);
    }

    // O(1) bitmask clear
    void removeSlot(int slot) noexcept {
        if (slot >= 0 && slot < 32) valid_mask &= ~(uint32_t{1} << slot);
    }

    void score32(const QueryPrep& qp, float out_est[32], float out_lb[32]) const noexcept {
        alignas(32) int32_t lut_sums[32];
        fastscan_32(blk_data.data(), qp.lut.data(), n_groups, lut_sums);
        for (int s = 0; s < 32; ++s) {
            if (!((valid_mask >> s) & 1u)) {
                out_est[s] = std::numeric_limits<float>::max();
                out_lb[s]  = std::numeric_limits<float>::max();
            } else {
                dist_from_fastscan(lut_sums[s], csum[static_cast<size_t>(s)],
                                   metas[static_cast<size_t>(s)], qp, out_est[s], out_lb[s]);
            }
        }
    }
};

// High-D PDX vertical early-exit block for 32 float32 vectors (D >= 512).
struct PdxBlock32 {
    static constexpr int kSliceDims = 64;
    int D = 0;
    int n_slices = 0;
    uint32_t valid_mask = 0;
    std::array<uint32_t, 32> ids{};
    // Layout: [slice][dim_in_slice][32]
    std::vector<float, AlignedAlloc<float, 64>> data;

    void init(int dim) {
        D = dim;
        n_slices = (D + kSliceDims - 1) / kSliceDims;
        valid_mask = 0;
        ids.fill(UINT32_MAX);
        data.assign(static_cast<size_t>(n_slices) * kSliceDims * 32, 0.0f);
    }

    void setVec(int slot, uint32_t id, const float* vec) noexcept {
        if (slot < 0 || slot >= 32) return;
        ids[static_cast<size_t>(slot)] = id;
        for (int d = 0; d < D; ++d) {
            const int s = d / kSliceDims;
            const int r = d % kSliceDims;
            data[(static_cast<size_t>(s) * kSliceDims + r) * 32 + slot] = vec[d];
        }
        valid_mask |= (uint32_t{1} << slot);
    }

    // Vertical slice-by-slice L2^2 with early-exit pruning against `thresh`.
    // Returns bitmask of surviving lanes (< thresh) and their exact L2^2 in `out32`.
    uint32_t scoreEarlyExit(const float* __restrict__ q, float thresh, float out32[32]) const noexcept {
        uint32_t active = valid_mask;
        const bool has_thresh = (thresh < std::numeric_limits<float>::max());
#if defined(__AVX512F__)
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        const __m512 vth = _mm512_set1_ps(thresh);
        for (int s = 0; s < n_slices && active != 0; ++s) {
            const int d_beg = s * kSliceDims;
            const int d_end = std::min(D, d_beg + kSliceDims);
            const float* sp = data.data() + static_cast<size_t>(s) * kSliceDims * 32;
            for (int d = d_beg; d < d_end; ++d) {
                const __m512 qv = _mm512_set1_ps(q[d]);
                const float* row = sp + static_cast<size_t>(d - d_beg) * 32;
                const __m512 d0 = _mm512_sub_ps(qv, _mm512_load_ps(row));
                const __m512 d1 = _mm512_sub_ps(qv, _mm512_load_ps(row + 16));
                a0 = _mm512_fmadd_ps(d0, d0, a0);
                a1 = _mm512_fmadd_ps(d1, d1, a1);
            }
            if (has_thresh) {
                const uint32_t le0 = static_cast<uint32_t>(_mm512_cmp_ps_mask(a0, vth, _CMP_LE_OQ));
                const uint32_t le1 = static_cast<uint32_t>(_mm512_cmp_ps_mask(a1, vth, _CMP_LE_OQ));
                active &= (le0 | (le1 << 16));
            }
        }
        const __m512 vinf = _mm512_set1_ps(std::numeric_limits<float>::max());
        _mm512_storeu_ps(out32,      _mm512_mask_blend_ps(static_cast<__mmask16>(valid_mask),       vinf, a0));
        _mm512_storeu_ps(out32 + 16, _mm512_mask_blend_ps(static_cast<__mmask16>(valid_mask >> 16), vinf, a1));
        return active;
#elif defined(__AVX2__)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        const __m256 vth = _mm256_set1_ps(thresh);
        for (int s = 0; s < n_slices && active != 0; ++s) {
            const int d_beg = s * kSliceDims;
            const int d_end = std::min(D, d_beg + kSliceDims);
            const float* sp = data.data() + static_cast<size_t>(s) * kSliceDims * 32;
            for (int d = d_beg; d < d_end; ++d) {
                const __m256 qv = _mm256_set1_ps(q[d]);
                const float* row = sp + static_cast<size_t>(d - d_beg) * 32;
                const __m256 d0 = _mm256_sub_ps(qv, _mm256_load_ps(row));
                const __m256 d1 = _mm256_sub_ps(qv, _mm256_load_ps(row + 8));
                const __m256 d2 = _mm256_sub_ps(qv, _mm256_load_ps(row + 16));
                const __m256 d3 = _mm256_sub_ps(qv, _mm256_load_ps(row + 24));
#if defined(__FMA__)
                a0 = _mm256_fmadd_ps(d0, d0, a0);
                a1 = _mm256_fmadd_ps(d1, d1, a1);
                a2 = _mm256_fmadd_ps(d2, d2, a2);
                a3 = _mm256_fmadd_ps(d3, d3, a3);
#else
                a0 = _mm256_add_ps(_mm256_mul_ps(d0, d0), a0);
                a1 = _mm256_add_ps(_mm256_mul_ps(d1, d1), a1);
                a2 = _mm256_add_ps(_mm256_mul_ps(d2, d2), a2);
                a3 = _mm256_add_ps(_mm256_mul_ps(d3, d3), a3);
#endif
            }
            if (has_thresh) {
                const uint32_t le0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(a0, vth, _CMP_LE_OQ))) & 0xFFu;
                const uint32_t le1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(a1, vth, _CMP_LE_OQ))) & 0xFFu;
                const uint32_t le2 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(a2, vth, _CMP_LE_OQ))) & 0xFFu;
                const uint32_t le3 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(a3, vth, _CMP_LE_OQ))) & 0xFFu;
                active &= (le0 | (le1 << 8) | (le2 << 16) | (le3 << 24));
            }
        }
        _mm256_storeu_ps(out32, a0);
        _mm256_storeu_ps(out32 + 8, a1);
        _mm256_storeu_ps(out32 + 16, a2);
        _mm256_storeu_ps(out32 + 24, a3);
        if (valid_mask != 0xFFFFFFFFu) {
            for (int i = 0; i < 32; ++i)
                if (!((valid_mask >> i) & 1u)) out32[i] = std::numeric_limits<float>::max();
        }
        return active;
#else
        alignas(64) float acc[32] = {};
        for (int s = 0; s < n_slices && active != 0; ++s) {
            const int d_beg = s * kSliceDims;
            const int d_end = std::min(D, d_beg + kSliceDims);
            const float* sp = data.data() + static_cast<size_t>(s) * kSliceDims * 32;
            for (int d = d_beg; d < d_end; ++d) {
                const float qv = q[d];
                const float* row = sp + static_cast<size_t>(d - d_beg) * 32;
                for (int i = 0; i < 32; ++i) {
                    if ((active >> i) & 1u) {
                        const float diff = qv - row[i];
                        acc[i] += diff * diff;
                    }
                }
            }
            if (has_thresh) {
                for (int i = 0; i < 32; ++i) {
                    if (((active >> i) & 1u) && acc[i] > thresh) active &= ~(uint32_t{1} << i);
                }
            }
        }
        for (int i = 0; i < 32; ++i) {
            out32[i] = ((valid_mask >> i) & 1u) ? acc[i] : std::numeric_limits<float>::max();
        }
        return active;
#endif
    }
};

// Per-node RaBitQ store
struct RaBitQStore {
    int                                             d_pad = 0;
    int                                             bits = 2;
    int                                             code_bytes = 0;
    std::vector<float>                              centroid;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> codes;
    std::vector<QuantMeta>                          metas;
};

// 2-generation shadow re-quantization ring with per-64K-page atomic generation tags (<2MB scratch).
struct QuantizerRing {
    static constexpr uint32_t kPageBits = 16;
    static constexpr uint32_t kPageSize = 1u << kPageBits;
    static constexpr size_t   kMaxPages = 16384;

    std::array<RaBitQStore, 2>                    slots;
    std::array<std::atomic<uint32_t>, kMaxPages>  page_gen{};
    std::atomic<uint32_t>                         target_gen{0};

    QuantizerRing() {
        for (auto& g : page_gen) g.store(0, std::memory_order_relaxed);
    }

    uint32_t activeGenForNode(uint32_t id) const noexcept {
        const uint32_t p = id >> kPageBits;
        return (p < kMaxPages) ? page_gen[p].load(std::memory_order_acquire) : 0u;
    }

    // Migrates a single 64K-node page into the shadow generation slot using a bounded scratch
    // buffer, then atomically flips page_gen[page_id] so readers see consistent codes+centroid.
    template <typename VecFn>
    void migratePage(uint32_t page_id, size_t total_nodes, const std::vector<float>& new_centroid,
                     int d_pad, int bits, VecFn&& get_rot_vec) {
        if (page_id >= kMaxPages) return;
        const uint32_t old_g = page_gen[page_id].load(std::memory_order_acquire);
        const uint32_t new_g = old_g + 1u;
        auto& dst = slots[new_g & 1u];
        const int cb = (bits == 1) ? ((d_pad + 7) / 8) : ((d_pad + 3) / 4);
        dst.d_pad = d_pad;
        dst.bits = bits;
        dst.code_bytes = cb;
        dst.centroid = new_centroid;
        if (dst.codes.size() < total_nodes * static_cast<size_t>(cb))
            dst.codes.resize(total_nodes * static_cast<size_t>(cb), uint8_t(0));
        if (dst.metas.size() < total_nodes)
            dst.metas.resize(total_nodes);

        const size_t beg = static_cast<size_t>(page_id) * kPageSize;
        const size_t end = std::min(total_nodes, beg + kPageSize);
        if (beg < end) {
            const size_t cnt = end - beg;
            // Bounded per-page scratch (<2MB for 65536 * 32B)
            std::vector<uint8_t> scratch_codes(cnt * static_cast<size_t>(cb));
            std::vector<QuantMeta> scratch_metas(cnt);
            std::vector<float> tmp_vec(static_cast<size_t>(d_pad));
            for (size_t i = 0; i < cnt; ++i) {
                get_rot_vec(static_cast<uint32_t>(beg + i), tmp_vec.data());
                encode_vector(tmp_vec.data(), new_centroid.data(), d_pad, bits,
                              scratch_codes.data() + i * static_cast<size_t>(cb), scratch_metas[i]);
            }
            std::memcpy(dst.codes.data() + beg * static_cast<size_t>(cb),
                        scratch_codes.data(), cnt * static_cast<size_t>(cb));
            std::memcpy(dst.metas.data() + beg, scratch_metas.data(), cnt * sizeof(QuantMeta));
        }
        page_gen[page_id].store(new_g, std::memory_order_release);
        uint32_t cur_t = target_gen.load(std::memory_order_relaxed);
        while (cur_t < new_g && !target_gen.compare_exchange_weak(cur_t, new_g, std::memory_order_release)) {}
    }
};

} // namespace ArcFlare::rabitq
