// include/arcflare/RaBitQ.hpp
// RaBitQ quantizers: 1-bit & 2-bit FastScan (MutableSymBlock32, QuantizerRing),
// BlockOrthogonalTransform (64-dim WHT blocks, d_pad = 64*k), inline 1-bit
// (Inline1bStore with AVX-512 VPOPCNTDQ / AVX2), and ExRaBitQ 1+3 bit (Ex4bStore).
// Error-bound pruning: c_err > 0 uses statistical bound; c_err <= 0 uses deterministic Cauchy-Schwarz.
#pragma once

#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/SIMDUtils.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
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
    float f_add = 0.0f;     // ||x_c||^2
    float f_rescale = 0.0f; // norm_x / (cos_xo * norm_o)
    float f_qbias = 0.0f;   // multiplier for sum(q_c)
    float err_bound = 0.0f; // Cauchy-Schwarz error factor: |ip - est_ip| <= err_bound * ||q_c||
};

struct QueryPrep {
    float q_norm_sq = 0.0f;
    float q_norm = 0.0f;
    float q_sum = 0.0f;
    float q_scale = 0.0f;
    float q_lo = 0.0f;
    int d_pad = 0;
    int bits = 2;
    std::vector<float> q_centered;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> lut; // [n_groups * 16] uint8 LUT for FastScan
};

inline void prepare_query(const float* q_rot, const float* centroid, int d_pad, int bits, QueryPrep& qp,
                          bool build_lut = true) {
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
        qmin = std::min(qmin, hmin_ps_avx2(vmin));
        qmax = std::max(qmax, hmax_ps_avx2(vmax));
        alignas(32) double d4[4];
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
    if (!build_lut) return;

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
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512 vinvs = _mm512_set1_ps(inv_s);
    const __m512 vhalf = _mm512_set1_ps(0.5f);
    const __m512i vzero5 = _mm512_setzero_si512();
    const __m512i v255_5 = _mm512_set1_epi32(255);
    const __m512 vc0_2b =
        _mm512_setr_ps(0.f, 1.f, 2.f, 3.f, 0.f, 1.f, 2.f, 3.f, 0.f, 1.f, 2.f, 3.f, 0.f, 1.f, 2.f, 3.f);
    const __m512 vc1_2b =
        _mm512_setr_ps(0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f, 2.f, 2.f, 2.f, 2.f, 3.f, 3.f, 3.f, 3.f);
    const __m512 vm0_1b =
        _mm512_setr_ps(0.f, 1.f, 0.f, 1.f, 0.f, 1.f, 0.f, 1.f, 0.f, 1.f, 0.f, 1.f, 0.f, 1.f, 0.f, 1.f);
    const __m512 vm1_1b =
        _mm512_setr_ps(0.f, 0.f, 1.f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.f, 1.f, 1.f);
    const __m512 vm2_1b =
        _mm512_setr_ps(0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f);
    const __m512 vm3_1b =
        _mm512_setr_ps(0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f);
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* gl = qp.lut.data() + static_cast<size_t>(g) * 16;
        const int base = g * grp_dims;
        __m512 s = _mm512_setzero_ps();
        if (bits == 1) {
            const float w0 = (base < d_pad) ? (qp.q_centered[static_cast<size_t>(base)] - qp.q_lo) : 0.0f;
            const float w1 = (base + 1 < d_pad) ? (qp.q_centered[static_cast<size_t>(base + 1)] - qp.q_lo) : 0.0f;
            const float w2 = (base + 2 < d_pad) ? (qp.q_centered[static_cast<size_t>(base + 2)] - qp.q_lo) : 0.0f;
            const float w3 = (base + 3 < d_pad) ? (qp.q_centered[static_cast<size_t>(base + 3)] - qp.q_lo) : 0.0f;
            s = _mm512_fmadd_ps(_mm512_set1_ps(w0), vm0_1b,
                                _mm512_fmadd_ps(_mm512_set1_ps(w1), vm1_1b,
                                                _mm512_fmadd_ps(_mm512_set1_ps(w2), vm2_1b,
                                                                _mm512_mul_ps(_mm512_set1_ps(w3), vm3_1b))));
        } else {
            const float w0 = (base < d_pad) ? (qp.q_centered[static_cast<size_t>(base)] - qp.q_lo) : 0.0f;
            const float w1 = (base + 1 < d_pad) ? (qp.q_centered[static_cast<size_t>(base + 1)] - qp.q_lo) : 0.0f;
            s = _mm512_fmadd_ps(_mm512_set1_ps(w0), vc0_2b, _mm512_mul_ps(_mm512_set1_ps(w1), vc1_2b));
        }
        const __m512i qi = _mm512_cvttps_epi32(_mm512_fmadd_ps(s, vinvs, vhalf));
        const __m512i cl = _mm512_min_epi32(_mm512_max_epi32(qi, vzero5), v255_5);
        _mm512_mask_cvtepi32_storeu_epi8(gl, 0xFFFFu, cl);
    }
#elif defined(__AVX2__)
    const __m256 vinvs = _mm256_set1_ps(inv_s);
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i v255 = _mm256_set1_epi32(255);
    const __m256 vc0_2b_lo = _mm256_setr_ps(0.f, 1.f, 2.f, 3.f, 0.f, 1.f, 2.f, 3.f);
    const __m256 vc1_2b_lo = _mm256_setr_ps(0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f);
    const __m256 vc1_2b_hi = _mm256_setr_ps(2.f, 2.f, 2.f, 2.f, 3.f, 3.f, 3.f, 3.f);
    const __m256 vm0_1b = _mm256_setr_ps(0.f, 1.f, 0.f, 1.f, 0.f, 1.f, 0.f, 1.f);
    const __m256 vm1_1b = _mm256_setr_ps(0.f, 0.f, 1.f, 1.f, 0.f, 0.f, 1.f, 1.f);
    const __m256 vm2_1b_lo = _mm256_setr_ps(0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f);
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* gl = qp.lut.data() + static_cast<size_t>(g) * 16;
        const int base = g * grp_dims;
        __m256 slo = _mm256_setzero_ps(), shi = _mm256_setzero_ps();
        if (bits == 1) {
            const float w0 = (base < d_pad) ? (qp.q_centered[static_cast<size_t>(base)] - qp.q_lo) : 0.0f;
            const float w1 = (base + 1 < d_pad) ? (qp.q_centered[static_cast<size_t>(base + 1)] - qp.q_lo) : 0.0f;
            const float w2 = (base + 2 < d_pad) ? (qp.q_centered[static_cast<size_t>(base + 2)] - qp.q_lo) : 0.0f;
            const float w3 = (base + 3 < d_pad) ? (qp.q_centered[static_cast<size_t>(base + 3)] - qp.q_lo) : 0.0f;
            const __m256 sbase =
                af_fmadd256(_mm256_set1_ps(w0), vm0_1b,
                            af_fmadd256(_mm256_set1_ps(w1), vm1_1b, _mm256_mul_ps(_mm256_set1_ps(w2), vm2_1b_lo)));
            slo = sbase;
            shi = _mm256_add_ps(sbase, _mm256_set1_ps(w3));
        } else {
            const float w0 = (base < d_pad) ? (qp.q_centered[static_cast<size_t>(base)] - qp.q_lo) : 0.0f;
            const float w1 = (base + 1 < d_pad) ? (qp.q_centered[static_cast<size_t>(base + 1)] - qp.q_lo) : 0.0f;
            const __m256 vw0c0 = _mm256_mul_ps(_mm256_set1_ps(w0), vc0_2b_lo);
            const __m256 vw1 = _mm256_set1_ps(w1);
            slo = af_fmadd256(vw1, vc1_2b_lo, vw0c0);
            shi = af_fmadd256(vw1, vc1_2b_hi, vw0c0);
        }
        const __m256i qlo =
            _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(af_fmadd256(slo, vinvs, vhalf)), vzero), v255);
        const __m256i qhi =
            _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(af_fmadd256(shi, vinvs, vhalf)), vzero), v255);
        const __m128i p16_lo = _mm_packus_epi32(_mm256_castsi256_si128(qlo), _mm256_extracti128_si256(qlo, 1));
        const __m128i p16_hi = _mm_packus_epi32(_mm256_castsi256_si128(qhi), _mm256_extracti128_si256(qhi, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(gl), _mm_packus_epi16(p16_lo, p16_hi));
    }
#else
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
                const int qi = static_cast<int>(s * inv_s + 0.5f);
                gl[nib] = static_cast<uint8_t>(std::clamp(qi, 0, 255));
            }
        } else {
            float w0 = (base < d_pad) ? (qp.q_centered[static_cast<size_t>(base)] - qp.q_lo) : 0.0f;
            float w1 = (base + 1 < d_pad) ? (qp.q_centered[static_cast<size_t>(base + 1)] - qp.q_lo) : 0.0f;
            for (int nib = 0; nib < 16; ++nib) {
                const int c0 = nib & 3;
                const int c1 = (nib >> 2) & 3;
                const float s = static_cast<float>(c0) * w0 + static_cast<float>(c1) * w1;
                const int qi = static_cast<int>(s * inv_s + 0.5f);
                gl[nib] = static_cast<uint8_t>(std::clamp(qi, 0, 255));
            }
        }
    }
#endif
}

inline void encode_vector(const float* x_rot, const float* centroid, int d_pad, int bits, uint8_t* out_code,
                          QuantMeta& meta) {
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
            out_code[dd >> 3] = static_cast<uint8_t>(bits16 & 0xFFu);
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
        meta.f_qbias = static_cast<float>(-scale);
        meta.err_bound = static_cast<float>(norm_x * std::sqrt(std::max(0.0, 1.0 - cos_xo * cos_xo)) / cos_xo);
    } else {
        // 2-bit symmetric uniform quantization on x_c / norm_x: levels {-3, -1, +1, +3} -> c in {0, 1, 2, 3}
        // Evaluate all 5 clip multipliers in a single SIMD pass, then pack best_m directly.
        const double inv_norm = 1.0 / norm_x;
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d_pad));
        constexpr double kMults[5] = {1.5, 2.0, 2.5, 3.0, 3.5};
        float inv_steps[5];
        for (int m = 0; m < 5; ++m) {
            inv_steps[m] = static_cast<float>(inv_norm / (kMults[m] * inv_sqrt_d));
        }
        double ip_m[5] = {}, ono_m[5] = {};
        int dd = 0;
#if defined(__AVX512F__)
        const __m512 v2 = _mm512_set1_ps(2.0f), v0 = _mm512_setzero_ps(), v3 = _mm512_set1_ps(3.0f);
        __m512 vip[5] = {}, vono[5] = {};
        const __m512 vis[5] = {_mm512_set1_ps(inv_steps[0]), _mm512_set1_ps(inv_steps[1]), _mm512_set1_ps(inv_steps[2]),
                               _mm512_set1_ps(inv_steps[3]), _mm512_set1_ps(inv_steps[4])};
        for (; dd + 16 <= d_pad; dd += 16) {
            const __m512 vx = _mm512_loadu_ps(xc + dd);
            for (int m = 0; m < 5; ++m) {
                __m512 vc = _mm512_floor_ps(_mm512_fmadd_ps(vx, vis[m], v2));
                vc = _mm512_min_ps(_mm512_max_ps(vc, v0), v3);
                const __m512 vo = _mm512_fmsub_ps(vc, v2, v3);
                vip[m] = _mm512_fmadd_ps(vx, vo, vip[m]);
                vono[m] = _mm512_fmadd_ps(vo, vo, vono[m]);
            }
        }
        for (int m = 0; m < 5; ++m) {
            ip_m[m] = static_cast<double>(_mm512_reduce_add_ps(vip[m]));
            ono_m[m] = static_cast<double>(_mm512_reduce_add_ps(vono[m]));
        }
#elif defined(__AVX2__)
        const __m256 v2 = _mm256_set1_ps(2.0f), v0 = _mm256_setzero_ps(), v3 = _mm256_set1_ps(3.0f);
        __m256 vip[5] = {}, vono[5] = {};
        const __m256 vis[5] = {_mm256_set1_ps(inv_steps[0]), _mm256_set1_ps(inv_steps[1]), _mm256_set1_ps(inv_steps[2]),
                               _mm256_set1_ps(inv_steps[3]), _mm256_set1_ps(inv_steps[4])};
        for (; dd + 8 <= d_pad; dd += 8) {
            const __m256 vx = _mm256_loadu_ps(xc + dd);
            for (int m = 0; m < 5; ++m) {
                __m256 vc = _mm256_floor_ps(af_fmadd256(vx, vis[m], v2));
                vc = _mm256_min_ps(_mm256_max_ps(vc, v0), v3);
                const __m256 vo = af_fmsub256(vc, v2, v3);
                vip[m] = af_fmadd256(vx, vo, vip[m]);
                vono[m] = af_fmadd256(vo, vo, vono[m]);
            }
        }
        alignas(32) float buf8[8];
        for (int m = 0; m < 5; ++m) {
            _mm256_store_ps(buf8, vip[m]);
            ip_m[m] =
                static_cast<double>(buf8[0] + buf8[1] + buf8[2] + buf8[3] + buf8[4] + buf8[5] + buf8[6] + buf8[7]);
            _mm256_store_ps(buf8, vono[m]);
            ono_m[m] =
                static_cast<double>(buf8[0] + buf8[1] + buf8[2] + buf8[3] + buf8[4] + buf8[5] + buf8[6] + buf8[7]);
        }
#endif
        for (; dd < d_pad; ++dd) {
            const float xval = xc[static_cast<size_t>(dd)];
            for (int m = 0; m < 5; ++m) {
                int c = static_cast<int>(std::floor(xval * inv_steps[m] + 2.0f));
                c = std::clamp(c, 0, 3);
                const double o = static_cast<double>(2 * c - 3);
                ip_m[m] += static_cast<double>(xval) * o;
                ono_m[m] += o * o;
            }
        }
        double best_cos = -1.0;
        double best_norm_o = 1.0;
        int best_m = 0;
        for (int m = 0; m < 5; ++m) {
            const double norm_o = std::sqrt(std::max(ono_m[m], 1e-12));
            const double cos_val = (ip_m[m] / norm_o) * inv_norm;
            if (cos_val > best_cos) {
                best_cos = cos_val;
                best_norm_o = norm_o;
                best_m = m;
            }
        }
        const float best_inv_step = inv_steps[best_m];
        int d_pack = 0;
        for (; d_pack + 4 <= d_pad; d_pack += 4) {
            const int c0 = std::clamp(static_cast<int>(std::floor(xc[d_pack] * best_inv_step + 2.0f)), 0, 3);
            const int c1 = std::clamp(static_cast<int>(std::floor(xc[d_pack + 1] * best_inv_step + 2.0f)), 0, 3);
            const int c2 = std::clamp(static_cast<int>(std::floor(xc[d_pack + 2] * best_inv_step + 2.0f)), 0, 3);
            const int c3 = std::clamp(static_cast<int>(std::floor(xc[d_pack + 3] * best_inv_step + 2.0f)), 0, 3);
            out_code[d_pack >> 2] = static_cast<uint8_t>(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
        }
        for (; d_pack < d_pad; ++d_pack) {
            const int c = std::clamp(static_cast<int>(std::floor(xc[d_pack] * best_inv_step + 2.0f)), 0, 3);
            out_code[d_pack >> 2] |= static_cast<uint8_t>((c & 3u) << ((d_pack & 3) * 2));
        }
        const double cos_xo = std::max(best_cos, 1e-6);
        const double scale = norm_x / (cos_xo * best_norm_o);
        meta.f_rescale = static_cast<float>(2.0 * scale);
        meta.f_qbias = static_cast<float>(-3.0 * scale);
        meta.err_bound = static_cast<float>(norm_x * std::sqrt(std::max(0.0, 1.0 - cos_xo * cos_xo)) / cos_xo);
    }
}

// FastScan 32 packed vectors: blk_data has [n_groups * 16] bytes where byte[g*16 + (s/2)]
// holds nibble(slot=2k) in low 4 bits and nibble(slot=2k+1) in high 4 bits.
// Exact for any uint8_t LUT entries in [0, 255] across arbitrary n_groups.
// Uses lane-free vpand/vpsrlw + vpaddw uint16 accumulation (zero vextracti64x4 / vpmovzxbw in loop).
inline void fastscan_32(const uint8_t* __restrict__ blk_data, const uint8_t* __restrict__ lut, int n_groups,
                        int32_t out32[32]) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i m0F5 = _mm512_set1_epi8(0x0F);
    const __m512i m00FF5 = _mm512_set1_epi16(0x00FF);
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    auto fold4_u16_to_i32_8 = [](__m512i u) __attribute__((always_inline)) -> __m256i {
        const __m512i s = _mm512_add_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(u)),
                                           _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(u, 1)));
        return _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1));
    };
    int g = 0;
    for (; g + 4 <= n_groups;) {
        // 256 iterations * 255 = 65280 <= 65535 (no uint16 overflow across 4 groups/iter).
        const int ge = std::min(n_groups & ~3, g + 1024);
        __m512i u_le = _mm512_setzero_si512();
        __m512i u_he = _mm512_setzero_si512();
        __m512i u_lo = _mm512_setzero_si512();
        __m512i u_ho = _mm512_setzero_si512();
        for (; g < ge; g += 4) {
            const __m512i lut512 = _mm512_loadu_si512(reinterpret_cast<const void*>(lut + static_cast<size_t>(g) * 16));
            const __m512i v512 =
                _mm512_loadu_si512(reinterpret_cast<const void*>(blk_data + static_cast<size_t>(g) * 16));
            const __m512i r_lo = _mm512_shuffle_epi8(lut512, _mm512_and_si512(v512, m0F5));
            const __m512i r_hi = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(v512, 4), m0F5));
            u_le = _mm512_add_epi16(u_le, _mm512_and_si512(r_lo, m00FF5));
            u_lo = _mm512_add_epi16(u_lo, _mm512_srli_epi16(r_lo, 8));
            u_he = _mm512_add_epi16(u_he, _mm512_and_si512(r_hi, m00FF5));
            u_ho = _mm512_add_epi16(u_ho, _mm512_srli_epi16(r_hi, 8));
        }
        a0 = _mm256_add_epi32(a0, fold4_u16_to_i32_8(u_le));
        a1 = _mm256_add_epi32(a1, fold4_u16_to_i32_8(u_he));
        a2 = _mm256_add_epi32(a2, fold4_u16_to_i32_8(u_lo));
        a3 = _mm256_add_epi32(a3, fold4_u16_to_i32_8(u_ho));
    }
    if (g < n_groups) {
        const __m128i m0F = _mm_set1_epi8(0x0F);
        const __m128i m00FF = _mm_set1_epi16(0x00FF);
        for (; g < n_groups; ++g) {
            const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + static_cast<size_t>(g) * 16));
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_data + static_cast<size_t>(g) * 16));
            const __m128i r_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(v, m0F));
            const __m128i r_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(v, 4), m0F));
            a0 = _mm256_add_epi32(a0, _mm256_cvtepu16_epi32(_mm_and_si128(r_lo, m00FF)));
            a1 = _mm256_add_epi32(a1, _mm256_cvtepu16_epi32(_mm_and_si128(r_hi, m00FF)));
            a2 = _mm256_add_epi32(a2, _mm256_cvtepu16_epi32(_mm_srli_epi16(r_lo, 8)));
            a3 = _mm256_add_epi32(a3, _mm256_cvtepu16_epi32(_mm_srli_epi16(r_hi, 8)));
        }
    }
    const __m256i t01_lo = _mm256_unpacklo_epi32(a0, a1);
    const __m256i t01_hi = _mm256_unpackhi_epi32(a0, a1);
    const __m256i t23_lo = _mm256_unpacklo_epi32(a2, a3);
    const __m256i t23_hi = _mm256_unpackhi_epi32(a2, a3);
    const __m256i q0 = _mm256_unpacklo_epi64(t01_lo, t23_lo);
    const __m256i q1 = _mm256_unpackhi_epi64(t01_lo, t23_lo);
    const __m256i q2 = _mm256_unpacklo_epi64(t01_hi, t23_hi);
    const __m256i q3 = _mm256_unpackhi_epi64(t01_hi, t23_hi);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out32), _mm256_permute2x128_si256(q0, q1, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out32 + 8), _mm256_permute2x128_si256(q2, q3, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out32 + 16), _mm256_permute2x128_si256(q0, q1, 0x31));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out32 + 24), _mm256_permute2x128_si256(q2, q3, 0x31));
#elif defined(__AVX2__)
    const __m256i m0F2 = _mm256_set1_epi8(0x0F);
    const __m256i m00FF2 = _mm256_set1_epi16(0x00FF);
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    auto fold2_u16_to_i32_8 = [](__m256i u) __attribute__((always_inline)) -> __m256i {
        return _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(u)),
                                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u, 1)));
    };
    int g = 0;
    for (; g + 2 <= n_groups;) {
        // 256 iterations * 255 = 65280 <= 65535 (no uint16 overflow across 2 groups/iter).
        const int ge = std::min(n_groups & ~1, g + 512);
        __m256i u_le = _mm256_setzero_si256();
        __m256i u_he = _mm256_setzero_si256();
        __m256i u_lo = _mm256_setzero_si256();
        __m256i u_ho = _mm256_setzero_si256();
        for (; g < ge; g += 2) {
            const __m256i lut256 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut + static_cast<size_t>(g) * 16));
            const __m256i v =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk_data + static_cast<size_t>(g) * 16));
            const __m256i r_lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(v, m0F2));
            const __m256i r_hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F2));
            u_le = _mm256_add_epi16(u_le, _mm256_and_si256(r_lo, m00FF2));
            u_lo = _mm256_add_epi16(u_lo, _mm256_srli_epi16(r_lo, 8));
            u_he = _mm256_add_epi16(u_he, _mm256_and_si256(r_hi, m00FF2));
            u_ho = _mm256_add_epi16(u_ho, _mm256_srli_epi16(r_hi, 8));
        }
        a0 = _mm256_add_epi32(a0, fold2_u16_to_i32_8(u_le));
        a1 = _mm256_add_epi32(a1, fold2_u16_to_i32_8(u_he));
        a2 = _mm256_add_epi32(a2, fold2_u16_to_i32_8(u_lo));
        a3 = _mm256_add_epi32(a3, fold2_u16_to_i32_8(u_ho));
    }
    if (g < n_groups) {
        const __m128i m0F = _mm_set1_epi8(0x0F);
        const __m128i m00FF = _mm_set1_epi16(0x00FF);
        const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + static_cast<size_t>(g) * 16));
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_data + static_cast<size_t>(g) * 16));
        const __m128i r_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(v, m0F));
        const __m128i r_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(v, 4), m0F));
        a0 = _mm256_add_epi32(a0, _mm256_cvtepu16_epi32(_mm_and_si128(r_lo, m00FF)));
        a1 = _mm256_add_epi32(a1, _mm256_cvtepu16_epi32(_mm_and_si128(r_hi, m00FF)));
        a2 = _mm256_add_epi32(a2, _mm256_cvtepu16_epi32(_mm_srli_epi16(r_lo, 8)));
        a3 = _mm256_add_epi32(a3, _mm256_cvtepu16_epi32(_mm_srli_epi16(r_hi, 8)));
    }
    const __m256i t01_lo = _mm256_unpacklo_epi32(a0, a1);
    const __m256i t01_hi = _mm256_unpackhi_epi32(a0, a1);
    const __m256i t23_lo = _mm256_unpacklo_epi32(a2, a3);
    const __m256i t23_hi = _mm256_unpackhi_epi32(a2, a3);
    const __m256i q0 = _mm256_unpacklo_epi64(t01_lo, t23_lo);
    const __m256i q1 = _mm256_unpackhi_epi64(t01_lo, t23_lo);
    const __m256i q2 = _mm256_unpacklo_epi64(t01_hi, t23_hi);
    const __m256i q3 = _mm256_unpackhi_epi64(t01_hi, t23_hi);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out32), _mm256_permute2x128_si256(q0, q1, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out32 + 8), _mm256_permute2x128_si256(q2, q3, 0x20));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out32 + 16), _mm256_permute2x128_si256(q0, q1, 0x31));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out32 + 24), _mm256_permute2x128_si256(q2, q3, 0x31));
#else
    std::memset(out32, 0, 32 * sizeof(int32_t));
    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* gl = lut + static_cast<size_t>(g) * 16;
        const uint8_t* gb = blk_data + static_cast<size_t>(g) * 16;
        for (int i = 0; i < 16; ++i) {
            out32[2 * i] += gl[gb[i] & 0x0F];
            out32[2 * i + 1] += gl[(gb[i] >> 4) & 0x0F];
        }
    }
#endif
}

// Single-vector RaBitQ distance (also computes exact unbiased inner product without LUT quantization).
inline void dist_single(const uint8_t* code, const QuantMeta& meta, const QueryPrep& qp, float& out_est,
                        float& out_lb) noexcept {
    double dot_qc = 0.0;
    const float* qc = qp.q_centered.data();
    const int d_pad = qp.d_pad;
    if (qp.bits == 1) {
        int d = 0;
#if defined(__AVX512F__)
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        for (; d + 32 <= d_pad; d += 32) {
            uint32_t m32;
            std::memcpy(&m32, code + (d >> 3), 4);
            acc0 = _mm512_mask_add_ps(acc0, static_cast<__mmask16>(m32), acc0, _mm512_loadu_ps(qc + d));
            acc1 = _mm512_mask_add_ps(acc1, static_cast<__mmask16>(m32 >> 16), acc1, _mm512_loadu_ps(qc + d + 16));
        }
        for (; d + 16 <= d_pad; d += 16) {
            uint16_t m16;
            std::memcpy(&m16, code + (d >> 3), 2);
            acc0 = _mm512_mask_add_ps(acc0, static_cast<__mmask16>(m16), acc0, _mm512_loadu_ps(qc + d));
        }
        dot_qc += static_cast<double>(_mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)));
#elif defined(__AVX2__)
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        const __m256i vshift = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        for (; d + 16 <= d_pad; d += 16) {
            uint16_t m16;
            std::memcpy(&m16, code + (d >> 3), 2);
            const __m256i vm0 = _mm256_sllv_epi32(_mm256_set1_epi32(static_cast<int>(m16 & 0xFFu)), vshift);
            const __m256i vm1 = _mm256_sllv_epi32(_mm256_set1_epi32(static_cast<int>(m16 >> 8)), vshift);
            acc0 = _mm256_add_ps(
                acc0, _mm256_and_ps(_mm256_loadu_ps(qc + d), _mm256_castsi256_ps(_mm256_srai_epi32(vm0, 31))));
            acc1 = _mm256_add_ps(
                acc1, _mm256_and_ps(_mm256_loadu_ps(qc + d + 8), _mm256_castsi256_ps(_mm256_srai_epi32(vm1, 31))));
        }
        for (; d + 8 <= d_pad; d += 8) {
            const __m256i vm = _mm256_sllv_epi32(_mm256_set1_epi32(static_cast<int>(code[d >> 3])), vshift);
            acc0 = _mm256_add_ps(
                acc0, _mm256_and_ps(_mm256_loadu_ps(qc + d), _mm256_castsi256_ps(_mm256_srai_epi32(vm, 31))));
        }
        alignas(32) float a8[8];
        _mm256_store_ps(a8, _mm256_add_ps(acc0, acc1));
        dot_qc += static_cast<double>(a8[0] + a8[1] + a8[2] + a8[3] + a8[4] + a8[5] + a8[6] + a8[7]);
#endif
        for (; d < d_pad; ++d) {
            if ((code[d >> 3] >> (d & 7)) & 1u) dot_qc += static_cast<double>(qc[d]);
        }
    } else {
        int d = 0;
#if defined(__AVX512F__)
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        const __m512i vshifts = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i v3 = _mm512_set1_epi32(3);
        for (; d + 32 <= d_pad; d += 32) {
            uint64_t w64;
            std::memcpy(&w64, code + (d >> 2), 8);
            const __m512i vc0 =
                _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(w64)), vshifts), v3);
            const __m512i vc1 =
                _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(w64 >> 32)), vshifts), v3);
            acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vc0), _mm512_loadu_ps(qc + d), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vc1), _mm512_loadu_ps(qc + d + 16), acc1);
        }
        for (; d + 16 <= d_pad; d += 16) {
            uint32_t w32;
            std::memcpy(&w32, code + (d >> 2), 4);
            const __m512i vc =
                _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(w32)), vshifts), v3);
            acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vc), _mm512_loadu_ps(qc + d), acc0);
        }
        dot_qc += static_cast<double>(_mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)));
#elif defined(__AVX2__)
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        const __m256i vshifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i v3 = _mm256_set1_epi32(3);
        for (; d + 16 <= d_pad; d += 16) {
            uint32_t w32;
            std::memcpy(&w32, code + (d >> 2), 4);
            const __m256i vc0 =
                _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w32 & 0xFFFFu)), vshifts), v3);
            const __m256i vc1 =
                _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w32 >> 16)), vshifts), v3);
            acc0 = af_fmadd256(_mm256_cvtepi32_ps(vc0), _mm256_loadu_ps(qc + d), acc0);
            acc1 = af_fmadd256(_mm256_cvtepi32_ps(vc1), _mm256_loadu_ps(qc + d + 8), acc1);
        }
        for (; d + 8 <= d_pad; d += 8) {
            uint16_t w16;
            std::memcpy(&w16, code + (d >> 2), 2);
            const __m256i vc =
                _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w16)), vshifts), v3);
            acc0 = af_fmadd256(_mm256_cvtepi32_ps(vc), _mm256_loadu_ps(qc + d), acc0);
        }
        alignas(32) float a8[8];
        _mm256_store_ps(a8, _mm256_add_ps(acc0, acc1));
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
    out_lb = static_cast<float>(d_est - 2.0 * static_cast<double>(meta.err_bound) * static_cast<double>(qp.q_norm));
}

// Reconstruct FastScan LUT sum into unbiased distance + lower bound for 1 slot.
inline void dist_from_fastscan(int32_t lut_sum, int code_pop_or_csum, const QuantMeta& meta, const QueryPrep& qp,
                               float& out_est, float& out_lb) noexcept {
    // lut_sum * q_scale ≈ sum_d c_d * (q_d - q_lo) = dot(q_c, c) - q_lo * sum(c)
    const double dot_qc = static_cast<double>(lut_sum) * static_cast<double>(qp.q_scale) +
                          static_cast<double>(qp.q_lo) * static_cast<double>(code_pop_or_csum);
    const double est_ip = static_cast<double>(meta.f_rescale) * dot_qc +
                          static_cast<double>(meta.f_qbias) * static_cast<double>(qp.q_sum);
    const double d_est = static_cast<double>(qp.q_norm_sq) + static_cast<double>(meta.f_add) - 2.0 * est_ip;
    out_est = static_cast<float>(d_est);
    out_lb = static_cast<float>(d_est - 2.0 * static_cast<double>(meta.err_bound) * static_cast<double>(qp.q_norm));
}

// Shared 32-slot FastScan block scorer used by MutableSymBlock32 and SymArena.
inline void score32_block(const uint8_t* __restrict__ blk_data, int n_groups, uint32_t valid_mask,
                          const float* __restrict__ f_add, const float* __restrict__ f_rescale,
                          const float* __restrict__ f_qbias, const float* __restrict__ err_bound,
                          const int32_t* __restrict__ csum, const QueryPrep& qp, float out_est[32],
                          float out_lb[32]) noexcept {
    alignas(64) int32_t lut_sums[32];
    fastscan_32(blk_data, qp.lut.data(), n_groups, lut_sums);
#if defined(__AVX512F__)
    const __m512 vqscale = _mm512_set1_ps(qp.q_scale);
    const __m512 vqlo = _mm512_set1_ps(qp.q_lo);
    const __m512 vqsum = _mm512_set1_ps(qp.q_sum);
    const __m512 vqn2 = _mm512_set1_ps(qp.q_norm_sq);
    const __m512 v2qn = _mm512_set1_ps(-2.0f * qp.q_norm);
    const __m512 vneg2 = _mm512_set1_ps(-2.0f);
    const __m512 vinf = _mm512_set1_ps(std::numeric_limits<float>::max());
    for (int off = 0; off < 32; off += 16) {
        const __m512 vlut = _mm512_cvtepi32_ps(_mm512_load_si512(lut_sums + off));
        const __m512 vcsum = _mm512_cvtepi32_ps(_mm512_load_si512(csum + off));
        const __m512 dqc = _mm512_fmadd_ps(vlut, vqscale, _mm512_mul_ps(vqlo, vcsum));
        const __m512 est_ip =
            _mm512_fmadd_ps(_mm512_load_ps(f_rescale + off), dqc, _mm512_mul_ps(_mm512_load_ps(f_qbias + off), vqsum));
        const __m512 d_est = _mm512_fmadd_ps(vneg2, est_ip, _mm512_add_ps(vqn2, _mm512_load_ps(f_add + off)));
        const __m512 d_lb = _mm512_fmadd_ps(_mm512_load_ps(err_bound + off), v2qn, d_est);
        const __mmask16 km = static_cast<__mmask16>(valid_mask >> off);
        _mm512_storeu_ps(out_est + off, _mm512_mask_blend_ps(km, vinf, d_est));
        _mm512_storeu_ps(out_lb + off, _mm512_mask_blend_ps(km, vinf, d_lb));
    }
#elif defined(__AVX2__)
    const __m256 vqscale = _mm256_set1_ps(qp.q_scale);
    const __m256 vqlo = _mm256_set1_ps(qp.q_lo);
    const __m256 vqsum = _mm256_set1_ps(qp.q_sum);
    const __m256 vqn2 = _mm256_set1_ps(qp.q_norm_sq);
    const __m256 v2qn = _mm256_set1_ps(-2.0f * qp.q_norm);
    const __m256 vneg2 = _mm256_set1_ps(-2.0f);
    for (int off = 0; off < 32; off += 8) {
        const __m256 vlut = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(lut_sums + off)));
        const __m256 vcsum = _mm256_cvtepi32_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(csum + off)));
        const __m256 dqc = af_fmadd256(vlut, vqscale, _mm256_mul_ps(vqlo, vcsum));
        const __m256 est_ip =
            af_fmadd256(_mm256_load_ps(f_rescale + off), dqc, _mm256_mul_ps(_mm256_load_ps(f_qbias + off), vqsum));
        const __m256 d_est = af_fmadd256(vneg2, est_ip, _mm256_add_ps(vqn2, _mm256_load_ps(f_add + off)));
        const __m256 d_lb = af_fmadd256(_mm256_load_ps(err_bound + off), v2qn, d_est);
        _mm256_storeu_ps(out_est + off, d_est);
        _mm256_storeu_ps(out_lb + off, d_lb);
    }
    if (valid_mask != 0xFFFFFFFFu) {
        uint32_t inv = ~valid_mask;
        while (inv) {
            const int s = std::countr_zero(inv);
            inv &= inv - 1;
            out_est[s] = std::numeric_limits<float>::max();
            out_lb[s] = std::numeric_limits<float>::max();
        }
    }
#else
    for (int s = 0; s < 32; ++s) {
        if (!((valid_mask >> s) & 1u)) {
            out_est[s] = std::numeric_limits<float>::max();
            out_lb[s] = std::numeric_limits<float>::max();
        } else {
            const QuantMeta m{f_add[s], f_rescale[s], f_qbias[s], err_bound[s]};
            dist_from_fastscan(lut_sums[s], csum[s], m, qp, out_est[s], out_lb[s]);
        }
    }
#endif
}

// Shared O(D/8) in-place column update for 32-slot RaBitQ blocks.
inline void insert_slot_32(int slot, uint32_t nbr_id, const uint8_t* code, const QuantMeta& meta, int bits, int d_pad,
                           int n_groups, uint32_t* nbr_ids, float* f_add, float* f_rescale, float* f_qbias,
                           float* err_bound, int32_t* csum, uint8_t* blk_data) noexcept {
    const size_t su = static_cast<size_t>(slot);
    nbr_ids[su] = nbr_id;
    f_add[su] = meta.f_add;
    f_rescale[su] = meta.f_rescale;
    f_qbias[su] = meta.f_qbias;
    err_bound[su] = meta.err_bound;
    const size_t byte_idx = static_cast<size_t>(slot >> 1);
    const int shift = (slot & 1) * 4;
    const uint8_t keep_mask = static_cast<uint8_t>(0xF0u >> shift);
    int32_t cs = 0;
    if (bits == 1) {
        for (int g = 0; g < n_groups; ++g) {
            uint8_t nib = 0;
            const int base = g * 4;
            for (int k = 0; k < 4 && base + k < d_pad; ++k) {
                const int d = base + k;
                if ((code[d >> 3] >> (d & 7)) & 1u) {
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
    csum[su] = cs;
}

// Mutable 32-neighbor SymphonyQG transposed FastScan block.
struct MutableSymBlock32 {
    int d_pad = 0;
    int bits = 2;
    int n_groups = 0;
    uint32_t valid_mask = 0;
    std::array<uint32_t, 32> nbr_ids{};
    alignas(64) std::array<float, 32> f_add{};
    alignas(64) std::array<float, 32> f_rescale{};
    alignas(64) std::array<float, 32> f_qbias{};
    alignas(64) std::array<float, 32> err_bound{};
    alignas(64) std::array<int32_t, 32> csum{};
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> blk_data;

    void init(int dp, int b) {
        d_pad = dp;
        bits = b;
        const int grp_dims = (b == 1) ? 4 : 2;
        n_groups = (dp + grp_dims - 1) / grp_dims;
        valid_mask = 0;
        nbr_ids.fill(UINT32_MAX);
        f_add.fill(0.0f);
        f_rescale.fill(0.0f);
        f_qbias.fill(0.0f);
        err_bound.fill(0.0f);
        csum.fill(0);
        blk_data.assign(static_cast<size_t>(n_groups) * 16, uint8_t(0));
    }

    // O(D/8) in-place column update
    void insertSlot(int slot, uint32_t nbr_id, const uint8_t* code, const QuantMeta& meta) noexcept {
        if (slot < 0 || slot >= 32) return;
        insert_slot_32(slot, nbr_id, code, meta, bits, d_pad, n_groups, nbr_ids.data(), f_add.data(), f_rescale.data(),
                       f_qbias.data(), err_bound.data(), csum.data(), blk_data.data());
        valid_mask |= (uint32_t{1} << slot);
    }

    // O(1) bitmask clear
    void removeSlot(int slot) noexcept {
        if (slot >= 0 && slot < 32) valid_mask &= ~(uint32_t{1} << slot);
    }

    void score32(const QueryPrep& qp, float out_est[32], float out_lb[32]) const noexcept {
        score32_block(blk_data.data(), n_groups, valid_mask, f_add.data(), f_rescale.data(), f_qbias.data(),
                      err_bound.data(), csum.data(), qp, out_est, out_lb);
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
        __m512 a0 = _mm512_setzero_ps(), a0b = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps(), a1b = _mm512_setzero_ps();
        const __m512 vth = _mm512_set1_ps(thresh);
        for (int s = 0; s < n_slices && active != 0; ++s) {
            const int d_beg = s * kSliceDims;
            const int d_end = std::min(D, d_beg + kSliceDims);
            const float* sp = data.data() + static_cast<size_t>(s) * kSliceDims * 32;
            const bool need_lo = (active & 0xFFFFu) != 0u;
            const bool need_hi = (active >> 16) != 0u;
            int d = d_beg;
            for (; d + 1 < d_end; d += 2) {
                const __m512 qv0 = _mm512_set1_ps(q[d]);
                const __m512 qv1 = _mm512_set1_ps(q[d + 1]);
                const float* row0 = sp + static_cast<size_t>(d - d_beg) * 32;
                const float* row1 = row0 + 32;
                if (need_lo) {
                    const __m512 d0a = _mm512_sub_ps(qv0, _mm512_load_ps(row0));
                    const __m512 d0b = _mm512_sub_ps(qv1, _mm512_load_ps(row1));
                    a0 = _mm512_fmadd_ps(d0a, d0a, a0);
                    a0b = _mm512_fmadd_ps(d0b, d0b, a0b);
                }
                if (need_hi) {
                    const __m512 d1a = _mm512_sub_ps(qv0, _mm512_load_ps(row0 + 16));
                    const __m512 d1b = _mm512_sub_ps(qv1, _mm512_load_ps(row1 + 16));
                    a1 = _mm512_fmadd_ps(d1a, d1a, a1);
                    a1b = _mm512_fmadd_ps(d1b, d1b, a1b);
                }
            }
            if (d < d_end) {
                const __m512 qv = _mm512_set1_ps(q[d]);
                const float* row = sp + static_cast<size_t>(d - d_beg) * 32;
                if (need_lo) {
                    const __m512 d0 = _mm512_sub_ps(qv, _mm512_load_ps(row));
                    a0 = _mm512_fmadd_ps(d0, d0, a0);
                }
                if (need_hi) {
                    const __m512 d1 = _mm512_sub_ps(qv, _mm512_load_ps(row + 16));
                    a1 = _mm512_fmadd_ps(d1, d1, a1);
                }
            }
            if (has_thresh) {
                const __m512 s0 = _mm512_add_ps(a0, a0b);
                const __m512 s1 = _mm512_add_ps(a1, a1b);
                const uint32_t le0 = need_lo ? static_cast<uint32_t>(_mm512_cmp_ps_mask(s0, vth, _CMP_LE_OQ)) : 0u;
                const uint32_t le1 = need_hi ? static_cast<uint32_t>(_mm512_cmp_ps_mask(s1, vth, _CMP_LE_OQ)) : 0u;
                active &= (le0 | (le1 << 16));
            }
        }
        const __m512 vinf = _mm512_set1_ps(std::numeric_limits<float>::max());
        _mm512_storeu_ps(out32, _mm512_mask_blend_ps(static_cast<__mmask16>(valid_mask), vinf, _mm512_add_ps(a0, a0b)));
        _mm512_storeu_ps(out32 + 16,
                         _mm512_mask_blend_ps(static_cast<__mmask16>(valid_mask >> 16), vinf, _mm512_add_ps(a1, a1b)));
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
                const uint32_t le0 =
                    static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(a0, vth, _CMP_LE_OQ))) & 0xFFu;
                const uint32_t le1 =
                    static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(a1, vth, _CMP_LE_OQ))) & 0xFFu;
                const uint32_t le2 =
                    static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(a2, vth, _CMP_LE_OQ))) & 0xFFu;
                const uint32_t le3 =
                    static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(a3, vth, _CMP_LE_OQ))) & 0xFFu;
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
    int d_pad = 0;
    int bits = 2;
    int code_bytes = 0;
    std::vector<float> centroid;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> codes;
    std::vector<QuantMeta> metas;
};

// 2-generation shadow re-quantization ring with per-64K-page atomic generation tags (<2MB scratch).
struct QuantizerRing {
    static constexpr uint32_t kPageBits = 16;
    static constexpr uint32_t kPageSize = 1u << kPageBits;
    static constexpr size_t kMaxPages = 16384;

    std::array<RaBitQStore, 2> slots;
    std::array<std::atomic<uint32_t>, kMaxPages> page_gen{};
    std::atomic<uint32_t> target_gen{0};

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
    void migratePage(uint32_t page_id, size_t total_nodes, const std::vector<float>& new_centroid, int d_pad, int bits,
                     VecFn&& get_rot_vec) {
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
        if (dst.metas.size() < total_nodes) dst.metas.resize(total_nodes);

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
            std::memcpy(dst.codes.data() + beg * static_cast<size_t>(cb), scratch_codes.data(),
                        cnt * static_cast<size_t>(cb));
            std::memcpy(dst.metas.data() + beg, scratch_metas.data(), cnt * sizeof(QuantMeta));
        }
        page_gen[page_id].store(new_g, std::memory_order_release);
        uint32_t cur_t = target_gen.load(std::memory_order_relaxed);
        while (cur_t < new_g && !target_gen.compare_exchange_weak(cur_t, new_g, std::memory_order_release)) {
        }
    }
};

// ============================================================================
// BlockOrthogonalTransform, Inline 1-bit RaBitQ (bit-serial AVX-512 VPOPCNTDQ /
// AVX2 kernels, 16B inline meta), and ExRaBitQ (1+3 bit 2-stage quantizer).
// ============================================================================

inline void wht64_block_scalar(float* x) noexcept {
    for (int len = 1; len < 64; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 64; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
}

#if defined(__AVX512F__)
inline void wht64_block_avx512(float* x) noexcept {
    __m512 v0 = _mm512_loadu_ps(x);
    __m512 v1 = _mm512_loadu_ps(x + 16);
    __m512 v2 = _mm512_loadu_ps(x + 32);
    __m512 v3 = _mm512_loadu_ps(x + 48);
    // Stage len=32 (between (v0,v2) and (v1,v3))
    {
        const __m512 t0 = _mm512_add_ps(v0, v2), t2 = _mm512_sub_ps(v0, v2);
        const __m512 t1 = _mm512_add_ps(v1, v3), t3 = _mm512_sub_ps(v1, v3);
        v0 = t0;
        v1 = t1;
        v2 = t2;
        v3 = t3;
    }
    // Stage len=16 (between (v0,v1) and (v2,v3))
    {
        const __m512 t0 = _mm512_add_ps(v0, v1), t1 = _mm512_sub_ps(v0, v1);
        const __m512 t2 = _mm512_add_ps(v2, v3), t3 = _mm512_sub_ps(v2, v3);
        v0 = t0;
        v1 = t1;
        v2 = t2;
        v3 = t3;
    }
    // Stage len=8 (swap 256-bit halves via vshuff32x4)
    auto stage8 = [](__m512 v) __attribute__((always_inline)) -> __m512 {
        const __m512 sw = _mm512_shuffle_f32x4(v, v, 0x4E);
        return _mm512_mask_blend_ps(0xFF00u, _mm512_add_ps(v, sw), _mm512_sub_ps(sw, v));
    };
    v0 = stage8(v0);
    v1 = stage8(v1);
    v2 = stage8(v2);
    v3 = stage8(v3);
    // Stage len=4 (swap 128-bit halves within each 256-bit lane via vshuff32x4)
    auto stage4 = [](__m512 v) __attribute__((always_inline)) -> __m512 {
        const __m512 sw = _mm512_shuffle_f32x4(v, v, 0xB1);
        return _mm512_mask_blend_ps(0xF0F0u, _mm512_add_ps(v, sw), _mm512_sub_ps(sw, v));
    };
    v0 = stage4(v0);
    v1 = stage4(v1);
    v2 = stage4(v2);
    v3 = stage4(v3);
    // Stage len=2
    auto stage2 = [](__m512 v) __attribute__((always_inline)) -> __m512 {
        const __m512 sw = _mm512_permute_ps(v, 0x4E);
        return _mm512_mask_blend_ps(0xCCCCu, _mm512_add_ps(v, sw), _mm512_sub_ps(sw, v));
    };
    v0 = stage2(v0);
    v1 = stage2(v1);
    v2 = stage2(v2);
    v3 = stage2(v3);
    // Stage len=1
    auto stage1 = [](__m512 v) __attribute__((always_inline)) -> __m512 {
        const __m512 sw = _mm512_permute_ps(v, 0xB1);
        return _mm512_mask_blend_ps(0xAAAAu, _mm512_add_ps(v, sw), _mm512_sub_ps(sw, v));
    };
    v0 = stage1(v0);
    v1 = stage1(v1);
    v2 = stage1(v2);
    v3 = stage1(v3);
    _mm512_storeu_ps(x, v0);
    _mm512_storeu_ps(x + 16, v1);
    _mm512_storeu_ps(x + 32, v2);
    _mm512_storeu_ps(x + 48, v3);
}
#endif

// Deterministic orthogonal transform for d_pad = 64 * k (zero power-of-2 waste):
// two rounds of Rademacher sign-flips + WHT64 with deterministic cross-block transpose permutation.
struct BlockOrthogonalTransform {
    int dim_in = 0;
    int d_pad = 0;
    int n_blocks = 0;
    std::vector<float, AlignedAlloc<float, 64>> s1_scaled; // [d_pad], +- 1/8
    std::vector<float, AlignedAlloc<float, 64>> s2_scaled; // [d_pad], +- 1/8
    std::vector<float, AlignedAlloc<float, 64>> s3_scaled; // [d_pad], +- 1/8 (used when n_blocks > 64)

    void init(int dim, uint64_t seed = 0x5241424954513031ULL) {
        dim_in = dim;
        d_pad = (dim + 63) & ~63;
        if (d_pad == 0) d_pad = 64;
        n_blocks = d_pad / 64;
        s1_scaled.resize(static_cast<size_t>(d_pad));
        s2_scaled.resize(static_cast<size_t>(d_pad));
        std::mt19937_64 rng(seed);
        constexpr float inv8 = 0.125f;
        for (int i = 0; i < d_pad; ++i) {
            s1_scaled[static_cast<size_t>(i)] = (rng() & 1u) ? inv8 : -inv8;
            s2_scaled[static_cast<size_t>(i)] = (rng() & 1u) ? inv8 : -inv8;
        }
        if (n_blocks > 64) {
            s3_scaled.resize(static_cast<size_t>(d_pad));
            for (int i = 0; i < d_pad; ++i) {
                s3_scaled[static_cast<size_t>(i)] = (rng() & 1u) ? inv8 : -inv8;
            }
        } else {
            s3_scaled.clear();
        }
    }

    // Transform in[0..min(in_len, d_pad)-1] (zero-padded to d_pad) into out[0..d_pad-1].
    // out may NOT alias scratch buffers internally; in == out is safe.
    void apply(const float* in, int in_len, float* out) const {
        if (d_pad <= 0) return;
        const int copy_n = std::min(in_len, d_pad);
        static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_buf;
        if (static_cast<int>(tl_buf.size()) < d_pad) tl_buf.resize(static_cast<size_t>(d_pad));
        float* buf = tl_buf.data();

        const float* s1 = s1_scaled.data();
        const float* s2 = s2_scaled.data();
        int i = 0;
#if defined(__AVX512F__)
        for (; i + 16 <= copy_n; i += 16) {
            _mm512_storeu_ps(buf + i, _mm512_mul_ps(_mm512_loadu_ps(in + i), _mm512_loadu_ps(s1 + i)));
        }
#elif defined(__AVX2__)
        for (; i + 8 <= copy_n; i += 8) {
            _mm256_storeu_ps(buf + i, _mm256_mul_ps(_mm256_loadu_ps(in + i), _mm256_loadu_ps(s1 + i)));
        }
#endif
        for (; i < copy_n; ++i) buf[i] = in[i] * s1[i];
        for (; i < d_pad; ++i) buf[i] = 0.0f;

        for (int b = 0; b < n_blocks; ++b) {
#if defined(__AVX512F__)
            wht64_block_avx512(buf + b * 64);
#else
            wht64_block_scalar(buf + b * 64);
#endif
        }
        if (n_blocks == 1) {
            std::memcpy(out, buf, static_cast<size_t>(d_pad) * sizeof(float));
            return;
        }
        // Transpose bijection [n_blocks x 64] -> [64 x n_blocks] combined with s2 sign scaling.
        for (int b = 0; b < n_blocks; ++b) {
            const float* src = buf + b * 64;
            for (int r = 0; r < 64; ++r) {
                const int dst_idx = r * n_blocks + b;
                out[dst_idx] = src[r] * s2[dst_idx];
            }
        }
        for (int b = 0; b < n_blocks; ++b) {
#if defined(__AVX512F__)
            wht64_block_avx512(out + b * 64);
#else
            wht64_block_scalar(out + b * 64);
#endif
        }
        if (n_blocks > 64) {
            // Additional coprime-stride scatter for ultra-high D (>4096) so every block mixes globally.
            const float* s3 = s3_scaled.data();
            const int step = 131; // odd, coprime if not dividing d_pad; adjust below if needed
            int use_step = step;
            while (std::gcd(use_step, d_pad) != 1) use_step += 2;
            for (int idx = 0; idx < d_pad; ++idx) {
                const int dst_idx = static_cast<int>((static_cast<int64_t>(idx) * use_step) % d_pad);
                buf[dst_idx] = out[idx] * s3[dst_idx];
            }
            for (int b = 0; b < n_blocks; ++b) {
#if defined(__AVX512F__)
                wht64_block_avx512(buf + b * 64);
#else
                wht64_block_scalar(buf + b * 64);
#endif
            }
            std::memcpy(out, buf, static_cast<size_t>(d_pad) * sizeof(float));
        }
    }
};

// Packed 16-byte metadata placed inline immediately after [d_pad / 8] 1-bit code bytes.
// Exploits 1-bit RaBitQ identity f_qbias == -0.5 * f_rescale so no extra bytes are needed.
struct InlineMeta1b {
    float f_add = 0.0f;     // ||x_c||^2
    float f_rescale = 0.0f; // 2 * ||x_c|| / (cos_xo * sqrt(d_pad))
    float f_pop = 0.0f;     // f_rescale * popcount(code)
    float err_bound = 0.0f; // ||x_c|| * sqrt(max(0, 1 - cos_xo^2)) / cos_xo
};
static_assert(sizeof(InlineMeta1b) == 16);

inline constexpr size_t rec_bytes_1b(int d_pad) noexcept {
    return static_cast<size_t>(d_pad / 8) + sizeof(InlineMeta1b);
}

struct QueryPrep1b {
    float q_norm_sq = 0.0f;
    float q_norm = 0.0f;
    float q_lo = 0.0f;
    float q_delta = 0.0f;
    float q_bias_term = 0.0f;   // -0.5 * sum(q_c)
    float stat_err_mult = 0.0f; // 2 * ||q_c|| / sqrt(max(1, d_pad - 1))
    float q_err_mult = 0.0f;    // sqrt(d_pad) * ||q_c - q_hat||_2
    int d_pad = 0;
    int n_bytes = 0;      // d_pad / 8
    int plane_stride = 0; // n_bytes rounded up to 64B
    std::vector<float, AlignedAlloc<float, 64>> q_centered;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> q_planes; // [4 * plane_stride]
};

inline void prepare_query_1b(const float* q_rot, const float* centroid, int d_pad, QueryPrep1b& qp) {
    qp.d_pad = d_pad;
    qp.n_bytes = d_pad / 8;
    qp.plane_stride = (qp.n_bytes + 63) & ~63;
    qp.q_centered.resize(static_cast<size_t>(d_pad));
    qp.q_planes.assign(static_cast<size_t>(4) * qp.plane_stride, uint8_t(0));

    double nsq = 0.0, qsum = 0.0;
    float qmin = std::numeric_limits<float>::max();
    float qmax = std::numeric_limits<float>::lowest();
    int d = 0;
#if defined(__AVX512F__)
    if (d_pad >= 16) {
        __m512 vmin = _mm512_set1_ps(qmin);
        __m512 vmax = _mm512_set1_ps(qmax);
        __m512d vnsq = _mm512_setzero_pd(), vqsm = _mm512_setzero_pd();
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
        __m256d vnsq = _mm256_setzero_pd(), vqsm = _mm256_setzero_pd();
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
        qmin = std::min(qmin, hmin_ps_avx2(vmin));
        qmax = std::max(qmax, hmax_ps_avx2(vmax));
        alignas(32) double d4[4];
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
    qp.q_bias_term = static_cast<float>(-0.5 * qsum);
    qp.stat_err_mult = 2.0f * qp.q_norm / std::sqrt(std::max(1.0f, static_cast<float>(d_pad - 1)));
    qp.q_lo = qmin;
    const float span = std::max(qmax - qmin, 1e-8f);
    qp.q_delta = span / 15.0f;
    const float inv_delta = 15.0f / span;

    uint8_t* __restrict__ p0 = qp.q_planes.data();
    uint8_t* __restrict__ p1 = p0 + qp.plane_stride;
    uint8_t* __restrict__ p2 = p1 + qp.plane_stride;
    uint8_t* __restrict__ p3 = p2 + qp.plane_stride;
    double qerr_sq = 0.0;

    int j = 0;
#if defined(__AVX512F__)
    {
        const __m512 vqlo = _mm512_set1_ps(qp.q_lo);
        const __m512 vinvs = _mm512_set1_ps(inv_delta);
        const __m512 vdelta = _mm512_set1_ps(qp.q_delta);
        const __m512 vhalf = _mm512_set1_ps(0.5f);
        const __m512 v0 = _mm512_setzero_ps();
        const __m512 v15 = _mm512_set1_ps(15.0f);
        const __m512i vb0 = _mm512_set1_epi32(1);
        const __m512i vb1 = _mm512_set1_epi32(2);
        const __m512i vb2 = _mm512_set1_epi32(4);
        const __m512i vb3 = _mm512_set1_epi32(8);
        __m512 verr = _mm512_setzero_ps();
        for (; j + 16 <= d_pad; j += 16) {
            const __m512 qc = _mm512_load_ps(qp.q_centered.data() + j);
            __m512 uf = _mm512_floor_ps(_mm512_fmadd_ps(_mm512_sub_ps(qc, vqlo), vinvs, vhalf));
            uf = _mm512_min_ps(v15, _mm512_max_ps(v0, uf));
            const __m512 err = _mm512_sub_ps(qc, _mm512_fmadd_ps(uf, vdelta, vqlo));
            verr = _mm512_fmadd_ps(err, err, verr);
            const __m512i ui = _mm512_cvttps_epi32(uf);
            const uint16_t m0 = static_cast<uint16_t>(_mm512_test_epi32_mask(ui, vb0));
            const uint16_t m1 = static_cast<uint16_t>(_mm512_test_epi32_mask(ui, vb1));
            const uint16_t m2 = static_cast<uint16_t>(_mm512_test_epi32_mask(ui, vb2));
            const uint16_t m3 = static_cast<uint16_t>(_mm512_test_epi32_mask(ui, vb3));
            const size_t b = static_cast<size_t>(j >> 3);
            std::memcpy(p0 + b, &m0, 2);
            std::memcpy(p1 + b, &m1, 2);
            std::memcpy(p2 + b, &m2, 2);
            std::memcpy(p3 + b, &m3, 2);
        }
        qerr_sq += static_cast<double>(_mm512_reduce_add_ps(verr));
    }
#elif defined(__AVX2__)
    {
        const __m256 vqlo = _mm256_set1_ps(qp.q_lo);
        const __m256 vinvs = _mm256_set1_ps(inv_delta);
        const __m256 vdelta = _mm256_set1_ps(qp.q_delta);
        const __m256 vhalf = _mm256_set1_ps(0.5f);
        const __m256 v0 = _mm256_setzero_ps();
        const __m256 v15 = _mm256_set1_ps(15.0f);
        __m256 verr = _mm256_setzero_ps();
        for (; j + 8 <= d_pad; j += 8) {
            const __m256 qc = _mm256_load_ps(qp.q_centered.data() + j);
            __m256 uf = _mm256_floor_ps(af_fmadd256(_mm256_sub_ps(qc, vqlo), vinvs, vhalf));
            uf = _mm256_min_ps(v15, _mm256_max_ps(v0, uf));
            const __m256 err = _mm256_sub_ps(qc, af_fmadd256(uf, vdelta, vqlo));
            verr = af_fmadd256(err, err, verr);
            const __m256i ui = _mm256_cvttps_epi32(uf);
            const size_t b = static_cast<size_t>(j >> 3);
            p0[b] = static_cast<uint8_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_slli_epi32(ui, 31))));
            p1[b] = static_cast<uint8_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_slli_epi32(ui, 30))));
            p2[b] = static_cast<uint8_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_slli_epi32(ui, 29))));
            p3[b] = static_cast<uint8_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_slli_epi32(ui, 28))));
        }
        qerr_sq += static_cast<double>(hsum_ps_avx2(verr));
    }
#endif
    for (; j + 8 <= d_pad; j += 8) {
        uint8_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        for (int k = 0; k < 8; ++k) {
            const float qc = qp.q_centered[static_cast<size_t>(j + k)];
            const int u = std::clamp(static_cast<int>(std::floor((qc - qp.q_lo) * inv_delta + 0.5f)), 0, 15);
            const float e = qc - (qp.q_lo + qp.q_delta * static_cast<float>(u));
            qerr_sq += static_cast<double>(e) * e;
            b0 |= static_cast<uint8_t>((u & 1) << k);
            b1 |= static_cast<uint8_t>(((u >> 1) & 1) << k);
            b2 |= static_cast<uint8_t>(((u >> 2) & 1) << k);
            b3 |= static_cast<uint8_t>(((u >> 3) & 1) << k);
        }
        const size_t b = static_cast<size_t>(j >> 3);
        p0[b] = b0;
        p1[b] = b1;
        p2[b] = b2;
        p3[b] = b3;
    }
    qp.q_err_mult = std::sqrt(static_cast<float>(d_pad)) * static_cast<float>(std::sqrt(qerr_sq));
}

inline void encode_inline_1b(const float* x_rot, const float* centroid, int d_pad, uint8_t* out_rec) {
    const int n_bytes = d_pad / 8;
    std::memset(out_rec, 0, static_cast<size_t>(n_bytes));
    static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_xc;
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
        xc[d] = v;
        nsq += static_cast<double>(v) * v;
    }

    InlineMeta1b meta{};
    meta.f_add = static_cast<float>(nsq);
    const double norm_x = std::sqrt(nsq);
    if (norm_x < 1e-12) {
        std::memcpy(out_rec + n_bytes, &meta, sizeof(InlineMeta1b));
        return;
    }

    double ip_xo = 0.0;
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d_pad));
    int pop = 0;
    int dd = 0;
#if defined(__AVX512F__)
    {
        const __m512 vzero = _mm512_setzero_ps();
        const __m512 vmask_sign = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
        __m512 vabs = _mm512_setzero_ps();
        for (; dd + 16 <= d_pad; dd += 16) {
            const __m512 v = _mm512_loadu_ps(xc + dd);
            const uint16_t bits16 = static_cast<uint16_t>(_mm512_cmp_ps_mask(v, vzero, _CMP_GE_OQ));
            std::memcpy(out_rec + (dd >> 3), &bits16, 2);
            pop += std::popcount(bits16);
            vabs = _mm512_add_ps(vabs, _mm512_and_ps(v, vmask_sign));
        }
        ip_xo += static_cast<double>(_mm512_reduce_add_ps(vabs)) * inv_sqrt_d;
    }
#elif defined(__AVX2__)
    {
        const __m256 vzero = _mm256_setzero_ps();
        const __m256 vmask_sign = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 vabs = _mm256_setzero_ps();
        for (; dd + 8 <= d_pad; dd += 8) {
            const __m256 v = _mm256_loadu_ps(xc + dd);
            const uint8_t b8 = static_cast<uint8_t>(_mm256_movemask_ps(_mm256_cmp_ps(v, vzero, _CMP_GE_OQ)));
            out_rec[dd >> 3] = b8;
            pop += std::popcount(b8);
            vabs = _mm256_add_ps(vabs, _mm256_and_ps(v, vmask_sign));
        }
        ip_xo += static_cast<double>(hsum_ps_avx2(vabs)) * inv_sqrt_d;
    }
#endif
    for (; dd < d_pad; ++dd) {
        if (xc[dd] >= 0.0f) {
            out_rec[dd >> 3] |= static_cast<uint8_t>(1u << (dd & 7));
            ++pop;
            ip_xo += static_cast<double>(xc[dd]) * inv_sqrt_d;
        } else {
            ip_xo -= static_cast<double>(xc[dd]) * inv_sqrt_d;
        }
    }
    const double cos_xo = std::max(ip_xo / norm_x, 1e-6);
    const double scale = norm_x / (cos_xo * std::sqrt(static_cast<double>(d_pad)));
    meta.f_rescale = static_cast<float>(2.0 * scale);
    meta.f_pop = static_cast<float>(2.0 * scale * static_cast<double>(pop));
    meta.err_bound = static_cast<float>(norm_x * std::sqrt(std::max(0.0, 1.0 - cos_xo * cos_xo)) / cos_xo);
    std::memcpy(out_rec + n_bytes, &meta, sizeof(InlineMeta1b));
}

inline uint32_t ip_u4_1b(const uint8_t* __restrict__ code, const QueryPrep1b& qp) noexcept {
    const int n_bytes = qp.n_bytes;
    const size_t ps = static_cast<size_t>(qp.plane_stride);
    const uint8_t* __restrict__ p0 = qp.q_planes.data();
    const uint8_t* __restrict__ p1 = p0 + ps;
    const uint8_t* __restrict__ p2 = p1 + ps;
    const uint8_t* __restrict__ p3 = p2 + ps;
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    int off = 0;
    for (; off + 64 <= n_bytes; off += 64) {
        const __m512i vc = _mm512_loadu_si512(reinterpret_cast<const void*>(code + off));
        const __m512i c0 =
            _mm512_popcnt_epi64(_mm512_and_si512(vc, _mm512_load_si512(reinterpret_cast<const void*>(p0 + off))));
        const __m512i c1 =
            _mm512_popcnt_epi64(_mm512_and_si512(vc, _mm512_load_si512(reinterpret_cast<const void*>(p1 + off))));
        const __m512i c2 =
            _mm512_popcnt_epi64(_mm512_and_si512(vc, _mm512_load_si512(reinterpret_cast<const void*>(p2 + off))));
        const __m512i c3 =
            _mm512_popcnt_epi64(_mm512_and_si512(vc, _mm512_load_si512(reinterpret_cast<const void*>(p3 + off))));
        acc0 = _mm512_add_epi64(acc0, _mm512_add_epi64(c0, _mm512_slli_epi64(c2, 2)));
        acc1 = _mm512_add_epi64(acc1, _mm512_add_epi64(c1, _mm512_slli_epi64(c3, 2)));
    }
    if (off < n_bytes) {
        const int rem_words = (n_bytes - off) / 8;
        const __mmask8 km = static_cast<__mmask8>((1u << rem_words) - 1u);
        const __m512i vc = _mm512_maskz_loadu_epi64(km, reinterpret_cast<const void*>(code + off));
        const __m512i c0 =
            _mm512_popcnt_epi64(_mm512_and_si512(vc, _mm512_load_si512(reinterpret_cast<const void*>(p0 + off))));
        const __m512i c1 =
            _mm512_popcnt_epi64(_mm512_and_si512(vc, _mm512_load_si512(reinterpret_cast<const void*>(p1 + off))));
        const __m512i c2 =
            _mm512_popcnt_epi64(_mm512_and_si512(vc, _mm512_load_si512(reinterpret_cast<const void*>(p2 + off))));
        const __m512i c3 =
            _mm512_popcnt_epi64(_mm512_and_si512(vc, _mm512_load_si512(reinterpret_cast<const void*>(p3 + off))));
        acc0 = _mm512_add_epi64(acc0, _mm512_add_epi64(c0, _mm512_slli_epi64(c2, 2)));
        acc1 = _mm512_add_epi64(acc1, _mm512_add_epi64(c1, _mm512_slli_epi64(c3, 2)));
    }
    return static_cast<uint32_t>(_mm512_reduce_add_epi64(_mm512_add_epi64(acc0, _mm512_slli_epi64(acc1, 1))));
#elif defined(__AVX2__)
    const __m256i pop_lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1,
                                             2, 2, 3, 2, 3, 3, 4);
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    auto pop32 = [&](__m256i x) __attribute__((always_inline)) -> __m256i {
        const __m256i lo = _mm256_shuffle_epi8(pop_lut, _mm256_and_si256(x, m0f));
        const __m256i hi = _mm256_shuffle_epi8(pop_lut, _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f));
        return _mm256_add_epi8(lo, hi);
    };
    __m256i acc64 = _mm256_setzero_si256();
    int off = 0;
    for (; off + 64 <= n_bytes; off += 64) {
        const __m256i vc0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code + off));
        const __m256i vc1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code + off + 32));
        auto sum2_p = [&](const uint8_t* qp_p) __attribute__((always_inline)) -> __m256i {
            const __m256i a =
                pop32(_mm256_and_si256(vc0, _mm256_load_si256(reinterpret_cast<const __m256i*>(qp_p + off))));
            const __m256i b =
                pop32(_mm256_and_si256(vc1, _mm256_load_si256(reinterpret_cast<const __m256i*>(qp_p + off + 32))));
            return _mm256_add_epi8(a, b); // [0..16] per byte
        };
        __m256i u8 = sum2_p(p3);                                   // <= 16
        u8 = _mm256_add_epi8(_mm256_add_epi8(u8, u8), sum2_p(p2)); // <= 48
        u8 = _mm256_add_epi8(_mm256_add_epi8(u8, u8), sum2_p(p1)); // <= 112
        u8 = _mm256_add_epi8(_mm256_add_epi8(u8, u8), sum2_p(p0)); // <= 240 <= 255
        acc64 = _mm256_add_epi64(acc64, _mm256_sad_epu8(u8, zero));
    }
    if (off + 32 <= n_bytes) {
        const __m256i vc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code + off));
        __m256i u8 = pop32(_mm256_and_si256(vc, _mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + off))));
        u8 =
            _mm256_add_epi8(_mm256_add_epi8(u8, u8),
                            pop32(_mm256_and_si256(vc, _mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + off)))));
        u8 =
            _mm256_add_epi8(_mm256_add_epi8(u8, u8),
                            pop32(_mm256_and_si256(vc, _mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + off)))));
        u8 =
            _mm256_add_epi8(_mm256_add_epi8(u8, u8),
                            pop32(_mm256_and_si256(vc, _mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + off)))));
        acc64 = _mm256_add_epi64(acc64, _mm256_sad_epu8(u8, zero));
        off += 32;
    }
    alignas(32) uint64_t q4[4];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4), acc64);
    uint64_t total = q4[0] + q4[1] + q4[2] + q4[3];
    for (; off + 8 <= n_bytes; off += 8) {
        uint64_t w, qp0, qp1, qp2, qp3;
        std::memcpy(&w, code + off, 8);
        std::memcpy(&qp0, p0 + off, 8);
        std::memcpy(&qp1, p1 + off, 8);
        std::memcpy(&qp2, p2 + off, 8);
        std::memcpy(&qp3, p3 + off, 8);
        total += static_cast<uint64_t>(std::popcount(w & qp0)) + (static_cast<uint64_t>(std::popcount(w & qp1)) << 1) +
                 (static_cast<uint64_t>(std::popcount(w & qp2)) << 2) +
                 (static_cast<uint64_t>(std::popcount(w & qp3)) << 3);
    }
    return static_cast<uint32_t>(total);
#else
    uint64_t total = 0;
    for (int off = 0; off + 8 <= n_bytes; off += 8) {
        uint64_t w, qp0, qp1, qp2, qp3;
        std::memcpy(&w, code + off, 8);
        std::memcpy(&qp0, p0 + off, 8);
        std::memcpy(&qp1, p1 + off, 8);
        std::memcpy(&qp2, p2 + off, 8);
        std::memcpy(&qp3, p3 + off, 8);
        total += static_cast<uint64_t>(std::popcount(w & qp0)) + (static_cast<uint64_t>(std::popcount(w & qp1)) << 1) +
                 (static_cast<uint64_t>(std::popcount(w & qp2)) << 2) +
                 (static_cast<uint64_t>(std::popcount(w & qp3)) << 3);
    }
    return static_cast<uint32_t>(total);
#endif
}

inline void reconstruct_1b_dist(uint32_t dot_u4, const InlineMeta1b& m, const QueryPrep1b& qp, float c_err,
                                float& out_est, float& out_lb) noexcept {
    const float est_ip = m.f_rescale * (qp.q_delta * static_cast<float>(dot_u4) + qp.q_bias_term) + m.f_pop * qp.q_lo;
    const float est = qp.q_norm_sq + m.f_add - 2.0f * est_ip;
    out_est = est;
    if (c_err > 0.0f) {
        out_lb = est - c_err * qp.stat_err_mult * m.err_bound;
    } else {
        out_lb = est - 2.0f * m.err_bound * qp.q_norm - m.f_rescale * qp.q_err_mult;
    }
}

inline void score1x_inline_1b(const uint8_t* __restrict__ rec, const QueryPrep1b& qp, float c_err, float& out_est,
                              float& out_lb) noexcept {
    const uint32_t dot_u4 = ip_u4_1b(rec, qp);
    InlineMeta1b m;
    std::memcpy(&m, rec + qp.n_bytes, sizeof(InlineMeta1b));
    reconstruct_1b_dist(dot_u4, m, qp, c_err, out_est, out_lb);
}

inline void score4x_inline_1b(const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
                              const uint8_t* __restrict__ r2, const uint8_t* __restrict__ r3, const QueryPrep1b& qp,
                              float c_err, float out_est[4], float out_lb[4]) noexcept {
    const int n_bytes = qp.n_bytes;
    const size_t ps = static_cast<size_t>(qp.plane_stride);
    const uint8_t* __restrict__ p0 = qp.q_planes.data();
    const uint8_t* __restrict__ p1 = p0 + ps;
    const uint8_t* __restrict__ p2 = p1 + ps;
    const uint8_t* __restrict__ p3 = p2 + ps;
    uint32_t dots[4] = {};

#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    __m512i b0 = _mm512_setzero_si512(), b1 = _mm512_setzero_si512();
    __m512i b2 = _mm512_setzero_si512(), b3 = _mm512_setzero_si512();
    const uint8_t* ptrs[4] = {r0, r1, r2, r3};
    int off = 0;
    auto step_chunk = [&](__m512i qp0, __m512i qp1, __m512i qp2, __m512i qp3, __m512i vc0, __m512i vc1, __m512i vc2,
                          __m512i vc3) __attribute__((always_inline)) {
        a0 = _mm512_add_epi64(a0,
                              _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc0, qp0)),
                                               _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc0, qp2)), 2)));
        b0 = _mm512_add_epi64(b0,
                              _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc0, qp1)),
                                               _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc0, qp3)), 2)));
        a1 = _mm512_add_epi64(a1,
                              _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc1, qp0)),
                                               _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc1, qp2)), 2)));
        b1 = _mm512_add_epi64(b1,
                              _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc1, qp1)),
                                               _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc1, qp3)), 2)));
        a2 = _mm512_add_epi64(a2,
                              _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc2, qp0)),
                                               _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc2, qp2)), 2)));
        b2 = _mm512_add_epi64(b2,
                              _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc2, qp1)),
                                               _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc2, qp3)), 2)));
        a3 = _mm512_add_epi64(a3,
                              _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc3, qp0)),
                                               _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc3, qp2)), 2)));
        b3 = _mm512_add_epi64(b3,
                              _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc3, qp1)),
                                               _mm512_slli_epi64(_mm512_popcnt_epi64(_mm512_and_si512(vc3, qp3)), 2)));
    };
    for (; off + 64 <= n_bytes; off += 64) {
        const __m512i qp0 = _mm512_load_si512(reinterpret_cast<const void*>(p0 + off));
        const __m512i qp1 = _mm512_load_si512(reinterpret_cast<const void*>(p1 + off));
        const __m512i qp2 = _mm512_load_si512(reinterpret_cast<const void*>(p2 + off));
        const __m512i qp3 = _mm512_load_si512(reinterpret_cast<const void*>(p3 + off));
        step_chunk(qp0, qp1, qp2, qp3, _mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[0] + off)),
                   _mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[1] + off)),
                   _mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[2] + off)),
                   _mm512_loadu_si512(reinterpret_cast<const void*>(ptrs[3] + off)));
    }
    if (off < n_bytes) {
        const int rem_words = (n_bytes - off) / 8;
        const __mmask8 km = static_cast<__mmask8>((1u << rem_words) - 1u);
        const __m512i qp0 = _mm512_load_si512(reinterpret_cast<const void*>(p0 + off));
        const __m512i qp1 = _mm512_load_si512(reinterpret_cast<const void*>(p1 + off));
        const __m512i qp2 = _mm512_load_si512(reinterpret_cast<const void*>(p2 + off));
        const __m512i qp3 = _mm512_load_si512(reinterpret_cast<const void*>(p3 + off));
        step_chunk(qp0, qp1, qp2, qp3, _mm512_maskz_loadu_epi64(km, reinterpret_cast<const void*>(ptrs[0] + off)),
                   _mm512_maskz_loadu_epi64(km, reinterpret_cast<const void*>(ptrs[1] + off)),
                   _mm512_maskz_loadu_epi64(km, reinterpret_cast<const void*>(ptrs[2] + off)),
                   _mm512_maskz_loadu_epi64(km, reinterpret_cast<const void*>(ptrs[3] + off)));
    }
    dots[0] = static_cast<uint32_t>(_mm512_reduce_add_epi64(_mm512_add_epi64(a0, _mm512_slli_epi64(b0, 1))));
    dots[1] = static_cast<uint32_t>(_mm512_reduce_add_epi64(_mm512_add_epi64(a1, _mm512_slli_epi64(b1, 1))));
    dots[2] = static_cast<uint32_t>(_mm512_reduce_add_epi64(_mm512_add_epi64(a2, _mm512_slli_epi64(b2, 1))));
    dots[3] = static_cast<uint32_t>(_mm512_reduce_add_epi64(_mm512_add_epi64(a3, _mm512_slli_epi64(b3, 1))));
#elif defined(__AVX2__)
    const __m256i pop_lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1,
                                             2, 2, 3, 2, 3, 3, 4);
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    auto pop32 = [&](__m256i x) __attribute__((always_inline)) -> __m256i {
        const __m256i lo = _mm256_shuffle_epi8(pop_lut, _mm256_and_si256(x, m0f));
        const __m256i hi = _mm256_shuffle_epi8(pop_lut, _mm256_and_si256(_mm256_srli_epi16(x, 4), m0f));
        return _mm256_add_epi8(lo, hi);
    };
    const uint8_t* ptrs[4] = {r0, r1, r2, r3};
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256(), acc3 = _mm256_setzero_si256();
    int off = 0;
    for (; off + 64 <= n_bytes; off += 64) {
        const __m256i q0a = _mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + off));
        const __m256i q0b = _mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + off + 32));
        const __m256i q1a = _mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + off));
        const __m256i q1b = _mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + off + 32));
        const __m256i q2a = _mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + off));
        const __m256i q2b = _mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + off + 32));
        const __m256i q3a = _mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + off));
        const __m256i q3b = _mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + off + 32));
        auto do_one64 = [&](const uint8_t* rp) __attribute__((always_inline)) -> __m256i {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp + off));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp + off + 32));
            __m256i u = _mm256_add_epi8(pop32(_mm256_and_si256(va, q3a)), pop32(_mm256_and_si256(vb, q3b)));
            u = _mm256_add_epi8(_mm256_add_epi8(u, u),
                                _mm256_add_epi8(pop32(_mm256_and_si256(va, q2a)), pop32(_mm256_and_si256(vb, q2b))));
            u = _mm256_add_epi8(_mm256_add_epi8(u, u),
                                _mm256_add_epi8(pop32(_mm256_and_si256(va, q1a)), pop32(_mm256_and_si256(vb, q1b))));
            u = _mm256_add_epi8(_mm256_add_epi8(u, u),
                                _mm256_add_epi8(pop32(_mm256_and_si256(va, q0a)), pop32(_mm256_and_si256(vb, q0b))));
            return _mm256_sad_epu8(u, zero);
        };
        acc0 = _mm256_add_epi64(acc0, do_one64(ptrs[0]));
        acc1 = _mm256_add_epi64(acc1, do_one64(ptrs[1]));
        acc2 = _mm256_add_epi64(acc2, do_one64(ptrs[2]));
        acc3 = _mm256_add_epi64(acc3, do_one64(ptrs[3]));
    }
    if (off + 32 <= n_bytes) {
        const __m256i q0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + off));
        const __m256i q1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + off));
        const __m256i q2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + off));
        const __m256i q3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + off));
        auto do_one32 = [&](const uint8_t* rp) __attribute__((always_inline)) -> __m256i {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rp + off));
            __m256i u = pop32(_mm256_and_si256(v, q3));
            u = _mm256_add_epi8(_mm256_add_epi8(u, u), pop32(_mm256_and_si256(v, q2)));
            u = _mm256_add_epi8(_mm256_add_epi8(u, u), pop32(_mm256_and_si256(v, q1)));
            u = _mm256_add_epi8(_mm256_add_epi8(u, u), pop32(_mm256_and_si256(v, q0)));
            return _mm256_sad_epu8(u, zero);
        };
        acc0 = _mm256_add_epi64(acc0, do_one32(ptrs[0]));
        acc1 = _mm256_add_epi64(acc1, do_one32(ptrs[1]));
        acc2 = _mm256_add_epi64(acc2, do_one32(ptrs[2]));
        acc3 = _mm256_add_epi64(acc3, do_one32(ptrs[3]));
        off += 32;
    }
    auto hsum64 = [](__m256i v) __attribute__((always_inline)) -> uint64_t {
        alignas(32) uint64_t q4[4];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4), v);
        return q4[0] + q4[1] + q4[2] + q4[3];
    };
    dots[0] = static_cast<uint32_t>(hsum64(acc0));
    dots[1] = static_cast<uint32_t>(hsum64(acc1));
    dots[2] = static_cast<uint32_t>(hsum64(acc2));
    dots[3] = static_cast<uint32_t>(hsum64(acc3));
    for (; off + 8 <= n_bytes; off += 8) {
        uint64_t qp0, qp1, qp2, qp3;
        std::memcpy(&qp0, p0 + off, 8);
        std::memcpy(&qp1, p1 + off, 8);
        std::memcpy(&qp2, p2 + off, 8);
        std::memcpy(&qp3, p3 + off, 8);
        for (int b = 0; b < 4; ++b) {
            uint64_t w;
            std::memcpy(&w, ptrs[b] + off, 8);
            dots[b] += static_cast<uint32_t>(std::popcount(w & qp0)) +
                       (static_cast<uint32_t>(std::popcount(w & qp1)) << 1) +
                       (static_cast<uint32_t>(std::popcount(w & qp2)) << 2) +
                       (static_cast<uint32_t>(std::popcount(w & qp3)) << 3);
        }
    }
#else
    const uint8_t* ptrs[4] = {r0, r1, r2, r3};
    for (int off = 0; off + 8 <= n_bytes; off += 8) {
        uint64_t qp0, qp1, qp2, qp3;
        std::memcpy(&qp0, p0 + off, 8);
        std::memcpy(&qp1, p1 + off, 8);
        std::memcpy(&qp2, p2 + off, 8);
        std::memcpy(&qp3, p3 + off, 8);
        for (int b = 0; b < 4; ++b) {
            uint64_t w;
            std::memcpy(&w, ptrs[b] + off, 8);
            dots[b] += static_cast<uint32_t>(std::popcount(w & qp0)) +
                       (static_cast<uint32_t>(std::popcount(w & qp1)) << 1) +
                       (static_cast<uint32_t>(std::popcount(w & qp2)) << 2) +
                       (static_cast<uint32_t>(std::popcount(w & qp3)) << 3);
        }
    }
#endif

    const uint8_t* recs[4] = {r0, r1, r2, r3};
    if (c_err > 0.0f) {
        const float coeff = c_err * qp.stat_err_mult;
        for (int b = 0; b < 4; ++b) {
            InlineMeta1b m;
            std::memcpy(&m, recs[b] + n_bytes, sizeof(InlineMeta1b));
            const float est_ip =
                m.f_rescale * (qp.q_delta * static_cast<float>(dots[b]) + qp.q_bias_term) + m.f_pop * qp.q_lo;
            const float est = qp.q_norm_sq + m.f_add - 2.0f * est_ip;
            out_est[b] = est;
            out_lb[b] = est - coeff * m.err_bound;
        }
    } else {
        for (int b = 0; b < 4; ++b) {
            InlineMeta1b m;
            std::memcpy(&m, recs[b] + n_bytes, sizeof(InlineMeta1b));
            const float est_ip =
                m.f_rescale * (qp.q_delta * static_cast<float>(dots[b]) + qp.q_bias_term) + m.f_pop * qp.q_lo;
            const float est = qp.q_norm_sq + m.f_add - 2.0f * est_ip;
            out_est[b] = est;
            out_lb[b] = est - 2.0f * m.err_bound * qp.q_norm - m.f_rescale * qp.q_err_mult;
        }
    }
}

struct Inline1bStore {
    int d_pad = 0;
    size_t rec_bytes = 0;
    std::vector<float> centroid;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> records;

    const uint8_t* recordAt(uint32_t id) const noexcept { return records.data() + static_cast<size_t>(id) * rec_bytes; }
};

// ============================================================================
// ExRaBitQ (1+3 = 4-bit symmetric) Stage-2 quantizer.
// Packed per-node record: [uint8_t nibbles[d_pad / 2] | Ex4bMeta (16B)],
// with levels c in [0, 15] -> o = 2*c - 15 in {-15, -13, ..., +15}.
// ============================================================================

struct Ex4bMeta {
    float f_add = 0.0f;     // ||x_c||^2
    float f_rescale = 0.0f; // 2 * scale
    float f_qbias = 0.0f;   // -15 * scale
    float err_bound = 0.0f; // ||x_c|| * sqrt(max(0, 1 - cos_xo^2)) / cos_xo
};
static_assert(sizeof(Ex4bMeta) == 16);

inline constexpr size_t rec_bytes_ex4b(int d_pad) noexcept {
    return static_cast<size_t>(d_pad / 2) + sizeof(Ex4bMeta);
}

struct QueryPrep4b {
    float q_norm_sq = 0.0f;
    float q_norm = 0.0f;
    float q_sum = 0.0f;
    float q_scale = 0.0f;
    float stat_err_mult = 0.0f;
    int d_pad = 0;
    int stride = 0;                                      // d_pad / 2 (multiple of 32)
    std::vector<int8_t, AlignedAlloc<int8_t, 64>> qperm; // [d_pad]
};

inline __attribute__((always_inline)) void center_stats_amax_f32(const float* __restrict__ src,
                                                                 const float* __restrict__ centroid, int d_pad,
                                                                 float* __restrict__ dst, double& out_nsq,
                                                                 double& out_qsum, float& out_amax) noexcept {
    double nsq = 0.0, qsum = 0.0;
    float amax = 0.0f;
    int d = 0;
#if defined(__AVX512F__)
    if (d_pad >= 16) {
        const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
        __m512 vmax = _mm512_setzero_ps();
        __m512d vnsq = _mm512_setzero_pd(), vqsm = _mm512_setzero_pd();
        for (; d + 16 <= d_pad; d += 16) {
            __m512 v = _mm512_loadu_ps(src + d);
            if (centroid) v = _mm512_sub_ps(v, _mm512_loadu_ps(centroid + d));
            _mm512_store_ps(dst + d, v);
            vmax = _mm512_max_ps(vmax, _mm512_and_ps(v, vabs));
            const __m512d vd0 = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
            const __m512d vd1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1));
            vnsq = _mm512_add_pd(vnsq, _mm512_add_pd(_mm512_mul_pd(vd0, vd0), _mm512_mul_pd(vd1, vd1)));
            vqsm = _mm512_add_pd(vqsm, _mm512_add_pd(vd0, vd1));
        }
        amax = _mm512_reduce_max_ps(vmax);
        nsq += _mm512_reduce_add_pd(vnsq);
        qsum += _mm512_reduce_add_pd(vqsm);
    }
#elif defined(__AVX2__)
    if (d_pad >= 8) {
        const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 vmax = _mm256_setzero_ps();
        __m256d vnsq = _mm256_setzero_pd(), vqsm = _mm256_setzero_pd();
        for (; d + 8 <= d_pad; d += 8) {
            __m256 v = _mm256_loadu_ps(src + d);
            if (centroid) v = _mm256_sub_ps(v, _mm256_loadu_ps(centroid + d));
            _mm256_store_ps(dst + d, v);
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(v, vabs));
            const __m256d vd0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
            const __m256d vd1 = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
            vnsq = _mm256_add_pd(vnsq, _mm256_add_pd(_mm256_mul_pd(vd0, vd0), _mm256_mul_pd(vd1, vd1)));
            vqsm = _mm256_add_pd(vqsm, _mm256_add_pd(vd0, vd1));
        }
        amax = hmax_ps_avx2(vmax);
        alignas(32) double d4[4];
        _mm256_store_pd(d4, vnsq);
        nsq += d4[0] + d4[1] + d4[2] + d4[3];
        _mm256_store_pd(d4, vqsm);
        qsum += d4[0] + d4[1] + d4[2] + d4[3];
    }
#endif
    for (; d < d_pad; ++d) {
        const float v = src[d] - (centroid ? centroid[d] : 0.0f);
        dst[d] = v;
        nsq += static_cast<double>(v) * v;
        qsum += static_cast<double>(v);
        const float av = std::fabs(v);
        if (av > amax) amax = av;
    }
    out_nsq = nsq;
    out_qsum = qsum;
    out_amax = amax;
}

inline void prepare_query_4b(const float* q_rot, const float* centroid, int d_pad, QueryPrep4b& qp) {
    qp.d_pad = d_pad;
    qp.stride = d_pad / 2;
    qp.qperm.resize(static_cast<size_t>(d_pad));
    static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_qc;
    static thread_local std::vector<int8_t, AlignedAlloc<int8_t, 64>> tl_qq;
    tl_qc.resize(static_cast<size_t>(d_pad));
    tl_qq.resize(static_cast<size_t>(d_pad));

    double nsq = 0.0, qsum = 0.0;
    float amax = 0.0f;
    center_stats_amax_f32(q_rot, centroid, d_pad, tl_qc.data(), nsq, qsum, amax);
    qp.q_norm_sq = static_cast<float>(nsq);
    qp.q_norm = static_cast<float>(std::sqrt(nsq));
    qp.q_sum = static_cast<float>(qsum);
    qp.stat_err_mult = 2.0f * qp.q_norm / std::sqrt(std::max(1.0f, static_cast<float>(d_pad - 1)));

    const float safe_max = std::max(amax, 1e-8f);
    qp.q_scale = safe_max / 127.0f;
    const float inv_s = 127.0f / safe_max;
    int d = 0;
#if defined(__AVX512F__)
    {
        const __m512 vinv = _mm512_set1_ps(inv_s);
        const __m512i vlo = _mm512_set1_epi32(-127);
        const __m512i vhi = _mm512_set1_epi32(127);
        for (; d + 16 <= d_pad; d += 16) {
            const __m512 v = _mm512_mul_ps(_mm512_load_ps(tl_qc.data() + d), vinv);
            const __m512i qi = _mm512_max_epi32(vlo, _mm512_min_epi32(vhi, _mm512_cvtps_epi32(v)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(tl_qq.data() + d), _mm512_cvtepi32_epi8(qi));
        }
    }
#elif defined(__AVX2__)
    {
        const __m256 vinv = _mm256_set1_ps(inv_s);
        const __m256i vlo = _mm256_set1_epi32(-127);
        const __m256i vhi = _mm256_set1_epi32(127);
        for (; d + 8 <= d_pad; d += 8) {
            const __m256 v = _mm256_mul_ps(_mm256_load_ps(tl_qc.data() + d), vinv);
            const __m256i qi = _mm256_max_epi32(vlo, _mm256_min_epi32(vhi, _mm256_cvtps_epi32(v)));
            const __m128i lo128 = _mm256_castsi256_si128(qi);
            const __m128i hi128 = _mm256_extracti128_si256(qi, 1);
            const __m128i p16 = _mm_packs_epi32(lo128, hi128);
            const __m128i p8 = _mm_packs_epi16(p16, p16);
            std::memcpy(tl_qq.data() + d, &p8, 8);
        }
    }
#endif
    for (; d < d_pad; ++d) {
        const int qv = std::clamp(static_cast<int>(std::lround(tl_qc[static_cast<size_t>(d)] * inv_s)), -127, 127);
        tl_qq[static_cast<size_t>(d)] = static_cast<int8_t>(qv);
    }

    // Permute [even | odd] in chunks matching score1x_ex4b (64B on AVX-512BW, else 32B).
    const int stride = qp.stride;
    const int8_t* qq = tl_qq.data();
    int8_t* qperm = qp.qperm.data();
    for (int o = 0; o < stride;) {
#if defined(__AVX512BW__)
        const int w = (stride - o >= 64) ? 64 : 32;
#else
        const int w = 32;
#endif
        for (int i = 0; i < w; ++i) {
            qperm[2 * o + i] = qq[2 * (o + i)];
            qperm[2 * o + w + i] = qq[2 * (o + i) + 1];
        }
        o += w;
    }
}

inline void encode_vector_ex4b(const float* x_rot, const float* centroid, int d_pad, uint8_t* out_1b_rec,
                               uint8_t* out_4b_rec) {
    encode_inline_1b(x_rot, centroid, d_pad, out_1b_rec);

    const int stride = d_pad / 2;
    std::memset(out_4b_rec, 0, static_cast<size_t>(stride));
    static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_xc;
    tl_xc.resize(static_cast<size_t>(d_pad));
    float* xc = tl_xc.data();

    double nsq = 0.0;
    for (int d = 0; d < d_pad; ++d) {
        const float v = x_rot[d] - (centroid ? centroid[d] : 0.0f);
        xc[d] = v;
        nsq += static_cast<double>(v) * v;
    }

    Ex4bMeta meta{};
    meta.f_add = static_cast<float>(nsq);
    const double norm_x = std::sqrt(nsq);
    if (norm_x < 1e-12) {
        std::memcpy(out_4b_rec + stride, &meta, sizeof(Ex4bMeta));
        return;
    }

    const double inv_norm = 1.0 / norm_x;
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d_pad));
    constexpr double kMults[5] = {2.5, 3.0, 3.5, 4.0, 4.5};
    float inv_steps[5];
    for (int m = 0; m < 5; ++m) {
        inv_steps[m] = static_cast<float>(inv_norm * 7.5 / (kMults[m] * inv_sqrt_d));
    }

    double ip_m[5] = {}, ono_m[5] = {};
    int dd = 0;
#if defined(__AVX512F__)
    {
        const __m512 v8 = _mm512_set1_ps(8.0f), v0 = _mm512_setzero_ps(), v15 = _mm512_set1_ps(15.0f);
        const __m512 v2 = _mm512_set1_ps(2.0f);
        __m512 vip[5] = {}, vono[5] = {};
        const __m512 vis[5] = {_mm512_set1_ps(inv_steps[0]), _mm512_set1_ps(inv_steps[1]), _mm512_set1_ps(inv_steps[2]),
                               _mm512_set1_ps(inv_steps[3]), _mm512_set1_ps(inv_steps[4])};
        for (; dd + 16 <= d_pad; dd += 16) {
            const __m512 vx = _mm512_loadu_ps(xc + dd);
            for (int m = 0; m < 5; ++m) {
                __m512 vc = _mm512_floor_ps(_mm512_fmadd_ps(vx, vis[m], v8));
                vc = _mm512_min_ps(v15, _mm512_max_ps(v0, vc));
                const __m512 vo = _mm512_fmsub_ps(vc, v2, v15);
                vip[m] = _mm512_fmadd_ps(vx, vo, vip[m]);
                vono[m] = _mm512_fmadd_ps(vo, vo, vono[m]);
            }
        }
        for (int m = 0; m < 5; ++m) {
            ip_m[m] = static_cast<double>(_mm512_reduce_add_ps(vip[m]));
            ono_m[m] = static_cast<double>(_mm512_reduce_add_ps(vono[m]));
        }
    }
#elif defined(__AVX2__)
    {
        const __m256 v8 = _mm256_set1_ps(8.0f), v0 = _mm256_setzero_ps(), v15 = _mm256_set1_ps(15.0f);
        const __m256 v2 = _mm256_set1_ps(2.0f);
        __m256 vip[5] = {}, vono[5] = {};
        const __m256 vis[5] = {_mm256_set1_ps(inv_steps[0]), _mm256_set1_ps(inv_steps[1]), _mm256_set1_ps(inv_steps[2]),
                               _mm256_set1_ps(inv_steps[3]), _mm256_set1_ps(inv_steps[4])};
        for (; dd + 8 <= d_pad; dd += 8) {
            const __m256 vx = _mm256_loadu_ps(xc + dd);
            for (int m = 0; m < 5; ++m) {
                __m256 vc = _mm256_floor_ps(af_fmadd256(vx, vis[m], v8));
                vc = _mm256_min_ps(v15, _mm256_max_ps(v0, vc));
                const __m256 vo = af_fmsub256(vc, v2, v15);
                vip[m] = af_fmadd256(vx, vo, vip[m]);
                vono[m] = af_fmadd256(vo, vo, vono[m]);
            }
        }
        for (int m = 0; m < 5; ++m) {
            ip_m[m] = static_cast<double>(hsum_ps_avx2(vip[m]));
            ono_m[m] = static_cast<double>(hsum_ps_avx2(vono[m]));
        }
    }
#endif
    for (; dd < d_pad; ++dd) {
        const float xv = xc[dd];
        for (int m = 0; m < 5; ++m) {
            const int c = std::clamp(static_cast<int>(std::floor(xv * inv_steps[m] + 8.0f)), 0, 15);
            const double o = static_cast<double>(2 * c - 15);
            ip_m[m] += static_cast<double>(xv) * o;
            ono_m[m] += o * o;
        }
    }

    double best_cos = -1.0, best_norm_o = 1.0;
    int best_m = 0;
    for (int m = 0; m < 5; ++m) {
        const double norm_o = std::sqrt(std::max(ono_m[m], 1e-12));
        const double cos_val = (ip_m[m] / norm_o) * inv_norm;
        if (cos_val > best_cos) {
            best_cos = cos_val;
            best_norm_o = norm_o;
            best_m = m;
        }
    }

    const float best_inv = inv_steps[best_m];
    for (int j = 0; j < d_pad; j += 2) {
        const int c0 = std::clamp(static_cast<int>(std::floor(xc[j] * best_inv + 8.0f)), 0, 15);
        const int c1 = std::clamp(static_cast<int>(std::floor(xc[j + 1] * best_inv + 8.0f)), 0, 15);
        out_4b_rec[j >> 1] = static_cast<uint8_t>(c0 | (c1 << 4));
    }

    const double cos_xo = std::max(best_cos, 1e-6);
    const double scale = norm_x / (cos_xo * best_norm_o);
    meta.f_rescale = static_cast<float>(2.0 * scale);
    meta.f_qbias = static_cast<float>(-15.0 * scale);
    meta.err_bound = static_cast<float>(norm_x * std::sqrt(std::max(0.0, 1.0 - cos_xo * cos_xo)) / cos_xo);
    std::memcpy(out_4b_rec + stride, &meta, sizeof(Ex4bMeta));
}

inline int32_t dot_c_qq_4b(const uint8_t* __restrict__ rec, const int8_t* __restrict__ qperm, int stride) noexcept {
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
#if defined(__AVX512VNNI__)
        acc5 = _mm512_dpbusd_epi32(acc5, lo, qe);
        acc5 = _mm512_dpbusd_epi32(acc5, hi, qo);
#else
        const __m512i a = _mm512_maddubs_epi16(lo, qe);
        const __m512i b = _mm512_maddubs_epi16(hi, qo);
        acc5 = _mm512_add_epi32(acc5, _mm512_madd_epi16(_mm512_add_epi16(a, b), ones5));
#endif
    }
    int32_t dot = (o > 0) ? _mm512_reduce_add_epi32(acc5) : 0;
    if (o + 32 <= stride) {
        const __m256i m0F = _mm256_set1_epi8(0x0F);
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rec + o));
        const __m256i lo = _mm256_and_si256(v, m0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        const __m256i qe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 2 * o));
        const __m256i qo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 2 * o + 32));
        const __m256i a = _mm256_maddubs_epi16(lo, qe);
        const __m256i b = _mm256_maddubs_epi16(hi, qo);
        dot += hsum_i32_avx2(_mm256_madd_epi16(_mm256_add_epi16(a, b), _mm256_set1_epi16(1)));
    }
    return dot;
#elif defined(__AVX2__)
    const __m256i m0F = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    for (int o = 0; o + 32 <= stride; o += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rec + o));
        const __m256i lo = _mm256_and_si256(v, m0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        const __m256i qe = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 2 * o));
        const __m256i qo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qperm + 2 * o + 32));
        const __m256i s = _mm256_add_epi16(_mm256_maddubs_epi16(lo, qe), _mm256_maddubs_epi16(hi, qo));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(s, ones));
    }
    return hsum_i32_avx2(acc);
#else
    int32_t dot = 0;
    for (int o = 0; o < stride;) {
        const int w = 32;
        for (int i = 0; i < w; ++i) {
            const uint8_t b = rec[o + i];
            const int32_t c0 = static_cast<int32_t>(b & 0x0Fu);
            const int32_t c1 = static_cast<int32_t>((b >> 4) & 0x0Fu);
            dot += c0 * static_cast<int32_t>(qperm[2 * o + i]) + c1 * static_cast<int32_t>(qperm[2 * o + w + i]);
        }
        o += w;
    }
    return dot;
#endif
}

inline void score1x_ex4b(const uint8_t* __restrict__ rec, const QueryPrep4b& qp, float c_err, float& out_est,
                         float& out_lb) noexcept {
    const int32_t dot_i = dot_c_qq_4b(rec, qp.qperm.data(), qp.stride);
    Ex4bMeta m;
    std::memcpy(&m, rec + qp.stride, sizeof(Ex4bMeta));
    const float est_ip = m.f_rescale * qp.q_scale * static_cast<float>(dot_i) + m.f_qbias * qp.q_sum;
    const float est = qp.q_norm_sq + m.f_add - 2.0f * est_ip;
    out_est = est;
    const float err_m = (c_err > 0.0f) ? (c_err * qp.stat_err_mult) : (2.0f * qp.q_norm);
    out_lb = est - err_m * m.err_bound;
}

struct Ex4bStore {
    int d_pad = 0;
    size_t rec_bytes = 0;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> records;

    const uint8_t* recordAt(uint32_t id) const noexcept { return records.data() + static_cast<size_t>(id) * rec_bytes; }
};

} // namespace ArcFlare::rabitq
