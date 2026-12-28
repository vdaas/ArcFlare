// include/arcflare/RaBitQ.hpp
// RaBitQ quantizers: 1-bit & 2-bit FastScan (MutableSymBlock32, QuantizerRing),
// BlockOrthogonalTransform (64-dim WHT blocks, d_pad = 64*k), inline 1-bit
// (Inline1bStore with AVX-512 VPOPCNTDQ / AVX2), and ExRaBitQ 1+3 bit (Ex4bStore).
// Error-bound pruning: c_err > 0 uses statistical bound; c_err <= 0 uses deterministic Cauchy-Schwarz.
#pragma once

#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/PCAProjector.hpp"
#include "arcflare/SearchContext.hpp"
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

#if defined(__AVX2__)
inline void wht64_block_avx2(float* x) noexcept {
    __m256 v0 = _mm256_loadu_ps(x);
    __m256 v1 = _mm256_loadu_ps(x + 8);
    __m256 v2 = _mm256_loadu_ps(x + 16);
    __m256 v3 = _mm256_loadu_ps(x + 24);
    __m256 v4 = _mm256_loadu_ps(x + 32);
    __m256 v5 = _mm256_loadu_ps(x + 40);
    __m256 v6 = _mm256_loadu_ps(x + 48);
    __m256 v7 = _mm256_loadu_ps(x + 56);
    auto bfly = [](__m256& a, __m256& b) __attribute__((always_inline)) {
        const __m256 s = _mm256_add_ps(a, b);
        const __m256 d = _mm256_sub_ps(a, b);
        a = s;
        b = d;
    };
    // Stage len=32
    bfly(v0, v4);
    bfly(v1, v5);
    bfly(v2, v6);
    bfly(v3, v7);
    // Stage len=16
    bfly(v0, v2);
    bfly(v1, v3);
    bfly(v4, v6);
    bfly(v5, v7);
    // Stage len=8
    bfly(v0, v1);
    bfly(v2, v3);
    bfly(v4, v5);
    bfly(v6, v7);
    // Stage len=4 (swap 128-bit halves)
    auto stage4 = [](__m256 v) __attribute__((always_inline)) -> __m256 {
        const __m256 sw = _mm256_permute2f128_ps(v, v, 0x01);
        return _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xF0);
    };
    v0 = stage4(v0);
    v1 = stage4(v1);
    v2 = stage4(v2);
    v3 = stage4(v3);
    v4 = stage4(v4);
    v5 = stage4(v5);
    v6 = stage4(v6);
    v7 = stage4(v7);
    // Stage len=2
    auto stage2 = [](__m256 v) __attribute__((always_inline)) -> __m256 {
        const __m256 sw = _mm256_permute_ps(v, 0x4E);
        return _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xCC);
    };
    v0 = stage2(v0);
    v1 = stage2(v1);
    v2 = stage2(v2);
    v3 = stage2(v3);
    v4 = stage2(v4);
    v5 = stage2(v5);
    v6 = stage2(v6);
    v7 = stage2(v7);
    // Stage len=1
    auto stage1 = [](__m256 v) __attribute__((always_inline)) -> __m256 {
        const __m256 sw = _mm256_permute_ps(v, 0xB1);
        return _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xAA);
    };
    v0 = stage1(v0);
    v1 = stage1(v1);
    v2 = stage1(v2);
    v3 = stage1(v3);
    v4 = stage1(v4);
    v5 = stage1(v5);
    v6 = stage1(v6);
    v7 = stage1(v7);
    _mm256_storeu_ps(x, v0);
    _mm256_storeu_ps(x + 8, v1);
    _mm256_storeu_ps(x + 16, v2);
    _mm256_storeu_ps(x + 24, v3);
    _mm256_storeu_ps(x + 32, v4);
    _mm256_storeu_ps(x + 40, v5);
    _mm256_storeu_ps(x + 48, v6);
    _mm256_storeu_ps(x + 56, v7);
}
#endif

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

inline void wht64_block(float* x) noexcept {
#if defined(__AVX512F__)
    wht64_block_avx512(x);
#elif defined(__AVX2__)
    wht64_block_avx2(x);
#else
    wht64_block_scalar(x);
#endif
}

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
            wht64_block(buf + b * 64);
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
            wht64_block(out + b * 64);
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
                wht64_block(buf + b * 64);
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

// ============================================================================
// RbqPool: SoA ef-bounded sorted beam frontier carrying (id, est, lb).
// Fixed reset()/find_pos() so stale distances past size_ never corrupt ordering.
// ============================================================================

struct RbqPool {
    static constexpr uint32_t kMask = 0x7fffffffu;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> ids_;
    std::vector<float, AlignedAlloc<float, 64>> dists_;
    std::vector<float, AlignedAlloc<float, 64>> lbs_;
    int size_ = 0;
    int cur_ = 0;
    int ef_ = 0;
    int capacity_ = 0;

    static inline uint32_t rawid(uint32_t id) noexcept { return id & kMask; }
    static inline bool checked(uint32_t id) noexcept { return (id >> 31) & 1u; }

    inline void reset(int ef, int cap) {
        if (ef < 1) ef = 1;
        ef_ = ef;
        capacity_ = std::max(ef_, cap);
        size_ = 0;
        cur_ = 0;
        const size_t need_i = std::max<size_t>(64u, static_cast<size_t>(capacity_) + 17u);
        const size_t need_d = std::max<size_t>(64u, ((static_cast<size_t>(capacity_) + 15u) & ~size_t(15u)) + 16u);
        constexpr float inf = std::numeric_limits<float>::infinity();
        if (ids_.size() < need_i) ids_.resize(need_i);
        if (dists_.size() < need_d) dists_.resize(need_d, inf);
        if (lbs_.size() < need_d) lbs_.resize(need_d, inf);
        const size_t fill_n = std::min<size_t>(dists_.size(), 64u);
#if defined(__AVX512F__)
        const __m512 vinf = _mm512_set1_ps(inf);
        for (size_t i = 0; i < fill_n; i += 16) {
            _mm512_store_ps(&dists_[i], vinf);
            _mm512_store_ps(&lbs_[i], vinf);
        }
#elif defined(__AVX2__)
        const __m256 vinf = _mm256_set1_ps(inf);
        for (size_t i = 0; i < fill_n; i += 8) {
            _mm256_store_ps(&dists_[i], vinf);
            _mm256_store_ps(&lbs_[i], vinf);
        }
#else
        std::fill_n(dists_.data(), fill_n, inf);
        std::fill_n(lbs_.data(), fill_n, inf);
#endif
    }

    inline int find_pos(float est) const noexcept {
        const int sz = size_;
        if (sz <= 0) return 0;
        const float* __restrict__ dp = AF_ASSUME_ALIGNED(dists_.data(), 64);
#if defined(__AVX512F__)
        if (sz <= 64) {
            const __m512 vd = _mm512_set1_ps(est);
            auto cnt16 = [&](int off) __attribute__((always_inline)) -> uint64_t {
                return static_cast<uint64_t>(_mm512_cmp_ps_mask(_mm512_load_ps(dp + off), vd, _CMP_LE_OQ));
            };
            if (sz <= 16) {
                const uint32_t m = static_cast<uint32_t>(cnt16(0)) & (0xFFFFu >> (16 - sz));
                return std::popcount(m);
            }
            if (sz <= 32) {
                const uint32_t m = (static_cast<uint32_t>(cnt16(0)) | (static_cast<uint32_t>(cnt16(16)) << 16)) &
                                   (0xFFFFFFFFu >> (32 - sz));
                return std::popcount(m);
            }
            const uint64_t m =
                (cnt16(0) | (cnt16(16) << 16) | (cnt16(32) << 32) | (cnt16(48) << 48)) & (~uint64_t{0} >> (64 - sz));
            return std::popcount(m);
        }
#elif defined(__AVX2__)
        if (sz <= 32) {
            const __m256 vd = _mm256_set1_ps(est);
            auto m8 = [&](int off) __attribute__((always_inline)) -> uint32_t {
                return static_cast<uint32_t>(
                    _mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(dp + off), vd, _CMP_LE_OQ)));
            };
            const uint32_t raw = m8(0) | ((sz > 8) ? (m8(8) << 8) : 0u) | ((sz > 16) ? (m8(16) << 16) : 0u) |
                                 ((sz > 24) ? (m8(24) << 24) : 0u);
            const uint32_t mask = (sz == 32) ? 0xFFFFFFFFu : ((1u << sz) - 1u);
            return std::popcount(raw & mask);
        }
#endif
        int lo = 0, hi = sz;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            const int m = -static_cast<int>(dp[mid] > est);
            hi = (mid & m) | (hi & ~m);
            lo = (lo & m) | ((mid + 1) & ~m);
        }
        return lo;
    }

    static inline __attribute__((always_inline)) void shift_right1(uint32_t* __restrict__ ids_p,
                                                                   float* __restrict__ dists_p,
                                                                   float* __restrict__ lbs_p, int lo, int n) noexcept {
        AF_ASSUME(n >= 0 && lo >= 0);
#if defined(__AVX512F__)
        int i = lo + n;
        for (; i - lo >= 16; i -= 16) {
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(&ids_p[i - 15]),
                                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&ids_p[i - 16])));
            _mm512_storeu_ps(&dists_p[i - 15], _mm512_loadu_ps(&dists_p[i - 16]));
            _mm512_storeu_ps(&lbs_p[i - 15], _mm512_loadu_ps(&lbs_p[i - 16]));
        }
        const int rem = i - lo;
        if (rem > 0) {
            const __mmask16 km = static_cast<__mmask16>((1u << rem) - 1u);
            _mm512_mask_storeu_epi32(&ids_p[lo + 1], km, _mm512_maskz_loadu_epi32(km, &ids_p[lo]));
            _mm512_mask_storeu_ps(&dists_p[lo + 1], km, _mm512_maskz_loadu_ps(km, &dists_p[lo]));
            _mm512_mask_storeu_ps(&lbs_p[lo + 1], km, _mm512_maskz_loadu_ps(km, &lbs_p[lo]));
        }
#elif defined(__AVX2__)
        if (n >= 8) {
            const __m256i v_head_i = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids_p[lo]));
            const __m256 v_head_d = _mm256_loadu_ps(&dists_p[lo]);
            const __m256 v_head_l = _mm256_loadu_ps(&lbs_p[lo]);
            int i = lo + n;
            while (i - lo > 8) {
                i -= 8;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&ids_p[i + 1]),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids_p[i])));
                _mm256_storeu_ps(&dists_p[i + 1], _mm256_loadu_ps(&dists_p[i]));
                _mm256_storeu_ps(&lbs_p[i + 1], _mm256_loadu_ps(&lbs_p[i]));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&ids_p[lo + 1]), v_head_i);
            _mm256_storeu_ps(&dists_p[lo + 1], v_head_d);
            _mm256_storeu_ps(&lbs_p[lo + 1], v_head_l);
            return;
        }
        for (int i = lo + n; i > lo; --i) {
            ids_p[i] = ids_p[i - 1];
            dists_p[i] = dists_p[i - 1];
            lbs_p[i] = lbs_p[i - 1];
        }
#else
        for (int i = lo + n; i > lo; --i) {
            ids_p[i] = ids_p[i - 1];
            dists_p[i] = dists_p[i - 1];
            lbs_p[i] = lbs_p[i - 1];
        }
#endif
    }

    inline bool insert(uint32_t u, float est, float lb) noexcept {
        if (size_ == capacity_ && est >= dists_[size_ - 1]) return false;
        const int lo = find_pos(est);
        const int n = (size_ == capacity_ ? size_ - 1 : size_) - lo;
        if (n > 0) shift_right1(ids_.data(), dists_.data(), lbs_.data(), lo, n);
        ids_[lo] = u;
        dists_[lo] = est;
        lbs_[lo] = lb;
        if (size_ < capacity_) ++size_;
        if (lo < cur_) cur_ = lo;
        return true;
    }

    inline bool has_next() const noexcept { return cur_ < size_ && cur_ < ef_; }
    inline float next_dist() const noexcept { return dists_[cur_]; }
    inline float d_k(int k_out) const noexcept {
        return (size_ >= k_out && k_out > 0) ? dists_[k_out - 1] : std::numeric_limits<float>::infinity();
    }
    inline float worst_dist() const noexcept {
        return (size_ == capacity_ && size_ > 0) ? dists_[size_ - 1] : std::numeric_limits<float>::infinity();
    }

    inline uint32_t pop() noexcept {
        ids_[cur_] |= (1u << 31);
        const int pre = cur_;
        while (cur_ < size_ && checked(ids_[cur_])) ++cur_;
        return rawid(ids_[pre]);
    }
};

// ============================================================================
// RaBitQFS: Transposed FastScan Co-Located Arena & Search (1/2/4-bit)
// - Adaptive dim/bits selector:
//     D <= 128        -> d_fs <= 128, 4-bit
//     128 < D <= 256  -> d_fs <= 256, 2-bit
//     D > 256         -> PCA-256 + BlockOrthogonalTransform(256) fused into
//                        tiled INT8-VNNI projection matrix + 2-bit FastScan
//                        (72 B/nbr, 2.30 KB/32-block; 1-bit fallback = 40 B/nbr)
// - Single contiguous 64B-aligned FastScanColocArena (blocks_ + blk_offsets[N+1]),
//   handling arbitrary degree (M0=48/64/96+) with zero silent truncation.
// - FP16 header (256B) with automatic FP32 header fallback (384B) when
//   max(||x_c||^2) >= 32768.0f (or non-finite / |f_res| >= 32768.0f).
// - Per-group g_min -> lut_bias (eliminates csum & f_qbias).
// - Exact full-D residual-norm compensation in f_add.
// - Lane-ordered headers matching native SIMD accumulation (zero cross-lane permute).
// ============================================================================

inline constexpr float kFsFp16OverflowThresh = 32768.0f;

// Maps SIMD output lane l -> logical slot s in [0..31], and inverse s -> l.
// Matches fastscan_32's native (a0, a1, a2, a3) uint16 accumulator layout.
inline constexpr std::array<uint8_t, 32> kFsLanePerm = {
    0, 4, 8,  12, 16, 20, 24, 28, // a0 (lanes  0..7)
    1, 5, 9,  13, 17, 21, 25, 29, // a1 (lanes  8..15)
    2, 6, 10, 14, 18, 22, 26, 30, // a2 (lanes 16..23)
    3, 7, 11, 15, 19, 23, 27, 31  // a3 (lanes 24..31)
};
inline constexpr std::array<uint8_t, 32> kFsSlotToLane = {0, 8,  16, 24, 1, 9,  17, 25, 2, 10, 18, 26, 3, 11, 19, 27,
                                                          4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31};

struct alignas(64) FastScanBlock32HeaderFP16 {
    uint32_t nbr_ids[32]; // 128 B (lane-ordered via kFsLanePerm; invalid = UINT32_MAX)
    uint16_t f_add[32];   //  64 B (IEEE 754 fp16; invalid = +inf 0x7C00)
    uint16_t f_res[32];   //  64 B (IEEE 754 fp16; invalid = 0.0f)
};
static_assert(sizeof(FastScanBlock32HeaderFP16) == 256);

struct alignas(64) FastScanBlock32HeaderFP32 {
    uint32_t nbr_ids[32]; // 128 B (lane-ordered via kFsLanePerm; invalid = UINT32_MAX)
    float f_add[32];      // 128 B (invalid = +inf)
    float f_res[32];      // 128 B (invalid = 0.0f)
};
static_assert(sizeof(FastScanBlock32HeaderFP32) == 384);

struct FsConfig {
    int dim_in = 0;
    int d_fs = 0;
    int bits = 2;
    int n_groups = 0;
    bool use_pca = false;
    size_t node_code_bytes = 0; // packed nibble bytes per node: (n_groups + 1) / 2
    size_t block_code_bytes = 0;
    size_t header_bytes_fp16 = sizeof(FastScanBlock32HeaderFP16);
    size_t header_bytes_fp32 = sizeof(FastScanBlock32HeaderFP32);

    size_t blockBytes(bool fp32_hdr) const noexcept {
        return (fp32_hdr ? header_bytes_fp32 : header_bytes_fp16) + block_code_bytes;
    }
    size_t bytesPerNbr(bool fp32_hdr = false) const noexcept { return blockBytes(fp32_hdr) / 32u; }
};

inline int fs_n_groups(int d_fs, int bits) noexcept {
    const int grp_dims = (bits == 4) ? 1 : ((bits == 2) ? 2 : 4);
    return (d_fs + grp_dims - 1) / grp_dims;
}

inline FsConfig select_fs_config(int D, size_t n_blocks_est = 0, size_t ram_cap_bytes = 0, int bits_override = 0,
                                 int d_fs_override = 0) noexcept {
    FsConfig cfg;
    cfg.dim_in = D;
    if (D <= 128) {
        cfg.d_fs = (D <= 64) ? 64 : 128;
        cfg.bits = 4;
        cfg.use_pca = false;
    } else if (D <= 256) {
        cfg.d_fs = (D + 63) & ~63;
        cfg.bits = 2;
        cfg.use_pca = false;
    } else {
        cfg.d_fs = 256;
        cfg.bits = 2;
        cfg.use_pca = true;
    }
    if (d_fs_override > 0) {
        cfg.d_fs = (d_fs_override + 63) & ~63;
        if (cfg.d_fs < 64) cfg.d_fs = 64;
        cfg.use_pca = (D > cfg.d_fs);
    }
    if (bits_override == 1 || bits_override == 2 || bits_override == 4) {
        cfg.bits = bits_override;
    }
    cfg.n_groups = fs_n_groups(cfg.d_fs, cfg.bits);
    cfg.node_code_bytes = static_cast<size_t>((cfg.n_groups + 1) / 2);
    cfg.block_code_bytes = (static_cast<size_t>(cfg.n_groups) * 16u + 63u) & ~size_t(63u);

    // RAM-cap tight fallback: drop 2-bit -> 1-bit (72 B/nbr -> 40 B/nbr for d_fs=256).
    if (bits_override == 0 && ram_cap_bytes > 0 && cfg.bits == 2 && n_blocks_est > 0) {
        const size_t est_bytes = n_blocks_est * cfg.blockBytes(false);
        if (est_bytes > ram_cap_bytes) {
            cfg.bits = 1;
            cfg.n_groups = fs_n_groups(cfg.d_fs, cfg.bits);
            cfg.node_code_bytes = static_cast<size_t>((cfg.n_groups + 1) / 2);
            cfg.block_code_bytes = (static_cast<size_t>(cfg.n_groups) * 16u + 63u) & ~size_t(63u);
        }
    }
    return cfg;
}

// Fused PCA-d_fs + BlockOrthogonalTransform(d_fs) projection with tiled INT8-VNNI layout.
// Tile shape: [n_rt = d_fs/16][n_ct = c_pad/4][16 rows][4 cols] (64B/tile, 1 cache line).
struct FusedProjFS {
    int dim_in = 0;
    int d_fs = 0;
    int c_pad = 0;
    bool initialized = false;
    bool used_pca = false;
    std::vector<float, AlignedAlloc<float, 64>> mean;
    std::vector<float, AlignedAlloc<float, 64>> proj_f32;       // [d_fs * dim_in]
    std::vector<int8_t, AlignedAlloc<int8_t, 64>> proj_i8_tile; // [d_fs/16][c_pad/4][16][4]
    std::vector<float, AlignedAlloc<float, 64>> row_scale;      // [d_fs]
    std::vector<int32_t, AlignedAlloc<int32_t, 64>> sum_w_128;  // [d_fs] = 128 * sum_c w[r,c]

    void init_pca_orth(const float* train_data, size_t n_train, int D, int dfs, uint64_t seed = 0x5241424954514653ULL) {
        dim_in = D;
        d_fs = dfs;
        c_pad = (D + 3) & ~3;
        mean.assign(static_cast<size_t>(D), 0.0f);
        proj_f32.assign(static_cast<size_t>(d_fs) * static_cast<size_t>(D), 0.0f);

        BlockOrthogonalTransform orth;
        orth.init(d_fs, seed);

        std::vector<float> basis(static_cast<size_t>(d_fs) * static_cast<size_t>(D), 0.0f);
        if (train_data && n_train > static_cast<size_t>(D) && D > 0) {
            PCAProjector pca(D, d_fs, seed);
            pca.fit(train_data, n_train);
            const auto& comps = pca.components();
            std::copy_n(comps.data(), basis.size(), basis.data());
            // Recompute mean in double for exact centering.
            std::vector<double> md(static_cast<size_t>(D), 0.0);
            for (size_t i = 0; i < n_train; ++i) {
                const float* row = train_data + i * static_cast<size_t>(D);
                for (int d = 0; d < D; ++d) md[static_cast<size_t>(d)] += static_cast<double>(row[d]);
            }
            const double inv_n = 1.0 / static_cast<double>(n_train);
            for (int d = 0; d < D; ++d)
                mean[static_cast<size_t>(d)] = static_cast<float>(md[static_cast<size_t>(d)] * inv_n);
            used_pca = true;
        } else {
            // Small-N fallback (avoids PCAProjector::fit assert(N > D)): deterministic
            // orthonormal rows from truncated BlockOrthogonalTransform(d_pad_in).
            BlockOrthogonalTransform orth_in;
            orth_in.init(D, seed);
            std::vector<float> e_in(static_cast<size_t>(D), 0.0f);
            std::vector<float> e_out(static_cast<size_t>(orth_in.d_pad), 0.0f);
            for (int d = 0; d < D; ++d) {
                e_in[static_cast<size_t>(d)] = 1.0f;
                orth_in.apply(e_in.data(), D, e_out.data());
                e_in[static_cast<size_t>(d)] = 0.0f;
                for (int r = 0; r < d_fs; ++r) {
                    basis[static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
                        e_out[static_cast<size_t>(r)];
                }
            }
            if (train_data && n_train > 0) {
                std::vector<double> md(static_cast<size_t>(D), 0.0);
                for (size_t i = 0; i < n_train; ++i) {
                    const float* row = train_data + i * static_cast<size_t>(D);
                    for (int d = 0; d < D; ++d) md[static_cast<size_t>(d)] += static_cast<double>(row[d]);
                }
                const double inv_n = 1.0 / static_cast<double>(n_train);
                for (int d = 0; d < D; ++d)
                    mean[static_cast<size_t>(d)] = static_cast<float>(md[static_cast<size_t>(d)] * inv_n);
            }
            used_pca = false;
        }

        // Fuse M = Orth(d_fs) * basis column-by-column.
        std::vector<float> col_in(static_cast<size_t>(d_fs));
        std::vector<float> col_out(static_cast<size_t>(d_fs));
        for (int d = 0; d < D; ++d) {
            for (int r = 0; r < d_fs; ++r) {
                col_in[static_cast<size_t>(r)] =
                    basis[static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(d)];
            }
            orth.apply(col_in.data(), d_fs, col_out.data());
            for (int r = 0; r < d_fs; ++r) {
                proj_f32[static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
                    col_out[static_cast<size_t>(r)];
            }
        }

        // Build tiled INT8-VNNI matrix: [d_fs/16][c_pad/4][16][4].
        const int n_rt = d_fs / 16;
        const int n_ct = c_pad / 4;
        proj_i8_tile.assign(static_cast<size_t>(n_rt) * static_cast<size_t>(n_ct) * 64u, int8_t{0});
        row_scale.assign(static_cast<size_t>(d_fs), 0.0f);
        sum_w_128.assign(static_cast<size_t>(d_fs), 0);

        for (int r = 0; r < d_fs; ++r) {
            const float* mr = proj_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(D);
            float amax = 0.0f;
            for (int d = 0; d < D; ++d) amax = std::max(amax, std::fabs(mr[d]));
            const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            row_scale[static_cast<size_t>(r)] = sc;
            const int rt = r >> 4;
            const int ri = r & 15;
            int32_t sw = 0;
            for (int d = 0; d < D; ++d) {
                const int w = std::clamp(static_cast<int>(std::lround(mr[d] * inv_sc)), -127, 127);
                sw += w;
                const int ct = d >> 2;
                const int ci = d & 3;
                const size_t off =
                    (static_cast<size_t>(rt) * static_cast<size_t>(n_ct) + static_cast<size_t>(ct)) * 64u +
                    static_cast<size_t>(ri) * 4u + static_cast<size_t>(ci);
                proj_i8_tile[off] = static_cast<int8_t>(w);
            }
            sum_w_128[static_cast<size_t>(r)] = sw * 128;
        }
        initialized = true;
    }

    void project_f32(const float* __restrict__ in, int len, float* __restrict__ out,
                     float& out_full_norm_sq) const noexcept {
        static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_xc;
        if (static_cast<int>(tl_xc.size()) < dim_in) tl_xc.resize(static_cast<size_t>(dim_in));
        float* xc = tl_xc.data();
        const int copy_n = std::min(len, dim_in);
        double nsq = 0.0;
        for (int d = 0; d < copy_n; ++d) {
            const float v = in[d] - mean[static_cast<size_t>(d)];
            xc[d] = v;
            nsq += static_cast<double>(v) * v;
        }
        for (int d = copy_n; d < dim_in; ++d) {
            const float v = -mean[static_cast<size_t>(d)];
            xc[d] = v;
            nsq += static_cast<double>(v) * v;
        }
        out_full_norm_sq = static_cast<float>(nsq);
        for (int r = 0; r < d_fs; ++r) {
            out[r] = ip_f32(proj_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(dim_in), xc, dim_in);
        }
    }

    inline void quantize_input_i8(const float* __restrict__ in, int len, int8_t* __restrict__ q_s8,
                                  uint8_t* __restrict__ q_u8, float& out_q_scale,
                                  float& out_full_norm_sq) const noexcept {
        static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_xc;
        if (static_cast<int>(tl_xc.size()) < c_pad) tl_xc.resize(static_cast<size_t>(c_pad));
        float* xc = tl_xc.data();
        const int copy_n = std::min(len, dim_in);
        double nsq = 0.0;
        float amax = 0.0f;
        for (int d = 0; d < copy_n; ++d) {
            const float v = in[d] - mean[static_cast<size_t>(d)];
            xc[d] = v;
            nsq += static_cast<double>(v) * v;
            amax = std::max(amax, std::fabs(v));
        }
        for (int d = copy_n; d < dim_in; ++d) {
            const float v = -mean[static_cast<size_t>(d)];
            xc[d] = v;
            nsq += static_cast<double>(v) * v;
            amax = std::max(amax, std::fabs(v));
        }
        for (int d = dim_in; d < c_pad; ++d) xc[d] = 0.0f;
        out_full_norm_sq = static_cast<float>(nsq);
        const float qs = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        const float inv_qs = (qs > 0.0f) ? (1.0f / qs) : 0.0f;
        out_q_scale = qs;
        for (int d = 0; d < c_pad; ++d) {
            const int v = (d < dim_in) ? std::clamp(static_cast<int>(std::lround(xc[d] * inv_qs)), -127, 127) : 0;
            q_s8[d] = static_cast<int8_t>(v);
            q_u8[d] = static_cast<uint8_t>(v + 128);
        }
    }

    void project_i8_scalar(const float* __restrict__ in, int len, float* __restrict__ out,
                           float& out_full_norm_sq) const noexcept {
        static thread_local std::vector<int8_t, AlignedAlloc<int8_t, 64>> tl_qs8;
        static thread_local std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> tl_qu8;
        if (static_cast<int>(tl_qs8.size()) < c_pad) tl_qs8.resize(static_cast<size_t>(c_pad));
        if (static_cast<int>(tl_qu8.size()) < c_pad) tl_qu8.resize(static_cast<size_t>(c_pad));
        float qs = 0.0f;
        quantize_input_i8(in, len, tl_qs8.data(), tl_qu8.data(), qs, out_full_norm_sq);
        const int n_rt = d_fs / 16;
        const int n_ct = c_pad / 4;
        for (int rt = 0; rt < n_rt; ++rt) {
            int32_t acc[16] = {};
            const int8_t* tbase = proj_i8_tile.data() + static_cast<size_t>(rt) * static_cast<size_t>(n_ct) * 64u;
            for (int ct = 0; ct < n_ct; ++ct) {
                const int8_t* tp = tbase + static_cast<size_t>(ct) * 64u;
                const int32_t q0 = tl_qs8[ct * 4];
                const int32_t q1 = tl_qs8[ct * 4 + 1];
                const int32_t q2 = tl_qs8[ct * 4 + 2];
                const int32_t q3 = tl_qs8[ct * 4 + 3];
                for (int ri = 0; ri < 16; ++ri) {
                    const int8_t* wp = tp + ri * 4;
                    acc[ri] += q0 * wp[0] + q1 * wp[1] + q2 * wp[2] + q3 * wp[3];
                }
            }
            for (int ri = 0; ri < 16; ++ri) {
                const size_t r = static_cast<size_t>(rt * 16 + ri);
                out[r] = static_cast<float>(acc[ri]) * (qs * row_scale[r]);
            }
        }
    }

#if defined(__AVX2__)
    void project_i8_avx2(const float* __restrict__ in, int len, float* __restrict__ out,
                         float& out_full_norm_sq) const noexcept {
        static thread_local std::vector<int8_t, AlignedAlloc<int8_t, 64>> tl_qs8;
        static thread_local std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> tl_qu8;
        if (static_cast<int>(tl_qs8.size()) < c_pad) tl_qs8.resize(static_cast<size_t>(c_pad));
        if (static_cast<int>(tl_qu8.size()) < c_pad) tl_qu8.resize(static_cast<size_t>(c_pad));
        float qs = 0.0f;
        quantize_input_i8(in, len, tl_qs8.data(), tl_qu8.data(), qs, out_full_norm_sq);
        const int n_rt = d_fs / 16;
        const int n_ct = c_pad / 4;
        for (int rt = 0; rt < n_rt; ++rt) {
            __m256i a0 = _mm256_setzero_si256(); // rows 0..3 (2 int32 per row)
            __m256i a1 = _mm256_setzero_si256(); // rows 4..7
            __m256i a2 = _mm256_setzero_si256(); // rows 8..11
            __m256i a3 = _mm256_setzero_si256(); // rows 12..15
            const int8_t* tbase = proj_i8_tile.data() + static_cast<size_t>(rt) * static_cast<size_t>(n_ct) * 64u;
            for (int ct = 0; ct < n_ct; ++ct) {
                int32_t q4 = 0;
                std::memcpy(&q4, tl_qs8.data() + ct * 4, 4);
                const __m256i vq16 = _mm256_cvtepi8_epi16(_mm_set1_epi32(q4));
                const int8_t* tp = tbase + static_cast<size_t>(ct) * 64u;
                a0 = _mm256_add_epi32(
                    a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tp))),
                                          vq16));
                a1 = _mm256_add_epi32(
                    a1, _mm256_madd_epi16(
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tp + 16))), vq16));
                a2 = _mm256_add_epi32(
                    a2, _mm256_madd_epi16(
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tp + 32))), vq16));
                a3 = _mm256_add_epi32(
                    a3, _mm256_madd_epi16(
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tp + 48))), vq16));
            }
            // Horizontally sum adjacent pairs of int32s inside each row.
            const __m256i s01 = _mm256_hadd_epi32(a0, a1); // [r0,r1,r4,r5 | r2,r3,r6,r7]
            const __m256i s23 = _mm256_hadd_epi32(a2, a3); // [r8,r9,r12,r13 | r10,r11,r14,r15]
            alignas(32) int32_t b0[8], b1[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(b0), s01);
            _mm256_store_si256(reinterpret_cast<__m256i*>(b1), s23);
            const int32_t r16[16] = {b0[0], b0[1], b0[4], b0[5], b0[2], b0[3], b0[6], b0[7],
                                     b1[0], b1[1], b1[4], b1[5], b1[2], b1[3], b1[6], b1[7]};
            for (int ri = 0; ri < 16; ++ri) {
                const size_t r = static_cast<size_t>(rt * 16 + ri);
                out[r] = static_cast<float>(r16[ri]) * (qs * row_scale[r]);
            }
        }
    }
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    void project_i8_avx512(const float* __restrict__ in, int len, float* __restrict__ out,
                           float& out_full_norm_sq) const noexcept {
        static thread_local std::vector<int8_t, AlignedAlloc<int8_t, 64>> tl_qs8;
        static thread_local std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> tl_qu8;
        if (static_cast<int>(tl_qs8.size()) < c_pad) tl_qs8.resize(static_cast<size_t>(c_pad));
        if (static_cast<int>(tl_qu8.size()) < c_pad) tl_qu8.resize(static_cast<size_t>(c_pad));
        float qs = 0.0f;
        quantize_input_i8(in, len, tl_qs8.data(), tl_qu8.data(), qs, out_full_norm_sq);
        const int n_rt = d_fs / 16;
        const int n_ct = c_pad / 4;
        const __m512 vqs = _mm512_set1_ps(qs);
        for (int rt = 0; rt < n_rt; ++rt) {
            __m512i acc = _mm512_setzero_si512();
            const int8_t* tbase = proj_i8_tile.data() + static_cast<size_t>(rt) * static_cast<size_t>(n_ct) * 64u;
            for (int ct = 0; ct < n_ct; ++ct) {
                int32_t q4 = 0;
                std::memcpy(&q4, tl_qu8.data() + ct * 4, 4);
                const __m512i vq = _mm512_set1_epi32(q4);
                const __m512i vw =
                    _mm512_loadu_si512(reinterpret_cast<const void*>(tbase + static_cast<size_t>(ct) * 64u));
                acc = _mm512_dpbusd_epi32(acc, vq, vw);
            }
            const __m512i corr =
                _mm512_sub_epi32(acc, _mm512_loadu_si512(reinterpret_cast<const void*>(sum_w_128.data() + rt * 16)));
            const __m512 vsc = _mm512_mul_ps(vqs, _mm512_loadu_ps(row_scale.data() + rt * 16));
            _mm512_storeu_ps(out + rt * 16, _mm512_mul_ps(_mm512_cvtepi32_ps(corr), vsc));
        }
    }
#endif

    void project_i8(const float* __restrict__ in, int len, float* __restrict__ out,
                    float& out_full_norm_sq) const noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
        project_i8_avx512(in, len, out, out_full_norm_sq);
#elif defined(__AVX2__)
        project_i8_avx2(in, len, out, out_full_norm_sq);
#else
        project_i8_scalar(in, len, out, out_full_norm_sq);
#endif
    }
};

// Query preparation for RaBitQFS:
// Uses symmetric centered levels o_d = 2*c_d - (2^b - 1) and per-group g_min -> lut_bias,
// yielding a tighter quantization span and eliminating csum / f_qbias completely.
struct QueryPrepFS {
    float q_norm_sq = 0.0f;
    float q_scale = 0.0f;
    float lut_bias = 0.0f;
    float q_scale_m2 = 0.0f;  // -2.0f * q_scale
    float lut_bias_m2 = 0.0f; // -2.0f * lut_bias
    int d_fs = 0;
    int bits = 2;
    int n_groups = 0;
    std::vector<float, AlignedAlloc<float, 64>> q_centered;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> lut; // [n_groups * 16]
};

inline void prepare_query_fs_scalar(const float* q_rot, const float* centroid, int d_fs, int bits, QueryPrepFS& qp,
                                    float q_norm_sq_override = -1.0f) {
    qp.d_fs = d_fs;
    qp.bits = bits;
    qp.n_groups = fs_n_groups(d_fs, bits);
    qp.q_centered.resize(static_cast<size_t>(d_fs));
    const int n_groups = qp.n_groups;
    qp.lut.resize(static_cast<size_t>(n_groups) * 16u);
    if (d_fs <= 0 || n_groups <= 0) {
        qp.q_norm_sq = (q_norm_sq_override >= 0.0f) ? q_norm_sq_override : 0.0f;
        qp.q_scale = 0.0f;
        qp.lut_bias = 0.0f;
        qp.q_scale_m2 = 0.0f;
        qp.lut_bias_m2 = 0.0f;
        return;
    }

    const int grp_dims = (bits == 4) ? 1 : ((bits == 2) ? 2 : 4);
    const float mult_M = (bits == 4) ? 15.0f : ((bits == 2) ? 3.0f : 1.0f);
    const float span_mult = 2.0f * mult_M;

    double nsq = 0.0;
    double abs_sum = 0.0;
    for (int d = 0; d < d_fs; ++d) {
        const float v = q_rot[d] - (centroid ? centroid[d] : 0.0f);
        qp.q_centered[static_cast<size_t>(d)] = v;
        nsq += static_cast<double>(v) * v;
        abs_sum += static_cast<double>(std::fabs(v));
    }
    qp.q_norm_sq = (q_norm_sq_override >= 0.0f) ? q_norm_sq_override : static_cast<float>(nsq);

    float max_gsum = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const int base = g * grp_dims;
        float gs = 0.0f;
        for (int k = 0; k < grp_dims && base + k < d_fs; ++k) {
            gs += std::fabs(qp.q_centered[static_cast<size_t>(base + k)]);
        }
        if (gs > max_gsum) max_gsum = gs;
    }

    const float max_span = span_mult * max_gsum;
    const double bias_sum = -static_cast<double>(mult_M) * abs_sum;
    if (max_span <= 1e-12f) {
        std::memset(qp.lut.data(), 0, static_cast<size_t>(n_groups) * 16u);
        qp.q_scale = 0.0f;
        qp.lut_bias = static_cast<float>(bias_sum);
        qp.q_scale_m2 = 0.0f;
        qp.lut_bias_m2 = -2.0f * qp.lut_bias;
        return;
    }
    qp.q_scale = max_span / 255.0f;
    qp.lut_bias = static_cast<float>(bias_sum);
    qp.q_scale_m2 = -2.0f * qp.q_scale;
    qp.lut_bias_m2 = -2.0f * qp.lut_bias;
    const float inv_s = 255.0f / max_span;

    for (int g = 0; g < n_groups; ++g) {
        uint8_t* gl = qp.lut.data() + static_cast<size_t>(g) * 16u;
        if (bits == 4) {
            const float qv = (g < d_fs) ? qp.q_centered[static_cast<size_t>(g)] : 0.0f;
            const float neg_lo = 15.0f * std::fabs(qv);
            for (int c = 0; c < 16; ++c) {
                const float diff = qv * static_cast<float>(2 * c - 15) + neg_lo;
                const int qi = static_cast<int>(std::lround(diff * inv_s));
                gl[c] = static_cast<uint8_t>(std::clamp(qi, 0, 255));
            }
        } else if (bits == 2) {
            const int base = g * 2;
            const float q0 = (base < d_fs) ? qp.q_centered[static_cast<size_t>(base)] : 0.0f;
            const float q1 = (base + 1 < d_fs) ? qp.q_centered[static_cast<size_t>(base + 1)] : 0.0f;
            const float neg_lo = 3.0f * (std::fabs(q0) + std::fabs(q1));
            for (int nib = 0; nib < 16; ++nib) {
                const float o0 = static_cast<float>(2 * (nib & 3) - 3);
                const float o1 = static_cast<float>(2 * ((nib >> 2) & 3) - 3);
                const float diff = (q0 * o0 + q1 * o1) + neg_lo;
                const int qi = static_cast<int>(std::lround(diff * inv_s));
                gl[nib] = static_cast<uint8_t>(std::clamp(qi, 0, 255));
            }
        } else {
            const int base = g * 4;
            const float q0 = (base < d_fs) ? qp.q_centered[static_cast<size_t>(base)] : 0.0f;
            const float q1 = (base + 1 < d_fs) ? qp.q_centered[static_cast<size_t>(base + 1)] : 0.0f;
            const float q2 = (base + 2 < d_fs) ? qp.q_centered[static_cast<size_t>(base + 2)] : 0.0f;
            const float q3 = (base + 3 < d_fs) ? qp.q_centered[static_cast<size_t>(base + 3)] : 0.0f;
            const float neg_lo = (std::fabs(q0) + std::fabs(q1)) + (std::fabs(q2) + std::fabs(q3));
            for (int nib = 0; nib < 16; ++nib) {
                const float val = q0 * ((nib & 1) ? 1.0f : -1.0f) + q1 * ((nib & 2) ? 1.0f : -1.0f) +
                                  q2 * ((nib & 4) ? 1.0f : -1.0f) + q3 * ((nib & 8) ? 1.0f : -1.0f);
                const int qi = static_cast<int>(std::lround((val + neg_lo) * inv_s));
                gl[nib] = static_cast<uint8_t>(std::clamp(qi, 0, 255));
            }
        }
    }
}

#if defined(__AVX2__)
inline void prepare_query_fs_avx2(const float* q_rot, const float* centroid, int d_fs, int bits, QueryPrepFS& qp,
                                  float q_norm_sq_override = -1.0f) {
    qp.d_fs = d_fs;
    qp.bits = bits;
    qp.n_groups = fs_n_groups(d_fs, bits);
    qp.q_centered.resize(static_cast<size_t>(d_fs));
    const int n_groups = qp.n_groups;
    qp.lut.resize(static_cast<size_t>(n_groups) * 16u);
    if (d_fs <= 0 || n_groups <= 0) {
        qp.q_norm_sq = (q_norm_sq_override >= 0.0f) ? q_norm_sq_override : 0.0f;
        qp.q_scale = 0.0f;
        qp.lut_bias = 0.0f;
        qp.q_scale_m2 = 0.0f;
        qp.lut_bias_m2 = 0.0f;
        return;
    }

    const int grp_dims = (bits == 4) ? 1 : ((bits == 2) ? 2 : 4);
    const float mult_M = (bits == 4) ? 15.0f : ((bits == 2) ? 3.0f : 1.0f);
    const float span_mult = 2.0f * mult_M;

    double nsq = 0.0;
    double abs_sum = 0.0;
    float max_gsum = 0.0f;
    int d = 0;
    if (d_fs >= 8) {
        const __m256 vabsmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 vmax = _mm256_setzero_ps();
        __m256d vnsq = _mm256_setzero_pd();
        __m256d vabssum = _mm256_setzero_pd();
        for (; d + 8 <= d_fs; d += 8) {
            __m256 v = _mm256_loadu_ps(q_rot + d);
            if (centroid) v = _mm256_sub_ps(v, _mm256_loadu_ps(centroid + d));
            _mm256_storeu_ps(qp.q_centered.data() + d, v);
            const __m256 va = _mm256_and_ps(v, vabsmask);
            const __m256d vd0 = _mm256_cvtps_pd(_mm256_castps256_ps128(va));
            const __m256d vd1 = _mm256_cvtps_pd(_mm256_extractf128_ps(va, 1));
            vnsq = _mm256_add_pd(vnsq, _mm256_add_pd(_mm256_mul_pd(vd0, vd0), _mm256_mul_pd(vd1, vd1)));
            vabssum = _mm256_add_pd(vabssum, _mm256_add_pd(vd0, vd1));
            if (bits == 4) {
                vmax = _mm256_max_ps(vmax, va);
            } else if (bits == 2) {
                const __m256 p2 = _mm256_add_ps(va, _mm256_permute_ps(va, 0xB1));
                vmax = _mm256_max_ps(vmax, p2);
            } else {
                const __m256 p2 = _mm256_add_ps(va, _mm256_permute_ps(va, 0xB1));
                const __m256 p4 = _mm256_add_ps(p2, _mm256_permute_ps(p2, 0x4E));
                vmax = _mm256_max_ps(vmax, p4);
            }
        }
        max_gsum = std::max(max_gsum, hmax_ps_avx2(vmax));
        alignas(32) double d4[4];
        _mm256_store_pd(d4, vnsq);
        nsq += d4[0] + d4[1] + d4[2] + d4[3];
        _mm256_store_pd(d4, vabssum);
        abs_sum += d4[0] + d4[1] + d4[2] + d4[3];
    }
    const int tail_g0 = d / grp_dims;
    for (; d < d_fs; ++d) {
        const float v = q_rot[d] - (centroid ? centroid[d] : 0.0f);
        qp.q_centered[static_cast<size_t>(d)] = v;
        nsq += static_cast<double>(v) * v;
        abs_sum += static_cast<double>(std::fabs(v));
    }
    for (int g = tail_g0; g < n_groups; ++g) {
        const int base = g * grp_dims;
        float gs = 0.0f;
        for (int k = 0; k < grp_dims && base + k < d_fs; ++k) {
            gs += std::fabs(qp.q_centered[static_cast<size_t>(base + k)]);
        }
        if (gs > max_gsum) max_gsum = gs;
    }

    qp.q_norm_sq = (q_norm_sq_override >= 0.0f) ? q_norm_sq_override : static_cast<float>(nsq);
    const float max_span = span_mult * max_gsum;
    const double bias_sum = -static_cast<double>(mult_M) * abs_sum;
    if (max_span <= 1e-12f) {
        std::memset(qp.lut.data(), 0, static_cast<size_t>(n_groups) * 16u);
        qp.q_scale = 0.0f;
        qp.lut_bias = static_cast<float>(bias_sum);
        qp.q_scale_m2 = 0.0f;
        qp.lut_bias_m2 = -2.0f * qp.lut_bias;
        return;
    }
    qp.q_scale = max_span / 255.0f;
    qp.lut_bias = static_cast<float>(bias_sum);
    qp.q_scale_m2 = -2.0f * qp.q_scale;
    qp.lut_bias_m2 = -2.0f * qp.lut_bias;
    const float inv_s = 255.0f / max_span;

    const __m256 vinvs = _mm256_set1_ps(inv_s);
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i v255 = _mm256_set1_epi32(255);
    const float* __restrict__ qc = qp.q_centered.data();
    uint8_t* __restrict__ lut = qp.lut.data();

    auto pack_store16 = [&](uint8_t* gl, __m256 dlo, __m256 dhi) __attribute__((always_inline)) {
        const __m256i qlo =
            _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(af_fmadd256(dlo, vinvs, vhalf)), vzero), v255);
        const __m256i qhi =
            _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(af_fmadd256(dhi, vinvs, vhalf)), vzero), v255);
        const __m128i p16_lo = _mm_packus_epi32(_mm256_castsi256_si128(qlo), _mm256_extracti128_si256(qlo, 1));
        const __m128i p16_hi = _mm_packus_epi32(_mm256_castsi256_si128(qhi), _mm256_extracti128_si256(qhi, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(gl), _mm_packus_epi16(p16_lo, p16_hi));
    };

    if (bits == 4) {
        const __m256 vo_lo = _mm256_setr_ps(-15.f, -13.f, -11.f, -9.f, -7.f, -5.f, -3.f, -1.f);
        for (int g = 0; g < n_groups; ++g) {
            const float qv = (g < d_fs) ? qc[g] : 0.0f;
            const __m256 vqv = _mm256_set1_ps(qv);
            const __m256 vneglo = _mm256_set1_ps(15.0f * std::fabs(qv));
            const __m256 dlo = af_fmadd256(vqv, vo_lo, vneglo);
            const __m256 dhi = _mm256_add_ps(dlo, _mm256_set1_ps(16.0f * qv));
            pack_store16(lut + static_cast<size_t>(g) * 16u, dlo, dhi);
        }
    } else if (bits == 2) {
        const __m256 vo0 = _mm256_setr_ps(-3.f, -1.f, 1.f, 3.f, -3.f, -1.f, 1.f, 3.f);
        const __m256 vo1_lo = _mm256_setr_ps(-3.f, -3.f, -3.f, -3.f, -1.f, -1.f, -1.f, -1.f);
        for (int g = 0; g < n_groups; ++g) {
            const int base = g * 2;
            const float q0 = (base < d_fs) ? qc[base] : 0.0f;
            const float q1 = (base + 1 < d_fs) ? qc[base + 1] : 0.0f;
            const __m256 vq1 = _mm256_set1_ps(q1);
            const __m256 vneglo = _mm256_set1_ps(3.0f * (std::fabs(q0) + std::fabs(q1)));
            const __m256 dlo = af_fmadd256(_mm256_set1_ps(q0), vo0, af_fmadd256(vq1, vo1_lo, vneglo));
            const __m256 dhi = _mm256_add_ps(dlo, _mm256_set1_ps(4.0f * q1));
            pack_store16(lut + static_cast<size_t>(g) * 16u, dlo, dhi);
        }
    } else {
        const __m256 vo0 = _mm256_setr_ps(-1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f);
        const __m256 vo1 = _mm256_setr_ps(-1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, 1.f);
        const __m256 vo2 = _mm256_setr_ps(-1.f, -1.f, -1.f, -1.f, 1.f, 1.f, 1.f, 1.f);
        for (int g = 0; g < n_groups; ++g) {
            const int base = g * 4;
            const float q0 = (base < d_fs) ? qc[base] : 0.0f;
            const float q1 = (base + 1 < d_fs) ? qc[base + 1] : 0.0f;
            const float q2 = (base + 2 < d_fs) ? qc[base + 2] : 0.0f;
            const float q3 = (base + 3 < d_fs) ? qc[base + 3] : 0.0f;
            const float neg_lo = (std::fabs(q0) + std::fabs(q1)) + (std::fabs(q2) + std::fabs(q3));
            const __m256 vbase = _mm256_set1_ps(neg_lo - q3);
            const __m256 dlo =
                af_fmadd256(_mm256_set1_ps(q0), vo0,
                            af_fmadd256(_mm256_set1_ps(q1), vo1, af_fmadd256(_mm256_set1_ps(q2), vo2, vbase)));
            const __m256 dhi = _mm256_add_ps(dlo, _mm256_set1_ps(2.0f * q3));
            pack_store16(lut + static_cast<size_t>(g) * 16u, dlo, dhi);
        }
    }
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
inline void prepare_query_fs_avx512(const float* q_rot, const float* centroid, int d_fs, int bits, QueryPrepFS& qp,
                                    float q_norm_sq_override = -1.0f) {
    qp.d_fs = d_fs;
    qp.bits = bits;
    qp.n_groups = fs_n_groups(d_fs, bits);
    qp.q_centered.resize(static_cast<size_t>(d_fs));
    const int n_groups = qp.n_groups;
    qp.lut.resize(static_cast<size_t>(n_groups) * 16u);
    if (d_fs <= 0 || n_groups <= 0) {
        qp.q_norm_sq = (q_norm_sq_override >= 0.0f) ? q_norm_sq_override : 0.0f;
        qp.q_scale = 0.0f;
        qp.lut_bias = 0.0f;
        qp.q_scale_m2 = 0.0f;
        qp.lut_bias_m2 = 0.0f;
        return;
    }

    const int grp_dims = (bits == 4) ? 1 : ((bits == 2) ? 2 : 4);
    const float mult_M = (bits == 4) ? 15.0f : ((bits == 2) ? 3.0f : 1.0f);
    const float span_mult = 2.0f * mult_M;

    double nsq = 0.0;
    double abs_sum = 0.0;
    float max_gsum = 0.0f;
    int d = 0;
    if (d_fs >= 16) {
        const __m512i vabsmask = _mm512_set1_epi32(0x7FFFFFFF);
        __m512 vmax = _mm512_setzero_ps();
        __m512d vnsq = _mm512_setzero_pd();
        __m512d vabssum = _mm512_setzero_pd();
        for (; d + 16 <= d_fs; d += 16) {
            __m512 v = _mm512_loadu_ps(q_rot + d);
            if (centroid) v = _mm512_sub_ps(v, _mm512_loadu_ps(centroid + d));
            _mm512_storeu_ps(qp.q_centered.data() + d, v);
            const __m512 va = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), vabsmask));
            const __m512d vd0 = _mm512_cvtps_pd(_mm512_castps512_ps256(va));
            const __m512d vd1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(va, 1));
            vnsq = _mm512_fmadd_pd(vd0, vd0, _mm512_fmadd_pd(vd1, vd1, vnsq));
            vabssum = _mm512_add_pd(vabssum, _mm512_add_pd(vd0, vd1));
            if (bits == 4) {
                vmax = _mm512_max_ps(vmax, va);
            } else if (bits == 2) {
                const __m512 p2 = _mm512_add_ps(va, _mm512_permute_ps(va, 0xB1));
                vmax = _mm512_max_ps(vmax, p2);
            } else {
                const __m512 p2 = _mm512_add_ps(va, _mm512_permute_ps(va, 0xB1));
                const __m512 p4 = _mm512_add_ps(p2, _mm512_permute_ps(p2, 0x4E));
                vmax = _mm512_max_ps(vmax, p4);
            }
        }
        max_gsum = std::max(max_gsum, _mm512_reduce_max_ps(vmax));
        nsq += _mm512_reduce_add_pd(vnsq);
        abs_sum += _mm512_reduce_add_pd(vabssum);
    }
    const int tail_g0 = d / grp_dims;
    for (; d < d_fs; ++d) {
        const float v = q_rot[d] - (centroid ? centroid[d] : 0.0f);
        qp.q_centered[static_cast<size_t>(d)] = v;
        nsq += static_cast<double>(v) * v;
        abs_sum += static_cast<double>(std::fabs(v));
    }
    for (int g = tail_g0; g < n_groups; ++g) {
        const int base = g * grp_dims;
        float gs = 0.0f;
        for (int k = 0; k < grp_dims && base + k < d_fs; ++k) {
            gs += std::fabs(qp.q_centered[static_cast<size_t>(base + k)]);
        }
        if (gs > max_gsum) max_gsum = gs;
    }

    qp.q_norm_sq = (q_norm_sq_override >= 0.0f) ? q_norm_sq_override : static_cast<float>(nsq);
    const float max_span = span_mult * max_gsum;
    const double bias_sum = -static_cast<double>(mult_M) * abs_sum;
    if (max_span <= 1e-12f) {
        std::memset(qp.lut.data(), 0, static_cast<size_t>(n_groups) * 16u);
        qp.q_scale = 0.0f;
        qp.lut_bias = static_cast<float>(bias_sum);
        qp.q_scale_m2 = 0.0f;
        qp.lut_bias_m2 = -2.0f * qp.lut_bias;
        return;
    }
    qp.q_scale = max_span / 255.0f;
    qp.lut_bias = static_cast<float>(bias_sum);
    qp.q_scale_m2 = -2.0f * qp.q_scale;
    qp.lut_bias_m2 = -2.0f * qp.lut_bias;
    const float inv_s = 255.0f / max_span;

    const __m512 vinvs = _mm512_set1_ps(inv_s);
    const __m512 vhalf = _mm512_set1_ps(0.5f);
    const __m512i vzero5 = _mm512_setzero_si512();
    const __m512i v255_5 = _mm512_set1_epi32(255);
    const float* __restrict__ qc = qp.q_centered.data();
    uint8_t* __restrict__ lut = qp.lut.data();

    if (bits == 4) {
        const __m512 vo = _mm512_setr_ps(-15.f, -13.f, -11.f, -9.f, -7.f, -5.f, -3.f, -1.f, 1.f, 3.f, 5.f, 7.f, 9.f,
                                         11.f, 13.f, 15.f);
        for (int g = 0; g < n_groups; ++g) {
            const float qv = (g < d_fs) ? qc[g] : 0.0f;
            const __m512 diff = _mm512_fmadd_ps(_mm512_set1_ps(qv), vo, _mm512_set1_ps(15.0f * std::fabs(qv)));
            const __m512i qi = _mm512_cvttps_epi32(_mm512_fmadd_ps(diff, vinvs, vhalf));
            const __m512i cl = _mm512_min_epi32(_mm512_max_epi32(qi, vzero5), v255_5);
            _mm512_mask_cvtepi32_storeu_epi8(lut + static_cast<size_t>(g) * 16u, 0xFFFFu, cl);
        }
    } else if (bits == 2) {
        const __m512 vo0 =
            _mm512_setr_ps(-3.f, -1.f, 1.f, 3.f, -3.f, -1.f, 1.f, 3.f, -3.f, -1.f, 1.f, 3.f, -3.f, -1.f, 1.f, 3.f);
        const __m512 vo1 =
            _mm512_setr_ps(-3.f, -3.f, -3.f, -3.f, -1.f, -1.f, -1.f, -1.f, 1.f, 1.f, 1.f, 1.f, 3.f, 3.f, 3.f, 3.f);
        for (int g = 0; g < n_groups; ++g) {
            const int base = g * 2;
            const float q0 = (base < d_fs) ? qc[base] : 0.0f;
            const float q1 = (base + 1 < d_fs) ? qc[base + 1] : 0.0f;
            const __m512 vneglo = _mm512_set1_ps(3.0f * (std::fabs(q0) + std::fabs(q1)));
            const __m512 diff =
                _mm512_fmadd_ps(_mm512_set1_ps(q0), vo0, _mm512_fmadd_ps(_mm512_set1_ps(q1), vo1, vneglo));
            const __m512i qi = _mm512_cvttps_epi32(_mm512_fmadd_ps(diff, vinvs, vhalf));
            const __m512i cl = _mm512_min_epi32(_mm512_max_epi32(qi, vzero5), v255_5);
            _mm512_mask_cvtepi32_storeu_epi8(lut + static_cast<size_t>(g) * 16u, 0xFFFFu, cl);
        }
    } else {
        const __m512 vo0 =
            _mm512_setr_ps(-1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f);
        const __m512 vo1 =
            _mm512_setr_ps(-1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, 1.f);
        const __m512 vo2 =
            _mm512_setr_ps(-1.f, -1.f, -1.f, -1.f, 1.f, 1.f, 1.f, 1.f, -1.f, -1.f, -1.f, -1.f, 1.f, 1.f, 1.f, 1.f);
        const __m512 vo3 =
            _mm512_setr_ps(-1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f);
        for (int g = 0; g < n_groups; ++g) {
            const int base = g * 4;
            const float q0 = (base < d_fs) ? qc[base] : 0.0f;
            const float q1 = (base + 1 < d_fs) ? qc[base + 1] : 0.0f;
            const float q2 = (base + 2 < d_fs) ? qc[base + 2] : 0.0f;
            const float q3 = (base + 3 < d_fs) ? qc[base + 3] : 0.0f;
            const __m512 vneglo = _mm512_set1_ps((std::fabs(q0) + std::fabs(q1)) + (std::fabs(q2) + std::fabs(q3)));
            const __m512 diff =
                _mm512_fmadd_ps(_mm512_set1_ps(q0), vo0,
                                _mm512_fmadd_ps(_mm512_set1_ps(q1), vo1,
                                                _mm512_fmadd_ps(_mm512_set1_ps(q2), vo2,
                                                                _mm512_fmadd_ps(_mm512_set1_ps(q3), vo3, vneglo))));
            const __m512i qi = _mm512_cvttps_epi32(_mm512_fmadd_ps(diff, vinvs, vhalf));
            const __m512i cl = _mm512_min_epi32(_mm512_max_epi32(qi, vzero5), v255_5);
            _mm512_mask_cvtepi32_storeu_epi8(lut + static_cast<size_t>(g) * 16u, 0xFFFFu, cl);
        }
    }
}
#endif

inline void prepare_query_fs(const float* q_rot, const float* centroid, int d_fs, int bits, QueryPrepFS& qp,
                             float q_norm_sq_override = -1.0f) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    prepare_query_fs_avx512(q_rot, centroid, d_fs, bits, qp, q_norm_sq_override);
#elif defined(__AVX2__)
    prepare_query_fs_avx2(q_rot, centroid, d_fs, bits, qp, q_norm_sq_override);
#else
    prepare_query_fs_scalar(q_rot, centroid, d_fs, bits, qp, q_norm_sq_override);
#endif
}

// Encodes one rotated vector into packed nibble groups [n_groups nibbles -> (n_groups+1)/2 bytes]
// with exact full-D residual-norm compensation in out_f_add = ||x_c||^2 + res_norm_sq.
inline void encode_fs_vector(const float* x_rot, const float* centroid, int d_fs, int bits, float res_norm_sq,
                             uint8_t* out_nibbles_packed, float& out_f_add, float& out_f_res) {
    const int n_groups = fs_n_groups(d_fs, bits);
    const size_t nbytes = static_cast<size_t>((n_groups + 1) / 2);
    std::memset(out_nibbles_packed, 0, nbytes);
    auto set_nib = [&](int g, uint8_t nib) noexcept {
        out_nibbles_packed[static_cast<size_t>(g >> 1)] |= static_cast<uint8_t>((nib & 0x0Fu) << ((g & 1) * 4));
    };

    static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_xc;
    if (static_cast<int>(tl_xc.size()) < d_fs) tl_xc.resize(static_cast<size_t>(d_fs));
    float* xc = tl_xc.data();
    double nsq = 0.0;
    for (int d = 0; d < d_fs; ++d) {
        const float v = x_rot[d] - (centroid ? centroid[d] : 0.0f);
        xc[d] = v;
        nsq += static_cast<double>(v) * v;
    }
    const double res_sq = (res_norm_sq > 0.0f) ? static_cast<double>(res_norm_sq) : 0.0;
    out_f_add = static_cast<float>(nsq + res_sq);
    const double norm_x = std::sqrt(nsq);
    if (norm_x < 1e-12) {
        out_f_res = 0.0f;
        return;
    }

    if (bits == 1) {
        double ip_xo = 0.0;
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d_fs));
        for (int g = 0; g < n_groups; ++g) {
            uint8_t nib = 0;
            const int base = g * 4;
            for (int k = 0; k < 4 && base + k < d_fs; ++k) {
                const float xv = xc[base + k];
                if (xv >= 0.0f) {
                    nib |= static_cast<uint8_t>(1u << k);
                    ip_xo += static_cast<double>(xv) * inv_sqrt_d;
                } else {
                    ip_xo -= static_cast<double>(xv) * inv_sqrt_d;
                }
            }
            set_nib(g, nib);
        }
        const double cos_xo = std::max(ip_xo / norm_x, 1e-6);
        out_f_res = static_cast<float>(norm_x / (cos_xo * std::sqrt(static_cast<double>(d_fs))));
    } else if (bits == 2) {
        const double inv_norm = 1.0 / norm_x;
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d_fs));
        constexpr double kMults[5] = {1.5, 2.0, 2.5, 3.0, 3.5};
        float inv_steps[5];
        for (int m = 0; m < 5; ++m) inv_steps[m] = static_cast<float>(inv_norm / (kMults[m] * inv_sqrt_d));
        double best_cos = -1.0, best_norm_o = 1.0;
        int best_m = 0;
        for (int m = 0; m < 5; ++m) {
            double ip = 0.0, ono = 0.0;
            for (int d = 0; d < d_fs; ++d) {
                const int c = std::clamp(static_cast<int>(std::floor(xc[d] * inv_steps[m] + 2.0f)), 0, 3);
                const double o = static_cast<double>(2 * c - 3);
                ip += static_cast<double>(xc[d]) * o;
                ono += o * o;
            }
            const double norm_o = std::sqrt(std::max(ono, 1e-12));
            const double cos_v = (ip / norm_o) * inv_norm;
            if (cos_v > best_cos) {
                best_cos = cos_v;
                best_norm_o = norm_o;
                best_m = m;
            }
        }
        const float bis = inv_steps[best_m];
        for (int g = 0; g < n_groups; ++g) {
            const int base = g * 2;
            const int c0 = (base < d_fs) ? std::clamp(static_cast<int>(std::floor(xc[base] * bis + 2.0f)), 0, 3) : 0;
            const int c1 =
                (base + 1 < d_fs) ? std::clamp(static_cast<int>(std::floor(xc[base + 1] * bis + 2.0f)), 0, 3) : 0;
            set_nib(g, static_cast<uint8_t>(c0 | (c1 << 2)));
        }
        const double cos_xo = std::max(best_cos, 1e-6);
        out_f_res = static_cast<float>(norm_x / (cos_xo * best_norm_o));
    } else {
        // 4-bit symmetric levels c in [0..15] -> o = 2*c - 15 in {-15, -13, ..., +15}.
        const double inv_norm = 1.0 / norm_x;
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d_fs));
        constexpr double kMults[5] = {2.5, 3.0, 3.5, 4.0, 4.5};
        float inv_steps[5];
        for (int m = 0; m < 5; ++m) inv_steps[m] = static_cast<float>(inv_norm * 7.5 / (kMults[m] * inv_sqrt_d));
        double best_cos = -1.0, best_norm_o = 1.0;
        int best_m = 0;
        for (int m = 0; m < 5; ++m) {
            double ip = 0.0, ono = 0.0;
            for (int d = 0; d < d_fs; ++d) {
                const int c = std::clamp(static_cast<int>(std::floor(xc[d] * inv_steps[m] + 8.0f)), 0, 15);
                const double o = static_cast<double>(2 * c - 15);
                ip += static_cast<double>(xc[d]) * o;
                ono += o * o;
            }
            const double norm_o = std::sqrt(std::max(ono, 1e-12));
            const double cos_v = (ip / norm_o) * inv_norm;
            if (cos_v > best_cos) {
                best_cos = cos_v;
                best_norm_o = norm_o;
                best_m = m;
            }
        }
        const float bis = inv_steps[best_m];
        for (int g = 0; g < d_fs; ++g) {
            const int c = std::clamp(static_cast<int>(std::floor(xc[g] * bis + 8.0f)), 0, 15);
            set_nib(g, static_cast<uint8_t>(c));
        }
        const double cos_xo = std::max(best_cos, 1e-6);
        out_f_res = static_cast<float>(norm_x / (cos_xo * best_norm_o));
    }
}

// FastScan 32-lane scoring kernel in native hardware lane order (kFsLanePerm).
// Returns uint32_t surv_mask where bit l is 1 iff est32[l] < worst (for pre-visited filtering).
// Invalid lanes have f_add = +inf and f_res = 0.0f so est32[l] = +inf and bit l == 0.
inline uint32_t fastscan_32_fs_scalar(const uint8_t* __restrict__ block_ptr, bool fp32_hdr, int n_groups,
                                      const QueryPrepFS& qp, float worst, float est32[32]) noexcept {
    const size_t hdr_bytes = fp32_hdr ? sizeof(FastScanBlock32HeaderFP32) : sizeof(FastScanBlock32HeaderFP16);
    const uint8_t* __restrict__ code = block_ptr + hdr_bytes;
    int32_t slot_sums[32] = {};
    const uint8_t* __restrict__ lut = qp.lut.data();
    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* gl = lut + static_cast<size_t>(g) * 16u;
        const uint8_t* gb = code + static_cast<size_t>(g) * 16u;
        for (int i = 0; i < 16; ++i) {
            slot_sums[2 * i] += gl[gb[i] & 0x0Fu];
            slot_sums[2 * i + 1] += gl[(gb[i] >> 4) & 0x0Fu];
        }
    }
    uint32_t surv = 0u;
    const float qn2 = qp.q_norm_sq;
    const float qsm2 = qp.q_scale_m2;
    const float biasm2 = qp.lut_bias_m2;
    if (fp32_hdr) {
        const auto* hdr = reinterpret_cast<const FastScanBlock32HeaderFP32*>(block_ptr);
        for (int l = 0; l < 32; ++l) {
            const float dot_s = qsm2 * static_cast<float>(slot_sums[kFsLanePerm[l]]) + biasm2;
            const float est = (hdr->f_add[l] + qn2) + hdr->f_res[l] * dot_s;
            est32[l] = est;
            if (est < worst) surv |= (uint32_t{1} << l);
        }
    } else {
        const auto* hdr = reinterpret_cast<const FastScanBlock32HeaderFP16*>(block_ptr);
        for (int l = 0; l < 32; ++l) {
            const float fa = fp16_to_float(hdr->f_add[l]);
            const float fr = fp16_to_float(hdr->f_res[l]);
            const float dot_s = qsm2 * static_cast<float>(slot_sums[kFsLanePerm[l]]) + biasm2;
            const float est = (fa + qn2) + fr * dot_s;
            est32[l] = est;
            if (est < worst) surv |= (uint32_t{1} << l);
        }
    }
    return surv;
}

#if defined(__AVX2__)
inline uint32_t fastscan_32_fs_avx2(const uint8_t* __restrict__ block_ptr, bool fp32_hdr, int n_groups,
                                    const QueryPrepFS& qp, float worst, float est32[32]) noexcept {
    const size_t hdr_bytes = fp32_hdr ? sizeof(FastScanBlock32HeaderFP32) : sizeof(FastScanBlock32HeaderFP16);
    const uint8_t* __restrict__ blk_data = block_ptr + hdr_bytes;
    const uint8_t* __restrict__ lut = qp.lut.data();
    const __m256i m0F2 = _mm256_set1_epi8(0x0F);
    const __m256i m00FF2 = _mm256_set1_epi16(0x00FF);
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    auto fold2 = [](__m256i u) __attribute__((always_inline)) -> __m256i {
        return _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(u)),
                                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u, 1)));
    };
    int g = 0;
    for (; g + 2 <= n_groups;) {
        const int ge = std::min(n_groups & ~1, g + 512);
        __m256i u_le = _mm256_setzero_si256();
        __m256i u_he = _mm256_setzero_si256();
        __m256i u_lo = _mm256_setzero_si256();
        __m256i u_ho = _mm256_setzero_si256();
        for (; g < ge; g += 2) {
            const __m256i lut256 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut + static_cast<size_t>(g) * 16u));
            const __m256i v =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk_data + static_cast<size_t>(g) * 16u));
            const __m256i r_lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(v, m0F2));
            const __m256i r_hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F2));
            u_le = _mm256_add_epi16(u_le, _mm256_and_si256(r_lo, m00FF2));
            u_lo = _mm256_add_epi16(u_lo, _mm256_srli_epi16(r_lo, 8));
            u_he = _mm256_add_epi16(u_he, _mm256_and_si256(r_hi, m00FF2));
            u_ho = _mm256_add_epi16(u_ho, _mm256_srli_epi16(r_hi, 8));
        }
        a0 = _mm256_add_epi32(a0, fold2(u_le));
        a1 = _mm256_add_epi32(a1, fold2(u_he));
        a2 = _mm256_add_epi32(a2, fold2(u_lo));
        a3 = _mm256_add_epi32(a3, fold2(u_ho));
    }
    if (g < n_groups) {
        const __m128i m0F = _mm_set1_epi8(0x0F);
        const __m128i m00FF = _mm_set1_epi16(0x00FF);
        const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + static_cast<size_t>(g) * 16u));
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_data + static_cast<size_t>(g) * 16u));
        const __m128i r_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(v, m0F));
        const __m128i r_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(v, 4), m0F));
        a0 = _mm256_add_epi32(a0, _mm256_cvtepu16_epi32(_mm_and_si128(r_lo, m00FF)));
        a1 = _mm256_add_epi32(a1, _mm256_cvtepu16_epi32(_mm_and_si128(r_hi, m00FF)));
        a2 = _mm256_add_epi32(a2, _mm256_cvtepu16_epi32(_mm_srli_epi16(r_lo, 8)));
        a3 = _mm256_add_epi32(a3, _mm256_cvtepu16_epi32(_mm_srli_epi16(r_hi, 8)));
    }
    const __m256 vqsm2 = _mm256_set1_ps(qp.q_scale_m2);
    const __m256 vbiasm2 = _mm256_set1_ps(qp.lut_bias_m2);
    const __m256 vqn2 = _mm256_set1_ps(qp.q_norm_sq);
    const __m256 vworst = _mm256_set1_ps(worst);
    __m256 d0, d1, d2, d3;
    auto eval8 = [&](__m256i ai, __m256 fa, __m256 fr) __attribute__((always_inline)) -> __m256 {
        const __m256 dot_s = af_fmadd256(_mm256_cvtepi32_ps(ai), vqsm2, vbiasm2);
        return af_fmadd256(fr, dot_s, _mm256_add_ps(fa, vqn2));
    };
    if (fp32_hdr) {
        const auto* hdr = reinterpret_cast<const FastScanBlock32HeaderFP32*>(block_ptr);
        d0 = eval8(a0, _mm256_loadu_ps(hdr->f_add), _mm256_loadu_ps(hdr->f_res));
        d1 = eval8(a1, _mm256_loadu_ps(hdr->f_add + 8), _mm256_loadu_ps(hdr->f_res + 8));
        d2 = eval8(a2, _mm256_loadu_ps(hdr->f_add + 16), _mm256_loadu_ps(hdr->f_res + 16));
        d3 = eval8(a3, _mm256_loadu_ps(hdr->f_add + 24), _mm256_loadu_ps(hdr->f_res + 24));
    } else {
        const auto* hdr = reinterpret_cast<const FastScanBlock32HeaderFP16*>(block_ptr);
#if defined(__F16C__)
        d0 = eval8(a0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_add))),
                   _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_res))));
        d1 = eval8(a1, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_add + 8))),
                   _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_res + 8))));
        d2 = eval8(a2, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_add + 16))),
                   _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_res + 16))));
        d3 = eval8(a3, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_add + 24))),
                   _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_res + 24))));
#else
        alignas(32) float fa_buf[32], fr_buf[32];
        for (int l = 0; l < 32; ++l) {
            fa_buf[l] = fp16_to_float(hdr->f_add[l]);
            fr_buf[l] = fp16_to_float(hdr->f_res[l]);
        }
        d0 = eval8(a0, _mm256_load_ps(fa_buf), _mm256_load_ps(fr_buf));
        d1 = eval8(a1, _mm256_load_ps(fa_buf + 8), _mm256_load_ps(fr_buf + 8));
        d2 = eval8(a2, _mm256_load_ps(fa_buf + 16), _mm256_load_ps(fr_buf + 16));
        d3 = eval8(a3, _mm256_load_ps(fa_buf + 24), _mm256_load_ps(fr_buf + 24));
#endif
    }
    _mm256_storeu_ps(est32, d0);
    _mm256_storeu_ps(est32 + 8, d1);
    _mm256_storeu_ps(est32 + 16, d2);
    _mm256_storeu_ps(est32 + 24, d3);
    const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(d0, vworst, _CMP_LT_OQ)));
    const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(d1, vworst, _CMP_LT_OQ)));
    const uint32_t m2 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(d2, vworst, _CMP_LT_OQ)));
    const uint32_t m3 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(d3, vworst, _CMP_LT_OQ)));
    return m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
inline uint32_t fastscan_32_fs_avx512(const uint8_t* __restrict__ block_ptr, bool fp32_hdr, int n_groups,
                                      const QueryPrepFS& qp, float worst, float est32[32]) noexcept {
    const size_t hdr_bytes = fp32_hdr ? sizeof(FastScanBlock32HeaderFP32) : sizeof(FastScanBlock32HeaderFP16);
    const uint8_t* __restrict__ blk_data = block_ptr + hdr_bytes;
    const uint8_t* __restrict__ lut = qp.lut.data();
    const __m512i m0F5 = _mm512_set1_epi8(0x0F);
    const __m512i m00FF5 = _mm512_set1_epi16(0x00FF);
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    auto fold4 = [](__m512i u) __attribute__((always_inline)) -> __m256i {
        const __m512i s = _mm512_add_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(u)),
                                           _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(u, 1)));
        return _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1));
    };
    int g = 0;
    for (; g + 4 <= n_groups;) {
        const int ge = std::min(n_groups & ~3, g + 1024);
        __m512i u_le = _mm512_setzero_si512();
        __m512i u_he = _mm512_setzero_si512();
        __m512i u_lo = _mm512_setzero_si512();
        __m512i u_ho = _mm512_setzero_si512();
        for (; g < ge; g += 4) {
            const __m512i lut512 =
                _mm512_loadu_si512(reinterpret_cast<const void*>(lut + static_cast<size_t>(g) * 16u));
            const __m512i v512 =
                _mm512_loadu_si512(reinterpret_cast<const void*>(blk_data + static_cast<size_t>(g) * 16u));
            const __m512i r_lo = _mm512_shuffle_epi8(lut512, _mm512_and_si512(v512, m0F5));
            const __m512i r_hi = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(v512, 4), m0F5));
            u_le = _mm512_add_epi16(u_le, _mm512_and_si512(r_lo, m00FF5));
            u_lo = _mm512_add_epi16(u_lo, _mm512_srli_epi16(r_lo, 8));
            u_he = _mm512_add_epi16(u_he, _mm512_and_si512(r_hi, m00FF5));
            u_ho = _mm512_add_epi16(u_ho, _mm512_srli_epi16(r_hi, 8));
        }
        a0 = _mm256_add_epi32(a0, fold4(u_le));
        a1 = _mm256_add_epi32(a1, fold4(u_he));
        a2 = _mm256_add_epi32(a2, fold4(u_lo));
        a3 = _mm256_add_epi32(a3, fold4(u_ho));
    }
    if (g < n_groups) {
        const __m128i m0F = _mm_set1_epi8(0x0F);
        const __m128i m00FF = _mm_set1_epi16(0x00FF);
        for (; g < n_groups; ++g) {
            const __m128i lut128 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + static_cast<size_t>(g) * 16u));
            const __m128i v =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_data + static_cast<size_t>(g) * 16u));
            const __m128i r_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(v, m0F));
            const __m128i r_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(v, 4), m0F));
            a0 = _mm256_add_epi32(a0, _mm256_cvtepu16_epi32(_mm_and_si128(r_lo, m00FF)));
            a1 = _mm256_add_epi32(a1, _mm256_cvtepu16_epi32(_mm_and_si128(r_hi, m00FF)));
            a2 = _mm256_add_epi32(a2, _mm256_cvtepu16_epi32(_mm_srli_epi16(r_lo, 8)));
            a3 = _mm256_add_epi32(a3, _mm256_cvtepu16_epi32(_mm_srli_epi16(r_hi, 8)));
        }
    }
    const __m512i a01 = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
    const __m512i a23 = _mm512_inserti64x4(_mm512_castsi256_si512(a2), a3, 1);
    const __m512 vqsm2 = _mm512_set1_ps(qp.q_scale_m2);
    const __m512 vbiasm2 = _mm512_set1_ps(qp.lut_bias_m2);
    const __m512 vqn2 = _mm512_set1_ps(qp.q_norm_sq);
    const __m512 vworst = _mm512_set1_ps(worst);
    __m512 fa0, fa1, fr0, fr1;
    if (fp32_hdr) {
        const auto* hdr = reinterpret_cast<const FastScanBlock32HeaderFP32*>(block_ptr);
        fa0 = _mm512_loadu_ps(hdr->f_add);
        fa1 = _mm512_loadu_ps(hdr->f_add + 16);
        fr0 = _mm512_loadu_ps(hdr->f_res);
        fr1 = _mm512_loadu_ps(hdr->f_res + 16);
    } else {
        const auto* hdr = reinterpret_cast<const FastScanBlock32HeaderFP16*>(block_ptr);
        fa0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hdr->f_add)));
        fa1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hdr->f_add + 16)));
        fr0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hdr->f_res)));
        fr1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hdr->f_res + 16)));
    }
    const __m512 d0 =
        _mm512_fmadd_ps(fr0, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a01), vqsm2, vbiasm2), _mm512_add_ps(fa0, vqn2));
    const __m512 d1 =
        _mm512_fmadd_ps(fr1, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a23), vqsm2, vbiasm2), _mm512_add_ps(fa1, vqn2));
    _mm512_storeu_ps(est32, d0);
    _mm512_storeu_ps(est32 + 16, d1);
    const uint32_t m0 = static_cast<uint32_t>(_mm512_cmp_ps_mask(d0, vworst, _CMP_LT_OQ));
    const uint32_t m1 = static_cast<uint32_t>(_mm512_cmp_ps_mask(d1, vworst, _CMP_LT_OQ));
    return m0 | (m1 << 16);
}
#endif

inline uint32_t fastscan_32_fs(const uint8_t* __restrict__ block_ptr, bool fp32_hdr, int n_groups,
                               const QueryPrepFS& qp, float worst, float est32[32]) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    return fastscan_32_fs_avx512(block_ptr, fp32_hdr, n_groups, qp, worst, est32);
#elif defined(__AVX2__)
    return fastscan_32_fs_avx2(block_ptr, fp32_hdr, n_groups, qp, worst, est32);
#else
    return fastscan_32_fs_scalar(block_ptr, fp32_hdr, n_groups, qp, worst, est32);
#endif
}

// Single contiguous 64B-aligned co-located FastScan arena with blk_offsets[N+1].
// Zero silent truncation at degree 32: handles M0=48/64/96+ seamlessly.
struct FastScanColocArena {
    size_t N = 0;
    int d_fs = 0;
    int bits = 2;
    int n_groups = 0;
    bool use_fp32_header = false;
    size_t hdr_bytes = sizeof(FastScanBlock32HeaderFP16);
    size_t code_bytes = 0;
    size_t blk_bytes = 0;
    size_t total_blocks = 0;
    std::vector<size_t> blk_offsets;                         // [N + 1]
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> blocks_; // contiguous 64B-aligned slab

    bool empty() const noexcept { return total_blocks == 0 || blocks_.empty(); }
    size_t memoryBytes() const noexcept { return blocks_.size() + blk_offsets.size() * sizeof(size_t); }

    const uint8_t* blockPtr(size_t blk_idx) const noexcept { return blocks_.data() + blk_idx * blk_bytes; }
    uint8_t* blockPtr(size_t blk_idx) noexcept { return blocks_.data() + blk_idx * blk_bytes; }

    const uint32_t* nbrIds(size_t blk_idx) const noexcept {
        return reinterpret_cast<const uint32_t*>(blockPtr(blk_idx));
    }

    inline void prefetchBlock(size_t blk_idx, int l1_lines = 8) const noexcept {
        if (blk_bytes == 0) return;
        const uint8_t* p = blockPtr(blk_idx);
        const uintptr_t mis = reinterpret_cast<uintptr_t>(p) & 63u;
        const int ncl = static_cast<int>((mis + blk_bytes + 63u) / 64u);
        const int n_l1 = std::min(std::max(0, l1_lines), ncl);
        const uint8_t* base = p - mis;
        for (int cl = 0; cl < n_l1; ++cl) af_pf_t0(base + static_cast<size_t>(cl) * 64u);
        for (int cl = n_l1; cl < ncl; ++cl) af_pf_t1(base + static_cast<size_t>(cl) * 64u);
    }

    inline uint32_t scoreBlock32(size_t blk_idx, const QueryPrepFS& qp, float worst, float est32[32]) const noexcept {
        return fastscan_32_fs(blockPtr(blk_idx), use_fp32_header, n_groups, qp, worst, est32);
    }

    void initLayout(const FsConfig& cfg, bool fp32_hdr, const std::vector<size_t>& degs) {
        N = degs.size();
        d_fs = cfg.d_fs;
        bits = cfg.bits;
        n_groups = cfg.n_groups;
        use_fp32_header = fp32_hdr;
        hdr_bytes = fp32_hdr ? sizeof(FastScanBlock32HeaderFP32) : sizeof(FastScanBlock32HeaderFP16);
        code_bytes = cfg.block_code_bytes;
        blk_bytes = hdr_bytes + code_bytes;
        blk_offsets.assign(N + 1u, 0u);
        for (size_t i = 0; i < N; ++i) {
            const size_t n_b = (degs[i] + 31u) / 32u;
            blk_offsets[i + 1u] = blk_offsets[i] + n_b;
        }
        total_blocks = blk_offsets[N];
        blocks_.assign(total_blocks * blk_bytes, uint8_t{0});
    }

    // Packs up to 32 neighbors starting at `ids[0..cnt-1]` into block `blk_idx`.
    // Header fields are written in kFsLanePerm order; invalid lanes get nbr_ids=UINT32_MAX, f_add=+inf, f_res=0.
    void packBlock32(size_t blk_idx, const uint32_t* ids, int cnt, const uint8_t* node_codes, size_t node_code_bytes,
                     const float* node_f_add, const float* node_f_res, size_t max_nodes,
                     const uint8_t* is_tomb = nullptr) noexcept {
        uint8_t* blk = blockPtr(blk_idx);
        uint8_t* code_dst = blk + hdr_bytes;
        std::memset(code_dst, 0, code_bytes);

        constexpr float inf = std::numeric_limits<float>::infinity();
        constexpr uint16_t inf16 = 0x7C00u;
        if (use_fp32_header) {
            auto* hdr = reinterpret_cast<FastScanBlock32HeaderFP32*>(blk);
            for (int l = 0; l < 32; ++l) {
                hdr->nbr_ids[l] = UINT32_MAX;
                hdr->f_add[l] = inf;
                hdr->f_res[l] = 0.0f;
            }
        } else {
            auto* hdr = reinterpret_cast<FastScanBlock32HeaderFP16*>(blk);
            for (int l = 0; l < 32; ++l) {
                hdr->nbr_ids[l] = UINT32_MAX;
                hdr->f_add[l] = inf16;
                hdr->f_res[l] = 0u;
            }
        }

        const int lim = std::min(32, cnt);
        for (int s = 0; s < lim; ++s) {
            const uint32_t u = ids[s];
            if (u >= max_nodes || (is_tomb && is_tomb[u])) continue;
            const int lane = kFsSlotToLane[static_cast<size_t>(s)];
            if (use_fp32_header) {
                auto* hdr = reinterpret_cast<FastScanBlock32HeaderFP32*>(blk);
                hdr->nbr_ids[lane] = u;
                hdr->f_add[lane] = node_f_add[u];
                hdr->f_res[lane] = node_f_res[u];
            } else {
                auto* hdr = reinterpret_cast<FastScanBlock32HeaderFP16*>(blk);
                hdr->nbr_ids[lane] = u;
                hdr->f_add[lane] = float_to_fp16(node_f_add[u]);
                hdr->f_res[lane] = float_to_fp16(node_f_res[u]);
            }
            const uint8_t* nc = node_codes + static_cast<size_t>(u) * node_code_bytes;
            const size_t byte_idx = static_cast<size_t>(s >> 1);
            const int shift = (s & 1) * 4;
            for (int g = 0; g < n_groups; ++g) {
                const uint8_t nib = static_cast<uint8_t>((nc[static_cast<size_t>(g >> 1)] >> ((g & 1) * 4)) & 0x0Fu);
                code_dst[static_cast<size_t>(g) * 16u + byte_idx] |= static_cast<uint8_t>(nib << shift);
            }
        }
    }
};

// Compact L2-resident FastScan code table for HNSW upper-layer nodes.
struct UpperFsCodes {
    int d_fs = 0;
    int bits = 2;
    int n_groups = 0;
    size_t code_bytes = 0;
    std::vector<uint32_t> node_to_slot; // [N] -> slot index or UINT32_MAX
    std::vector<float, AlignedAlloc<float, 64>> f_add;
    std::vector<float, AlignedAlloc<float, 64>> f_res;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> codes; // [n_upper * code_bytes]

    bool empty() const noexcept { return codes.empty() || node_to_slot.empty(); }
    bool hasNode(uint32_t id) const noexcept { return id < node_to_slot.size() && node_to_slot[id] != UINT32_MAX; }

    float scoreNode(uint32_t id, const QueryPrepFS& qp) const noexcept {
        if (!hasNode(id)) return std::numeric_limits<float>::infinity();
        const size_t slot = static_cast<size_t>(node_to_slot[id]);
        const uint8_t* nc = codes.data() + slot * code_bytes;
        const uint8_t* lut = qp.lut.data();
        int32_t lut_sum = 0;
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t nib = static_cast<uint8_t>((nc[static_cast<size_t>(g >> 1)] >> ((g & 1) * 4)) & 0x0Fu);
            lut_sum += lut[static_cast<size_t>(g) * 16u + nib];
        }
        return (f_add[slot] + qp.q_norm_sq) +
               f_res[slot] * (qp.q_scale_m2 * static_cast<float>(lut_sum) + qp.lut_bias_m2);
    }

    void prefetchNode(uint32_t id) const noexcept {
        if (hasNode(id)) {
            const size_t slot = static_cast<size_t>(node_to_slot[id]);
            __builtin_prefetch(codes.data() + slot * code_bytes, 0, 1);
        }
    }
};

struct RaBitQFSStore {
    FsConfig cfg{};
    bool has_fs = false;
    bool use_int8_proj = true;
    float max_abs_meta = 0.0f;
    BlockOrthogonalTransform orth;
    FusedProjFS proj;
    std::vector<float, AlignedAlloc<float, 64>> centroid;
    FastScanColocArena arena;
    UpperFsCodes upper_fs_codes;

    bool ready() const noexcept { return has_fs && !arena.empty(); }
    size_t memoryBytes() const noexcept {
        return arena.memoryBytes() + upper_fs_codes.codes.size() +
               upper_fs_codes.node_to_slot.size() * sizeof(uint32_t) +
               (upper_fs_codes.f_add.size() + upper_fs_codes.f_res.size()) * sizeof(float) +
               proj.proj_f32.size() * sizeof(float) + proj.proj_i8_tile.size();
    }

    void projectQuery(const float* q_in, int qdim, float* out_rot, float& out_full_norm_sq) const noexcept {
        if (cfg.use_pca) {
            if (use_int8_proj) {
                proj.project_i8(q_in, qdim, out_rot, out_full_norm_sq);
            } else {
                proj.project_f32(q_in, qdim, out_rot, out_full_norm_sq);
            }
        } else {
            orth.apply(q_in, qdim, out_rot);
            out_full_norm_sq = -1.0f; // compute exact norm inside prepare_query_fs
        }
    }

    // Builds RaBitQFSStore from arbitrary float row reader & graph neighbor accessor.
    // GetRowFn: void(uint32_t id, float* dst)
    // GetDegFn: size_t(uint32_t id)
    // GetNbrsFn: void(uint32_t id, const uint32_t*& data, size_t& len)
    // IsUpperFn: bool(uint32_t id)
    template <class GetRowFn, class GetDegFn, class GetNbrsFn, class IsUpperFn>
    void build(size_t N, int D, GetRowFn&& get_row, GetDegFn&& get_deg, GetNbrsFn&& get_nbrs, IsUpperFn&& is_upper,
               size_t ram_cap_bytes = 0, int bits_override = 0, int d_fs_override = 0, bool use_i8_proj = true,
               uint64_t seed = 0x5241424954514653ULL) {
        has_fs = false;
        use_int8_proj = use_i8_proj;
        max_abs_meta = 0.0f;
        arena = {};
        upper_fs_codes = {};
        centroid.clear();
        if (N == 0 || D <= 0) return;

        std::vector<size_t> degs(N, 0u);
        size_t est_blocks = 0;
        for (size_t i = 0; i < N; ++i) {
            degs[i] = get_deg(static_cast<uint32_t>(i));
            est_blocks += (degs[i] + 31u) / 32u;
        }
        cfg = select_fs_config(D, est_blocks, ram_cap_bytes, bits_override, d_fs_override);
        const int d_fs = cfg.d_fs;

        const size_t samp_n = std::min<size_t>(N, 4096u);
        const size_t samp_step = std::max<size_t>(1u, N / samp_n);
        std::vector<float> tmp_raw(static_cast<size_t>(D));
        std::vector<float> tmp_rot(static_cast<size_t>(d_fs));

        if (cfg.use_pca) {
            const size_t pca_samp_n = std::min<size_t>(N, 16384u);
            const size_t pca_step = std::max<size_t>(1u, N / pca_samp_n);
            std::vector<float> train;
            train.reserve(pca_samp_n * static_cast<size_t>(D));
            for (size_t i = 0; i < N && train.size() < pca_samp_n * static_cast<size_t>(D); i += pca_step) {
                get_row(static_cast<uint32_t>(i), tmp_raw.data());
                train.insert(train.end(), tmp_raw.begin(), tmp_raw.end());
            }
            const size_t n_train = train.size() / static_cast<size_t>(D);
            proj.init_pca_orth(train.data(), n_train, D, d_fs, seed);
            centroid.assign(static_cast<size_t>(d_fs), 0.0f);
        } else {
            orth.init(D, seed);
            centroid.assign(static_cast<size_t>(d_fs), 0.0f);
            std::vector<double> md(static_cast<size_t>(d_fs), 0.0);
            size_t cnt = 0;
            for (size_t i = 0; i < N && cnt < samp_n; i += samp_step) {
                get_row(static_cast<uint32_t>(i), tmp_raw.data());
                orth.apply(tmp_raw.data(), D, tmp_rot.data());
                for (int d = 0; d < d_fs; ++d) md[static_cast<size_t>(d)] += static_cast<double>(tmp_rot[d]);
                ++cnt;
            }
            if (cnt > 0) {
                const double inv_c = 1.0 / static_cast<double>(cnt);
                for (int d = 0; d < d_fs; ++d) centroid[static_cast<size_t>(d)] = static_cast<float>(md[d] * inv_c);
            }
        }

        const size_t ncb = cfg.node_code_bytes;
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> node_codes(N * ncb, uint8_t{0});
        std::vector<float> node_f_add(N, 0.0f);
        std::vector<float> node_f_res(N, 0.0f);
        bool need_fp32 = false;
        float max_meta = 0.0f;

        for (size_t i = 0; i < N; ++i) {
            get_row(static_cast<uint32_t>(i), tmp_raw.data());
            float res_norm_sq = 0.0f;
            if (cfg.use_pca) {
                float full_nsq = 0.0f;
                proj.project_f32(tmp_raw.data(), D, tmp_rot.data(), full_nsq);
                double par_nsq = 0.0;
                for (int d = 0; d < d_fs; ++d) par_nsq += static_cast<double>(tmp_rot[d]) * tmp_rot[d];
                res_norm_sq = static_cast<float>(std::max(0.0, static_cast<double>(full_nsq) - par_nsq));
            } else {
                orth.apply(tmp_raw.data(), D, tmp_rot.data());
            }
            float fa = 0.0f, fr = 0.0f;
            encode_fs_vector(tmp_rot.data(), centroid.data(), d_fs, cfg.bits, res_norm_sq, node_codes.data() + i * ncb,
                             fa, fr);
            node_f_add[i] = fa;
            node_f_res[i] = fr;
            if (!std::isfinite(fa) || !std::isfinite(fr)) {
                need_fp32 = true;
            } else {
                const float am = std::max(std::fabs(fa), std::fabs(fr));
                if (am > max_meta) max_meta = am;
                if (am >= kFsFp16OverflowThresh) need_fp32 = true;
            }
        }
        max_abs_meta = max_meta;

        arena.initLayout(cfg, need_fp32, degs);
        for (size_t i = 0; i < N; ++i) {
            const uint32_t* nb = nullptr;
            size_t nb_n = 0;
            get_nbrs(static_cast<uint32_t>(i), nb, nb_n);
            const size_t b0 = arena.blk_offsets[i];
            const size_t b1 = arena.blk_offsets[i + 1u];
            for (size_t b = b0; b < b1; ++b) {
                const size_t off = (b - b0) * 32u;
                const int cnt = static_cast<int>(std::min<size_t>(32u, nb_n - off));
                arena.packBlock32(b, nb + off, cnt, node_codes.data(), ncb, node_f_add.data(), node_f_res.data(), N);
            }
        }

        // Build compact L2-resident upper_fs_codes_ table.
        upper_fs_codes.d_fs = d_fs;
        upper_fs_codes.bits = cfg.bits;
        upper_fs_codes.n_groups = cfg.n_groups;
        upper_fs_codes.code_bytes = ncb;
        upper_fs_codes.node_to_slot.assign(N, UINT32_MAX);
        uint32_t n_up = 0;
        for (size_t i = 0; i < N; ++i) {
            if (is_upper(static_cast<uint32_t>(i))) upper_fs_codes.node_to_slot[i] = n_up++;
        }
        if (n_up > 0) {
            upper_fs_codes.f_add.resize(n_up);
            upper_fs_codes.f_res.resize(n_up);
            upper_fs_codes.codes.resize(static_cast<size_t>(n_up) * ncb);
            for (size_t i = 0; i < N; ++i) {
                const uint32_t slot = upper_fs_codes.node_to_slot[i];
                if (slot == UINT32_MAX) continue;
                upper_fs_codes.f_add[slot] = node_f_add[i];
                upper_fs_codes.f_res[slot] = node_f_res[i];
                std::memcpy(upper_fs_codes.codes.data() + static_cast<size_t>(slot) * ncb, node_codes.data() + i * ncb,
                            ncb);
            }
        }
        has_fs = true;
    }
};

// ============================================================================
// RaBitQFS Search Helpers:
// - Reuses caller's BeamPool (ctx.lp) and visited structures (vis_ht / vis).
// - Pre-visited filtering: fastscan_32_fs returns (surv_mask, est32); visited
//   lookup runs ONLY for surviving lanes where est32[l] < worst.
// - Supports medoid_router hook, upper_fs_codes hook, pf2hop prefetching,
//   no_improve_cnt patience, G=4 batch interleaving, and FP16 early-exit rerank.
// ============================================================================

struct FsSearchStats {
    uint64_t visits = 0;
    uint64_t blocks_scored = 0;
    uint64_t surv_candidates = 0;
    uint64_t pool_size = 0;
    uint64_t rerank_early_exits = 0;
};

struct FsSearchOptions {
    int k = 10;
    int ef = 64;
    int rerank_n = 0; // <0 skips rerank; 0 defaults to ef; >0 explicit
    int max_visits = 0;
    float term_eps = -1.0f;   // >= 0 enables early stop
    int no_improve_limit = 0; // >0 enables patience stop after N expansions without d_k improvement
    bool pf2hop = true;
    bool is_angular = false;
    bool is_inner_product = false;
};

template <class MarkVisFn, class SeedFn, class RerankFn>
inline void search_rabitq_fs_single(const RaBitQFSStore& fs, const float* q_norm, int qdim, const FsSearchOptions& opt,
                                    BeamPool& lp, MarkVisFn&& mark_vis, SeedFn&& seed_candidates,
                                    RerankFn&& rerank_topk, FsSearchStats& stats) {
    stats = {};
    if (!fs.ready() || opt.k <= 0) return;

    const int ef = std::max(opt.k, opt.ef > 0 ? opt.ef : opt.k * 2);
    const bool skip_rerank = (opt.rerank_n < 0);
    const int rerank_n = skip_rerank ? opt.k : std::max(opt.k, opt.rerank_n > 0 ? opt.rerank_n : ef);
    const int cap = std::max(ef, rerank_n);
    lp.reset(ef, cap);

    static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_qrot;
    static thread_local QueryPrepFS tl_qp;
    if (static_cast<int>(tl_qrot.size()) < fs.cfg.d_fs) tl_qrot.resize(static_cast<size_t>(fs.cfg.d_fs));
    float full_nsq = -1.0f;
    fs.projectQuery(q_norm, qdim, tl_qrot.data(), full_nsq);
    prepare_query_fs(tl_qrot.data(), fs.centroid.data(), fs.cfg.d_fs, fs.cfg.bits, tl_qp, full_nsq);

    // Caller seeds via medoid_router / upper_fs_codes / entry_points.
    seed_candidates(tl_qp, lp);

    const bool has_term_eps = (opt.term_eps >= 0.0f);
    const float term_coeff = 1.0f + opt.term_eps;
    const int no_improve_lim =
        (opt.no_improve_limit > 0) ? opt.no_improve_limit : (has_term_eps ? std::max(ef / 2, 16) : 0);
    float best_dk = (lp.size_ >= opt.k) ? lp.dists_[opt.k - 1] : std::numeric_limits<float>::infinity();
    int no_improve_cnt = 0;

    const auto& arena = fs.arena;
    const size_t N = arena.N;
    const int k_mp = (ef >= 64) ? 4 : ((ef >= 32) ? 2 : 1);
    alignas(64) float est32[32];
    uint32_t x_mp[4];
    size_t b0_mp[4];
    size_t b1_mp[4];

    while (lp.has_next()) {
        int n_mp = 0;
        int popped_visits = 0;
        bool stop = false;
        while (n_mp < k_mp && lp.has_next()) {
            const float next_d = lp.dists_[lp.cur_];
            if (has_term_eps && lp.size_ >= opt.k &&
                pool_eps_stop(next_d, term_coeff, lp.dists_[opt.k - 1], opt.is_inner_product)) {
                if (n_mp == 0) stop = true;
                break;
            }
            if (opt.max_visits > 0 && stats.visits >= static_cast<uint64_t>(opt.max_visits)) {
                if (n_mp == 0) stop = true;
                break;
            }
            const uint32_t x = lp.pop();
            ++stats.visits;
            ++popped_visits;
            if (x >= N) continue;
            const size_t b0 = arena.blk_offsets[x];
            const size_t b1 = arena.blk_offsets[x + 1u];
            if (b0 >= b1) continue;
            x_mp[n_mp] = x;
            b0_mp[n_mp] = b0;
            b1_mp[n_mp] = b1;
            ++n_mp;
            arena.prefetchBlock(b0, 8);
        }
        if (n_mp == 0) {
            if (stop) break;
            continue;
        }
        // pf2hop: prefetch the next unpopped frontier node's first FastScan block while scoring the batch.
        if (opt.pf2hop && !stop && lp.has_next()) {
            const uint32_t nx = BeamPool::rawid(lp.ids_[lp.cur_]);
            if (nx < N) {
                const size_t nb0 = arena.blk_offsets[nx];
                if (nb0 < arena.blk_offsets[nx + 1u]) arena.prefetchBlock(nb0, 8);
            }
        }
        for (int mp = 0; mp < n_mp; ++mp) {
            (void)x_mp[mp];
            const size_t b0 = b0_mp[mp];
            const size_t b1 = b1_mp[mp];
            for (size_t b = b0; b < b1; ++b) {
                if (opt.pf2hop && b + 1u < b1) arena.prefetchBlock(b + 1u, 8);
                float worst = (lp.size_ == lp.capacity_ && lp.size_ > 0) ? lp.dists_[lp.size_ - 1]
                                                                         : std::numeric_limits<float>::infinity();
                // Pre-visited term_eps cutoff: match SQ4U rerank-pool guard so term_eps never starves rerank.
                const int req_n = std::max(opt.k, rerank_n);
                if (has_term_eps && lp.size_ >= req_n) {
                    const float dk = lp.dists_[opt.k - 1];
                    if (dk > 0.0f && lp.dists_[req_n - 1] <= term_coeff * dk) {
                        worst = std::min(worst, term_coeff * dk);
                    }
                }
                uint32_t surv = arena.scoreBlock32(b, tl_qp, worst, est32);
                ++stats.blocks_scored;
                if (!surv) continue;
                const uint32_t* nids = arena.nbrIds(b);
                while (surv) {
                    const int l = std::countr_zero(surv);
                    surv &= surv - 1u;
                    const uint32_t u = nids[l];
                    if (u >= N || mark_vis(u)) continue;
                    ++stats.surv_candidates;
                    lp.insert(u, est32[l]);
                }
            }
        }

        if (stop) break;
        if (no_improve_lim > 0 && lp.size_ >= opt.k) {
            const float cur_dk = lp.dists_[opt.k - 1];
            if (cur_dk < best_dk) {
                best_dk = cur_dk;
                no_improve_cnt = 0;
            } else {
                no_improve_cnt += popped_visits;
                if (no_improve_cnt >= no_improve_lim) break;
            }
        }
    }

    stats.pool_size = static_cast<uint64_t>(lp.size_);
    rerank_topk(lp, rerank_n, skip_rerank, stats);
}

// G=4 query-interleaved FastScan batch search helper.
// Steps 4 queries in lockstep across hops so block prefetches overlap with scoring.
template <class MarkVisQFn, class SeedQFn, class RerankQFn>
inline void search_rabitq_fs_batch4(const RaBitQFSStore& fs, const float* q4[4], int qdim, const FsSearchOptions& opt,
                                    BeamPool* lp4[4], MarkVisQFn&& mark_vis_q, SeedQFn&& seed_q, RerankQFn&& rerank_q,
                                    FsSearchStats stats4[4]) {
    constexpr int G = 4;
    if (!fs.ready() || opt.k <= 0) return;

    const int ef = std::max(opt.k, opt.ef > 0 ? opt.ef : opt.k * 2);
    const bool skip_rerank = (opt.rerank_n < 0);
    const int rerank_n = skip_rerank ? opt.k : std::max(opt.k, opt.rerank_n > 0 ? opt.rerank_n : ef);
    const int cap = std::max(ef, rerank_n);
    const bool has_term_eps = (opt.term_eps >= 0.0f);
    const float term_coeff = 1.0f + opt.term_eps;
    const int no_improve_lim =
        (opt.no_improve_limit > 0) ? opt.no_improve_limit : (has_term_eps ? std::max(ef / 2, 16) : 0);

    static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_qrot[G];
    static thread_local QueryPrepFS tl_qp[G];

    bool active[G];
    float best_dk[G];
    int no_improve_cnt[G];
    size_t cur_b[G];
    size_t end_b[G];

    const auto& arena = fs.arena;
    const size_t N = arena.N;

    int n_active = 0;
    for (int g = 0; g < G; ++g) {
        stats4[g] = {};
        if (!q4[g] || !lp4[g]) {
            active[g] = false;
            best_dk[g] = std::numeric_limits<float>::infinity();
            no_improve_cnt[g] = 0;
            cur_b[g] = end_b[g] = 0;
            continue;
        }
        lp4[g]->reset(ef, cap);
        if (static_cast<int>(tl_qrot[g].size()) < fs.cfg.d_fs) tl_qrot[g].resize(static_cast<size_t>(fs.cfg.d_fs));
        float full_nsq = -1.0f;
        fs.projectQuery(q4[g], qdim, tl_qrot[g].data(), full_nsq);
        prepare_query_fs(tl_qrot[g].data(), fs.centroid.data(), fs.cfg.d_fs, fs.cfg.bits, tl_qp[g], full_nsq);
        seed_q(g, tl_qp[g], *lp4[g]);
        active[g] = true;
        ++n_active;
        best_dk[g] = (lp4[g]->size_ >= opt.k) ? lp4[g]->dists_[opt.k - 1] : std::numeric_limits<float>::infinity();
        no_improve_cnt[g] = 0;
        cur_b[g] = end_b[g] = 0;
    }

    alignas(64) float est32[32];
    while (n_active > 0) {
        // Phase 1: advance exhausted queries to next frontier node & prefetch its first block.
        for (int g = 0; g < G; ++g) {
            if (!active[g] || cur_b[g] < end_b[g]) continue;
            BeamPool& lp = *lp4[g];
            if (!lp.has_next() ||
                (has_term_eps && lp.size_ >= opt.k &&
                 pool_eps_stop(lp.dists_[lp.cur_], term_coeff, lp.dists_[opt.k - 1], opt.is_inner_product)) ||
                (opt.max_visits > 0 && stats4[g].visits >= static_cast<uint64_t>(opt.max_visits))) {
                active[g] = false;
                --n_active;
                continue;
            }
            const uint32_t x = lp.pop();
            ++stats4[g].visits;
            if (x < N) {
                cur_b[g] = arena.blk_offsets[x];
                end_b[g] = arena.blk_offsets[x + 1u];
                if (cur_b[g] < end_b[g]) arena.prefetchBlock(cur_b[g], 8);
            } else {
                cur_b[g] = end_b[g] = 0;
            }
        }
        // Phase 2: score one block per active query in interleaved order.
        for (int g = 0; g < G; ++g) {
            if (!active[g] || cur_b[g] >= end_b[g]) continue;
            const size_t b = cur_b[g]++;
            if (opt.pf2hop && cur_b[g] < end_b[g]) arena.prefetchBlock(cur_b[g], 8);
            BeamPool& lp = *lp4[g];
            float worst = (lp.size_ == lp.capacity_ && lp.size_ > 0) ? lp.dists_[lp.size_ - 1]
                                                                     : std::numeric_limits<float>::infinity();
            const int req_n = std::max(opt.k, rerank_n);
            if (has_term_eps && lp.size_ >= req_n) {
                const float dk = lp.dists_[opt.k - 1];
                if (dk > 0.0f && lp.dists_[req_n - 1] <= term_coeff * dk) {
                    worst = std::min(worst, term_coeff * dk);
                }
            }
            uint32_t surv = arena.scoreBlock32(b, tl_qp[g], worst, est32);
            ++stats4[g].blocks_scored;
            if (surv) {
                const uint32_t* nids = arena.nbrIds(b);
                while (surv) {
                    const int l = std::countr_zero(surv);
                    surv &= surv - 1u;
                    const uint32_t u = nids[l];
                    if (u >= N || mark_vis_q(g, u)) continue;
                    ++stats4[g].surv_candidates;
                    lp.insert(u, est32[l]);
                }
            }
            if (cur_b[g] == end_b[g] && no_improve_lim > 0 && lp.size_ >= opt.k) {
                const float cur_dk = lp.dists_[opt.k - 1];
                if (cur_dk < best_dk[g]) {
                    best_dk[g] = cur_dk;
                    no_improve_cnt[g] = 0;
                } else if (++no_improve_cnt[g] >= no_improve_lim) {
                    active[g] = false;
                    --n_active;
                }
            }
        }
    }

    for (int g = 0; g < G; ++g) {
        if (!q4[g] || !lp4[g]) continue;
        stats4[g].pool_size = static_cast<uint64_t>(lp4[g]->size_);
        rerank_q(g, *lp4[g], rerank_n, skip_rerank, stats4[g]);
    }
}

// FP16 early-exit rerank helper using 8x eval_fp16_metric_8x for initial batching
// and l2_sq_f32_fp16_early_exit for remaining candidates (L2 exact threshold, Angular
// +0.008f margin matching IndexRerank.cpp, IP excluded from early exit).
// Uses stack buffers for n_rr <= 1024 and k <= 256 (zero heap alloc on common path).
// Returns top-k (internal_id, dist) sorted ascending (squared chord distance for Angular).
inline void rerank_fs_fp16_early_exit(const float* q_work, const uint16_t* raw_flat, size_t D, bool is_angular,
                                      bool is_inner_product, const BeamPool& lp, int k, int rerank_n,
                                      std::vector<SearchResult>& out, uint64_t& early_exits) {
    out.clear();
    const int n_rr = std::min(rerank_n, lp.size_);
    if (n_rr <= 0 || k <= 0) return;

    const int D_i = static_cast<int>(D);
    const int k_cap = std::min(k, n_rr);
    auto max_cmp = [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; };

    uint32_t stack_ids[1024];
    float stack_ests[1024];
    std::vector<uint32_t> heap_ids;
    std::vector<float> heap_ests;
    uint32_t* ids = stack_ids;
    float* ests = stack_ests;
    if (n_rr > 1024) {
        heap_ids.resize(static_cast<size_t>(n_rr));
        heap_ests.resize(static_cast<size_t>(n_rr));
        ids = heap_ids.data();
        ests = heap_ests.data();
    }
    for (int r = 0; r < n_rr; ++r) {
        ids[r] = BeamPool::rawid(lp.ids_[r]);
        ests[r] = lp.dists_[r];
    }

    SearchResult stack_heap[256];
    std::vector<SearchResult> dyn_heap;
    SearchResult* heap_ptr = stack_heap;
    if (k_cap > 256) {
        dyn_heap.resize(static_cast<size_t>(k_cap));
        heap_ptr = dyn_heap.data();
    }
    int heap_n = 0;
    float kth = std::numeric_limits<float>::infinity();

    auto push_topk = [&](uint32_t rid, float d, float est) __attribute__((always_inline)) {
        if (heap_n < k) {
            heap_ptr[heap_n++] = SearchResult{rid, d, est};
            if (heap_n == k) {
                std::make_heap(heap_ptr, heap_ptr + k, max_cmp);
                kth = heap_ptr[0].distance;
            }
        } else if (d < kth) {
            std::pop_heap(heap_ptr, heap_ptr + k, max_cmp);
            heap_ptr[k - 1] = SearchResult{rid, d, est};
            std::push_heap(heap_ptr, heap_ptr + k, max_cmp);
            kth = heap_ptr[0].distance;
        }
    };

    const size_t row_bytes = D * sizeof(uint16_t);
    auto pf_row = [&](uint32_t pid) __attribute__((always_inline)) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(raw_flat + static_cast<size_t>(pid) * D);
        const uintptr_t mis = reinterpret_cast<uintptr_t>(p) & 63u;
        const int ncl = std::min(16, static_cast<int>((mis + row_bytes + 63u) / 64u));
        const uint8_t* base = p - mis;
        const int n_l1 = std::min(8, ncl);
        for (int cl = 0; cl < n_l1; ++cl) af_pf_t0(base + static_cast<size_t>(cl) * 64u);
        for (int cl = n_l1; cl < ncl; ++cl) af_pf_t1(base + static_cast<size_t>(cl) * 64u);
    };

    // l2_sq_f32_fp16_early_exit only checks at i + 256 < D, so D <= 256 runs faster via 8x batching.
    const bool use_ee = (!is_inner_product && D > 256);
    const int k_init = use_ee ? std::min(n_rr, (k + 7) & ~7) : n_rr;

    const int init_pf = std::min(n_rr, 16);
    for (int p = 0; p < init_pf; ++p) pf_row(ids[p]);

    int r = 0;
    for (; r + 8 <= k_init; r += 8) {
        for (int p = r + 16; p < r + 24 && p < n_rr; ++p) pf_row(ids[p]);
        float d8[8];
        eval_fp16_metric_8x(
            q_work, raw_flat + static_cast<size_t>(ids[r]) * D, raw_flat + static_cast<size_t>(ids[r + 1]) * D,
            raw_flat + static_cast<size_t>(ids[r + 2]) * D, raw_flat + static_cast<size_t>(ids[r + 3]) * D,
            raw_flat + static_cast<size_t>(ids[r + 4]) * D, raw_flat + static_cast<size_t>(ids[r + 5]) * D,
            raw_flat + static_cast<size_t>(ids[r + 6]) * D, raw_flat + static_cast<size_t>(ids[r + 7]) * D, D_i,
            is_angular, is_inner_product, d8);
        for (int b = 0; b < 8; ++b) push_topk(ids[r + b], d8[b], ests[r + b]);
    }
    for (; r + 4 <= k_init; r += 4) {
        float d4[4];
        eval_fp16_metric_4x(q_work, raw_flat + static_cast<size_t>(ids[r]) * D,
                            raw_flat + static_cast<size_t>(ids[r + 1]) * D,
                            raw_flat + static_cast<size_t>(ids[r + 2]) * D,
                            raw_flat + static_cast<size_t>(ids[r + 3]) * D, D_i, is_angular, is_inner_product, d4);
        for (int b = 0; b < 4; ++b) push_topk(ids[r + b], d4[b], ests[r + b]);
    }
    for (; r < k_init; ++r) {
        const uint16_t* row = raw_flat + static_cast<size_t>(ids[r]) * D;
        const float d = eval_fp16_metric(q_work, row, D_i, is_angular, is_inner_product);
        push_topk(ids[r], d, ests[r]);
    }

    if (use_ee && heap_n >= k && r < n_rr) {
        for (int pf = 0; pf < 6 && r + pf < n_rr; ++pf) pf_row(ids[r + pf]);
        for (; r < n_rr; ++r) {
            if (r + 6 < n_rr) pf_row(ids[r + 6]);
            const uint32_t rid = ids[r];
            const uint16_t* row = raw_flat + static_cast<size_t>(rid) * D;
            // Angular uses +0.008f safety margin matching IndexRerank.cpp:199 to absorb FP16 norm rounding.
            const float ee_thr = is_angular ? (kth + 0.008f) : kth;
            const float d_ee = l2_sq_f32_fp16_early_exit(q_work, row, D_i, ee_thr);
            if (d_ee == std::numeric_limits<float>::max()) {
                ++early_exits;
                continue;
            }
            const float d = is_angular ? eval_fp16_metric(q_work, row, D_i, true, false) : d_ee;
            push_topk(rid, d, ests[r]);
        }
    }

    std::sort(heap_ptr, heap_ptr + heap_n, max_cmp);
    out.assign(heap_ptr, heap_ptr + heap_n);
}

} // namespace ArcFlare::rabitq
