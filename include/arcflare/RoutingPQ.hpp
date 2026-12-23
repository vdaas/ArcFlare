// include/arcflare/RoutingPQ.hpp
// K=16 4-bit global product quantizer with AVX2 vpshufb batch routing.
//
// Why K=16: 4-bit codes fit 16 centroids → the entire per-subspace LUT fits in one 16-byte half
// of a 256-bit vpshufb register. A single _mm256_shuffle_epi8 looks up 32 codes simultaneously —
// 16× faster per subspace than a K=256 PQ table walk.
//
// Why global (not cluster-local): the codebook is trained on the full SRHT-rotated dataset once,
// so the per-query LUT is constant across cluster switches during beam search. No rebuild needed.
//
// Distance model — two LUT modes:
//   IP mode:   LUT[s][c] = <q_rot_sub_s, centroid_{s,c}>.
//              L2² = ||q_rot||² + ||x||² - 2·sum_s LUT[s][code_s].
//              Caller must supply per-neighbor ||x||² and the per-query ||q_rot||².
//   dist mode: LUT[s][c] = ||q_rot_sub_s - centroid_{s,c}||².
//              Approximated L2² = sum_s LUT[s][code_s].
//              Eliminates per-neighbor ||x||² reads — fewer L3 cache misses during beam search.
//
// Packed neighbor-code layout: codes for a ROUTING_PQ_BLOCK=16 neighbor block are stored
// transposed and nibble-packed so that vpshufb can process all neighbors of one subspace
// in a single instruction.

#pragma once
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include <algorithm>
#include "AlignedAlloc.hpp"

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ArcFlare {

// 16 neighbors packed per SIMD block — matches the 16-lane uint16 accumulator width in the AVX2 kernel.
static constexpr int ROUTING_PQ_BLOCK = 16;
// 16 centroids per subspace — 4-bit codes, enabling a single _mm256_shuffle_epi8 per subspace.
static constexpr int ROUTING_PQ_K = 16;

// Encode one SRHT-rotated sub-vector to its nearest 4-bit centroid code.
// cb_sub layout: code × D_sub (16 centroids of one subspace, row-major, K=16).
// Accumulates ||chosen_centroid||² into recon_norm_sq, which the caller uses to compute
// Fast-path encode using pre-transposed codebook [D_sub][16] and precomputed centroid norm^2 [16].
inline uint8_t gpq4_encode_sub_T(const float* __restrict__ sv, const float* __restrict__ cb_sub_T /* [D_sub][16] */,
                                 const float* __restrict__ cb_normsq_sub /* [16] */, int D_sub, float& recon_norm_sq) {
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (int d = 0; d < D_sub; ++d) {
        const __m512 df =
            _mm512_sub_ps(_mm512_set1_ps(sv[d]), _mm512_loadu_ps(cb_sub_T + static_cast<size_t>(d) * ROUTING_PQ_K));
        acc = _mm512_fmadd_ps(df, df, acc);
    }
    const float best = _mm512_reduce_min_ps(acc);
    const __mmask16 km = _mm512_cmp_ps_mask(acc, _mm512_set1_ps(best), _CMP_EQ_OQ);
    const uint8_t bc = static_cast<uint8_t>(std::countr_zero(static_cast<unsigned>(km)));
    recon_norm_sq = cb_normsq_sub[bc];
    return bc;
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int d = 0; d < D_sub; ++d) {
        const __m256 vs = _mm256_set1_ps(sv[d]);
        const float* cp = cb_sub_T + static_cast<size_t>(d) * ROUTING_PQ_K;
        const __m256 df0 = _mm256_sub_ps(vs, _mm256_loadu_ps(cp));
        const __m256 df1 = _mm256_sub_ps(vs, _mm256_loadu_ps(cp + 8));
        a0 = _mm256_fmadd_ps(df0, df0, a0);
        a1 = _mm256_fmadd_ps(df1, df1, a1);
    }
    const __m256 vmin = _mm256_min_ps(a0, a1);
    const __m128 m_lo = _mm256_castps256_ps128(vmin);
    const __m128 m_hi = _mm256_extractf128_ps(vmin, 1);
    __m128 m4 = _mm_min_ps(m_lo, m_hi);
    m4 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_min_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float best = _mm_cvtss_f32(m4);
    const __m256 vbest = _mm256_set1_ps(best);
    const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(a0, vbest, _CMP_EQ_OQ)));
    const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(a1, vbest, _CMP_EQ_OQ)));
    const uint8_t bc = static_cast<uint8_t>(std::countr_zero(m0 | (m1 << 8)));
    recon_norm_sq = cb_normsq_sub[bc];
    return bc;
#else
    float best = std::numeric_limits<float>::max();
    uint8_t bc = 0;
    for (int c = 0; c < ROUTING_PQ_K; ++c) {
        float dsum = 0.f;
        for (int d = 0; d < D_sub; ++d) {
            const float df = sv[d] - cb_sub_T[static_cast<size_t>(d) * ROUTING_PQ_K + c];
            dsum += df * df;
        }
        if (dsum < best) {
            best = dsum;
            bc = static_cast<uint8_t>(c);
        }
    }
    recon_norm_sq = cb_normsq_sub[bc];
    return bc;
#endif
}

// per-neighbor ||x_pq||² = sum_s ||centroid_{s,code_s}||² for the IP-mode distance formula.
inline uint8_t gpq4_encode_sub(const float* sv, const float* cb_sub /* [16][D_sub] */, int D_sub,
                               float& recon_norm_sq) {
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
    static thread_local std::vector<float> cb_T_tl;
    const size_t ksz = static_cast<size_t>(D_sub) * ROUTING_PQ_K;
    if (cb_T_tl.size() < ksz) cb_T_tl.resize(ksz);
    float* cb_T = cb_T_tl.data();
    for (int c = 0; c < ROUTING_PQ_K; ++c)
        for (int d = 0; d < D_sub; ++d) cb_T[d * ROUTING_PQ_K + c] = cb_sub[static_cast<size_t>(c) * D_sub + d];
    float dummy_nsq = 0.f;
    float normsq_tmp[ROUTING_PQ_K] = {};
    const uint8_t bc = gpq4_encode_sub_T(sv, cb_T, normsq_tmp, D_sub, dummy_nsq);
    const float* bcptr = cb_sub + static_cast<size_t>(bc) * D_sub;
    float rnsq = 0.f;
    for (int d = 0; d < D_sub; ++d) rnsq += bcptr[d] * bcptr[d];
    recon_norm_sq += rnsq;
    return bc;
#else
    float best = std::numeric_limits<float>::max();
    uint8_t bc = 0;
    for (int code = 0; code < ROUTING_PQ_K; ++code) {
        const float* c = cb_sub + (size_t)code * D_sub;
        float d = 0.f;
        for (int dd = 0; dd < D_sub; ++dd) {
            float df = sv[dd] - c[dd];
            d += df * df;
        }
        if (d < best) {
            best = d;
            bc = (uint8_t)code;
        }
    }
    const float* bcptr = cb_sub + (size_t)bc * D_sub;
    for (int dd = 0; dd < D_sub; ++dd) recon_norm_sq += bcptr[dd] * bcptr[dd];
    return bc;
#endif
}

// Per-query uint8 LUT for the vpshufb batch kernel.
// Stores quantized inner-product (or distance) values for all M*16 (subspace, centroid) pairs,
// interleaved in pairs of subspaces to match the block layout expected by gpq4_batch_ip_avx2.
// `scale` and `total_offset` reconstruct float scores from the uint8 accumulation.
struct RoutingPQLUT {
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> planes; // [((M+1)/2) * 32], two subspaces packed per 32-byte plane
    float scale = 1.f;                                      // global range / 255 — dequantization multiplier
    float total_offset = 0.f;                               // sum of per-subspace min offsets — dequantization addend
    int M = 0;                                              // number of PQ subspaces
    int q_max = 255; // LUT entry max bound used by gpq4_build_lut_q (255=full 8-bit)

    void resize(int m) {
        M = m;
        planes.assign((size_t)((m + 1) / 2) * 32, 0);
    }
};

// Build the per-subspace float inner-product table: ip[s*16 + c] = <q_rot_sub_s, centroid_{s,c}>.
// cb_T layout: [M][D_sub][K] (transposed — dimension is the outer stride, code is the inner stride).
// The transposed layout lets AVX2 FMA accumulate all K=16 IP values in one pass over dimensions.
inline void gpq4_ip_table(const float* q_rot, int M, const float* cb_T /* [M][D_sub][K] */, int D_sub,
                          float* ip /* [M*16] */) {
    for (int s = 0; s < M; ++s) {
        const float* q = q_rot + (size_t)s * D_sub;
        const float* cb = cb_T + (size_t)s * D_sub * ROUTING_PQ_K;
        float* out = ip + (size_t)s * ROUTING_PQ_K;
#if defined(__AVX512F__)
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        int d = 0;
        for (; d + 1 < D_sub; d += 2) {
            a0 = _mm512_fmadd_ps(_mm512_set1_ps(q[d]), _mm512_loadu_ps(cb + static_cast<size_t>(d) * ROUTING_PQ_K), a0);
            a1 = _mm512_fmadd_ps(_mm512_set1_ps(q[d + 1]),
                                 _mm512_loadu_ps(cb + static_cast<size_t>(d + 1) * ROUTING_PQ_K), a1);
        }
        if (d < D_sub)
            a0 = _mm512_fmadd_ps(_mm512_set1_ps(q[d]), _mm512_loadu_ps(cb + static_cast<size_t>(d) * ROUTING_PQ_K), a0);
        _mm512_storeu_ps(out, _mm512_add_ps(a0, a1));
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        int d = 0;
        for (; d + 1 < D_sub; d += 2) {
            const __m256 qd0 = _mm256_set1_ps(q[d]);
            const __m256 qd1 = _mm256_set1_ps(q[d + 1]);
            const float* c0 = cb + static_cast<size_t>(d) * ROUTING_PQ_K;
            const float* c1 = c0 + ROUTING_PQ_K;
            a0 = _mm256_fmadd_ps(qd0, _mm256_loadu_ps(c0), a0);
            a1 = _mm256_fmadd_ps(qd0, _mm256_loadu_ps(c0 + 8), a1);
            b0 = _mm256_fmadd_ps(qd1, _mm256_loadu_ps(c1), b0);
            b1 = _mm256_fmadd_ps(qd1, _mm256_loadu_ps(c1 + 8), b1);
        }
        if (d < D_sub) {
            const __m256 qd = _mm256_set1_ps(q[d]);
            const float* c = cb + static_cast<size_t>(d) * ROUTING_PQ_K;
            a0 = _mm256_fmadd_ps(qd, _mm256_loadu_ps(c), a0);
            a1 = _mm256_fmadd_ps(qd, _mm256_loadu_ps(c + 8), a1);
        }
        _mm256_storeu_ps(out, _mm256_add_ps(a0, b0));
        _mm256_storeu_ps(out + 8, _mm256_add_ps(a1, b1));
#else
        for (int c = 0; c < ROUTING_PQ_K; ++c) {
            float dot = 0.f;
            for (int d = 0; d < D_sub; ++d) dot += q[d] * cb[(size_t)d * ROUTING_PQ_K + c];
            out[c] = dot;
        }
#endif
    }
}

// Build the per-subspace squared-distance table: dist[s*16 + c] = ||q_rot_sub_s - centroid_{s,c}||².
// In dist mode the approximate L2² is sum_s dist[s][code_s], with no per-neighbor ||x||² needed.
// This eliminates one memory read per neighbor during beam search, reducing L3 cache pressure.
inline void gpq4_dist_table(const float* q_rot, int M, const float* cb_T /* [M][D_sub][K] */, int D_sub,
                            float* dist /* [M*16] */) {
    int s = 0;
    for (; s + 2 <= M; s += 2) {
        const float* q0 = q_rot + static_cast<size_t>(s) * D_sub;
        const float* q1 = q0 + D_sub;
        const float* cb0 = cb_T + static_cast<size_t>(s) * D_sub * ROUTING_PQ_K;
        const float* cb1 = cb0 + static_cast<size_t>(D_sub) * ROUTING_PQ_K;
        float* out0 = dist + static_cast<size_t>(s) * ROUTING_PQ_K;
        float* out1 = out0 + ROUTING_PQ_K;
#if defined(__AVX512F__)
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        for (int d = 0; d < D_sub; ++d) {
            const __m512 df0 =
                _mm512_sub_ps(_mm512_set1_ps(q0[d]), _mm512_loadu_ps(cb0 + static_cast<size_t>(d) * ROUTING_PQ_K));
            const __m512 df1 =
                _mm512_sub_ps(_mm512_set1_ps(q1[d]), _mm512_loadu_ps(cb1 + static_cast<size_t>(d) * ROUTING_PQ_K));
            a0 = _mm512_fmadd_ps(df0, df0, a0);
            a1 = _mm512_fmadd_ps(df1, df1, a1);
        }
        _mm512_storeu_ps(out0, a0);
        _mm512_storeu_ps(out1, a1);
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        for (int d = 0; d < D_sub; ++d) {
            const __m256 qd0 = _mm256_set1_ps(q0[d]);
            const __m256 qd1 = _mm256_set1_ps(q1[d]);
            const float* c0 = cb0 + static_cast<size_t>(d) * ROUTING_PQ_K;
            const float* c1 = cb1 + static_cast<size_t>(d) * ROUTING_PQ_K;
            const __m256 df00 = _mm256_sub_ps(qd0, _mm256_loadu_ps(c0));
            const __m256 df01 = _mm256_sub_ps(qd0, _mm256_loadu_ps(c0 + 8));
            const __m256 df10 = _mm256_sub_ps(qd1, _mm256_loadu_ps(c1));
            const __m256 df11 = _mm256_sub_ps(qd1, _mm256_loadu_ps(c1 + 8));
            a00 = _mm256_fmadd_ps(df00, df00, a00);
            a01 = _mm256_fmadd_ps(df01, df01, a01);
            a10 = _mm256_fmadd_ps(df10, df10, a10);
            a11 = _mm256_fmadd_ps(df11, df11, a11);
        }
        _mm256_storeu_ps(out0, a00);
        _mm256_storeu_ps(out0 + 8, a01);
        _mm256_storeu_ps(out1, a10);
        _mm256_storeu_ps(out1 + 8, a11);
#else
        for (int c = 0; c < ROUTING_PQ_K; ++c) {
            float dsum0 = 0.f, dsum1 = 0.f;
            for (int d = 0; d < D_sub; ++d) {
                const float df0 = q0[d] - cb0[static_cast<size_t>(d) * ROUTING_PQ_K + c];
                const float df1 = q1[d] - cb1[static_cast<size_t>(d) * ROUTING_PQ_K + c];
                dsum0 += df0 * df0;
                dsum1 += df1 * df1;
            }
            out0[c] = dsum0;
            out1[c] = dsum1;
        }
#endif
    }
    for (; s < M; ++s) {
        const float* q = q_rot + (size_t)s * D_sub;
        const float* cb = cb_T + (size_t)s * D_sub * ROUTING_PQ_K;
        float* out = dist + (size_t)s * ROUTING_PQ_K;
#if defined(__AVX512F__)
        // K=16 fits in one ZMM; all 16 squared-distance values computed in a single 16-wide FMA stream.
        __m512 a = _mm512_setzero_ps();
        for (int d = 0; d < D_sub; ++d) {
            __m512 df = _mm512_sub_ps(_mm512_set1_ps(q[d]), _mm512_loadu_ps(cb + (size_t)d * ROUTING_PQ_K));
            a = _mm512_fmadd_ps(df, df, a);
        }
        _mm512_storeu_ps(out, a);
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        for (int d = 0; d < D_sub; ++d) {
            __m256 qd = _mm256_set1_ps(q[d]);
            const float* c = cb + (size_t)d * ROUTING_PQ_K;
            __m256 df0 = _mm256_sub_ps(qd, _mm256_loadu_ps(c));
            __m256 df1 = _mm256_sub_ps(qd, _mm256_loadu_ps(c + 8));
            a0 = _mm256_fmadd_ps(df0, df0, a0);
            a1 = _mm256_fmadd_ps(df1, df1, a1);
        }
        _mm256_storeu_ps(out, a0);
        _mm256_storeu_ps(out + 8, a1);
#else
        for (int c = 0; c < ROUTING_PQ_K; ++c) {
            float dsum = 0.f;
            for (int d = 0; d < D_sub; ++d) {
                float df = q[d] - cb[(size_t)d * ROUTING_PQ_K + c];
                dsum += df * df;
            }
            out[c] = dsum;
        }
#endif
    }
}

// Quantize the float IP table to uint8 for vpshufb consumption.
// Quantization strategy: find the global max range across all subspaces; scale each subspace
// relative to that range so the uint8 step size is uniform across subspaces, enabling a single
// scale + total_offset pair to dequantize the summed uint8 accumulator back to float.
// Interleaved plane layout: subspace 2s and 2s+1 are packed into one 32-byte plane (low/high 16 bytes).
// gpq4_build_lut: quantize M*K=M*16 inner-products to uint8 LUT for vpshufb scoring.
// AVX-512F: each subspace is 16 floats = 1 ZMM; reduce_min/max in one load; cvttps→cvtusepi32_epi8 for pack.
// AVX2: each subspace is 2×8 floats; 2 YMM loads + horizontal min/max reduction.
// Eliminates 16 scalar comparisons and 16 branch-based clamps per subspace.
inline void gpq4_build_lut_q(const float* ip /* [M*16] */, int M, int max_q, RoutingPQLUT& out) {
    out.resize(M);
    if (max_q < 1) max_q = 1;
    if (max_q > 255) max_q = 255;
    out.q_max = max_q;
    float gmax_range = 0.f;
    float mins_stack[256];
    std::vector<float> mins_heap;
    float* mins_tl = (M <= 256) ? mins_stack : (mins_heap.resize(M), mins_heap.data());
#if defined(__AVX512F__)
    for (int s = 0; s < M; ++s) {
        __m512 vec = _mm512_loadu_ps(ip + s * 16);
        const float mn = _mm512_reduce_min_ps(vec);
        const float mx = _mm512_reduce_max_ps(vec);
        mins_tl[s] = mn;
        gmax_range = std::max(gmax_range, mx - mn);
    }
#elif defined(__AVX2__)
    for (int s = 0; s < M; ++s) {
        __m256 va = _mm256_loadu_ps(ip + s * 16);
        __m256 vb = _mm256_loadu_ps(ip + s * 16 + 8);
        __m256 mn = _mm256_min_ps(va, vb);
        __m256 mx = _mm256_max_ps(va, vb);
        auto hreduce = [](const __m256 v, bool use_min) -> float {
            __m128 lo = _mm256_castps256_ps128(v);
            __m128 hi = _mm256_extractf128_ps(v, 1);
            __m128 r = use_min ? _mm_min_ps(lo, hi) : _mm_max_ps(lo, hi);
            r = use_min ? _mm_min_ps(r, _mm_movehl_ps(r, r)) : _mm_max_ps(r, _mm_movehl_ps(r, r));
            r = use_min ? _mm_min_ss(r, _mm_shuffle_ps(r, r, 1)) : _mm_max_ss(r, _mm_shuffle_ps(r, r, 1));
            return _mm_cvtss_f32(r);
        };
        const float lo = hreduce(mn, true);
        const float hi = hreduce(mx, false);
        mins_tl[s] = lo;
        gmax_range = std::max(gmax_range, hi - lo);
    }
#else
    for (int s = 0; s < M; ++s) {
        float lo = ip[s * 16 + 0], hi = lo;
        for (int c = 1; c < ROUTING_PQ_K; ++c) {
            float v = ip[s * 16 + c];
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        mins_tl[s] = lo;
        gmax_range = std::max(gmax_range, hi - lo);
    }
#endif
    const float qf = static_cast<float>(max_q);
    const float scale = (gmax_range > 1e-20f) ? (gmax_range / qf) : 1.f;
    const float inv = 1.f / scale;
    out.scale = scale;
    float toff = 0.f;
#if defined(__AVX512F__)
    const __m512i vzero = _mm512_setzero_epi32();
    const __m512i vmaxq = _mm512_set1_epi32(max_q);
    const __m512 vhalf = _mm512_set1_ps(0.5f);
    const __m512 vinv = _mm512_set1_ps(inv);
    for (int s = 0; s < M; ++s) {
        const float off = mins_tl[s];
        toff += off;
        const __m512 q = _mm512_fmadd_ps(_mm512_sub_ps(_mm512_loadu_ps(ip + s * 16), _mm512_set1_ps(off)), vinv, vhalf);
        __m512i qi = _mm512_cvttps_epi32(q);
        qi = _mm512_max_epi32(vzero, _mm512_min_epi32(qi, vmaxq));
        const int plane = s / 2, half = (s & 1) * 16;
        _mm_storeu_si128((__m128i*)(out.planes.data() + (size_t)plane * 32 + half), _mm512_cvtusepi32_epi8(qi));
    }
#elif defined(__AVX2__)
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vmaxq = _mm256_set1_epi32(max_q);
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const __m256 vinv = _mm256_set1_ps(inv);
    for (int s = 0; s < M; ++s) {
        const float off = mins_tl[s];
        toff += off;
        const __m256 voff = _mm256_set1_ps(off);
#if defined(__FMA__)
        const __m256 qa = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(ip + s * 16), voff), vinv, vhalf);
        const __m256 qb = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(ip + s * 16 + 8), voff), vinv, vhalf);
#else
        const __m256 qa = _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(ip + s * 16), voff), vinv), vhalf);
        const __m256 qb =
            _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(ip + s * 16 + 8), voff), vinv), vhalf);
#endif
        __m256i ia = _mm256_cvttps_epi32(qa);
        __m256i ib = _mm256_cvttps_epi32(qb);
        ia = _mm256_max_epi32(vzero, _mm256_min_epi32(ia, vmaxq));
        ib = _mm256_max_epi32(vzero, _mm256_min_epi32(ib, vmaxq));
        __m128i pa = _mm_packs_epi32(_mm256_castsi256_si128(ia), _mm256_extracti128_si256(ia, 1));
        __m128i pb = _mm_packs_epi32(_mm256_castsi256_si128(ib), _mm256_extracti128_si256(ib, 1));
        __m128i p8 = _mm_packus_epi16(pa, pb);
        const int plane = s / 2, half = (s & 1) * 16;
        _mm_storeu_si128((__m128i*)(out.planes.data() + (size_t)plane * 32 + half), p8);
    }
#else
    for (int s = 0; s < M; ++s) {
        const int plane = s / 2;
        const int half = (s & 1) * 16;
        uint8_t* dst = out.planes.data() + (size_t)plane * 32 + half;
        const float off = mins_tl[s];
        toff += off;
        for (int c = 0; c < ROUTING_PQ_K; ++c) {
            float q = (ip[s * 16 + c] - off) * inv;
            int qi = (int)(q + 0.5f);
            dst[c] = (uint8_t)(qi < 0 ? 0 : qi > max_q ? max_q : qi);
        }
    }
#endif
    out.total_offset = toff;
}

inline void gpq4_build_lut(const float* ip /* [M*16] */, int M, RoutingPQLUT& out) {
    gpq4_build_lut_q(ip, M, 255, out);
}

// Pack up to ROUTING_PQ_BLOCK=16 neighbors' 4-bit codes into the transposed block layout.
// Output layout: grouped by (subspace-pair plane, neighbor-pair nibble) so that the
// vpshufb kernel can read all neighbors of one subspace pair in a single 16-byte load.
// Neighbor n is stored as nibble (n&1) in byte (n/2) within its plane-half.
inline void gpq4_pack_block(const uint8_t* codes /* [16*M] */, int M, int n_real, uint8_t* block /* [((M+1)/2)*16] */) {
    const int planes = (M + 1) / 2;
    std::memset(block, 0, (size_t)planes * 16);
    for (int n = 0; n < n_real && n < ROUTING_PQ_BLOCK; ++n) {
        for (int s = 0; s < M; ++s) {
            const int plane = s / 2;
            const int half = (s & 1) * 8;
            const uint8_t code = codes[(size_t)n * M + s] & 0x0f;
            uint8_t* dst = block + (size_t)plane * 16 + half + (n / 2);
            if (n & 1)
                *dst |= (code << 4);
            else
                *dst |= code;
        }
    }
}

// Scalar fallback for the batch IP kernel — correctness reference and non-AVX2 path.
// Unpacks nibbles, performs table lookup, accumulates per-neighbor scores, then dequantizes.
inline __attribute__((always_inline)) void gpq4_batch_ip_scalar(const uint8_t* block, const RoutingPQLUT& lut,
                                                                float* out_ip /* [16] */) {
    const int planes = (lut.M + 1) / 2;
    const float scale = lut.scale, toff = lut.total_offset;
    for (int n = 0; n < ROUTING_PQ_BLOCK; ++n) {
        uint32_t acc = 0;
        for (int p = 0; p < planes; ++p) {
            const uint8_t* le = lut.planes.data() + (size_t)p * 32;
            uint8_t be = block[(size_t)p * 16 + (n / 2)];
            uint8_t ce = (n & 1) ? (be >> 4) : (be & 0x0f);
            acc += le[ce];
            uint8_t bo = block[(size_t)p * 16 + 8 + (n / 2)];
            uint8_t co = (n & 1) ? (bo >> 4) : (bo & 0x0f);
            acc += le[16 + co];
        }
        out_ip[n] = (float)acc * scale + toff;
    }
}

#if defined(__AVX2__)
// AVX2 batch kernel: compute <q, x_pq> for all 16 neighbors of `block` using vpshufb.
//
// Core trick: for each 32-byte LUT plane (two subspaces × 16 entries each), load the
// 16 packed nibble-codes as 16-bit lanes, isolate the low and high 4-bit halves, then
// use _mm256_shuffle_epi8 (vpshufb) to look up all 32 table entries in one instruction.
// Even neighbors use the low nibble (low half of the plane); odd neighbors use the high nibble
// (high half), selected by shifting bits 4-7 into the low nibble position before shuffling.
// One-time de-interleaving & FMA dequantization for deferred mask-shift accumulators.
inline __attribute__((always_inline)) void gpq4_dequant_deferred_avx2(__m256i acc_lo, __m256i acc_hi,
                                                                      const __m256& vscale, const __m256& voff,
                                                                      float* __restrict out /* [16] */) {
    __m256i evlo = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_lo, 0));
    __m256i evhi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_lo, 1));
    __m256i odlo = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_hi, 0));
    __m256i odhi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_hi, 1));
    __m256i ev32 = _mm256_add_epi32(evlo, evhi);
    __m256i od32 = _mm256_add_epi32(odlo, odhi);
    __m256i u_lo = _mm256_unpacklo_epi32(ev32, od32);
    __m256i u_hi = _mm256_unpackhi_epi32(ev32, od32);
    __m256i tlo = _mm256_permute2x128_si256(u_lo, u_hi, 0x20);
    __m256i thi = _mm256_permute2x128_si256(u_lo, u_hi, 0x31);
#if defined(__FMA__)
    _mm256_storeu_ps(out, _mm256_fmadd_ps(_mm256_cvtepi32_ps(tlo), vscale, voff));
    _mm256_storeu_ps(out + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(thi), vscale, voff));
#else
    _mm256_storeu_ps(out, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(tlo), vscale), voff));
    _mm256_storeu_ps(out + 8, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(thi), vscale), voff));
#endif
}

// Fast AVX2 batch inner product for one packed 16-neighbor block using deferred mask-shift.
// Accumulates uint16 per-neighbor scores across planes, then runs one-time fixup & FMA dequantize.
inline __attribute__((always_inline)) void gpq4_batch_ip_avx2(const uint8_t* __restrict block, const RoutingPQLUT& lut,
                                                              float* __restrict out_ip /* [16] */) {
    const int planes = (lut.M + 1) / 2;
    const __m256i mask0F = _mm256_set1_epi16(0x000f);
    const __m256i maskF0 = _mm256_set1_epi16(0x00f0);
    const __m256i byte_lo = _mm256_set1_epi16(0x00ff);
    __m256i acc_lo = _mm256_setzero_si256();
    __m256i acc_hi = _mm256_setzero_si256();
    const uint8_t* lp = lut.planes.data();
    for (int p = 0; p < planes; ++p) {
        __m256i lookup = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        __m256i packed = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block + (size_t)p * 16)));
        __m256i lo = _mm256_and_si256(packed, mask0F);
        __m256i hi = _mm256_slli_epi16(_mm256_and_si256(packed, maskF0), 4);
        __m256i obj = _mm256_or_si256(lo, hi);
        __m256i v = _mm256_shuffle_epi8(lookup, obj);
        acc_lo = _mm256_adds_epu16(acc_lo, _mm256_and_si256(v, byte_lo));
        acc_hi = _mm256_adds_epu16(acc_hi, _mm256_srli_epi16(v, 8));
    }
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff = _mm256_set1_ps(lut.total_offset);
    gpq4_dequant_deferred_avx2(acc_lo, acc_hi, vscale, voff, out_ip);
}
#endif // __AVX2__

#if defined(__AVX512BW__)
// AVX-512BW kernel with deferred mask-shift: processes 2 subspace-pair planes per iter.
inline __attribute__((always_inline)) void gpq4_batch_ip_avx512(const uint8_t* __restrict block,
                                                                const RoutingPQLUT& lut,
                                                                float* __restrict out_ip /* [16] */) {
    const int planes = (lut.M + 1) / 2;
    const __m512i mask0F = _mm512_set1_epi16(0x000f);
    const __m512i maskF0 = _mm512_set1_epi16(0x00f0);
    const __m512i byte_lo512 = _mm512_set1_epi16(0x00ff);
    __m512i acc_lo512 = _mm512_setzero_si512();
    __m512i acc_hi512 = _mm512_setzero_si512();
    const uint8_t* lp = lut.planes.data();
    int p = 0;
    for (; p + 1 < planes; p += 2) {
        __m512i lookup = _mm512_loadu_si512((const __m512i*)(lp + (size_t)p * 32));
        __m512i packed = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(block + (size_t)p * 16)));
        __m512i lo = _mm512_and_si512(packed, mask0F);
        __m512i hi = _mm512_slli_epi16(_mm512_and_si512(packed, maskF0), 4);
        __m512i v = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi));
        acc_lo512 = _mm512_adds_epu16(acc_lo512, _mm512_and_si512(v, byte_lo512));
        acc_hi512 = _mm512_adds_epu16(acc_hi512, _mm512_srli_epi16(v, 8));
    }
    __m256i acc_lo = _mm256_adds_epu16(_mm512_castsi512_si256(acc_lo512), _mm512_extracti64x4_epi64(acc_lo512, 1));
    __m256i acc_hi = _mm256_adds_epu16(_mm512_castsi512_si256(acc_hi512), _mm512_extracti64x4_epi64(acc_hi512, 1));
    if (p < planes) {
        const __m256i byte_lo256 = _mm256_set1_epi16(0x00ff);
        __m256i lookup256 = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        __m256i packed256 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block + (size_t)p * 16)));
        __m256i lo256 = _mm256_and_si256(packed256, _mm256_set1_epi16(0x000f));
        __m256i hi256 = _mm256_slli_epi16(_mm256_and_si256(packed256, _mm256_set1_epi16(0x00f0)), 4);
        __m256i v256 = _mm256_shuffle_epi8(lookup256, _mm256_or_si256(lo256, hi256));
        acc_lo = _mm256_adds_epu16(acc_lo, _mm256_and_si256(v256, byte_lo256));
        acc_hi = _mm256_adds_epu16(acc_hi, _mm256_srli_epi16(v256, 8));
    }
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff = _mm256_set1_ps(lut.total_offset);
    gpq4_dequant_deferred_avx2(acc_lo, acc_hi, vscale, voff, out_ip);
}
#endif // __AVX512BW__

// ISA dispatch: AVX-512BW (2-plane/iter) > AVX2 vpshufb > scalar.
inline __attribute__((always_inline)) void gpq4_batch_ip(const uint8_t* block, const RoutingPQLUT& lut, float* out_ip) {
#if defined(__AVX512BW__)
    gpq4_batch_ip_avx512(block, lut, out_ip);
#elif defined(__AVX2__)
    gpq4_batch_ip_avx2(block, lut, out_ip);
#else
    gpq4_batch_ip_scalar(block, lut, out_ip);
#endif
}

#if defined(__AVX512BW__)
// 2-block AVX-512BW variant: processes two consecutive blocks simultaneously.
// Each loop iteration handles 2 LUT planes (64B) and 2 × 32B of block codes, halving
// the loop count vs the AVX2 2-block kernel while sharing the same LUT broadcast.
// Uses 4 YMM accumulator pairs (8 regs) + ZMM temporaries; fits in 32 ZMM registers.
inline __attribute__((always_inline)) void gpq4_batch_ip_avx512_2block(const uint8_t* __restrict block0,
                                                                       const uint8_t* __restrict block1,
                                                                       const RoutingPQLUT& lut,
                                                                       float* __restrict out0 /* [16] */,
                                                                       float* __restrict out1 /* [16] */) {
    const int planes = (lut.M + 1) / 2;
    const __m512i mask0F = _mm512_set1_epi16(0x000f);
    const __m512i maskF0 = _mm512_set1_epi16(0x00f0);
    const __m512i byte_lo512 = _mm512_set1_epi16(0x00ff);
    __m512i acc_lo0 = _mm512_setzero_si512(), acc_hi0 = _mm512_setzero_si512();
    __m512i acc_lo1 = _mm512_setzero_si512(), acc_hi1 = _mm512_setzero_si512();
    const uint8_t* lp = lut.planes.data();
    int p = 0;
    for (; p + 1 < planes; p += 2) {
        __m512i lookup = _mm512_loadu_si512((const __m512i*)(lp + (size_t)p * 32));
        {
            __m512i pk = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(block0 + (size_t)p * 16)));
            __m512i lo = _mm512_and_si512(pk, mask0F);
            __m512i hi = _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4);
            __m512i v = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi));
            acc_lo0 = _mm512_adds_epu16(acc_lo0, _mm512_and_si512(v, byte_lo512));
            acc_hi0 = _mm512_adds_epu16(acc_hi0, _mm512_srli_epi16(v, 8));
        }
        {
            __m512i pk = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(block1 + (size_t)p * 16)));
            __m512i lo = _mm512_and_si512(pk, mask0F);
            __m512i hi = _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4);
            __m512i v = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi));
            acc_lo1 = _mm512_adds_epu16(acc_lo1, _mm512_and_si512(v, byte_lo512));
            acc_hi1 = _mm512_adds_epu16(acc_hi1, _mm512_srli_epi16(v, 8));
        }
    }
    __m256i lo256_0 = _mm256_adds_epu16(_mm512_castsi512_si256(acc_lo0), _mm512_extracti64x4_epi64(acc_lo0, 1));
    __m256i hi256_0 = _mm256_adds_epu16(_mm512_castsi512_si256(acc_hi0), _mm512_extracti64x4_epi64(acc_hi0, 1));
    __m256i lo256_1 = _mm256_adds_epu16(_mm512_castsi512_si256(acc_lo1), _mm512_extracti64x4_epi64(acc_lo1, 1));
    __m256i hi256_1 = _mm256_adds_epu16(_mm512_castsi512_si256(acc_hi1), _mm512_extracti64x4_epi64(acc_hi1, 1));
    if (p < planes) {
        const __m256i byte_lo256 = _mm256_set1_epi16(0x00ff);
        __m256i lu256 = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        auto tail_block = [&](const uint8_t* blk, __m256i& alo, __m256i& ahi) {
            __m256i pk = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(blk + (size_t)p * 16)));
            __m256i lo = _mm256_and_si256(pk, _mm256_set1_epi16(0x000f));
            __m256i hi = _mm256_slli_epi16(_mm256_and_si256(pk, _mm256_set1_epi16(0x00f0)), 4);
            __m256i v = _mm256_shuffle_epi8(lu256, _mm256_or_si256(lo, hi));
            alo = _mm256_adds_epu16(alo, _mm256_and_si256(v, byte_lo256));
            ahi = _mm256_adds_epu16(ahi, _mm256_srli_epi16(v, 8));
        };
        tail_block(block0, lo256_0, hi256_0);
        tail_block(block1, lo256_1, hi256_1);
    }
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff = _mm256_set1_ps(lut.total_offset);
    gpq4_dequant_deferred_avx2(lo256_0, hi256_0, vscale, voff, out0);
    gpq4_dequant_deferred_avx2(lo256_1, hi256_1, vscale, voff, out1);
}
#endif // __AVX512BW__ (2-block)

#if defined(__AVX512BW__)
// 4-block AVX-512BW variant: processes four consecutive blocks simultaneously.
// Shares one ZMM LUT load per 2-plane iteration across all four blocks, quadrupling
// independent code loads per LUT broadcast.
inline __attribute__((always_inline)) void gpq4_batch_ip_avx512_4block(
    const uint8_t* __restrict block0, const uint8_t* __restrict block1, const uint8_t* __restrict block2,
    const uint8_t* __restrict block3, const RoutingPQLUT& lut, float* __restrict out0 /* [16] */,
    float* __restrict out1 /* [16] */, float* __restrict out2 /* [16] */, float* __restrict out3 /* [16] */) {
    const int planes = (lut.M + 1) / 2;
    const __m512i mask0F = _mm512_set1_epi16(0x000f);
    const __m512i maskF0 = _mm512_set1_epi16(0x00f0);
    const __m512i byte_lo512 = _mm512_set1_epi16(0x00ff);
    __m512i acc_lo0 = _mm512_setzero_si512(), acc_hi0 = _mm512_setzero_si512();
    __m512i acc_lo1 = _mm512_setzero_si512(), acc_hi1 = _mm512_setzero_si512();
    __m512i acc_lo2 = _mm512_setzero_si512(), acc_hi2 = _mm512_setzero_si512();
    __m512i acc_lo3 = _mm512_setzero_si512(), acc_hi3 = _mm512_setzero_si512();
    const uint8_t* lp = lut.planes.data();
    int p = 0;
    for (; p + 1 < planes; p += 2) {
        __m512i lookup = _mm512_loadu_si512((const __m512i*)(lp + (size_t)p * 32));
#define _GPQ4B(ALO, AHI, BLK)                                                                                          \
    do {                                                                                                               \
        __m512i pk = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)((BLK) + (size_t)p * 16)));               \
        __m512i lo = _mm512_and_si512(pk, mask0F);                                                                     \
        __m512i hi = _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4);                                               \
        __m512i v = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi));                                              \
        ALO = _mm512_adds_epu16(ALO, _mm512_and_si512(v, byte_lo512));                                                 \
        AHI = _mm512_adds_epu16(AHI, _mm512_srli_epi16(v, 8));                                                         \
    } while (0)
        _GPQ4B(acc_lo0, acc_hi0, block0);
        _GPQ4B(acc_lo1, acc_hi1, block1);
        _GPQ4B(acc_lo2, acc_hi2, block2);
        _GPQ4B(acc_lo3, acc_hi3, block3);
#undef _GPQ4B
    }
    __m256i lo256_0 = _mm256_adds_epu16(_mm512_castsi512_si256(acc_lo0), _mm512_extracti64x4_epi64(acc_lo0, 1));
    __m256i hi256_0 = _mm256_adds_epu16(_mm512_castsi512_si256(acc_hi0), _mm512_extracti64x4_epi64(acc_hi0, 1));
    __m256i lo256_1 = _mm256_adds_epu16(_mm512_castsi512_si256(acc_lo1), _mm512_extracti64x4_epi64(acc_lo1, 1));
    __m256i hi256_1 = _mm256_adds_epu16(_mm512_castsi512_si256(acc_hi1), _mm512_extracti64x4_epi64(acc_hi1, 1));
    __m256i lo256_2 = _mm256_adds_epu16(_mm512_castsi512_si256(acc_lo2), _mm512_extracti64x4_epi64(acc_lo2, 1));
    __m256i hi256_2 = _mm256_adds_epu16(_mm512_castsi512_si256(acc_hi2), _mm512_extracti64x4_epi64(acc_hi2, 1));
    __m256i lo256_3 = _mm256_adds_epu16(_mm512_castsi512_si256(acc_lo3), _mm512_extracti64x4_epi64(acc_lo3, 1));
    __m256i hi256_3 = _mm256_adds_epu16(_mm512_castsi512_si256(acc_hi3), _mm512_extracti64x4_epi64(acc_hi3, 1));
    if (p < planes) {
        const __m256i byte_lo256 = _mm256_set1_epi16(0x00ff);
        __m256i lu256 = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        auto tail_block = [&](const uint8_t* blk, __m256i& alo, __m256i& ahi) {
            __m256i pk = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(blk + (size_t)p * 16)));
            __m256i lo = _mm256_and_si256(pk, _mm256_set1_epi16(0x000f));
            __m256i hi = _mm256_slli_epi16(_mm256_and_si256(pk, _mm256_set1_epi16(0x00f0)), 4);
            __m256i v = _mm256_shuffle_epi8(lu256, _mm256_or_si256(lo, hi));
            alo = _mm256_adds_epu16(alo, _mm256_and_si256(v, byte_lo256));
            ahi = _mm256_adds_epu16(ahi, _mm256_srli_epi16(v, 8));
        };
        tail_block(block0, lo256_0, hi256_0);
        tail_block(block1, lo256_1, hi256_1);
        tail_block(block2, lo256_2, hi256_2);
        tail_block(block3, lo256_3, hi256_3);
    }
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff = _mm256_set1_ps(lut.total_offset);
    gpq4_dequant_deferred_avx2(lo256_0, hi256_0, vscale, voff, out0);
    gpq4_dequant_deferred_avx2(lo256_1, hi256_1, vscale, voff, out1);
    gpq4_dequant_deferred_avx2(lo256_2, hi256_2, vscale, voff, out2);
    gpq4_dequant_deferred_avx2(lo256_3, hi256_3, vscale, voff, out3);
}
#endif // __AVX512BW__ (4-block)

#if defined(__AVX2__)
// 2-block AVX2 variant: processes two consecutive blocks simultaneously.
// Shares one LUT load per plane iteration across both blocks, doubling the number
// of independent code loads in flight and better utilizing out-of-order execution
// to hide cross-NUMA DRAM latency. Requires 13 of 16 AVX2 YMM registers.
inline __attribute__((always_inline)) void gpq4_batch_ip_avx2_2block(const uint8_t* __restrict block0,
                                                                     const uint8_t* __restrict block1,
                                                                     const RoutingPQLUT& lut,
                                                                     float* __restrict out0 /* [16] */,
                                                                     float* __restrict out1 /* [16] */) {
    const int planes = (lut.M + 1) / 2;
    const __m256i mask0F = _mm256_set1_epi16(0x000f);
    const __m256i maskF0 = _mm256_set1_epi16(0x00f0);
    const __m256i byte_lo = _mm256_set1_epi16(0x00ff);
    __m256i acc_lo0 = _mm256_setzero_si256(), acc_hi0 = _mm256_setzero_si256();
    __m256i acc_lo1 = _mm256_setzero_si256(), acc_hi1 = _mm256_setzero_si256();
    const uint8_t* lp = lut.planes.data();
    for (int p = 0; p < planes; ++p) {
        __m256i lookup = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        __m256i pk0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block0 + (size_t)p * 16)));
        __m256i obj0 =
            _mm256_or_si256(_mm256_and_si256(pk0, mask0F), _mm256_slli_epi16(_mm256_and_si256(pk0, maskF0), 4));
        __m256i v0 = _mm256_shuffle_epi8(lookup, obj0);
        acc_lo0 = _mm256_adds_epu16(acc_lo0, _mm256_and_si256(v0, byte_lo));
        acc_hi0 = _mm256_adds_epu16(acc_hi0, _mm256_srli_epi16(v0, 8));
        __m256i pk1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block1 + (size_t)p * 16)));
        __m256i obj1 =
            _mm256_or_si256(_mm256_and_si256(pk1, mask0F), _mm256_slli_epi16(_mm256_and_si256(pk1, maskF0), 4));
        __m256i v1 = _mm256_shuffle_epi8(lookup, obj1);
        acc_lo1 = _mm256_adds_epu16(acc_lo1, _mm256_and_si256(v1, byte_lo));
        acc_hi1 = _mm256_adds_epu16(acc_hi1, _mm256_srli_epi16(v1, 8));
    }
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff = _mm256_set1_ps(lut.total_offset);
    gpq4_dequant_deferred_avx2(acc_lo0, acc_hi0, vscale, voff, out0);
    gpq4_dequant_deferred_avx2(acc_lo1, acc_hi1, vscale, voff, out1);
}
#endif // __AVX2__

// 4-block dispatch: AVX-512BW native > AVX2 (two 2-block calls) > scalar (four 1-block calls).
inline __attribute__((always_inline)) void gpq4_batch_ip_4block(const uint8_t* block0, const uint8_t* block1,
                                                                const uint8_t* block2, const uint8_t* block3,
                                                                const RoutingPQLUT& lut, float* out0, float* out1,
                                                                float* out2, float* out3) {
#if defined(__AVX512BW__)
    gpq4_batch_ip_avx512_4block(block0, block1, block2, block3, lut, out0, out1, out2, out3);
#elif defined(__AVX2__)
    gpq4_batch_ip_avx2_2block(block0, block1, lut, out0, out1);
    gpq4_batch_ip_avx2_2block(block2, block3, lut, out2, out3);
#else
    gpq4_batch_ip(block0, lut, out0);
    gpq4_batch_ip(block1, lut, out1);
    gpq4_batch_ip(block2, lut, out2);
    gpq4_batch_ip(block3, lut, out3);
#endif
}

// 2-block dispatch: AVX-512BW (2-plane/iter, 2 blocks) > AVX2 (1-plane/iter, 2 blocks) > scalar.
// On AVX-512BW hardware __AVX2__ is also defined; check __AVX512BW__ first to avoid
// silently falling back to the AVX2 path on Ice Lake / Xeon.
inline __attribute__((always_inline)) void gpq4_batch_ip_2block(const uint8_t* block0, const uint8_t* block1,
                                                                const RoutingPQLUT& lut, float* out0, float* out1) {
#if defined(__AVX512BW__)
    gpq4_batch_ip_avx512_2block(block0, block1, lut, out0, out1);
#elif defined(__AVX2__)
    gpq4_batch_ip_avx2_2block(block0, block1, lut, out0, out1);
#else
    gpq4_batch_ip(block0, lut, out0);
    gpq4_batch_ip(block1, lut, out1);
#endif
}

// ===========================================================================
// 32-vector FastScan block layout for ScanTier.
//
// Packing: 32 vectors stored per block, ceil(M/2) planes of 32 bytes each.
// Within plane p = s/2:
//   bytes [0..15]  : subspace 2p   (byte j holds vec j in low nibble, vec j+16 in high nibble)
//   bytes [16..31] : subspace 2p+1 (byte j holds vec j in low nibble, vec j+16 in high nibble)
// Notice this matches RoutingPQLUT's 32-byte plane layout (lane0=2p, lane1=2p+1), so a
// single 32B load feeds two _mm256_shuffle_epi8 calls for all 32 vectors across 2 subspaces.
// ===========================================================================
inline void gpq4_pack_block32(const uint8_t* codes /* [32*M] */, int M, int n_real,
                              uint8_t* block32 /* [((M+1)/2)*32] */) {
    const int planes = (M + 1) / 2;
    std::memset(block32, 0, static_cast<size_t>(planes) * 32);
    const int lim = std::min(n_real, 32);
    const int n_lo = std::min(lim, 16);
    for (int s = 0; s < M; ++s) {
        const int plane = s >> 1;
        const int half = (s & 1) * 16;
        uint8_t* dst = block32 + static_cast<size_t>(plane) * 32 + half;
        for (int n = 0; n < n_lo; ++n) {
            dst[n] = codes[static_cast<size_t>(n) * M + s] & 0x0f;
        }
        for (int n = 16; n < lim; ++n) {
            dst[n - 16] |= static_cast<uint8_t>((codes[static_cast<size_t>(n) * M + s] & 0x0f) << 4);
        }
    }
}

inline void gpq4_batch32_i16_scalar(const uint8_t* block32, const RoutingPQLUT& lut, uint16_t* out_acc /* [32] */) {
    const int planes = (lut.M + 1) / 2;
    const uint8_t* lp = lut.planes.data();
    for (int n = 0; n < 32; ++n) {
        uint32_t acc = 0;
        const int hi = (n >= 16);
        const int j = n & 15;
        for (int p = 0; p < planes; ++p) {
            const uint8_t* l = lp + static_cast<size_t>(p) * 32;
            const uint8_t be = block32[static_cast<size_t>(p) * 32 + j];
            const uint8_t ce = hi ? (be >> 4) : (be & 0x0f);
            acc += l[ce];
            const uint8_t bo = block32[static_cast<size_t>(p) * 32 + 16 + j];
            const uint8_t co = hi ? (bo >> 4) : (bo & 0x0f);
            acc += l[16 + co];
        }
        out_acc[n] = static_cast<uint16_t>(acc);
    }
}

#if defined(__AVX2__)
inline constexpr int gpq4_scan_ee_min_planes() {
    return 24;
}

// Bitmask of lanes where acc16 <= eps_q (valid_mask32-masked).
inline uint32_t gpq4_cmp_mask32(__m256i lo, __m256i hi, __m256i veps, uint32_t valid_mask32) {
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    const uint32_t m_lo = static_cast<uint32_t>(_mm256_cmpgt_epi16_mask(lo, veps));
    const uint32_t m_hi = static_cast<uint32_t>(_mm256_cmpgt_epi16_mask(hi, veps));
    return (~(m_lo | (m_hi << 16))) & valid_mask32;
#else
    __m256i rej8 =
        _mm256_permute4x64_epi64(_mm256_packs_epi16(_mm256_cmpgt_epi16(lo, veps), _mm256_cmpgt_epi16(hi, veps)), 0xD8);
    return (~static_cast<uint32_t>(_mm256_movemask_epi8(rej8))) & valid_mask32;
#endif
}

// Fold two 128-bit uint8 lanes of a YMM register into 16 uint16 accumulators.
__attribute__((always_inline)) inline void gpq4_fold256_u8_to_u16(__m256i& t, __m256i u) {
    t = _mm256_adds_epu16(t, _mm256_adds_epu16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(u)),
                                               _mm256_cvtepu8_epi16(_mm256_extracti128_si256(u, 1))));
}

// Continue scanning a single block from p_start..planes when a sibling exited early.
template <int QChunk>
inline __attribute__((always_inline)) uint32_t gpq4_finish_block32_q_avx2(const uint8_t* __restrict block32,
                                                                          const uint8_t* __restrict lp, int p,
                                                                          int planes, __m256i veps_q,
                                                                          uint32_t valid_mask32, __m256i& acc16_lo,
                                                                          __m256i& acc16_hi) {
    const __m256i mask0F = _mm256_set1_epi8(0x0f);
    if constexpr (QChunk == 1) {
        for (; p < planes; ++p) {
            const size_t off = static_cast<size_t>(p) * 32;
            __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + off));
            __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block32 + off));
            gpq4_fold256_u8_to_u16(acc16_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(packed, mask0F)));
            gpq4_fold256_u8_to_u16(acc16_hi,
                                   _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F)));
            if (((p + 1) & 7) == 0 && p + 2 < planes) {
                if (gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32) == 0u) return 0u;
            }
        }
    } else {
        for (; p < planes;) {
            int pe = p + QChunk;
            if (pe > planes) pe = planes;
            __m256i u_lo = _mm256_setzero_si256(), u_hi = _mm256_setzero_si256();
            for (; p < pe; ++p) {
                const size_t off = static_cast<size_t>(p) * 32;
                __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + off));
                __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block32 + off));
                u_lo = _mm256_adds_epu8(u_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(packed, mask0F)));
                u_hi = _mm256_adds_epu8(
                    u_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F)));
            }
            gpq4_fold256_u8_to_u16(acc16_lo, u_lo);
            gpq4_fold256_u8_to_u16(acc16_hi, u_hi);
            if ((p & (QChunk >= 8 ? 15 : 7)) == 0 && p + 1 < planes) {
                if (gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32) == 0u) return 0u;
            }
        }
    }
    return gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32);
}

// 1-pass 32-vector direct vpaddusb FastScan (zero 2nd pass):
// Requires lut built with max_q such that QChunk * max_q <= 255 (e.g., max_q=63 QChunk=4,
// max_q=31 QChunk=8) and M * max_q <= 32767. Returns survivor bitmask AND exact int16 acc.
// Includes exact monotonic early-exit at 8-plane checkpoints when eps_q < 32767.
template <int QChunk>
inline __attribute__((always_inline)) uint32_t gpq4_scan_block32_q_avx2(const uint8_t* __restrict block32,
                                                                        const RoutingPQLUT& lut, const __m256i veps_q,
                                                                        uint32_t valid_mask32, __m256i& acc_lo_out,
                                                                        __m256i& acc_hi_out) {
    const int planes = (lut.M + 1) / 2;
    const uint8_t* lp = lut.planes.data();
    const __m256i mask0F = _mm256_set1_epi8(0x0f);
    const bool chk =
        (static_cast<uint32_t>(_mm256_cvtsi256_si32(veps_q)) != 0x7FFF7FFFu) && (planes >= gpq4_scan_ee_min_planes());
    __m256i acc16_lo = _mm256_setzero_si256();
    __m256i acc16_hi = _mm256_setzero_si256();
    if constexpr (QChunk == 1) {
        for (int p = 0; p < planes; ++p) {
            __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + static_cast<size_t>(p) * 32));
            __m256i packed =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block32 + static_cast<size_t>(p) * 32));
            gpq4_fold256_u8_to_u16(acc16_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(packed, mask0F)));
            gpq4_fold256_u8_to_u16(acc16_hi,
                                   _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F)));
            if (chk && ((p + 1) & 7) == 0 && p + 2 < planes) {
                if (gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32) == 0u) {
                    acc_lo_out = acc16_lo;
                    acc_hi_out = acc16_hi;
                    return 0u;
                }
            }
        }
    } else {
        for (int p = 0; p < planes;) {
            int pe = p + QChunk;
            if (pe > planes) pe = planes;
            __m256i accu8_lo = _mm256_setzero_si256();
            __m256i accu8_hi = _mm256_setzero_si256();
            for (; p < pe; ++p) {
                __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + static_cast<size_t>(p) * 32));
                __m256i packed =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block32 + static_cast<size_t>(p) * 32));
                __m256i idx_lo = _mm256_and_si256(packed, mask0F);
                __m256i idx_hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F);
                accu8_lo = _mm256_adds_epu8(accu8_lo, _mm256_shuffle_epi8(lookup, idx_lo));
                accu8_hi = _mm256_adds_epu8(accu8_hi, _mm256_shuffle_epi8(lookup, idx_hi));
            }
            gpq4_fold256_u8_to_u16(acc16_lo, accu8_lo);
            gpq4_fold256_u8_to_u16(acc16_hi, accu8_hi);
            if (chk && (p & (QChunk >= 8 ? 15 : 7)) == 0 && p + 1 < planes) {
                if (gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32) == 0u) {
                    acc_lo_out = acc16_lo;
                    acc_hi_out = acc16_hi;
                    return 0u;
                }
            }
        }
    }
    acc_lo_out = acc16_lo;
    acc_hi_out = acc16_hi;
    return gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32);
}

// 1-pass 2-block (64 vectors simultaneously): shares one 32B LUT load per plane across both blocks.
template <int QChunk>
inline __attribute__((always_inline)) void gpq4_scan_2block32_q_avx2(
    const uint8_t* __restrict b0, const uint8_t* __restrict b1, const RoutingPQLUT& lut, int16_t eps_q, uint32_t vm0,
    uint32_t vm1, uint32_t& surv0, uint32_t& surv1, __m256i& a0_lo, __m256i& a0_hi, __m256i& a1_lo, __m256i& a1_hi) {
    const int planes = (lut.M + 1) / 2;
    const uint8_t* lp = lut.planes.data();
    const __m256i mask0F = _mm256_set1_epi8(0x0f);
    const __m256i veps_q = _mm256_set1_epi16(eps_q);
    const bool chk = (eps_q < 32767) && (planes >= gpq4_scan_ee_min_planes());
    __m256i t0_lo = _mm256_setzero_si256(), t0_hi = _mm256_setzero_si256();
    __m256i t1_lo = _mm256_setzero_si256(), t1_hi = _mm256_setzero_si256();
    for (int p = 0; p < planes;) {
        int pe = p + QChunk;
        if (pe > planes) pe = planes;
        __m256i u0_lo = _mm256_setzero_si256(), u0_hi = _mm256_setzero_si256();
        __m256i u1_lo = _mm256_setzero_si256(), u1_hi = _mm256_setzero_si256();
        for (; p < pe; ++p) {
            __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + static_cast<size_t>(p) * 32));
            __m256i pk0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + static_cast<size_t>(p) * 32));
            __m256i pk1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + static_cast<size_t>(p) * 32));
            u0_lo = _mm256_adds_epu8(u0_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk0, mask0F)));
            u0_hi = _mm256_adds_epu8(u0_hi,
                                     _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask0F)));
            u1_lo = _mm256_adds_epu8(u1_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk1, mask0F)));
            u1_hi = _mm256_adds_epu8(u1_hi,
                                     _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk1, 4), mask0F)));
        }
        gpq4_fold256_u8_to_u16(t0_lo, u0_lo);
        gpq4_fold256_u8_to_u16(t0_hi, u0_hi);
        gpq4_fold256_u8_to_u16(t1_lo, u1_lo);
        gpq4_fold256_u8_to_u16(t1_hi, u1_hi);
        if (chk && (p & (QChunk >= 8 ? 15 : 7)) == 0 && p + 1 < planes) {
            const uint32_t s0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps_q, vm0);
            const uint32_t s1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps_q, vm1);
            if ((s0 | s1) == 0u) {
                surv0 = 0u;
                surv1 = 0u;
                a0_lo = t0_lo;
                a0_hi = t0_hi;
                a1_lo = t1_lo;
                a1_hi = t1_hi;
                return;
            }
            if (s0 == 0u) {
                surv0 = 0u;
                a0_lo = t0_lo;
                a0_hi = t0_hi;
                surv1 = gpq4_finish_block32_q_avx2<QChunk>(b1, lp, p, planes, veps_q, vm1, t1_lo, t1_hi);
                a1_lo = t1_lo;
                a1_hi = t1_hi;
                return;
            }
            if (s1 == 0u) {
                surv1 = 0u;
                a1_lo = t1_lo;
                a1_hi = t1_hi;
                surv0 = gpq4_finish_block32_q_avx2<QChunk>(b0, lp, p, planes, veps_q, vm0, t0_lo, t0_hi);
                a0_lo = t0_lo;
                a0_hi = t0_hi;
                return;
            }
        }
    }
    a0_lo = t0_lo;
    a0_hi = t0_hi;
    a1_lo = t1_lo;
    a1_hi = t1_hi;
    surv0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps_q, vm0);
    surv1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps_q, vm1);
}

// Continue scanning a 2-query shared block from p_start..planes when siblings exit early.
template <int QChunk>
inline __attribute__((always_inline)) void gpq4_finish_block32_2q_avx2(
    const uint8_t* __restrict b0, const uint8_t* __restrict lp0, const uint8_t* __restrict lp1, int p, int planes,
    int16_t eps0, int16_t eps1, uint32_t valid_mask32, uint32_t& surv0, uint32_t& surv1, __m256i& t0_lo, __m256i& t0_hi,
    __m256i& t1_lo, __m256i& t1_hi) {
    const __m256i mask0F = _mm256_set1_epi8(0x0f);
    const __m256i veps0 = _mm256_set1_epi16(eps0);
    const __m256i veps1 = _mm256_set1_epi16(eps1);
    const bool chk0 = (eps0 < 32767) && (planes >= gpq4_scan_ee_min_planes()),
               chk1 = (eps1 < 32767) && (planes >= gpq4_scan_ee_min_planes());
    auto check_ee = [&](int p_next) __attribute__((always_inline)) -> bool {
        if ((chk0 || chk1) && (p_next & 7) == 0 && p_next + 1 < planes) {
            const uint32_t s0 = chk0 ? gpq4_cmp_mask32(t0_lo, t0_hi, veps0, valid_mask32) : valid_mask32;
            const uint32_t s1 = chk1 ? gpq4_cmp_mask32(t1_lo, t1_hi, veps1, valid_mask32) : valid_mask32;
            if ((s0 | s1) == 0u) {
                surv0 = 0u;
                surv1 = 0u;
                return true;
            }
            if (s0 == 0u) {
                surv0 = 0u;
                surv1 = gpq4_finish_block32_q_avx2<QChunk>(b0, lp1, p_next, planes, veps1, valid_mask32, t1_lo, t1_hi);
                return true;
            }
            if (s1 == 0u) {
                surv1 = 0u;
                surv0 = gpq4_finish_block32_q_avx2<QChunk>(b0, lp0, p_next, planes, veps0, valid_mask32, t0_lo, t0_hi);
                return true;
            }
        }
        return false;
    };
    if constexpr (QChunk == 1) {
        for (; p < planes;) {
            const size_t off = static_cast<size_t>(p) * 32;
            __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            __m256i i_lo = _mm256_and_si256(pk, mask0F);
            __m256i i_hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F);
            __m256i lu0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp0 + off));
            __m256i lu1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp1 + off));
            gpq4_fold256_u8_to_u16(t0_lo, _mm256_shuffle_epi8(lu0, i_lo));
            gpq4_fold256_u8_to_u16(t0_hi, _mm256_shuffle_epi8(lu0, i_hi));
            gpq4_fold256_u8_to_u16(t1_lo, _mm256_shuffle_epi8(lu1, i_lo));
            gpq4_fold256_u8_to_u16(t1_hi, _mm256_shuffle_epi8(lu1, i_hi));
            ++p;
            if (check_ee(p)) return;
        }
    } else {
        for (; p < planes;) {
            int pe = p + QChunk;
            if (pe > planes) pe = planes;
            __m256i u0_lo = _mm256_setzero_si256(), u0_hi = _mm256_setzero_si256();
            __m256i u1_lo = _mm256_setzero_si256(), u1_hi = _mm256_setzero_si256();
            for (; p < pe; ++p) {
                const size_t off = static_cast<size_t>(p) * 32;
                __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
                __m256i i_lo = _mm256_and_si256(pk, mask0F);
                __m256i i_hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F);
                __m256i lu0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp0 + off));
                __m256i lu1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp1 + off));
                u0_lo = _mm256_adds_epu8(u0_lo, _mm256_shuffle_epi8(lu0, i_lo));
                u0_hi = _mm256_adds_epu8(u0_hi, _mm256_shuffle_epi8(lu0, i_hi));
                u1_lo = _mm256_adds_epu8(u1_lo, _mm256_shuffle_epi8(lu1, i_lo));
                u1_hi = _mm256_adds_epu8(u1_hi, _mm256_shuffle_epi8(lu1, i_hi));
            }
            gpq4_fold256_u8_to_u16(t0_lo, u0_lo);
            gpq4_fold256_u8_to_u16(t0_hi, u0_hi);
            gpq4_fold256_u8_to_u16(t1_lo, u1_lo);
            gpq4_fold256_u8_to_u16(t1_hi, u1_hi);
            if (check_ee(p)) return;
        }
    }
    surv0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps0, valid_mask32);
    surv1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps1, valid_mask32);
}

// 1-pass 2-query shared-block (1x32 vectors vs 2 queries): loads each 32B block plane ONCE
// and evaluates against both lut0 and lut1 simultaneously (halves DRAM bandwidth in batch mode).
template <int QChunk>
inline __attribute__((always_inline)) void gpq4_scan_block32_2q_avx2(const uint8_t* __restrict b0,
                                                                     const RoutingPQLUT& lut0, const RoutingPQLUT& lut1,
                                                                     int16_t eps0, int16_t eps1, uint32_t valid_mask32,
                                                                     uint32_t& surv0, uint32_t& surv1, __m256i& a0_lo,
                                                                     __m256i& a0_hi, __m256i& a1_lo, __m256i& a1_hi) {
    a0_lo = _mm256_setzero_si256();
    a0_hi = _mm256_setzero_si256();
    a1_lo = _mm256_setzero_si256();
    a1_hi = _mm256_setzero_si256();
    gpq4_finish_block32_2q_avx2<QChunk>(b0, lut0.planes.data(), lut1.planes.data(), 0, (lut0.M + 1) / 2, eps0, eps1,
                                        valid_mask32, surv0, surv1, a0_lo, a0_hi, a1_lo, a1_hi);
}

// 1-pass 4-query shared-block (1x32 vectors vs 4 queries): loads each 32B block plane ONCE
// and evaluates against lut0..lut3 with monotonic 8-plane early exit and 1/2-survivor pruning.
template <int QChunk>
inline __attribute__((always_inline)) void gpq4_scan_block32_4q_avx2(
    const uint8_t* __restrict b0, const RoutingPQLUT& lut0, const RoutingPQLUT& lut1, const RoutingPQLUT& lut2,
    const RoutingPQLUT& lut3, int16_t eps0, int16_t eps1, int16_t eps2, int16_t eps3, uint32_t valid_mask32,
    uint32_t& surv0, uint32_t& surv1, uint32_t& surv2, uint32_t& surv3, __m256i& a0_lo, __m256i& a0_hi, __m256i& a1_lo,
    __m256i& a1_hi, __m256i& a2_lo, __m256i& a2_hi, __m256i& a3_lo, __m256i& a3_hi) {
    const int planes = (lut0.M + 1) / 2;
    const uint8_t* lps[4] = {lut0.planes.data(), lut1.planes.data(), lut2.planes.data(), lut3.planes.data()};
    const int16_t eps[4] = {eps0, eps1, eps2, eps3};
    const int min_ee = gpq4_scan_ee_min_planes();
    const bool chk0 = (eps0 < 32767) && (planes >= min_ee);
    const bool chk1 = (eps1 < 32767) && (planes >= min_ee);
    const bool chk2 = (eps2 < 32767) && (planes >= min_ee);
    const bool chk3 = (eps3 < 32767) && (planes >= min_ee);
    const bool any_chk = chk0 || chk1 || chk2 || chk3;
    const __m256i mask0F = _mm256_set1_epi8(0x0f);
    __m256i t[8];
    for (int i = 0; i < 8; ++i) t[i] = _mm256_setzero_si256();
    auto check_ee = [&](int p_next) __attribute__((always_inline)) -> bool {
        if (!any_chk || (p_next & 7) != 0 || p_next + 1 >= planes) return false;
        const uint32_t s[4] = {chk0 ? gpq4_cmp_mask32(t[0], t[1], _mm256_set1_epi16(eps0), valid_mask32) : valid_mask32,
                               chk1 ? gpq4_cmp_mask32(t[2], t[3], _mm256_set1_epi16(eps1), valid_mask32) : valid_mask32,
                               chk2 ? gpq4_cmp_mask32(t[4], t[5], _mm256_set1_epi16(eps2), valid_mask32) : valid_mask32,
                               chk3 ? gpq4_cmp_mask32(t[6], t[7], _mm256_set1_epi16(eps3), valid_mask32)
                                    : valid_mask32};
        const unsigned alive = (s[0] ? 1u : 0u) | (s[1] ? 2u : 0u) | (s[2] ? 4u : 0u) | (s[3] ? 8u : 0u);
        const int n_alive = std::popcount(static_cast<unsigned>(alive));
        if (n_alive == 0) {
            surv0 = 0u;
            surv1 = 0u;
            surv2 = 0u;
            surv3 = 0u;
            a0_lo = t[0];
            a0_hi = t[1];
            a1_lo = t[2];
            a1_hi = t[3];
            a2_lo = t[4];
            a2_hi = t[5];
            a3_lo = t[6];
            a3_hi = t[7];
            return true;
        }
        if (n_alive <= 2) {
            uint32_t* const sp[4] = {&surv0, &surv1, &surv2, &surv3};
            __m256i* const ap_lo[4] = {&a0_lo, &a1_lo, &a2_lo, &a3_lo};
            __m256i* const ap_hi[4] = {&a0_hi, &a1_hi, &a2_hi, &a3_hi};
            for (int q = 0; q < 4; ++q) {
                if (!(alive & (1u << q))) {
                    *sp[q] = 0u;
                    *ap_lo[q] = t[2 * q];
                    *ap_hi[q] = t[2 * q + 1];
                }
            }
            if (n_alive == 1) {
                const int q0 = std::countr_zero(static_cast<unsigned>(alive));
                *ap_lo[q0] = t[2 * q0];
                *ap_hi[q0] = t[2 * q0 + 1];
                *sp[q0] = gpq4_finish_block32_q_avx2<QChunk>(b0, lps[q0], p_next, planes, _mm256_set1_epi16(eps[q0]),
                                                             valid_mask32, *ap_lo[q0], *ap_hi[q0]);
                return true;
            }
            unsigned m = alive;
            const int q0 = std::countr_zero(static_cast<unsigned>(m));
            m &= m - 1;
            const int q1 = std::countr_zero(static_cast<unsigned>(m));
            *ap_lo[q0] = t[2 * q0];
            *ap_hi[q0] = t[2 * q0 + 1];
            *ap_lo[q1] = t[2 * q1];
            *ap_hi[q1] = t[2 * q1 + 1];
            gpq4_finish_block32_2q_avx2<QChunk>(b0, lps[q0], lps[q1], p_next, planes, eps[q0], eps[q1], valid_mask32,
                                                *sp[q0], *sp[q1], *ap_lo[q0], *ap_hi[q0], *ap_lo[q1], *ap_hi[q1]);
            return true;
        }
        return false;
    };
    if constexpr (QChunk == 1) {
        for (int p = 0; p < planes; ++p) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            const __m256i i_lo = _mm256_and_si256(pk, mask0F);
            const __m256i i_hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F);
            __m256i lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lps[0] + off));
            gpq4_fold256_u8_to_u16(t[0], _mm256_shuffle_epi8(lu, i_lo));
            gpq4_fold256_u8_to_u16(t[1], _mm256_shuffle_epi8(lu, i_hi));
            lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lps[1] + off));
            gpq4_fold256_u8_to_u16(t[2], _mm256_shuffle_epi8(lu, i_lo));
            gpq4_fold256_u8_to_u16(t[3], _mm256_shuffle_epi8(lu, i_hi));
            lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lps[2] + off));
            gpq4_fold256_u8_to_u16(t[4], _mm256_shuffle_epi8(lu, i_lo));
            gpq4_fold256_u8_to_u16(t[5], _mm256_shuffle_epi8(lu, i_hi));
            lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lps[3] + off));
            gpq4_fold256_u8_to_u16(t[6], _mm256_shuffle_epi8(lu, i_lo));
            gpq4_fold256_u8_to_u16(t[7], _mm256_shuffle_epi8(lu, i_hi));
            if (check_ee(p + 1)) return;
        }
    } else {
#if !defined(__AVX512F__)
        alignas(32) uint16_t t_mem[8][16] = {};
#else
        for (int i = 0; i < 8; ++i) t[i] = _mm256_setzero_si256();
#endif
        for (int p = 0; p < planes;) {
            int pe = p + QChunk;
            if (pe > planes) pe = planes;
            __m256i u0_lo = _mm256_setzero_si256(), u0_hi = _mm256_setzero_si256();
            __m256i u1_lo = _mm256_setzero_si256(), u1_hi = _mm256_setzero_si256();
            __m256i u2_lo = _mm256_setzero_si256(), u2_hi = _mm256_setzero_si256();
            __m256i u3_lo = _mm256_setzero_si256(), u3_hi = _mm256_setzero_si256();
            for (; p < pe; ++p) {
                const size_t off = static_cast<size_t>(p) * 32;
                const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
                const __m256i i_lo = _mm256_and_si256(pk, mask0F);
                const __m256i i_hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F);
                __m256i lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lps[0] + off));
                u0_lo = _mm256_adds_epu8(u0_lo, _mm256_shuffle_epi8(lu, i_lo));
                u0_hi = _mm256_adds_epu8(u0_hi, _mm256_shuffle_epi8(lu, i_hi));
                lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lps[1] + off));
                u1_lo = _mm256_adds_epu8(u1_lo, _mm256_shuffle_epi8(lu, i_lo));
                u1_hi = _mm256_adds_epu8(u1_hi, _mm256_shuffle_epi8(lu, i_hi));
                lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lps[2] + off));
                u2_lo = _mm256_adds_epu8(u2_lo, _mm256_shuffle_epi8(lu, i_lo));
                u2_hi = _mm256_adds_epu8(u2_hi, _mm256_shuffle_epi8(lu, i_hi));
                lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lps[3] + off));
                u3_lo = _mm256_adds_epu8(u3_lo, _mm256_shuffle_epi8(lu, i_lo));
                u3_hi = _mm256_adds_epu8(u3_hi, _mm256_shuffle_epi8(lu, i_hi));
            }
            const bool do_ee = any_chk && ((p & 7) == 0) && (p + 1 < planes);
#if !defined(__AVX512F__)
            auto fold_to = [&](int idx, __m256i u) __attribute__((always_inline)) {
                __m256i acc = _mm256_load_si256(reinterpret_cast<const __m256i*>(t_mem[idx]));
                gpq4_fold256_u8_to_u16(acc, u);
                _mm256_store_si256(reinterpret_cast<__m256i*>(t_mem[idx]), acc);
                return acc;
            };
            t[0] = fold_to(0, u0_lo);
            t[1] = fold_to(1, u0_hi);
            t[2] = fold_to(2, u1_lo);
            t[3] = fold_to(3, u1_hi);
            t[4] = fold_to(4, u2_lo);
            t[5] = fold_to(5, u2_hi);
            t[6] = fold_to(6, u3_lo);
            t[7] = fold_to(7, u3_hi);
#else
            gpq4_fold256_u8_to_u16(t[0], u0_lo);
            gpq4_fold256_u8_to_u16(t[1], u0_hi);
            gpq4_fold256_u8_to_u16(t[2], u1_lo);
            gpq4_fold256_u8_to_u16(t[3], u1_hi);
            gpq4_fold256_u8_to_u16(t[4], u2_lo);
            gpq4_fold256_u8_to_u16(t[5], u2_hi);
            gpq4_fold256_u8_to_u16(t[6], u3_lo);
            gpq4_fold256_u8_to_u16(t[7], u3_hi);
#endif
            if (do_ee && check_ee(p)) return;
        }
        if (planes == 0) {
            for (int i = 0; i < 8; ++i) t[i] = _mm256_setzero_si256();
        }
    }
    a0_lo = t[0];
    a0_hi = t[1];
    a1_lo = t[2];
    a1_hi = t[3];
    a2_lo = t[4];
    a2_hi = t[5];
    a3_lo = t[6];
    a3_hi = t[7];
    surv0 = gpq4_cmp_mask32(t[0], t[1], _mm256_set1_epi16(eps0), valid_mask32);
    surv1 = gpq4_cmp_mask32(t[2], t[3], _mm256_set1_epi16(eps1), valid_mask32);
    surv2 = gpq4_cmp_mask32(t[4], t[5], _mm256_set1_epi16(eps2), valid_mask32);
    surv3 = gpq4_cmp_mask32(t[6], t[7], _mm256_set1_epi16(eps3), valid_mask32);
}

#if defined(__AVX512BW__)
// Fold four 128-bit uint8 lanes of a ZMM register into a YMM of 16 uint16 lanes (6 ops vs 11).
__attribute__((always_inline)) inline void gpq4_fold512_u8_to_u16(__m256i& t, __m512i u) {
    const __m512i lo = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(u));
    const __m512i hi = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(u, 1));
    const __m512i s = _mm512_adds_epu16(lo, hi);
    t = _mm256_adds_epu16(t, _mm256_adds_epu16(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1)));
}

template <int QChunk>
inline __attribute__((always_inline)) uint32_t gpq4_finish_block32_q_avx512(const uint8_t* __restrict block32,
                                                                            const uint8_t* __restrict lp, int p,
                                                                            int planes, __m256i veps_q,
                                                                            uint32_t valid_mask32, __m256i& acc16_lo,
                                                                            __m256i& acc16_hi) {
    const __m512i mask0F5 = _mm512_set1_epi8(0x0f);
    const __m256i mask0F2 = _mm256_set1_epi8(0x0f);
    for (; p < planes;) {
        const int pe = std::min(planes, p + std::min(2 * QChunk, 16));
        __m512i accu8_lo = _mm512_setzero_si512();
        __m512i accu8_hi = _mm512_setzero_si512();
        for (; p + 1 < pe; p += 2) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m512i lookup = _mm512_loadu_si512(reinterpret_cast<const void*>(lp + off));
            const __m512i packed = _mm512_loadu_si512(reinterpret_cast<const void*>(block32 + off));
            accu8_lo = _mm512_adds_epu8(accu8_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(packed, mask0F5)));
            accu8_hi = _mm512_adds_epu8(
                accu8_hi, _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask0F5)));
        }
        gpq4_fold512_u8_to_u16(acc16_lo, accu8_lo);
        gpq4_fold512_u8_to_u16(acc16_hi, accu8_hi);
        if (p < pe) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + off));
            const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block32 + off));
            gpq4_fold256_u8_to_u16(acc16_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(packed, mask0F2)));
            gpq4_fold256_u8_to_u16(
                acc16_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F2)));
            ++p;
        }
        if ((p & (QChunk >= 8 ? 15 : 7)) == 0 && p + 1 < planes) {
            if (gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32) == 0u) return 0u;
        }
    }
    return gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32);
}

// AVX-512BW 1-pass 32-vector FastScan: processes 2 planes per iteration across all 4 128-bit lanes
// of a ZMM register (each lane accumulates at most QChunk values <= max_q -> no uint8 overflow),
// then folds the 4 lanes + any trailing single plane into 16x uint16 accumulators.
template <int QChunk>
inline __attribute__((always_inline)) uint32_t gpq4_scan_block32_q_avx512(const uint8_t* __restrict block32,
                                                                          const RoutingPQLUT& lut, const __m256i veps_q,
                                                                          uint32_t valid_mask32, __m256i& acc_lo_out,
                                                                          __m256i& acc_hi_out) {
    const int planes = (lut.M + 1) / 2;
    const uint8_t* lp = lut.planes.data();
    const __m512i mask0F5 = _mm512_set1_epi8(0x0f);
    const __m256i mask0F2 = _mm256_set1_epi8(0x0f);
    const bool chk =
        (static_cast<uint32_t>(_mm256_cvtsi256_si32(veps_q)) != 0x7FFF7FFFu) && (planes >= gpq4_scan_ee_min_planes());
    __m256i acc16_lo = _mm256_setzero_si256();
    __m256i acc16_hi = _mm256_setzero_si256();
    for (int p = 0; p < planes;) {
        const int pe = std::min(planes, p + std::min(2 * QChunk, 16));
        __m512i accu8_lo = _mm512_setzero_si512();
        __m512i accu8_hi = _mm512_setzero_si512();
        for (; p + 1 < pe; p += 2) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m512i lookup = _mm512_loadu_si512(reinterpret_cast<const void*>(lp + off));
            const __m512i packed = _mm512_loadu_si512(reinterpret_cast<const void*>(block32 + off));
            accu8_lo = _mm512_adds_epu8(accu8_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(packed, mask0F5)));
            accu8_hi = _mm512_adds_epu8(
                accu8_hi, _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask0F5)));
        }
        gpq4_fold512_u8_to_u16(acc16_lo, accu8_lo);
        gpq4_fold512_u8_to_u16(acc16_hi, accu8_hi);
        if (p < pe) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + off));
            const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block32 + off));
            gpq4_fold256_u8_to_u16(acc16_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(packed, mask0F2)));
            gpq4_fold256_u8_to_u16(
                acc16_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F2)));
            ++p;
        }
        if (chk && (p & (QChunk >= 8 ? 15 : 7)) == 0 && p + 1 < planes) {
            if (gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32) == 0u) {
                acc_lo_out = acc16_lo;
                acc_hi_out = acc16_hi;
                return 0u;
            }
        }
    }
    acc_lo_out = acc16_lo;
    acc_hi_out = acc16_hi;
    return gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32);
}

template <int QChunk>
inline __attribute__((always_inline)) void gpq4_scan_2block32_q_avx512(
    const uint8_t* __restrict b0, const uint8_t* __restrict b1, const RoutingPQLUT& lut, int16_t eps_q, uint32_t vm0,
    uint32_t vm1, uint32_t& surv0, uint32_t& surv1, __m256i& a0_lo, __m256i& a0_hi, __m256i& a1_lo, __m256i& a1_hi) {
    const int planes = (lut.M + 1) / 2;
    const uint8_t* lp = lut.planes.data();
    const __m512i mask0F5 = _mm512_set1_epi8(0x0f);
    const __m256i mask0F2 = _mm256_set1_epi8(0x0f);
    const __m256i veps_q = _mm256_set1_epi16(eps_q);
    const bool chk = (eps_q < 32767) && (planes >= gpq4_scan_ee_min_planes());
    __m256i t0_lo = _mm256_setzero_si256(), t0_hi = _mm256_setzero_si256();
    __m256i t1_lo = _mm256_setzero_si256(), t1_hi = _mm256_setzero_si256();
    for (int p = 0; p < planes;) {
        const int pe = std::min(planes, p + std::min(2 * QChunk, 16));
        __m512i u0_lo = _mm512_setzero_si512(), u0_hi = _mm512_setzero_si512();
        __m512i u1_lo = _mm512_setzero_si512(), u1_hi = _mm512_setzero_si512();
        for (; p + 1 < pe; p += 2) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m512i lookup = _mm512_loadu_si512(reinterpret_cast<const void*>(lp + off));
            const __m512i pk0 = _mm512_loadu_si512(reinterpret_cast<const void*>(b0 + off));
            const __m512i pk1 = _mm512_loadu_si512(reinterpret_cast<const void*>(b1 + off));
            u0_lo = _mm512_adds_epu8(u0_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(pk0, mask0F5)));
            u0_hi = _mm512_adds_epu8(u0_hi,
                                     _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(pk0, 4), mask0F5)));
            u1_lo = _mm512_adds_epu8(u1_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(pk1, mask0F5)));
            u1_hi = _mm512_adds_epu8(u1_hi,
                                     _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(pk1, 4), mask0F5)));
        }
        gpq4_fold512_u8_to_u16(t0_lo, u0_lo);
        gpq4_fold512_u8_to_u16(t0_hi, u0_hi);
        gpq4_fold512_u8_to_u16(t1_lo, u1_lo);
        gpq4_fold512_u8_to_u16(t1_hi, u1_hi);
        if (p < pe) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + off));
            const __m256i pk0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            const __m256i pk1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + off));
            gpq4_fold256_u8_to_u16(t0_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk0, mask0F2)));
            gpq4_fold256_u8_to_u16(t0_hi,
                                   _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask0F2)));
            gpq4_fold256_u8_to_u16(t1_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk1, mask0F2)));
            gpq4_fold256_u8_to_u16(t1_hi,
                                   _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk1, 4), mask0F2)));
            ++p;
        }
        if (chk && (p & (QChunk >= 8 ? 15 : 7)) == 0 && p + 1 < planes) {
            const uint32_t s0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps_q, vm0);
            const uint32_t s1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps_q, vm1);
            if ((s0 | s1) == 0u) {
                surv0 = 0u;
                surv1 = 0u;
                a0_lo = t0_lo;
                a0_hi = t0_hi;
                a1_lo = t1_lo;
                a1_hi = t1_hi;
                return;
            }
            if (s0 == 0u) {
                surv0 = 0u;
                a0_lo = t0_lo;
                a0_hi = t0_hi;
                surv1 = gpq4_finish_block32_q_avx512<QChunk>(b1, lp, p, planes, veps_q, vm1, t1_lo, t1_hi);
                a1_lo = t1_lo;
                a1_hi = t1_hi;
                return;
            }
            if (s1 == 0u) {
                surv1 = 0u;
                a1_lo = t1_lo;
                a1_hi = t1_hi;
                surv0 = gpq4_finish_block32_q_avx512<QChunk>(b0, lp, p, planes, veps_q, vm0, t0_lo, t0_hi);
                a0_lo = t0_lo;
                a0_hi = t0_hi;
                return;
            }
        }
    }
    a0_lo = t0_lo;
    a0_hi = t0_hi;
    a1_lo = t1_lo;
    a1_hi = t1_hi;
    surv0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps_q, vm0);
    surv1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps_q, vm1);
}

template <int QChunk>
inline __attribute__((always_inline)) void gpq4_scan_4block32_q_avx512(
    const uint8_t* __restrict b0, const uint8_t* __restrict b1, const uint8_t* __restrict b2,
    const uint8_t* __restrict b3, const RoutingPQLUT& lut, int16_t eps_q, uint32_t vm0, uint32_t vm1, uint32_t vm2,
    uint32_t vm3, uint32_t& surv0, uint32_t& surv1, uint32_t& surv2, uint32_t& surv3, __m256i& a0_lo, __m256i& a0_hi,
    __m256i& a1_lo, __m256i& a1_hi, __m256i& a2_lo, __m256i& a2_hi, __m256i& a3_lo, __m256i& a3_hi) {
    const int planes = (lut.M + 1) / 2;
    const uint8_t* lp = lut.planes.data();
    const __m512i mask0F5 = _mm512_set1_epi8(0x0f);
    const __m256i mask0F2 = _mm256_set1_epi8(0x0f);
    const __m256i veps_q = _mm256_set1_epi16(eps_q);
    const bool chk = (eps_q < 32767) && (planes >= gpq4_scan_ee_min_planes());
    __m256i t0_lo = _mm256_setzero_si256(), t0_hi = _mm256_setzero_si256();
    __m256i t1_lo = _mm256_setzero_si256(), t1_hi = _mm256_setzero_si256();
    __m256i t2_lo = _mm256_setzero_si256(), t2_hi = _mm256_setzero_si256();
    __m256i t3_lo = _mm256_setzero_si256(), t3_hi = _mm256_setzero_si256();
    for (int p = 0; p < planes;) {
        const int pe = std::min(planes, p + std::min(2 * QChunk, 16));
        __m512i u0_lo = _mm512_setzero_si512(), u0_hi = _mm512_setzero_si512();
        __m512i u1_lo = _mm512_setzero_si512(), u1_hi = _mm512_setzero_si512();
        __m512i u2_lo = _mm512_setzero_si512(), u2_hi = _mm512_setzero_si512();
        __m512i u3_lo = _mm512_setzero_si512(), u3_hi = _mm512_setzero_si512();
        for (; p + 1 < pe; p += 2) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m512i lookup = _mm512_loadu_si512(reinterpret_cast<const void*>(lp + off));
            {
                const __m512i pk = _mm512_loadu_si512(reinterpret_cast<const void*>(b0 + off));
                u0_lo = _mm512_adds_epu8(u0_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(pk, mask0F5)));
                u0_hi = _mm512_adds_epu8(
                    u0_hi, _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0F5)));
            }
            {
                const __m512i pk = _mm512_loadu_si512(reinterpret_cast<const void*>(b1 + off));
                u1_lo = _mm512_adds_epu8(u1_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(pk, mask0F5)));
                u1_hi = _mm512_adds_epu8(
                    u1_hi, _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0F5)));
            }
            {
                const __m512i pk = _mm512_loadu_si512(reinterpret_cast<const void*>(b2 + off));
                u2_lo = _mm512_adds_epu8(u2_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(pk, mask0F5)));
                u2_hi = _mm512_adds_epu8(
                    u2_hi, _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0F5)));
            }
            {
                const __m512i pk = _mm512_loadu_si512(reinterpret_cast<const void*>(b3 + off));
                u3_lo = _mm512_adds_epu8(u3_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(pk, mask0F5)));
                u3_hi = _mm512_adds_epu8(
                    u3_hi, _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0F5)));
            }
        }
        gpq4_fold512_u8_to_u16(t0_lo, u0_lo);
        gpq4_fold512_u8_to_u16(t0_hi, u0_hi);
        gpq4_fold512_u8_to_u16(t1_lo, u1_lo);
        gpq4_fold512_u8_to_u16(t1_hi, u1_hi);
        gpq4_fold512_u8_to_u16(t2_lo, u2_lo);
        gpq4_fold512_u8_to_u16(t2_hi, u2_hi);
        gpq4_fold512_u8_to_u16(t3_lo, u3_lo);
        gpq4_fold512_u8_to_u16(t3_hi, u3_hi);
        if (p < pe) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + off));
            {
                const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
                gpq4_fold256_u8_to_u16(t0_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk, mask0F2)));
                gpq4_fold256_u8_to_u16(
                    t0_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F2)));
            }
            {
                const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + off));
                gpq4_fold256_u8_to_u16(t1_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk, mask0F2)));
                gpq4_fold256_u8_to_u16(
                    t1_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F2)));
            }
            {
                const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + off));
                gpq4_fold256_u8_to_u16(t2_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk, mask0F2)));
                gpq4_fold256_u8_to_u16(
                    t2_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F2)));
            }
            {
                const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + off));
                gpq4_fold256_u8_to_u16(t3_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk, mask0F2)));
                gpq4_fold256_u8_to_u16(
                    t3_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F2)));
            }
            ++p;
        }
        if (chk && (p & (QChunk >= 8 ? 15 : 7)) == 0 && p + 1 < planes) {
            const uint32_t s0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps_q, vm0);
            const uint32_t s1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps_q, vm1);
            const uint32_t s2 = gpq4_cmp_mask32(t2_lo, t2_hi, veps_q, vm2);
            const uint32_t s3 = gpq4_cmp_mask32(t3_lo, t3_hi, veps_q, vm3);
            if (!(s0 && s1 && s2 && s3)) {
                surv0 = s0 ? gpq4_finish_block32_q_avx512<QChunk>(b0, lp, p, planes, veps_q, vm0, t0_lo, t0_hi) : 0u;
                surv1 = s1 ? gpq4_finish_block32_q_avx512<QChunk>(b1, lp, p, planes, veps_q, vm1, t1_lo, t1_hi) : 0u;
                surv2 = s2 ? gpq4_finish_block32_q_avx512<QChunk>(b2, lp, p, planes, veps_q, vm2, t2_lo, t2_hi) : 0u;
                surv3 = s3 ? gpq4_finish_block32_q_avx512<QChunk>(b3, lp, p, planes, veps_q, vm3, t3_lo, t3_hi) : 0u;
                a0_lo = t0_lo;
                a0_hi = t0_hi;
                a1_lo = t1_lo;
                a1_hi = t1_hi;
                a2_lo = t2_lo;
                a2_hi = t2_hi;
                a3_lo = t3_lo;
                a3_hi = t3_hi;
                return;
            }
        }
    }
    a0_lo = t0_lo;
    a0_hi = t0_hi;
    a1_lo = t1_lo;
    a1_hi = t1_hi;
    a2_lo = t2_lo;
    a2_hi = t2_hi;
    a3_lo = t3_lo;
    a3_hi = t3_hi;
    surv0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps_q, vm0);
    surv1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps_q, vm1);
    surv2 = gpq4_cmp_mask32(t2_lo, t2_hi, veps_q, vm2);
    surv3 = gpq4_cmp_mask32(t3_lo, t3_hi, veps_q, vm3);
}

template <int QChunk>
inline __attribute__((always_inline)) void gpq4_finish_block32_2q_avx512(
    const uint8_t* __restrict b0, const uint8_t* __restrict lp0, const uint8_t* __restrict lp1, int p, int planes,
    int16_t eps0, int16_t eps1, uint32_t valid_mask32, uint32_t& surv0, uint32_t& surv1, __m256i& t0_lo, __m256i& t0_hi,
    __m256i& t1_lo, __m256i& t1_hi) {
    const __m512i mask0F5 = _mm512_set1_epi8(0x0f);
    const __m256i mask0F2 = _mm256_set1_epi8(0x0f);
    const __m256i veps0 = _mm256_set1_epi16(eps0);
    const __m256i veps1 = _mm256_set1_epi16(eps1);
    const bool chk0 = (eps0 < 32767) && (planes >= gpq4_scan_ee_min_planes()),
               chk1 = (eps1 < 32767) && (planes >= gpq4_scan_ee_min_planes());
    for (; p < planes;) {
        const int pe = std::min(planes, p + std::min(2 * QChunk, 16));
        __m512i u0_lo = _mm512_setzero_si512(), u0_hi = _mm512_setzero_si512();
        __m512i u1_lo = _mm512_setzero_si512(), u1_hi = _mm512_setzero_si512();
        for (; p + 1 < pe; p += 2) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m512i pk = _mm512_loadu_si512(reinterpret_cast<const void*>(b0 + off));
            const __m512i i_lo = _mm512_and_si512(pk, mask0F5);
            const __m512i i_hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0F5);
            const __m512i lu0 = _mm512_loadu_si512(reinterpret_cast<const void*>(lp0 + off));
            const __m512i lu1 = _mm512_loadu_si512(reinterpret_cast<const void*>(lp1 + off));
            u0_lo = _mm512_adds_epu8(u0_lo, _mm512_shuffle_epi8(lu0, i_lo));
            u0_hi = _mm512_adds_epu8(u0_hi, _mm512_shuffle_epi8(lu0, i_hi));
            u1_lo = _mm512_adds_epu8(u1_lo, _mm512_shuffle_epi8(lu1, i_lo));
            u1_hi = _mm512_adds_epu8(u1_hi, _mm512_shuffle_epi8(lu1, i_hi));
        }
        gpq4_fold512_u8_to_u16(t0_lo, u0_lo);
        gpq4_fold512_u8_to_u16(t0_hi, u0_hi);
        gpq4_fold512_u8_to_u16(t1_lo, u1_lo);
        gpq4_fold512_u8_to_u16(t1_hi, u1_hi);
        if (p < pe) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            const __m256i i_lo = _mm256_and_si256(pk, mask0F2);
            const __m256i i_hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F2);
            const __m256i lu0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp0 + off));
            const __m256i lu1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp1 + off));
            gpq4_fold256_u8_to_u16(t0_lo, _mm256_shuffle_epi8(lu0, i_lo));
            gpq4_fold256_u8_to_u16(t0_hi, _mm256_shuffle_epi8(lu0, i_hi));
            gpq4_fold256_u8_to_u16(t1_lo, _mm256_shuffle_epi8(lu1, i_lo));
            gpq4_fold256_u8_to_u16(t1_hi, _mm256_shuffle_epi8(lu1, i_hi));
            ++p;
        }
        if ((chk0 || chk1) && (p & 7) == 0 && p + 1 < planes) {
            const uint32_t s0 = chk0 ? gpq4_cmp_mask32(t0_lo, t0_hi, veps0, valid_mask32) : valid_mask32;
            const uint32_t s1 = chk1 ? gpq4_cmp_mask32(t1_lo, t1_hi, veps1, valid_mask32) : valid_mask32;
            if ((s0 | s1) == 0u) {
                surv0 = 0u;
                surv1 = 0u;
                return;
            }
            if (s0 == 0u) {
                surv0 = 0u;
                surv1 = gpq4_finish_block32_q_avx512<QChunk>(b0, lp1, p, planes, veps1, valid_mask32, t1_lo, t1_hi);
                return;
            }
            if (s1 == 0u) {
                surv1 = 0u;
                surv0 = gpq4_finish_block32_q_avx512<QChunk>(b0, lp0, p, planes, veps0, valid_mask32, t0_lo, t0_hi);
                return;
            }
        }
    }
    surv0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps0, valid_mask32);
    surv1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps1, valid_mask32);
}

template <int QChunk>
inline __attribute__((always_inline)) void gpq4_scan_block32_2q_avx512(const uint8_t* __restrict b0,
                                                                       const RoutingPQLUT& lut0,
                                                                       const RoutingPQLUT& lut1, int16_t eps0,
                                                                       int16_t eps1, uint32_t valid_mask32,
                                                                       uint32_t& surv0, uint32_t& surv1, __m256i& a0_lo,
                                                                       __m256i& a0_hi, __m256i& a1_lo, __m256i& a1_hi) {
    a0_lo = _mm256_setzero_si256();
    a0_hi = _mm256_setzero_si256();
    a1_lo = _mm256_setzero_si256();
    a1_hi = _mm256_setzero_si256();
    gpq4_finish_block32_2q_avx512<QChunk>(b0, lut0.planes.data(), lut1.planes.data(), 0, (lut0.M + 1) / 2, eps0, eps1,
                                          valid_mask32, surv0, surv1, a0_lo, a0_hi, a1_lo, a1_hi);
}

// 1-pass 4-query shared-block continuation from p_start..planes with monotonic early exit & 0/1/2-query pruning.
template <int QChunk>
inline __attribute__((always_inline)) void gpq4_finish_block32_4q_avx512(
    const uint8_t* __restrict b0, const uint8_t* __restrict lp0, const uint8_t* __restrict lp1,
    const uint8_t* __restrict lp2, const uint8_t* __restrict lp3, int p, int planes, int16_t eps0, int16_t eps1,
    int16_t eps2, int16_t eps3, uint32_t valid_mask32, uint32_t& surv0, uint32_t& surv1, uint32_t& surv2,
    uint32_t& surv3, __m256i& t0_lo, __m256i& t0_hi, __m256i& t1_lo, __m256i& t1_hi, __m256i& t2_lo, __m256i& t2_hi,
    __m256i& t3_lo, __m256i& t3_hi) {
    const uint8_t* lps[4] = {lp0, lp1, lp2, lp3};
    const int16_t eps[4] = {eps0, eps1, eps2, eps3};
    const int min_ee = gpq4_scan_ee_min_planes();
    const bool chk0 = (eps0 < 32767) && (planes >= min_ee);
    const bool chk1 = (eps1 < 32767) && (planes >= min_ee);
    const bool chk2 = (eps2 < 32767) && (planes >= min_ee);
    const bool chk3 = (eps3 < 32767) && (planes >= min_ee);
    const bool any_chk = chk0 || chk1 || chk2 || chk3;
    const __m512i mask0F5 = _mm512_set1_epi8(0x0f);
    const __m256i mask0F2 = _mm256_set1_epi8(0x0f);
    for (; p < planes;) {
        const int pe = std::min(planes, p + std::min(2 * QChunk, 16));
        __m512i u0_lo = _mm512_setzero_si512(), u0_hi = _mm512_setzero_si512();
        __m512i u1_lo = _mm512_setzero_si512(), u1_hi = _mm512_setzero_si512();
        __m512i u2_lo = _mm512_setzero_si512(), u2_hi = _mm512_setzero_si512();
        __m512i u3_lo = _mm512_setzero_si512(), u3_hi = _mm512_setzero_si512();
        for (; p + 1 < pe; p += 2) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m512i pk = _mm512_loadu_si512(reinterpret_cast<const void*>(b0 + off));
            const __m512i i_lo = _mm512_and_si512(pk, mask0F5);
            const __m512i i_hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0F5);
            __m512i lu = _mm512_loadu_si512(reinterpret_cast<const void*>(lp0 + off));
            u0_lo = _mm512_adds_epu8(u0_lo, _mm512_shuffle_epi8(lu, i_lo));
            u0_hi = _mm512_adds_epu8(u0_hi, _mm512_shuffle_epi8(lu, i_hi));
            lu = _mm512_loadu_si512(reinterpret_cast<const void*>(lp1 + off));
            u1_lo = _mm512_adds_epu8(u1_lo, _mm512_shuffle_epi8(lu, i_lo));
            u1_hi = _mm512_adds_epu8(u1_hi, _mm512_shuffle_epi8(lu, i_hi));
            lu = _mm512_loadu_si512(reinterpret_cast<const void*>(lp2 + off));
            u2_lo = _mm512_adds_epu8(u2_lo, _mm512_shuffle_epi8(lu, i_lo));
            u2_hi = _mm512_adds_epu8(u2_hi, _mm512_shuffle_epi8(lu, i_hi));
            lu = _mm512_loadu_si512(reinterpret_cast<const void*>(lp3 + off));
            u3_lo = _mm512_adds_epu8(u3_lo, _mm512_shuffle_epi8(lu, i_lo));
            u3_hi = _mm512_adds_epu8(u3_hi, _mm512_shuffle_epi8(lu, i_hi));
        }
        gpq4_fold512_u8_to_u16(t0_lo, u0_lo);
        gpq4_fold512_u8_to_u16(t0_hi, u0_hi);
        gpq4_fold512_u8_to_u16(t1_lo, u1_lo);
        gpq4_fold512_u8_to_u16(t1_hi, u1_hi);
        gpq4_fold512_u8_to_u16(t2_lo, u2_lo);
        gpq4_fold512_u8_to_u16(t2_hi, u2_hi);
        gpq4_fold512_u8_to_u16(t3_lo, u3_lo);
        gpq4_fold512_u8_to_u16(t3_hi, u3_hi);
        if (p < pe) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            const __m256i i_lo = _mm256_and_si256(pk, mask0F2);
            const __m256i i_hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F2);
            __m256i lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp0 + off));
            gpq4_fold256_u8_to_u16(t0_lo, _mm256_shuffle_epi8(lu, i_lo));
            gpq4_fold256_u8_to_u16(t0_hi, _mm256_shuffle_epi8(lu, i_hi));
            lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp1 + off));
            gpq4_fold256_u8_to_u16(t1_lo, _mm256_shuffle_epi8(lu, i_lo));
            gpq4_fold256_u8_to_u16(t1_hi, _mm256_shuffle_epi8(lu, i_hi));
            lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp2 + off));
            gpq4_fold256_u8_to_u16(t2_lo, _mm256_shuffle_epi8(lu, i_lo));
            gpq4_fold256_u8_to_u16(t2_hi, _mm256_shuffle_epi8(lu, i_hi));
            lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp3 + off));
            gpq4_fold256_u8_to_u16(t3_lo, _mm256_shuffle_epi8(lu, i_lo));
            gpq4_fold256_u8_to_u16(t3_hi, _mm256_shuffle_epi8(lu, i_hi));
            ++p;
        }
        if (any_chk && (p & 7) == 0 && p + 1 < planes) {
            const uint32_t s[4] = {
                chk0 ? gpq4_cmp_mask32(t0_lo, t0_hi, _mm256_set1_epi16(eps0), valid_mask32) : valid_mask32,
                chk1 ? gpq4_cmp_mask32(t1_lo, t1_hi, _mm256_set1_epi16(eps1), valid_mask32) : valid_mask32,
                chk2 ? gpq4_cmp_mask32(t2_lo, t2_hi, _mm256_set1_epi16(eps2), valid_mask32) : valid_mask32,
                chk3 ? gpq4_cmp_mask32(t3_lo, t3_hi, _mm256_set1_epi16(eps3), valid_mask32) : valid_mask32};
            const unsigned alive = (s[0] ? 1u : 0u) | (s[1] ? 2u : 0u) | (s[2] ? 4u : 0u) | (s[3] ? 8u : 0u);
            const int n_alive = std::popcount(static_cast<unsigned>(alive));
            if (n_alive == 0) {
                surv0 = 0u;
                surv1 = 0u;
                surv2 = 0u;
                surv3 = 0u;
                return;
            }
            if (n_alive <= 2) {
                uint32_t* const sp[4] = {&surv0, &surv1, &surv2, &surv3};
                __m256i* const ap_lo[4] = {&t0_lo, &t1_lo, &t2_lo, &t3_lo};
                __m256i* const ap_hi[4] = {&t0_hi, &t1_hi, &t2_hi, &t3_hi};
                for (int q = 0; q < 4; ++q) {
                    if (!(alive & (1u << q))) *sp[q] = 0u;
                }
                if (n_alive == 1) {
                    const int q0 = std::countr_zero(static_cast<unsigned>(alive));
                    *sp[q0] = gpq4_finish_block32_q_avx512<QChunk>(b0, lps[q0], p, planes, _mm256_set1_epi16(eps[q0]),
                                                                   valid_mask32, *ap_lo[q0], *ap_hi[q0]);
                    return;
                }
                unsigned m = alive;
                const int q0 = std::countr_zero(static_cast<unsigned>(m));
                m &= m - 1;
                const int q1 = std::countr_zero(static_cast<unsigned>(m));
                gpq4_finish_block32_2q_avx512<QChunk>(b0, lps[q0], lps[q1], p, planes, eps[q0], eps[q1], valid_mask32,
                                                      *sp[q0], *sp[q1], *ap_lo[q0], *ap_hi[q0], *ap_lo[q1], *ap_hi[q1]);
                return;
            }
        }
    }
    surv0 = gpq4_cmp_mask32(t0_lo, t0_hi, _mm256_set1_epi16(eps0), valid_mask32);
    surv1 = gpq4_cmp_mask32(t1_lo, t1_hi, _mm256_set1_epi16(eps1), valid_mask32);
    surv2 = gpq4_cmp_mask32(t2_lo, t2_hi, _mm256_set1_epi16(eps2), valid_mask32);
    surv3 = gpq4_cmp_mask32(t3_lo, t3_hi, _mm256_set1_epi16(eps3), valid_mask32);
}

// 1-pass 4-query shared-block (1x32 vectors vs 4 queries): loads each 32B block plane
// pair ONCE and evaluates against lut0..lut3 with early termination & query pruning.
template <int QChunk>
inline __attribute__((always_inline)) void gpq4_scan_block32_4q_avx512(
    const uint8_t* __restrict b0, const RoutingPQLUT& lut0, const RoutingPQLUT& lut1, const RoutingPQLUT& lut2,
    const RoutingPQLUT& lut3, int16_t eps0, int16_t eps1, int16_t eps2, int16_t eps3, uint32_t valid_mask32,
    uint32_t& surv0, uint32_t& surv1, uint32_t& surv2, uint32_t& surv3, __m256i& a0_lo, __m256i& a0_hi, __m256i& a1_lo,
    __m256i& a1_hi, __m256i& a2_lo, __m256i& a2_hi, __m256i& a3_lo, __m256i& a3_hi) {
    a0_lo = _mm256_setzero_si256();
    a0_hi = _mm256_setzero_si256();
    a1_lo = _mm256_setzero_si256();
    a1_hi = _mm256_setzero_si256();
    a2_lo = _mm256_setzero_si256();
    a2_hi = _mm256_setzero_si256();
    a3_lo = _mm256_setzero_si256();
    a3_hi = _mm256_setzero_si256();
    gpq4_finish_block32_4q_avx512<QChunk>(b0, lut0.planes.data(), lut1.planes.data(), lut2.planes.data(),
                                          lut3.planes.data(), 0, (lut0.M + 1) / 2, eps0, eps1, eps2, eps3, valid_mask32,
                                          surv0, surv1, surv2, surv3, a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo,
                                          a3_hi);
}

// Cold early-exit continuation when <=4 of 8 queries survive at a mid-block plane check.
template <int QChunk>
__attribute__((noinline)) inline void gpq4_finish_alive_lt5_avx512(const uint8_t* __restrict b0,
                                                                   const uint8_t* const lps[8], int p, int planes,
                                                                   const int16_t eps[8], uint32_t valid_mask32,
                                                                   unsigned alive, const uint16_t acc_lo_mem[8][16],
                                                                   const uint16_t acc_hi_mem[8][16], uint32_t surv[8],
                                                                   __m256i a_lo[8], __m256i a_hi[8]) {
    int aq[4], ak = 0;
    for (int q = 0; q < 8; ++q) {
        if (alive & (1u << q)) {
            aq[ak++] = q;
            a_lo[q] = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_lo_mem[q]));
            a_hi[q] = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_hi_mem[q]));
        } else {
            surv[q] = 0u;
        }
    }
    if (ak == 1) {
        const int q0 = aq[0];
        surv[q0] = gpq4_finish_block32_q_avx512<QChunk>(b0, lps[q0], p, planes, _mm256_set1_epi16(eps[q0]),
                                                        valid_mask32, a_lo[q0], a_hi[q0]);
        return;
    }
    if (ak == 2) {
        const int q0 = aq[0], q1 = aq[1];
        gpq4_finish_block32_2q_avx512<QChunk>(b0, lps[q0], lps[q1], p, planes, eps[q0], eps[q1], valid_mask32, surv[q0],
                                              surv[q1], a_lo[q0], a_hi[q0], a_lo[q1], a_hi[q1]);
        return;
    }
    if (ak == 3) {
        const int q0 = aq[0], q1 = aq[1], q2 = aq[2];
        gpq4_finish_block32_2q_avx512<QChunk>(b0, lps[q0], lps[q1], p, planes, eps[q0], eps[q1], valid_mask32, surv[q0],
                                              surv[q1], a_lo[q0], a_hi[q0], a_lo[q1], a_hi[q1]);
        surv[q2] = gpq4_finish_block32_q_avx512<QChunk>(b0, lps[q2], p, planes, _mm256_set1_epi16(eps[q2]),
                                                        valid_mask32, a_lo[q2], a_hi[q2]);
        return;
    }
    const int q0 = aq[0], q1 = aq[1], q2 = aq[2], q3 = aq[3];
    gpq4_finish_block32_4q_avx512<QChunk>(b0, lps[q0], lps[q1], lps[q2], lps[q3], p, planes, eps[q0], eps[q1], eps[q2],
                                          eps[q3], valid_mask32, surv[q0], surv[q1], surv[q2], surv[q3], a_lo[q0],
                                          a_hi[q0], a_lo[q1], a_hi[q1], a_lo[q2], a_hi[q2], a_lo[q3], a_hi[q3]);
}

// 1-pass 8-query shared-block (1x32 vectors vs 8 queries): loads each 32B block plane
// pair ONCE and evaluates against 8 LUTs using 16 ZMM accumulators, with monotonic
// 8-plane early exit and active-query narrowing to 4Q/2Q/1Q when <= 4 queries survive.
template <int QChunk>
inline __attribute__((always_inline)) void gpq4_scan_block32_8q_avx512(const uint8_t* __restrict b0,
                                                                       const RoutingPQLUT* const luts[8],
                                                                       const int16_t eps[8], uint32_t valid_mask32,
                                                                       uint32_t surv[8], __m256i a_lo[8],
                                                                       __m256i a_hi[8]) {
    const int planes = (luts[0]->M + 1) / 2;
    const uint8_t* lps[8] = {luts[0]->planes.data(), luts[1]->planes.data(), luts[2]->planes.data(),
                             luts[3]->planes.data(), luts[4]->planes.data(), luts[5]->planes.data(),
                             luts[6]->planes.data(), luts[7]->planes.data()};
    const int min_ee = gpq4_scan_ee_min_planes();
    const __m512i mask0F5 = _mm512_set1_epi8(0x0f);
    const __m256i mask0F2 = _mm256_set1_epi8(0x0f);
    __m512i acc[8];
    for (int q = 0; q < 8; ++q) acc[q] = _mm512_setzero_si512();
    auto fold512_pair_zmm = [](__m512i& dst, __m512i u_lo, __m512i u_hi) __attribute__((always_inline)) {
        const __m512i slo = _mm512_adds_epu16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(u_lo)),
                                              _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(u_lo, 1)));
        const __m512i shi = _mm512_adds_epu16(_mm512_cvtepu8_epi16(_mm512_castsi512_si256(u_hi)),
                                              _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(u_hi, 1)));
        const __m512i lo_halves = _mm512_shuffle_i64x2(slo, shi, 0x44);
        const __m512i hi_halves = _mm512_shuffle_i64x2(slo, shi, 0xEE);
        dst = _mm512_adds_epu16(dst, _mm512_adds_epu16(lo_halves, hi_halves));
    };
    auto fold256_pair_zmm = [](__m512i& dst, __m256i v_lo, __m256i v_hi) __attribute__((always_inline)) {
        const __m512i plo = _mm512_cvtepu8_epi16(v_lo);
        const __m512i phi = _mm512_cvtepu8_epi16(v_hi);
        const __m256i vlo = _mm256_adds_epu16(_mm512_castsi512_si256(plo), _mm512_extracti64x4_epi64(plo, 1));
        const __m256i vhi = _mm256_adds_epu16(_mm512_castsi512_si256(phi), _mm512_extracti64x4_epi64(phi, 1));
        dst = _mm512_adds_epu16(dst, _mm512_inserti64x4(_mm512_castsi256_si512(vlo), vhi, 1));
    };
    for (int p = 0; p < planes;) {
        const int pe = std::min(planes, p + std::min(2 * QChunk, 16));
        __m512i u_lo[8], u_hi[8];
        for (int q = 0; q < 8; ++q) {
            u_lo[q] = _mm512_setzero_si512();
            u_hi[q] = _mm512_setzero_si512();
        }
        for (; p + 1 < pe; p += 2) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m512i pk = _mm512_loadu_si512(reinterpret_cast<const void*>(b0 + off));
            const __m512i i_lo = _mm512_and_si512(pk, mask0F5);
            const __m512i i_hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0F5);
            for (int q = 0; q < 8; ++q) {
                const __m512i lu = _mm512_loadu_si512(reinterpret_cast<const void*>(lps[q] + off));
                u_lo[q] = _mm512_adds_epu8(u_lo[q], _mm512_shuffle_epi8(lu, i_lo));
                u_hi[q] = _mm512_adds_epu8(u_hi[q], _mm512_shuffle_epi8(lu, i_hi));
            }
        }
        for (int q = 0; q < 8; ++q) fold512_pair_zmm(acc[q], u_lo[q], u_hi[q]);
        if (p < pe) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            const __m256i i_lo = _mm256_and_si256(pk, mask0F2);
            const __m256i i_hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F2);
            for (int q = 0; q < 8; ++q) {
                const __m256i lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lps[q] + off));
                fold256_pair_zmm(acc[q], _mm256_shuffle_epi8(lu, i_lo), _mm256_shuffle_epi8(lu, i_hi));
            }
            ++p;
        }
        if (planes >= min_ee && (p & (QChunk >= 8 ? 15 : 7)) == 0 && p + 1 < planes) {
            unsigned alive = 0u;
            for (int q = 0; q < 8; ++q) {
                if (eps[q] >= 32767) {
                    alive |= (1u << q);
                } else {
                    const uint32_t s =
                        (~static_cast<uint32_t>(_mm512_cmpgt_epi16_mask(acc[q], _mm512_set1_epi16(eps[q])))) &
                        valid_mask32;
                    if (s != 0u) alive |= (1u << q);
                }
            }
            const int n_alive = std::popcount(static_cast<unsigned>(alive));
            if (n_alive == 0) {
                for (int q = 0; q < 8; ++q) surv[q] = 0u;
                return;
            }
            if (n_alive <= 4) {
                alignas(32) uint16_t acc_lo_mem[8][16];
                alignas(32) uint16_t acc_hi_mem[8][16];
                for (int q = 0; q < 8; ++q) {
                    _mm256_store_si256(reinterpret_cast<__m256i*>(acc_lo_mem[q]), _mm512_castsi512_si256(acc[q]));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(acc_hi_mem[q]), _mm512_extracti64x4_epi64(acc[q], 1));
                }
                gpq4_finish_alive_lt5_avx512<QChunk>(b0, lps, p, planes, eps, valid_mask32, alive, acc_lo_mem,
                                                     acc_hi_mem, surv, a_lo, a_hi);
                return;
            }
        }
    }
    for (int q = 0; q < 8; ++q) {
        a_lo[q] = _mm512_castsi512_si256(acc[q]);
        a_hi[q] = _mm512_extracti64x4_epi64(acc[q], 1);
        surv[q] = (~static_cast<uint32_t>(_mm512_cmpgt_epi16_mask(acc[q], _mm512_set1_epi16(eps[q])))) & valid_mask32;
    }
}
#endif // __AVX512BW__

template <int QChunk>
inline __attribute__((always_inline)) uint32_t gpq4_scan_block32_q(const uint8_t* __restrict block32,
                                                                   const RoutingPQLUT& lut, const __m256i veps_q,
                                                                   uint32_t valid_mask32, __m256i& acc_lo_out,
                                                                   __m256i& acc_hi_out) {
#if defined(__AVX512BW__)
    return gpq4_scan_block32_q_avx512<QChunk>(block32, lut, veps_q, valid_mask32, acc_lo_out, acc_hi_out);
#else
    return gpq4_scan_block32_q_avx2<QChunk>(block32, lut, veps_q, valid_mask32, acc_lo_out, acc_hi_out);
#endif
}

template <int QChunk>
inline __attribute__((always_inline)) void gpq4_scan_2block32_q(const uint8_t* __restrict b0,
                                                                const uint8_t* __restrict b1, const RoutingPQLUT& lut,
                                                                int16_t eps_q, uint32_t vm0, uint32_t vm1,
                                                                uint32_t& surv0, uint32_t& surv1, __m256i& a0_lo,
                                                                __m256i& a0_hi, __m256i& a1_lo, __m256i& a1_hi) {
#if defined(__AVX512BW__)
    gpq4_scan_2block32_q_avx512<QChunk>(b0, b1, lut, eps_q, vm0, vm1, surv0, surv1, a0_lo, a0_hi, a1_lo, a1_hi);
#else
    gpq4_scan_2block32_q_avx2<QChunk>(b0, b1, lut, eps_q, vm0, vm1, surv0, surv1, a0_lo, a0_hi, a1_lo, a1_hi);
#endif
}

template <int QChunk>
inline __attribute__((always_inline)) void gpq4_scan_block32_2q(const uint8_t* __restrict b0, const RoutingPQLUT& lut0,
                                                                const RoutingPQLUT& lut1, int16_t eps0, int16_t eps1,
                                                                uint32_t valid_mask32, uint32_t& surv0, uint32_t& surv1,
                                                                __m256i& a0_lo, __m256i& a0_hi, __m256i& a1_lo,
                                                                __m256i& a1_hi) {
#if defined(__AVX512BW__)
    gpq4_scan_block32_2q_avx512<QChunk>(b0, lut0, lut1, eps0, eps1, valid_mask32, surv0, surv1, a0_lo, a0_hi, a1_lo,
                                        a1_hi);
#else
    gpq4_scan_block32_2q_avx2<QChunk>(b0, lut0, lut1, eps0, eps1, valid_mask32, surv0, surv1, a0_lo, a0_hi, a1_lo,
                                      a1_hi);
#endif
}

template <int QChunk>
inline __attribute__((always_inline)) void gpq4_scan_block32_4q(
    const uint8_t* __restrict b0, const RoutingPQLUT& lut0, const RoutingPQLUT& lut1, const RoutingPQLUT& lut2,
    const RoutingPQLUT& lut3, int16_t eps0, int16_t eps1, int16_t eps2, int16_t eps3, uint32_t valid_mask32,
    uint32_t& surv0, uint32_t& surv1, uint32_t& surv2, uint32_t& surv3, __m256i& a0_lo, __m256i& a0_hi, __m256i& a1_lo,
    __m256i& a1_hi, __m256i& a2_lo, __m256i& a2_hi, __m256i& a3_lo, __m256i& a3_hi) {
#if defined(__AVX512BW__)
    gpq4_scan_block32_4q_avx512<QChunk>(b0, lut0, lut1, lut2, lut3, eps0, eps1, eps2, eps3, valid_mask32, surv0, surv1,
                                        surv2, surv3, a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi);
#else
    gpq4_scan_block32_4q_avx2<QChunk>(b0, lut0, lut1, lut2, lut3, eps0, eps1, eps2, eps3, valid_mask32, surv0, surv1,
                                      surv2, surv3, a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi);
#endif
}

template <int QChunk>
inline __attribute__((always_inline)) void gpq4_scan_block32_8q(const uint8_t* __restrict b0,
                                                                const RoutingPQLUT* const* luts, const int16_t* eps,
                                                                uint32_t valid_mask32, uint32_t* surv, __m256i* a_lo,
                                                                __m256i* a_hi) {
#if defined(__AVX512BW__)
    gpq4_scan_block32_8q_avx512<QChunk>(b0, luts, eps, valid_mask32, surv, a_lo, a_hi);
#else
    gpq4_scan_block32_4q_avx2<QChunk>(b0, *luts[0], *luts[1], *luts[2], *luts[3], eps[0], eps[1], eps[2], eps[3],
                                      valid_mask32, surv[0], surv[1], surv[2], surv[3], a_lo[0], a_hi[0], a_lo[1],
                                      a_hi[1], a_lo[2], a_hi[2], a_lo[3], a_hi[3]);
    gpq4_scan_block32_4q_avx2<QChunk>(b0, *luts[4], *luts[5], *luts[6], *luts[7], eps[4], eps[5], eps[6], eps[7],
                                      valid_mask32, surv[4], surv[5], surv[6], surv[7], a_lo[4], a_hi[4], a_lo[5],
                                      a_hi[5], a_lo[6], a_hi[6], a_lo[7], a_hi[7]);
#endif
}
#endif // __AVX2__

inline uint32_t gpq4_scan_block32_q_scalar(const uint8_t* block32, const RoutingPQLUT& lut, int16_t eps_q,
                                           uint32_t valid_mask32, uint16_t* out_acc) {
    gpq4_batch32_i16_scalar(block32, lut, out_acc);
    uint32_t surv = 0;
    for (int n = 0; n < 32; ++n) {
        if (((valid_mask32 >> n) & 1u) && static_cast<int16_t>(out_acc[n]) <= eps_q) surv |= (1u << n);
    }
    return surv;
}

// Transpose codebook from [M][K][D_sub] to [M][D_sub][K] for contiguous centroid broadcasting.
inline void build_routing_pq_codebook_T(const float* cb, int M, int K, int D_sub, float* cb_T) {
    for (int sub = 0; sub < M; ++sub)
        for (int d = 0; d < D_sub; ++d)
            for (int code = 0; code < K; ++code) cb_T[(sub * D_sub + d) * K + code] = cb[(sub * K + code) * D_sub + d];
}

} // namespace ArcFlare
