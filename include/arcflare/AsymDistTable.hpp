// include/arcflare/AsymDistTable.h
// ADC table construction and query-state management for ArcFlare's multi-tier index.
//
// The per-query ADC pipeline (one entry per active centroid):
//   1. compute_residual_and_tier1: r = q_rot − centroid; encode as int8 + compute q_sum.
//   2. Tier-1 distance: tier1_adc_fast_d(q_int8, x.tier1, q_sum, D)
//      Full distance: ||r_q||² + ||r_x||² − 2·q_norm·x_norm·RABITQ_SCALE·adc/(127·√D)
//   3. Tier-2 LUT (optional): build_tier2_lut_fast_m then tier2_adc_pq_m per vector.
//
// AsymDistQueryState holds all per-centroid query data; rebuilt when centroid changes.
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__AVX__)
#  include <immintrin.h>
#endif
#if defined(__ARM_NEON)
#  include <arm_neon.h>
#endif

namespace ArcFlare {

// Per-cluster query state for ADC. Rebuilt each time the beam search enters a new cluster.
struct AsymDistQueryState {
    std::vector<int8_t> q_int8;  // round((q_rot−centroid) · 127/||q_rot−centroid||₂): unit-norm int8 residual
    float   q_norm_sq = 0.f;     // ||q_rot − centroid||² (the q² term in the ADC distance formula)
    float   q_norm    = 0.f;     // √q_norm_sq (precomputed to avoid repeated sqrt at search time)
    int32_t q_sum     = 0;       // Σᵢ q_int8[i]: bias correction for tier1_adc_vnni/avx2 identity

    explicit AsymDistQueryState(int D = 128) : q_int8(D, 0) {}

    int8_t*       data()       { return q_int8.data(); }
    const int8_t* data() const { return q_int8.data(); }
    int dim() const { return (int)q_int8.size(); }
};

// Compute query residual r = x − centroid and produce the int8 encoding in one fused pass.
//
// Outputs:
//   out_residual: r[i] = x[i] − centroid[i] for i in [0,D). Used by build_tier2_lut_fast_m.
//   out_norm_sq:  ||r||² = Σ r[i]². The q_norm² term in the tier-1 ADC distance formula.
//   out_q_int8:   round(r · 127/||r||₂), clamped to [−127, 127]. Unit-norm residual at int8.
//                 Scale 127/||r||₂ maximizes int8 resolution while preserving unit-norm semantics.
//   out_q_sum:    Σᵢ out_q_int8[i]. Required for the 2·sum_pos − q_sum bias correction in
//                 tier1_adc_vnni and tier1_adc_avx2.
//
// Fusing residual computation, norm accumulation, and int8 encoding into one loop avoids
// three separate passes over D float values (important for D=128, which fits in L1 cache).
inline void compute_residual_and_tier1(
    const float* __restrict__ x,
    const float* __restrict__ centroid,
    int D,
    float*   __restrict__ out_residual,
    float&   out_norm_sq,
    int8_t*  __restrict__ out_q_int8,
    int32_t& out_q_sum
) {
#if defined(__AVX512F__)
    __m512 norm_acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        __m512 vc = _mm512_loadu_ps(centroid + i);
        __m512 r  = _mm512_sub_ps(vx, vc);
        _mm512_storeu_ps(out_residual + i, r);
        norm_acc = _mm512_fmadd_ps(r, r, norm_acc);
    }
    float norm_sq = _mm512_reduce_add_ps(norm_acc);
    { // AVX2 8-wide tail for norm
      __m256 t8 = _mm256_setzero_ps();
      for (; i + 8 <= D; i += 8) {
          __m256 vx8 = _mm256_loadu_ps(x + i);
          __m256 vc8 = _mm256_loadu_ps(centroid + i);
          __m256 r8  = _mm256_sub_ps(vx8, vc8);
          _mm256_storeu_ps(out_residual + i, r8);
          t8 = _mm256_fmadd_ps(r8, r8, t8);
      }
      __m128 lo = _mm256_castps256_ps128(t8), hi = _mm256_extractf128_ps(t8, 1);
      __m128 r = _mm_add_ps(lo, hi);
      r = _mm_add_ps(r, _mm_movehl_ps(r, r));
      norm_sq += _mm_cvtss_f32(_mm_add_ss(r, _mm_shuffle_ps(r, r, 1)));
    }
    for (; i < D; ++i) { // scalar remainder
        float r = x[i] - centroid[i];
        out_residual[i] = r;
        norm_sq += r * r;
    }
    out_norm_sq = norm_sq;

    const float scale = (norm_sq > 1e-10f) ? 127.f / sqrtf(norm_sq) : 0.f;
    const __m512 scale16 = _mm512_set1_ps(scale);
    const __m512i hi32   = _mm512_set1_epi32(127);
    const __m512i lo32   = _mm512_set1_epi32(-127);

    __m512i qsum_acc = _mm512_setzero_epi32();
    i = 0;
    for (; i + 16 <= D; i += 16) {
        __m512  r  = _mm512_loadu_ps(out_residual + i);
        __m512  v  = _mm512_mul_ps(r, scale16);
        const __m512  half     = _mm512_set1_ps(0.5f);
        const __m512  neg_half = _mm512_set1_ps(-0.5f);
        __mmask16 pos_mask = _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_GE_OQ);
        __m512 offset = _mm512_mask_blend_ps(pos_mask, neg_half, half);
        __m512i vi = _mm512_cvttps_epi32(_mm512_add_ps(v, offset));
        vi = _mm512_max_epi32(_mm512_min_epi32(vi, hi32), lo32);
        qsum_acc = _mm512_add_epi32(qsum_acc, vi);
        __m128i vi8 = _mm512_cvtsepi32_epi8(vi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_q_int8 + i), vi8);
    }
    int32_t qsum = _mm512_reduce_add_epi32(qsum_acc);
    { // AVX2 8-wide tail for int8 encoding
      const __m256  scale8    = _mm256_set1_ps(scale);
      const __m256  pos_half8 = _mm256_set1_ps(0.5f);
      const __m256  neg_half8 = _mm256_set1_ps(-0.5f);
      const __m256  zero8     = _mm256_setzero_ps();
      const __m256i hi32_8    = _mm256_set1_epi32(127);
      const __m256i lo32_8    = _mm256_set1_epi32(-127);
      __m256i qsum_acc8 = _mm256_setzero_si256();
      for (; i + 8 <= D; i += 8) {
          __m256 v  = _mm256_mul_ps(_mm256_loadu_ps(out_residual + i), scale8);
          __m256 o  = _mm256_blendv_ps(neg_half8, pos_half8, _mm256_cmp_ps(v, zero8, _CMP_GE_OQ));
          __m256i vi8 = _mm256_cvttps_epi32(_mm256_add_ps(v, o));
          vi8 = _mm256_max_epi32(_mm256_min_epi32(vi8, hi32_8), lo32_8);
          qsum_acc8 = _mm256_add_epi32(qsum_acc8, vi8);
          __m256i ab  = _mm256_packs_epi32(vi8, _mm256_setzero_si256());
          ab = _mm256_permute4x64_epi64(ab, 0xD8);
          __m256i b8  = _mm256_packs_epi16(ab, _mm256_setzero_si256());
          _mm_storel_epi64((__m128i*)(out_q_int8 + i), _mm256_castsi256_si128(b8));
      }
      __m128i qlo = _mm256_castsi256_si128(qsum_acc8);
      __m128i qhi = _mm256_extracti128_si256(qsum_acc8, 1);
      __m128i qs  = _mm_add_epi32(qlo, qhi);
      qs = _mm_add_epi32(qs, _mm_shuffle_epi32(qs, 0x4E));
      qs = _mm_add_epi32(qs, _mm_shuffle_epi32(qs, 0xB1));
      qsum += _mm_cvtsi128_si32(qs);
    }
    for (; i < D; ++i) { // scalar remainder
        float v  = out_residual[i] * scale;
        int   vi = (int)(v + (v >= 0.f ? 0.5f : -0.5f));
        int8_t qv = (int8_t)(vi < -127 ? -127 : vi > 127 ? 127 : vi);
        out_q_int8[i] = qv;
        qsum += qv;
    }
    out_q_sum = qsum;

#elif defined(__AVX2__)
    __m256 norm_acc0 = _mm256_setzero_ps();
    __m256 norm_acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        __m256 vx0 = _mm256_loadu_ps(x + i);
        __m256 vc0 = _mm256_loadu_ps(centroid + i);
        __m256 r0  = _mm256_sub_ps(vx0, vc0);
        _mm256_storeu_ps(out_residual + i, r0);
        norm_acc0 = _mm256_fmadd_ps(r0, r0, norm_acc0);

        __m256 vx1 = _mm256_loadu_ps(x + i + 8);
        __m256 vc1 = _mm256_loadu_ps(centroid + i + 8);
        __m256 r1  = _mm256_sub_ps(vx1, vc1);
        _mm256_storeu_ps(out_residual + i + 8, r1);
        norm_acc1 = _mm256_fmadd_ps(r1, r1, norm_acc1);
    }
    for (; i + 8 <= D; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vc = _mm256_loadu_ps(centroid + i);
        __m256 r  = _mm256_sub_ps(vx, vc);
        _mm256_storeu_ps(out_residual + i, r);
        norm_acc0 = _mm256_fmadd_ps(r, r, norm_acc0);
    }

    __m256 norm_acc = _mm256_add_ps(norm_acc0, norm_acc1);
    __m128 lo  = _mm256_castps256_ps128(norm_acc);
    __m128 hi  = _mm256_extractf128_ps(norm_acc, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    float norm_sq = _mm_cvtss_f32(sum);
    for (; i < D; ++i) {
        float r = x[i] - centroid[i];
        out_residual[i] = r;
        norm_sq += r * r;
    }
    out_norm_sq = norm_sq;

    const float scale = (norm_sq > 1e-10f) ? 127.f / sqrtf(norm_sq) : 0.f;
    const __m256  scale8 = _mm256_set1_ps(scale);
    const __m256  pos_half = _mm256_set1_ps(0.5f);
    const __m256  neg_half = _mm256_set1_ps(-0.5f);
    const __m256  zero8    = _mm256_setzero_ps();
    const __m256i hi32 = _mm256_set1_epi32(127);
    const __m256i lo32 = _mm256_set1_epi32(-127);

    __m256i qsum_acc = _mm256_setzero_si256();
    i = 0;
    for (; i + 32 <= D; i += 32) {
        __m256 va = _mm256_mul_ps(_mm256_loadu_ps(out_residual + i),      scale8);
        __m256 vb = _mm256_mul_ps(_mm256_loadu_ps(out_residual + i + 8),  scale8);
        __m256 vc = _mm256_mul_ps(_mm256_loadu_ps(out_residual + i + 16), scale8);
        __m256 vd = _mm256_mul_ps(_mm256_loadu_ps(out_residual + i + 24), scale8);

        __m256 oa = _mm256_blendv_ps(neg_half, pos_half, _mm256_cmp_ps(va, zero8, _CMP_GE_OQ));
        __m256 ob = _mm256_blendv_ps(neg_half, pos_half, _mm256_cmp_ps(vb, zero8, _CMP_GE_OQ));
        __m256 oc = _mm256_blendv_ps(neg_half, pos_half, _mm256_cmp_ps(vc, zero8, _CMP_GE_OQ));
        __m256 od = _mm256_blendv_ps(neg_half, pos_half, _mm256_cmp_ps(vd, zero8, _CMP_GE_OQ));

        __m256i ia = _mm256_cvttps_epi32(_mm256_add_ps(va, oa));
        __m256i ib = _mm256_cvttps_epi32(_mm256_add_ps(vb, ob));
        __m256i ic = _mm256_cvttps_epi32(_mm256_add_ps(vc, oc));
        __m256i id = _mm256_cvttps_epi32(_mm256_add_ps(vd, od));

        ia = _mm256_max_epi32(_mm256_min_epi32(ia, hi32), lo32);
        ib = _mm256_max_epi32(_mm256_min_epi32(ib, hi32), lo32);
        ic = _mm256_max_epi32(_mm256_min_epi32(ic, hi32), lo32);
        id = _mm256_max_epi32(_mm256_min_epi32(id, hi32), lo32);

        qsum_acc = _mm256_add_epi32(qsum_acc,
            _mm256_add_epi32(_mm256_add_epi32(ia, ib), _mm256_add_epi32(ic, id)));

        __m256i ab = _mm256_packs_epi32(ia, ib);
        __m256i cd = _mm256_packs_epi32(ic, id);
        __m256i ab_fixed = _mm256_permute4x64_epi64(ab, 0xD8);
        __m256i cd_fixed = _mm256_permute4x64_epi64(cd, 0xD8);
        __m256i abcd = _mm256_packs_epi16(ab_fixed, cd_fixed);
        abcd = _mm256_permute4x64_epi64(abcd, 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_q_int8 + i), abcd);
    }

    __m128i qlo = _mm256_castsi256_si128(qsum_acc);
    __m128i qhi = _mm256_extracti128_si256(qsum_acc, 1);
    __m128i qs  = _mm_add_epi32(qlo, qhi);
    qs = _mm_add_epi32(qs, _mm_shuffle_epi32(qs, 0x4E));
    qs = _mm_add_epi32(qs, _mm_shuffle_epi32(qs, 0xB1));
    int32_t qsum = _mm_cvtsi128_si32(qs);

    for (; i < D; ++i) {
        float v  = out_residual[i] * scale;
        int   vi = (int)(v + (v >= 0.f ? 0.5f : -0.5f));
        int8_t qv = (int8_t)(vi < -127 ? -127 : vi > 127 ? 127 : vi);
        out_q_int8[i] = qv;
        qsum += qv;
    }
    out_q_sum = qsum;

#else
    {
        float norm_sq = 0.f;
        for (int i = 0; i < D; ++i) {
            float r = x[i] - centroid[i];
            out_residual[i] = r;
            norm_sq += r * r;
        }
        out_norm_sq = norm_sq;
        const float scale = (norm_sq > 1e-10f) ? 127.f / sqrtf(norm_sq) : 0.f;
        int32_t qsum = 0;
        for (int i = 0; i < D; ++i) {
            float v  = out_residual[i] * scale;
            int   vi = (int)(v + (v >= 0.f ? 0.5f : -0.5f));
            int8_t qv = (int8_t)(vi < -127 ? -127 : vi > 127 ? 127 : vi);
            out_q_int8[i] = qv;
            qsum += qv;
        }
        out_q_sum = qsum;
    }
#endif
}

// Transpose tier-2 codebook from [M][K][D_sub] to [M][D_sub][K].
// The transposed layout enables build_tier2_lut_fast_m to broadcast one query scalar
// across K contiguous centroid values with a single FMA — sequential access over K.
inline void build_tier2_codebook_T(const float* cb, int M, int K, int D_sub,
                                    float* cb_T)
{
    for (int sub = 0; sub < M; ++sub)
        for (int d = 0; d < D_sub; ++d)
            for (int code = 0; code < K; ++code)
                cb_T[(sub * D_sub + d) * K + code] = cb[(sub * K + code) * D_sub + d];
}

// Build per-subspace inner-product LUT for tier-2 ADC.
// For each subspace sub in [0,M) and code c in [0,K=256):
//   lut[sub * 256 + c] = ⟨q_res[sub*D_sub .. sub*D_sub+D_sub−1], codebook[sub][c]⟩
// D_sub = 8 fixed (8 float dims per subspace).
//
// The transposed codebook cb_T[sub][d][c] lets the inner loop broadcast q_res[sub*D_sub+d]
// across K=256 sequential centroid values — AVX-512: 16 FMAs cover K=256 in 16 iterations;
// AVX2/FMA: 8 FMAs in 32 iterations. This is faster than the naive [code][d] layout
// which would scatter K=256 partial sums across non-contiguous addresses.
inline void build_tier2_lut_fast_m(const float* q_res, int M,
                                    const float* cb_T,
                                    float* lut)
{
    const int K     = 256;
    const int D_sub = 8;

#if defined(__AVX512F__)
    const int K16 = K / 16;
    for (int sub = 0; sub < M; ++sub) {
        const float* q_sub  = q_res + sub * D_sub;
        const float* cb_sub = cb_T + sub * D_sub * K;
        float*       out    = lut + sub * K;
        __m512 acc[16];
        for (int g = 0; g < K16; ++g) acc[g] = _mm512_setzero_ps();
        for (int d = 0; d < D_sub; ++d) {
            __m512 qd = _mm512_set1_ps(q_sub[d]);
            const float* c = cb_sub + d * K;
            for (int g = 0; g < K16; ++g)
                acc[g] = _mm512_fmadd_ps(qd, _mm512_loadu_ps(c + g * 16), acc[g]);
        }
        for (int g = 0; g < K16; ++g) _mm512_storeu_ps(out + g * 16, acc[g]);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const int K8 = K / 8;
    for (int sub = 0; sub < M; ++sub) {
        const float* q_sub  = q_res + sub * D_sub;
        const float* cb_sub = cb_T + sub * D_sub * K;
        float*       out    = lut + sub * K;
        __m256 acc[32];
        for (int g = 0; g < K8; ++g) acc[g] = _mm256_setzero_ps();
        for (int d = 0; d < D_sub; ++d) {
            __m256 qd = _mm256_set1_ps(q_sub[d]);
            const float* c = cb_sub + d * K;
            for (int g = 0; g < K8; ++g)
                acc[g] = _mm256_fmadd_ps(qd, _mm256_loadu_ps(c + g * 8), acc[g]);
        }
        for (int g = 0; g < K8; ++g) _mm256_storeu_ps(out + g * 8, acc[g]);
    }
#else
    for (int sub = 0; sub < M; ++sub) {
        const float* q_sub  = q_res + sub * D_sub;
        const float* cb_sub = cb_T + sub * D_sub * K;
        float*       out    = lut + sub * K;
        for (int code = 0; code < K; ++code) {
            float dot = 0.f;
            for (int d = 0; d < D_sub; ++d) dot += q_sub[d] * cb_sub[d * K + code];
            out[code] = dot;
        }
    }
#endif
}

// Evaluate tier-2 ADC: Σ_{sub=0}^{M-1} lut[sub * 256 + tier2[sub]].
// tier2[sub] is the 8-bit PQ code (0..255) for subspace sub.
// AVX-512F: _mm512_i32gather_ps processes 16 subspaces per instruction (M=16: one gather).
// AVX2: dual-gather (16 subspaces per iteration, 2x acc chains) hides ~15-cycle gather latency.
//   Incremental vbase (add rather than set_epi32) eliminates 8 multiplies per iteration.
// Index per lane: sub*256 + tier2[sub]; stride=4 bytes (scale=4 in gather).
inline float tier2_adc_pq_m(const float* lut, const uint8_t* tier2, int M) {
#if defined(__AVX512F__)
    __m512 acc512 = _mm512_setzero_ps();
    int sub = 0;
    for (; sub + 16 <= M; sub += 16) {
        __m512i vbase = _mm512_set_epi32(
            (sub+15)*256, (sub+14)*256, (sub+13)*256, (sub+12)*256,
            (sub+11)*256, (sub+10)*256, (sub+9)*256,  (sub+8)*256,
            (sub+7)*256,  (sub+6)*256,  (sub+5)*256,  (sub+4)*256,
            (sub+3)*256,  (sub+2)*256,  (sub+1)*256,  (sub+0)*256);
        __m512i vt2 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(tier2 + sub)));
        __m512i idx = _mm512_add_epi32(vbase, vt2);
        acc512 = _mm512_add_ps(acc512, _mm512_i32gather_ps(idx, lut, 4));
    }
    float r = _mm512_reduce_add_ps(acc512);
    __m256 acc256 = _mm256_setzero_ps();
    for (; sub + 8 <= M; sub += 8) {
        __m256i vbase = _mm256_set_epi32(
            (sub+7)*256, (sub+6)*256, (sub+5)*256, (sub+4)*256,
            (sub+3)*256, (sub+2)*256, (sub+1)*256, (sub+0)*256);
        __m256i vt2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(tier2 + sub)));
        __m256i idx = _mm256_add_epi32(vbase, vt2);
        acc256 = _mm256_add_ps(acc256, _mm256_i32gather_ps(lut, idx, 4));
    }
    __m128 lo = _mm256_castps256_ps128(acc256), hi = _mm256_extractf128_ps(acc256, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    r += _mm_cvtss_f32(s);
    for (; sub < M; ++sub) r += lut[(size_t)sub * 256 + tier2[sub]];
    return r;
#elif defined(__AVX2__)
    // Dual-gather: two independent chains (acc0/acc1) process 16 subspaces per iteration.
    // gather latency (~15 cycles) is hidden by issuing acc1's gather while acc0's is in-flight.
    // vbase incremented by add_epi32 each step — avoids 8 multiplies per set_epi32.
    const __m256i BASE_OFFSETS = _mm256_set_epi32(7*256, 6*256, 5*256, 4*256,
                                                   3*256, 2*256, 1*256, 0);
    const __m256i INC8  = _mm256_set1_epi32( 8 * 256);
    const __m256i INC16 = _mm256_set1_epi32(16 * 256);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256i vb0 = BASE_OFFSETS;
    __m256i vb1 = _mm256_add_epi32(BASE_OFFSETS, INC8);
    int sub = 0;
    for (; sub + 16 <= M; sub += 16) {
        __m256i vt0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(tier2 + sub)));
        __m256i vt1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(tier2 + sub + 8)));
        acc0 = _mm256_add_ps(acc0, _mm256_i32gather_ps(lut, _mm256_add_epi32(vb0, vt0), 4));
        acc1 = _mm256_add_ps(acc1, _mm256_i32gather_ps(lut, _mm256_add_epi32(vb1, vt1), 4));
        vb0 = _mm256_add_epi32(vb0, INC16);
        vb1 = _mm256_add_epi32(vb1, INC16);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    for (; sub + 8 <= M; sub += 8) {
        __m256i vt = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(tier2 + sub)));
        acc = _mm256_add_ps(acc, _mm256_i32gather_ps(lut, _mm256_add_epi32(vb0, vt), 4));
        vb0 = _mm256_add_epi32(vb0, INC8);
    }
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float r = _mm_cvtss_f32(s);
    for (; sub < M; ++sub) r += lut[(size_t)sub * 256 + tier2[sub]];
    return r;
#else
    float sum = 0.f;
    for (int sub = 0; sub < M; ++sub)
        sum += lut[(size_t)sub * 256 + tier2[sub]];
    return sum;
#endif
}

} // namespace ArcFlare
