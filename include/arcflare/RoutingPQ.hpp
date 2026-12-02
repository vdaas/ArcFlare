// include/arcflare/RoutingPQ.h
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
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include <algorithm>

#if defined(__AVX512F__) || defined(__AVX2__)
#  include <immintrin.h>
#endif

namespace ArcFlare {

// 16 neighbors packed per SIMD block — matches the 16-lane uint16 accumulator width in the AVX2 kernel.
static constexpr int ROUTING_PQ_BLOCK = 16;
// 16 centroids per subspace — 4-bit codes, enabling a single _mm256_shuffle_epi8 per subspace.
static constexpr int ROUTING_PQ_K     = 16;

// Encode one SRHT-rotated sub-vector to its nearest 4-bit centroid code.
// cb_sub layout: code × D_sub (16 centroids of one subspace, row-major, K=16).
// Accumulates ||chosen_centroid||² into recon_norm_sq, which the caller uses to compute
// per-neighbor ||x_pq||² = sum_s ||centroid_{s,code_s}||² for the IP-mode distance formula.
inline uint8_t gpq4_encode_sub(const float* sv, const float* cb_sub /* [16][D_sub] */,
                               int D_sub, float& recon_norm_sq) {
#if defined(__AVX512F__)
    // Transpose cb_sub [K][D_sub] → temp [D_sub][K] so each dim's K=16 centroid
    // values fit in one ZMM; compute all K L2² distances in a single D_sub-iteration loop.
    // D_sub is typically 10–120; thread_local avoids repeated heap allocation.
    static thread_local std::vector<float> cb_T_tl;
    const int ksz = (size_t)D_sub * ROUTING_PQ_K;
    if ((int)cb_T_tl.size() < ksz) cb_T_tl.resize((size_t)ksz);
    float* cb_T = cb_T_tl.data();
    for (int c = 0; c < ROUTING_PQ_K; ++c)
        for (int d = 0; d < D_sub; ++d)
            cb_T[d * ROUTING_PQ_K + c] = cb_sub[(size_t)c * D_sub + d];

    __m512 acc = _mm512_setzero_ps();
    for (int d = 0; d < D_sub; ++d) {
        __m512 df = _mm512_sub_ps(_mm512_set1_ps(sv[d]),
                                  _mm512_loadu_ps(cb_T + d * ROUTING_PQ_K));
        acc = _mm512_fmadd_ps(df, df, acc);
    }

    alignas(64) float dists[ROUTING_PQ_K];
    _mm512_storeu_ps(dists, acc);
    float best = dists[0]; uint8_t bc = 0;
    for (int c = 1; c < ROUTING_PQ_K; ++c)
        if (dists[c] < best) { best = dists[c]; bc = (uint8_t)c; }

    // Recon norm_sq with AVX-512F
    const float* bcptr = cb_sub + (size_t)bc * D_sub;
    __m512 rnorm = _mm512_setzero_ps();
    int d = 0;
    for (; d + 16 <= D_sub; d += 16)
        rnorm = _mm512_fmadd_ps(_mm512_loadu_ps(bcptr+d), _mm512_loadu_ps(bcptr+d), rnorm);
    recon_norm_sq += _mm512_reduce_add_ps(rnorm);
    { __m256 t8=_mm256_setzero_ps();
      for (; d+8<=D_sub; d+=8)
        { __m256 x=_mm256_loadu_ps(bcptr+d); t8=_mm256_fmadd_ps(x,x,t8); }
      __m128 lo=_mm256_castps256_ps128(t8),hi=_mm256_extractf128_ps(t8,1);
      __m128 r=_mm_add_ps(lo,hi); r=_mm_add_ps(r,_mm_movehl_ps(r,r));
      recon_norm_sq+=_mm_cvtss_f32(_mm_add_ss(r,_mm_shuffle_ps(r,r,1))); }
    { __m128 t4=_mm_setzero_ps();
      for (; d+4<=D_sub; d+=4)
        { __m128 x=_mm_loadu_ps(bcptr+d); t4=_mm_fmadd_ps(x,x,t4); }
      t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
      recon_norm_sq+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
    for (; d < D_sub; ++d) recon_norm_sq += bcptr[d] * bcptr[d];
    return bc;
#else
    float best = std::numeric_limits<float>::max();
    uint8_t bc = 0;
    for (int code = 0; code < ROUTING_PQ_K; ++code) {
        const float* c = cb_sub + (size_t)code * D_sub;
        float d = 0.f;
        for (int dd = 0; dd < D_sub; ++dd) { float df = sv[dd] - c[dd]; d += df * df; }
        if (d < best) { best = d; bc = (uint8_t)code; }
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
    std::vector<uint8_t> planes;   // [((M+1)/2) * 32], two subspaces packed per 32-byte plane
    float scale        = 1.f;      // global range / 255 — dequantization multiplier
    float total_offset = 0.f;      // sum of per-subspace min offsets — dequantization addend
    int   M            = 0;        // number of PQ subspaces
    // B1 (Round-5B): optional b-bit fast-scan LUT derived from `planes` by dropping the
    // low `q4_shift` bits (planes_q4[i] = planes[i] >> q4_shift). Empty unless the 4-bit
    // filter path is active. b = 8 - q4_shift (shift 4 → 4-bit, 3 → 5-bit, 2 → 6-bit).
    std::vector<uint8_t> planes_q4;
    int   q4_shift     = 4;
    int   q_max        = 255;      // LUT entry max bound used by gpq4_build_lut_q (255=full 8-bit)

    void resize(int m) {
        M = m;
        planes.assign((size_t)((m + 1) / 2) * 32, 0);
    }
};

// B1: derive the b-bit fast-scan LUT from the 8-bit LUT by truncating the low `shift`
// bits. Truncation (floor) is what makes the summed b-bit accumulator a LOWER BOUND on
// the 8-bit accumulator:  for every subspace entry u8,  (2^shift)*(u8>>shift) <= u8,
// so summing over M subspaces gives  (2^shift)*acc_qb <= acc8.  Additionally
// (u8>>shift) <= u8/(2^shift), hence  acc_qb <= acc8/(2^shift). Both are used by the
// filter's superset proof (see gpq4_scan_block_q4_et_* below). Values lie in
// [0, 255>>shift]; cheap (M*16 bytes) and auto-vectorised at -O3.
inline void gpq4_derive_q4(RoutingPQLUT& lut, int shift = 4) {
    // Range guard (see the acc16 invariant in gpq4_scan_block_q4_et_*): the per-neighbor
    // uint16 accumulator reaches M*(255>>shift) and is compared as SIGNED int16, so it must
    // stay <= 32767 or a saturated lane flips negative and the mask diverges from the scalar
    // reference (superset safety holds — false survivor — but bit-identity does not).
    // shift 4 → M<=2184, shift 3 → M<=1057, shift 2 → M<=520. B3 Phase 3 must honour this.
    assert(static_cast<size_t>(lut.M) * static_cast<size_t>(255u >> shift) <= 32767u);
    lut.q4_shift = shift;
    lut.planes_q4.resize(lut.planes.size());
    const size_t n = lut.planes.size();
    for (size_t i = 0; i < n; ++i)
        lut.planes_q4[i] = static_cast<uint8_t>(lut.planes[i] >> shift);
}

// Build the per-subspace float inner-product table: ip[s*16 + c] = <q_rot_sub_s, centroid_{s,c}>.
// cb_T layout: [M][D_sub][K] (transposed — dimension is the outer stride, code is the inner stride).
// The transposed layout lets AVX2 FMA accumulate all K=16 IP values in one pass over dimensions.
inline void gpq4_ip_table(const float* q_rot, int M, const float* cb_T /* [M][D_sub][K] */,
                          int D_sub, float* ip /* [M*16] */) {
    for (int s = 0; s < M; ++s) {
        const float* q  = q_rot + (size_t)s * D_sub;
        const float* cb = cb_T  + (size_t)s * D_sub * ROUTING_PQ_K;
        float* out = ip + (size_t)s * ROUTING_PQ_K;
#if defined(__AVX512F__)
        // K=16 fits exactly in one ZMM; process all centroids in a single 16-wide FMA stream.
        __m512 a = _mm512_setzero_ps();
        for (int d = 0; d < D_sub; ++d)
            a = _mm512_fmadd_ps(_mm512_set1_ps(q[d]), _mm512_loadu_ps(cb + (size_t)d * ROUTING_PQ_K), a);
        _mm512_storeu_ps(out, a);
#elif defined(__AVX2__) && defined(__FMA__)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        for (int d = 0; d < D_sub; ++d) {
            __m256 qd = _mm256_set1_ps(q[d]);
            const float* c = cb + (size_t)d * ROUTING_PQ_K;
            a0 = _mm256_fmadd_ps(qd, _mm256_loadu_ps(c),     a0);
            a1 = _mm256_fmadd_ps(qd, _mm256_loadu_ps(c + 8), a1);
        }
        _mm256_storeu_ps(out,     a0);
        _mm256_storeu_ps(out + 8, a1);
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
inline void gpq4_dist_table(const float* q_rot, int M, const float* cb_T /* [M][D_sub][K] */,
                            int D_sub, float* dist /* [M*16] */) {
    for (int s = 0; s < M; ++s) {
        const float* q  = q_rot + (size_t)s * D_sub;
        const float* cb = cb_T  + (size_t)s * D_sub * ROUTING_PQ_K;
        float* out = dist + (size_t)s * ROUTING_PQ_K;
#if defined(__AVX512F__)
        // K=16 fits in one ZMM; all 16 squared-distance values computed in a single 16-wide FMA stream.
        __m512 a = _mm512_setzero_ps();
        for (int d = 0; d < D_sub; ++d) {
            __m512 df = _mm512_sub_ps(_mm512_set1_ps(q[d]),
                                      _mm512_loadu_ps(cb + (size_t)d * ROUTING_PQ_K));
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
        _mm256_storeu_ps(out,     a0);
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
    static thread_local std::vector<float> mins_tl, maxs_tl;
    mins_tl.resize(M); maxs_tl.resize(M);
#if defined(__AVX512F__)
    for (int s = 0; s < M; ++s) {
        __m512 vec = _mm512_loadu_ps(ip + s * 16);
        mins_tl[s] = _mm512_reduce_min_ps(vec);
        maxs_tl[s] = _mm512_reduce_max_ps(vec);
        gmax_range = std::max(gmax_range, maxs_tl[s] - mins_tl[s]);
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
            __m128 r  = use_min ? _mm_min_ps(lo, hi) : _mm_max_ps(lo, hi);
            r = use_min ? _mm_min_ps(r, _mm_movehl_ps(r, r))
                        : _mm_max_ps(r, _mm_movehl_ps(r, r));
            r = use_min ? _mm_min_ss(r, _mm_shuffle_ps(r, r, 1))
                        : _mm_max_ss(r, _mm_shuffle_ps(r, r, 1));
            return _mm_cvtss_f32(r);
        };
        mins_tl[s] = hreduce(mn, true);
        maxs_tl[s] = hreduce(mx, false);
        gmax_range = std::max(gmax_range, maxs_tl[s] - mins_tl[s]);
    }
#else
    for (int s = 0; s < M; ++s) {
        float lo = ip[s * 16 + 0], hi = lo;
        for (int c = 1; c < ROUTING_PQ_K; ++c) {
            float v = ip[s * 16 + c];
            lo = std::min(lo, v); hi = std::max(hi, v);
        }
        mins_tl[s] = lo; maxs_tl[s] = hi;
        gmax_range = std::max(gmax_range, hi - lo);
    }
#endif
    const float qf = static_cast<float>(max_q);
    const float scale = (gmax_range > 1e-20f) ? (gmax_range / qf) : 1.f;
    const float inv   = 1.f / scale;
    out.scale = scale;
    float toff = 0.f;
#if defined(__AVX512F__)
    const __m512i vzero = _mm512_setzero_epi32();
    const __m512i vmaxq = _mm512_set1_epi32(max_q);
    const __m512  vhalf = _mm512_set1_ps(0.5f);
    for (int s = 0; s < M; ++s) {
        const float off = mins_tl[s];
        toff += off;
        __m512 q = _mm512_mul_ps(
            _mm512_sub_ps(_mm512_loadu_ps(ip + s * 16), _mm512_set1_ps(off)),
            _mm512_set1_ps(inv));
        __m512i qi = _mm512_cvttps_epi32(_mm512_add_ps(q, vhalf));
        qi = _mm512_max_epi32(vzero, _mm512_min_epi32(qi, vmaxq));
        const int plane = s / 2, half = (s & 1) * 16;
        _mm_storeu_si128((__m128i*)(out.planes.data() + (size_t)plane * 32 + half),
                         _mm512_cvtusepi32_epi8(qi));
    }
#elif defined(__AVX2__)
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vmaxq = _mm256_set1_epi32(max_q);
    const __m256  vhalf = _mm256_set1_ps(0.5f);
    for (int s = 0; s < M; ++s) {
        const float off = mins_tl[s];
        toff += off;
        const __m256 vinv = _mm256_set1_ps(inv);
        const __m256 voff = _mm256_set1_ps(off);
        __m256 qa = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(ip + s * 16),     voff), vinv);
        __m256 qb = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(ip + s * 16 + 8), voff), vinv);
        __m256i ia = _mm256_cvttps_epi32(_mm256_add_ps(qa, vhalf));
        __m256i ib = _mm256_cvttps_epi32(_mm256_add_ps(qb, vhalf));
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
        const int half  = (s & 1) * 16;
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
inline void gpq4_pack_block(const uint8_t* codes /* [16*M] */, int M, int n_real,
                            uint8_t* block /* [((M+1)/2)*16] */) {
    const int planes = (M + 1) / 2;
    std::memset(block, 0, (size_t)planes * 16);
    for (int n = 0; n < n_real && n < ROUTING_PQ_BLOCK; ++n) {
        for (int s = 0; s < M; ++s) {
            const int plane = s / 2;
            const int half  = (s & 1) * 8;
            const uint8_t code = codes[(size_t)n * M + s] & 0x0f;
            uint8_t* dst = block + (size_t)plane * 16 + half + (n / 2);
            if (n & 1) *dst |= (code << 4);
            else       *dst |= code;
        }
    }
}

// Scalar fallback for the batch IP kernel — correctness reference and non-AVX2 path.
// Unpacks nibbles, performs table lookup, accumulates per-neighbor scores, then dequantizes.
inline void gpq4_batch_ip_scalar(const uint8_t* block, const RoutingPQLUT& lut,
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
inline void gpq4_dequant_deferred_avx2(
        __m256i acc_lo, __m256i acc_hi,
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
    __m256i tlo  = _mm256_permute2x128_si256(u_lo, u_hi, 0x20);
    __m256i thi  = _mm256_permute2x128_si256(u_lo, u_hi, 0x31);
    _mm256_storeu_ps(out,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(tlo), vscale, voff));
    _mm256_storeu_ps(out + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(thi), vscale, voff));
}

// Fast AVX2 batch inner product for one packed 16-neighbor block using deferred mask-shift.
// Accumulates uint16 per-neighbor scores across planes, then runs one-time fixup & FMA dequantize.
inline void gpq4_batch_ip_avx2(const uint8_t* __restrict block,
                               const RoutingPQLUT& lut,
                               float* __restrict out_ip /* [16] */) {
    const int planes = (lut.M + 1) / 2;
    const __m256i mask0F  = _mm256_set1_epi16(0x000f);
    const __m256i maskF0  = _mm256_set1_epi16(0x00f0);
    const __m256i byte_lo = _mm256_set1_epi16(0x00ff);
    __m256i acc_lo = _mm256_setzero_si256();
    __m256i acc_hi = _mm256_setzero_si256();
    const uint8_t* lp = lut.planes.data();
    for (int p = 0; p < planes; ++p) {
        __m256i lookup = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        __m256i packed = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block + (size_t)p * 16)));
        __m256i lo  = _mm256_and_si256(packed, mask0F);
        __m256i hi  = _mm256_slli_epi16(_mm256_and_si256(packed, maskF0), 4);
        __m256i obj = _mm256_or_si256(lo, hi);
        __m256i v   = _mm256_shuffle_epi8(lookup, obj);
        acc_lo = _mm256_adds_epu16(acc_lo, _mm256_and_si256(v, byte_lo));
        acc_hi = _mm256_adds_epu16(acc_hi, _mm256_srli_epi16(v, 8));
    }
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff   = _mm256_set1_ps(lut.total_offset);
    gpq4_dequant_deferred_avx2(acc_lo, acc_hi, vscale, voff, out_ip);
}
#endif // __AVX2__

#if defined(__AVX512BW__)
// AVX-512BW kernel with deferred mask-shift: processes 2 subspace-pair planes per iter.
inline void gpq4_batch_ip_avx512(const uint8_t* __restrict block,
                                  const RoutingPQLUT& lut,
                                  float* __restrict out_ip /* [16] */) {
    const int planes = (lut.M + 1) / 2;
    const __m512i mask0F     = _mm512_set1_epi16(0x000f);
    const __m512i maskF0     = _mm512_set1_epi16(0x00f0);
    const __m512i byte_lo512 = _mm512_set1_epi16(0x00ff);
    __m512i acc_lo512 = _mm512_setzero_si512();
    __m512i acc_hi512 = _mm512_setzero_si512();
    const uint8_t* lp = lut.planes.data();
    int p = 0;
    for (; p + 1 < planes; p += 2) {
        __m512i lookup = _mm512_loadu_si512((const __m512i*)(lp + (size_t)p * 32));
        __m512i packed = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(block + (size_t)p * 16)));
        __m512i lo  = _mm512_and_si512(packed, mask0F);
        __m512i hi  = _mm512_slli_epi16(_mm512_and_si512(packed, maskF0), 4);
        __m512i v   = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi));
        acc_lo512 = _mm512_adds_epu16(acc_lo512, _mm512_and_si512(v, byte_lo512));
        acc_hi512 = _mm512_adds_epu16(acc_hi512, _mm512_srli_epi16(v, 8));
    }
    __m256i acc_lo = _mm256_adds_epu16(_mm512_castsi512_si256(acc_lo512),
                                       _mm512_extracti64x4_epi64(acc_lo512, 1));
    __m256i acc_hi = _mm256_adds_epu16(_mm512_castsi512_si256(acc_hi512),
                                       _mm512_extracti64x4_epi64(acc_hi512, 1));
    if (p < planes) {
        const __m256i byte_lo256 = _mm256_set1_epi16(0x00ff);
        __m256i lookup256 = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        __m256i packed256 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block + (size_t)p * 16)));
        __m256i lo256  = _mm256_and_si256(packed256, _mm256_set1_epi16(0x000f));
        __m256i hi256  = _mm256_slli_epi16(_mm256_and_si256(packed256, _mm256_set1_epi16(0x00f0)), 4);
        __m256i v256   = _mm256_shuffle_epi8(lookup256, _mm256_or_si256(lo256, hi256));
        acc_lo = _mm256_adds_epu16(acc_lo, _mm256_and_si256(v256, byte_lo256));
        acc_hi = _mm256_adds_epu16(acc_hi, _mm256_srli_epi16(v256, 8));
    }
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff   = _mm256_set1_ps(lut.total_offset);
    gpq4_dequant_deferred_avx2(acc_lo, acc_hi, vscale, voff, out_ip);
}
#endif // __AVX512BW__

// ISA dispatch: AVX-512BW (2-plane/iter) > AVX2 vpshufb > scalar.
inline void gpq4_batch_ip(const uint8_t* block, const RoutingPQLUT& lut, float* out_ip) {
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
inline void gpq4_batch_ip_avx512_2block(
        const uint8_t* __restrict block0,
        const uint8_t* __restrict block1,
        const RoutingPQLUT& lut,
        float* __restrict out0 /* [16] */,
        float* __restrict out1 /* [16] */) {
    const int planes = (lut.M + 1) / 2;
    const __m512i mask0F     = _mm512_set1_epi16(0x000f);
    const __m512i maskF0     = _mm512_set1_epi16(0x00f0);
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
            __m512i v  = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi));
            acc_lo0 = _mm512_adds_epu16(acc_lo0, _mm512_and_si512(v, byte_lo512));
            acc_hi0 = _mm512_adds_epu16(acc_hi0, _mm512_srli_epi16(v, 8));
        }
        {
            __m512i pk = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(block1 + (size_t)p * 16)));
            __m512i lo = _mm512_and_si512(pk, mask0F);
            __m512i hi = _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4);
            __m512i v  = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi));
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
            __m256i v  = _mm256_shuffle_epi8(lu256, _mm256_or_si256(lo, hi));
            alo = _mm256_adds_epu16(alo, _mm256_and_si256(v, byte_lo256));
            ahi = _mm256_adds_epu16(ahi, _mm256_srli_epi16(v, 8));
        };
        tail_block(block0, lo256_0, hi256_0);
        tail_block(block1, lo256_1, hi256_1);
    }
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff   = _mm256_set1_ps(lut.total_offset);
    gpq4_dequant_deferred_avx2(lo256_0, hi256_0, vscale, voff, out0);
    gpq4_dequant_deferred_avx2(lo256_1, hi256_1, vscale, voff, out1);
}
#endif // __AVX512BW__ (2-block)

#if defined(__AVX512BW__)
// 4-block AVX-512BW variant: processes four consecutive blocks simultaneously.
// Shares one ZMM LUT load per 2-plane iteration across all four blocks, quadrupling
// independent code loads per LUT broadcast.
inline void gpq4_batch_ip_avx512_4block(
        const uint8_t* __restrict block0,
        const uint8_t* __restrict block1,
        const uint8_t* __restrict block2,
        const uint8_t* __restrict block3,
        const RoutingPQLUT& lut,
        float* __restrict out0 /* [16] */,
        float* __restrict out1 /* [16] */,
        float* __restrict out2 /* [16] */,
        float* __restrict out3 /* [16] */) {
    const int planes = (lut.M + 1) / 2;
    const __m512i mask0F     = _mm512_set1_epi16(0x000f);
    const __m512i maskF0     = _mm512_set1_epi16(0x00f0);
    const __m512i byte_lo512 = _mm512_set1_epi16(0x00ff);
    __m512i acc_lo0 = _mm512_setzero_si512(), acc_hi0 = _mm512_setzero_si512();
    __m512i acc_lo1 = _mm512_setzero_si512(), acc_hi1 = _mm512_setzero_si512();
    __m512i acc_lo2 = _mm512_setzero_si512(), acc_hi2 = _mm512_setzero_si512();
    __m512i acc_lo3 = _mm512_setzero_si512(), acc_hi3 = _mm512_setzero_si512();
    const uint8_t* lp = lut.planes.data();
    int p = 0;
    for (; p + 1 < planes; p += 2) {
        __m512i lookup = _mm512_loadu_si512((const __m512i*)(lp + (size_t)p * 32));
#define _GPQ4B(ALO,AHI,BLK) do { \
            __m512i pk = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)((BLK) + (size_t)p * 16))); \
            __m512i lo = _mm512_and_si512(pk, mask0F); \
            __m512i hi = _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4); \
            __m512i v  = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi)); \
            ALO = _mm512_adds_epu16(ALO, _mm512_and_si512(v, byte_lo512)); \
            AHI = _mm512_adds_epu16(AHI, _mm512_srli_epi16(v, 8)); \
        } while(0)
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
            __m256i v  = _mm256_shuffle_epi8(lu256, _mm256_or_si256(lo, hi));
            alo = _mm256_adds_epu16(alo, _mm256_and_si256(v, byte_lo256));
            ahi = _mm256_adds_epu16(ahi, _mm256_srli_epi16(v, 8));
        };
        tail_block(block0, lo256_0, hi256_0);
        tail_block(block1, lo256_1, hi256_1);
        tail_block(block2, lo256_2, hi256_2);
        tail_block(block3, lo256_3, hi256_3);
    }
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff   = _mm256_set1_ps(lut.total_offset);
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
inline void gpq4_batch_ip_avx2_2block(
        const uint8_t* __restrict block0,
        const uint8_t* __restrict block1,
        const RoutingPQLUT& lut,
        float* __restrict out0 /* [16] */,
        float* __restrict out1 /* [16] */) {
    const int planes = (lut.M + 1) / 2;
    const __m256i mask0F  = _mm256_set1_epi16(0x000f);
    const __m256i maskF0  = _mm256_set1_epi16(0x00f0);
    const __m256i byte_lo = _mm256_set1_epi16(0x00ff);
    __m256i acc_lo0 = _mm256_setzero_si256(), acc_hi0 = _mm256_setzero_si256();
    __m256i acc_lo1 = _mm256_setzero_si256(), acc_hi1 = _mm256_setzero_si256();
    const uint8_t* lp = lut.planes.data();
    for (int p = 0; p < planes; ++p) {
        __m256i lookup = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        __m256i pk0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block0 + (size_t)p * 16)));
        __m256i obj0 = _mm256_or_si256(_mm256_and_si256(pk0, mask0F),
                                        _mm256_slli_epi16(_mm256_and_si256(pk0, maskF0), 4));
        __m256i v0   = _mm256_shuffle_epi8(lookup, obj0);
        acc_lo0 = _mm256_adds_epu16(acc_lo0, _mm256_and_si256(v0, byte_lo));
        acc_hi0 = _mm256_adds_epu16(acc_hi0, _mm256_srli_epi16(v0, 8));
        __m256i pk1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block1 + (size_t)p * 16)));
        __m256i obj1 = _mm256_or_si256(_mm256_and_si256(pk1, mask0F),
                                        _mm256_slli_epi16(_mm256_and_si256(pk1, maskF0), 4));
        __m256i v1   = _mm256_shuffle_epi8(lookup, obj1);
        acc_lo1 = _mm256_adds_epu16(acc_lo1, _mm256_and_si256(v1, byte_lo));
        acc_hi1 = _mm256_adds_epu16(acc_hi1, _mm256_srli_epi16(v1, 8));
    }
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff   = _mm256_set1_ps(lut.total_offset);
    gpq4_dequant_deferred_avx2(acc_lo0, acc_hi0, vscale, voff, out0);
    gpq4_dequant_deferred_avx2(acc_lo1, acc_hi1, vscale, voff, out1);
}
#endif // __AVX2__

// 4-block dispatch: AVX-512BW native > AVX2 (two 2-block calls) > scalar (four 1-block calls).
inline void gpq4_batch_ip_4block(
        const uint8_t* block0, const uint8_t* block1,
        const uint8_t* block2, const uint8_t* block3,
        const RoutingPQLUT& lut,
        float* out0, float* out1, float* out2, float* out3) {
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
inline void gpq4_batch_ip_2block(
        const uint8_t* block0, const uint8_t* block1,
        const RoutingPQLUT& lut,
        float* out0, float* out1) {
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
// WS-A / K1: int16-domain batch kernels.
//
// These are byte-for-byte the accumulation of the gpq4_batch_ip_* kernels above,
// but they STOP before the int32→float FMA dequantization: instead of writing
// float scores, they leave the per-neighbor uint16 accumulator in a YMM register
// as 16 int16 lanes (lane n == neighbor n's raw code sum). ScanTier then compares
// this raw accumulator against an int16-quantized epsilon (eps_q) with a single
// vpcmpgtw + movemask — no float conversion for the (majority) rejected blocks.
//
// Value-range invariant (per neighbor): acc = sum over M subspaces of a uint8 LUT
// entry (0..255). Split as acc_even (even subspaces) + acc_odd (odd subspaces).
// For M <= 256 each half is <= 128*255 = 32640 (fits uint16), and the sum acc is
// <= 256*255 = 65280 which OVERFLOWS int16. So the caller MUST ensure M <= 128 for
// the signed int16 comparison in ScanTier to be valid (M=128 → 128*255=32640<32767).
// The scan-tier index uses M=64 (acc <= 16320), well within range.
// ===========================================================================

#if defined(__AVX2__)
// AVX2 2-block int16 kernel: identical accumulation to gpq4_batch_ip_avx2_2block,
// but returns the raw uint16 accumulator (acc_even + acc_odd) as int16 lanes.
//
// Implementation note (deferred mask-shift, ScaNN Avx2LUT16BottomLoop /
// PostprocessAccumulatorPair pattern): the naive way to sum the vpshufb result `v`'s
// two 128-bit lanes (subspace-A / subspace-B per-neighbor byte values, one lane each)
// is vextracti128 x2 + vpmovzxbw x2 EVERY plane, feeding acc_even/acc_odd directly in
// natural neighbor order. Reinterpreting `v` in-place as 16x u16 lanes and doing
// `acc_lo += v&0xFF` / `acc_hi += v>>8` is cheaper per plane (no lane-crossing
// vextracti128, no widen) but scrambles the neighbor index: each 16-bit lane straddles
// 2 adjacent bytes belonging to 2 DIFFERENT neighbors' same-subspace-role value, not one
// neighbor's 2 subspace values. Deferring the lane-unscramble fixup to ONCE per block
// (after the full plane loop) instead of doing it per-plane keeps the result
// bit-identical while paying the lane-crossing cost only once: acc_lo's two 128-bit
// halves both hold, for the same 8 even neighbor indices {0,2,...,14}, the
// subspace-A-role and subspace-B-role partial sums (across all planes) respectively --
// adding the two halves gives the true per-neighbor total for those 8 neighbors (and
// symmetrically acc_hi -> the 8 odd neighbor indices {1,3,...,15}); a final
// unpacklo/unpackhi interleaves even/odd back into natural order (0,1,2,...,15).
// Verified bit-identical to the vextracti128+vpmovzxbw formulation across 100,000
// randomized block pairs (M=1,2,64,126,128) and measured +36-50% faster on this
// (AVX2-only Zen2) box -- see docs/superpowers/specs and
// ~/.claude/agent-memory/ann-perf-engineer/lut16_deferred_maskshift_kill_gate_pass.md.
inline void gpq4_batch_i16_avx2_2block(
        const uint8_t* __restrict block0,
        const uint8_t* __restrict block1,
        const RoutingPQLUT& lut,
        __m256i& out0 /* 16×int16 */,
        __m256i& out1 /* 16×int16 */) {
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
        __m256i obj0 = _mm256_or_si256(_mm256_and_si256(pk0, mask0F),
                                        _mm256_slli_epi16(_mm256_and_si256(pk0, maskF0), 4));
        __m256i v0   = _mm256_shuffle_epi8(lookup, obj0);
        acc_lo0 = _mm256_adds_epu16(acc_lo0, _mm256_and_si256(v0, byte_lo));
        acc_hi0 = _mm256_adds_epu16(acc_hi0, _mm256_srli_epi16(v0, 8));
        __m256i pk1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block1 + (size_t)p * 16)));
        __m256i obj1 = _mm256_or_si256(_mm256_and_si256(pk1, mask0F),
                                        _mm256_slli_epi16(_mm256_and_si256(pk1, maskF0), 4));
        __m256i v1   = _mm256_shuffle_epi8(lookup, obj1);
        acc_lo1 = _mm256_adds_epu16(acc_lo1, _mm256_and_si256(v1, byte_lo));
        acc_hi1 = _mm256_adds_epu16(acc_hi1, _mm256_srli_epi16(v1, 8));
    }
    // One-time fixup (paid ONCE per block for the whole M-plane loop, not once per
    // plane): see the block comment above for why this un-scramble is needed and why
    // it's still bit-identical to the per-plane-extract formulation.
    auto fixup = [](__m256i acc_lo, __m256i acc_hi) -> __m256i {
        __m128i lo_lane0 = _mm256_extracti128_si256(acc_lo, 0);
        __m128i lo_lane1 = _mm256_extracti128_si256(acc_lo, 1);
        __m128i hi_lane0 = _mm256_extracti128_si256(acc_hi, 0);
        __m128i hi_lane1 = _mm256_extracti128_si256(acc_hi, 1);
        __m128i out_even = _mm_add_epi16(lo_lane0, lo_lane1);  // neighbors 0,2,...,14
        __m128i out_odd  = _mm_add_epi16(hi_lane0, hi_lane1);  // neighbors 1,3,...,15
        __m128i lo16 = _mm_unpacklo_epi16(out_even, out_odd);  // neighbors 0..7
        __m128i hi16 = _mm_unpackhi_epi16(out_even, out_odd);  // neighbors 8..15
        return _mm256_set_m128i(hi16, lo16);
    };
    out0 = fixup(acc_lo0, acc_hi0);
    out1 = fixup(acc_lo1, acc_hi1);
}

inline void gpq4_batch_i16_avx2_1block(
        const uint8_t* __restrict block0,
        const RoutingPQLUT& lut,
        __m256i& out0 /* 16×int16 */) {
    const int planes = (lut.M + 1) / 2;
    const __m256i mask0F = _mm256_set1_epi16(0x000f);
    const __m256i maskF0 = _mm256_set1_epi16(0x00f0);
    const __m256i byte_lo = _mm256_set1_epi16(0x00ff);
    __m256i acc_lo0 = _mm256_setzero_si256(), acc_hi0 = _mm256_setzero_si256();
    const uint8_t* lp = lut.planes.data();
    for (int p = 0; p < planes; ++p) {
        __m256i lookup = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        __m256i pk0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block0 + (size_t)p * 16)));
        __m256i obj0 = _mm256_or_si256(_mm256_and_si256(pk0, mask0F),
                                        _mm256_slli_epi16(_mm256_and_si256(pk0, maskF0), 4));
        __m256i v0   = _mm256_shuffle_epi8(lookup, obj0);
        acc_lo0 = _mm256_adds_epu16(acc_lo0, _mm256_and_si256(v0, byte_lo));
        acc_hi0 = _mm256_adds_epu16(acc_hi0, _mm256_srli_epi16(v0, 8));
    }
    __m128i out_even = _mm_add_epi16(_mm256_extracti128_si256(acc_lo0, 0), _mm256_extracti128_si256(acc_lo0, 1));
    __m128i out_odd  = _mm_add_epi16(_mm256_extracti128_si256(acc_hi0, 0), _mm256_extracti128_si256(acc_hi0, 1));
    out0 = _mm256_set_m128i(_mm_unpackhi_epi16(out_even, out_odd), _mm_unpacklo_epi16(out_even, out_odd));
}
#endif // __AVX2__

#if defined(__AVX512BW__)
// ZMM-native AVX-512BW 1/2/4-block int16 FastScan kernels: keep accumulation inside ZMM registers
// across the 2-plane-per-iter loop (eliminating 8 Port-5 extract/unpack ops per iter per block)
// and fold 512->256->128->interleaved 256b once at epilogue. Exact for M <= 128 (sum <= 128*255 < 32768).
inline __m256i gpq4_fold_zmm_lo_hi(__m512i acc_lo, __m512i acc_hi,
                                    __m256i tail_lo = _mm256_setzero_si256(),
                                    __m256i tail_hi = _mm256_setzero_si256()) {
    __m256i lo256 = _mm256_adds_epu16(_mm512_castsi512_si256(acc_lo),
                                      _mm512_extracti64x4_epi64(acc_lo, 1));
    __m256i hi256 = _mm256_adds_epu16(_mm512_castsi512_si256(acc_hi),
                                      _mm512_extracti64x4_epi64(acc_hi, 1));
    lo256 = _mm256_adds_epu16(lo256, tail_lo);
    hi256 = _mm256_adds_epu16(hi256, tail_hi);
    __m128i oe = _mm_adds_epu16(_mm256_castsi256_si128(lo256), _mm256_extracti128_si256(lo256, 1));
    __m128i oo = _mm_adds_epu16(_mm256_castsi256_si128(hi256), _mm256_extracti128_si256(hi256, 1));
    return _mm256_set_m128i(_mm_unpackhi_epi16(oe, oo), _mm_unpacklo_epi16(oe, oo));
}

inline void gpq4_batch_i16_avx512_1block(
        const uint8_t* __restrict block0,
        const RoutingPQLUT& lut,
        __m256i& out0) {
    const int planes = (lut.M + 1) / 2;
    const __m512i mask0F     = _mm512_set1_epi16(0x000f);
    const __m512i maskF0     = _mm512_set1_epi16(0x00f0);
    const __m512i byte_lo512 = _mm512_set1_epi16(0x00ff);
    __m512i acc_lo0 = _mm512_setzero_si512(), acc_hi0 = _mm512_setzero_si512();
    const uint8_t* lp = lut.planes.data();
    int p = 0;
    for (; p + 1 < planes; p += 2) {
        __m512i lookup = _mm512_loadu_si512((const __m512i*)(lp + (size_t)p * 32));
        __m512i pk  = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(block0 + (size_t)p * 16)));
        __m512i lo  = _mm512_and_si512(pk, mask0F);
        __m512i hi  = _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4);
        __m512i v   = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi));
        acc_lo0 = _mm512_adds_epu16(acc_lo0, _mm512_and_si512(v, byte_lo512));
        acc_hi0 = _mm512_adds_epu16(acc_hi0, _mm512_srli_epi16(v, 8));
    }
    __m256i tlo0 = _mm256_setzero_si256(), thi0 = _mm256_setzero_si256();
    if (p < planes) {
        __m256i lu256 = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        __m256i pk = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block0 + (size_t)p * 16)));
        __m256i lo = _mm256_and_si256(pk, _mm256_set1_epi16(0x000f));
        __m256i hi = _mm256_slli_epi16(_mm256_and_si256(pk, _mm256_set1_epi16(0x00f0)), 4);
        __m256i v  = _mm256_shuffle_epi8(lu256, _mm256_or_si256(lo, hi));
        tlo0 = _mm256_and_si256(v, _mm256_set1_epi16(0x00ff));
        thi0 = _mm256_srli_epi16(v, 8);
    }
    out0 = gpq4_fold_zmm_lo_hi(acc_lo0, acc_hi0, tlo0, thi0);
}
// AVX-512BW 2-block int16 kernel: ZMM-native 2-plane/iter accumulation.
inline void gpq4_batch_i16_avx512_2block(
        const uint8_t* __restrict block0,
        const uint8_t* __restrict block1,
        const RoutingPQLUT& lut,
        __m256i& out0, __m256i& out1) {
    const int planes = (lut.M + 1) / 2;
    const __m512i mask0F     = _mm512_set1_epi16(0x000f);
    const __m512i maskF0     = _mm512_set1_epi16(0x00f0);
    const __m512i byte_lo512 = _mm512_set1_epi16(0x00ff);
    __m512i acc_lo0 = _mm512_setzero_si512(), acc_hi0 = _mm512_setzero_si512();
    __m512i acc_lo1 = _mm512_setzero_si512(), acc_hi1 = _mm512_setzero_si512();
    const uint8_t* lp = lut.planes.data();
    int p = 0;
#define _GPQ4I16(ALO,AHI,BLK) do { \
            __m512i pk  = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)((BLK) + (size_t)p * 16))); \
            __m512i lo  = _mm512_and_si512(pk, mask0F); \
            __m512i hi  = _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4); \
            __m512i v   = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi)); \
            ALO = _mm512_adds_epu16(ALO, _mm512_and_si512(v, byte_lo512)); \
            AHI = _mm512_adds_epu16(AHI, _mm512_srli_epi16(v, 8)); \
        } while(0)
    for (; p + 1 < planes; p += 2) {
        __m512i lookup = _mm512_loadu_si512((const __m512i*)(lp + (size_t)p * 32));
        _GPQ4I16(acc_lo0, acc_hi0, block0);
        _GPQ4I16(acc_lo1, acc_hi1, block1);
    }
    __m256i tlo0 = _mm256_setzero_si256(), thi0 = _mm256_setzero_si256();
    __m256i tlo1 = _mm256_setzero_si256(), thi1 = _mm256_setzero_si256();
    if (p < planes) {
        __m256i lu256 = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        const __m256i byte_lo256 = _mm256_set1_epi16(0x00ff);
        auto tail_block = [&](const uint8_t* blk, __m256i& tlo, __m256i& thi) {
            __m256i pk = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(blk + (size_t)p * 16)));
            __m256i lo = _mm256_and_si256(pk, _mm256_set1_epi16(0x000f));
            __m256i hi = _mm256_slli_epi16(_mm256_and_si256(pk, _mm256_set1_epi16(0x00f0)), 4);
            __m256i v  = _mm256_shuffle_epi8(lu256, _mm256_or_si256(lo, hi));
            tlo = _mm256_and_si256(v, byte_lo256);
            thi = _mm256_srli_epi16(v, 8);
        };
        tail_block(block0, tlo0, thi0);
        tail_block(block1, tlo1, thi1);
    }
    out0 = gpq4_fold_zmm_lo_hi(acc_lo0, acc_hi0, tlo0, thi0);
    out1 = gpq4_fold_zmm_lo_hi(acc_lo1, acc_hi1, tlo1, thi1);
#undef _GPQ4I16
}

// AVX-512BW 4-block int16 kernel: ZMM-native 2-plane/iter accumulation (8 ZMM accumulators).
inline void gpq4_batch_i16_avx512_4block(
        const uint8_t* __restrict block0, const uint8_t* __restrict block1,
        const uint8_t* __restrict block2, const uint8_t* __restrict block3,
        const RoutingPQLUT& lut,
        __m256i& out0, __m256i& out1, __m256i& out2, __m256i& out3) {
    const int planes = (lut.M + 1) / 2;
    const __m512i mask0F     = _mm512_set1_epi16(0x000f);
    const __m512i maskF0     = _mm512_set1_epi16(0x00f0);
    const __m512i byte_lo512 = _mm512_set1_epi16(0x00ff);
    __m512i al0 = _mm512_setzero_si512(), ah0 = _mm512_setzero_si512();
    __m512i al1 = _mm512_setzero_si512(), ah1 = _mm512_setzero_si512();
    __m512i al2 = _mm512_setzero_si512(), ah2 = _mm512_setzero_si512();
    __m512i al3 = _mm512_setzero_si512(), ah3 = _mm512_setzero_si512();
    const uint8_t* lp = lut.planes.data();
    int p = 0;
#define _GPQ4I16B(ALO,AHI,BLK) do { \
            __m512i pk  = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)((BLK) + (size_t)p * 16))); \
            __m512i lo  = _mm512_and_si512(pk, mask0F); \
            __m512i hi  = _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4); \
            __m512i v   = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi)); \
            ALO = _mm512_adds_epu16(ALO, _mm512_and_si512(v, byte_lo512)); \
            AHI = _mm512_adds_epu16(AHI, _mm512_srli_epi16(v, 8)); \
        } while(0)
    for (; p + 1 < planes; p += 2) {
        __m512i lookup = _mm512_loadu_si512((const __m512i*)(lp + (size_t)p * 32));
        _GPQ4I16B(al0, ah0, block0);
        _GPQ4I16B(al1, ah1, block1);
        _GPQ4I16B(al2, ah2, block2);
        _GPQ4I16B(al3, ah3, block3);
    }
#undef _GPQ4I16B
    __m256i tlo0 = _mm256_setzero_si256(), thi0 = _mm256_setzero_si256();
    __m256i tlo1 = _mm256_setzero_si256(), thi1 = _mm256_setzero_si256();
    __m256i tlo2 = _mm256_setzero_si256(), thi2 = _mm256_setzero_si256();
    __m256i tlo3 = _mm256_setzero_si256(), thi3 = _mm256_setzero_si256();
    if (p < planes) {
        __m256i lu256 = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        const __m256i byte_lo256 = _mm256_set1_epi16(0x00ff);
        auto tail_block = [&](const uint8_t* blk, __m256i& tlo, __m256i& thi) {
            __m256i pk = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(blk + (size_t)p * 16)));
            __m256i lo = _mm256_and_si256(pk, _mm256_set1_epi16(0x000f));
            __m256i hi = _mm256_slli_epi16(_mm256_and_si256(pk, _mm256_set1_epi16(0x00f0)), 4);
            __m256i v  = _mm256_shuffle_epi8(lu256, _mm256_or_si256(lo, hi));
            tlo = _mm256_and_si256(v, byte_lo256);
            thi = _mm256_srli_epi16(v, 8);
        };
        tail_block(block0, tlo0, thi0);
        tail_block(block1, tlo1, thi1);
        tail_block(block2, tlo2, thi2);
        tail_block(block3, tlo3, thi3);
    }
    out0 = gpq4_fold_zmm_lo_hi(al0, ah0, tlo0, thi0);
    out1 = gpq4_fold_zmm_lo_hi(al1, ah1, tlo1, thi1);
    out2 = gpq4_fold_zmm_lo_hi(al2, ah2, tlo2, thi2);
    out3 = gpq4_fold_zmm_lo_hi(al3, ah3, tlo3, thi3);
}
#endif // __AVX512BW__

#if defined(__AVX512VBMI__)
// EXPERIMENTAL (3b): vpermi2b-based 2-block LUT16 kernel. Produces byte-identical
// results to gpq4_batch_i16_avx512_2block but replaces _mm512_shuffle_epi8 with
// _mm512_permutex2var_epi8 (vpermi2b) for the table lookup. NOT ADOPTED — see
// docs/superpowers/specs/2026-07-06-avx512-lut16-analysis.md: vpermi2b does the same
// 64 lookups/instruction as vpshufb-zmm and cannot avoid the dominant port-5 byte→word
// unpack (4×vextracti32x4 + 4×vpmovzxbw per 2 planes), while adding a vpaddb per iter to
// build the flat 0..63 index. Compiled + tested only as the reference prototype behind
// that analysis (functional verification under SDE).
inline void gpq4_batch_i16_avx512vbmi_2block(
        const uint8_t* __restrict block0,
        const uint8_t* __restrict block1,
        const RoutingPQLUT& lut,
        __m256i& out0, __m256i& out1) {
    const int planes = (lut.M + 1) / 2;
    const __m512i mask0F = _mm512_set1_epi16(0x000f);
    const __m512i maskF0 = _mm512_set1_epi16(0x00f0);
    // Per-128-bit-lane base so a flat vpermi2b index selects lane L's 16-entry LUT:
    // idx = code + L*16 (lane0→0, lane1→16, lane2→32, lane3→48). idx stays in [0,63]
    // so only table operand `a` is read; `b` is a zero dummy.
    const __m512i laneadd = _mm512_set_epi64(
        0x3030303030303030ULL, 0x3030303030303030ULL,   // lane 3 → +48
        0x2020202020202020ULL, 0x2020202020202020ULL,   // lane 2 → +32
        0x1010101010101010ULL, 0x1010101010101010ULL,   // lane 1 → +16
        0x0000000000000000ULL, 0x0000000000000000ULL);  // lane 0 → +0
    __m256i acc_even0 = _mm256_setzero_si256(), acc_odd0 = _mm256_setzero_si256();
    __m256i acc_even1 = _mm256_setzero_si256(), acc_odd1 = _mm256_setzero_si256();
    const uint8_t* lp = lut.planes.data();
    const __m512i lut_hi = _mm512_setzero_si512();   // idx ∈ [0,63] → table b unused
    int p = 0;
#define _GPQ4VBMI(AE,AO,BLK) do { \
        __m512i pk  = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)((BLK) + (size_t)p * 16))); \
        __m512i obj = _mm512_or_si512(_mm512_and_si512(pk, mask0F), \
                                      _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4)); \
        __m512i idx = _mm512_add_epi8(obj, laneadd); \
        __m512i v   = _mm512_permutex2var_epi8(lut_lo, idx, lut_hi); \
        AE = _mm256_adds_epu16(AE, _mm256_adds_epu16(_mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(v, 0)), \
                                                      _mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(v, 2)))); \
        AO = _mm256_adds_epu16(AO, _mm256_adds_epu16(_mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(v, 1)), \
                                                      _mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(v, 3)))); \
    } while(0)
    for (; p + 1 < planes; p += 2) {
        __m512i lut_lo = _mm512_loadu_si512((const __m512i*)(lp + (size_t)p * 32));
        _GPQ4VBMI(acc_even0, acc_odd0, block0);
        _GPQ4VBMI(acc_even1, acc_odd1, block1);
    }
#undef _GPQ4VBMI
    // Tail: last odd plane via the 256-bit vpshufb path (mirrors the AVX-512BW kernel).
    if (p < planes) {
        __m256i lu256 = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        auto tail_block = [&](const uint8_t* blk, __m256i& ae, __m256i& ao) {
            __m256i pk = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(blk + (size_t)p * 16)));
            __m256i lo = _mm256_and_si256(pk, _mm256_set1_epi16(0x000f));
            __m256i hi = _mm256_slli_epi16(_mm256_and_si256(pk, _mm256_set1_epi16(0x00f0)), 4);
            __m256i v  = _mm256_shuffle_epi8(lu256, _mm256_or_si256(lo, hi));
            ae = _mm256_adds_epu16(ae, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 0)));
            ao = _mm256_adds_epu16(ao, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1)));
        };
        tail_block(block0, acc_even0, acc_odd0);
        tail_block(block1, acc_even1, acc_odd1);
    }
    out0 = _mm256_add_epi16(acc_even0, acc_odd0);
    out1 = _mm256_add_epi16(acc_even1, acc_odd1);
}
#endif // __AVX512VBMI__

#if defined(__AVX2__)
// int16 4-block dispatch: AVX-512BW native > AVX2 (two 2-block calls).
inline void gpq4_batch_i16_4block(
        const uint8_t* block0, const uint8_t* block1,
        const uint8_t* block2, const uint8_t* block3,
        const RoutingPQLUT& lut,
        __m256i& out0, __m256i& out1, __m256i& out2, __m256i& out3) {
#if defined(__AVX512BW__)
    gpq4_batch_i16_avx512_4block(block0, block1, block2, block3, lut, out0, out1, out2, out3);
#else
    gpq4_batch_i16_avx2_2block(block0, block1, lut, out0, out1);
    gpq4_batch_i16_avx2_2block(block2, block3, lut, out2, out3);
#endif
}

// int16 2-block dispatch.
inline void gpq4_batch_i16_2block(
        const uint8_t* block0, const uint8_t* block1,
        const RoutingPQLUT& lut,
        __m256i& out0, __m256i& out1) {
#if defined(__AVX512BW__)
    gpq4_batch_i16_avx512_2block(block0, block1, lut, out0, out1);
#else
    gpq4_batch_i16_avx2_2block(block0, block1, lut, out0, out1);
#endif
}

inline void gpq4_batch_i16_1block(const uint8_t* block0, const RoutingPQLUT& lut, __m256i& out0) {
#if defined(__AVX512BW__)
    gpq4_batch_i16_avx512_1block(block0, lut, out0);
#else
    gpq4_batch_i16_avx2_1block(block0, lut, out0);
#endif
}

// int16 1-block dispatch (tail).
inline void gpq4_batch_i16(const uint8_t* block, const RoutingPQLUT& lut, __m256i& out0) {
    gpq4_batch_i16_1block(block, lut, out0);
}
#endif // __AVX2__

// ===========================================================================
// WS-A / K1: partial-sum EARLY-TERMINATION scan kernel (dist-LUT only).
//
// In dist mode every LUT entry is a squared distance >= 0, so the running
// accumulator is monotonically non-decreasing across planes: the partial sum
// after P planes is a LOWER BOUND on the final code sum. If that lower bound
// already exceeds the int16 epsilon (eps_q) for ALL 16 lanes of a block, the
// block cannot contain a top-N survivor and the remaining planes are skipped —
// the dominant cost (vpshufb accumulation) is cut for the (majority) of far
// blocks once the top-N boundary tightens. This is the "reject a block with one
// vpcmp" mechanism from ScaNN's FastTopNeighbors.
//
// Correctness: eps_q >= ceil((eps-toff)/scale) (see ScanTier). partial <= final,
// so partial > eps_q ⟹ final > eps_q ⟹ f = final*scale+toff >= eps. No true
// survivor is ever dropped; ScanTier's push_cand still re-checks f < eps exactly.
//
// Returns the survivor bitmask (even bits: bit 2n set ⟺ neighbor n survives),
// already masked to `valid_mask` (the valid-lane mask for partial blocks). 0 means
// the whole block was rejected (possibly early). On a non-zero return acc_out holds
// the FULL code sum for the surviving lanes.
//
// GPQ4_ET_CHUNK = planes accumulated between early-exit probes. 8 planes = 16
// subspaces; large enough to amortise the probe, small enough for early bail-out.
// ===========================================================================
// Shared by both the AVX2 and AVX-512BW ET kernels below — defined outside the
// __AVX2__ guard so neither kernel's guard implicitly owns it.
static constexpr int GPQ4_ET_CHUNK = 8;

#if defined(__AVX2__)
// Deferred mask-shift (see gpq4_batch_i16_avx2_2block's block comment for the full
// derivation): the per-plane inner loop accumulates via pure mask+shift+add (no
// vextracti128, no vpmovzxbw), and the lane-unscramble fixup is deferred to each
// GPQ4_ET_CHUNK boundary (where an ET probe must fire anyway) instead of every plane.
// This is safe because the fixup is a READ-ONLY function of the running acc_lo/acc_hi
// totals -- it does not reset or consume them, so calling it at every chunk boundary
// (to get a correctly-ordered acc16 for the epsilon compare) and then continuing to
// accumulate acc_lo/acc_hi across further chunks is exactly as valid as the original
// code recomputing acc16 = acc_even+acc_odd fresh at each chunk boundary without
// resetting acc_even/acc_odd. The per-plane cost drops from 2×vextracti128+2×vpmovzxbw
// to 0; the fixup's lane-crossing cost is paid once per up-to-8-plane chunk instead of
// once per plane -- still a net win whenever GPQ4_ET_CHUNK > 1 plane is scanned before
// a bail-out or the final chunk (the common case; see the batch-kernel microbench in
// ~/.claude/agent-memory/ann-perf-engineer/lut16_deferred_maskshift_kill_gate_pass.md).
inline uint32_t gpq4_scan_block_i16_et_avx2(
        const uint8_t* __restrict block, const RoutingPQLUT& lut,
        const __m256i veps_q, uint32_t valid_mask, __m256i& acc_out) {
    const int planes = (lut.M + 1) / 2;
    const __m256i mask0F = _mm256_set1_epi16(0x000f);
    const __m256i maskF0 = _mm256_set1_epi16(0x00f0);
    const __m256i byte_lo = _mm256_set1_epi16(0x00ff);
    __m256i acc_lo = _mm256_setzero_si256();
    __m256i acc_hi = _mm256_setzero_si256();
    const uint8_t* lp = lut.planes.data();
    // Un-scramble acc_lo/acc_hi into the natural-order 16×int16 code-sum accumulator.
    // Read-only: does not modify acc_lo/acc_hi, so it may be called repeatedly (once
    // per chunk boundary) while accumulation continues across chunks.
    auto fixup = [](__m256i lo, __m256i hi) -> __m256i {
        __m128i lo_lane0 = _mm256_extracti128_si256(lo, 0);
        __m128i lo_lane1 = _mm256_extracti128_si256(lo, 1);
        __m128i hi_lane0 = _mm256_extracti128_si256(hi, 0);
        __m128i hi_lane1 = _mm256_extracti128_si256(hi, 1);
        __m128i out_even = _mm_add_epi16(lo_lane0, lo_lane1);  // neighbors 0,2,...,14
        __m128i out_odd  = _mm_add_epi16(hi_lane0, hi_lane1);  // neighbors 1,3,...,15
        __m128i lo16 = _mm_unpacklo_epi16(out_even, out_odd);  // neighbors 0..7
        __m128i hi16 = _mm_unpackhi_epi16(out_even, out_odd);  // neighbors 8..15
        return _mm256_set_m128i(hi16, lo16);
    };
    int p = 0;
    while (p < planes) {
        int pe = p + GPQ4_ET_CHUNK;
        if (pe > planes) pe = planes;
        for (; p < pe; ++p) {
            __m256i lookup = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
            __m256i pk = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block + (size_t)p * 16)));
            __m256i obj = _mm256_or_si256(_mm256_and_si256(pk, mask0F),
                                          _mm256_slli_epi16(_mm256_and_si256(pk, maskF0), 4));
            __m256i v = _mm256_shuffle_epi8(lookup, obj);
            acc_lo = _mm256_adds_epu16(acc_lo, _mm256_and_si256(v, byte_lo));
            acc_hi = _mm256_adds_epu16(acc_hi, _mm256_srli_epi16(v, 8));
        }
        __m256i acc16 = fixup(acc_lo, acc_hi);
        __m256i cmp   = _mm256_cmpgt_epi16(acc16, veps_q);           // reject lanes: partial > eps_q
        uint32_t surv = (~static_cast<uint32_t>(_mm256_movemask_epi8(cmp))) & 0x55555555u & valid_mask;
        if (!surv) { acc_out = acc16; return 0; }                    // whole block rejected (lower bound)
        if (p >= planes) { acc_out = acc16; return surv; }           // last chunk: surv is final
    }
    acc_out = fixup(acc_lo, acc_hi);                                 // M==0 degenerate case
    return valid_mask;
}

#if defined(__AVX512BW__)
// AVX-512BW 512-bit variant of gpq4_scan_block_i16_et_avx2. Accumulates 2 planes
// (4 subspaces) per _mm512_shuffle_epi8 — halving port-5 shuffle + load pressure vs
// the 256-bit kernel — while the int16 accumulator, epsilon compare, and survivor-mask
// layout stay byte-for-byte identical (a YMM of 16 int16 lanes, even-bit mask). The ET
// probe fires on the same GPQ4_ET_CHUNK=8-plane boundary. Because the survivor mask is
// independent of chunk granularity (early-exit only when ALL valid lanes reject ⟹ final
// mask is also 0; otherwise the returned acc is the full code sum), the mask + acc are
// bit-identical to the AVX2 kernel for any eps_q — only the plane at which a far block
// can bail differs. Reuses the 2-plane decode of gpq4_batch_i16_avx512_2block.
inline uint32_t gpq4_scan_block_i16_et_avx512(
        const uint8_t* __restrict block, const RoutingPQLUT& lut,
        const __m256i veps_q, uint32_t valid_mask, __m256i& acc_out) {
    const int planes = (lut.M + 1) / 2;
    const __m512i mask0F = _mm512_set1_epi16(0x000f);
    const __m512i maskF0 = _mm512_set1_epi16(0x00f0);
    const __m256i mask0F_256 = _mm256_set1_epi16(0x000f);
    const __m256i maskF0_256 = _mm256_set1_epi16(0x00f0);
    __m256i acc_even = _mm256_setzero_si256();
    __m256i acc_odd  = _mm256_setzero_si256();
    const uint8_t* lp = lut.planes.data();
    int p = 0;
    while (p < planes) {
        int pe = p + GPQ4_ET_CHUNK;
        if (pe > planes) pe = planes;
        // 2 planes/iter via one 512-bit shuffle (4 lanes = 4 subspaces).
        for (; p + 1 < pe; p += 2) {
            __m512i lookup = _mm512_loadu_si512((const __m512i*)(lp + (size_t)p * 32));
            __m512i pk = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(block + (size_t)p * 16)));
            __m512i lo = _mm512_and_si512(pk, mask0F);
            __m512i hi = _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4);
            __m512i v  = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi));
            acc_even = _mm256_adds_epu16(acc_even,
                _mm256_adds_epu16(_mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(v, 0)),
                                  _mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(v, 2))));
            acc_odd  = _mm256_adds_epu16(acc_odd,
                _mm256_adds_epu16(_mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(v, 1)),
                                  _mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(v, 3))));
        }
        // Trailing single plane in this chunk (only when planes is odd, on the final chunk).
        if (p < pe) {
            __m256i lookup = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
            __m256i pk = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block + (size_t)p * 16)));
            __m256i obj = _mm256_or_si256(_mm256_and_si256(pk, mask0F_256),
                                          _mm256_slli_epi16(_mm256_and_si256(pk, maskF0_256), 4));
            __m256i v = _mm256_shuffle_epi8(lookup, obj);
            acc_even = _mm256_adds_epu16(acc_even, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 0)));
            acc_odd  = _mm256_adds_epu16(acc_odd,  _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1)));
            ++p;
        }
        __m256i acc16 = _mm256_add_epi16(acc_even, acc_odd);
        __m256i cmp   = _mm256_cmpgt_epi16(acc16, veps_q);
        uint32_t surv = (~static_cast<uint32_t>(_mm256_movemask_epi8(cmp))) & 0x55555555u & valid_mask;
        if (!surv) { acc_out = acc16; return 0; }
        if (p >= planes) { acc_out = acc16; return surv; }
    }
    acc_out = _mm256_add_epi16(acc_even, acc_odd);                   // M==0 degenerate case
    return valid_mask;
}
#endif // __AVX512BW__

// ISA dispatch for the ET scan kernel: AVX-512BW (2-plane/iter) > AVX2 (1-plane/iter).
// __AVX512BW__ implies __AVX2__, so check it first to avoid the 256-bit path on Ice Lake.
inline uint32_t gpq4_scan_block_i16_et(
        const uint8_t* __restrict block, const RoutingPQLUT& lut,
        const __m256i veps_q, uint32_t valid_mask, __m256i& acc_out) {
#if defined(__AVX512BW__)
    return gpq4_scan_block_i16_et_avx512(block, lut, veps_q, valid_mask, acc_out);
#else
    return gpq4_scan_block_i16_et_avx2(block, lut, veps_q, valid_mask, acc_out);
#endif
}
#endif // __AVX2__

// ===========================================================================
// B1 (Round-5B): 4-bit (b-bit) FAST-SCAN FILTER kernel.
//
// Motive (docs/superpowers/specs/2026-07-06-avx512-lut16-analysis.md): the 8-bit
// i16 kernels above are port-5 bound, and 89% of that pressure is the per-plane
// byte->word widening (vpmovzxbw + vextracti128) needed because a uint8 accumulator
// overflows in ~1 plane. By re-quantising the LUT values to b bits (values <= 255>>shift)
// the accumulator can stay in uint8 across a whole chunk, so the widening happens once
// per chunk instead of once per plane. The per-plane inner loop is just
// vpshufb + vpaddusb (saturating uint8 add) — no widening, no float.
//
// LOWER BOUND (gpq4_derive_q4): acc_qb = sum_s (u8[s][c_s] >> shift). Because
// (u8>>shift) <= u8/(2^shift), we have acc_qb <= acc8/(2^shift), i.e.
//   (2^shift) * acc_qb <= acc8.
// In dist mode acc8 is the (monotone-in-distance) 8-bit code sum, so (2^shift)*acc_qb
// is a monotone lower bound. Partial chunk sums are also lower bounds (all entries >= 0),
// enabling early termination.
//
// SUPERSET FILTER: the caller compares acc_qb against thr = eps_q16 >> shift (arithmetic
// shift = floor, defined for negative eps_q16 in C++20). Any lane that the 8-bit path
// keeps (acc8 <= eps_q16) satisfies (2^shift)*acc_qb <= acc8 <= eps_q16, hence
// acc_qb <= eps_q16/(2^shift), hence acc_qb <= floor(eps_q16/2^shift) = thr (acc_qb is an
// integer). So {8-bit survivors} ⊆ {b-bit survivors}: the filter never drops a lane the
// exact 8-bit re-score would keep. The dropped lanes have acc8 > eps_q16 ⟹ f > eps ⟹
// they would be rejected by the exact re-check anyway ⟹ final selection is bit-identical.
//
// RANGE / PROMOTION: within a chunk each 128-bit half of the uint8 accumulator sums
// q_chunk subspaces, each <= max_qb = 255>>shift. q_chunk = min(GPQ4_ET_CHUNK,
// 255/max_qb) guarantees the per-half partial <= 255 (no uint8 overflow), for ANY M.
// (shift 4 → q_chunk 8, per-half <= 120; shift 3 → 8, <= 248; shift 2 → 4, <= 252.)
// The uint16 running total acc16 <= M*max_qb, safe for the signed int16 compare while
// M*max_qb <= 32767 (M=64,shift4 → 960; M<=2184 for shift 4).
// ===========================================================================
#if defined(__AVX2__)
static inline int gpq4_q4_chunk(int shift) {
    const int max_qb = 255 >> shift;
    int qc = (max_qb > 0) ? (255 / max_qb) : GPQ4_ET_CHUNK;
    return (qc < GPQ4_ET_CHUNK) ? qc : GPQ4_ET_CHUNK;
}

// AVX2 1-block b-bit filter with partial-sum early termination. Returns the survivor
// bitmask (even bits: bit 2n ⟺ neighbor n survives), masked to valid_mask. 0 ⟺ whole
// block rejected (possibly early). Survivors carry NO accumulator — the caller must
// exactly re-score surviving blocks with gpq4_batch_i16 / gpq4_batch_ip.
inline uint32_t gpq4_scan_block_q4_et_avx2(
        const uint8_t* __restrict block, const RoutingPQLUT& lut,
        int16_t thr, uint32_t valid_mask) {
    const int planes  = (lut.M + 1) / 2;
    const int q_chunk = gpq4_q4_chunk(lut.q4_shift);
    const uint8_t* lp = lut.planes_q4.data();
    const __m256i mask0F = _mm256_set1_epi16(0x000f);
    const __m256i maskF0 = _mm256_set1_epi16(0x00f0);
    const __m256i vthr   = _mm256_set1_epi16(thr);
    __m256i acc16 = _mm256_setzero_si256();   // per-neighbor uint16 running total
    int p = 0;
    while (p < planes) {
        int pe = p + q_chunk;
        if (pe > planes) pe = planes;
        __m256i accu8 = _mm256_setzero_si256();   // lo128=even-subspace, hi128=odd (uint8)
        for (; p < pe; ++p) {
            __m256i lookup = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
            __m256i pk = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block + (size_t)p * 16)));
            __m256i obj = _mm256_or_si256(_mm256_and_si256(pk, mask0F),
                                          _mm256_slli_epi16(_mm256_and_si256(pk, maskF0), 4));
            accu8 = _mm256_adds_epu8(accu8, _mm256_shuffle_epi8(lookup, obj));  // no widening
        }
        __m256i lo = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(accu8, 0));
        __m256i hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(accu8, 1));
        acc16 = _mm256_adds_epu16(acc16, _mm256_adds_epu16(lo, hi));           // promote (per chunk)
        __m256i cmp = _mm256_cmpgt_epi16(acc16, vthr);                         // reject: partial > thr
        uint32_t surv = (~static_cast<uint32_t>(_mm256_movemask_epi8(cmp))) & 0x55555555u & valid_mask;
        if (!surv) return 0;
        if (p >= planes) return surv;
    }
    // M==0 degenerate: acc == 0 for every lane, so survive iff 0 <= thr.
    return (thr >= 0) ? valid_mask : 0u;
}

// AVX2 4-block b-bit filter (NO early termination — used by beam seeding where the
// threshold is fixed for the whole scan, so 4 blocks run lockstep for maximum MLP;
// a divergent per-block exit would drag survivors, cf. WS-1 quad-lockstep note).
// Returns 4 survivor masks. Full-scan lower bound; survivors re-scored by the caller.
inline void gpq4_scan_q4_avx2_4block(
        const uint8_t* __restrict b0, const uint8_t* __restrict b1,
        const uint8_t* __restrict b2, const uint8_t* __restrict b3,
        const RoutingPQLUT& lut, int16_t thr,
        uint32_t vm0, uint32_t vm1, uint32_t vm2, uint32_t vm3,
        uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3) {
    const int planes  = (lut.M + 1) / 2;
    const int q_chunk = gpq4_q4_chunk(lut.q4_shift);
    const uint8_t* lp = lut.planes_q4.data();
    const __m256i mask0F = _mm256_set1_epi16(0x000f);
    const __m256i maskF0 = _mm256_set1_epi16(0x00f0);
    const __m256i vthr   = _mm256_set1_epi16(thr);
    __m256i t0 = _mm256_setzero_si256(), t1 = _mm256_setzero_si256(),
            t2 = _mm256_setzero_si256(), t3 = _mm256_setzero_si256();
    int p = 0;
    while (p < planes) {
        int pe = p + q_chunk;
        if (pe > planes) pe = planes;
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(),
                a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        for (; p < pe; ++p) {
            __m256i lookup = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
#define _GPQ4Q4(BLK, A) do { \
            __m256i pk = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)((BLK) + (size_t)p * 16))); \
            __m256i obj = _mm256_or_si256(_mm256_and_si256(pk, mask0F), \
                                          _mm256_slli_epi16(_mm256_and_si256(pk, maskF0), 4)); \
            A = _mm256_adds_epu8(A, _mm256_shuffle_epi8(lookup, obj)); \
        } while (0)
            _GPQ4Q4(b0, a0); _GPQ4Q4(b1, a1); _GPQ4Q4(b2, a2); _GPQ4Q4(b3, a3);
#undef _GPQ4Q4
        }
#define _GPQ4PROMO(A, T) do { \
        __m256i lo = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(A, 0)); \
        __m256i hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(A, 1)); \
        T = _mm256_adds_epu16(T, _mm256_adds_epu16(lo, hi)); \
    } while (0)
        _GPQ4PROMO(a0, t0); _GPQ4PROMO(a1, t1); _GPQ4PROMO(a2, t2); _GPQ4PROMO(a3, t3);
#undef _GPQ4PROMO
    }
    auto mk = [&](const __m256i T, uint32_t vm) -> uint32_t {
        return (~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi16(T, vthr))))
               & 0x55555555u & vm;
    };
    s0 = mk(t0, vm0); s1 = mk(t1, vm1); s2 = mk(t2, vm2); s3 = mk(t3, vm3);
}

#if defined(__AVX512BW__)
// AVX-512BW 1-block b-bit filter with ET. 2 planes (4 subspaces = 4 lanes) per
// _mm512_shuffle_epi8; accumulate in a uint8 zmm; promote the 4 lanes to a uint16 ymm
// total once per chunk. Bit-identical survivor mask to the AVX2 kernel for any thr
// (mask is chunk-granularity-independent: early-exit only when all valid lanes reject).
inline uint32_t gpq4_scan_block_q4_et_avx512(
        const uint8_t* __restrict block, const RoutingPQLUT& lut,
        int16_t thr, uint32_t valid_mask) {
    const int planes  = (lut.M + 1) / 2;
    const int q_chunk = gpq4_q4_chunk(lut.q4_shift);
    const uint8_t* lp = lut.planes_q4.data();
    const __m512i mask0F = _mm512_set1_epi16(0x000f);
    const __m512i maskF0 = _mm512_set1_epi16(0x00f0);
    const __m256i mask0F_256 = _mm256_set1_epi16(0x000f);
    const __m256i maskF0_256 = _mm256_set1_epi16(0x00f0);
    const __m256i vthr = _mm256_set1_epi16(thr);
    __m256i acc16 = _mm256_setzero_si256();
    int p = 0;
    while (p < planes) {
        int pe = p + q_chunk;
        if (pe > planes) pe = planes;
        __m512i accu8 = _mm512_setzero_si512();   // 4 lanes (128-bit) of uint8 per-neighbor sums
        for (; p + 1 < pe; p += 2) {
            __m512i lookup = _mm512_loadu_si512((const __m512i*)(lp + (size_t)p * 32));
            __m512i pk = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(block + (size_t)p * 16)));
            __m512i lo = _mm512_and_si512(pk, mask0F);
            __m512i hi = _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4);
            accu8 = _mm512_adds_epu8(accu8, _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi)));
        }
        // Trailing single plane in this chunk (planes odd, final chunk): 256-bit path.
        __m256i tail_even = _mm256_setzero_si256(), tail_odd = _mm256_setzero_si256();
        bool have_tail = false;
        if (p < pe) {
            __m256i lookup = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
            __m256i pk = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block + (size_t)p * 16)));
            __m256i obj = _mm256_or_si256(_mm256_and_si256(pk, mask0F_256),
                                          _mm256_slli_epi16(_mm256_and_si256(pk, maskF0_256), 4));
            __m256i v = _mm256_shuffle_epi8(lookup, obj);
            tail_even = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 0));
            tail_odd  = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1));
            have_tail = true;
            ++p;
        }
        // Promote: fold the 4 zmm lanes (+ optional tail) into the uint16 running total.
        __m256i l0 = _mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(accu8, 0));
        __m256i l1 = _mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(accu8, 1));
        __m256i l2 = _mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(accu8, 2));
        __m256i l3 = _mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(accu8, 3));
        __m256i chunk_sum = _mm256_adds_epu16(_mm256_adds_epu16(l0, l1), _mm256_adds_epu16(l2, l3));
        if (have_tail)
            chunk_sum = _mm256_adds_epu16(chunk_sum, _mm256_adds_epu16(tail_even, tail_odd));
        acc16 = _mm256_adds_epu16(acc16, chunk_sum);
        __m256i cmp = _mm256_cmpgt_epi16(acc16, vthr);
        uint32_t surv = (~static_cast<uint32_t>(_mm256_movemask_epi8(cmp))) & 0x55555555u & valid_mask;
        if (!surv) return 0;
        if (p >= planes) return surv;
    }
    // M==0 degenerate: acc == 0 for every lane, so survive iff 0 <= thr.
    return (thr >= 0) ? valid_mask : 0u;
}

// AVX-512BW 4-block b-bit filter (no ET), mirrors gpq4_scan_q4_avx2_4block.
inline void gpq4_scan_q4_avx512_4block(
        const uint8_t* __restrict b0, const uint8_t* __restrict b1,
        const uint8_t* __restrict b2, const uint8_t* __restrict b3,
        const RoutingPQLUT& lut, int16_t thr,
        uint32_t vm0, uint32_t vm1, uint32_t vm2, uint32_t vm3,
        uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3) {
    const int planes  = (lut.M + 1) / 2;
    const int q_chunk = gpq4_q4_chunk(lut.q4_shift);
    const uint8_t* lp = lut.planes_q4.data();
    const __m512i mask0F = _mm512_set1_epi16(0x000f);
    const __m512i maskF0 = _mm512_set1_epi16(0x00f0);
    const __m256i mask0F_256 = _mm256_set1_epi16(0x000f);
    const __m256i maskF0_256 = _mm256_set1_epi16(0x00f0);
    const __m256i vthr = _mm256_set1_epi16(thr);
    __m256i t0 = _mm256_setzero_si256(), t1 = _mm256_setzero_si256(),
            t2 = _mm256_setzero_si256(), t3 = _mm256_setzero_si256();
    int p = 0;
    while (p < planes) {
        int pe = p + q_chunk;
        if (pe > planes) pe = planes;
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512(),
                a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        // Unlike the 1-block kernel (which advances `p` directly), the 4-block kernel walks
        // the chunk with a local `pchunk` so all four blocks step in lockstep over the SAME
        // planes, then syncs `p = pchunk` once at the chunk end. Invariant: on loop exit
        // pchunk == pe, so `p` always lands on the next chunk boundary.
        int pchunk = p;
        for (; pchunk + 1 < pe; pchunk += 2) {
            __m512i lookup = _mm512_loadu_si512((const __m512i*)(lp + (size_t)pchunk * 32));
#define _GPQ4Q4_512(BLK, A) do { \
            __m512i pk = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)((BLK) + (size_t)pchunk * 16))); \
            __m512i lo = _mm512_and_si512(pk, mask0F); \
            __m512i hi = _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4); \
            A = _mm512_adds_epu8(A, _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi))); \
        } while (0)
            _GPQ4Q4_512(b0, a0); _GPQ4Q4_512(b1, a1); _GPQ4Q4_512(b2, a2); _GPQ4Q4_512(b3, a3);
#undef _GPQ4Q4_512
        }
#define _GPQ4FOLD(A, T) do { \
        __m256i lo0 = _mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(A, 0)); \
        __m256i lo1 = _mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(A, 1)); \
        __m256i lo2 = _mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(A, 2)); \
        __m256i lo3 = _mm256_cvtepu8_epi16(_mm512_extracti32x4_epi32(A, 3)); \
        T = _mm256_adds_epu16(T, _mm256_adds_epu16(_mm256_adds_epu16(lo0, lo1), \
                                                   _mm256_adds_epu16(lo2, lo3))); \
    } while (0)
        _GPQ4FOLD(a0, t0); _GPQ4FOLD(a1, t1); _GPQ4FOLD(a2, t2); _GPQ4FOLD(a3, t3);
#undef _GPQ4FOLD
        // Trailing single plane (256-bit) if the chunk had an odd count.
        if (pchunk < pe) {
            __m256i lookup = _mm256_loadu_si256((const __m256i*)(lp + (size_t)pchunk * 32));
#define _GPQ4TAIL(BLK, T) do { \
            __m256i pk = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)((BLK) + (size_t)pchunk * 16))); \
            __m256i obj = _mm256_or_si256(_mm256_and_si256(pk, mask0F_256), \
                                          _mm256_slli_epi16(_mm256_and_si256(pk, maskF0_256), 4)); \
            __m256i v = _mm256_shuffle_epi8(lookup, obj); \
            T = _mm256_adds_epu16(T, _mm256_adds_epu16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 0)), \
                                                       _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1)))); \
        } while (0)
            _GPQ4TAIL(b0, t0); _GPQ4TAIL(b1, t1); _GPQ4TAIL(b2, t2); _GPQ4TAIL(b3, t3);
#undef _GPQ4TAIL
            ++pchunk;
        }
        p = pchunk;
    }
    auto mk = [&](const __m256i T, uint32_t vm) -> uint32_t {
        return (~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi16(T, vthr))))
               & 0x55555555u & vm;
    };
    s0 = mk(t0, vm0); s1 = mk(t1, vm1); s2 = mk(t2, vm2); s3 = mk(t3, vm3);
}
#endif // __AVX512BW__

// ISA dispatch for the b-bit filter kernels: AVX-512BW > AVX2.
inline uint32_t gpq4_scan_block_q4_et(
        const uint8_t* __restrict block, const RoutingPQLUT& lut,
        int16_t thr, uint32_t valid_mask) {
#if defined(__AVX512BW__)
    return gpq4_scan_block_q4_et_avx512(block, lut, thr, valid_mask);
#else
    return gpq4_scan_block_q4_et_avx2(block, lut, thr, valid_mask);
#endif
}

inline void gpq4_scan_q4_4block(
        const uint8_t* b0, const uint8_t* b1, const uint8_t* b2, const uint8_t* b3,
        const RoutingPQLUT& lut, int16_t thr,
        uint32_t vm0, uint32_t vm1, uint32_t vm2, uint32_t vm3,
        uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3) {
#if defined(__AVX512BW__)
    gpq4_scan_q4_avx512_4block(b0, b1, b2, b3, lut, thr, vm0, vm1, vm2, vm3, s0, s1, s2, s3);
#else
    gpq4_scan_q4_avx2_4block(b0, b1, b2, b3, lut, thr, vm0, vm1, vm2, vm3, s0, s1, s2, s3);
#endif
}
#endif // __AVX2__

// ===========================================================================
// Wave 3: 32-vector FastScan block layout for ScanTier.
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
    for (int n = 0; n < lim; ++n) {
        const int hi = (n >= 16);
        const int j  = n & 15;
        for (int s = 0; s < M; ++s) {
            const int plane = s >> 1;
            const int half  = (s & 1) * 16;
            const uint8_t code = codes[static_cast<size_t>(n) * M + s] & 0x0f;
            uint8_t& dst = block32[static_cast<size_t>(plane) * 32 + half + j];
            if (hi) dst |= static_cast<uint8_t>(code << 4);
            else    dst |= code;
        }
    }
}

inline void gpq4_batch32_i16_scalar(const uint8_t* block32, const RoutingPQLUT& lut,
                                    uint16_t* out_acc /* [32] */) {
    const int planes = (lut.M + 1) / 2;
    const uint8_t* lp = lut.planes.data();
    for (int n = 0; n < 32; ++n) {
        uint32_t acc = 0;
        const int hi = (n >= 16);
        const int j  = n & 15;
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
// Exact 8-bit LUT sum over 32 vectors -> two 16xu16 registers (0..15, 16..31).
// Valid up to M <= 256 (max sum = 256 * 255 = 65280 <= UINT16_MAX).
inline void gpq4_batch32_i16_avx2(
        const uint8_t* __restrict block32,
        const RoutingPQLUT& lut,
        __m256i& out_0_15, __m256i& out_16_31) {
    const int planes = (lut.M + 1) / 2;
    const __m256i mask0F  = _mm256_set1_epi8(0x0f);
    const __m256i byte_lo = _mm256_set1_epi16(0x00ff);
    __m256i ae_lo = _mm256_setzero_si256(), ao_lo = _mm256_setzero_si256();
    __m256i ae_hi = _mm256_setzero_si256(), ao_hi = _mm256_setzero_si256();
    const uint8_t* lp = lut.planes.data();
    for (int p = 0; p < planes; ++p) {
        __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + static_cast<size_t>(p) * 32));
        __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block32 + static_cast<size_t>(p) * 32));
        __m256i v0 = _mm256_shuffle_epi8(lookup, _mm256_and_si256(packed, mask0F));
        __m256i v1 = _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F));
        ae_lo = _mm256_adds_epu16(ae_lo, _mm256_and_si256(v0, byte_lo));
        ao_lo = _mm256_adds_epu16(ao_lo, _mm256_srli_epi16(v0, 8));
        ae_hi = _mm256_adds_epu16(ae_hi, _mm256_and_si256(v1, byte_lo));
        ao_hi = _mm256_adds_epu16(ao_hi, _mm256_srli_epi16(v1, 8));
    }
    auto fixup16 = [](__m256i ae, __m256i ao) -> __m256i {
        __m128i out_even = _mm_add_epi16(_mm256_extracti128_si256(ae, 0),
                                         _mm256_extracti128_si256(ae, 1));
        __m128i out_odd  = _mm_add_epi16(_mm256_extracti128_si256(ao, 0),
                                         _mm256_extracti128_si256(ao, 1));
        return _mm256_set_m128i(_mm_unpackhi_epi16(out_even, out_odd),
                                _mm_unpacklo_epi16(out_even, out_odd));
    };
    out_0_15  = fixup16(ae_lo, ao_lo);
    out_16_31 = fixup16(ae_hi, ao_hi);
}

inline void gpq4_batch32_i16(
        const uint8_t* __restrict block32,
        const RoutingPQLUT& lut,
        __m256i& out_0_15, __m256i& out_16_31) {
    gpq4_batch32_i16_avx2(block32, lut, out_0_15, out_16_31);
}

// AVX2 32-vector b-bit FastScan filter with partial-sum early termination.
// Returns 32-bit survivor mask (bit n == 1 iff valid lane n has acc_qb[n] <= thr).
inline uint32_t gpq4_scan_block32_q4_et_avx2(
        const uint8_t* __restrict block32,
        const RoutingPQLUT& lut,
        int16_t thr, uint32_t valid_mask32) {
    const int planes  = (lut.M + 1) / 2;
    const int q_chunk = gpq4_q4_chunk(lut.q4_shift);
    const uint8_t* lp = lut.planes_q4.data();
    const __m256i mask0F = _mm256_set1_epi8(0x0f);
    const __m256i vthr   = _mm256_set1_epi16(thr);
    __m256i acc16_lo = _mm256_setzero_si256();
    __m256i acc16_hi = _mm256_setzero_si256();
    int p = 0;
    while (p < planes) {
        int pe = p + q_chunk;
        if (pe > planes) pe = planes;
        __m256i accu8_lo = _mm256_setzero_si256();
        __m256i accu8_hi = _mm256_setzero_si256();
        for (; p < pe; ++p) {
            __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + static_cast<size_t>(p) * 32));
            __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block32 + static_cast<size_t>(p) * 32));
            __m256i idx_lo = _mm256_and_si256(packed, mask0F);
            __m256i idx_hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F);
            accu8_lo = _mm256_adds_epu8(accu8_lo, _mm256_shuffle_epi8(lookup, idx_lo));
            accu8_hi = _mm256_adds_epu8(accu8_hi, _mm256_shuffle_epi8(lookup, idx_hi));
        }
        acc16_lo = _mm256_adds_epu16(acc16_lo, _mm256_adds_epu16(
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(accu8_lo, 0)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(accu8_lo, 1))));
        acc16_hi = _mm256_adds_epu16(acc16_hi, _mm256_adds_epu16(
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(accu8_hi, 0)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(accu8_hi, 1))));
        __m256i c_lo = _mm256_cmpgt_epi16(acc16_lo, vthr);
        __m256i c_hi = _mm256_cmpgt_epi16(acc16_hi, vthr);
        __m256i rej8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(c_lo, c_hi), 0xD8);
        uint32_t surv = (~static_cast<uint32_t>(_mm256_movemask_epi8(rej8))) & valid_mask32;
        if (!surv) return 0u;
        if (p >= planes) return surv;
    }
    return (thr >= 0) ? valid_mask32 : 0u;
}

inline uint32_t gpq4_scan_block32_q4_et(
        const uint8_t* __restrict block32,
        const RoutingPQLUT& lut,
        int16_t thr, uint32_t valid_mask32) {
    return gpq4_scan_block32_q4_et_avx2(block32, lut, thr, valid_mask32);
}

inline int gpq4_scan_ee_min_planes() {
    static const int v = []() {
        const char* s = std::getenv("AF_SCAN_EE_MIN_PLANES");
        return s ? std::max(1, std::atoi(s)) : 24;
    }();
    return v;
}

// Bitmask of lanes where acc16 <= eps_q (valid_mask32-masked).
inline uint32_t gpq4_cmp_mask32(__m256i lo, __m256i hi, __m256i veps, uint32_t valid_mask32) {
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    const uint32_t m_lo = static_cast<uint32_t>(_mm256_cmpgt_epi16_mask(lo, veps));
    const uint32_t m_hi = static_cast<uint32_t>(_mm256_cmpgt_epi16_mask(hi, veps));
    return (~(m_lo | (m_hi << 16))) & valid_mask32;
#else
    __m256i rej8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(
        _mm256_cmpgt_epi16(lo, veps), _mm256_cmpgt_epi16(hi, veps)), 0xD8);
    return (~static_cast<uint32_t>(_mm256_movemask_epi8(rej8))) & valid_mask32;
#endif
}

// Continue scanning a single block from p_start..planes when a sibling exited early.
template <int QChunk>
inline uint32_t gpq4_finish_block32_q_avx2(
        const uint8_t* __restrict block32, const uint8_t* __restrict lp,
        int p, int planes, __m256i veps_q, uint32_t valid_mask32,
        __m256i& acc16_lo, __m256i& acc16_hi) {
    const __m256i mask0F = _mm256_set1_epi8(0x0f);
    auto fold32 = [](__m256i& t, __m256i u) __attribute__((always_inline)) {
        t = _mm256_adds_epu16(t, _mm256_adds_epu16(
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(u)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(u, 1))));
    };
    if constexpr (QChunk == 1) {
        for (; p < planes; ++p) {
            const size_t off = static_cast<size_t>(p) * 32;
            __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + off));
            __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block32 + off));
            fold32(acc16_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(packed, mask0F)));
            fold32(acc16_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F)));
            if (((p + 1) & 7) == 0 && p + 2 < planes) {
                if (gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32) == 0u) return 0u;
            }
        }
    } else {
        for (; p < planes; ) {
            int pe = p + QChunk;
            if (pe > planes) pe = planes;
            __m256i u_lo = _mm256_setzero_si256(), u_hi = _mm256_setzero_si256();
            for (; p < pe; ++p) {
                const size_t off = static_cast<size_t>(p) * 32;
                __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + off));
                __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block32 + off));
                u_lo = _mm256_adds_epu8(u_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(packed, mask0F)));
                u_hi = _mm256_adds_epu8(u_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F)));
            }
            fold32(acc16_lo, u_lo);
            fold32(acc16_hi, u_hi);
            if ((p & 7) == 0 && p + 1 < planes) {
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
inline uint32_t gpq4_scan_block32_q_avx2(
        const uint8_t* __restrict block32,
        const RoutingPQLUT& lut,
        const __m256i veps_q, uint32_t valid_mask32,
        __m256i& acc_lo_out, __m256i& acc_hi_out) {
    const int planes = (lut.M + 1) / 2;
    const uint8_t* lp = lut.planes.data();
    const __m256i mask0F = _mm256_set1_epi8(0x0f);
    const bool chk = (static_cast<uint32_t>(_mm256_cvtsi256_si32(veps_q)) != 0x7FFF7FFFu) && (planes >= gpq4_scan_ee_min_planes());
    __m256i acc16_lo = _mm256_setzero_si256();
    __m256i acc16_hi = _mm256_setzero_si256();
    auto fold32 = [](__m256i& t, __m256i u) __attribute__((always_inline)) {
        t = _mm256_adds_epu16(t, _mm256_adds_epu16(
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(u)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(u, 1))));
    };
    if constexpr (QChunk == 1) {
        for (int p = 0; p < planes; ++p) {
            __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + static_cast<size_t>(p) * 32));
            __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block32 + static_cast<size_t>(p) * 32));
            fold32(acc16_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(packed, mask0F)));
            fold32(acc16_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F)));
            if (chk && ((p + 1) & 7) == 0 && p + 2 < planes) {
                if (gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32) == 0u) {
                    acc_lo_out = acc16_lo; acc_hi_out = acc16_hi; return 0u;
                }
            }
        }
    } else {
        for (int p = 0; p < planes; ) {
            int pe = p + QChunk;
            if (pe > planes) pe = planes;
            __m256i accu8_lo = _mm256_setzero_si256();
            __m256i accu8_hi = _mm256_setzero_si256();
            for (; p < pe; ++p) {
                __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + static_cast<size_t>(p) * 32));
                __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block32 + static_cast<size_t>(p) * 32));
                __m256i idx_lo = _mm256_and_si256(packed, mask0F);
                __m256i idx_hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F);
                accu8_lo = _mm256_adds_epu8(accu8_lo, _mm256_shuffle_epi8(lookup, idx_lo));
                accu8_hi = _mm256_adds_epu8(accu8_hi, _mm256_shuffle_epi8(lookup, idx_hi));
            }
            fold32(acc16_lo, accu8_lo);
            fold32(acc16_hi, accu8_hi);
            if (chk && (p & 7) == 0 && p + 1 < planes) {
                if (gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32) == 0u) {
                    acc_lo_out = acc16_lo; acc_hi_out = acc16_hi; return 0u;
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
inline void gpq4_scan_2block32_q_avx2(
        const uint8_t* __restrict b0, const uint8_t* __restrict b1,
        const RoutingPQLUT& lut, int16_t eps_q,
        uint32_t vm0, uint32_t vm1,
        uint32_t& surv0, uint32_t& surv1,
        __m256i& a0_lo, __m256i& a0_hi,
        __m256i& a1_lo, __m256i& a1_hi) {
    const int planes = (lut.M + 1) / 2;
    const uint8_t* lp = lut.planes.data();
    const __m256i mask0F = _mm256_set1_epi8(0x0f);
    const __m256i veps_q = _mm256_set1_epi16(eps_q);
    const bool chk = (eps_q < 32767) && (planes >= gpq4_scan_ee_min_planes());
    __m256i t0_lo = _mm256_setzero_si256(), t0_hi = _mm256_setzero_si256();
    __m256i t1_lo = _mm256_setzero_si256(), t1_hi = _mm256_setzero_si256();
    auto fold32 = [](__m256i& t, __m256i u) __attribute__((always_inline)) {
        t = _mm256_adds_epu16(t, _mm256_adds_epu16(
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(u)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(u, 1))));
    };
    for (int p = 0; p < planes; ) {
        int pe = p + QChunk;
        if (pe > planes) pe = planes;
        __m256i u0_lo = _mm256_setzero_si256(), u0_hi = _mm256_setzero_si256();
        __m256i u1_lo = _mm256_setzero_si256(), u1_hi = _mm256_setzero_si256();
        for (; p < pe; ++p) {
            __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + static_cast<size_t>(p) * 32));
            __m256i pk0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + static_cast<size_t>(p) * 32));
            __m256i pk1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + static_cast<size_t>(p) * 32));
            u0_lo = _mm256_adds_epu8(u0_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk0, mask0F)));
            u0_hi = _mm256_adds_epu8(u0_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask0F)));
            u1_lo = _mm256_adds_epu8(u1_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk1, mask0F)));
            u1_hi = _mm256_adds_epu8(u1_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk1, 4), mask0F)));
        }
        fold32(t0_lo, u0_lo); fold32(t0_hi, u0_hi);
        fold32(t1_lo, u1_lo); fold32(t1_hi, u1_hi);
        if (chk && (p & 7) == 0 && p + 1 < planes) {
            const uint32_t s0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps_q, vm0);
            const uint32_t s1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps_q, vm1);
            if ((s0 | s1) == 0u) {
                surv0 = 0u; surv1 = 0u;
                a0_lo = t0_lo; a0_hi = t0_hi; a1_lo = t1_lo; a1_hi = t1_hi;
                return;
            }
            if (s0 == 0u) {
                surv0 = 0u; a0_lo = t0_lo; a0_hi = t0_hi;
                surv1 = gpq4_finish_block32_q_avx2<QChunk>(b1, lp, p, planes, veps_q, vm1, t1_lo, t1_hi);
                a1_lo = t1_lo; a1_hi = t1_hi;
                return;
            }
            if (s1 == 0u) {
                surv1 = 0u; a1_lo = t1_lo; a1_hi = t1_hi;
                surv0 = gpq4_finish_block32_q_avx2<QChunk>(b0, lp, p, planes, veps_q, vm0, t0_lo, t0_hi);
                a0_lo = t0_lo; a0_hi = t0_hi;
                return;
            }
        }
    }
    a0_lo = t0_lo; a0_hi = t0_hi;
    a1_lo = t1_lo; a1_hi = t1_hi;
    surv0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps_q, vm0);
    surv1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps_q, vm1);
}

// Continue scanning a 2-query shared block from p_start..planes when siblings exit early.
template <int QChunk>
inline void gpq4_finish_block32_2q_avx2(
        const uint8_t* __restrict b0,
        const uint8_t* __restrict lp0, const uint8_t* __restrict lp1,
        int p, int planes,
        int16_t eps0, int16_t eps1, uint32_t valid_mask32,
        uint32_t& surv0, uint32_t& surv1,
        __m256i& t0_lo, __m256i& t0_hi,
        __m256i& t1_lo, __m256i& t1_hi) {
    const __m256i mask0F = _mm256_set1_epi8(0x0f);
    const __m256i veps0 = _mm256_set1_epi16(eps0);
    const __m256i veps1 = _mm256_set1_epi16(eps1);
    const bool chk0 = (eps0 < 32767) && (planes >= gpq4_scan_ee_min_planes()), chk1 = (eps1 < 32767) && (planes >= gpq4_scan_ee_min_planes());
    auto fold32 = [](__m256i& t, __m256i u) __attribute__((always_inline)) {
        t = _mm256_adds_epu16(t, _mm256_adds_epu16(
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(u)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(u, 1))));
    };
    auto check_ee = [&](int p_next) __attribute__((always_inline)) -> bool {
        if ((chk0 || chk1) && (p_next & 7) == 0 && p_next + 1 < planes) {
            const uint32_t s0 = chk0 ? gpq4_cmp_mask32(t0_lo, t0_hi, veps0, valid_mask32) : valid_mask32;
            const uint32_t s1 = chk1 ? gpq4_cmp_mask32(t1_lo, t1_hi, veps1, valid_mask32) : valid_mask32;
            if ((s0 | s1) == 0u) { surv0 = 0u; surv1 = 0u; return true; }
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
        for (; p < planes; ) {
            const size_t off = static_cast<size_t>(p) * 32;
            __m256i pk   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            __m256i i_lo = _mm256_and_si256(pk, mask0F);
            __m256i i_hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F);
            __m256i lu0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp0 + off));
            __m256i lu1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp1 + off));
            fold32(t0_lo, _mm256_shuffle_epi8(lu0, i_lo));
            fold32(t0_hi, _mm256_shuffle_epi8(lu0, i_hi));
            fold32(t1_lo, _mm256_shuffle_epi8(lu1, i_lo));
            fold32(t1_hi, _mm256_shuffle_epi8(lu1, i_hi));
            ++p;
            if (check_ee(p)) return;
        }
    } else {
        for (; p < planes; ) {
            int pe = p + QChunk;
            if (pe > planes) pe = planes;
            __m256i u0_lo = _mm256_setzero_si256(), u0_hi = _mm256_setzero_si256();
            __m256i u1_lo = _mm256_setzero_si256(), u1_hi = _mm256_setzero_si256();
            for (; p < pe; ++p) {
                const size_t off = static_cast<size_t>(p) * 32;
                __m256i pk   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
                __m256i i_lo = _mm256_and_si256(pk, mask0F);
                __m256i i_hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F);
                __m256i lu0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp0 + off));
                __m256i lu1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp1 + off));
                u0_lo = _mm256_adds_epu8(u0_lo, _mm256_shuffle_epi8(lu0, i_lo));
                u0_hi = _mm256_adds_epu8(u0_hi, _mm256_shuffle_epi8(lu0, i_hi));
                u1_lo = _mm256_adds_epu8(u1_lo, _mm256_shuffle_epi8(lu1, i_lo));
                u1_hi = _mm256_adds_epu8(u1_hi, _mm256_shuffle_epi8(lu1, i_hi));
            }
            fold32(t0_lo, u0_lo); fold32(t0_hi, u0_hi);
            fold32(t1_lo, u1_lo); fold32(t1_hi, u1_hi);
            if (check_ee(p)) return;
        }
    }
    surv0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps0, valid_mask32);
    surv1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps1, valid_mask32);
}

// 1-pass 2-query shared-block (1x32 vectors vs 2 queries): loads each 32B block plane ONCE
// and evaluates against both lut0 and lut1 simultaneously (halves DRAM bandwidth in batch mode).
template <int QChunk>
inline void gpq4_scan_block32_2q_avx2(
        const uint8_t* __restrict b0,
        const RoutingPQLUT& lut0, const RoutingPQLUT& lut1,
        int16_t eps0, int16_t eps1,
        uint32_t valid_mask32,
        uint32_t& surv0, uint32_t& surv1,
        __m256i& a0_lo, __m256i& a0_hi,
        __m256i& a1_lo, __m256i& a1_hi) {
    a0_lo = _mm256_setzero_si256(); a0_hi = _mm256_setzero_si256();
    a1_lo = _mm256_setzero_si256(); a1_hi = _mm256_setzero_si256();
    gpq4_finish_block32_2q_avx2<QChunk>(
        b0, lut0.planes.data(), lut1.planes.data(), 0, (lut0.M + 1) / 2,
        eps0, eps1, valid_mask32, surv0, surv1, a0_lo, a0_hi, a1_lo, a1_hi);
}

// 1-pass 4-query shared-block (1x32 vectors vs 4 queries): loads each 32B block plane ONCE
// and evaluates against lut0..lut3 with monotonic 8-plane early exit and 1/2-survivor pruning.
template <int QChunk>
inline void gpq4_scan_block32_4q_avx2(
        const uint8_t* __restrict b0,
        const RoutingPQLUT& lut0, const RoutingPQLUT& lut1,
        const RoutingPQLUT& lut2, const RoutingPQLUT& lut3,
        int16_t eps0, int16_t eps1, int16_t eps2, int16_t eps3,
        uint32_t valid_mask32,
        uint32_t& surv0, uint32_t& surv1, uint32_t& surv2, uint32_t& surv3,
        __m256i& a0_lo, __m256i& a0_hi, __m256i& a1_lo, __m256i& a1_hi,
        __m256i& a2_lo, __m256i& a2_hi, __m256i& a3_lo, __m256i& a3_hi) {
    const int planes = (lut0.M + 1) / 2;
    const uint8_t* lps[4] = {
        lut0.planes.data(), lut1.planes.data(), lut2.planes.data(), lut3.planes.data()
    };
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
    auto fold32 = [](__m256i& dst, __m256i u) __attribute__((always_inline)) {
        dst = _mm256_adds_epu16(dst, _mm256_adds_epu16(
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(u)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(u, 1))));
    };
    auto check_ee = [&](int p_next) __attribute__((always_inline)) -> bool {
        if (!any_chk || (p_next & 7) != 0 || p_next + 1 >= planes) return false;
        const uint32_t s[4] = {
            chk0 ? gpq4_cmp_mask32(t[0], t[1], _mm256_set1_epi16(eps0), valid_mask32) : valid_mask32,
            chk1 ? gpq4_cmp_mask32(t[2], t[3], _mm256_set1_epi16(eps1), valid_mask32) : valid_mask32,
            chk2 ? gpq4_cmp_mask32(t[4], t[5], _mm256_set1_epi16(eps2), valid_mask32) : valid_mask32,
            chk3 ? gpq4_cmp_mask32(t[6], t[7], _mm256_set1_epi16(eps3), valid_mask32) : valid_mask32
        };
        const unsigned alive = (s[0] ? 1u : 0u) | (s[1] ? 2u : 0u) | (s[2] ? 4u : 0u) | (s[3] ? 8u : 0u);
        const int n_alive = __builtin_popcount(alive);
        if (n_alive == 0) {
            surv0 = 0u; surv1 = 0u; surv2 = 0u; surv3 = 0u;
            a0_lo = t[0]; a0_hi = t[1]; a1_lo = t[2]; a1_hi = t[3];
            a2_lo = t[4]; a2_hi = t[5]; a3_lo = t[6]; a3_hi = t[7];
            return true;
        }
        if (n_alive <= 2) {
            uint32_t* const sp[4] = {&surv0, &surv1, &surv2, &surv3};
            __m256i*  const ap_lo[4] = {&a0_lo, &a1_lo, &a2_lo, &a3_lo};
            __m256i*  const ap_hi[4] = {&a0_hi, &a1_hi, &a2_hi, &a3_hi};
            for (int q = 0; q < 4; ++q) {
                if (!(alive & (1u << q))) {
                    *sp[q] = 0u;
                    *ap_lo[q] = t[2 * q];
                    *ap_hi[q] = t[2 * q + 1];
                }
            }
            if (n_alive == 1) {
                const int q0 = __builtin_ctz(alive);
                *ap_lo[q0] = t[2 * q0];
                *ap_hi[q0] = t[2 * q0 + 1];
                *sp[q0] = gpq4_finish_block32_q_avx2<QChunk>(
                    b0, lps[q0], p_next, planes, _mm256_set1_epi16(eps[q0]), valid_mask32, *ap_lo[q0], *ap_hi[q0]);
                return true;
            }
            unsigned m = alive;
            const int q0 = __builtin_ctz(m); m &= m - 1;
            const int q1 = __builtin_ctz(m);
            *ap_lo[q0] = t[2 * q0]; *ap_hi[q0] = t[2 * q0 + 1];
            *ap_lo[q1] = t[2 * q1]; *ap_hi[q1] = t[2 * q1 + 1];
            gpq4_finish_block32_2q_avx2<QChunk>(
                b0, lps[q0], lps[q1], p_next, planes, eps[q0], eps[q1], valid_mask32,
                *sp[q0], *sp[q1], *ap_lo[q0], *ap_hi[q0], *ap_lo[q1], *ap_hi[q1]);
            return true;
        }
        return false;
    };
    if constexpr (QChunk == 1) {
        for (int p = 0; p < planes; ++p) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i pk   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            const __m256i i_lo = _mm256_and_si256(pk, mask0F);
            const __m256i i_hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F);
            __m256i lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lps[0] + off));
            fold32(t[0], _mm256_shuffle_epi8(lu, i_lo));
            fold32(t[1], _mm256_shuffle_epi8(lu, i_hi));
            lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lps[1] + off));
            fold32(t[2], _mm256_shuffle_epi8(lu, i_lo));
            fold32(t[3], _mm256_shuffle_epi8(lu, i_hi));
            lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lps[2] + off));
            fold32(t[4], _mm256_shuffle_epi8(lu, i_lo));
            fold32(t[5], _mm256_shuffle_epi8(lu, i_hi));
            lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lps[3] + off));
            fold32(t[6], _mm256_shuffle_epi8(lu, i_lo));
            fold32(t[7], _mm256_shuffle_epi8(lu, i_hi));
            if (check_ee(p + 1)) return;
        }
    } else {
        for (int p = 0; p < planes; ) {
            int pe = p + QChunk;
            if (pe > planes) pe = planes;
            __m256i u0_lo = _mm256_setzero_si256(), u0_hi = _mm256_setzero_si256();
            __m256i u1_lo = _mm256_setzero_si256(), u1_hi = _mm256_setzero_si256();
            __m256i u2_lo = _mm256_setzero_si256(), u2_hi = _mm256_setzero_si256();
            __m256i u3_lo = _mm256_setzero_si256(), u3_hi = _mm256_setzero_si256();
            for (; p < pe; ++p) {
                const size_t off = static_cast<size_t>(p) * 32;
                const __m256i pk   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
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
            fold32(t[0], u0_lo); fold32(t[1], u0_hi);
            fold32(t[2], u1_lo); fold32(t[3], u1_hi);
            fold32(t[4], u2_lo); fold32(t[5], u2_hi);
            fold32(t[6], u3_lo); fold32(t[7], u3_hi);
            if (check_ee(p)) return;
        }
    }
    a0_lo = t[0]; a0_hi = t[1]; a1_lo = t[2]; a1_hi = t[3];
    a2_lo = t[4]; a2_hi = t[5]; a3_lo = t[6]; a3_hi = t[7];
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
    const __m512i s  = _mm512_adds_epu16(lo, hi);
    t = _mm256_adds_epu16(t, _mm256_adds_epu16(
            _mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1)));
}

template <int QChunk>
inline uint32_t gpq4_finish_block32_q_avx512(
        const uint8_t* __restrict block32, const uint8_t* __restrict lp,
        int p, int planes, __m256i veps_q, uint32_t valid_mask32,
        __m256i& acc16_lo, __m256i& acc16_hi) {
    const __m512i mask0F5 = _mm512_set1_epi8(0x0f);
    const __m256i mask0F2 = _mm256_set1_epi8(0x0f);
    auto fold512 = [](__m256i& t, __m512i u) __attribute__((always_inline)) { gpq4_fold512_u8_to_u16(t, u); };
    auto fold256 = [](__m256i& t, __m256i v) __attribute__((always_inline)) {
        t = _mm256_adds_epu16(t, _mm256_adds_epu16(
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1))));
    };
    for (; p < planes; ) {
        const int pe = std::min(planes, p + 2 * QChunk);
        __m512i accu8_lo = _mm512_setzero_si512();
        __m512i accu8_hi = _mm512_setzero_si512();
        for (; p + 1 < pe; p += 2) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m512i lookup = _mm512_loadu_si512(reinterpret_cast<const void*>(lp + off));
            const __m512i packed = _mm512_loadu_si512(reinterpret_cast<const void*>(block32 + off));
            accu8_lo = _mm512_adds_epu8(accu8_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(packed, mask0F5)));
            accu8_hi = _mm512_adds_epu8(accu8_hi, _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask0F5)));
        }
        fold512(acc16_lo, accu8_lo);
        fold512(acc16_hi, accu8_hi);
        if (p < pe) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + off));
            const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block32 + off));
            fold256(acc16_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(packed, mask0F2)));
            fold256(acc16_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F2)));
            ++p;
        }
        if ((p & 7) == 0 && p + 1 < planes) {
            if (gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32) == 0u) return 0u;
        }
    }
    return gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32);
}

// AVX-512BW 1-pass 32-vector FastScan: processes 2 planes per iteration across all 4 128-bit lanes
// of a ZMM register (each lane accumulates at most QChunk values <= max_q -> no uint8 overflow),
// then folds the 4 lanes + any trailing single plane into 16x uint16 accumulators.
template <int QChunk>
inline uint32_t gpq4_scan_block32_q_avx512(
        const uint8_t* __restrict block32,
        const RoutingPQLUT& lut,
        const __m256i veps_q, uint32_t valid_mask32,
        __m256i& acc_lo_out, __m256i& acc_hi_out) {
    const int planes = (lut.M + 1) / 2;
    const uint8_t* lp = lut.planes.data();
    const __m512i mask0F5 = _mm512_set1_epi8(0x0f);
    const __m256i mask0F2 = _mm256_set1_epi8(0x0f);
    const bool chk = (static_cast<uint32_t>(_mm256_cvtsi256_si32(veps_q)) != 0x7FFF7FFFu) && (planes >= gpq4_scan_ee_min_planes());
    __m256i acc16_lo = _mm256_setzero_si256();
    __m256i acc16_hi = _mm256_setzero_si256();
    auto fold512 = [](__m256i& t, __m512i u) __attribute__((always_inline)) { gpq4_fold512_u8_to_u16(t, u); };
    auto fold256 = [](__m256i& t, __m256i v) __attribute__((always_inline)) {
        t = _mm256_adds_epu16(t, _mm256_adds_epu16(
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1))));
    };
    for (int p = 0; p < planes; ) {
        const int pe = std::min(planes, p + 2 * QChunk);
        __m512i accu8_lo = _mm512_setzero_si512();
        __m512i accu8_hi = _mm512_setzero_si512();
        for (; p + 1 < pe; p += 2) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m512i lookup = _mm512_loadu_si512(reinterpret_cast<const void*>(lp + off));
            const __m512i packed = _mm512_loadu_si512(reinterpret_cast<const void*>(block32 + off));
            accu8_lo = _mm512_adds_epu8(accu8_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(packed, mask0F5)));
            accu8_hi = _mm512_adds_epu8(accu8_hi, _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(packed, 4), mask0F5)));
        }
        fold512(acc16_lo, accu8_lo);
        fold512(acc16_hi, accu8_hi);
        if (p < pe) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + off));
            const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block32 + off));
            fold256(acc16_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(packed, mask0F2)));
            fold256(acc16_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0F2)));
            ++p;
        }
        if (chk && (p & 7) == 0 && p + 1 < planes) {
            if (gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32) == 0u) {
                acc_lo_out = acc16_lo; acc_hi_out = acc16_hi; return 0u;
            }
        }
    }
    acc_lo_out = acc16_lo;
    acc_hi_out = acc16_hi;
    return gpq4_cmp_mask32(acc16_lo, acc16_hi, veps_q, valid_mask32);
}

template <int QChunk>
inline void gpq4_scan_2block32_q_avx512(
        const uint8_t* __restrict b0, const uint8_t* __restrict b1,
        const RoutingPQLUT& lut, int16_t eps_q,
        uint32_t vm0, uint32_t vm1,
        uint32_t& surv0, uint32_t& surv1,
        __m256i& a0_lo, __m256i& a0_hi,
        __m256i& a1_lo, __m256i& a1_hi) {
    const int planes = (lut.M + 1) / 2;
    const uint8_t* lp = lut.planes.data();
    const __m512i mask0F5 = _mm512_set1_epi8(0x0f);
    const __m256i mask0F2 = _mm256_set1_epi8(0x0f);
    const __m256i veps_q = _mm256_set1_epi16(eps_q);
    const bool chk = (eps_q < 32767) && (planes >= gpq4_scan_ee_min_planes());
    __m256i t0_lo = _mm256_setzero_si256(), t0_hi = _mm256_setzero_si256();
    __m256i t1_lo = _mm256_setzero_si256(), t1_hi = _mm256_setzero_si256();
    auto fold512 = [](__m256i& t, __m512i u) __attribute__((always_inline)) { gpq4_fold512_u8_to_u16(t, u); };
    auto fold256 = [](__m256i& t, __m256i v) __attribute__((always_inline)) {
        t = _mm256_adds_epu16(t, _mm256_adds_epu16(
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1))));
    };
    for (int p = 0; p < planes; ) {
        const int pe = std::min(planes, p + 2 * QChunk);
        __m512i u0_lo = _mm512_setzero_si512(), u0_hi = _mm512_setzero_si512();
        __m512i u1_lo = _mm512_setzero_si512(), u1_hi = _mm512_setzero_si512();
        for (; p + 1 < pe; p += 2) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m512i lookup = _mm512_loadu_si512(reinterpret_cast<const void*>(lp + off));
            const __m512i pk0 = _mm512_loadu_si512(reinterpret_cast<const void*>(b0 + off));
            const __m512i pk1 = _mm512_loadu_si512(reinterpret_cast<const void*>(b1 + off));
            u0_lo = _mm512_adds_epu8(u0_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(pk0, mask0F5)));
            u0_hi = _mm512_adds_epu8(u0_hi, _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(pk0, 4), mask0F5)));
            u1_lo = _mm512_adds_epu8(u1_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(pk1, mask0F5)));
            u1_hi = _mm512_adds_epu8(u1_hi, _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(pk1, 4), mask0F5)));
        }
        fold512(t0_lo, u0_lo); fold512(t0_hi, u0_hi);
        fold512(t1_lo, u1_lo); fold512(t1_hi, u1_hi);
        if (p < pe) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + off));
            const __m256i pk0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            const __m256i pk1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + off));
            fold256(t0_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk0, mask0F2)));
            fold256(t0_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask0F2)));
            fold256(t1_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk1, mask0F2)));
            fold256(t1_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk1, 4), mask0F2)));
            ++p;
        }
        if (chk && (p & 7) == 0 && p + 1 < planes) {
            const uint32_t s0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps_q, vm0);
            const uint32_t s1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps_q, vm1);
            if ((s0 | s1) == 0u) {
                surv0 = 0u; surv1 = 0u;
                a0_lo = t0_lo; a0_hi = t0_hi; a1_lo = t1_lo; a1_hi = t1_hi;
                return;
            }
            if (s0 == 0u) {
                surv0 = 0u; a0_lo = t0_lo; a0_hi = t0_hi;
                surv1 = gpq4_finish_block32_q_avx512<QChunk>(b1, lp, p, planes, veps_q, vm1, t1_lo, t1_hi);
                a1_lo = t1_lo; a1_hi = t1_hi;
                return;
            }
            if (s1 == 0u) {
                surv1 = 0u; a1_lo = t1_lo; a1_hi = t1_hi;
                surv0 = gpq4_finish_block32_q_avx512<QChunk>(b0, lp, p, planes, veps_q, vm0, t0_lo, t0_hi);
                a0_lo = t0_lo; a0_hi = t0_hi;
                return;
            }
        }
    }
    a0_lo = t0_lo; a0_hi = t0_hi;
    a1_lo = t1_lo; a1_hi = t1_hi;
    surv0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps_q, vm0);
    surv1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps_q, vm1);
}

template <int QChunk>
inline void gpq4_scan_4block32_q_avx512(
        const uint8_t* __restrict b0, const uint8_t* __restrict b1,
        const uint8_t* __restrict b2, const uint8_t* __restrict b3,
        const RoutingPQLUT& lut, int16_t eps_q,
        uint32_t vm0, uint32_t vm1, uint32_t vm2, uint32_t vm3,
        uint32_t& surv0, uint32_t& surv1, uint32_t& surv2, uint32_t& surv3,
        __m256i& a0_lo, __m256i& a0_hi,
        __m256i& a1_lo, __m256i& a1_hi,
        __m256i& a2_lo, __m256i& a2_hi,
        __m256i& a3_lo, __m256i& a3_hi) {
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
    auto fold512 = [](__m256i& t, __m512i u) __attribute__((always_inline)) { gpq4_fold512_u8_to_u16(t, u); };
    auto fold256 = [](__m256i& t, __m256i v) __attribute__((always_inline)) {
        t = _mm256_adds_epu16(t, _mm256_adds_epu16(
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1))));
    };
    for (int p = 0; p < planes; ) {
        const int pe = std::min(planes, p + 2 * QChunk);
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
                u0_hi = _mm512_adds_epu8(u0_hi, _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0F5)));
            }
            {
                const __m512i pk = _mm512_loadu_si512(reinterpret_cast<const void*>(b1 + off));
                u1_lo = _mm512_adds_epu8(u1_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(pk, mask0F5)));
                u1_hi = _mm512_adds_epu8(u1_hi, _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0F5)));
            }
            {
                const __m512i pk = _mm512_loadu_si512(reinterpret_cast<const void*>(b2 + off));
                u2_lo = _mm512_adds_epu8(u2_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(pk, mask0F5)));
                u2_hi = _mm512_adds_epu8(u2_hi, _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0F5)));
            }
            {
                const __m512i pk = _mm512_loadu_si512(reinterpret_cast<const void*>(b3 + off));
                u3_lo = _mm512_adds_epu8(u3_lo, _mm512_shuffle_epi8(lookup, _mm512_and_si512(pk, mask0F5)));
                u3_hi = _mm512_adds_epu8(u3_hi, _mm512_shuffle_epi8(lookup, _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0F5)));
            }
        }
        fold512(t0_lo, u0_lo); fold512(t0_hi, u0_hi);
        fold512(t1_lo, u1_lo); fold512(t1_hi, u1_hi);
        fold512(t2_lo, u2_lo); fold512(t2_hi, u2_hi);
        fold512(t3_lo, u3_lo); fold512(t3_hi, u3_hi);
        if (p < pe) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i lookup = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp + off));
            {
                const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
                fold256(t0_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk, mask0F2)));
                fold256(t0_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F2)));
            }
            {
                const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + off));
                fold256(t1_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk, mask0F2)));
                fold256(t1_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F2)));
            }
            {
                const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2 + off));
                fold256(t2_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk, mask0F2)));
                fold256(t2_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F2)));
            }
            {
                const __m256i pk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b3 + off));
                fold256(t3_lo, _mm256_shuffle_epi8(lookup, _mm256_and_si256(pk, mask0F2)));
                fold256(t3_hi, _mm256_shuffle_epi8(lookup, _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F2)));
            }
            ++p;
        }
        if (chk && (p & 7) == 0 && p + 1 < planes) {
            const uint32_t s0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps_q, vm0);
            const uint32_t s1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps_q, vm1);
            const uint32_t s2 = gpq4_cmp_mask32(t2_lo, t2_hi, veps_q, vm2);
            const uint32_t s3 = gpq4_cmp_mask32(t3_lo, t3_hi, veps_q, vm3);
            if (!(s0 && s1 && s2 && s3)) {
                surv0 = s0 ? gpq4_finish_block32_q_avx512<QChunk>(b0, lp, p, planes, veps_q, vm0, t0_lo, t0_hi) : 0u;
                surv1 = s1 ? gpq4_finish_block32_q_avx512<QChunk>(b1, lp, p, planes, veps_q, vm1, t1_lo, t1_hi) : 0u;
                surv2 = s2 ? gpq4_finish_block32_q_avx512<QChunk>(b2, lp, p, planes, veps_q, vm2, t2_lo, t2_hi) : 0u;
                surv3 = s3 ? gpq4_finish_block32_q_avx512<QChunk>(b3, lp, p, planes, veps_q, vm3, t3_lo, t3_hi) : 0u;
                a0_lo = t0_lo; a0_hi = t0_hi;
                a1_lo = t1_lo; a1_hi = t1_hi;
                a2_lo = t2_lo; a2_hi = t2_hi;
                a3_lo = t3_lo; a3_hi = t3_hi;
                return;
            }
        }
    }
    a0_lo = t0_lo; a0_hi = t0_hi;
    a1_lo = t1_lo; a1_hi = t1_hi;
    a2_lo = t2_lo; a2_hi = t2_hi;
    a3_lo = t3_lo; a3_hi = t3_hi;
    surv0 = gpq4_cmp_mask32(t0_lo, t0_hi, veps_q, vm0);
    surv1 = gpq4_cmp_mask32(t1_lo, t1_hi, veps_q, vm1);
    surv2 = gpq4_cmp_mask32(t2_lo, t2_hi, veps_q, vm2);
    surv3 = gpq4_cmp_mask32(t3_lo, t3_hi, veps_q, vm3);
}

template <int QChunk>
inline void gpq4_finish_block32_2q_avx512(
        const uint8_t* __restrict b0,
        const uint8_t* __restrict lp0, const uint8_t* __restrict lp1,
        int p, int planes,
        int16_t eps0, int16_t eps1, uint32_t valid_mask32,
        uint32_t& surv0, uint32_t& surv1,
        __m256i& t0_lo, __m256i& t0_hi,
        __m256i& t1_lo, __m256i& t1_hi) {
    const __m512i mask0F5 = _mm512_set1_epi8(0x0f);
    const __m256i mask0F2 = _mm256_set1_epi8(0x0f);
    const __m256i veps0 = _mm256_set1_epi16(eps0);
    const __m256i veps1 = _mm256_set1_epi16(eps1);
    const bool chk0 = (eps0 < 32767) && (planes >= gpq4_scan_ee_min_planes()), chk1 = (eps1 < 32767) && (planes >= gpq4_scan_ee_min_planes());
    auto fold512 = [](__m256i& t, __m512i u) __attribute__((always_inline)) { gpq4_fold512_u8_to_u16(t, u); };
    auto fold256 = [](__m256i& t, __m256i v) __attribute__((always_inline)) {
        t = _mm256_adds_epu16(t, _mm256_adds_epu16(
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1))));
    };
    for (; p < planes; ) {
        const int pe = std::min(planes, p + 2 * QChunk);
        __m512i u0_lo = _mm512_setzero_si512(), u0_hi = _mm512_setzero_si512();
        __m512i u1_lo = _mm512_setzero_si512(), u1_hi = _mm512_setzero_si512();
        for (; p + 1 < pe; p += 2) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m512i pk   = _mm512_loadu_si512(reinterpret_cast<const void*>(b0 + off));
            const __m512i i_lo = _mm512_and_si512(pk, mask0F5);
            const __m512i i_hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0F5);
            const __m512i lu0  = _mm512_loadu_si512(reinterpret_cast<const void*>(lp0 + off));
            const __m512i lu1  = _mm512_loadu_si512(reinterpret_cast<const void*>(lp1 + off));
            u0_lo = _mm512_adds_epu8(u0_lo, _mm512_shuffle_epi8(lu0, i_lo));
            u0_hi = _mm512_adds_epu8(u0_hi, _mm512_shuffle_epi8(lu0, i_hi));
            u1_lo = _mm512_adds_epu8(u1_lo, _mm512_shuffle_epi8(lu1, i_lo));
            u1_hi = _mm512_adds_epu8(u1_hi, _mm512_shuffle_epi8(lu1, i_hi));
        }
        fold512(t0_lo, u0_lo); fold512(t0_hi, u0_hi);
        fold512(t1_lo, u1_lo); fold512(t1_hi, u1_hi);
        if (p < pe) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i pk   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            const __m256i i_lo = _mm256_and_si256(pk, mask0F2);
            const __m256i i_hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F2);
            const __m256i lu0  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp0 + off));
            const __m256i lu1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp1 + off));
            fold256(t0_lo, _mm256_shuffle_epi8(lu0, i_lo));
            fold256(t0_hi, _mm256_shuffle_epi8(lu0, i_hi));
            fold256(t1_lo, _mm256_shuffle_epi8(lu1, i_lo));
            fold256(t1_hi, _mm256_shuffle_epi8(lu1, i_hi));
            ++p;
        }
        if ((chk0 || chk1) && (p & 7) == 0 && p + 1 < planes) {
            const uint32_t s0 = chk0 ? gpq4_cmp_mask32(t0_lo, t0_hi, veps0, valid_mask32) : valid_mask32;
            const uint32_t s1 = chk1 ? gpq4_cmp_mask32(t1_lo, t1_hi, veps1, valid_mask32) : valid_mask32;
            if ((s0 | s1) == 0u) { surv0 = 0u; surv1 = 0u; return; }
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
inline void gpq4_scan_block32_2q_avx512(
        const uint8_t* __restrict b0,
        const RoutingPQLUT& lut0, const RoutingPQLUT& lut1,
        int16_t eps0, int16_t eps1,
        uint32_t valid_mask32,
        uint32_t& surv0, uint32_t& surv1,
        __m256i& a0_lo, __m256i& a0_hi,
        __m256i& a1_lo, __m256i& a1_hi) {
    a0_lo = _mm256_setzero_si256(); a0_hi = _mm256_setzero_si256();
    a1_lo = _mm256_setzero_si256(); a1_hi = _mm256_setzero_si256();
    gpq4_finish_block32_2q_avx512<QChunk>(
        b0, lut0.planes.data(), lut1.planes.data(), 0, (lut0.M + 1) / 2,
        eps0, eps1, valid_mask32, surv0, surv1, a0_lo, a0_hi, a1_lo, a1_hi);
}

// 1-pass 4-query shared-block continuation from p_start..planes with monotonic early exit & 0/1/2-query pruning.
template <int QChunk>
inline void gpq4_finish_block32_4q_avx512(
        const uint8_t* __restrict b0,
        const uint8_t* __restrict lp0, const uint8_t* __restrict lp1,
        const uint8_t* __restrict lp2, const uint8_t* __restrict lp3,
        int p, int planes,
        int16_t eps0, int16_t eps1, int16_t eps2, int16_t eps3,
        uint32_t valid_mask32,
        uint32_t& surv0, uint32_t& surv1, uint32_t& surv2, uint32_t& surv3,
        __m256i& t0_lo, __m256i& t0_hi, __m256i& t1_lo, __m256i& t1_hi,
        __m256i& t2_lo, __m256i& t2_hi, __m256i& t3_lo, __m256i& t3_hi) {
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
    auto fold512 = [](__m256i& dst, __m512i u) __attribute__((always_inline)) { gpq4_fold512_u8_to_u16(dst, u); };
    auto fold256 = [](__m256i& dst, __m256i v) __attribute__((always_inline)) {
        dst = _mm256_adds_epu16(dst, _mm256_adds_epu16(
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1))));
    };
    for (; p < planes; ) {
        const int pe = std::min(planes, p + 2 * QChunk);
        __m512i u0_lo = _mm512_setzero_si512(), u0_hi = _mm512_setzero_si512();
        __m512i u1_lo = _mm512_setzero_si512(), u1_hi = _mm512_setzero_si512();
        __m512i u2_lo = _mm512_setzero_si512(), u2_hi = _mm512_setzero_si512();
        __m512i u3_lo = _mm512_setzero_si512(), u3_hi = _mm512_setzero_si512();
        for (; p + 1 < pe; p += 2) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m512i pk   = _mm512_loadu_si512(reinterpret_cast<const void*>(b0 + off));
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
        fold512(t0_lo, u0_lo); fold512(t0_hi, u0_hi);
        fold512(t1_lo, u1_lo); fold512(t1_hi, u1_hi);
        fold512(t2_lo, u2_lo); fold512(t2_hi, u2_hi);
        fold512(t3_lo, u3_lo); fold512(t3_hi, u3_hi);
        if (p < pe) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i pk   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            const __m256i i_lo = _mm256_and_si256(pk, mask0F2);
            const __m256i i_hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F2);
            __m256i lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp0 + off));
            fold256(t0_lo, _mm256_shuffle_epi8(lu, i_lo));
            fold256(t0_hi, _mm256_shuffle_epi8(lu, i_hi));
            lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp1 + off));
            fold256(t1_lo, _mm256_shuffle_epi8(lu, i_lo));
            fold256(t1_hi, _mm256_shuffle_epi8(lu, i_hi));
            lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp2 + off));
            fold256(t2_lo, _mm256_shuffle_epi8(lu, i_lo));
            fold256(t2_hi, _mm256_shuffle_epi8(lu, i_hi));
            lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lp3 + off));
            fold256(t3_lo, _mm256_shuffle_epi8(lu, i_lo));
            fold256(t3_hi, _mm256_shuffle_epi8(lu, i_hi));
            ++p;
        }
        if (any_chk && (p & 7) == 0 && p + 1 < planes) {
            const uint32_t s[4] = {
                chk0 ? gpq4_cmp_mask32(t0_lo, t0_hi, _mm256_set1_epi16(eps0), valid_mask32) : valid_mask32,
                chk1 ? gpq4_cmp_mask32(t1_lo, t1_hi, _mm256_set1_epi16(eps1), valid_mask32) : valid_mask32,
                chk2 ? gpq4_cmp_mask32(t2_lo, t2_hi, _mm256_set1_epi16(eps2), valid_mask32) : valid_mask32,
                chk3 ? gpq4_cmp_mask32(t3_lo, t3_hi, _mm256_set1_epi16(eps3), valid_mask32) : valid_mask32
            };
            const unsigned alive = (s[0] ? 1u : 0u) | (s[1] ? 2u : 0u) | (s[2] ? 4u : 0u) | (s[3] ? 8u : 0u);
            const int n_alive = __builtin_popcount(alive);
            if (n_alive == 0) {
                surv0 = 0u; surv1 = 0u; surv2 = 0u; surv3 = 0u;
                return;
            }
            if (n_alive <= 2) {
                uint32_t* const sp[4]    = {&surv0, &surv1, &surv2, &surv3};
                __m256i*  const ap_lo[4] = {&t0_lo, &t1_lo, &t2_lo, &t3_lo};
                __m256i*  const ap_hi[4] = {&t0_hi, &t1_hi, &t2_hi, &t3_hi};
                for (int q = 0; q < 4; ++q) {
                    if (!(alive & (1u << q))) *sp[q] = 0u;
                }
                if (n_alive == 1) {
                    const int q0 = __builtin_ctz(alive);
                    *sp[q0] = gpq4_finish_block32_q_avx512<QChunk>(
                        b0, lps[q0], p, planes, _mm256_set1_epi16(eps[q0]), valid_mask32, *ap_lo[q0], *ap_hi[q0]);
                    return;
                }
                unsigned m = alive;
                const int q0 = __builtin_ctz(m); m &= m - 1;
                const int q1 = __builtin_ctz(m);
                gpq4_finish_block32_2q_avx512<QChunk>(
                    b0, lps[q0], lps[q1], p, planes, eps[q0], eps[q1], valid_mask32,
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
inline void gpq4_scan_block32_4q_avx512(
        const uint8_t* __restrict b0,
        const RoutingPQLUT& lut0, const RoutingPQLUT& lut1,
        const RoutingPQLUT& lut2, const RoutingPQLUT& lut3,
        int16_t eps0, int16_t eps1, int16_t eps2, int16_t eps3,
        uint32_t valid_mask32,
        uint32_t& surv0, uint32_t& surv1, uint32_t& surv2, uint32_t& surv3,
        __m256i& a0_lo, __m256i& a0_hi, __m256i& a1_lo, __m256i& a1_hi,
        __m256i& a2_lo, __m256i& a2_hi, __m256i& a3_lo, __m256i& a3_hi) {
    a0_lo = _mm256_setzero_si256(); a0_hi = _mm256_setzero_si256();
    a1_lo = _mm256_setzero_si256(); a1_hi = _mm256_setzero_si256();
    a2_lo = _mm256_setzero_si256(); a2_hi = _mm256_setzero_si256();
    a3_lo = _mm256_setzero_si256(); a3_hi = _mm256_setzero_si256();
    gpq4_finish_block32_4q_avx512<QChunk>(
        b0, lut0.planes.data(), lut1.planes.data(), lut2.planes.data(), lut3.planes.data(),
        0, (lut0.M + 1) / 2, eps0, eps1, eps2, eps3, valid_mask32,
        surv0, surv1, surv2, surv3, a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi);
}

// Cold early-exit continuation when <=4 of 8 queries survive at a mid-block plane check.
template <int QChunk>
__attribute__((noinline)) inline void gpq4_finish_alive_lt5_avx512(
        const uint8_t* __restrict b0,
        const uint8_t* const lps[8],
        int p, int planes,
        const int16_t eps[8],
        uint32_t valid_mask32,
        unsigned alive,
        const uint16_t acc_lo_mem[8][16], const uint16_t acc_hi_mem[8][16],
        uint32_t surv[8],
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
        surv[q0] = gpq4_finish_block32_q_avx512<QChunk>(
            b0, lps[q0], p, planes, _mm256_set1_epi16(eps[q0]), valid_mask32, a_lo[q0], a_hi[q0]);
        return;
    }
    if (ak == 2) {
        const int q0 = aq[0], q1 = aq[1];
        gpq4_finish_block32_2q_avx512<QChunk>(
            b0, lps[q0], lps[q1], p, planes, eps[q0], eps[q1], valid_mask32,
            surv[q0], surv[q1], a_lo[q0], a_hi[q0], a_lo[q1], a_hi[q1]);
        return;
    }
    if (ak == 3) {
        const int q0 = aq[0], q1 = aq[1], q2 = aq[2];
        gpq4_finish_block32_2q_avx512<QChunk>(
            b0, lps[q0], lps[q1], p, planes, eps[q0], eps[q1], valid_mask32,
            surv[q0], surv[q1], a_lo[q0], a_hi[q0], a_lo[q1], a_hi[q1]);
        surv[q2] = gpq4_finish_block32_q_avx512<QChunk>(
            b0, lps[q2], p, planes, _mm256_set1_epi16(eps[q2]), valid_mask32, a_lo[q2], a_hi[q2]);
        return;
    }
    const int q0 = aq[0], q1 = aq[1], q2 = aq[2], q3 = aq[3];
    gpq4_finish_block32_4q_avx512<QChunk>(
        b0, lps[q0], lps[q1], lps[q2], lps[q3], p, planes,
        eps[q0], eps[q1], eps[q2], eps[q3], valid_mask32,
        surv[q0], surv[q1], surv[q2], surv[q3],
        a_lo[q0], a_hi[q0], a_lo[q1], a_hi[q1],
        a_lo[q2], a_hi[q2], a_lo[q3], a_hi[q3]);
}

// 1-pass 8-query shared-block (1x32 vectors vs 8 queries): loads each 32B block plane
// pair ONCE and evaluates against 8 LUTs using 16 ZMM accumulators, with monotonic
// 8-plane early exit and active-query narrowing to 4Q/2Q/1Q when <= 4 queries survive.
template <int QChunk>
inline void gpq4_scan_block32_8q_avx512(
        const uint8_t* __restrict b0,
        const RoutingPQLUT* const luts[8],
        const int16_t eps[8],
        uint32_t valid_mask32,
        uint32_t surv[8],
        __m256i a_lo[8], __m256i a_hi[8]) {
    const int planes = (luts[0]->M + 1) / 2;
    const uint8_t* lps[8] = {
        luts[0]->planes.data(), luts[1]->planes.data(),
        luts[2]->planes.data(), luts[3]->planes.data(),
        luts[4]->planes.data(), luts[5]->planes.data(),
        luts[6]->planes.data(), luts[7]->planes.data()
    };
    const int min_ee = gpq4_scan_ee_min_planes();
    const __m512i mask0F5 = _mm512_set1_epi8(0x0f);
    const __m256i mask0F2 = _mm256_set1_epi8(0x0f);
    alignas(32) uint16_t acc_lo_mem[8][16] = {};
    alignas(32) uint16_t acc_hi_mem[8][16] = {};
    auto fold512_mem = [](uint16_t* dst_ptr, __m512i u) __attribute__((always_inline)) {
        __m256i dst = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst_ptr));
        gpq4_fold512_u8_to_u16(dst, u);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst_ptr), dst);
    };
    auto fold256_mem = [](uint16_t* dst_ptr, __m256i v) __attribute__((always_inline)) {
        __m256i dst = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst_ptr));
        dst = _mm256_adds_epu16(dst, _mm256_adds_epu16(
            _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)),
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1))));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst_ptr), dst);
    };
    for (int p = 0; p < planes; ) {
        const int pe = std::min(planes, p + 2 * QChunk);
        __m512i u_lo[8], u_hi[8];
        for (int q = 0; q < 8; ++q) {
            u_lo[q] = _mm512_setzero_si512();
            u_hi[q] = _mm512_setzero_si512();
        }
        for (; p + 1 < pe; p += 2) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m512i pk   = _mm512_loadu_si512(reinterpret_cast<const void*>(b0 + off));
            const __m512i i_lo = _mm512_and_si512(pk, mask0F5);
            const __m512i i_hi = _mm512_and_si512(_mm512_srli_epi16(pk, 4), mask0F5);
            for (int q = 0; q < 8; ++q) {
                const __m512i lu = _mm512_loadu_si512(reinterpret_cast<const void*>(lps[q] + off));
                u_lo[q] = _mm512_adds_epu8(u_lo[q], _mm512_shuffle_epi8(lu, i_lo));
                u_hi[q] = _mm512_adds_epu8(u_hi[q], _mm512_shuffle_epi8(lu, i_hi));
            }
        }
        for (int q = 0; q < 8; ++q) {
            fold512_mem(acc_lo_mem[q], u_lo[q]);
            fold512_mem(acc_hi_mem[q], u_hi[q]);
        }
        if (p < pe) {
            const size_t off = static_cast<size_t>(p) * 32;
            const __m256i pk   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + off));
            const __m256i i_lo = _mm256_and_si256(pk, mask0F2);
            const __m256i i_hi = _mm256_and_si256(_mm256_srli_epi16(pk, 4), mask0F2);
            for (int q = 0; q < 8; ++q) {
                const __m256i lu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lps[q] + off));
                fold256_mem(acc_lo_mem[q], _mm256_shuffle_epi8(lu, i_lo));
                fold256_mem(acc_hi_mem[q], _mm256_shuffle_epi8(lu, i_hi));
            }
            ++p;
        }
        if (planes >= min_ee && (p & 7) == 0 && p + 1 < planes) {
            unsigned alive = 0u;
            for (int q = 0; q < 8; ++q) {
                if (eps[q] >= 32767) {
                    alive |= (1u << q);
                } else {
                    const __m256i lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_lo_mem[q]));
                    const __m256i hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_hi_mem[q]));
                    if (gpq4_cmp_mask32(lo, hi, _mm256_set1_epi16(eps[q]), valid_mask32) != 0u)
                        alive |= (1u << q);
                }
            }
            const int n_alive = __builtin_popcount(alive);
            if (n_alive == 0) {
                for (int q = 0; q < 8; ++q) surv[q] = 0u;
                return;
            }
            if (n_alive <= 4) {
                gpq4_finish_alive_lt5_avx512<QChunk>(
                    b0, lps, p, planes, eps, valid_mask32, alive,
                    acc_lo_mem, acc_hi_mem, surv, a_lo, a_hi);
                return;
            }
        }
    }
    for (int q = 0; q < 8; ++q) {
        a_lo[q] = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_lo_mem[q]));
        a_hi[q] = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc_hi_mem[q]));
        surv[q] = gpq4_cmp_mask32(a_lo[q], a_hi[q], _mm256_set1_epi16(eps[q]), valid_mask32);
    }
}
#endif // __AVX512BW__

template <int QChunk>
inline uint32_t gpq4_scan_block32_q(
        const uint8_t* __restrict block32, const RoutingPQLUT& lut,
        const __m256i veps_q, uint32_t valid_mask32,
        __m256i& acc_lo_out, __m256i& acc_hi_out) {
#if defined(__AVX512BW__)
    return gpq4_scan_block32_q_avx512<QChunk>(block32, lut, veps_q, valid_mask32, acc_lo_out, acc_hi_out);
#else
    return gpq4_scan_block32_q_avx2<QChunk>(block32, lut, veps_q, valid_mask32, acc_lo_out, acc_hi_out);
#endif
}

template <int QChunk>
inline void gpq4_scan_2block32_q(
        const uint8_t* __restrict b0, const uint8_t* __restrict b1,
        const RoutingPQLUT& lut, int16_t eps_q,
        uint32_t vm0, uint32_t vm1,
        uint32_t& surv0, uint32_t& surv1,
        __m256i& a0_lo, __m256i& a0_hi,
        __m256i& a1_lo, __m256i& a1_hi) {
#if defined(__AVX512BW__)
    gpq4_scan_2block32_q_avx512<QChunk>(b0, b1, lut, eps_q, vm0, vm1, surv0, surv1, a0_lo, a0_hi, a1_lo, a1_hi);
#else
    gpq4_scan_2block32_q_avx2<QChunk>(b0, b1, lut, eps_q, vm0, vm1, surv0, surv1, a0_lo, a0_hi, a1_lo, a1_hi);
#endif
}

template <int QChunk>
inline void gpq4_scan_block32_2q(
        const uint8_t* __restrict b0,
        const RoutingPQLUT& lut0, const RoutingPQLUT& lut1,
        int16_t eps0, int16_t eps1,
        uint32_t valid_mask32,
        uint32_t& surv0, uint32_t& surv1,
        __m256i& a0_lo, __m256i& a0_hi,
        __m256i& a1_lo, __m256i& a1_hi) {
#if defined(__AVX512BW__)
    gpq4_scan_block32_2q_avx512<QChunk>(b0, lut0, lut1, eps0, eps1, valid_mask32, surv0, surv1, a0_lo, a0_hi, a1_lo, a1_hi);
#else
    gpq4_scan_block32_2q_avx2<QChunk>(b0, lut0, lut1, eps0, eps1, valid_mask32, surv0, surv1, a0_lo, a0_hi, a1_lo, a1_hi);
#endif
}

template <int QChunk>
inline void gpq4_scan_block32_4q(
        const uint8_t* __restrict b0,
        const RoutingPQLUT& lut0, const RoutingPQLUT& lut1,
        const RoutingPQLUT& lut2, const RoutingPQLUT& lut3,
        int16_t eps0, int16_t eps1, int16_t eps2, int16_t eps3,
        uint32_t valid_mask32,
        uint32_t& surv0, uint32_t& surv1, uint32_t& surv2, uint32_t& surv3,
        __m256i& a0_lo, __m256i& a0_hi, __m256i& a1_lo, __m256i& a1_hi,
        __m256i& a2_lo, __m256i& a2_hi, __m256i& a3_lo, __m256i& a3_hi) {
#if defined(__AVX512BW__)
    gpq4_scan_block32_4q_avx512<QChunk>(b0, lut0, lut1, lut2, lut3, eps0, eps1, eps2, eps3, valid_mask32,
                                        surv0, surv1, surv2, surv3, a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi);
#else
    gpq4_scan_block32_4q_avx2<QChunk>(b0, lut0, lut1, lut2, lut3, eps0, eps1, eps2, eps3, valid_mask32,
                                      surv0, surv1, surv2, surv3, a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi);
#endif
}

template <int QChunk>
inline void gpq4_scan_block32_8q(
        const uint8_t* __restrict b0,
        const RoutingPQLUT* const* luts,
        const int16_t* eps,
        uint32_t valid_mask32,
        uint32_t* surv,
        __m256i* a_lo, __m256i* a_hi) {
#if defined(__AVX512BW__)
    gpq4_scan_block32_8q_avx512<QChunk>(b0, luts, eps, valid_mask32, surv, a_lo, a_hi);
#else
    gpq4_scan_block32_4q_avx2<QChunk>(
        b0, *luts[0], *luts[1], *luts[2], *luts[3], eps[0], eps[1], eps[2], eps[3], valid_mask32,
        surv[0], surv[1], surv[2], surv[3], a_lo[0], a_hi[0], a_lo[1], a_hi[1], a_lo[2], a_hi[2], a_lo[3], a_hi[3]);
    gpq4_scan_block32_4q_avx2<QChunk>(
        b0, *luts[4], *luts[5], *luts[6], *luts[7], eps[4], eps[5], eps[6], eps[7], valid_mask32,
        surv[4], surv[5], surv[6], surv[7], a_lo[4], a_hi[4], a_lo[5], a_hi[5], a_lo[6], a_hi[6], a_lo[7], a_hi[7]);
#endif
}
#endif // __AVX2__

inline uint32_t gpq4_scan_block32_q_scalar(
        const uint8_t* block32, const RoutingPQLUT& lut,
        int16_t eps_q, uint32_t valid_mask32, uint16_t* out_acc) {
    gpq4_batch32_i16_scalar(block32, lut, out_acc);
    uint32_t surv = 0;
    for (int n = 0; n < 32; ++n) {
        if (((valid_mask32 >> n) & 1u) && static_cast<int16_t>(out_acc[n]) <= eps_q)
            surv |= (1u << n);
    }
    return surv;
}

} // namespace ArcFlare
