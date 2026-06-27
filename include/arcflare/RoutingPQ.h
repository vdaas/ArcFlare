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
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include <algorithm>

#if defined(__AVX2__)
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

    void resize(int m) {
        M = m;
        planes.assign((size_t)((m + 1) / 2) * 32, 0);
    }
};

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
inline void gpq4_build_lut(const float* ip /* [M*16] */, int M, RoutingPQLUT& out) {
    out.resize(M);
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
    const float scale = (gmax_range > 1e-20f) ? (gmax_range / 255.f) : 1.f;
    const float inv   = 1.f / scale;
    out.scale = scale;
    float toff = 0.f;
#if defined(__AVX512F__)
    const __m512i vzero = _mm512_setzero_epi32();
    const __m512i v255  = _mm512_set1_epi32(255);
    const __m512  vhalf = _mm512_set1_ps(0.5f);
    for (int s = 0; s < M; ++s) {
        const float off = mins_tl[s];
        toff += off;
        __m512 q = _mm512_mul_ps(
            _mm512_sub_ps(_mm512_loadu_ps(ip + s * 16), _mm512_set1_ps(off)),
            _mm512_set1_ps(inv));
        __m512i qi = _mm512_cvttps_epi32(_mm512_add_ps(q, vhalf));
        qi = _mm512_max_epi32(vzero, _mm512_min_epi32(qi, v255));
        const int plane = s / 2, half = (s & 1) * 16;
        _mm_storeu_si128((__m128i*)(out.planes.data() + (size_t)plane * 32 + half),
                         _mm512_cvtusepi32_epi8(qi));
    }
#elif defined(__AVX2__)
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i v255  = _mm256_set1_epi32(255);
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
        ia = _mm256_max_epi32(vzero, _mm256_min_epi32(ia, v255));
        ib = _mm256_max_epi32(vzero, _mm256_min_epi32(ib, v255));
        // Pack 8+8 int32 → 16 uint8 via int32→int16→int8
        __m128i pa = _mm_packs_epi32(_mm256_castsi256_si128(ia), _mm256_extracti128_si256(ia, 1));
        __m128i pb = _mm_packs_epi32(_mm256_castsi256_si128(ib), _mm256_extracti128_si256(ib, 1));
        __m128i p8 = _mm_packus_epi16(pa, pb);  // unsigned: clamps [0,255]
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
            dst[c] = (uint8_t)(qi < 0 ? 0 : qi > 255 ? 255 : qi);
        }
    }
#endif
    out.total_offset = toff;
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
// Accumulates uint16 per-neighbor scores across planes, then FMA-dequantizes to float.
inline void gpq4_batch_ip_avx2(const uint8_t* __restrict block,
                               const RoutingPQLUT& lut,
                               float* __restrict out_ip /* [16] */) {
    const int planes = (lut.M + 1) / 2;
    const __m256i mask0F = _mm256_set1_epi16(0x000f);
    const __m256i maskF0 = _mm256_set1_epi16(0x00f0);
    __m256i acc_even = _mm256_setzero_si256();
    __m256i acc_odd  = _mm256_setzero_si256();
    const uint8_t* lp = lut.planes.data();
    for (int p = 0; p < planes; ++p) {
        __m256i lookup = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        __m256i packed = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block + (size_t)p * 16)));
        __m256i lo  = _mm256_and_si256(packed, mask0F);
        __m256i hi  = _mm256_slli_epi16(_mm256_and_si256(packed, maskF0), 4);
        __m256i obj = _mm256_or_si256(lo, hi);
        __m256i v   = _mm256_shuffle_epi8(lookup, obj);
        acc_even = _mm256_adds_epu16(acc_even, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 0)));
        acc_odd  = _mm256_adds_epu16(acc_odd,  _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v, 1)));
    }
    __m256i evlo = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even, 0));
    __m256i evhi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even, 1));
    __m256i odlo = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd, 0));
    __m256i odhi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd, 1));
    __m256i tlo  = _mm256_add_epi32(evlo, odlo);
    __m256i thi  = _mm256_add_epi32(evhi, odhi);
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff   = _mm256_set1_ps(lut.total_offset);
    __m256 flo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tlo), vscale, voff);
    __m256 fhi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(thi), vscale, voff);
    _mm256_storeu_ps(out_ip,     flo);
    _mm256_storeu_ps(out_ip + 8, fhi);
}
#endif // __AVX2__

#if defined(__AVX512BW__)
// AVX-512BW kernel: processes 2 subspace-pair planes per iteration using 512-bit vpshufb.
// Each _mm512_shuffle_epi8 handles 4 independent 128-bit shuffles — one per lane — and each
// lane covers one subspace's 16-entry LUT. Loading 64 bytes of consecutive LUT planes and
// 32 bytes of codes per iteration halves the loop count vs the AVX2 kernel (e.g. 32 vs 64
// iterations for M=128).  No changes to block/LUT layout are required.
inline void gpq4_batch_ip_avx512(const uint8_t* __restrict block,
                                  const RoutingPQLUT& lut,
                                  float* __restrict out_ip /* [16] */) {
    const int planes = (lut.M + 1) / 2;
    const __m512i mask0F = _mm512_set1_epi16(0x000f);
    const __m512i maskF0 = _mm512_set1_epi16(0x00f0);
    __m256i acc_even = _mm256_setzero_si256();
    __m256i acc_odd  = _mm256_setzero_si256();
    const uint8_t* lp = lut.planes.data();
    int p = 0;
    for (; p + 1 < planes; p += 2) {
        // Load 64B LUT: [plane_p(32B) | plane_p+1(32B)] → 4 lanes of 16 entries each.
        __m512i lookup = _mm512_loadu_si512((const __m512i*)(lp + (size_t)p * 32));
        // Load 32B codes: [block_p(16B) | block_p+1(16B)], zero-extend u8→u16.
        __m512i packed = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(block + (size_t)p * 16)));
        __m512i lo  = _mm512_and_si512(packed, mask0F);
        __m512i hi  = _mm512_slli_epi16(_mm512_and_si512(packed, maskF0), 4);
        __m512i obj = _mm512_or_si512(lo, hi);
        __m512i v   = _mm512_shuffle_epi8(lookup, obj);
        // Lanes 0,2 → even subspaces (sp2p, sp2(p+1)); lanes 1,3 → odd subspaces.
        __m128i v0 = _mm512_extracti32x4_epi32(v, 0);
        __m128i v1 = _mm512_extracti32x4_epi32(v, 1);
        __m128i v2 = _mm512_extracti32x4_epi32(v, 2);
        __m128i v3 = _mm512_extracti32x4_epi32(v, 3);
        acc_even = _mm256_adds_epu16(acc_even,
            _mm256_adds_epu16(_mm256_cvtepu8_epi16(v0), _mm256_cvtepu8_epi16(v2)));
        acc_odd  = _mm256_adds_epu16(acc_odd,
            _mm256_adds_epu16(_mm256_cvtepu8_epi16(v1), _mm256_cvtepu8_epi16(v3)));
    }
    // Tail: handle the last plane when planes is odd (M % 4 != 0).
    if (p < planes) {
        __m256i lookup256 = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        __m256i packed256 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block + (size_t)p * 16)));
        __m256i lo256  = _mm256_and_si256(packed256, _mm256_set1_epi16(0x000f));
        __m256i hi256  = _mm256_slli_epi16(_mm256_and_si256(packed256, _mm256_set1_epi16(0x00f0)), 4);
        __m256i obj256 = _mm256_or_si256(lo256, hi256);
        __m256i v256   = _mm256_shuffle_epi8(lookup256, obj256);
        acc_even = _mm256_adds_epu16(acc_even, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v256, 0)));
        acc_odd  = _mm256_adds_epu16(acc_odd,  _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v256, 1)));
    }
    __m256i evlo = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even, 0));
    __m256i evhi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even, 1));
    __m256i odlo = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd, 0));
    __m256i odhi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd, 1));
    __m256i tlo  = _mm256_add_epi32(evlo, odlo);
    __m256i thi  = _mm256_add_epi32(evhi, odhi);
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff   = _mm256_set1_ps(lut.total_offset);
    _mm256_storeu_ps(out_ip,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(tlo), vscale, voff));
    _mm256_storeu_ps(out_ip + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(thi), vscale, voff));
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
    const __m512i mask0F = _mm512_set1_epi16(0x000f);
    const __m512i maskF0 = _mm512_set1_epi16(0x00f0);
    __m256i acc_even0 = _mm256_setzero_si256();
    __m256i acc_odd0  = _mm256_setzero_si256();
    __m256i acc_even1 = _mm256_setzero_si256();
    __m256i acc_odd1  = _mm256_setzero_si256();
    const uint8_t* lp = lut.planes.data();
    int p = 0;
    for (; p + 1 < planes; p += 2) {
        __m512i lookup = _mm512_loadu_si512((const __m512i*)(lp + (size_t)p * 32));
        // Block 0: decode 2 planes (32 bytes → zero-extend to 64 bytes of u16)
        {
            __m512i pk  = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(block0 + (size_t)p * 16)));
            __m512i lo  = _mm512_and_si512(pk, mask0F);
            __m512i hi  = _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4);
            __m512i v   = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi));
            __m128i v0  = _mm512_extracti32x4_epi32(v, 0);
            __m128i v1  = _mm512_extracti32x4_epi32(v, 1);
            __m128i v2  = _mm512_extracti32x4_epi32(v, 2);
            __m128i v3  = _mm512_extracti32x4_epi32(v, 3);
            acc_even0 = _mm256_adds_epu16(acc_even0,
                _mm256_adds_epu16(_mm256_cvtepu8_epi16(v0), _mm256_cvtepu8_epi16(v2)));
            acc_odd0  = _mm256_adds_epu16(acc_odd0,
                _mm256_adds_epu16(_mm256_cvtepu8_epi16(v1), _mm256_cvtepu8_epi16(v3)));
        }
        // Block 1: same lookup, different codes
        {
            __m512i pk  = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(block1 + (size_t)p * 16)));
            __m512i lo  = _mm512_and_si512(pk, mask0F);
            __m512i hi  = _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4);
            __m512i v   = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi));
            __m128i v0  = _mm512_extracti32x4_epi32(v, 0);
            __m128i v1  = _mm512_extracti32x4_epi32(v, 1);
            __m128i v2  = _mm512_extracti32x4_epi32(v, 2);
            __m128i v3  = _mm512_extracti32x4_epi32(v, 3);
            acc_even1 = _mm256_adds_epu16(acc_even1,
                _mm256_adds_epu16(_mm256_cvtepu8_epi16(v0), _mm256_cvtepu8_epi16(v2)));
            acc_odd1  = _mm256_adds_epu16(acc_odd1,
                _mm256_adds_epu16(_mm256_cvtepu8_epi16(v1), _mm256_cvtepu8_epi16(v3)));
        }
    }
    // Tail: handle last plane when M is not divisible by 4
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
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff   = _mm256_set1_ps(lut.total_offset);
    {
        __m256i tlo = _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even0, 0)),
                                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd0,  0)));
        __m256i thi = _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even0, 1)),
                                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd0,  1)));
        _mm256_storeu_ps(out0,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(tlo), vscale, voff));
        _mm256_storeu_ps(out0 + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(thi), vscale, voff));
    }
    {
        __m256i tlo = _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even1, 0)),
                                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd1,  0)));
        __m256i thi = _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even1, 1)),
                                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd1,  1)));
        _mm256_storeu_ps(out1,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(tlo), vscale, voff));
        _mm256_storeu_ps(out1 + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(thi), vscale, voff));
    }
}
#endif // __AVX512BW__ (2-block)

#if defined(__AVX512BW__)
// 4-block AVX-512BW variant: processes four consecutive blocks simultaneously.
// Shares one ZMM LUT load per 2-plane iteration across all four blocks, quadrupling
// independent code loads per LUT broadcast. Uses 8 YMM accumulators (4 pairs) +
// ZMM temporaries; fits comfortably in 32 ZMM registers.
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
    const __m512i mask0F = _mm512_set1_epi16(0x000f);
    const __m512i maskF0 = _mm512_set1_epi16(0x00f0);
    __m256i acc_even0 = _mm256_setzero_si256(), acc_odd0 = _mm256_setzero_si256();
    __m256i acc_even1 = _mm256_setzero_si256(), acc_odd1 = _mm256_setzero_si256();
    __m256i acc_even2 = _mm256_setzero_si256(), acc_odd2 = _mm256_setzero_si256();
    __m256i acc_even3 = _mm256_setzero_si256(), acc_odd3 = _mm256_setzero_si256();
    const uint8_t* lp = lut.planes.data();
    int p = 0;
    for (; p + 1 < planes; p += 2) {
        __m512i lookup = _mm512_loadu_si512((const __m512i*)(lp + (size_t)p * 32));
#define _GPQ4B(AE,AO,BLK) do { \
            __m512i pk  = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)((BLK) + (size_t)p * 16))); \
            __m512i lo  = _mm512_and_si512(pk, mask0F); \
            __m512i hi  = _mm512_slli_epi16(_mm512_and_si512(pk, maskF0), 4); \
            __m512i v   = _mm512_shuffle_epi8(lookup, _mm512_or_si512(lo, hi)); \
            __m128i v0  = _mm512_extracti32x4_epi32(v, 0); \
            __m128i v1  = _mm512_extracti32x4_epi32(v, 1); \
            __m128i v2  = _mm512_extracti32x4_epi32(v, 2); \
            __m128i v3  = _mm512_extracti32x4_epi32(v, 3); \
            AE = _mm256_adds_epu16(AE, _mm256_adds_epu16(_mm256_cvtepu8_epi16(v0), _mm256_cvtepu8_epi16(v2))); \
            AO = _mm256_adds_epu16(AO, _mm256_adds_epu16(_mm256_cvtepu8_epi16(v1), _mm256_cvtepu8_epi16(v3))); \
        } while(0)
        _GPQ4B(acc_even0, acc_odd0, block0);
        _GPQ4B(acc_even1, acc_odd1, block1);
        _GPQ4B(acc_even2, acc_odd2, block2);
        _GPQ4B(acc_even3, acc_odd3, block3);
#undef _GPQ4B
    }
    // Tail: handle last plane when M is not divisible by 4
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
        tail_block(block2, acc_even2, acc_odd2);
        tail_block(block3, acc_even3, acc_odd3);
    }
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff   = _mm256_set1_ps(lut.total_offset);
    auto convert = [&](const __m256i& ae, const __m256i& ao, float* out) {
        __m256i tlo = _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(ae, 0)),
                                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(ao, 0)));
        __m256i thi = _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(ae, 1)),
                                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(ao, 1)));
        _mm256_storeu_ps(out,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(tlo), vscale, voff));
        _mm256_storeu_ps(out + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(thi), vscale, voff));
    };
    convert(acc_even0, acc_odd0, out0);
    convert(acc_even1, acc_odd1, out1);
    convert(acc_even2, acc_odd2, out2);
    convert(acc_even3, acc_odd3, out3);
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
    const __m256i mask0F = _mm256_set1_epi16(0x000f);
    const __m256i maskF0 = _mm256_set1_epi16(0x00f0);
    __m256i acc_even0 = _mm256_setzero_si256();
    __m256i acc_odd0  = _mm256_setzero_si256();
    __m256i acc_even1 = _mm256_setzero_si256();
    __m256i acc_odd1  = _mm256_setzero_si256();
    const uint8_t* lp = lut.planes.data();
    for (int p = 0; p < planes; ++p) {
        __m256i lookup = _mm256_loadu_si256((const __m256i*)(lp + (size_t)p * 32));
        __m256i pk0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block0 + (size_t)p * 16)));
        __m256i obj0 = _mm256_or_si256(_mm256_and_si256(pk0, mask0F),
                                        _mm256_slli_epi16(_mm256_and_si256(pk0, maskF0), 4));
        __m256i v0   = _mm256_shuffle_epi8(lookup, obj0);
        acc_even0 = _mm256_adds_epu16(acc_even0, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v0, 0)));
        acc_odd0  = _mm256_adds_epu16(acc_odd0,  _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v0, 1)));
        __m256i pk1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(block1 + (size_t)p * 16)));
        __m256i obj1 = _mm256_or_si256(_mm256_and_si256(pk1, mask0F),
                                        _mm256_slli_epi16(_mm256_and_si256(pk1, maskF0), 4));
        __m256i v1   = _mm256_shuffle_epi8(lookup, obj1);
        acc_even1 = _mm256_adds_epu16(acc_even1, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v1, 0)));
        acc_odd1  = _mm256_adds_epu16(acc_odd1,  _mm256_cvtepu8_epi16(_mm256_extracti128_si256(v1, 1)));
    }
    const __m256 vscale = _mm256_set1_ps(lut.scale);
    const __m256 voff   = _mm256_set1_ps(lut.total_offset);
    {
        __m256i tlo = _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even0, 0)),
                                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd0,  0)));
        __m256i thi = _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even0, 1)),
                                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd0,  1)));
        _mm256_storeu_ps(out0,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(tlo), vscale, voff));
        _mm256_storeu_ps(out0 + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(thi), vscale, voff));
    }
    {
        __m256i tlo = _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even1, 0)),
                                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd1,  0)));
        __m256i thi = _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_even1, 1)),
                                        _mm256_cvtepu16_epi32(_mm256_extracti128_si256(acc_odd1,  1)));
        _mm256_storeu_ps(out1,     _mm256_fmadd_ps(_mm256_cvtepi32_ps(tlo), vscale, voff));
        _mm256_storeu_ps(out1 + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(thi), vscale, voff));
    }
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

} // namespace ArcFlare
