// include/arcflare/AsymDist.h
// Asymmetric Distance Computation (ADC) kernels for ArcFlare's multi-tier index.
//
// Three tiers of distance approximation with increasing accuracy and cost:
//
//   Tier-1 (sign bits):  tier1_adc_fast_d — inner-product estimate from 1-bit sign encoding.
//     Uses the RaBitQ result: E[⟨q_unit, sign(x)⟩] = sqrt(2/π) per bit, so the inverse
//     scale RABITQ_SCALE = sqrt(π/2) recovers the expected inner product. Fast enough for
//     the beam-search inner loop on D=128 vectors via AVX-512VNNI or AVX2.
//
//   Tier-2 (PQ nibbles): tier2_adc_scalar — 4-bit codebook lookup (see AsymDistTable.h for LUT build).
//
//   SQ8 refinement:      dot_s8_s8 — symmetric int8 dot product for final reranking.
//
// All tier-1 paths compute the same formula Σᵢ q[i]·(2·bit[i]-1), exploiting the identity
//   Σᵢ q[i]·(2b[i]-1) = 2·Σ_{b=1} q[i] − Σᵢ q[i] = 2·sum_pos − q_sum
// so that only the masked sum over set bits need be computed, with q_sum as a precomputed bias.
#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#include <tuple>

// SIMD includes — compile with appropriate flags
#if defined(__AVX512VNNI__) || defined(__AVX512F__) || defined(__AVX2__)
#  include <immintrin.h>
#endif

namespace ArcFlare {

// RaBitQ inner-product scale: sqrt(π/2) ≈ 1.2533.
// For a unit-sphere vector x, each rotated component has E[|xᵢ|] = sqrt(2/π) (half-normal).
// A 1-bit sign encoding has E[⟨q, sign(x)⟩] = sqrt(2/π)·||q||, so multiplying the
// popcount result by RABITQ_SCALE / (127·√D) recovers the expected inner product.
// Full ADC distance formula: d ≈ ||r_q||² + ||r_x||² − 2·||r_q||·||r_x||·RABITQ_SCALE·adc/(127·√D)
// where r_q = q_rot − centroid and r_x = x_rot − centroid.
static constexpr float RABITQ_SCALE = 1.2533141373f;

// ============================================================
// B3 Phase 1: per-vector RaBitQ x₀ scale (unbiased estimator + error bound).
//
// The constant RABITQ_SCALE = 1/E[x₀] = √(π/2) is only unbiased *in expectation over the
// random rotation*; per vector it is biased by x₀_i's deviation from the population mean.
// The proper RaBitQ estimator uses the per-vector geometric factor
//   x₀ := ⟨ō, o⟩,   ō[i] = sign(res[i])/√D (reconstructed unit sign-codeword),  o = res/‖res‖₂.
// Because ō[i]·o[i] = sign(res[i])·res[i]/(√D·‖res‖₂) = |res[i]|/(√D·‖res‖₂):
//   x₀ = ‖res‖₁ / (√D · ‖res‖₂)     (closed form; no explicit ō reconstruction).
// Cauchy–Schwarz gives 1/√D ≤ x₀ ≤ 1, hence for the fused sidecar value
//   x_over_x0 := ‖res‖₂ / x₀ = √D · ‖res‖₂² / ‖res‖₁
// the invariant  ‖res‖₂ ≤ x_over_x0 ≤ √D·‖res‖₂  holds (used as a build-time sanity assert).
//
// Query estimator (substitutes norm_x·RABITQ_SCALE → x_over_x0):
//   d̂_x0 = ‖r_q‖² + norm_x² − 2·‖r_q‖·x_over_x0·adc/(127·√D).
// D MUST be the same d_eff used in the 127·√D normalisation (padded zero dims included:
// they contribute 0 to both ‖res‖₁ and ‖res‖₂, so the closed form is unaffected).
//
// Degenerate case res≈0 (point coincident with its centroid): ‖res‖₁→0 ⇒ x_over_x0 would be
// 0/0. We define x_over_x0 = 0 there; since norm_x = ‖res‖₂ = 0 too, the IP term vanishes
// (d̂ = ‖r_q‖²), matching the constant path (which also yields norm_x·…·=0). Deterministic.

// Fused per-vector scale x_over_x0 = √D·‖res‖₂²/‖res‖₁, stored as fp16 in mt_rabitq_x0.bin.
// Returns 0 for the degenerate (centroid-coincident) case. `D` = d_eff (incl. padding).
inline float rabitq_x_over_x0(const float* res, int D) {
    float l1 = 0.f, l2sq = 0.f;
    for (int i = 0; i < D; ++i) { float a = res[i]; l1 += (a < 0.f ? -a : a); l2sq += a * a; }
    if (l1 <= 1e-20f) return 0.f;   // degenerate: ‖res‖₁≈0 ⇒ norm_x≈0 ⇒ IP term is 0 anyway
    return std::sqrt((float)D) * l2sq / l1;
}

// Per-vector distance error bound coefficient Eb: |d̂_x0 − d| ≤ ‖r_q‖·Eb with prob ≥ 1−2e^(−c₀ε₀²).
//   Eb = 2·√(x_over_x0² − norm_x²)·ε₀/√(D−1)   [= 2·norm_x·√(1−x₀²)/x₀·ε₀/√(D−1), since
//   x_over_x0²−norm_x² = norm_x²(1/x₀²−1)]. clamp disc≥0 absorbs fp16 rounding of x_over_x0.
inline float rabitq_error_bound(float x_over_x0, float norm_x, float eps0, int D) {
    float disc = x_over_x0 * x_over_x0 - norm_x * norm_x;
    if (disc < 0.f) disc = 0.f;
    return 2.f * std::sqrt(disc) * eps0 / std::sqrt((float)(D > 1 ? D - 1 : 1));
}

// ============================================================
// Tier-1: sign-bits inner-product approximation
// Computes Σᵢ q_int8[i] · (2·bit[i] − 1) where bit[i] is the i-th sign bit.
// The result, scaled by RABITQ_SCALE / (127·√D), approximates the true inner product.
// ============================================================

// Scalar reference implementation. bit[i] extracted from tier1[i/8] bit-field.
inline float tier1_adc_scalar(const int8_t* q_int8, const uint8_t* tier1, int D = 128) {
    int32_t acc = 0;
    for (int i = 0; i < D; ++i) {
        int bit = (tier1[i>>3] >> (i&7)) & 1;
        acc += (int32_t)q_int8[i] * (bit ? 1 : -1);
    }
    return (float)acc;
}

#if defined(__AVX512VNNI__)
// AVX-512VNNI tier-1 ADC for D=128.
//
// Key identity: Σᵢ q[i]·(2b[i]−1) = 2·Σ_{b[i]=1} q[i] − Σᵢ q[i] = 2·sum_pos − q_sum
//
// Steps:
//   1. Expand 64 sign bits to uint8 indicators via _mm512_maskz_set1_epi8 (0→0x00, 1→0x01).
//      lo64 covers bits 0..63, hi64 covers bits 64..127.
//   2. vpdpbusd (dpbusd): unsigned(indicators) × signed(q_int8) → accumulates sum_pos.
//      Using unsigned×signed allows the VNNI path without sign-extension overhead.
//   3. sum_pos = Σ_{b[i]=1} q_int8[i]; result = 2·sum_pos − q_sum.
//
// q_sum = Σᵢ q_int8[i] must be precomputed by compute_residual_and_tier1.
inline float tier1_adc_vnni(const int8_t* __restrict__ q_int8,
                             const uint8_t* __restrict__ tier1,
                             int32_t q_sum) {
    uint64_t lo64, hi64;
    memcpy(&lo64, tier1,     8);
    memcpy(&hi64, tier1 + 8, 8);

    __m512i exp0 = _mm512_maskz_set1_epi8((__mmask64)lo64, (int8_t)1);
    __m512i exp1 = _mm512_maskz_set1_epi8((__mmask64)hi64, (int8_t)1);

    __m512i acc = _mm512_setzero_si512();
    acc = _mm512_dpbusd_epi32(acc, exp0, _mm512_loadu_si512(q_int8));
    acc = _mm512_dpbusd_epi32(acc, exp1, _mm512_loadu_si512(q_int8 + 64));

    int32_t sum_pos = _mm512_reduce_add_epi32(acc);
    return (float)(2 * sum_pos - q_sum);
}

// AVX-512VNNI tier-1 ADC for arbitrary D. Generalizes tier1_adc_vnni from D=128 to any D.
// Processes D/64 blocks; each block loads 64 sign bits into a mask and uses dpbusd.
// Overflow: per-lane max = (D/64)*4*127 = D*127/16 (D=960 → 7620); sum_pos max = D*127 ≤ 121920. Safe.
inline float tier1_adc_vnni_d(const int8_t* __restrict__ q_int8,
                               const uint8_t* __restrict__ tier1,
                               int32_t q_sum, int D) {
    __m512i acc = _mm512_setzero_si512();
    const int full_blocks = D / 64;
    for (int blk = 0; blk < full_blocks; ++blk) {
        uint64_t bits64;
        memcpy(&bits64, tier1 + blk * 8, 8);
        __m512i exp = _mm512_maskz_set1_epi8((__mmask64)bits64, (int8_t)1);
        acc = _mm512_dpbusd_epi32(acc, exp, _mm512_loadu_si512(q_int8 + blk * 64));
    }
    int32_t sum_pos = _mm512_reduce_add_epi32(acc);
    // D=128/256/512/960 are all multiples of 64; scalar tail never fires for standard dims.
    for (int i = full_blocks * 64; i < D; ++i) {
        if ((tier1[i >> 3] >> (i & 7)) & 1) sum_pos += (int32_t)q_int8[i];
    }
    return (float)(2 * sum_pos - q_sum);
}
#endif // __AVX512VNNI__

#if defined(__AVX2__)
// AVX2 tier-1 ADC for D=128. Processes 4 blocks of 32 dimensions each.
//
// Bit expansion (BYTE_SHUF + BIT_MASK):
//   1. bits32 = 4 bytes covering 32 sign bits.
//   2. set1_epi32(bits32): broadcast to all 8 int32 lanes.
//   3. shuffle_epi8(BYTE_SHUF): distribute byte 0 to lanes 0-7, byte 1 to 8-15, etc.
//      (each byte covers 8 consecutive dimensions)
//   4. AND with BIT_MASK (rotating bit-isolators [0x80,0x40,...,0x01,...]):
//      lane i retains bit (i%8) of the appropriate byte → isolates sign bit i.
//   5. cmpeq_epi8(ZERO) XOR ALLFF: convert non-zero to 0xFF, zero to 0x00.
//   6. AND with q_int8: zero out q values where sign bit = 0.
//   7. cvtepi8_epi16 + add_epi16: widen and accumulate sum_pos (int16 avoids overflow for 32 terms).
// Result: 2·sum_pos − q_sum (same identity as VNNI path).
inline float tier1_adc_avx2(const int8_t* __restrict__ q_int8,
                              const uint8_t* __restrict__ tier1,
                              int32_t q_sum) {
    static const __m256i BIT_MASK = _mm256_set_epi8(
        (int8_t)0x80,(int8_t)0x40,(int8_t)0x20,(int8_t)0x10,
        (int8_t)0x08,(int8_t)0x04,(int8_t)0x02,(int8_t)0x01,
        (int8_t)0x80,(int8_t)0x40,(int8_t)0x20,(int8_t)0x10,
        (int8_t)0x08,(int8_t)0x04,(int8_t)0x02,(int8_t)0x01,
        (int8_t)0x80,(int8_t)0x40,(int8_t)0x20,(int8_t)0x10,
        (int8_t)0x08,(int8_t)0x04,(int8_t)0x02,(int8_t)0x01,
        (int8_t)0x80,(int8_t)0x40,(int8_t)0x20,(int8_t)0x10,
        (int8_t)0x08,(int8_t)0x04,(int8_t)0x02,(int8_t)0x01
    );
    static const __m256i BYTE_SHUF = _mm256_set_epi8(
        3,3,3,3,3,3,3,3, 2,2,2,2,2,2,2,2,
        1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0
    );
    const __m256i ALLFF = _mm256_set1_epi8((int8_t)0xFF);
    const __m256i ZERO  = _mm256_setzero_si256();

    __m256i acc_lo = ZERO, acc_hi = ZERO;

    for (int blk = 0; blk < 4; ++blk) {
        __m256i q = _mm256_loadu_si256((const __m256i*)(q_int8 + blk * 32));

        uint32_t bits32;
        memcpy(&bits32, tier1 + blk * 4, 4);
        __m256i b = _mm256_set1_epi32((int)bits32);
        b = _mm256_shuffle_epi8(b, BYTE_SHUF);
        b = _mm256_and_si256(b, BIT_MASK);
        b = _mm256_xor_si256(_mm256_cmpeq_epi8(b, ZERO), ALLFF);

        __m256i q_masked = _mm256_and_si256(q, b);

        acc_lo = _mm256_add_epi16(acc_lo,
            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(q_masked, 0)));
        acc_hi = _mm256_add_epi16(acc_hi,
            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(q_masked, 1)));
    }

    __m256i acc16 = _mm256_add_epi16(acc_lo, acc_hi);
    __m256i acc32 = _mm256_add_epi32(
        _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16, 0)),
        _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16, 1)));
    __m128i s = _mm_add_epi32(
        _mm256_extracti128_si256(acc32, 0),
        _mm256_extracti128_si256(acc32, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    int32_t sum_pos = _mm_cvtsi128_si32(s);

    return (float)(2 * sum_pos - q_sum);
}

// AVX2 tier-1 ADC for arbitrary D (must be a multiple of 32 for full SIMD coverage).
// Identical to tier1_adc_avx2 but loops D/32 times instead of 4.
// Overflow: max per int16 lane = (D/32)*127 ≤ (2048/32)*127 = 8128 < 32767. Safe.
inline float tier1_adc_avx2_d(const int8_t* __restrict__ q_int8,
                                const uint8_t* __restrict__ tier1,
                                int32_t q_sum, int D) {
    static const __m256i BIT_MASK = _mm256_set_epi8(
        (int8_t)0x80,(int8_t)0x40,(int8_t)0x20,(int8_t)0x10,
        (int8_t)0x08,(int8_t)0x04,(int8_t)0x02,(int8_t)0x01,
        (int8_t)0x80,(int8_t)0x40,(int8_t)0x20,(int8_t)0x10,
        (int8_t)0x08,(int8_t)0x04,(int8_t)0x02,(int8_t)0x01,
        (int8_t)0x80,(int8_t)0x40,(int8_t)0x20,(int8_t)0x10,
        (int8_t)0x08,(int8_t)0x04,(int8_t)0x02,(int8_t)0x01,
        (int8_t)0x80,(int8_t)0x40,(int8_t)0x20,(int8_t)0x10,
        (int8_t)0x08,(int8_t)0x04,(int8_t)0x02,(int8_t)0x01
    );
    static const __m256i BYTE_SHUF = _mm256_set_epi8(
        3,3,3,3,3,3,3,3, 2,2,2,2,2,2,2,2,
        1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0
    );
    const __m256i ALLFF = _mm256_set1_epi8((int8_t)0xFF);
    const __m256i ZERO  = _mm256_setzero_si256();

    __m256i acc_lo = ZERO, acc_hi = ZERO;

    const int full_blocks = D / 32;
    for (int blk = 0; blk < full_blocks; ++blk) {
        __m256i q = _mm256_loadu_si256((const __m256i*)(q_int8 + blk * 32));

        uint32_t bits32;
        memcpy(&bits32, tier1 + blk * 4, 4);
        __m256i b = _mm256_set1_epi32((int)bits32);
        b = _mm256_shuffle_epi8(b, BYTE_SHUF);
        b = _mm256_and_si256(b, BIT_MASK);
        b = _mm256_xor_si256(_mm256_cmpeq_epi8(b, ZERO), ALLFF);

        __m256i q_masked = _mm256_and_si256(q, b);

        acc_lo = _mm256_add_epi16(acc_lo,
            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(q_masked, 0)));
        acc_hi = _mm256_add_epi16(acc_hi,
            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(q_masked, 1)));
    }

    __m256i acc16 = _mm256_add_epi16(acc_lo, acc_hi);
    __m256i acc32 = _mm256_add_epi32(
        _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16, 0)),
        _mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc16, 1)));
    __m128i s = _mm_add_epi32(
        _mm256_extracti128_si256(acc32, 0),
        _mm256_extracti128_si256(acc32, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    int32_t sum_pos = _mm_cvtsi128_si32(s);

    // scalar tail for D % 32 != 0 (D=128/256/512/960 are all multiples of 32, never hit)
    for (int i = full_blocks * 32; i < D; ++i) {
        if ((tier1[i >> 3] >> (i & 7)) & 1) sum_pos += (int32_t)q_int8[i];
    }

    return (float)(2 * sum_pos - q_sum);
}
#endif // __AVX2__

inline float tier1_adc_fast(const int8_t* q_int8, const uint8_t* tier1, int32_t q_sum = 0) {
#if defined(__AVX512VNNI__)
    return tier1_adc_vnni(q_int8, tier1, q_sum);
#elif defined(__AVX2__)
    return tier1_adc_avx2(q_int8, tier1, q_sum);
#else
    (void)q_sum;
    return tier1_adc_scalar(q_int8, tier1, 128);
#endif
}

inline float tier1_adc_fast_d(const int8_t* q_int8, const uint8_t* tier1,
                               int32_t q_sum, int D) {
    if (D == 128) {
        return tier1_adc_fast(q_int8, tier1, q_sum);
    }
#if defined(__AVX512VNNI__)
    return tier1_adc_vnni_d(q_int8, tier1, q_sum, D);
#elif defined(__AVX2__)
    return tier1_adc_avx2_d(q_int8, tier1, q_sum, D);
#else
    (void)q_sum;
    return tier1_adc_scalar(q_int8, tier1, D);
#endif
}

// ============================================================
// Tier-2: 4-bit nibble ADC (scalar path)
// lut[code][subspace]: precomputed inner-product scores for each nibble value and subspace.
// Iterates over 32 nibbles; subspace = d/2 (pairs of nibbles share a subspace).
// ============================================================

inline float tier2_adc_scalar(const int8_t lut[16][16], const uint8_t* tier2) {
#if defined(__AVX512F__)
    // AVX512F: 2 gathers of 16 lanes cover all 32 nibbles (vs AVX2's 4 gathers of 8).
    // For each subspace i (0..15):
    //   lo nibble = tier2[i] & 0xF → look up lut[lo_nib][i] (even dim 2i)
    //   hi nibble = tier2[i] >> 4   → look up lut[hi_nib][i] (odd  dim 2i+1)
    // byte offset into lut (row-major int8_t[16][16]) = nibble*16 + subspace.
    {
    __m128i tv = _mm_loadu_si128((const __m128i*)tier2);
    const __m128i mask0f128 = _mm_set1_epi8(0x0F);
    __m128i lo8 = _mm_and_si128(tv, mask0f128);
    __m128i hi8 = _mm_and_si128(_mm_srli_epi16(tv, 4), mask0f128);
    // zero-extend 16 uint8 nibbles → 16 int32 lanes each
    __m512i lo_nib = _mm512_cvtepu8_epi32(lo8);
    __m512i hi_nib = _mm512_cvtepu8_epi32(hi8);
    const __m512i subs = _mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    // byte offset = nibble * 16 + subspace
    __m512i idx_lo = _mm512_add_epi32(_mm512_slli_epi32(lo_nib, 4), subs);
    __m512i idx_hi = _mm512_add_epi32(_mm512_slli_epi32(hi_nib, 4), subs);
    // gather reads 4 bytes; sign-extend LSByte via slli(24)+srai(24).
    // max byte offset = 15*16+15 = 255; 3-byte overread is safe (lut in struct).
    __m512i r0 = _mm512_srai_epi32(_mm512_slli_epi32(
        _mm512_i32gather_epi32(idx_lo, (const int*)lut, 1), 24), 24);
    __m512i r1 = _mm512_srai_epi32(_mm512_slli_epi32(
        _mm512_i32gather_epi32(idx_hi, (const int*)lut, 1), 24), 24);
    return (float)_mm512_reduce_add_epi32(_mm512_add_epi32(r0, r1));
    }
#elif defined(__AVX2__)
    __m128i tv = _mm_loadu_si128((const __m128i*)tier2);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m128i lo8 = _mm_and_si128(tv, mask0f);
    __m128i hi8 = _mm_and_si128(_mm_srli_epi16(tv, 4), mask0f);
    const __m256i subs07 = _mm256_set_epi32(7,6,5,4,3,2,1,0);
    const __m256i subs8f = _mm256_set_epi32(15,14,13,12,11,10,9,8);
    __m256i lo07 = _mm256_cvtepu8_epi32(lo8);
    __m256i hi07 = _mm256_cvtepu8_epi32(hi8);
    __m256i lo8f = _mm256_cvtepu8_epi32(_mm_srli_si128(lo8, 8));
    __m256i hi8f = _mm256_cvtepu8_epi32(_mm_srli_si128(hi8, 8));
    // gather: byte offset = nibble*16 + subspace; reads 4 bytes, only byte 0 used.
    // lut is always embedded in a larger struct so 3-byte overread at max index is safe.
    __m256i r0 = _mm256_srai_epi32(_mm256_slli_epi32(
        _mm256_i32gather_epi32((const int*)lut,
            _mm256_add_epi32(_mm256_slli_epi32(lo07, 4), subs07), 1), 24), 24);
    __m256i r1 = _mm256_srai_epi32(_mm256_slli_epi32(
        _mm256_i32gather_epi32((const int*)lut,
            _mm256_add_epi32(_mm256_slli_epi32(hi07, 4), subs07), 1), 24), 24);
    __m256i r2 = _mm256_srai_epi32(_mm256_slli_epi32(
        _mm256_i32gather_epi32((const int*)lut,
            _mm256_add_epi32(_mm256_slli_epi32(lo8f, 4), subs8f), 1), 24), 24);
    __m256i r3 = _mm256_srai_epi32(_mm256_slli_epi32(
        _mm256_i32gather_epi32((const int*)lut,
            _mm256_add_epi32(_mm256_slli_epi32(hi8f, 4), subs8f), 1), 24), 24);
    __m256i acc256 = _mm256_add_epi32(_mm256_add_epi32(r0, r1), _mm256_add_epi32(r2, r3));
    __m128i lo128 = _mm256_castsi256_si128(acc256);
    __m128i hi128 = _mm256_extracti128_si256(acc256, 1);
    __m128i s = _mm_add_epi32(lo128, hi128);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return (float)_mm_cvtsi128_si32(s);
#else
    int32_t acc = 0;
    for (int d = 0; d < 32; ++d) {
        uint8_t nibble;
        if (d & 1) nibble = (tier2[d>>1] >> 4) & 0xF;
        else        nibble =  tier2[d>>1]        & 0xF;
        acc += (int32_t)lut[nibble][d >> 1];
    }
    return (float)acc;
#endif
}

// ============================================================
// Symmetric int8 dot product Σᵢ x[i]·y[i] over D elements.
// Used for SQ8 reranking after beam search (both vectors are int8-quantized).
//
// VNNI path: vpdpbusd requires one operand to be unsigned.
//   Bias trick: xu = x + 128 shifts int8 [-127,127] to uint8 [1,255].
//   Correction: dot(xu, y) = dot(x+128, y) = dot(x,y) + 128·Σy, so
//   sum_y is accumulated simultaneously via dpbusd(ones), then subtracted.
//   This avoids int16 widening and processes 64 elements per dpbusd.
//
// AVX2 path: sign-extends int8 → int16, uses madd_epi16 (multiplies and adds pairs).
// ============================================================
inline int32_t dot_s8_s8(const int8_t* __restrict__ x,
                         const int8_t* __restrict__ y, int D) {
#if defined(__AVX512VNNI__)
    __m512i acc = _mm512_setzero_si512();
    __m512i ssy = _mm512_setzero_si512();
    const __m512i bias = _mm512_set1_epi8((char)(uint8_t)128);
    const __m512i ones = _mm512_set1_epi8(1);
    int i = 0;
    for (; i + 64 <= D; i += 64) {
        __m512i xv = _mm512_loadu_si512((const void*)(x + i));
        __m512i yv = _mm512_loadu_si512((const void*)(y + i));
        __m512i xu = _mm512_add_epi8(xv, bias);
        acc = _mm512_dpbusd_epi32(acc, xu, yv);
        ssy = _mm512_dpbusd_epi32(ssy, _mm512_add_epi8(yv, bias), ones);
    }
    int32_t dot_biased = _mm512_reduce_add_epi32(acc);
    int32_t sum_yb     = _mm512_reduce_add_epi32(ssy);
    int processed = i;
    int32_t sum_y = sum_yb - 128 * processed;
    int32_t dot = dot_biased - 128 * sum_y;
    for (; i < D; ++i) dot += (int32_t)x[i] * (int32_t)y[i];
    return dot;
#elif defined(__AVX2__)
    // 2x unrolled: two independent acc chains hide the 3-cycle vpmaddwd latency.
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        __m256i xa = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(x + i)));
        __m256i ya = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(y + i)));
        __m256i xb = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(x + i + 16)));
        __m256i yb = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(y + i + 16)));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(xa, ya));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(xb, yb));
    }
    __m256i acc = _mm256_add_epi32(acc0, acc1);
    for (; i + 16 <= D; i += 16) {
        __m256i xv = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(x + i)));
        __m256i yv = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(y + i)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(xv, yv));
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    int32_t dot = _mm_cvtsi128_si32(s);
    for (; i < D; ++i) dot += (int32_t)x[i] * (int32_t)y[i];
    return dot;
#else
    int32_t dot = 0;
    for (int i = 0; i < D; ++i) dot += (int32_t)x[i] * (int32_t)y[i];
    return dot;
#endif
}

// Compute dot_s8_s8 for 8 nodes simultaneously using the same unsigned×signed VNNI trick.
// x: query int8 [D]; ys[8]: node int8 vectors each [D]; dots[8]: output.
inline void dot_s8_s8_8x(const int8_t* __restrict__ x,
                          const int8_t* const* __restrict__ ys,
                          int D, int32_t dots[8]) {
#if defined(__AVX512VNNI__)
    __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512(), acc3 = _mm512_setzero_si512();
    __m512i acc4 = _mm512_setzero_si512(), acc5 = _mm512_setzero_si512();
    __m512i acc6 = _mm512_setzero_si512(), acc7 = _mm512_setzero_si512();
    __m512i ssy0 = _mm512_setzero_si512(), ssy1 = _mm512_setzero_si512();
    __m512i ssy2 = _mm512_setzero_si512(), ssy3 = _mm512_setzero_si512();
    __m512i ssy4 = _mm512_setzero_si512(), ssy5 = _mm512_setzero_si512();
    __m512i ssy6 = _mm512_setzero_si512(), ssy7 = _mm512_setzero_si512();
    const __m512i bias = _mm512_set1_epi8((char)(uint8_t)128);
    const __m512i ones = _mm512_set1_epi8(1);
    int i = 0;
    for (; i + 64 <= D; i += 64) {
        __m512i xv = _mm512_loadu_si512(x + i);
        __m512i xu = _mm512_add_epi8(xv, bias);
        __m512i yv;
#define SQ8_8X_STEP(K) \
        yv = _mm512_loadu_si512(ys[K] + i); \
        acc##K = _mm512_dpbusd_epi32(acc##K, xu, yv); \
        ssy##K = _mm512_dpbusd_epi32(ssy##K, _mm512_add_epi8(yv, bias), ones);
        SQ8_8X_STEP(0) SQ8_8X_STEP(1) SQ8_8X_STEP(2) SQ8_8X_STEP(3)
        SQ8_8X_STEP(4) SQ8_8X_STEP(5) SQ8_8X_STEP(6) SQ8_8X_STEP(7)
#undef SQ8_8X_STEP
    }
    const int processed = i;
#define SQ8_8X_REDUCE(K) do { \
        int32_t db = _mm512_reduce_add_epi32(acc##K); \
        int32_t sb = _mm512_reduce_add_epi32(ssy##K); \
        dots[K] = db - 128 * (sb - 128 * processed); \
    } while(0)
    SQ8_8X_REDUCE(0); SQ8_8X_REDUCE(1); SQ8_8X_REDUCE(2); SQ8_8X_REDUCE(3);
    SQ8_8X_REDUCE(4); SQ8_8X_REDUCE(5); SQ8_8X_REDUCE(6); SQ8_8X_REDUCE(7);
#undef SQ8_8X_REDUCE
    for (; i < D; ++i)
        for (int k = 0; k < 8; ++k)
            dots[k] += (int32_t)x[i] * (int32_t)ys[k][i];
#elif defined(__AVX2__)
    __m256i a0a = _mm256_setzero_si256(), a0b = _mm256_setzero_si256();
    __m256i a1a = _mm256_setzero_si256(), a1b = _mm256_setzero_si256();
    __m256i a2a = _mm256_setzero_si256(), a2b = _mm256_setzero_si256();
    __m256i a3a = _mm256_setzero_si256(), a3b = _mm256_setzero_si256();
    __m256i a4a = _mm256_setzero_si256(), a4b = _mm256_setzero_si256();
    __m256i a5a = _mm256_setzero_si256(), a5b = _mm256_setzero_si256();
    __m256i a6a = _mm256_setzero_si256(), a6b = _mm256_setzero_si256();
    __m256i a7a = _mm256_setzero_si256(), a7b = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        __m256i xa = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(x + i)));
        __m256i xb = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(x + i + 16)));
#define AVX2_8X_STEP(Aa, Ab, YS) do { \
        __m256i ya = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)((YS) + i))); \
        __m256i yb = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)((YS) + i + 16))); \
        Aa = _mm256_add_epi32(Aa, _mm256_madd_epi16(xa, ya)); \
        Ab = _mm256_add_epi32(Ab, _mm256_madd_epi16(xb, yb)); \
    } while(0)
        AVX2_8X_STEP(a0a,a0b,ys[0]); AVX2_8X_STEP(a1a,a1b,ys[1]);
        AVX2_8X_STEP(a2a,a2b,ys[2]); AVX2_8X_STEP(a3a,a3b,ys[3]);
        AVX2_8X_STEP(a4a,a4b,ys[4]); AVX2_8X_STEP(a5a,a5b,ys[5]);
        AVX2_8X_STEP(a6a,a6b,ys[6]); AVX2_8X_STEP(a7a,a7b,ys[7]);
#undef AVX2_8X_STEP
    }
    auto avx2_reduce = [](const __m256i& a, const __m256i& b) -> int32_t {
        __m256i v = _mm256_add_epi32(a, b);
        __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        return _mm_cvtsi128_si32(s);
    };
    dots[0]=avx2_reduce(a0a,a0b); dots[1]=avx2_reduce(a1a,a1b);
    dots[2]=avx2_reduce(a2a,a2b); dots[3]=avx2_reduce(a3a,a3b);
    dots[4]=avx2_reduce(a4a,a4b); dots[5]=avx2_reduce(a5a,a5b);
    dots[6]=avx2_reduce(a6a,a6b); dots[7]=avx2_reduce(a7a,a7b);
    for (; i + 16 <= D; i += 16) {
        __m256i xa = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(x + i)));
#define S8_8X_SSE(K) do { \
        __m256i _m = _mm256_madd_epi16(xa, _mm256_cvtepi8_epi16( \
            _mm_loadu_si128((const __m128i*)(ys[K] + i)))); \
        __m128i _s = _mm_add_epi32(_mm256_castsi256_si128(_m), \
                                    _mm256_extracti128_si256(_m, 1)); \
        _s = _mm_add_epi32(_s, _mm_shuffle_epi32(_s, 0x4E)); \
        _s = _mm_add_epi32(_s, _mm_shuffle_epi32(_s, 0xB1)); \
        dots[K] += _mm_cvtsi128_si32(_s); \
    } while(0)
        S8_8X_SSE(0); S8_8X_SSE(1); S8_8X_SSE(2); S8_8X_SSE(3);
        S8_8X_SSE(4); S8_8X_SSE(5); S8_8X_SSE(6); S8_8X_SSE(7);
#undef S8_8X_SSE
    }
    for (; i < D; ++i)
        for (int k = 0; k < 8; ++k)
            dots[k] += (int32_t)x[i] * (int32_t)ys[k][i];
#else
    for (int k = 0; k < 8; ++k) {
        int32_t d = 0;
        for (int j = 0; j < D; ++j) d += (int32_t)x[j] * (int32_t)ys[k][j];
        dots[k] = d;
    }
#endif
}

// 16-way batch int8 dot product (symmetric, bias trick).
// AVX512VNNI: 16 acc + 16 ssy zmm (fills all 32 vector regs; bias/ones spill to L1, negligible).
// AVX2 fallback: two consecutive dot_s8_s8_8x calls.
inline void dot_s8_s8_16x(const int8_t* __restrict__ x,
                           const int8_t* const* __restrict__ ys,
                           int D, int32_t dots[16]) {
#if defined(__AVX512VNNI__)
    __m512i acc0  = _mm512_setzero_si512(), acc1  = _mm512_setzero_si512();
    __m512i acc2  = _mm512_setzero_si512(), acc3  = _mm512_setzero_si512();
    __m512i acc4  = _mm512_setzero_si512(), acc5  = _mm512_setzero_si512();
    __m512i acc6  = _mm512_setzero_si512(), acc7  = _mm512_setzero_si512();
    __m512i acc8  = _mm512_setzero_si512(), acc9  = _mm512_setzero_si512();
    __m512i acc10 = _mm512_setzero_si512(), acc11 = _mm512_setzero_si512();
    __m512i acc12 = _mm512_setzero_si512(), acc13 = _mm512_setzero_si512();
    __m512i acc14 = _mm512_setzero_si512(), acc15 = _mm512_setzero_si512();
    __m512i ssy0  = _mm512_setzero_si512(), ssy1  = _mm512_setzero_si512();
    __m512i ssy2  = _mm512_setzero_si512(), ssy3  = _mm512_setzero_si512();
    __m512i ssy4  = _mm512_setzero_si512(), ssy5  = _mm512_setzero_si512();
    __m512i ssy6  = _mm512_setzero_si512(), ssy7  = _mm512_setzero_si512();
    __m512i ssy8  = _mm512_setzero_si512(), ssy9  = _mm512_setzero_si512();
    __m512i ssy10 = _mm512_setzero_si512(), ssy11 = _mm512_setzero_si512();
    __m512i ssy12 = _mm512_setzero_si512(), ssy13 = _mm512_setzero_si512();
    __m512i ssy14 = _mm512_setzero_si512(), ssy15 = _mm512_setzero_si512();
    const __m512i bias = _mm512_set1_epi8((char)(uint8_t)128);
    const __m512i ones = _mm512_set1_epi8(1);
    int i = 0;
    for (; i + 64 <= D; i += 64) {
        __m512i xv = _mm512_loadu_si512(x + i);
        __m512i xu = _mm512_add_epi8(xv, bias);
        __m512i yv;
#define SQ8_16X_STEP(K) \
        yv = _mm512_loadu_si512(ys[K] + i); \
        acc##K = _mm512_dpbusd_epi32(acc##K, xu, yv); \
        ssy##K = _mm512_dpbusd_epi32(ssy##K, _mm512_add_epi8(yv, bias), ones);
        SQ8_16X_STEP(0)  SQ8_16X_STEP(1)  SQ8_16X_STEP(2)  SQ8_16X_STEP(3)
        SQ8_16X_STEP(4)  SQ8_16X_STEP(5)  SQ8_16X_STEP(6)  SQ8_16X_STEP(7)
        SQ8_16X_STEP(8)  SQ8_16X_STEP(9)  SQ8_16X_STEP(10) SQ8_16X_STEP(11)
        SQ8_16X_STEP(12) SQ8_16X_STEP(13) SQ8_16X_STEP(14) SQ8_16X_STEP(15)
#undef SQ8_16X_STEP
    }
    const int processed = i;
#define SQ8_16X_REDUCE(K) do { \
        int32_t db = _mm512_reduce_add_epi32(acc##K); \
        int32_t sb = _mm512_reduce_add_epi32(ssy##K); \
        dots[K] = db - 128 * (sb - 128 * processed); \
    } while(0)
    SQ8_16X_REDUCE(0);  SQ8_16X_REDUCE(1);  SQ8_16X_REDUCE(2);  SQ8_16X_REDUCE(3);
    SQ8_16X_REDUCE(4);  SQ8_16X_REDUCE(5);  SQ8_16X_REDUCE(6);  SQ8_16X_REDUCE(7);
    SQ8_16X_REDUCE(8);  SQ8_16X_REDUCE(9);  SQ8_16X_REDUCE(10); SQ8_16X_REDUCE(11);
    SQ8_16X_REDUCE(12); SQ8_16X_REDUCE(13); SQ8_16X_REDUCE(14); SQ8_16X_REDUCE(15);
#undef SQ8_16X_REDUCE
    for (; i < D; ++i)
        for (int k = 0; k < 16; ++k)
            dots[k] += (int32_t)x[i] * (int32_t)ys[k][i];
#else
    dot_s8_s8_8x(x, ys,     D, dots);
    dot_s8_s8_8x(x, ys + 8, D, dots + 8);
#endif
}

// Encode float vector → symmetric int8 with per-vector max-absolute-value scale.
// Scale = 127 / max(|v[i]|): maps the largest-magnitude component to exactly ±127.
// Symmetric range [-127, 127] (not [-128, 127]) preserves the dot_s8_s8 symmetry invariant.
// Returns mx = max(|v[i]|) so the caller can recover true distances from int8 dot products.
//
// AVX-512F: 16 floats/iter — pass-1 uses _mm512_abs_ps + reduce_max; pass-2 uses
//   cvtps_epi32 (round-to-nearest-even) + cvtsepi32_epi8 (saturating pack).
// AVX2: 8 floats/iter — pass-1 via andnot abs trick; pass-2 via packs_epi32+packs_epi16.
// Both eliminate the per-element std::lround (which manipulates MXCSR, ~15 cycles/call).
inline float sq8_encode_sym(const float* __restrict__ v, int8_t* __restrict__ out, int D) {
#if defined(__AVX512F__)
    // Pass 1: max|v|. 2x unrolled: two independent vmax chains hide 4-cycle vpsmaxps latency.
    __m512 vmax0 = _mm512_setzero_ps(), vmax1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= D; i += 32) {
        vmax0 = _mm512_max_ps(vmax0, _mm512_abs_ps(_mm512_loadu_ps(v + i)));
        vmax1 = _mm512_max_ps(vmax1, _mm512_abs_ps(_mm512_loadu_ps(v + i + 16)));
    }
    __m512 vmax = _mm512_max_ps(vmax0, vmax1);
    for (; i + 16 <= D; i += 16)
        vmax = _mm512_max_ps(vmax, _mm512_abs_ps(_mm512_loadu_ps(v + i)));
    float mx = _mm512_reduce_max_ps(vmax);
    for (; i < D; ++i) { float a = std::fabs(v[i]); if (a > mx) mx = a; }

    const float inv = (mx > 0.f) ? (127.f / mx) : 0.f;
    const __m512  vinv = _mm512_set1_ps(inv);
    const __m512i vhi  = _mm512_set1_epi32(127);
    const __m512i vlo  = _mm512_set1_epi32(-127);
    // Pass 2: scale + clamp + pack. 2x unrolled for instruction-level parallelism.
    i = 0;
    for (; i + 32 <= D; i += 32) {
        __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(v + i),      vinv));
        __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(v + i + 16), vinv));
        q0 = _mm512_max_epi32(vlo, _mm512_min_epi32(q0, vhi));
        q1 = _mm512_max_epi32(vlo, _mm512_min_epi32(q1, vhi));
        _mm_storeu_si128((__m128i*)(out + i),      _mm512_cvtsepi32_epi8(q0));
        _mm_storeu_si128((__m128i*)(out + i + 16), _mm512_cvtsepi32_epi8(q1));
    }
    for (; i + 16 <= D; i += 16) {
        __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(v + i), vinv));
        q = _mm512_max_epi32(vlo, _mm512_min_epi32(q, vhi));
        _mm_storeu_si128((__m128i*)(out + i), _mm512_cvtsepi32_epi8(q));
    }
    for (; i < D; ++i) {
        int q = (int)(v[i] * inv + (v[i] * inv >= 0.f ? 0.5f : -0.5f));
        out[i] = (int8_t)(q < -127 ? -127 : q > 127 ? 127 : q);
    }
    return mx;
#elif defined(__AVX2__)
    const __m256 sign_mask = _mm256_set1_ps(-0.f);
    __m256 vmax = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= D; i += 8)
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(v + i)));
    {
        __m128 hi4 = _mm256_extractf128_ps(vmax, 1);
        __m128 lo4 = _mm256_castps256_ps128(vmax);
        __m128 m4  = _mm_max_ps(lo4, hi4);
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float mx = _mm_cvtss_f32(m4);
        for (int j = i; j < D; ++j) { float a = std::fabs(v[j]); if (a > mx) mx = a; }

        const float inv = (mx > 0.f) ? (127.f / mx) : 0.f;
        const __m256  vinv = _mm256_set1_ps(inv);
        const __m256i vhi  = _mm256_set1_epi32(127);
        const __m256i vlo  = _mm256_set1_epi32(-127);
        i = 0;
        for (; i + 8 <= D; i += 8) {
            __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + i), vinv));
            q = _mm256_max_epi32(vlo, _mm256_min_epi32(q, vhi));
            __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(q),
                                           _mm256_extracti128_si256(q, 1));
            __m128i p8  = _mm_packs_epi16(p16, _mm_setzero_si128());
            _mm_storel_epi64((__m128i*)(out + i), p8);
        }
        for (; i < D; ++i) {
            int qi = (int)(v[i] * inv + (v[i] * inv >= 0.f ? 0.5f : -0.5f));
            out[i] = (int8_t)(qi < -127 ? -127 : qi > 127 ? 127 : qi);
        }
        return mx;
    }
#else
    float mx = 0.f;
    for (int i = 0; i < D; ++i) { float a = std::fabs(v[i]); if (a > mx) mx = a; }
    const float inv = (mx > 0.f) ? (127.f / mx) : 0.f;
    for (int i = 0; i < D; ++i) {
        int q = (int)std::lround(v[i] * inv);
        out[i] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
    }
    return mx;
#endif
}

// Encode float vector v (D elements) → nibble-packed SQ4 (interleaved layout).
// Layout: out[i] = (code[2i] & 0xF) | ((code[2i+1] & 0xF) << 4)
// Code c = round(v[d] * 7 / mx) + 8, clamped [1,15] (8 represents 0.0).
// Returns mx = max|v[d]| for dequantisation.  out must be at least (D+1)/2 bytes.
inline float sq4_encode_sym(const float* __restrict__ v, uint8_t* __restrict__ out, int D) {
    float mx = 0.f;
#if defined(__AVX512F__)
    { __m512 vmax = _mm512_setzero_ps(); int i = 0;
      for (; i + 16 <= D; i += 16)
          vmax = _mm512_max_ps(vmax, _mm512_abs_ps(_mm512_loadu_ps(v + i)));
      mx = _mm512_reduce_max_ps(vmax);
      for (; i < D; ++i) { float a = std::fabs(v[i]); if (a > mx) mx = a; } }
#elif defined(__AVX2__)
    { __m256 sign_mask = _mm256_set1_ps(-0.f);
      __m256 vmax = _mm256_setzero_ps(); int i = 0;
      for (; i + 8 <= D; i += 8)
          vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(v + i)));
      __m128 lo = _mm256_castps256_ps128(vmax), hi = _mm256_extractf128_ps(vmax, 1);
      __m128 m = _mm_max_ps(lo, hi); m = _mm_max_ps(m, _mm_movehl_ps(m, m));
      m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1)); mx = _mm_cvtss_f32(m);
      for (; i < D; ++i) { float a = std::fabs(v[i]); if (a > mx) mx = a; } }
#else
    for (int i = 0; i < D; ++i) { float a = std::fabs(v[i]); if (a > mx) mx = a; }
#endif
    const float inv = (mx > 0.f) ? (7.f / mx) : 0.f;
    const int stride = (D + 1) / 2;
#if defined(__AVX512F__)
    { const __m512 vinv = _mm512_set1_ps(inv);
      const __m512 v8   = _mm512_set1_ps(8.f);
      const __m512i vone = _mm512_set1_epi32(1);
      const __m512i v15i = _mm512_set1_epi32(15);
      static const __m128i shuf_e = _mm_set_epi8(
          -1,-1,-1,-1,-1,-1,-1,-1, 14,12,10,8, 6,4,2,0);
      static const __m128i shuf_o = _mm_set_epi8(
          -1,-1,-1,-1,-1,-1,-1,-1, 15,13,11,9, 7,5,3,1);
      int i = 0;
      for (; i + 16 <= D; i += 16) {
          __m512i qi = _mm512_cvtps_epi32(
              _mm512_fmadd_ps(_mm512_loadu_ps(v + i), vinv, v8));
          qi = _mm512_max_epi32(vone, _mm512_min_epi32(v15i, qi));
          __m128i b = _mm512_cvtusepi32_epi8(qi);
          _mm_storel_epi64((__m128i*)(out + i / 2),
              _mm_or_si128(_mm_shuffle_epi8(b, shuf_e),
                           _mm_slli_epi16(_mm_shuffle_epi8(b, shuf_o), 4)));
      }
      for (int j = i; j < D; j += 2) {
          float t0 = v[j] * inv;
          int c0 = (int)(t0 + (t0 >= 0.f ? 0.5f : -0.5f)) + 8;
          c0 = c0 < 1 ? 1 : c0 > 15 ? 15 : c0;
          int c1 = 8;
          if (j + 1 < D) {
              float t1 = v[j + 1] * inv;
              c1 = (int)(t1 + (t1 >= 0.f ? 0.5f : -0.5f)) + 8;
              c1 = c1 < 1 ? 1 : c1 > 15 ? 15 : c1;
          }
          out[j / 2] = (uint8_t)((c0 & 0xF) | ((c1 & 0xF) << 4));
      } }
#else
    for (int i = 0; i < stride; ++i) {
        int d0 = 2 * i;
        float t0 = v[d0] * inv;
        int c0 = (int)(t0 + (t0 >= 0.f ? 0.5f : -0.5f)) + 8;
        c0 = c0 < 1 ? 1 : c0 > 15 ? 15 : c0;
        int c1 = 8;
        if (d0 + 1 < D) {
            float t1 = v[d0 + 1] * inv;
            c1 = (int)(t1 + (t1 >= 0.f ? 0.5f : -0.5f)) + 8;
            c1 = c1 < 1 ? 1 : c1 > 15 ? 15 : c1;
        }
        out[i] = (uint8_t)((c0 & 0xF) | ((c1 & 0xF) << 4));
    }
#endif
    return mx;
}

// Asymmetric SQ4 encoder (min-max range quantization).
// Encodes v[d] = round((v[d] - min_v) / range * 15), packed as 4+4 nibbles.
// decode(c) = c * range/15 + min_v,  c ∈ [0,15] (unsigned).
// Returns {min_v, range = max_v - min_v, ||x_decoded||²}.
// norm_sq uses decoded (quantized) values for consistency with the distance kernel:
//   dist = q_norm_sq + ||x_dec||² - 2*<q, x_dec>*scale = ||q - x_dec||²
// sq4_meta_.max stores range (not abs-max as in symmetric encoding).
inline std::tuple<float,float,float> sq4_encode_asym(const float* __restrict__ v,
                                                      uint8_t* __restrict__ out, int D) {
    float mn = v[0], mx = v[0];
#if defined(__AVX512F__)
    { __m512 vmin = _mm512_set1_ps(v[0]), vmax = _mm512_set1_ps(v[0]); int i = 1;
      for (; i + 16 <= D; i += 16) {
          __m512 vv = _mm512_loadu_ps(v + i);
          vmin = _mm512_min_ps(vmin, vv);
          vmax = _mm512_max_ps(vmax, vv);
      }
      mn = _mm512_reduce_min_ps(vmin); mx = _mm512_reduce_max_ps(vmax);
      for (; i < D; ++i) { if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; } }
#elif defined(__AVX2__)
    { __m256 vmin = _mm256_set1_ps(v[0]), vmax = _mm256_set1_ps(v[0]); int i = 1;
      for (; i + 8 <= D; i += 8) {
          __m256 vv = _mm256_loadu_ps(v + i);
          vmin = _mm256_min_ps(vmin, vv); vmax = _mm256_max_ps(vmax, vv);
      }
      __m128 lo, hi, s;
      lo=_mm256_castps256_ps128(vmin); hi=_mm256_extractf128_ps(vmin,1);
      s=_mm_min_ps(lo,hi); s=_mm_min_ps(s,_mm_movehl_ps(s,s));
      s=_mm_min_ss(s,_mm_shuffle_ps(s,s,1)); mn=_mm_cvtss_f32(s);
      lo=_mm256_castps256_ps128(vmax); hi=_mm256_extractf128_ps(vmax,1);
      s=_mm_max_ps(lo,hi); s=_mm_max_ps(s,_mm_movehl_ps(s,s));
      s=_mm_max_ss(s,_mm_shuffle_ps(s,s,1)); mx=_mm_cvtss_f32(s);
      for (; i < D; ++i) { if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; } }
#else
    for (int i = 1; i < D; ++i) {
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
    }
#endif
    const float range = mx - mn;
    const float inv   = (range > 0.f) ? (15.f / range) : 0.f;
    const float s15   = range / 15.f;
    const int   stride = (D + 1) / 2;
    float norm_sq = 0.f;
#if defined(__AVX512F__)
    { const __m512 vmn   = _mm512_set1_ps(mn);
      const __m512 vinv  = _mm512_set1_ps(inv);
      const __m512 vs15  = _mm512_set1_ps(s15);
      const __m512 vhalf = _mm512_set1_ps(0.5f);
      const __m512i vzero = _mm512_setzero_si512();
      const __m512i v15i  = _mm512_set1_epi32(15);
      static const __m128i shuf_e = _mm_set_epi8(
          -1,-1,-1,-1,-1,-1,-1,-1, 14,12,10,8, 6,4,2,0);
      static const __m128i shuf_o = _mm_set_epi8(
          -1,-1,-1,-1,-1,-1,-1,-1, 15,13,11,9, 7,5,3,1);
      __m512 vnsq = _mm512_setzero_ps();
      int i = 0;
      for (; i + 16 <= D; i += 16) {
          __m512 vf = _mm512_loadu_ps(v + i);
          __m512i qi = _mm512_cvttps_epi32(
              _mm512_add_ps(_mm512_mul_ps(_mm512_sub_ps(vf, vmn), vinv), vhalf));
          qi = _mm512_max_epi32(vzero, _mm512_min_epi32(v15i, qi));
          __m128i b = _mm512_cvtusepi32_epi8(qi);
          _mm_storel_epi64((__m128i*)(out + i / 2),
              _mm_or_si128(_mm_shuffle_epi8(b, shuf_e),
                           _mm_slli_epi16(_mm_shuffle_epi8(b, shuf_o), 4)));
          __m512 xd = _mm512_fmadd_ps(_mm512_cvtepi32_ps(qi), vs15, vmn);
          vnsq = _mm512_fmadd_ps(xd, xd, vnsq);
      }
      norm_sq = _mm512_reduce_add_ps(vnsq);
      for (int j = i; j < D; j += 2) {
          int c0 = (int)((v[j] - mn) * inv + 0.5f);
          c0 = c0 < 0 ? 0 : c0 > 15 ? 15 : c0;
          int c1 = 0;
          if (j + 1 < D) {
              int c1t = (int)((v[j + 1] - mn) * inv + 0.5f);
              c1 = c1t < 0 ? 0 : c1t > 15 ? 15 : c1t;
          }
          out[j / 2] = (uint8_t)((c0 & 0xF) | ((c1 & 0xF) << 4));
          float xd0 = (float)c0 * s15 + mn;
          norm_sq += xd0 * xd0;
          if (j + 1 < D) {
              float xd1 = (float)c1 * s15 + mn;
              norm_sq += xd1 * xd1;
          }
      } }
#else
    for (int i = 0; i < stride; ++i) {
        int d0 = 2 * i;
        int c0 = (int)((v[d0] - mn) * inv + 0.5f);
        c0 = c0 < 0 ? 0 : c0 > 15 ? 15 : c0;
        int c1 = 0;
        if (d0 + 1 < D) {
            int c1t = (int)((v[d0 + 1] - mn) * inv + 0.5f);
            c1 = c1t < 0 ? 0 : c1t > 15 ? 15 : c1t;
        }
        out[i] = (uint8_t)((c0 & 0xF) | ((c1 & 0xF) << 4));
        // accumulate ||x_dec||² using quantized codes for distance consistency
        float xd0 = (float)c0 * s15 + mn;
        norm_sq += xd0 * xd0;
        if (d0 + 1 < D) {
            float xd1 = (float)c1 * s15 + mn;
            norm_sq += xd1 * xd1;
        }
    }
#endif
    return {mn, range, norm_sq};
}

// Asymmetric dot product: q_i8 (int8, D elems) · decode(sq4 nibbles).
// decode(c) = c - 8 ∈ [-7, 7].  interleaved layout: byte[i] = lo(dim 2i) | hi(dim 2i+1).
// AVX2: 16-byte SQ4 block → 32 dims via unpacklo/hi_epi8 + madd_epi16.
inline int32_t dot_q_sq4(const int8_t* __restrict__ q_i8,
                          const uint8_t* __restrict__ sq4, int D) {
    const int stride = (D + 1) / 2;
#if defined(__AVX512VNNI__)
    // Vectorized q_sum: int8 horizontal sum via int16 madd trick (64 elems/iter).
    // Uses AVX-512BW (_mm512_cvtepi8_epi16, _mm512_madd_epi16) — implied by __AVX512VNNI__ on x86.
    __m512i qsum_acc = _mm512_setzero_si512();
    const __m512i ones16 = _mm512_set1_epi16(1);
    int d = 0;
    for (; d + 64 <= D; d += 64) {
        __m512i q = _mm512_loadu_si512((const __m512i*)(q_i8 + d));
        __m512i qlo16 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(q));
        __m512i qhi16 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(q, 1));
        qsum_acc = _mm512_add_epi32(qsum_acc, _mm512_madd_epi16(qlo16, ones16));
        qsum_acc = _mm512_add_epi32(qsum_acc, _mm512_madd_epi16(qhi16, ones16));
    }
    int32_t q_sum = _mm512_reduce_add_epi32(qsum_acc);
    for (; d < D; ++d) q_sum += (int32_t)q_i8[d];
    __m512i vacc = _mm512_setzero_si512();
    const __m128i mask0F_128 = _mm_set1_epi8(0x0F);
    int bi = 0;
    for (; bi + 32 <= stride; bi += 32) {
        __m128i d0 = _mm_loadu_si128((const __m128i*)(sq4 + bi));
        __m128i d1 = _mm_loadu_si128((const __m128i*)(sq4 + bi + 16));
        __m128i l0 = _mm_and_si128(d0, mask0F_128);
        __m128i h0 = _mm_and_si128(_mm_srli_epi16(d0, 4), mask0F_128);
        __m128i l1 = _mm_and_si128(d1, mask0F_128);
        __m128i h1 = _mm_and_si128(_mm_srli_epi16(d1, 4), mask0F_128);
        // seq0=dims0-15, seq1=dims16-31, seq2=dims32-47, seq3=dims48-63.
        // xvec must be sequential [dims0-63] to match qvec (dpbusd multiplies
        // byte-position-aligned lanes): lo256 = [seq0 | seq1], hi256 = [seq2 | seq3].
        __m256i lo256 = _mm256_set_m128i(_mm_unpackhi_epi8(l0, h0), _mm_unpacklo_epi8(l0, h0));
        __m256i hi256 = _mm256_set_m128i(_mm_unpackhi_epi8(l1, h1), _mm_unpacklo_epi8(l1, h1));
        __m512i xvec = _mm512_inserti64x4(_mm512_castsi256_si512(lo256), hi256, 1);
        __m512i qvec = _mm512_loadu_si512((const __m512i*)(q_i8 + bi * 2));
        vacc = _mm512_dpbusd_epi32(vacc, xvec, qvec);
    }
    int32_t dot = _mm512_reduce_add_epi32(vacc) - 8 * q_sum;
    // q_sum spans ALL dims, so the -8 per-dim term is already applied via -8*q_sum.
    // The tail must add only q*code (NOT the full code-8 decode), else tail dims get
    // -8*q[db] subtracted twice.
    for (; bi < stride; ++bi) {
        int db = bi * 2;
        dot += (int32_t)q_i8[db]   * (int)(sq4[bi] & 0xF);
        if (db + 1 < D) dot += (int32_t)q_i8[db + 1] * (int)(sq4[bi] >> 4);
    }
    return dot;
#elif defined(__AVX2__)
    __m256i vacc0 = _mm256_setzero_si256();
    __m256i vacc1 = _mm256_setzero_si256();
    const __m128i mask0F = _mm_set1_epi8(0x0F);
    const __m128i eight  = _mm_set1_epi8(8);
    int bi = 0;
    for (; bi + 16 <= stride; bi += 16) {
        __m128i data = _mm_loadu_si128((const __m128i*)(sq4 + bi));
        // lo nibbles: code[2*bi+0,2,4,...] - 8  (even dims)
        __m128i lo = _mm_sub_epi8(_mm_and_si128(data, mask0F), eight);
        // hi nibbles via srli_epi16(4): code[2*bi+1,3,5,...] - 8  (odd dims)
        __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(data, 4), mask0F), eight);
        // Interleave → sequential dim order [2*bi .. 2*bi+31]
        __m128i seq_lo = _mm_unpacklo_epi8(lo, hi);
        __m128i seq_hi = _mm_unpackhi_epi8(lo, hi);
        const int db = bi * 2;
        __m128i ql = _mm_loadu_si128((const __m128i*)(q_i8 + db));
        __m128i qh = _mm_loadu_si128((const __m128i*)(q_i8 + db + 16));
        vacc0 = _mm256_add_epi32(vacc0, _mm256_madd_epi16(
            _mm256_cvtepi8_epi16(seq_lo), _mm256_cvtepi8_epi16(ql)));
        vacc1 = _mm256_add_epi32(vacc1, _mm256_madd_epi16(
            _mm256_cvtepi8_epi16(seq_hi), _mm256_cvtepi8_epi16(qh)));
    }
    __m256i vacc = _mm256_add_epi32(vacc0, vacc1);
    __m128i lo128 = _mm256_castsi256_si128(vacc);
    __m128i hi128 = _mm256_extracti128_si256(vacc, 1);
    __m128i s = _mm_add_epi32(lo128, hi128);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    int32_t dot = _mm_cvtsi128_si32(s);
    for (; bi < stride; ++bi) {
        int db = bi * 2;
        dot += (int32_t)q_i8[db] * ((int)(sq4[bi] & 0xF) - 8);
        if (db + 1 < D)
            dot += (int32_t)q_i8[db + 1] * ((int)(sq4[bi] >> 4) - 8);
    }
    return dot;
#else
    int32_t dot = 0;
    for (int bi = 0; bi < stride; ++bi) {
        int db = bi * 2;
        dot += (int32_t)q_i8[db] * ((int)(sq4[bi] & 0xF) - 8);
        if (db + 1 < D)
            dot += (int32_t)q_i8[db + 1] * ((int)(sq4[bi] >> 4) - 8);
    }
    return dot;
#endif
}

// Asymmetric L2² between int8-encoded query and a SQ4-quantised DB vector.
// q_i8[D]: output of sq8_encode_sym; max_q: returned scale.
// sq4: nibble-packed codes ((D+1)/2 bytes); sq4_max/sq4_norm: per-vector scale and ||x_dec||².
// Returns ||q||² + ||x_dec||² - 2·dot(q_i8,decode(sq4))·(max_q/127)·(sq4_max/7).
inline float l2_sq_f32_sq4(const int8_t* __restrict__ q_i8, float max_q,
                             const uint8_t* __restrict__ sq4,
                             float sq4_max, float sq4_norm, float q_norm_sq, int D) {
    int32_t dot = dot_q_sq4(q_i8, sq4, D);
    float scale = max_q * sq4_max * (1.f / (127.f * 7.f));
    return q_norm_sq + sq4_norm - 2.f * (float)dot * scale;
}

// Asymmetric dot product: q_i8 (int8) · unsigned nibbles [0,15] (no offset).
// Used with sq4_encode_asym where decode(c) = c * range/15 + min_v.
// AVX2: same as dot_q_sq4 but without the -8 subtraction on nibbles.
inline int32_t dot_q_sq4_asym(const int8_t* __restrict__ q_i8,
                               const uint8_t* __restrict__ sq4, int D) {
    const int stride = (D + 1) / 2;
#if defined(__AVX512VNNI__)
    __m512i vacc = _mm512_setzero_si512();
    const __m128i mask0F_128 = _mm_set1_epi8(0x0F);
    int bi = 0;
    for (; bi + 32 <= stride; bi += 32) {
        __m128i d0 = _mm_loadu_si128((const __m128i*)(sq4 + bi));
        __m128i d1 = _mm_loadu_si128((const __m128i*)(sq4 + bi + 16));
        __m128i l0 = _mm_and_si128(d0, mask0F_128);
        __m128i h0 = _mm_and_si128(_mm_srli_epi16(d0, 4), mask0F_128);
        __m128i l1 = _mm_and_si128(d1, mask0F_128);
        __m128i h1 = _mm_and_si128(_mm_srli_epi16(d1, 4), mask0F_128);
        // seq0=dims0-15, seq1=dims16-31, seq2=dims32-47, seq3=dims48-63.
        // xvec must be sequential [dims0-63] to match qvec (dpbusd multiplies
        // byte-position-aligned lanes): lo256 = [seq0 | seq1], hi256 = [seq2 | seq3].
        __m256i lo256 = _mm256_set_m128i(_mm_unpackhi_epi8(l0, h0), _mm_unpacklo_epi8(l0, h0));
        __m256i hi256 = _mm256_set_m128i(_mm_unpackhi_epi8(l1, h1), _mm_unpacklo_epi8(l1, h1));
        __m512i xvec = _mm512_inserti64x4(_mm512_castsi256_si512(lo256), hi256, 1);
        __m512i qvec = _mm512_loadu_si512((const __m512i*)(q_i8 + bi * 2));
        vacc = _mm512_dpbusd_epi32(vacc, xvec, qvec);
    }
    int32_t dot = _mm512_reduce_add_epi32(vacc);
    for (; bi < stride; ++bi) {
        int db = bi * 2;
        dot += (int32_t)q_i8[db] * (int)(sq4[bi] & 0xF);
        if (db + 1 < D) dot += (int32_t)q_i8[db + 1] * (int)(sq4[bi] >> 4);
    }
    return dot;
#elif defined(__AVX2__)
    __m256i vacc0 = _mm256_setzero_si256();
    __m256i vacc1 = _mm256_setzero_si256();
    const __m128i mask0F = _mm_set1_epi8(0x0F);
    int bi = 0;
    for (; bi + 16 <= stride; bi += 16) {
        __m128i data = _mm_loadu_si128((const __m128i*)(sq4 + bi));
        // unsigned nibbles [0,15] — no subtraction of 8
        __m128i lo = _mm_and_si128(data, mask0F);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(data, 4), mask0F);
        __m128i seq_lo = _mm_unpacklo_epi8(lo, hi);
        __m128i seq_hi = _mm_unpackhi_epi8(lo, hi);
        const int db = bi * 2;
        __m128i ql = _mm_loadu_si128((const __m128i*)(q_i8 + db));
        __m128i qh = _mm_loadu_si128((const __m128i*)(q_i8 + db + 16));
        vacc0 = _mm256_add_epi32(vacc0, _mm256_madd_epi16(
            _mm256_cvtepi8_epi16(seq_lo), _mm256_cvtepi8_epi16(ql)));
        vacc1 = _mm256_add_epi32(vacc1, _mm256_madd_epi16(
            _mm256_cvtepi8_epi16(seq_hi), _mm256_cvtepi8_epi16(qh)));
    }
    __m256i vacc = _mm256_add_epi32(vacc0, vacc1);
    __m128i lo128 = _mm256_castsi256_si128(vacc);
    __m128i hi128 = _mm256_extracti128_si256(vacc, 1);
    __m128i s = _mm_add_epi32(lo128, hi128);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    int32_t dot = _mm_cvtsi128_si32(s);
    for (; bi < stride; ++bi) {
        int db = bi * 2;
        dot += (int32_t)q_i8[db] * (int)(sq4[bi] & 0xF);
        if (db + 1 < D)
            dot += (int32_t)q_i8[db + 1] * (int)(sq4[bi] >> 4);
    }
    return dot;
#else
    int32_t dot = 0;
    for (int bi = 0; bi < stride; ++bi) {
        int db = bi * 2;
        dot += (int32_t)q_i8[db] * (int)(sq4[bi] & 0xF);
        if (db + 1 < D)
            dot += (int32_t)q_i8[db + 1] * (int)(sq4[bi] >> 4);
    }
    return dot;
#endif
}

// Asymmetric SQ4 L2²: uses min_v offset.
// decode_asym(c) = c * range/15 + min_v,  c ∈ [0,15] (unsigned nibbles).
// dot(q_float, x_dec) = (max_q/127) * [range/15 * dot_unsigned + min_v * q_sum]
// where q_sum = Σ q_i8[d] (precomputed).
// Returns ||q||² + ||x_dec||² - 2 * (range/15 * dot_u + min_v * q_sum) * (max_q/127).
inline float l2_sq_f32_sq4_asym(const int8_t* __restrict__ q_i8, float max_q,
                                  const uint8_t* __restrict__ sq4,
                                  float sq4_min, float sq4_range,
                                  float sq4_norm, float q_norm_sq,
                                  int32_t q_sum, int D) {
    int32_t dot_u = dot_q_sq4_asym(q_i8, sq4, D);
    float scale = max_q / 127.f;
    float x_contribution = (sq4_range / 15.f) * (float)dot_u + sq4_min * (float)q_sum;
    return q_norm_sq + sq4_norm - 2.f * x_contribution * scale;
}

// ============================================================
// SQ2: 2-bit symmetric quantization (4 levels, 4 codes per byte).
// Stride = (D+3)/4 bytes (2× smaller than SQ4).
// Levels: decode(k) = (2k-3) * mx/3 ∈ {-mx, -mx/3, +mx/3, +mx}.
// ============================================================

// Encode float vector → 2-bit packed (4 codes/byte, LSB-first).
// 4-level symmetric quantization: decode(k)=2k-3 ∈ {-3,-1,+1,+3}.
// Note: zero has no exact representation — v=0 maps to code=2 (+mx/3 bias).
// Acceptable for beam search on SRHT-rotated data; avoid for sparse vectors.
inline float sq2_encode_sym(const float* __restrict__ v, uint8_t* __restrict__ out, int D) {
    float mx = 0.f;
#if defined(__AVX512F__)
    { __m512 vmax = _mm512_setzero_ps(); int i = 0;
      for (; i + 16 <= D; i += 16)
          vmax = _mm512_max_ps(vmax, _mm512_abs_ps(_mm512_loadu_ps(v + i)));
      mx = _mm512_reduce_max_ps(vmax);
      for (; i < D; ++i) { float a = std::fabs(v[i]); if (a > mx) mx = a; } }
#elif defined(__AVX2__)
    { __m256 sign_mask = _mm256_set1_ps(-0.f);
      __m256 vmax = _mm256_setzero_ps(); int i = 0;
      for (; i + 8 <= D; i += 8)
          vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(v + i)));
      __m128 lo = _mm256_castps256_ps128(vmax), hi = _mm256_extractf128_ps(vmax, 1);
      __m128 m = _mm_max_ps(lo, hi); m = _mm_max_ps(m, _mm_movehl_ps(m, m));
      m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1)); mx = _mm_cvtss_f32(m);
      for (; i < D; ++i) { float a = std::fabs(v[i]); if (a > mx) mx = a; } }
#else
    for (int i = 0; i < D; ++i) { float a = std::fabs(v[i]); if (a > mx) mx = a; }
#endif
    const float inv = (mx > 0.f) ? (1.5f / mx) : 0.f;
    const int stride = (D + 3) / 4;
    for (int i = 0; i < stride; ++i) {
        uint8_t packed = 0;
        for (int k = 0; k < 4; ++k) {
            int d = 4 * i + k;
            int c = 1;  // padding default (excluded from dot/norm via D guard)
            if (d < D) {
                float t = v[d] * inv + 1.5f;
                c = (int)(t + 0.5f);
                c = c < 0 ? 0 : c > 3 ? 3 : c;
            }
            packed |= (uint8_t)(c << (2 * k));
        }
        out[i] = packed;
    }
    return mx;
}

// Asymmetric 2-bit quantization: [0,3] unsigned, per-node min-max.
// Returns {min, range, sum_sq_quantized}.
inline std::tuple<float,float,float> sq2_encode_asym(
    const float* __restrict__ v, uint8_t* __restrict__ out, int D)
{
    float mn = v[0], mx = v[0];
#if defined(__AVX512F__)
    { __m512 vmin = _mm512_set1_ps(v[0]), vmax = _mm512_set1_ps(v[0]); int i = 1;
      for (; i + 16 <= D; i += 16) {
          __m512 vv = _mm512_loadu_ps(v + i);
          vmin = _mm512_min_ps(vmin, vv); vmax = _mm512_max_ps(vmax, vv);
      }
      mn = _mm512_reduce_min_ps(vmin); mx = _mm512_reduce_max_ps(vmax);
      for (; i < D; ++i) { if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; } }
#elif defined(__AVX2__)
    { __m256 vmin = _mm256_set1_ps(v[0]), vmax = _mm256_set1_ps(v[0]); int i = 1;
      for (; i + 8 <= D; i += 8) {
          __m256 vv = _mm256_loadu_ps(v + i);
          vmin = _mm256_min_ps(vmin, vv); vmax = _mm256_max_ps(vmax, vv);
      }
      __m128 lo, hi, s;
      lo=_mm256_castps256_ps128(vmin); hi=_mm256_extractf128_ps(vmin,1);
      s=_mm_min_ps(lo,hi); s=_mm_min_ps(s,_mm_movehl_ps(s,s));
      s=_mm_min_ss(s,_mm_shuffle_ps(s,s,1)); mn=_mm_cvtss_f32(s);
      lo=_mm256_castps256_ps128(vmax); hi=_mm256_extractf128_ps(vmax,1);
      s=_mm_max_ps(lo,hi); s=_mm_max_ps(s,_mm_movehl_ps(s,s));
      s=_mm_max_ss(s,_mm_shuffle_ps(s,s,1)); mx=_mm_cvtss_f32(s);
      for (; i < D; ++i) { if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; } }
#else
    for (int i = 1; i < D; ++i) { if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; }
#endif
    const float rng = mx - mn;
    const float inv = (rng > 0.f) ? (3.f / rng) : 0.f;
    const int stride = (D + 3) / 4;
    float sum_sq = 0.f;
    for (int i = 0; i < stride; ++i) {
        uint8_t packed = 0;
        for (int k = 0; k < 4; ++k) {
            int d = 4*i + k;
            int c = 1;
            if (d < D) {
                float t = (v[d] - mn) * inv;
                c = (int)(t + 0.5f);
                c = c < 0 ? 0 : c > 3 ? 3 : c;
                float xq = mn + c * (rng / 3.f);
                sum_sq += xq * xq;
            }
            packed |= (uint8_t)(c << (2*k));
        }
        out[i] = packed;
    }
    return {mn, rng, sum_sq};
}

// Asymmetric dot: q_i8 (int8) · raw code k ∈ {0,1,2,3} (unsigned).
// Used for asymmetric distance: actual decode = min + k * (range/3), but min/range
// are handled in the caller; this kernel returns Σ q_i8[d] * code[d].
inline int32_t dot_q_sq2_asym(const int8_t* __restrict__ q_i8,
                               const uint8_t* __restrict__ sq2, int D) {
#if defined(__AVX512VNNI__)
    const int stride = (D + 3) / 4;
    const int simd_blocks = stride / 16;
    __m512i vacc = _mm512_setzero_si512();
    const __m128i m2 = _mm_set1_epi8(0x03);
    for (int blk = 0; blk < simd_blocks; ++blk) {
        __m128i c = _mm_loadu_si128((const __m128i*)(sq2 + blk * 16));
        __m128i c0 = _mm_and_si128(c, m2);
        __m128i c1 = _mm_and_si128(_mm_srli_epi16(c, 2), m2);
        __m128i c2 = _mm_and_si128(_mm_srli_epi16(c, 4), m2);
        __m128i c3 = _mm_and_si128(_mm_srli_epi16(c, 6), m2);
        __m128i ab_lo = _mm_unpacklo_epi8(c0, c1), cd_lo = _mm_unpacklo_epi8(c2, c3);
        __m128i ab_hi = _mm_unpackhi_epi8(c0, c1), cd_hi = _mm_unpackhi_epi8(c2, c3);
        // seq0=dims0-15, seq1=dims16-31, seq2=dims32-47, seq3=dims48-63.
        // xvec must be sequential [dims0-63] to match qvec (loaded in dim order):
        // vpdpbusd multiplies byte-position-aligned lanes of xvec and qvec, so the
        // 128-bit lanes must be [seq0|seq1|seq2|seq3], NOT [seq0|seq2|seq1|seq3].
        // lo256 = [seq0 | seq1] (dims 0-31), hi256 = [seq2 | seq3] (dims 32-63).
        __m256i lo256 = _mm256_set_m128i(_mm_unpackhi_epi16(ab_lo, cd_lo),
                                          _mm_unpacklo_epi16(ab_lo, cd_lo));
        __m256i hi256 = _mm256_set_m128i(_mm_unpackhi_epi16(ab_hi, cd_hi),
                                          _mm_unpacklo_epi16(ab_hi, cd_hi));
        __m512i xvec = _mm512_inserti64x4(_mm512_castsi256_si512(lo256), hi256, 1);
        __m512i qvec = _mm512_loadu_si512((const __m512i*)(q_i8 + blk * 64));
        vacc = _mm512_dpbusd_epi32(vacc, xvec, qvec);
    }
    int32_t dot = _mm512_reduce_add_epi32(vacc);
    const int tail_start = simd_blocks * 16;
    for (int bi = tail_start; bi < stride; ++bi) {
        const uint8_t b = sq2[bi];
        const int d = bi * 4;
        dot += (int32_t)q_i8[d]   * (int)(b & 3);
        if (d + 1 < D) dot += (int32_t)q_i8[d+1] * (int)((b>>2) & 3);
        if (d + 2 < D) dot += (int32_t)q_i8[d+2] * (int)((b>>4) & 3);
        if (d + 3 < D) dot += (int32_t)q_i8[d+3] * (int)((b>>6) & 3);
    }
    return dot;
#elif defined(__AVX2__)
    // AVX2 path: LUT → {0,1,2,3} (unsigned codes, all non-negative after cvtepi8_epi16)
    const __m128i lut2 = _mm_set_epi8(0,0,0,0,0,0,0,0,0,0,0,0, 3,2,1,0);
    const __m128i mask2 = _mm_set1_epi8(0x03);
    __m256i vacc0 = _mm256_setzero_si256();
    __m256i vacc1 = _mm256_setzero_si256();
    const int stride = (D + 3) / 4;
    const int simd_blocks = stride / 16;
    for (int blk = 0; blk < simd_blocks; ++blk) {
        const int base_dim = blk * 64;
        __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sq2 + blk * 16));
        __m128i c0 = _mm_shuffle_epi8(lut2, _mm_and_si128(codes, mask2));
        __m128i c1 = _mm_shuffle_epi8(lut2, _mm_and_si128(_mm_srli_epi16(codes, 2), mask2));
        __m128i c2 = _mm_shuffle_epi8(lut2, _mm_and_si128(_mm_srli_epi16(codes, 4), mask2));
        __m128i c3 = _mm_shuffle_epi8(lut2, _mm_and_si128(_mm_srli_epi16(codes, 6), mask2));
        __m128i AB_lo = _mm_unpacklo_epi8(c0, c1);
        __m128i CD_lo = _mm_unpacklo_epi8(c2, c3);
        __m128i AB_hi = _mm_unpackhi_epi8(c0, c1);
        __m128i CD_hi = _mm_unpackhi_epi8(c2, c3);
        __m128i seq0 = _mm_unpacklo_epi16(AB_lo, CD_lo);
        __m128i seq1 = _mm_unpackhi_epi16(AB_lo, CD_lo);
        __m128i seq2 = _mm_unpacklo_epi16(AB_hi, CD_hi);
        __m128i seq3 = _mm_unpackhi_epi16(AB_hi, CD_hi);
        __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_i8 + base_dim +  0));
        __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_i8 + base_dim + 16));
        __m128i q2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_i8 + base_dim + 32));
        __m128i q3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_i8 + base_dim + 48));
        // codes [0,3] are non-negative after cvtepi8_epi16 — no sign issue
        vacc0 = _mm256_add_epi32(vacc0,
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(seq0), _mm256_cvtepi8_epi16(q0)));
        vacc1 = _mm256_add_epi32(vacc1,
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(seq1), _mm256_cvtepi8_epi16(q1)));
        vacc0 = _mm256_add_epi32(vacc0,
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(seq2), _mm256_cvtepi8_epi16(q2)));
        vacc1 = _mm256_add_epi32(vacc1,
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(seq3), _mm256_cvtepi8_epi16(q3)));
    }
    __m256i vacc = _mm256_add_epi32(vacc0, vacc1);
    __m128i lo128 = _mm256_castsi256_si128(vacc);
    __m128i hi128 = _mm256_extracti128_si256(vacc, 1);
    __m128i s = _mm_add_epi32(lo128, hi128);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    int32_t dot = _mm_cvtsi128_si32(s);
    const int tail_start = simd_blocks * 16;
    for (int bi = tail_start; bi < stride; ++bi) {
        const uint8_t b = sq2[bi];
        const int d = bi * 4;
        dot += (int32_t)q_i8[d]   * (int)(b & 3);
        if (d + 1 < D) dot += (int32_t)q_i8[d+1] * (int)((b>>2) & 3);
        if (d + 2 < D) dot += (int32_t)q_i8[d+2] * (int)((b>>4) & 3);
        if (d + 3 < D) dot += (int32_t)q_i8[d+3] * (int)((b>>6) & 3);
    }
    return dot;
#else
    const int stride = (D + 3) / 4;
    int32_t dot = 0;
    for (int bi = 0; bi < stride; ++bi) {
        const uint8_t b = sq2[bi];
        const int d = bi * 4;
        dot += (int32_t)q_i8[d]   * (int)(b & 3);
        if (d + 1 < D) dot += (int32_t)q_i8[d+1] * (int)((b>>2) & 3);
        if (d + 2 < D) dot += (int32_t)q_i8[d+2] * (int)((b>>4) & 3);
        if (d + 3 < D) dot += (int32_t)q_i8[d+3] * (int)((b>>6) & 3);
    }
    return dot;
#endif
}

// Symmetric dot: q_i8 (int8) · decode(sq2 codes).
// decode(k) = (2k-3): values in {-3,-1,+1,+3}.
inline int32_t dot_q_sq2(const int8_t* __restrict__ q_i8,
                          const uint8_t* __restrict__ sq2, int D) {
#if defined(__AVX512VNNI__)
    int32_t q_sum = 0;
    for (int d = 0; d < D; ++d) q_sum += (int32_t)q_i8[d];
    const int stride_l = (D + 3) / 4;
    const int simd_blocks_l = stride_l / 16;
    __m512i vacc = _mm512_setzero_si512();
    const __m128i m2 = _mm_set1_epi8(0x03);
    for (int blk = 0; blk < simd_blocks_l; ++blk) {
        __m128i c = _mm_loadu_si128((const __m128i*)(sq2 + blk * 16));
        __m128i c0 = _mm_and_si128(c, m2);
        __m128i c1 = _mm_and_si128(_mm_srli_epi16(c, 2), m2);
        __m128i c2 = _mm_and_si128(_mm_srli_epi16(c, 4), m2);
        __m128i c3 = _mm_and_si128(_mm_srli_epi16(c, 6), m2);
        __m128i ab_lo = _mm_unpacklo_epi8(c0, c1), cd_lo = _mm_unpacklo_epi8(c2, c3);
        __m128i ab_hi = _mm_unpackhi_epi8(c0, c1), cd_hi = _mm_unpackhi_epi8(c2, c3);
        // seq0=dims0-15, seq1=dims16-31, seq2=dims32-47, seq3=dims48-63.
        // xvec must be sequential [dims0-63] to match qvec (loaded in dim order):
        // vpdpbusd multiplies byte-position-aligned lanes of xvec and qvec, so the
        // 128-bit lanes must be [seq0|seq1|seq2|seq3], NOT [seq0|seq2|seq1|seq3].
        // lo256 = [seq0 | seq1] (dims 0-31), hi256 = [seq2 | seq3] (dims 32-63).
        __m256i lo256 = _mm256_set_m128i(_mm_unpackhi_epi16(ab_lo, cd_lo),
                                          _mm_unpacklo_epi16(ab_lo, cd_lo));
        __m256i hi256 = _mm256_set_m128i(_mm_unpackhi_epi16(ab_hi, cd_hi),
                                          _mm_unpacklo_epi16(ab_hi, cd_hi));
        __m512i xvec = _mm512_inserti64x4(_mm512_castsi256_si512(lo256), hi256, 1);
        __m512i qvec = _mm512_loadu_si512((const __m512i*)(q_i8 + blk * 64));
        vacc = _mm512_dpbusd_epi32(vacc, xvec, qvec);
    }
    int32_t dot = 2 * _mm512_reduce_add_epi32(vacc) - 3 * q_sum;
    const int tail_start_l = simd_blocks_l * 16;
    // q_sum spans ALL dims, so the -3 per-dim term is already applied via -3*q_sum.
    // The tail must contribute only the 2*q*code part (NOT the full 2*code-3 decode),
    // otherwise tail dims get -3*q[d] subtracted twice.
    for (int bi = tail_start_l; bi < stride_l; ++bi) {
        const uint8_t b = sq2[bi];
        const int d = bi * 4;
        dot += (int32_t)q_i8[d]   * (int)(2 * (b & 3));
        if (d + 1 < D) dot += (int32_t)q_i8[d+1] * (int)(2 * ((b>>2) & 3));
        if (d + 2 < D) dot += (int32_t)q_i8[d+2] * (int)(2 * ((b>>4) & 3));
        if (d + 3 < D) dot += (int32_t)q_i8[d+3] * (int)(2 * ((b>>6) & 3));
    }
    return dot;
#elif defined(__AVX2__)
    // AVX2 path: process 16 sq2 bytes (= 64 dims) per iteration.
    // decode LUT: index k → 2k-3: {0→-3, 1→-1, 2→+1, 3→+3}
    // _mm_set_epi8(b15,b14,...,b1,b0) — only indices 0-3 are used by vpshufb
    const __m128i lut2 = _mm_set_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        (char)3, (char)1, (char)-1, (char)-3
    );
    const __m128i mask2 = _mm_set1_epi8(0x03);
    // Two independent accumulator chains to hide the 3-cycle madd_epi16 + add_epi32
    // latency (same pattern as dot_q_sq4).  seq0/seq2 → vacc0, seq1/seq3 → vacc1.
    // D=960: simd_blocks=15, 15×4 = 60 adds → critical path 30×8 = 240 cycles (vs 480).
    __m256i vacc0 = _mm256_setzero_si256();
    __m256i vacc1 = _mm256_setzero_si256();

    const int stride = (D + 3) / 4;
    const int simd_blocks = stride / 16;  // each block = 16 sq2 bytes = 64 dims

    for (int blk = 0; blk < simd_blocks; ++blk) {
        const int base_dim = blk * 64;
        // Load 16 packed sq2 bytes
        __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sq2 + blk * 16));

        // Extract 2-bit groups (each sq2 byte holds 4 dims, interleaved across 16 bytes)
        // c0[i] = code for dim (blk*64 + 4*i + 0)
        // c1[i] = code for dim (blk*64 + 4*i + 1)
        // c2[i] = code for dim (blk*64 + 4*i + 2)
        // c3[i] = code for dim (blk*64 + 4*i + 3)
        __m128i c0 = _mm_and_si128(codes, mask2);
        __m128i c1 = _mm_and_si128(_mm_srli_epi16(codes, 2), mask2);
        __m128i c2 = _mm_and_si128(_mm_srli_epi16(codes, 4), mask2);
        __m128i c3 = _mm_and_si128(_mm_srli_epi16(codes, 6), mask2);  // mask needed: adjacent byte bleeds across 16-bit lane

        // Decode via vpshufb: map index → {-3,-1,+1,+3}
        __m128i d0 = _mm_shuffle_epi8(lut2, c0);
        __m128i d1 = _mm_shuffle_epi8(lut2, c1);
        __m128i d2 = _mm_shuffle_epi8(lut2, c2);
        __m128i d3 = _mm_shuffle_epi8(lut2, c3);

        // Interleave d0..d3 to sequential dim order:
        // d0[i] → dim 4i+0, d1[i] → dim 4i+1, d2[i] → dim 4i+2, d3[i] → dim 4i+3
        // After interleave: seq = [d0[0],d1[0],d2[0],d3[0], d0[1],d1[1],d2[1],d3[1], ...]
        __m128i AB_lo = _mm_unpacklo_epi8(d0, d1);   // [d0[0],d1[0], d0[1],d1[1], ..., d0[7],d1[7]]
        __m128i CD_lo = _mm_unpacklo_epi8(d2, d3);
        __m128i AB_hi = _mm_unpackhi_epi8(d0, d1);   // [d0[8],d1[8], ..., d0[15],d1[15]]
        __m128i CD_hi = _mm_unpackhi_epi8(d2, d3);

        __m128i seq0 = _mm_unpacklo_epi16(AB_lo, CD_lo);  // dims 0-15
        __m128i seq1 = _mm_unpackhi_epi16(AB_lo, CD_lo);  // dims 16-31
        __m128i seq2 = _mm_unpacklo_epi16(AB_hi, CD_hi);  // dims 32-47
        __m128i seq3 = _mm_unpackhi_epi16(AB_hi, CD_hi);  // dims 48-63

        // Load 64 query int8 values
        __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_i8 + base_dim +  0));
        __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_i8 + base_dim + 16));
        __m128i q2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_i8 + base_dim + 32));
        __m128i q3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_i8 + base_dim + 48));

        // Widen int8 → int16, then madd int16×int16 → int32 pairs, accumulate.
        // seq0/seq2 → vacc0, seq1/seq3 → vacc1 (two independent chains hide madd latency).
        vacc0 = _mm256_add_epi32(vacc0,
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(seq0), _mm256_cvtepi8_epi16(q0)));
        vacc1 = _mm256_add_epi32(vacc1,
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(seq1), _mm256_cvtepi8_epi16(q1)));
        vacc0 = _mm256_add_epi32(vacc0,
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(seq2), _mm256_cvtepi8_epi16(q2)));
        vacc1 = _mm256_add_epi32(vacc1,
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(seq3), _mm256_cvtepi8_epi16(q3)));
    }

    // Merge dual accumulators then horizontal sum
    __m256i vacc = _mm256_add_epi32(vacc0, vacc1);
    __m128i lo128 = _mm256_castsi256_si128(vacc);
    __m128i hi128 = _mm256_extracti128_si256(vacc, 1);
    __m128i s = _mm_add_epi32(lo128, hi128);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));  // swap 64-bit halves
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));  // swap 32-bit pairs
    int32_t dot = _mm_cvtsi128_si32(s);

    // Scalar tail for remaining stride bytes
    const int tail_start = simd_blocks * 16;
    for (int bi = tail_start; bi < stride; ++bi) {
        const uint8_t b = sq2[bi];
        const int d = bi * 4;
        dot += (int32_t)q_i8[d]   * (int)(2 * (b & 3) - 3);
        if (d + 1 < D) dot += (int32_t)q_i8[d+1] * (int)(2 * ((b>>2) & 3) - 3);
        if (d + 2 < D) dot += (int32_t)q_i8[d+2] * (int)(2 * ((b>>4) & 3) - 3);
        if (d + 3 < D) dot += (int32_t)q_i8[d+3] * (int)(2 * ((b>>6) & 3) - 3);
    }
    return dot;
#else
    const int stride = (D + 3) / 4;
    int32_t dot = 0;
    for (int bi = 0; bi < stride; ++bi) {
        const uint8_t b = sq2[bi];
        const int d = bi * 4;
        // decode(k) = 2k-3: k=0→-3, k=1→-1, k=2→+1, k=3→+3
        dot += (int32_t)q_i8[d]   * (int)(2 * (b & 3) - 3);
        if (d + 1 < D) dot += (int32_t)q_i8[d+1] * (int)(2 * ((b>>2) & 3) - 3);
        if (d + 2 < D) dot += (int32_t)q_i8[d+2] * (int)(2 * ((b>>4) & 3) - 3);
        if (d + 3 < D) dot += (int32_t)q_i8[d+3] * (int)(2 * ((b>>6) & 3) - 3);
    }
    return dot;
#endif
}

// Asymmetric L2² from int8 query to SQ2-quantised DB vector.
// scale = max_q * sq2_max / (127 * 3): 3 is the denominator in decode(k)*mx/3.
inline float l2_sq_f32_sq2(const int8_t* __restrict__ q_i8, float max_q,
                             const uint8_t* __restrict__ sq2,
                             float sq2_max, float sq2_norm, float q_norm_sq, int D) {
    int32_t dot = dot_q_sq2(q_i8, sq2, D);
    float scale = max_q * sq2_max * (1.f / (127.f * 3.f));
    return q_norm_sq + sq2_norm - 2.f * (float)dot * scale;
}

// ============================================================
// Batch dot products: SQ4 (8-way, 16-way) and SQ2 (8-way, 32-way).
//
// AVX2 path: loads the query block once per outer iteration, shares it across
//   all N vectors — eliminates N-1 redundant cvtepi8_epi16 + load per block.
//   Dual accumulator chains (a/b) hide the 3-cycle madd_epi16 latency.
//
// AVX-512VNNI path: _mm512_dpbusd_epi32 (unsigned×signed, 1-cycle throughput).
//   SQ4: dot(q, decode) = dot(q, nibble_u8) − 8·Σq  (nibble ∈ [0,15])
//   SQ2: dot(q, decode) = 2·dot(q, code_u8) − 3·Σq  (code ∈ [0,3])
//   Correction applied after the main loop; scalar tail uses raw values.
//
// SQ4-16x and SQ2-32x: native VNNI (16 acc zmm each); AVX2 falls back to
//   two/four 8-way calls to avoid ymm register spill.
// ============================================================

// Hsum helpers (used across all batch kernels).
#if defined(__AVX512F__) || defined(__AVX512VNNI__)
static inline int32_t _af_hsum_si512(const __m512i v) {
    return _mm512_reduce_add_epi32(v);
}
#endif
static inline int32_t _af_hsum_si256p(const __m256i a, const __m256i b) {
    __m256i v = _mm256_add_epi32(a, b);
    __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

// Unpack 32 sq4 bytes at ptr → __m512i with 64 uint8 nibbles, sequential dims.
// byte[i] encodes dim 2i (lo nibble) and dim 2i+1 (hi nibble);
// unpacklo_epi8(lo, hi) → lo[0],hi[0],lo[1],hi[1],... = sequential dim order.
#if defined(__AVX512F__) || defined(__AVX512VNNI__)
// _mm512_set_m128i is a Clang extension not available in GCC; use inserti64x4 instead.
// _af_set4x128(e3,e2,e1,e0): e0→bits[127:0], e1→bits[255:128], e2→bits[383:256], e3→bits[511:384]
static inline __m512i _af_set4x128(__m128i e3, __m128i e2, __m128i e1, __m128i e0) {
    __m256i lo = _mm256_set_m128i(e1, e0);
    __m256i hi = _mm256_set_m128i(e3, e2);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}
static inline __m512i _af_sq4_nib512(const uint8_t* __restrict__ p) {
    const __m128i m = _mm_set1_epi8(0x0F);
    __m128i d0 = _mm_loadu_si128((const __m128i*)p);
    __m128i d1 = _mm_loadu_si128((const __m128i*)(p + 16));
    __m128i l0 = _mm_and_si128(d0, m), h0 = _mm_and_si128(_mm_srli_epi16(d0, 4), m);
    __m128i l1 = _mm_and_si128(d1, m), h1 = _mm_and_si128(_mm_srli_epi16(d1, 4), m);
    return _af_set4x128(_mm_unpackhi_epi8(l1, h1), _mm_unpacklo_epi8(l1, h1),
                        _mm_unpackhi_epi8(l0, h0), _mm_unpacklo_epi8(l0, h0));
}

// Unpack 16 sq2 bytes at ptr → __m512i with 64 uint8 2-bit codes, sequential dims.
// byte[i] packs dims [4i+0..4i+3] in bits [1:0],[3:2],[5:4],[7:6];
// decode order: c0=dim 4i+0, c1=dim 4i+1, c2=dim 4i+2, c3=dim 4i+3.
static inline __m512i _af_sq2_code512(const uint8_t* __restrict__ p) {
    const __m128i m2 = _mm_set1_epi8(0x03);
    __m128i c = _mm_loadu_si128((const __m128i*)p);
    __m128i c0 = _mm_and_si128(c, m2);
    __m128i c1 = _mm_and_si128(_mm_srli_epi16(c, 2), m2);
    __m128i c2 = _mm_and_si128(_mm_srli_epi16(c, 4), m2);
    __m128i c3 = _mm_and_si128(_mm_srli_epi16(c, 6), m2);
    __m128i ab_lo = _mm_unpacklo_epi8(c0, c1), cd_lo = _mm_unpacklo_epi8(c2, c3);
    __m128i ab_hi = _mm_unpackhi_epi8(c0, c1), cd_hi = _mm_unpackhi_epi8(c2, c3);
    return _af_set4x128(_mm_unpackhi_epi16(ab_hi, cd_hi),
                        _mm_unpacklo_epi16(ab_hi, cd_hi),
                        _mm_unpackhi_epi16(ab_lo, cd_lo),
                        _mm_unpacklo_epi16(ab_lo, cd_lo));
}
#endif

// ── SQ4 8-way ────────────────────────────────────────────────────────────────
// Feeds sq4Dist8x (Index.h) and the SQ4 seeding / beam-loop batch paths.

inline void dot_q_sq4_8x(const int8_t* __restrict__ q_i8,
                           const uint8_t* const* __restrict__ xcs,
                           int D, int32_t dots[8]) {
    const int stride = (D + 1) / 2;
#if defined(__AVX512VNNI__)
    // VNNI: dot(q, nibble) - 8*q_sum.  nibble ∈ [0,15] is unsigned.
    int32_t q_sum = 0;
    for (int d = 0; d < D; ++d) q_sum += (int32_t)q_i8[d];
    __m512i a0=_mm512_setzero_si512(), a1=_mm512_setzero_si512();
    __m512i a2=_mm512_setzero_si512(), a3=_mm512_setzero_si512();
    __m512i a4=_mm512_setzero_si512(), a5=_mm512_setzero_si512();
    __m512i a6=_mm512_setzero_si512(), a7=_mm512_setzero_si512();
    int bi = 0;
    for (; bi + 32 <= stride; bi += 32) {
        __m512i qv = _mm512_loadu_si512((const __m512i*)(q_i8 + bi * 2));
#define _SQ4V8(A,V) A = _mm512_dpbusd_epi32(A, _af_sq4_nib512(xcs[V] + bi), qv)
        _SQ4V8(a0,0); _SQ4V8(a1,1); _SQ4V8(a2,2); _SQ4V8(a3,3);
        _SQ4V8(a4,4); _SQ4V8(a5,5); _SQ4V8(a6,6); _SQ4V8(a7,7);
#undef _SQ4V8
    }
    dots[0]=_af_hsum_si512(a0); dots[1]=_af_hsum_si512(a1);
    dots[2]=_af_hsum_si512(a2); dots[3]=_af_hsum_si512(a3);
    dots[4]=_af_hsum_si512(a4); dots[5]=_af_hsum_si512(a5);
    dots[6]=_af_hsum_si512(a6); dots[7]=_af_hsum_si512(a7);
    // Scalar tail: raw nibble * q (correction via q_sum below)
    for (; bi < stride; ++bi) {
        const int db = bi * 2;
        for (int v = 0; v < 8; ++v) {
            dots[v] += (int)(xcs[v][bi] & 0x0F) * (int32_t)q_i8[db];
            if (db + 1 < D) dots[v] += (int)(xcs[v][bi] >> 4) * (int32_t)q_i8[db + 1];
        }
    }
    const int32_t corr = 8 * q_sum;
    for (int v = 0; v < 8; ++v) dots[v] -= corr;

#elif defined(__AVX2__)
    // AVX2: load query block once per 32-dim iteration, share across 8 vectors.
    // Dual acc per vector (a/b chains) hides 3-cycle madd latency.
    __m256i a0a=_mm256_setzero_si256(), a0b=_mm256_setzero_si256();
    __m256i a1a=_mm256_setzero_si256(), a1b=_mm256_setzero_si256();
    __m256i a2a=_mm256_setzero_si256(), a2b=_mm256_setzero_si256();
    __m256i a3a=_mm256_setzero_si256(), a3b=_mm256_setzero_si256();
    __m256i a4a=_mm256_setzero_si256(), a4b=_mm256_setzero_si256();
    __m256i a5a=_mm256_setzero_si256(), a5b=_mm256_setzero_si256();
    __m256i a6a=_mm256_setzero_si256(), a6b=_mm256_setzero_si256();
    __m256i a7a=_mm256_setzero_si256(), a7b=_mm256_setzero_si256();
    const __m128i mF = _mm_set1_epi8(0x0F);
    const __m128i m8 = _mm_set1_epi8(8);
    int bi = 0;
    for (; bi + 16 <= stride; bi += 16) {
        // Query: loaded once, widened to int16, reused for all 8 vectors.
        __m256i xa = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(q_i8 + bi*2)));
        __m256i xb = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(q_i8 + bi*2 + 16)));
#define _SQ4A8(Aa,Ab,XC) do { \
        __m128i _d = _mm_loadu_si128((const __m128i*)((XC) + bi)); \
        __m128i _l = _mm_sub_epi8(_mm_and_si128(_d, mF), m8); \
        __m128i _h = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(_d,4), mF), m8); \
        Aa = _mm256_add_epi32(Aa, _mm256_madd_epi16( \
            _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(_l, _h)), xa)); \
        Ab = _mm256_add_epi32(Ab, _mm256_madd_epi16( \
            _mm256_cvtepi8_epi16(_mm_unpackhi_epi8(_l, _h)), xb)); \
    } while(0)
        _SQ4A8(a0a,a0b,xcs[0]); _SQ4A8(a1a,a1b,xcs[1]);
        _SQ4A8(a2a,a2b,xcs[2]); _SQ4A8(a3a,a3b,xcs[3]);
        _SQ4A8(a4a,a4b,xcs[4]); _SQ4A8(a5a,a5b,xcs[5]);
        _SQ4A8(a6a,a6b,xcs[6]); _SQ4A8(a7a,a7b,xcs[7]);
#undef _SQ4A8
    }
    dots[0]=_af_hsum_si256p(a0a,a0b); dots[1]=_af_hsum_si256p(a1a,a1b);
    dots[2]=_af_hsum_si256p(a2a,a2b); dots[3]=_af_hsum_si256p(a3a,a3b);
    dots[4]=_af_hsum_si256p(a4a,a4b); dots[5]=_af_hsum_si256p(a5a,a5b);
    dots[6]=_af_hsum_si256p(a6a,a6b); dots[7]=_af_hsum_si256p(a7a,a7b);
    for (; bi < stride; ++bi) {
        const int db = bi * 2;
        for (int v = 0; v < 8; ++v) {
            dots[v] += (int32_t)q_i8[db]   * ((int)(xcs[v][bi] & 0x0F) - 8);
            if (db + 1 < D) dots[v] += (int32_t)q_i8[db+1] * ((int)(xcs[v][bi] >> 4) - 8);
        }
    }
#else
    for (int k = 0; k < 8; ++k) dots[k] = dot_q_sq4(q_i8, xcs[k], D);
#endif
}

// ── SQ4 asym 8-way ───────────────────────────────────────────────────────────
// dot(q, unsigned_nibble[0..15]) = dot_q_sq4_8x result + 8*q_sum
// (undoes the -8 signed-nibble correction from the symmetric kernel).
// q_sum = Σ q_i8[d] must be precomputed by the caller.
inline void dot_q_sq4_asym_8x(const int8_t* __restrict__ q_i8, int32_t q_sum,
                                const uint8_t* const* __restrict__ xcs,
                                int D, int32_t dots[8]) {
#if defined(__AVX512VNNI__)
    // VNNI: dpbusd(u8, s8) = Σ nibble_d * q_d directly.
    // nibble ∈ [0,15] unsigned → no signed correction needed; q_sum unused.
    const int stride = (D + 1) / 2;
    __m512i a0=_mm512_setzero_si512(), a1=_mm512_setzero_si512();
    __m512i a2=_mm512_setzero_si512(), a3=_mm512_setzero_si512();
    __m512i a4=_mm512_setzero_si512(), a5=_mm512_setzero_si512();
    __m512i a6=_mm512_setzero_si512(), a7=_mm512_setzero_si512();
    int bi = 0;
    for (; bi + 32 <= stride; bi += 32) {
        __m512i qv = _mm512_loadu_si512((const __m512i*)(q_i8 + bi * 2));
#define _SQ4A8V(A,V) A = _mm512_dpbusd_epi32(A, _af_sq4_nib512(xcs[V] + bi), qv)
        _SQ4A8V(a0,0); _SQ4A8V(a1,1); _SQ4A8V(a2,2); _SQ4A8V(a3,3);
        _SQ4A8V(a4,4); _SQ4A8V(a5,5); _SQ4A8V(a6,6); _SQ4A8V(a7,7);
#undef _SQ4A8V
    }
    dots[0]=_af_hsum_si512(a0); dots[1]=_af_hsum_si512(a1);
    dots[2]=_af_hsum_si512(a2); dots[3]=_af_hsum_si512(a3);
    dots[4]=_af_hsum_si512(a4); dots[5]=_af_hsum_si512(a5);
    dots[6]=_af_hsum_si512(a6); dots[7]=_af_hsum_si512(a7);
    for (; bi < stride; ++bi) {
        const int db = bi * 2;
        for (int v = 0; v < 8; ++v) {
            dots[v] += (unsigned)(xcs[v][bi] & 0x0F) * (int32_t)q_i8[db];
            if (db + 1 < D) dots[v] += (unsigned)(xcs[v][bi] >> 4) * (int32_t)q_i8[db + 1];
        }
    }
    (void)q_sum;
#elif defined(__AVX2__)
    const int stride = (D + 1) / 2;
    // maddubs(u8,s8): unsigned nibble × signed query, no signed shift needed.
    // Single acc per vector vs dual in symmetric kernel → half register pressure.
    __m256i a0=_mm256_setzero_si256(), a1=_mm256_setzero_si256();
    __m256i a2=_mm256_setzero_si256(), a3=_mm256_setzero_si256();
    __m256i a4=_mm256_setzero_si256(), a5=_mm256_setzero_si256();
    __m256i a6=_mm256_setzero_si256(), a7=_mm256_setzero_si256();
    const __m128i mF  = _mm_set1_epi8(0x0F);
    const __m256i one = _mm256_set1_epi16(1);
    int bi = 0;
    for (; bi + 16 <= stride; bi += 16) {
        __m256i qv = _mm256_loadu_si256((const __m256i*)(q_i8 + bi * 2));
#define _SQ4UA8(A, XC) do { \
        __m128i _d = _mm_loadu_si128((const __m128i*)((XC) + bi)); \
        __m128i _l = _mm_and_si128(_d, mF); \
        __m128i _h = _mm_and_si128(_mm_srli_epi16(_d, 4), mF); \
        __m256i _ns = _mm256_set_m128i(_mm_unpackhi_epi8(_l, _h), _mm_unpacklo_epi8(_l, _h)); \
        A = _mm256_add_epi32(A, _mm256_madd_epi16(_mm256_maddubs_epi16(_ns, qv), one)); \
    } while(0)
        _SQ4UA8(a0,xcs[0]); _SQ4UA8(a1,xcs[1]);
        _SQ4UA8(a2,xcs[2]); _SQ4UA8(a3,xcs[3]);
        _SQ4UA8(a4,xcs[4]); _SQ4UA8(a5,xcs[5]);
        _SQ4UA8(a6,xcs[6]); _SQ4UA8(a7,xcs[7]);
#undef _SQ4UA8
    }
    dots[0]=_af_hsum_si256p(a0,_mm256_setzero_si256());
    dots[1]=_af_hsum_si256p(a1,_mm256_setzero_si256());
    dots[2]=_af_hsum_si256p(a2,_mm256_setzero_si256());
    dots[3]=_af_hsum_si256p(a3,_mm256_setzero_si256());
    dots[4]=_af_hsum_si256p(a4,_mm256_setzero_si256());
    dots[5]=_af_hsum_si256p(a5,_mm256_setzero_si256());
    dots[6]=_af_hsum_si256p(a6,_mm256_setzero_si256());
    dots[7]=_af_hsum_si256p(a7,_mm256_setzero_si256());
    for (; bi < stride; ++bi) {
        const int db = bi * 2;
        for (int v = 0; v < 8; ++v) {
            dots[v] += (int32_t)q_i8[db]   * (int32_t)(xcs[v][bi] & 0x0Fu);
            if (db + 1 < D) dots[v] += (int32_t)q_i8[db+1] * (int32_t)(xcs[v][bi] >> 4);
        }
    }
    (void)q_sum;
#else
    dot_q_sq4_8x(q_i8, xcs, D, dots);
    const int32_t corr = 8 * q_sum;
    for (int v = 0; v < 8; ++v) dots[v] += corr;
#endif
}

// ── SQ4 16-way ───────────────────────────────────────────────────────────────
// VNNI: native 16 acc zmm.  AVX2: 2×8-way (avoids ymm register spill).

inline void dot_q_sq4_16x(const int8_t* __restrict__ q_i8,
                            const uint8_t* const* __restrict__ xcs,
                            int D, int32_t dots[16]) {
#if defined(__AVX512VNNI__)
    const int stride = (D + 1) / 2;
    int32_t q_sum = 0;
    for (int d = 0; d < D; ++d) q_sum += (int32_t)q_i8[d];
    __m512i a0 =_mm512_setzero_si512(), a1 =_mm512_setzero_si512();
    __m512i a2 =_mm512_setzero_si512(), a3 =_mm512_setzero_si512();
    __m512i a4 =_mm512_setzero_si512(), a5 =_mm512_setzero_si512();
    __m512i a6 =_mm512_setzero_si512(), a7 =_mm512_setzero_si512();
    __m512i a8 =_mm512_setzero_si512(), a9 =_mm512_setzero_si512();
    __m512i a10=_mm512_setzero_si512(), a11=_mm512_setzero_si512();
    __m512i a12=_mm512_setzero_si512(), a13=_mm512_setzero_si512();
    __m512i a14=_mm512_setzero_si512(), a15=_mm512_setzero_si512();
    int bi = 0;
    for (; bi + 32 <= stride; bi += 32) {
        __m512i qv = _mm512_loadu_si512((const __m512i*)(q_i8 + bi * 2));
#define _SQ4V16(A,V) A = _mm512_dpbusd_epi32(A, _af_sq4_nib512(xcs[V] + bi), qv)
        _SQ4V16(a0, 0); _SQ4V16(a1, 1); _SQ4V16(a2, 2); _SQ4V16(a3, 3);
        _SQ4V16(a4, 4); _SQ4V16(a5, 5); _SQ4V16(a6, 6); _SQ4V16(a7, 7);
        _SQ4V16(a8, 8); _SQ4V16(a9, 9); _SQ4V16(a10,10); _SQ4V16(a11,11);
        _SQ4V16(a12,12); _SQ4V16(a13,13); _SQ4V16(a14,14); _SQ4V16(a15,15);
#undef _SQ4V16
    }
    dots[0] =_af_hsum_si512(a0);  dots[1] =_af_hsum_si512(a1);
    dots[2] =_af_hsum_si512(a2);  dots[3] =_af_hsum_si512(a3);
    dots[4] =_af_hsum_si512(a4);  dots[5] =_af_hsum_si512(a5);
    dots[6] =_af_hsum_si512(a6);  dots[7] =_af_hsum_si512(a7);
    dots[8] =_af_hsum_si512(a8);  dots[9] =_af_hsum_si512(a9);
    dots[10]=_af_hsum_si512(a10); dots[11]=_af_hsum_si512(a11);
    dots[12]=_af_hsum_si512(a12); dots[13]=_af_hsum_si512(a13);
    dots[14]=_af_hsum_si512(a14); dots[15]=_af_hsum_si512(a15);
    for (; bi < stride; ++bi) {
        const int db = bi * 2;
        for (int v = 0; v < 16; ++v) {
            dots[v] += (int)(xcs[v][bi] & 0x0F) * (int32_t)q_i8[db];
            if (db + 1 < D) dots[v] += (int)(xcs[v][bi] >> 4) * (int32_t)q_i8[db + 1];
        }
    }
    const int32_t corr = 8 * q_sum;
    for (int v = 0; v < 16; ++v) dots[v] -= corr;
#else
    dot_q_sq4_8x(q_i8, xcs,     D, dots);
    dot_q_sq4_8x(q_i8, xcs + 8, D, dots + 8);
#endif
}

// ── SQ4 asym 16-way ──────────────────────────────────────────────────────────
// AVX512: dpbusd gives Σ nibble_d*q_d directly (nibble unsigned [0,15]).
// Symmetric dot_q_sq4_16x subtracts 8*q_sum; asym wrapper adds it back.
// Fusing both into one direct loop eliminates: D-iter q_sum + 16-iter×2 corrections.
inline void dot_q_sq4_asym_16x(const int8_t* __restrict__ q_i8, int32_t q_sum,
                                 const uint8_t* const* __restrict__ xcs,
                                 int D, int32_t dots[16]) {
#if defined(__AVX512VNNI__)
    const int stride = (D + 1) / 2;
    __m512i a0 =_mm512_setzero_si512(), a1 =_mm512_setzero_si512();
    __m512i a2 =_mm512_setzero_si512(), a3 =_mm512_setzero_si512();
    __m512i a4 =_mm512_setzero_si512(), a5 =_mm512_setzero_si512();
    __m512i a6 =_mm512_setzero_si512(), a7 =_mm512_setzero_si512();
    __m512i a8 =_mm512_setzero_si512(), a9 =_mm512_setzero_si512();
    __m512i a10=_mm512_setzero_si512(), a11=_mm512_setzero_si512();
    __m512i a12=_mm512_setzero_si512(), a13=_mm512_setzero_si512();
    __m512i a14=_mm512_setzero_si512(), a15=_mm512_setzero_si512();
    int bi = 0;
    for (; bi + 32 <= stride; bi += 32) {
        __m512i qv = _mm512_loadu_si512((const __m512i*)(q_i8 + bi * 2));
#define _SQ4A16(A,V) A = _mm512_dpbusd_epi32(A, _af_sq4_nib512(xcs[V] + bi), qv)
        _SQ4A16(a0, 0); _SQ4A16(a1, 1); _SQ4A16(a2, 2); _SQ4A16(a3, 3);
        _SQ4A16(a4, 4); _SQ4A16(a5, 5); _SQ4A16(a6, 6); _SQ4A16(a7, 7);
        _SQ4A16(a8, 8); _SQ4A16(a9, 9); _SQ4A16(a10,10); _SQ4A16(a11,11);
        _SQ4A16(a12,12); _SQ4A16(a13,13); _SQ4A16(a14,14); _SQ4A16(a15,15);
#undef _SQ4A16
    }
    dots[0] =_af_hsum_si512(a0);  dots[1] =_af_hsum_si512(a1);
    dots[2] =_af_hsum_si512(a2);  dots[3] =_af_hsum_si512(a3);
    dots[4] =_af_hsum_si512(a4);  dots[5] =_af_hsum_si512(a5);
    dots[6] =_af_hsum_si512(a6);  dots[7] =_af_hsum_si512(a7);
    dots[8] =_af_hsum_si512(a8);  dots[9] =_af_hsum_si512(a9);
    dots[10]=_af_hsum_si512(a10); dots[11]=_af_hsum_si512(a11);
    dots[12]=_af_hsum_si512(a12); dots[13]=_af_hsum_si512(a13);
    dots[14]=_af_hsum_si512(a14); dots[15]=_af_hsum_si512(a15);
    for (; bi < stride; ++bi) {
        const int db = bi * 2;
        for (int v = 0; v < 16; ++v) {
            dots[v] += (unsigned)(xcs[v][bi] & 0x0F) * (int32_t)q_i8[db];
            if (db + 1 < D) dots[v] += (unsigned)(xcs[v][bi] >> 4) * (int32_t)q_i8[db + 1];
        }
    }
#else
    dot_q_sq4_16x(q_i8, xcs, D, dots);
    const int32_t corr = 8 * q_sum;
    for (int v = 0; v < 16; ++v) dots[v] += corr;
#endif
}

// ── SQ4 32-way ───────────────────────────────────────────────────────────────
// VNNI: native 32 acc zmm — all 32 zmm registers used; qv reloaded per iter (~1-2 spills,
//   cache-hit), q_sum computed once. Halves flush count vs 16x.
// AVX2: 4×8-way (ymm file too small for native 32-way).

inline void dot_q_sq4_32x(const int8_t* __restrict__ q_i8,
                            const uint8_t* const* __restrict__ xcs,
                            int D, int32_t dots[32]) {
#if defined(__AVX512VNNI__)
    const int stride = (D + 1) / 2;
    int32_t q_sum = 0;
    for (int d = 0; d < D; ++d) q_sum += (int32_t)q_i8[d];
    __m512i a0 =_mm512_setzero_si512(), a1 =_mm512_setzero_si512();
    __m512i a2 =_mm512_setzero_si512(), a3 =_mm512_setzero_si512();
    __m512i a4 =_mm512_setzero_si512(), a5 =_mm512_setzero_si512();
    __m512i a6 =_mm512_setzero_si512(), a7 =_mm512_setzero_si512();
    __m512i a8 =_mm512_setzero_si512(), a9 =_mm512_setzero_si512();
    __m512i a10=_mm512_setzero_si512(), a11=_mm512_setzero_si512();
    __m512i a12=_mm512_setzero_si512(), a13=_mm512_setzero_si512();
    __m512i a14=_mm512_setzero_si512(), a15=_mm512_setzero_si512();
    __m512i a16=_mm512_setzero_si512(), a17=_mm512_setzero_si512();
    __m512i a18=_mm512_setzero_si512(), a19=_mm512_setzero_si512();
    __m512i a20=_mm512_setzero_si512(), a21=_mm512_setzero_si512();
    __m512i a22=_mm512_setzero_si512(), a23=_mm512_setzero_si512();
    __m512i a24=_mm512_setzero_si512(), a25=_mm512_setzero_si512();
    __m512i a26=_mm512_setzero_si512(), a27=_mm512_setzero_si512();
    __m512i a28=_mm512_setzero_si512(), a29=_mm512_setzero_si512();
    __m512i a30=_mm512_setzero_si512(), a31=_mm512_setzero_si512();
    int bi = 0;
    for (; bi + 32 <= stride; bi += 32) {
        __m512i qv = _mm512_loadu_si512((const __m512i*)(q_i8 + bi * 2));
#define _SQ4V32(A,V) A = _mm512_dpbusd_epi32(A, _af_sq4_nib512(xcs[V] + bi), qv)
        _SQ4V32(a0, 0); _SQ4V32(a1, 1); _SQ4V32(a2, 2); _SQ4V32(a3, 3);
        _SQ4V32(a4, 4); _SQ4V32(a5, 5); _SQ4V32(a6, 6); _SQ4V32(a7, 7);
        _SQ4V32(a8, 8); _SQ4V32(a9, 9); _SQ4V32(a10,10); _SQ4V32(a11,11);
        _SQ4V32(a12,12); _SQ4V32(a13,13); _SQ4V32(a14,14); _SQ4V32(a15,15);
        _SQ4V32(a16,16); _SQ4V32(a17,17); _SQ4V32(a18,18); _SQ4V32(a19,19);
        _SQ4V32(a20,20); _SQ4V32(a21,21); _SQ4V32(a22,22); _SQ4V32(a23,23);
        _SQ4V32(a24,24); _SQ4V32(a25,25); _SQ4V32(a26,26); _SQ4V32(a27,27);
        _SQ4V32(a28,28); _SQ4V32(a29,29); _SQ4V32(a30,30); _SQ4V32(a31,31);
#undef _SQ4V32
    }
    dots[0] =_af_hsum_si512(a0);  dots[1] =_af_hsum_si512(a1);
    dots[2] =_af_hsum_si512(a2);  dots[3] =_af_hsum_si512(a3);
    dots[4] =_af_hsum_si512(a4);  dots[5] =_af_hsum_si512(a5);
    dots[6] =_af_hsum_si512(a6);  dots[7] =_af_hsum_si512(a7);
    dots[8] =_af_hsum_si512(a8);  dots[9] =_af_hsum_si512(a9);
    dots[10]=_af_hsum_si512(a10); dots[11]=_af_hsum_si512(a11);
    dots[12]=_af_hsum_si512(a12); dots[13]=_af_hsum_si512(a13);
    dots[14]=_af_hsum_si512(a14); dots[15]=_af_hsum_si512(a15);
    dots[16]=_af_hsum_si512(a16); dots[17]=_af_hsum_si512(a17);
    dots[18]=_af_hsum_si512(a18); dots[19]=_af_hsum_si512(a19);
    dots[20]=_af_hsum_si512(a20); dots[21]=_af_hsum_si512(a21);
    dots[22]=_af_hsum_si512(a22); dots[23]=_af_hsum_si512(a23);
    dots[24]=_af_hsum_si512(a24); dots[25]=_af_hsum_si512(a25);
    dots[26]=_af_hsum_si512(a26); dots[27]=_af_hsum_si512(a27);
    dots[28]=_af_hsum_si512(a28); dots[29]=_af_hsum_si512(a29);
    dots[30]=_af_hsum_si512(a30); dots[31]=_af_hsum_si512(a31);
    for (; bi < stride; ++bi) {
        const int db = bi * 2;
        for (int v = 0; v < 32; ++v) {
            dots[v] += (int)(xcs[v][bi] & 0x0F) * (int32_t)q_i8[db];
            if (db + 1 < D) dots[v] += (int)(xcs[v][bi] >> 4) * (int32_t)q_i8[db + 1];
        }
    }
    const int32_t corr = 8 * q_sum;
    for (int v = 0; v < 32; ++v) dots[v] -= corr;
#else
    dot_q_sq4_8x(q_i8, xcs,      D, dots);
    dot_q_sq4_8x(q_i8, xcs + 8,  D, dots + 8);
    dot_q_sq4_8x(q_i8, xcs + 16, D, dots + 16);
    dot_q_sq4_8x(q_i8, xcs + 24, D, dots + 24);
#endif
}

// ── SQ4 asym 32-way ──────────────────────────────────────────────────────────
// AVX512: dpbusd gives Σ nibble_d*q_d directly (nibble unsigned [0,15]).
// Eliminates: D-iter q_sum loop + 32-iter symmetric correction + 32-iter asym correction.
inline void dot_q_sq4_asym_32x(const int8_t* __restrict__ q_i8, int32_t q_sum,
                                 const uint8_t* const* __restrict__ xcs,
                                 int D, int32_t dots[32]) {
#if defined(__AVX512VNNI__)
    const int stride = (D + 1) / 2;
    __m512i a0 =_mm512_setzero_si512(), a1 =_mm512_setzero_si512();
    __m512i a2 =_mm512_setzero_si512(), a3 =_mm512_setzero_si512();
    __m512i a4 =_mm512_setzero_si512(), a5 =_mm512_setzero_si512();
    __m512i a6 =_mm512_setzero_si512(), a7 =_mm512_setzero_si512();
    __m512i a8 =_mm512_setzero_si512(), a9 =_mm512_setzero_si512();
    __m512i a10=_mm512_setzero_si512(), a11=_mm512_setzero_si512();
    __m512i a12=_mm512_setzero_si512(), a13=_mm512_setzero_si512();
    __m512i a14=_mm512_setzero_si512(), a15=_mm512_setzero_si512();
    __m512i a16=_mm512_setzero_si512(), a17=_mm512_setzero_si512();
    __m512i a18=_mm512_setzero_si512(), a19=_mm512_setzero_si512();
    __m512i a20=_mm512_setzero_si512(), a21=_mm512_setzero_si512();
    __m512i a22=_mm512_setzero_si512(), a23=_mm512_setzero_si512();
    __m512i a24=_mm512_setzero_si512(), a25=_mm512_setzero_si512();
    __m512i a26=_mm512_setzero_si512(), a27=_mm512_setzero_si512();
    __m512i a28=_mm512_setzero_si512(), a29=_mm512_setzero_si512();
    __m512i a30=_mm512_setzero_si512(), a31=_mm512_setzero_si512();
    int bi = 0;
    for (; bi + 32 <= stride; bi += 32) {
        __m512i qv = _mm512_loadu_si512((const __m512i*)(q_i8 + bi * 2));
#define _SQ4A32(A,V) A = _mm512_dpbusd_epi32(A, _af_sq4_nib512(xcs[V] + bi), qv)
        _SQ4A32(a0, 0); _SQ4A32(a1, 1); _SQ4A32(a2, 2); _SQ4A32(a3, 3);
        _SQ4A32(a4, 4); _SQ4A32(a5, 5); _SQ4A32(a6, 6); _SQ4A32(a7, 7);
        _SQ4A32(a8, 8); _SQ4A32(a9, 9); _SQ4A32(a10,10); _SQ4A32(a11,11);
        _SQ4A32(a12,12); _SQ4A32(a13,13); _SQ4A32(a14,14); _SQ4A32(a15,15);
        _SQ4A32(a16,16); _SQ4A32(a17,17); _SQ4A32(a18,18); _SQ4A32(a19,19);
        _SQ4A32(a20,20); _SQ4A32(a21,21); _SQ4A32(a22,22); _SQ4A32(a23,23);
        _SQ4A32(a24,24); _SQ4A32(a25,25); _SQ4A32(a26,26); _SQ4A32(a27,27);
        _SQ4A32(a28,28); _SQ4A32(a29,29); _SQ4A32(a30,30); _SQ4A32(a31,31);
#undef _SQ4A32
    }
    dots[0] =_af_hsum_si512(a0);  dots[1] =_af_hsum_si512(a1);
    dots[2] =_af_hsum_si512(a2);  dots[3] =_af_hsum_si512(a3);
    dots[4] =_af_hsum_si512(a4);  dots[5] =_af_hsum_si512(a5);
    dots[6] =_af_hsum_si512(a6);  dots[7] =_af_hsum_si512(a7);
    dots[8] =_af_hsum_si512(a8);  dots[9] =_af_hsum_si512(a9);
    dots[10]=_af_hsum_si512(a10); dots[11]=_af_hsum_si512(a11);
    dots[12]=_af_hsum_si512(a12); dots[13]=_af_hsum_si512(a13);
    dots[14]=_af_hsum_si512(a14); dots[15]=_af_hsum_si512(a15);
    dots[16]=_af_hsum_si512(a16); dots[17]=_af_hsum_si512(a17);
    dots[18]=_af_hsum_si512(a18); dots[19]=_af_hsum_si512(a19);
    dots[20]=_af_hsum_si512(a20); dots[21]=_af_hsum_si512(a21);
    dots[22]=_af_hsum_si512(a22); dots[23]=_af_hsum_si512(a23);
    dots[24]=_af_hsum_si512(a24); dots[25]=_af_hsum_si512(a25);
    dots[26]=_af_hsum_si512(a26); dots[27]=_af_hsum_si512(a27);
    dots[28]=_af_hsum_si512(a28); dots[29]=_af_hsum_si512(a29);
    dots[30]=_af_hsum_si512(a30); dots[31]=_af_hsum_si512(a31);
    for (; bi < stride; ++bi) {
        const int db = bi * 2;
        for (int v = 0; v < 32; ++v) {
            dots[v] += (unsigned)(xcs[v][bi] & 0x0F) * (int32_t)q_i8[db];
            if (db + 1 < D) dots[v] += (unsigned)(xcs[v][bi] >> 4) * (int32_t)q_i8[db + 1];
        }
    }
#else
    dot_q_sq4_asym_8x(q_i8, q_sum, xcs,      D, dots);
    dot_q_sq4_asym_8x(q_i8, q_sum, xcs + 8,  D, dots + 8);
    dot_q_sq4_asym_8x(q_i8, q_sum, xcs + 16, D, dots + 16);
    dot_q_sq4_asym_8x(q_i8, q_sum, xcs + 24, D, dots + 24);
#endif
}

// ── SQ2 8-way ────────────────────────────────────────────────────────────────
// VNNI: dot(q, code_u8) * 2 - 3*q_sum. code ∈ [0,3] unsigned.
// AVX2: loads 4 query blocks (xa..xd) once per 64-dim iteration, shared across 8 vectors.

inline void dot_q_sq2_8x(const int8_t* __restrict__ q_i8,
                           const uint8_t* const* __restrict__ xcs,
                           int D, int32_t dots[8]) {
    const int stride = (D + 3) / 4;
    const int simd_blks = stride / 16;  // 16 sq2 bytes = 64 dims per SIMD block
#if defined(__AVX512VNNI__)
    int32_t q_sum = 0;
    for (int d = 0; d < D; ++d) q_sum += (int32_t)q_i8[d];
    __m512i a0=_mm512_setzero_si512(), a1=_mm512_setzero_si512();
    __m512i a2=_mm512_setzero_si512(), a3=_mm512_setzero_si512();
    __m512i a4=_mm512_setzero_si512(), a5=_mm512_setzero_si512();
    __m512i a6=_mm512_setzero_si512(), a7=_mm512_setzero_si512();
    for (int blk = 0; blk < simd_blks; ++blk) {
        __m512i qv = _mm512_loadu_si512((const __m512i*)(q_i8 + blk * 64));
#define _SQ2V8(A,V) A = _mm512_dpbusd_epi32(A, _af_sq2_code512(xcs[V] + blk*16), qv)
        _SQ2V8(a0,0); _SQ2V8(a1,1); _SQ2V8(a2,2); _SQ2V8(a3,3);
        _SQ2V8(a4,4); _SQ2V8(a5,5); _SQ2V8(a6,6); _SQ2V8(a7,7);
#undef _SQ2V8
    }
    dots[0]=_af_hsum_si512(a0)*2; dots[1]=_af_hsum_si512(a1)*2;
    dots[2]=_af_hsum_si512(a2)*2; dots[3]=_af_hsum_si512(a3)*2;
    dots[4]=_af_hsum_si512(a4)*2; dots[5]=_af_hsum_si512(a5)*2;
    dots[6]=_af_hsum_si512(a6)*2; dots[7]=_af_hsum_si512(a7)*2;
    // Scalar tail
    for (int bi = simd_blks * 16; bi < stride; ++bi) {
        const int d = bi * 4;
        for (int v = 0; v < 8; ++v) {
            const uint8_t b = xcs[v][bi];
            dots[v] += 2*((int)(b & 3)     * (int32_t)q_i8[d]  );
            if (d+1 < D) dots[v] += 2*((int)((b>>2)&3) * (int32_t)q_i8[d+1]);
            if (d+2 < D) dots[v] += 2*((int)((b>>4)&3) * (int32_t)q_i8[d+2]);
            if (d+3 < D) dots[v] += 2*((int)((b>>6)&3) * (int32_t)q_i8[d+3]);
        }
    }
    const int32_t corr = 3 * q_sum;
    for (int v = 0; v < 8; ++v) dots[v] -= corr;

#elif defined(__AVX2__)
    // AVX2: load 4 query blocks per 64-dim iteration, share across 8 vectors.
    __m256i a0a=_mm256_setzero_si256(), a0b=_mm256_setzero_si256();
    __m256i a1a=_mm256_setzero_si256(), a1b=_mm256_setzero_si256();
    __m256i a2a=_mm256_setzero_si256(), a2b=_mm256_setzero_si256();
    __m256i a3a=_mm256_setzero_si256(), a3b=_mm256_setzero_si256();
    __m256i a4a=_mm256_setzero_si256(), a4b=_mm256_setzero_si256();
    __m256i a5a=_mm256_setzero_si256(), a5b=_mm256_setzero_si256();
    __m256i a6a=_mm256_setzero_si256(), a6b=_mm256_setzero_si256();
    __m256i a7a=_mm256_setzero_si256(), a7b=_mm256_setzero_si256();
    const __m128i lut2 = _mm_set_epi8(0,0,0,0,0,0,0,0,0,0,0,0,
                                        (char)3,(char)1,(char)-1,(char)-3);
    const __m128i m2 = _mm_set1_epi8(0x03);
    for (int blk = 0; blk < simd_blks; ++blk) {
        const int bd = blk * 64;
        // 4 query blocks (qa..qd), each 16 int8 → widened to 16 int16.
        __m256i qa = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(q_i8+bd)));
        __m256i qb = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(q_i8+bd+16)));
        __m256i qc = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(q_i8+bd+32)));
        __m256i qd = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(q_i8+bd+48)));
#define _SQ2A8(Aa,Ab,XC) do { \
        __m128i _c = _mm_loadu_si128((const __m128i*)((XC) + blk*16)); \
        __m128i _c0=_mm_shuffle_epi8(lut2,_mm_and_si128(_c,m2)); \
        __m128i _c1=_mm_shuffle_epi8(lut2,_mm_and_si128(_mm_srli_epi16(_c,2),m2)); \
        __m128i _c2=_mm_shuffle_epi8(lut2,_mm_and_si128(_mm_srli_epi16(_c,4),m2)); \
        __m128i _c3=_mm_shuffle_epi8(lut2,_mm_and_si128(_mm_srli_epi16(_c,6),m2)); \
        __m128i _abl=_mm_unpacklo_epi8(_c0,_c1), _cdl=_mm_unpacklo_epi8(_c2,_c3); \
        __m128i _abh=_mm_unpackhi_epi8(_c0,_c1), _cdh=_mm_unpackhi_epi8(_c2,_c3); \
        Aa=_mm256_add_epi32(Aa,_mm256_madd_epi16( \
            _mm256_cvtepi8_epi16(_mm_unpacklo_epi16(_abl,_cdl)),qa)); \
        Aa=_mm256_add_epi32(Aa,_mm256_madd_epi16( \
            _mm256_cvtepi8_epi16(_mm_unpackhi_epi16(_abl,_cdl)),qb)); \
        Ab=_mm256_add_epi32(Ab,_mm256_madd_epi16( \
            _mm256_cvtepi8_epi16(_mm_unpacklo_epi16(_abh,_cdh)),qc)); \
        Ab=_mm256_add_epi32(Ab,_mm256_madd_epi16( \
            _mm256_cvtepi8_epi16(_mm_unpackhi_epi16(_abh,_cdh)),qd)); \
    } while(0)
        _SQ2A8(a0a,a0b,xcs[0]); _SQ2A8(a1a,a1b,xcs[1]);
        _SQ2A8(a2a,a2b,xcs[2]); _SQ2A8(a3a,a3b,xcs[3]);
        _SQ2A8(a4a,a4b,xcs[4]); _SQ2A8(a5a,a5b,xcs[5]);
        _SQ2A8(a6a,a6b,xcs[6]); _SQ2A8(a7a,a7b,xcs[7]);
#undef _SQ2A8
    }
    dots[0]=_af_hsum_si256p(a0a,a0b); dots[1]=_af_hsum_si256p(a1a,a1b);
    dots[2]=_af_hsum_si256p(a2a,a2b); dots[3]=_af_hsum_si256p(a3a,a3b);
    dots[4]=_af_hsum_si256p(a4a,a4b); dots[5]=_af_hsum_si256p(a5a,a5b);
    dots[6]=_af_hsum_si256p(a6a,a6b); dots[7]=_af_hsum_si256p(a7a,a7b);
    for (int bi = simd_blks*16; bi < stride; ++bi) {
        const int d = bi * 4;
        for (int v = 0; v < 8; ++v) {
            const uint8_t b = xcs[v][bi];
            dots[v] += (int32_t)q_i8[d]   * (int)(2*(b&3)-3);
            if (d+1<D) dots[v] += (int32_t)q_i8[d+1] * (int)(2*((b>>2)&3)-3);
            if (d+2<D) dots[v] += (int32_t)q_i8[d+2] * (int)(2*((b>>4)&3)-3);
            if (d+3<D) dots[v] += (int32_t)q_i8[d+3] * (int)(2*((b>>6)&3)-3);
        }
    }
#else
    for (int k = 0; k < 8; ++k) dots[k] = dot_q_sq2(q_i8, xcs[k], D);
#endif
}

// ── SQ2 16-way ───────────────────────────────────────────────────────────────
// VNNI only: native 16 acc zmm.  Other paths: 2×8-way.

inline void dot_q_sq2_16x(const int8_t* __restrict__ q_i8,
                            const uint8_t* const* __restrict__ xcs,
                            int D, int32_t dots[16]) {
#if defined(__AVX512VNNI__)
    const int stride = (D + 3) / 4;
    const int simd_blks = stride / 16;
    int32_t q_sum = 0;
    for (int d = 0; d < D; ++d) q_sum += (int32_t)q_i8[d];
    __m512i a0 =_mm512_setzero_si512(), a1 =_mm512_setzero_si512();
    __m512i a2 =_mm512_setzero_si512(), a3 =_mm512_setzero_si512();
    __m512i a4 =_mm512_setzero_si512(), a5 =_mm512_setzero_si512();
    __m512i a6 =_mm512_setzero_si512(), a7 =_mm512_setzero_si512();
    __m512i a8 =_mm512_setzero_si512(), a9 =_mm512_setzero_si512();
    __m512i a10=_mm512_setzero_si512(), a11=_mm512_setzero_si512();
    __m512i a12=_mm512_setzero_si512(), a13=_mm512_setzero_si512();
    __m512i a14=_mm512_setzero_si512(), a15=_mm512_setzero_si512();
    for (int blk = 0; blk < simd_blks; ++blk) {
        __m512i qv = _mm512_loadu_si512((const __m512i*)(q_i8 + blk * 64));
#define _SQ2V16(A,V) A = _mm512_dpbusd_epi32(A, _af_sq2_code512(xcs[V] + blk*16), qv)
        _SQ2V16(a0, 0); _SQ2V16(a1, 1); _SQ2V16(a2, 2); _SQ2V16(a3, 3);
        _SQ2V16(a4, 4); _SQ2V16(a5, 5); _SQ2V16(a6, 6); _SQ2V16(a7, 7);
        _SQ2V16(a8, 8); _SQ2V16(a9, 9); _SQ2V16(a10,10); _SQ2V16(a11,11);
        _SQ2V16(a12,12); _SQ2V16(a13,13); _SQ2V16(a14,14); _SQ2V16(a15,15);
#undef _SQ2V16
    }
    dots[0] =_af_hsum_si512(a0) *2; dots[1] =_af_hsum_si512(a1) *2;
    dots[2] =_af_hsum_si512(a2) *2; dots[3] =_af_hsum_si512(a3) *2;
    dots[4] =_af_hsum_si512(a4) *2; dots[5] =_af_hsum_si512(a5) *2;
    dots[6] =_af_hsum_si512(a6) *2; dots[7] =_af_hsum_si512(a7) *2;
    dots[8] =_af_hsum_si512(a8) *2; dots[9] =_af_hsum_si512(a9) *2;
    dots[10]=_af_hsum_si512(a10)*2; dots[11]=_af_hsum_si512(a11)*2;
    dots[12]=_af_hsum_si512(a12)*2; dots[13]=_af_hsum_si512(a13)*2;
    dots[14]=_af_hsum_si512(a14)*2; dots[15]=_af_hsum_si512(a15)*2;
    for (int bi = simd_blks*16; bi < stride; ++bi) {
        const int d = bi * 4;
        for (int v = 0; v < 16; ++v) {
            const uint8_t b = xcs[v][bi];
            dots[v] += 2*((int)(b&3)     *(int32_t)q_i8[d]  );
            if (d+1<D) dots[v] += 2*((int)((b>>2)&3)*(int32_t)q_i8[d+1]);
            if (d+2<D) dots[v] += 2*((int)((b>>4)&3)*(int32_t)q_i8[d+2]);
            if (d+3<D) dots[v] += 2*((int)((b>>6)&3)*(int32_t)q_i8[d+3]);
        }
    }
    const int32_t corr = 3 * q_sum;
    for (int v = 0; v < 16; ++v) dots[v] -= corr;
#else
    dot_q_sq2_8x(q_i8, xcs,     D, dots);
    dot_q_sq2_8x(q_i8, xcs + 8, D, dots + 8);
#endif
}

// ── SQ2 32-way ───────────────────────────────────────────────────────────────
// 32 zmm acc would exhaust the register file; use 2×16-way (VNNI) or 4×8-way.

inline void dot_q_sq2_32x(const int8_t* __restrict__ q_i8,
                            const uint8_t* const* __restrict__ xcs,
                            int D, int32_t dots[32]) {
#if defined(__AVX512VNNI__)
    dot_q_sq2_16x(q_i8, xcs,      D, dots);
    dot_q_sq2_16x(q_i8, xcs + 16, D, dots + 16);
#else
    dot_q_sq2_8x(q_i8, xcs,      D, dots);
    dot_q_sq2_8x(q_i8, xcs + 8,  D, dots + 8);
    dot_q_sq2_8x(q_i8, xcs + 16, D, dots + 16);
    dot_q_sq2_8x(q_i8, xcs + 24, D, dots + 24);
#endif
}

// ── SQ2 asym 8-way ───────────────────────────────────────────────────────────
// dot(q, raw_code[0..3]) — no *2 factor, no q_sum correction.
// VNNI: dpbusd(unsigned code, signed q) → hsum only.
// AVX2: LUT {0,1,2,3}, otherwise identical structure to dot_q_sq2_8x.

inline void dot_q_sq2_asym_8x(const int8_t* __restrict__ q_i8,
                                const uint8_t* const* __restrict__ xcs,
                                int D, int32_t dots[8]) {
    const int stride = (D + 3) / 4;
    const int simd_blks = stride / 16;
#if defined(__AVX512VNNI__)
    __m512i a0=_mm512_setzero_si512(), a1=_mm512_setzero_si512();
    __m512i a2=_mm512_setzero_si512(), a3=_mm512_setzero_si512();
    __m512i a4=_mm512_setzero_si512(), a5=_mm512_setzero_si512();
    __m512i a6=_mm512_setzero_si512(), a7=_mm512_setzero_si512();
    for (int blk = 0; blk < simd_blks; ++blk) {
        __m512i qv = _mm512_loadu_si512((const __m512i*)(q_i8 + blk * 64));
#define _SQ2AV8(A,V) A = _mm512_dpbusd_epi32(A, _af_sq2_code512(xcs[V] + blk*16), qv)
        _SQ2AV8(a0,0); _SQ2AV8(a1,1); _SQ2AV8(a2,2); _SQ2AV8(a3,3);
        _SQ2AV8(a4,4); _SQ2AV8(a5,5); _SQ2AV8(a6,6); _SQ2AV8(a7,7);
#undef _SQ2AV8
    }
    // hsum only — no *2, no q_sum correction
    dots[0]=_af_hsum_si512(a0); dots[1]=_af_hsum_si512(a1);
    dots[2]=_af_hsum_si512(a2); dots[3]=_af_hsum_si512(a3);
    dots[4]=_af_hsum_si512(a4); dots[5]=_af_hsum_si512(a5);
    dots[6]=_af_hsum_si512(a6); dots[7]=_af_hsum_si512(a7);
    for (int bi = simd_blks * 16; bi < stride; ++bi) {
        const int d = bi * 4;
        for (int v = 0; v < 8; ++v) {
            const uint8_t b = xcs[v][bi];
            dots[v] += (int)(b & 3)      * (int32_t)q_i8[d];
            if (d+1 < D) dots[v] += (int)((b>>2)&3) * (int32_t)q_i8[d+1];
            if (d+2 < D) dots[v] += (int)((b>>4)&3) * (int32_t)q_i8[d+2];
            if (d+3 < D) dots[v] += (int)((b>>6)&3) * (int32_t)q_i8[d+3];
        }
    }
#elif defined(__AVX2__)
    __m256i a0a=_mm256_setzero_si256(), a0b=_mm256_setzero_si256();
    __m256i a1a=_mm256_setzero_si256(), a1b=_mm256_setzero_si256();
    __m256i a2a=_mm256_setzero_si256(), a2b=_mm256_setzero_si256();
    __m256i a3a=_mm256_setzero_si256(), a3b=_mm256_setzero_si256();
    __m256i a4a=_mm256_setzero_si256(), a4b=_mm256_setzero_si256();
    __m256i a5a=_mm256_setzero_si256(), a5b=_mm256_setzero_si256();
    __m256i a6a=_mm256_setzero_si256(), a6b=_mm256_setzero_si256();
    __m256i a7a=_mm256_setzero_si256(), a7b=_mm256_setzero_si256();
    const __m128i lut2 = _mm_set_epi8(0,0,0,0,0,0,0,0,0,0,0,0, 3,2,1,0);
    const __m128i m2 = _mm_set1_epi8(0x03);
    for (int blk = 0; blk < simd_blks; ++blk) {
        const int bd = blk * 64;
        __m256i qa = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(q_i8+bd)));
        __m256i qb = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(q_i8+bd+16)));
        __m256i qc = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(q_i8+bd+32)));
        __m256i qd = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(q_i8+bd+48)));
#define _SQ2AA8(Aa,Ab,XC) do { \
        __m128i _c = _mm_loadu_si128((const __m128i*)((XC) + blk*16)); \
        __m128i _c0=_mm_shuffle_epi8(lut2,_mm_and_si128(_c,m2)); \
        __m128i _c1=_mm_shuffle_epi8(lut2,_mm_and_si128(_mm_srli_epi16(_c,2),m2)); \
        __m128i _c2=_mm_shuffle_epi8(lut2,_mm_and_si128(_mm_srli_epi16(_c,4),m2)); \
        __m128i _c3=_mm_shuffle_epi8(lut2,_mm_and_si128(_mm_srli_epi16(_c,6),m2)); \
        __m128i _abl=_mm_unpacklo_epi8(_c0,_c1), _cdl=_mm_unpacklo_epi8(_c2,_c3); \
        __m128i _abh=_mm_unpackhi_epi8(_c0,_c1), _cdh=_mm_unpackhi_epi8(_c2,_c3); \
        Aa=_mm256_add_epi32(Aa,_mm256_madd_epi16( \
            _mm256_cvtepi8_epi16(_mm_unpacklo_epi16(_abl,_cdl)),qa)); \
        Aa=_mm256_add_epi32(Aa,_mm256_madd_epi16( \
            _mm256_cvtepi8_epi16(_mm_unpackhi_epi16(_abl,_cdl)),qb)); \
        Ab=_mm256_add_epi32(Ab,_mm256_madd_epi16( \
            _mm256_cvtepi8_epi16(_mm_unpacklo_epi16(_abh,_cdh)),qc)); \
        Ab=_mm256_add_epi32(Ab,_mm256_madd_epi16( \
            _mm256_cvtepi8_epi16(_mm_unpackhi_epi16(_abh,_cdh)),qd)); \
    } while(0)
        _SQ2AA8(a0a,a0b,xcs[0]); _SQ2AA8(a1a,a1b,xcs[1]);
        _SQ2AA8(a2a,a2b,xcs[2]); _SQ2AA8(a3a,a3b,xcs[3]);
        _SQ2AA8(a4a,a4b,xcs[4]); _SQ2AA8(a5a,a5b,xcs[5]);
        _SQ2AA8(a6a,a6b,xcs[6]); _SQ2AA8(a7a,a7b,xcs[7]);
#undef _SQ2AA8
    }
    dots[0]=_af_hsum_si256p(a0a,a0b); dots[1]=_af_hsum_si256p(a1a,a1b);
    dots[2]=_af_hsum_si256p(a2a,a2b); dots[3]=_af_hsum_si256p(a3a,a3b);
    dots[4]=_af_hsum_si256p(a4a,a4b); dots[5]=_af_hsum_si256p(a5a,a5b);
    dots[6]=_af_hsum_si256p(a6a,a6b); dots[7]=_af_hsum_si256p(a7a,a7b);
    for (int bi = simd_blks*16; bi < stride; ++bi) {
        const int d = bi * 4;
        for (int v = 0; v < 8; ++v) {
            const uint8_t b = xcs[v][bi];
            dots[v] += (int32_t)q_i8[d]   * (int)(b & 3);
            if (d+1<D) dots[v] += (int32_t)q_i8[d+1] * (int)((b>>2)&3);
            if (d+2<D) dots[v] += (int32_t)q_i8[d+2] * (int)((b>>4)&3);
            if (d+3<D) dots[v] += (int32_t)q_i8[d+3] * (int)((b>>6)&3);
        }
    }
#else
    for (int k = 0; k < 8; ++k) dots[k] = dot_q_sq2_asym(q_i8, xcs[k], D);
#endif
}

// ── SQ2 asym 16-way ──────────────────────────────────────────────────────────
// VNNI only: native 16 acc zmm.  Other paths: 2×8-way.

inline void dot_q_sq2_asym_16x(const int8_t* __restrict__ q_i8,
                                 const uint8_t* const* __restrict__ xcs,
                                 int D, int32_t dots[16]) {
#if defined(__AVX512VNNI__)
    const int stride = (D + 3) / 4;
    const int simd_blks = stride / 16;
    __m512i a0 =_mm512_setzero_si512(), a1 =_mm512_setzero_si512();
    __m512i a2 =_mm512_setzero_si512(), a3 =_mm512_setzero_si512();
    __m512i a4 =_mm512_setzero_si512(), a5 =_mm512_setzero_si512();
    __m512i a6 =_mm512_setzero_si512(), a7 =_mm512_setzero_si512();
    __m512i a8 =_mm512_setzero_si512(), a9 =_mm512_setzero_si512();
    __m512i a10=_mm512_setzero_si512(), a11=_mm512_setzero_si512();
    __m512i a12=_mm512_setzero_si512(), a13=_mm512_setzero_si512();
    __m512i a14=_mm512_setzero_si512(), a15=_mm512_setzero_si512();
    for (int blk = 0; blk < simd_blks; ++blk) {
        __m512i qv = _mm512_loadu_si512((const __m512i*)(q_i8 + blk * 64));
#define _SQ2AV16(A,V) A = _mm512_dpbusd_epi32(A, _af_sq2_code512(xcs[V] + blk*16), qv)
        _SQ2AV16(a0, 0); _SQ2AV16(a1, 1); _SQ2AV16(a2, 2); _SQ2AV16(a3, 3);
        _SQ2AV16(a4, 4); _SQ2AV16(a5, 5); _SQ2AV16(a6, 6); _SQ2AV16(a7, 7);
        _SQ2AV16(a8, 8); _SQ2AV16(a9, 9); _SQ2AV16(a10,10); _SQ2AV16(a11,11);
        _SQ2AV16(a12,12); _SQ2AV16(a13,13); _SQ2AV16(a14,14); _SQ2AV16(a15,15);
#undef _SQ2AV16
    }
    dots[0] =_af_hsum_si512(a0);  dots[1] =_af_hsum_si512(a1);
    dots[2] =_af_hsum_si512(a2);  dots[3] =_af_hsum_si512(a3);
    dots[4] =_af_hsum_si512(a4);  dots[5] =_af_hsum_si512(a5);
    dots[6] =_af_hsum_si512(a6);  dots[7] =_af_hsum_si512(a7);
    dots[8] =_af_hsum_si512(a8);  dots[9] =_af_hsum_si512(a9);
    dots[10]=_af_hsum_si512(a10); dots[11]=_af_hsum_si512(a11);
    dots[12]=_af_hsum_si512(a12); dots[13]=_af_hsum_si512(a13);
    dots[14]=_af_hsum_si512(a14); dots[15]=_af_hsum_si512(a15);
    for (int bi = simd_blks*16; bi < stride; ++bi) {
        const int d = bi * 4;
        for (int v = 0; v < 16; ++v) {
            const uint8_t b = xcs[v][bi];
            dots[v] += (int)(b & 3)      * (int32_t)q_i8[d];
            if (d+1<D) dots[v] += (int)((b>>2)&3) * (int32_t)q_i8[d+1];
            if (d+2<D) dots[v] += (int)((b>>4)&3) * (int32_t)q_i8[d+2];
            if (d+3<D) dots[v] += (int)((b>>6)&3) * (int32_t)q_i8[d+3];
        }
    }
#else
    dot_q_sq2_asym_8x(q_i8, xcs,     D, dots);
    dot_q_sq2_asym_8x(q_i8, xcs + 8, D, dots + 8);
#endif
}

// ── SQ2 asym 32-way ──────────────────────────────────────────────────────────

inline void dot_q_sq2_asym_32x(const int8_t* __restrict__ q_i8,
                                 const uint8_t* const* __restrict__ xcs,
                                 int D, int32_t dots[32]) {
#if defined(__AVX512VNNI__)
    dot_q_sq2_asym_16x(q_i8, xcs,      D, dots);
    dot_q_sq2_asym_16x(q_i8, xcs + 16, D, dots + 16);
#else
    dot_q_sq2_asym_8x(q_i8, xcs,      D, dots);
    dot_q_sq2_asym_8x(q_i8, xcs + 8,  D, dots + 8);
    dot_q_sq2_asym_8x(q_i8, xcs + 16, D, dots + 16);
    dot_q_sq2_asym_8x(q_i8, xcs + 24, D, dots + 24);
#endif
}

} // namespace ArcFlare
