#pragma once
// RabitqExtended.hpp — B3 Phase 3: Extended (multi-bit) RaBitQ codec (codebook-free uniform grid).
//
// Generalises the 1-bit sign codebook (AsymDist.hpp: rabitq_x_over_x0 / tier1_adc) to a B-bit
// uniform grid. Same unbiased estimator form ⟨ō,q̂⟩/x₀ as Phase 1; B=1 reduces EXACTLY to the
// Phase-1 sign codebook (continuity, verified in test_rabitq_ext.cpp).
//
// Encode: the rotated residual r_x (= res) direction o = res/‖res‖ is quantised per-dim onto a
// symmetric B-bit grid centred at (2^B−1)/2, with a per-vector scale = max|res| (codebook-free
// adaptivity, sign-invariant at B=1). Codes c[i] ∈ [0, 2^B−1]. The reconstructed unit codeword is
// ō = g/‖g‖ with g[i] = c[i] − (2^B−1)/2.
//
// Returned per-vector scale  x_over_x0 = ‖res‖₂ / x₀   (x₀ = ⟨ō,o⟩),  identical role to the Phase-1
// fp16 sidecar value. Closed form: x_over_x0 = ‖res‖₂² · ‖g‖₂ / ⟨g, res⟩.
//   B=1:  g[i]=±0.5, ‖g‖=√D·0.5, ⟨g,res⟩=0.5·‖res‖₁  ⇒  x_over_x0 = √D·‖res‖₂²/‖res‖₁  (== Phase 1).
//
// Reference (scalar, non-SIMD) IP estimator ⟨q̂,ō⟩ is provided for correctness tests; the SIMD
// LUT/scan integration (query quantisation, center·q_sum correction, ‖g‖ folding, per-lane affine)
// is Phase-3 stage (ii) and lives in the scan path.
#include <cmath>
#include <cstdint>

namespace ArcFlare {

// Encode `res` (dim D) into B-bit codes[0..D); returns x_over_x0 (0 for the degenerate res≈0).
// B in [1,8]. codes must have room for D bytes.
inline float rabitq_ext_encode(const float* res, int D, int B, uint8_t* codes) {
    const int   levels = (1 << B) - 1;            // max code value (2^B − 1)
    const float center = levels * 0.5f;
    float maxa = 0.f;
    double l2sq = 0.0;
    for (int i = 0; i < D; ++i) {
        float a = res[i]; float aa = a < 0.f ? -a : a;
        if (aa > maxa) maxa = aa;
        l2sq += (double)a * a;
    }
    if (maxa <= 1e-20f || l2sq <= 1e-40) {        // degenerate: coincident with centroid
        for (int i = 0; i < D; ++i) codes[i] = (uint8_t)std::lround(center);
        return 0.f;
    }
    const float inv = center / maxa;              // maps [−maxa, maxa] → [−center, center]
    double gr = 0.0, gg = 0.0;                     // ⟨g,res⟩, ‖g‖²
    for (int i = 0; i < D; ++i) {
        int c = (int)std::lround(res[i] * inv + center);
        if (c < 0) c = 0; else if (c > levels) c = levels;
        codes[i] = (uint8_t)c;
        double g = (double)c - center;
        gr += g * res[i];
        gg += g * g;
    }
    if (gr <= 1e-20 || gg <= 1e-40) return 0.f;   // grid collapsed to center (all codes equal)
    // x_over_x0 = ‖res‖₂ / x₀ = ‖res‖₂ · (‖g‖·‖res‖₂ / ⟨g,res⟩) = ‖res‖₂² · ‖g‖ / ⟨g,res⟩
    return (float)(l2sq * std::sqrt(gg) / gr);
}

// Reference (float) codeword inner product ⟨q̂, ō⟩ from B-bit codes and a UNIT query direction qhat.
// ō = g/‖g‖, g[i] = codes[i] − (2^B−1)/2. Used by correctness tests (not the hot path).
inline float rabitq_ext_ip_ref(const uint8_t* codes, const float* qhat, int D, int B) {
    const float center = ((1 << B) - 1) * 0.5f;
    double gq = 0.0, gg = 0.0;
    for (int i = 0; i < D; ++i) {
        double g = (double)codes[i] - center;
        gq += g * (double)qhat[i];
        gg += g * g;
    }
    if (gg <= 1e-40) return 0.f;
    return (float)(gq / std::sqrt(gg));           // ⟨q̂, ō⟩ = ⟨q̂,g⟩ / ‖g‖
}

} // namespace ArcFlare
