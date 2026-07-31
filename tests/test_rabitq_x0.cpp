// B3 Phase 1 unit tests — per-vector RaBitQ x₀ estimator + error bound.
// Covers design doc §2.4 items (a) unbiasedness, (b) encode round-trip / invariant /
// degenerate, (c) one-sided bound soundness. Items (d)-(f) live in test_index / the
// integration golden tests (they need the full build/load path).
//
// The estimator mirrors src/Index.cpp adc_dist exactly:
//   sign bits b[i] = (res[i] > 0); q_int8[i] = round(127·q̂[i]); adc = Σ q_int8[i]·(2b[i]-1);
//   d̂ = ‖r_q‖² + norm_x² − 2·‖r_q‖·SCALE·adc/(127·√D)
// where SCALE = norm_x·RABITQ_SCALE (constant path) or x_over_x0 (per-vector path).
#include "arcflare/AsymDist.hpp"
#include "arcflare/VectorRecord.hpp"   // float_to_fp16 / fp16_to_float
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

using namespace ArcFlare;

namespace {

struct Est { float d_x0, d_const, d_true, q_norm, eb; };

// Compute the two estimators + true distance for residual pair (res = r_x, q = r_q), dim D.
// x_over_x0 is passed in already fp16-round-tripped when testing the stored path.
Est estimate(const std::vector<float>& res, const std::vector<float>& q,
             float x_over_x0, float eps0, int D) {
    // norm_x, q_norm
    float nx2 = 0.f, nq2 = 0.f, dtrue = 0.f;
    for (int i = 0; i < D; ++i) { nx2 += res[i]*res[i]; nq2 += q[i]*q[i];
        float df = q[i] - res[i]; dtrue += df*df; }
    float norm_x = std::sqrt(nx2), q_norm = std::sqrt(nq2);
    // q̂ = q / ‖q‖ → int8; adc = Σ round(127·q̂[i])·(2b[i]−1)  (mirrors tier1_adc)
    const float inv_qn = (q_norm > 0.f) ? 1.f/q_norm : 0.f;
    int32_t adc = 0;
    for (int i = 0; i < D; ++i) {
        int v = (int)std::lround(q[i]*inv_qn*127.f);
        v = v < -127 ? -127 : v > 127 ? 127 : v;
        adc += v * ((res[i] > 0.f) ? 1 : -1);
    }
    const float inv_sqrt_D = 1.f / std::sqrt((float)D);
    float base = nq2 + nx2;
    float ipc = q_norm * (norm_x * RABITQ_SCALE) * (float)adc * inv_sqrt_D / 127.f;
    float ipx = q_norm * x_over_x0            * (float)adc * inv_sqrt_D / 127.f;
    Est e;
    e.d_const = base - 2.f*ipc;
    e.d_x0    = base - 2.f*ipx;
    e.d_true  = dtrue;
    e.q_norm  = q_norm;
    e.eb      = rabitq_error_bound(x_over_x0, norm_x, eps0, D);
    return e;
}

} // namespace

int main() {
    std::mt19937 rng(20260708);
    std::normal_distribution<float> gauss(0.f, 1.f);
    int fails = 0;

    // ---- (b) round-trip / invariant / degenerate -------------------------------------
    // x_over_x0 = √D·‖res‖₂²/‖res‖₁; invariant norm_x ≤ x_over_x0 ≤ √D·norm_x; fp16 round-trip.
    for (int D : {100, 128, 256, 960}) {
        for (int t = 0; t < 500; ++t) {
            std::vector<float> res(D);
            for (auto& v : res) v = gauss(rng);
            // occasionally zero out the tail to exercise padded-dim behaviour
            if (t % 5 == 0) for (int i = D*3/4; i < D; ++i) res[i] = 0.f;
            float nx = 0.f; for (float v : res) nx += v*v; nx = std::sqrt(nx);
            float xo = rabitq_x_over_x0(res.data(), D);
            // invariant
            if (!(std::isfinite(xo) && xo >= nx*(1.f-1e-4f) && xo <= std::sqrt((float)D)*nx*(1.f+1e-4f))) {
                if (fails < 10) printf("INVARIANT FAIL D=%d t=%d nx=%.5f xo=%.5f\n", D, t, nx, xo);
                ++fails;
            }
            // fp16 round-trip relative error
            float xo_fp16 = fp16_to_float(float_to_fp16(xo));
            if (xo > 1e-6f && std::fabs(xo_fp16 - xo)/xo > 1e-2f) {
                if (fails < 10) printf("ROUNDTRIP FAIL D=%d xo=%.5f fp16=%.5f\n", D, xo, xo_fp16);
                ++fails;
            }
        }
        // degenerate: res == 0 → x_over_x0 == 0
        std::vector<float> zero(D, 0.f);
        if (rabitq_x_over_x0(zero.data(), D) != 0.f) { printf("DEGENERATE FAIL D=%d\n", D); ++fails; }
    }

    // ---- (a) unbiasedness (regression slope) -----------------------------------------
    // Mean signed error is ~0 for BOTH estimators (IP term averages to 0 over isotropic
    // queries), and raw MSE conflates bias with the ÷x₀ variance blow-up at extreme x₀.
    // The clean, provable statement of unbiasedness is the REGRESSION SLOPE of the estimated
    // IP on the true IP over queries (fixed vector):
    //   slope = E_q[est_ip·true_ip] / E_q[true_ip²].
    // Per-vector x₀:  est_ip = (norm_x/x₀)·⟨ō,q̂⟩,  and E_q[⟨ō,q̂⟩·⟨o,q̂⟩]/E_q[⟨o,q̂⟩²] = ⟨ō,o⟩ = x₀,
    //   so slope = (1/x₀)·x₀ = 1  — exactly, for EVERY vector (unbiased).
    // Constant scale: est_ip = (norm_x·√(π/2))·⟨ō,q̂⟩ ⇒ slope = x₀·√(π/2) = x₀/E[x₀] ≠ 1 for
    //   any vector whose x₀ deviates from the population mean E[x₀]=√(2/π) — a systematic bias.
    for (int D : {100, 128, 256}) {
        std::uniform_real_distribution<float> spk(0.f, 1.f);
        double worst_x0 = 0, sum_absdev_x0 = 0, sum_absdev_const = 0; int nv = 0;
        for (int v = 0; v < 200; ++v) {
            std::vector<float> res(D);
            float spike = spk(rng);          // spans x₀ ∈ [1/√D, 1]
            for (int i = 0; i < D; ++i) {
                float g = gauss(rng);
                res[i] = g * std::pow(std::fabs(g) + 1e-3f, spike * 4.f);
            }
            float norm_x = 0.f; for (float u : res) norm_x += u*u; norm_x = std::sqrt(norm_x);
            if (norm_x < 1e-6f) continue;
            float xo = fp16_to_float(float_to_fp16(rabitq_x_over_x0(res.data(), D)));
            // Isolate the 1-bit CODE unbiasedness (query int8 quant is covered by test (c)):
            // code_ip = ⟨ō,q̂⟩ with continuous q̂ and ō[i]=sign(res[i])/√D.
            const float inv_sqrt_D = 1.f / std::sqrt((float)D);
            double sx0 = 0, sconst = 0, stt = 0;
            for (int t = 0; t < 1500; ++t) {
                std::vector<float> q(D);
                for (auto& u : q) u = gauss(rng);
                float nq = 0.f; for (float u : q) nq += u*u; nq = std::sqrt(nq);
                float invnq = nq > 0.f ? 1.f/nq : 0.f;
                float tip = 0.f, code_ip = 0.f;
                for (int i = 0; i < D; ++i) {
                    float qh = q[i]*invnq;
                    tip     += res[i]*qh;                              // ⟨res,q̂⟩
                    code_ip += (res[i] > 0.f ? 1.f : -1.f) * qh;       // √D·⟨ō,q̂⟩
                }
                code_ip *= inv_sqrt_D;                                 // ⟨ō,q̂⟩
                float eip_x0    = xo * code_ip;
                float eip_const = norm_x * RABITQ_SCALE * code_ip;
                sx0    += (double)eip_x0    * tip;
                sconst += (double)eip_const * tip;
                stt    += (double)tip * tip;
            }
            double slope_x0    = sx0 / stt;
            double slope_const = sconst / stt;
            sum_absdev_x0    += std::fabs(slope_x0 - 1.0);
            sum_absdev_const += std::fabs(slope_const - 1.0);
            if (std::fabs(slope_x0 - 1.0) > worst_x0) worst_x0 = std::fabs(slope_x0 - 1.0);
            ++nv;
        }
        double mean_x0 = sum_absdev_x0/nv, mean_const = sum_absdev_const/nv;
        printf("[unbiased D=%d] mean|slope-1|: x0=%.4f const=%.4f  worst_x0=%.4f (finite-sample)\n",
               D, mean_x0, mean_const, worst_x0);
        // Unbiasedness is a mean/distributional property: theory gives slope_x0 = 1 EXACTLY per
        // vector; the residual mean deviation is finite-query noise (→0 with more samples, and
        // ÷x₀-amplified for the pathological spiky vectors). Assert the mean is tight AND that
        // x₀ is dramatically less biased than the constant scale (which drifts as x₀/E[x₀]).
        if (mean_x0 > 0.06) { printf("UNBIASED FAIL D=%d mean|slope_x0-1|=%.4f > 0.06\n", D, mean_x0); ++fails; }
        if (!(mean_x0 * 4.0 < mean_const)) { printf("UNBIASED FAIL D=%d x0 not >=4x less biased than const\n", D); ++fails; }
    }

    // ---- (c) one-sided bound soundness -----------------------------------------------
    // Gate safety: d_lb = d̂_x0 − ‖r_q‖·Eb must be a true lower bound of d̂→d w.h.p.
    // Count P{d̂_x0 − d_true > ‖r_q‖·Eb}; must be ≤ 2·exp(−c₀·ε₀²). ε₀=4 conservative default,
    // c₀=0.25 (sub-Gaussian; matches RaBitQ's regime). Uses the fp16-routed x_over_x0.
    for (int D : {100, 128, 256}) {
        const float eps0 = 4.f;
        const double allow = 2.0 * std::exp(-0.25 * eps0 * eps0);   // ≈ 2·e^-4 ≈ 0.0366
        long viol = 0, tot = 0;
        std::uniform_real_distribution<float> spk(0.f, 1.f);
        for (int t = 0; t < 40000; ++t) {
            std::vector<float> res(D), q(D);
            float spike = spk(rng);
            for (int i = 0; i < D; ++i) {
                float g = gauss(rng);
                res[i] = g * std::pow(std::fabs(g) + 1e-3f, spike*4.f);
                q[i]   = gauss(rng);
            }
            float xo = fp16_to_float(float_to_fp16(rabitq_x_over_x0(res.data(), D)));
            if (xo <= 0.f) continue;
            Est e = estimate(res, q, xo, eps0, D);
            if (e.d_x0 - e.d_true > e.q_norm * e.eb) ++viol;
            ++tot;
        }
        double rate = (double)viol / tot;
        printf("[bound D=%d] one-sided viol rate=%.5f allow=%.5f\n", D, rate, allow);
        if (rate > allow) { printf("BOUND FAIL D=%d rate=%.5f > %.5f\n", D, rate, allow); ++fails; }
    }

    if (fails == 0) { printf("ALL RABITQ_X0 TESTS PASSED\n"); return 0; }
    printf("RABITQ_X0 TESTS FAILED: %d\n", fails);
    return 1;
}
