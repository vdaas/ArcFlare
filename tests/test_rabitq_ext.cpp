// tests/test_rabitq_ext.cpp — B3 Phase 3 stage (i): Extended (B-bit) RaBitQ codec unit tests.
//   (a) B=1 continuity: rabitq_ext_encode(B=1).x_over_x0 == Phase-1 rabitq_x_over_x0 (bit-close).
//   (b) unbiasedness: regression slope of the estimated IP on the true IP ≈ 1 for every B
//       (mirrors test_rabitq_x0 (a)); slope error should not grow with B.
//   (c) accuracy-vs-B: mean |d̂ − d| strictly decreases as B increases (each bit ~halves error).
//   (d) degenerate res≈0 → x_over_x0 = 0.
#include "arcflare/RabitqExtended.hpp"
#include "arcflare/AsymDist.hpp"      // rabitq_x_over_x0 (Phase 1 reference)
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>

using namespace ArcFlare;

int main() {
    std::mt19937 rng(20260709);
    std::normal_distribution<float> gauss(0.f, 1.f);
    int fails = 0;

    // ---- (a) B=1 continuity with Phase 1 -------------------------------------------------
    for (int D : {100, 128, 256, 960}) {
        std::vector<uint8_t> codes(D);
        double worst = 0;
        for (int t = 0; t < 500; ++t) {
            std::vector<float> res(D);
            for (auto& v : res) v = gauss(rng);
            if (t % 5 == 0) for (int i = D*3/4; i < D; ++i) res[i] = 0.f;   // padded tail
            float xo_ext = rabitq_ext_encode(res.data(), D, 1, codes.data());
            float xo_p1  = rabitq_x_over_x0(res.data(), D);
            if (xo_p1 > 1e-6f) {
                double rel = std::fabs(xo_ext - xo_p1) / xo_p1;
                if (rel > worst) worst = rel;
            }
        }
        printf("[a B=1 continuity D=%d] worst rel|Δx_over_x0|=%.2e\n", D, worst);
        if (worst > 1e-4) { printf("CONTINUITY FAIL D=%d %.2e\n", D, worst); ++fails; }
        // degenerate
        std::vector<float> zero(D, 0.f);
        if (rabitq_ext_encode(zero.data(), D, 4, codes.data()) != 0.f) { printf("DEGEN FAIL D=%d\n", D); ++fails; }
    }

    // ---- (b) unbiasedness (regression slope) per B ---------------------------------------
    for (int D : {100, 128, 256}) {
        for (int B : {1, 2, 3, 4}) {
            std::uniform_real_distribution<float> spk(0.f, 1.f);
            double sum_absdev = 0; int nv = 0;
            std::vector<uint8_t> codes(D);
            for (int v = 0; v < 150; ++v) {
                std::vector<float> res(D);
                float spike = spk(rng);
                for (int i = 0; i < D; ++i) { float g = gauss(rng); res[i] = g*std::pow(std::fabs(g)+1e-3f, spike*4.f); }
                float nx = 0.f; for (float u : res) nx += u*u; nx = std::sqrt(nx);
                if (nx < 1e-6f) continue;
                float xo = rabitq_ext_encode(res.data(), D, B, codes.data());
                if (xo <= 0.f) continue;
                double sx = 0, stt = 0;
                for (int t = 0; t < 1200; ++t) {
                    std::vector<float> q(D); for (auto& u : q) u = gauss(rng);
                    float nq = 0.f; for (float u : q) nq += u*u; nq = std::sqrt(nq);
                    float invnq = nq>0.f?1.f/nq:0.f;
                    std::vector<float> qhat(D); float tip = 0.f;
                    for (int i = 0; i < D; ++i) { qhat[i] = q[i]*invnq; tip += res[i]*qhat[i]; }
                    float eip = xo * rabitq_ext_ip_ref(codes.data(), qhat.data(), D, B);  // estimates ⟨res,q̂⟩
                    sx  += (double)eip * tip;
                    stt += (double)tip * tip;
                }
                sum_absdev += std::fabs(sx/stt - 1.0);
                ++nv;
            }
            double mean = sum_absdev / nv;
            printf("[b unbiased D=%d B=%d] mean|slope-1|=%.4f\n", D, B, mean);
            if (mean > 0.08) { printf("UNBIASED FAIL D=%d B=%d mean=%.4f\n", D, B, mean); ++fails; }
        }
    }

    // ---- (c) accuracy vs B: mean|d̂−d| decreases with B -----------------------------------
    for (int D : {128, 256}) {
        double prev = 1e30; int mono_ok = 1;
        for (int B : {1, 2, 3, 4, 5}) {
            std::vector<uint8_t> codes(D);
            double sum_abs = 0; long n = 0;
            for (int t = 0; t < 3000; ++t) {
                std::vector<float> rx(D), rq(D);
                for (int i = 0; i < D; ++i) { rx[i] = gauss(rng); rq[i] = gauss(rng); }
                float nx=0.f,nq=0.f,dtrue=0.f;
                for (int i=0;i<D;++i){ nx+=rx[i]*rx[i]; nq+=rq[i]*rq[i]; float df=rq[i]-rx[i]; dtrue+=df*df; }
                nx=std::sqrt(nx); nq=std::sqrt(nq); float invnq=nq>0?1.f/nq:0.f;
                float xo = rabitq_ext_encode(rx.data(), D, B, codes.data());
                if (xo<=0.f) continue;
                std::vector<float> qhat(D); for(int i=0;i<D;++i) qhat[i]=rq[i]*invnq;
                float ip = rabitq_ext_ip_ref(codes.data(), qhat.data(), D, B);
                float dhat = nq*nq + nx*nx - 2.f*nq*xo*ip;
                sum_abs += std::fabs(dhat - dtrue); ++n;
            }
            double mae = sum_abs/n;
            printf("[c accuracy D=%d B=%d] mean|d_hat-d|=%.3f\n", D, B, mae);
            if (mae > prev * 1.02) mono_ok = 0;   // allow tiny noise; expect decreasing
            prev = mae;
        }
        if (!mono_ok) { printf("MONOTONE FAIL D=%d (mean|d̂−d| not decreasing in B)\n", D); ++fails; }
    }

    if (fails == 0) { printf("ALL RABITQ_EXT TESTS PASSED\n"); return 0; }
    printf("RABITQ_EXT TESTS FAILED: %d\n", fails);
    return 1;
}
