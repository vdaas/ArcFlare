// tests/test_sq4u_kernel.cpp
//
// D6/B2 stage 2 (T-sq4u): meta-less global-scale SQ4 ("sq4u"). Kernel-level checks, no index.
//   K1  scalar reference vs SIMD kernel: S = sum c*(c-qq) is int32-EXACT; distance float bits identical
//       (contract: both go through dist_from_S), d_eff in {16..1024}, random + clamp-boundary inputs.
//   K2  training is deterministic; encode->decode error <= step/2 (unclamped dims); diagnostics finite.
//   K3  math equivalence: kernel distance == ||q' - x_hat||^2 up to the analytic query-rounding bound
//       sum (s/4)(2|b_d| + s/4) (only the half-step query rounding differs) + float slack.
//   K4  dispatcher: with __AVX2__ the kernel reports "avx2" (a scalar fallback would silently void timings).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#if !__has_include("arcflare/Sq4u.hpp")
// RED stage: the feature does not exist yet; fail at run time (repo convention: RED compiles).
int main() { std::printf("FAIL test_sq4u_kernel: arcflare/Sq4u.hpp missing (feature not implemented)\n"); return 1; }
#else
#include "arcflare/Sq4u.hpp"
using namespace ArcFlare;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static void testKernelExact() {
    std::mt19937 rng(7);
    for (int d : {16, 32, 64, 128, 256, 1024}) {
        const int B = sq4u::stride_for(d);
        std::vector<uint8_t> rec((size_t)B);
        std::vector<int8_t> qq((size_t)d), qperm((size_t)2 * B);
        for (int it = 0; it < 400; ++it) {
            std::fill(rec.begin(), rec.end(), uint8_t(0));
            for (int i = 0; i < d / 2; ++i) {
                int c0 = (int)(rng() % 16), c1 = (int)(rng() % 16);
                if (it % 7 == 0) { c0 = (it & 1) ? 15 : 0; c1 = (it & 2) ? 15 : 0; }   // extremes
                rec[i] = (uint8_t)(c0 | (c1 << 4));
            }
            for (int i = 0; i < d; ++i) {
                int v = (int)(rng() % 225) - 112;
                if (it % 5 == 0) v = (rng() & 1) ? 112 : -112;                          // clamp boundary
                qq[i] = (int8_t)v;
            }
            sq4u::permute_query(qq.data(), d, B, qperm.data());
            int32_t qq2 = 0; for (int i = 0; i < d; ++i) qq2 += (int32_t)qq[i] * qq[i];
            const int32_t Sr = sq4u::S_ref(rec.data(), qq.data(), d);
            const int32_t Sk = sq4u::S_kernel(rec.data(), qperm.data(), B);
            CHECK(Sr == Sk, "d=%d it=%d S_ref=%d S_kernel=%d", d, it, Sr, Sk);
            const float step = 0.01f + 0.001f * (float)(it % 13);
            CHECK(bits(sq4u::dist_from_S(Sk, qq2, step)) == bits(sq4u::dist_ref(rec.data(), qq.data(), d, qq2, step)),
                  "d=%d it=%d dist bits differ", d, it);
            CHECK(sq4u::dist_from_S(Sk, qq2, step) >= 0.f, "negative distance d=%d it=%d", d, it);
        }
    }
}

// K5: queries FAR outside the learned box go through prepare_query's clamp. The raw-qq tests in K1 never exercise the
// clamp itself; with a +-127 clamp the AVX2 int8 (c - qq) wraps (c=15, qq=-127 -> 142) and S diverges from the reference.
static void testClampBoundary() {
    std::mt19937 rng(21);
    for (int d : {16, 32, 64, 128, 256, 1024}) {
        const int B = sq4u::stride_for(d);
        std::vector<float> lo((size_t)d), q((size_t)d);
        for (auto& v : lo) v = (float)((int)(rng() % 200) - 100) * 0.1f;
        const float step = 0.05f;
        std::vector<uint8_t> rec((size_t)B);
        std::vector<int8_t> qq((size_t)d), qperm((size_t)2 * B);
        for (int it = 0; it < 300; ++it) {
            for (int j = 0; j < d; ++j) {
                const int kind = (int)(rng() % 5);
                const float t = kind == 0 ? -1000.f : kind == 1 ? 1000.f : kind == 2 ? -60.f : kind == 3 ? 60.f
                              : ((float)(rng() % 6001) - 3000.f) * 0.01f;   // t in steps from lo; |2t| > 112 for the first four
                q[j] = lo[j] + step * t;
            }
            std::fill(rec.begin(), rec.end(), uint8_t(0));
            for (int i = 0; i < d / 2; ++i) {
                int c0 = (int)(rng() % 16), c1 = (int)(rng() % 16);
                if (it % 3 == 0) { c0 = 15; c1 = 15; }      // max codes: c - qq is largest in magnitude
                if (it % 3 == 1) { c0 = 0; c1 = 0; }
                rec[i] = (uint8_t)(c0 | (c1 << 4));
            }
            int32_t qq2 = 0;
            sq4u::prepare_query(q.data(), d, lo.data(), step, B, qq.data(), qperm.data(), &qq2);
            int32_t want_qq2 = 0;
            for (int j = 0; j < d; ++j) {
                CHECK(qq[j] >= -112 && qq[j] <= 112, "d=%d it=%d dim %d qq=%d outside the +-112 clamp", d, it, j, (int)qq[j]);
                const float raw = 2.f * (q[j] - lo[j]) / step;
                if (raw > 113.f) CHECK(qq[j] == 112, "d=%d dim %d raw %g must clamp to +112, got %d", d, j, raw, (int)qq[j]);
                if (raw < -113.f) CHECK(qq[j] == -112, "d=%d dim %d raw %g must clamp to -112, got %d", d, j, raw, (int)qq[j]);
                want_qq2 += (int32_t)qq[j] * qq[j];
            }
            CHECK(qq2 == want_qq2, "d=%d it=%d qq2 %d != %d", d, it, qq2, want_qq2);
            const int32_t Sr = sq4u::S_ref(rec.data(), qq.data(), d), Sk = sq4u::S_kernel(rec.data(), qperm.data(), B);
            CHECK(Sr == Sk, "d=%d it=%d far-out-of-box query: S_ref=%d S_kernel=%d (int8 wrap in the kernel?)", d, it, Sr, Sk);
            CHECK(sq4u::dist_from_S(Sk, qq2, step) >= 0.f, "d=%d it=%d negative distance", d, it);
        }
    }
}

static void testTrainEncode() {
    const int d = 128; const size_t n = 3000;
    std::mt19937 rng(3); std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> x(n * d);
    for (size_t i = 0; i < n; ++i) for (int j = 0; j < d; ++j) x[i * d + j] = 0.3f * (float)(j % 5) + 0.5f * g(rng);
    const sq4u::Codebook a = sq4u::train(x.data(), n, d), b = sq4u::train(x.data(), n, d);
    CHECK(a.step > 0.f && std::isfinite(a.step), "step=%g", a.step);
    CHECK((int)a.lo.size() == d, "lo.size()=%zu", a.lo.size());
    CHECK(bits(a.step) == bits(b.step) && a.lo == b.lo, "training is not deterministic");
    CHECK(a.sigma_ratio >= 1.f && a.sigma_ratio < 1.5f, "sigma_ratio=%g (iid-equal-sigma data)", a.sigma_ratio);
    const int B = sq4u::stride_for(d);
    std::vector<uint8_t> rec((size_t)B); std::vector<float> back(d);
    int unclamped = 0;
    for (size_t i = 0; i < 200; ++i) {
        sq4u::encode(&x[i * d], a, rec.data(), B);
        sq4u::decode(rec.data(), a, d, back.data());
        for (int j = 0; j < d; ++j) {
            const float lo = a.lo[j], hi = a.lo[j] + 15.f * a.step, v = x[i * d + j];
            if (v < lo || v > hi) continue;
            ++unclamped;
            CHECK(std::fabs(back[j] - v) <= 0.5f * a.step * 1.0001f + 1e-6f, "dim %d err %g step %g", j, back[j] - v, a.step);
        }
    }
    CHECK(unclamped > 200 * d * 8 / 10, "most values should be inside the learned box (%d)", unclamped);
}

static void testMathEquivalence() {
    const int d = 128; const size_t n = 2000;
    std::mt19937 rng(11); std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> x(n * d); for (auto& v : x) v = g(rng);
    const sq4u::Codebook cb = sq4u::train(x.data(), n, d);
    const int B = sq4u::stride_for(d);
    std::vector<uint8_t> rec((size_t)B); std::vector<int8_t> qq((size_t)d), qperm((size_t)2 * B);
    std::vector<float> q(d), xh(d);
    for (int it = 0; it < 100; ++it) {
        for (auto& v : q) v = 0.8f * g(rng);
        sq4u::encode(&x[(size_t)it * d], cb, rec.data(), B);
        sq4u::decode(rec.data(), cb, d, xh.data());
        int32_t qq2 = 0;
        sq4u::prepare_query(q.data(), d, cb.lo.data(), cb.step, B, qq.data(), qperm.data(), &qq2);
        const float got = sq4u::dist_from_S(sq4u::S_kernel(rec.data(), qperm.data(), B), qq2, cb.step);
        double direct = 0, bound = 0;
        for (int j = 0; j < d; ++j) {
            const double qp = (double)q[j] - cb.lo[j];               // q' = q - lo
            const double bj = qp - (double)(xh[j] - cb.lo[j]);       // q' - s*c
            direct += bj * bj;
            if (std::fabs(qp / cb.step * 2.0) <= 112.0) bound += (cb.step / 4.0) * (2.0 * std::fabs(bj) + cb.step / 4.0);
        }
        CHECK(std::fabs((double)got - direct) <= bound * 1.0001 + 1e-3 * direct, "it=%d got=%g direct=%g bound=%g", it, got, direct, bound);
    }
}

static void testDispatcher() {
#if defined(__AVX2__)
    CHECK(std::strcmp(sq4u::kernel_isa(), "avx2") == 0, "built with AVX2 but kernel_isa()=%s (scalar fallback would void timings)", sq4u::kernel_isa());
#else
    CHECK(std::strcmp(sq4u::kernel_isa(), "scalar") == 0, "kernel_isa()=%s", sq4u::kernel_isa());
#endif
}

int main() {
    testKernelExact();
    testClampBoundary();
    testTrainEncode();
    testMathEquivalence();
    testDispatcher();
    if (g_fail) { std::printf("test_sq4u_kernel: %d failure(s)\n", g_fail); return 1; }
    std::printf("test_sq4u_kernel: OK (isa=%s)\n", sq4u::kernel_isa());
    return 0;
}
#endif
