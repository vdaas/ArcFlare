// tests/test_sq4u_kernel.cpp
//
// D6/B2 stage 2 (T-sq4u): meta-less global-scale SQ4 ("sq4u"). Kernel-level checks, no index.
//   K1  scalar reference vs SIMD kernel: S = sum c*(c-qq) is int32-EXACT; distance float bits identical
//       (contract: both go through dist_from_S), d_eff in {16..1024}, random + clamp-boundary inputs.
//   K2  training is deterministic; encode->decode error <= step/2 (unclamped dims); diagnostics finite.
//   K3  math equivalence: kernel distance == ||q' - x_hat||^2 up to the analytic query-rounding bound
//       sum (s/4)(2|b_d| + s/4) (only the half-step query rounding differs) + float slack.
//   K4  dispatcher: with __AVX2__ the kernel reports "avx2" (a scalar fallback would silently void timings);
//       built with AF_EXPECT_SCALAR_ISA (ctest test_sq4u_kernel_scalar, -mno-avx2) it must report "scalar".
//   K8  query rounding vs an independent reference (round-half-up, clamp).
//   K6  trained lo / step values (per-dim offset, MSE-minimal clip); K7 recall floor of the trained codebook.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#if !__has_include("arcflare/Sq4u.hpp")
// RED stage: the feature does not exist yet; fail at run time (repo convention: RED compiles).
int main() {
    std::printf("FAIL test_sq4u_kernel: arcflare/Sq4u.hpp missing (feature not implemented)\n");
    return 1;
}
#else
#include "arcflare/Sq4u.hpp"
using namespace ArcFlare;

static int g_fail = 0;
#define CHECK(c, ...)                                                                                                  \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c);                                                    \
            std::printf(__VA_ARGS__);                                                                                  \
            std::printf("\n");                                                                                         \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

static uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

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
                if (it % 7 == 0) {
                    c0 = (it & 1) ? 15 : 0;
                    c1 = (it & 2) ? 15 : 0;
                } // extremes
                rec[i] = (uint8_t)(c0 | (c1 << 4));
            }
            for (int i = 0; i < d; ++i) {
                int v = (int)(rng() % 225) - 112;
                if (it % 5 == 0) v = (rng() & 1) ? 112 : -112; // clamp boundary
                qq[i] = (int8_t)v;
            }
            sq4u::permute_query(qq.data(), d, B, qperm.data());
            int32_t qq2 = 0;
            for (int i = 0; i < d; ++i) qq2 += (int32_t)qq[i] * qq[i];
            const int32_t Sr = sq4u::S_ref(rec.data(), qq.data(), d);
            const int32_t Sk = sq4u::S_kernel(rec.data(), qperm.data(), B);
            CHECK(Sr == Sk, "d=%d it=%d S_ref=%d S_kernel=%d", d, it, Sr, Sk);
            const float step = 0.01f + 0.001f * (float)(it % 13);
            CHECK(bits(sq4u::dist_from_S(Sk, qq2, step)) == bits(sq4u::dist_ref(rec.data(), qq.data(), d, qq2, step)),
                  "d=%d it=%d dist bits differ", d, it);
            CHECK(sq4u::dist_from_S(Sk, qq2, step) >= 0.f, "negative distance d=%d it=%d", d, it);
        }
        std::vector<uint8_t> recs[4] = {std::vector<uint8_t>(B), std::vector<uint8_t>(B), std::vector<uint8_t>(B),
                                        std::vector<uint8_t>(B)};
        for (int it = 0; it < 40; ++it) {
            for (int r = 0; r < 4; ++r)
                for (int i = 0; i < d / 2; ++i) recs[r][i] = (uint8_t)((rng() % 16) | ((rng() % 16) << 4));
            for (int i = 0; i < d; ++i) qq[i] = (int8_t)((int)(rng() % 225) - 112);
            sq4u::permute_query(qq.data(), d, B, qperm.data());
            int32_t out4[4] = {};
            sq4u::S4x_kernel(recs[0].data(), recs[1].data(), recs[2].data(), recs[3].data(), qperm.data(), B, out4);
            for (int r = 0; r < 4; ++r) {
                const int32_t Sr = sq4u::S_ref(recs[r].data(), qq.data(), d);
                CHECK(out4[r] == Sr, "d=%d S4x[%d]=%d S_ref=%d", d, r, out4[r], Sr);
            }
            if (B == 16 || B == 32 || B == 64 || B == 128) {
                std::vector<uint8_t> cblk((size_t)4 * B);
                for (int r = 0; r < 4; ++r) std::memcpy(cblk.data() + (size_t)r * B, recs[r].data(), (size_t)B);
                int32_t c_l2[4] = {};
                if (B == 16)
                    sq4u::S4x_contig_kernel<16>(cblk.data(), qperm.data(), c_l2);
                else if (B == 32)
                    sq4u::S4x_contig_kernel<32>(cblk.data(), qperm.data(), c_l2);
                else if (B == 64)
                    sq4u::S4x_contig_kernel<64>(cblk.data(), qperm.data(), c_l2);
                else
                    sq4u::S4x_contig_kernel<128>(cblk.data(), qperm.data(), c_l2);
                for (int r = 0; r < 4; ++r)
                    CHECK(c_l2[r] == out4[r], "d=%d S4x_contig L2[%d]=%d S4x=%d", d, r, c_l2[r], out4[r]);
            }
        }
    }
}

// K5: queries FAR outside the learned box go through prepare_query's clamp. The raw-qq tests in K1 never exercise the
// clamp itself; with a +-127 clamp the AVX2 int8 (c - qq) wraps (c=15, qq=-127 -> 142) and S diverges from the
// reference.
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
                const float t = kind == 0   ? -1000.f
                                : kind == 1 ? 1000.f
                                : kind == 2 ? -60.f
                                : kind == 3 ? 60.f
                                            : ((float)(rng() % 6001) - 3000.f) *
                                                  0.01f; // t in steps from lo; |2t| > 112 for the first four
                q[j] = lo[j] + step * t;
            }
            std::fill(rec.begin(), rec.end(), uint8_t(0));
            for (int i = 0; i < d / 2; ++i) {
                int c0 = (int)(rng() % 16), c1 = (int)(rng() % 16);
                if (it % 3 == 0) {
                    c0 = 15;
                    c1 = 15;
                } // max codes: c - qq is largest in magnitude
                if (it % 3 == 1) {
                    c0 = 0;
                    c1 = 0;
                }
                rec[i] = (uint8_t)(c0 | (c1 << 4));
            }
            int32_t qq2 = 0;
            sq4u::prepare_query(q.data(), d, lo.data(), step, B, qq.data(), qperm.data(), &qq2);
            int32_t want_qq2 = 0;
            for (int j = 0; j < d; ++j) {
                CHECK(qq[j] >= -112 && qq[j] <= 112, "d=%d it=%d dim %d qq=%d outside the +-112 clamp", d, it, j,
                      (int)qq[j]);
                const float raw = 2.f * (q[j] - lo[j]) / step;
                if (raw > 113.f)
                    CHECK(qq[j] == 112, "d=%d dim %d raw %g must clamp to +112, got %d", d, j, raw, (int)qq[j]);
                if (raw < -113.f)
                    CHECK(qq[j] == -112, "d=%d dim %d raw %g must clamp to -112, got %d", d, j, raw, (int)qq[j]);
                want_qq2 += (int32_t)qq[j] * qq[j];
            }
            CHECK(qq2 == want_qq2, "d=%d it=%d qq2 %d != %d", d, it, qq2, want_qq2);
            const int32_t Sr = sq4u::S_ref(rec.data(), qq.data(), d), Sk = sq4u::S_kernel(rec.data(), qperm.data(), B);
            CHECK(Sr == Sk, "d=%d it=%d far-out-of-box query: S_ref=%d S_kernel=%d (int8 wrap in the kernel?)", d, it,
                  Sr, Sk);
            CHECK(sq4u::dist_from_S(Sk, qq2, step) >= 0.f, "d=%d it=%d negative distance", d, it);
        }
    }
}

static void testTrainEncode() {
    const int d = 128;
    const size_t n = 3000;
    std::mt19937 rng(3);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> x(n * d);
    for (size_t i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j) x[i * d + j] = 0.3f * (float)(j % 5) + 0.5f * g(rng);
    const sq4u::Codebook a = sq4u::train(x.data(), n, d), b = sq4u::train(x.data(), n, d);
    CHECK(a.step > 0.f && std::isfinite(a.step), "step=%g", a.step);
    CHECK((int)a.lo.size() == d, "lo.size()=%zu", a.lo.size());
    CHECK(bits(a.step) == bits(b.step) && a.lo == b.lo, "training is not deterministic");
    CHECK(a.sigma_ratio >= 1.f && a.sigma_ratio < 1.5f, "sigma_ratio=%g (iid-equal-sigma data)", a.sigma_ratio);
    const int B = sq4u::stride_for(d);
    std::vector<uint8_t> rec((size_t)B);
    std::vector<float> back(d);
    int unclamped = 0;
    for (size_t i = 0; i < 200; ++i) {
        sq4u::encode(&x[i * d], a, rec.data(), B);
        sq4u::decode(rec.data(), a, d, back.data());
        for (int j = 0; j < d; ++j) {
            const float lo = a.lo[j], hi = a.lo[j] + 15.f * a.step, v = x[i * d + j];
            if (v < lo || v > hi) continue;
            ++unclamped;
            CHECK(std::fabs(back[j] - v) <= 0.5f * a.step * 1.0001f + 1e-6f, "dim %d err %g step %g", j, back[j] - v,
                  a.step);
        }
    }
    CHECK(unclamped > 200 * d * 8 / 10, "most values should be inside the learned box (%d)", unclamped);
}

// K6: the trained values themselves, on data whose per-dim means are far from 0 (SRHT output is near zero-mean, so
// only large means distinguish a per-dim offset from lo = 0). Contract (Sq4u.hpp): lo_d = mean_d - 7.5 step, and step
// is the sample-MSE minimum over the fixed clip grid {clip * sigma_pool / 7.5}.
static double mseOf(const std::vector<float>& x, size_t n, int d, const sq4u::Codebook& cb) {
    const int B = sq4u::stride_for(d);
    std::vector<uint8_t> rec((size_t)B);
    std::vector<float> back((size_t)d);
    double mse = 0;
    for (size_t i = 0; i < n; ++i) {
        sq4u::encode(&x[i * d], cb, rec.data(), B);
        sq4u::decode(rec.data(), cb, d, back.data());
        for (int j = 0; j < d; ++j) {
            const double e = (double)x[i * d + j] - back[j];
            mse += e * e;
        }
    }
    return mse;
}
static void testTrainValues() {
    const int d = 64;
    const size_t n = 2000;
    for (int variant = 0; variant < 2; ++variant) {
        std::mt19937 rng(100 + variant);
        std::normal_distribution<float> g(0.f, 1.f);
        std::vector<float> x(n * d);
        const float sig = variant ? 0.3f : 1.0f;
        for (size_t i = 0; i < n; ++i)
            for (int j = 0; j < d; ++j) x[i * d + j] = (variant ? -20.f : 5.f) + 0.9f * (float)j + sig * g(rng);
        const sq4u::Codebook cb = sq4u::train(x.data(), n, d);
        std::vector<double> mean((size_t)d, 0.0);
        double pool = 0;
        for (size_t i = 0; i < n; ++i)
            for (int j = 0; j < d; ++j) mean[j] += x[i * d + j] / (double)n;
        for (size_t i = 0; i < n; ++i)
            for (int j = 0; j < d; ++j) {
                const double t = x[i * d + j] - mean[j];
                pool += t * t;
            }
        const double sigma = std::sqrt(pool / ((double)n * d));
        for (int j = 0; j < d; ++j)
            CHECK(std::fabs((double)cb.lo[j] - (mean[j] - 7.5 * (double)cb.step)) <= 1e-3 * (double)cb.step + 1e-5,
                  "variant %d dim %d: lo=%g, expected mean-7.5*step=%g (per-dim offset)", variant, j, cb.lo[j],
                  mean[j] - 7.5 * (double)cb.step);
        const double mine = mseOf(x, n, d, cb);
        bool on_grid = false;
        double worst = 0, bestc = -1;
        for (double clip : {2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0}) {
            sq4u::Codebook c;
            c.step = (float)(clip * sigma / 7.5);
            c.lo.resize((size_t)d);
            for (int j = 0; j < d; ++j) c.lo[j] = (float)(mean[j] - 7.5 * (double)c.step);
            const double m = mseOf(x, n, d, c);
            on_grid = on_grid || std::fabs((double)cb.step - (double)c.step) <= 1e-6 * (double)c.step;
            worst = std::max(worst, m);
            bestc = bestc < 0 ? m : std::min(bestc, m);
            CHECK(mine <= m * (1.0 + 1e-6),
                  "variant %d: trained step %g has MSE %g > candidate clip %g (step %g) MSE %g", variant, cb.step, mine,
                  clip, c.step, m);
        }
        CHECK(on_grid, "variant %d: trained step %g is not on the clip grid", variant, cb.step);
        CHECK(worst > 1.5 * bestc,
              "variant %d: clip grid MSEs do not differ (worst %g best %g): minimality check is vacuous", variant,
              worst, bestc);
    }
}

// K7: quality floor of the trained codebook, through the real encode / prepare_query / kernel chain, on zero-mean
// data (n=20000, d=128). Measured against brute force: recall10@64 is 1.000 for the shipped train(); lo=0 gives 0.49
// and step*4 gives 0.80 (those are what this guards against).
static void testTrainRecall() {
    const int d = 128, n = 20000, nq = 100;
    std::mt19937 rng(5);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> x((size_t)n * d), q((size_t)nq * d);
    for (auto& v : x) v = g(rng);
    for (auto& v : q) v = g(rng);
    const int B = sq4u::stride_for(d);
    const sq4u::Codebook cb = sq4u::train(x.data(), n, d);
    std::vector<uint8_t> rec((size_t)n * B);
    for (int i = 0; i < n; ++i) sq4u::encode(&x[(size_t)i * d], cb, &rec[(size_t)i * B], B);
    std::vector<int8_t> qq(d), qp((size_t)2 * B);
    std::vector<float> ex(n), ap(n);
    std::vector<int> o(n), a(n);
    double hit = 0;
    for (int t = 0; t < nq; ++t) {
        int32_t qq2 = 0;
        sq4u::prepare_query(&q[(size_t)t * d], d, cb.lo.data(), cb.step, B, qq.data(), qp.data(), &qq2);
        for (int i = 0; i < n; ++i) {
            float e = 0;
            for (int j = 0; j < d; ++j) {
                const float u = q[(size_t)t * d + j] - x[(size_t)i * d + j];
                e += u * u;
            }
            ex[i] = e;
            ap[i] = sq4u::dist_from_S(sq4u::S_kernel(&rec[(size_t)i * B], qp.data(), B), qq2, cb.step);
        }
        std::iota(o.begin(), o.end(), 0);
        std::iota(a.begin(), a.end(), 0);
        std::partial_sort(o.begin(), o.begin() + 10, o.end(), [&](int i, int j) { return ex[i] < ex[j]; });
        std::partial_sort(a.begin(), a.begin() + 64, a.end(), [&](int i, int j) { return ap[i] < ap[j]; });
        for (int k = 0; k < 10; ++k) hit += std::find(a.begin(), a.begin() + 64, o[k]) != a.begin() + 64;
    }
    const double r = hit / (10.0 * nq);
    CHECK(r >= 0.97,
          "sq4u recall10@64 = %.3f on zero-mean gaussian data (shipped codebook 1.000; lo=0 0.49, step*4 0.80)", r);
}

// K8: the query rounding, pinned by an independent reference (K1/K3 and the index tests all use prepare_query itself as
// their reference, so a wrong rounding is self-consistent there). Contract: qq = clamp(floor(2 q'/step + 0.5), -112,
// 112), i.e. round-half-UP (ties toward +inf; differs from half-away only on exact negative ties). Truncation (floor
// without the +0.5) is off by one on every value with fraction >= 0.5. t = (q - lo) * (2/step) is built exactly: step
// is a power of two, t a multiple of 0.25, magnitudes small, so every float product below is exact.
static void testQueryRounding() {
    struct Case {
        float lo, step;
    };
    const int d = 32, B = sq4u::stride_for(d);
    // literal expectations (not computed by any formula): t -> qq
    static const std::pair<double, int> lit[] = {
        {0.25, 0},  {0.5, 1},   {0.75, 1},    {1.5, 2},      {2.5, 3},       {-0.25, 0},   {-0.5, 0},     {-0.75, -1},
        {-1.5, -1}, {-2.5, -2}, {111.5, 112}, {112.25, 112}, {-112.5, -112}, {300.0, 112}, {-300.0, -112}};
    for (const Case& cs : {Case{0.f, 2.f}, Case{1.25f, 0.5f}, Case{-3.f, 0.25f}}) {
        const float k = 2.f / cs.step;
        std::vector<double> ts;
        for (int m = -560; m <= 560; ++m) ts.push_back((double)m * 0.25); // -140 .. 140: ties, near ties, both clamps
        for (const auto& l : lit) ts.push_back(l.first);
        std::vector<float> lo((size_t)d, cs.lo), q((size_t)d);
        for (size_t base = 0; base < ts.size(); base += (size_t)d) {
            double t[32];
            for (int j = 0; j < d; ++j) {
                t[j] = ts[(base + (size_t)j) % ts.size()];
                q[j] = cs.lo + (float)(t[j] / (double)k);
            }
            std::vector<int8_t> qq((size_t)d), qperm((size_t)2 * B);
            int32_t qq2 = 0, want2 = 0;
            sq4u::prepare_query(q.data(), d, lo.data(), cs.step, B, qq.data(), qperm.data(), &qq2);
            for (int j = 0; j < d; ++j) {
                CHECK((double)((q[j] - cs.lo) * k) == t[j], "setup: t=%g not exact (lo=%g step=%g)", t[j],
                      (double)cs.lo, (double)cs.step);
                const int want = (int)std::min(112.0, std::max(-112.0, std::floor(t[j] + 0.5)));
                CHECK((int)qq[j] == want, "lo=%g step=%g t=%g: qq=%d, want %d", (double)cs.lo, (double)cs.step, t[j],
                      (int)qq[j], want);
                want2 += want * want;
            }
            CHECK(qq2 == want2, "qq2 %d != %d", qq2, want2);
        }
        for (const auto& [t, w] : lit) {
            std::vector<float> one((size_t)d, cs.lo + (float)(t / (double)k));
            std::vector<int8_t> qq((size_t)d), qperm((size_t)2 * B);
            int32_t qq2 = 0;
            sq4u::prepare_query(one.data(), d, lo.data(), cs.step, B, qq.data(), qperm.data(), &qq2);
            CHECK((int)qq[0] == w, "lo=%g step=%g t=%g: qq=%d, literal expectation %d", (double)cs.lo, (double)cs.step,
                  t, (int)qq[0], w);
        }
    }
}

static void testMathEquivalence() {
    const int d = 128;
    const size_t n = 2000;
    std::mt19937 rng(11);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> x(n * d);
    for (auto& v : x) v = g(rng);
    const sq4u::Codebook cb = sq4u::train(x.data(), n, d);
    const int B = sq4u::stride_for(d);
    std::vector<uint8_t> rec((size_t)B);
    std::vector<int8_t> qq((size_t)d), qperm((size_t)2 * B);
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
            const double qp = (double)q[j] - cb.lo[j];         // q' = q - lo
            const double bj = qp - (double)(xh[j] - cb.lo[j]); // q' - s*c
            direct += bj * bj;
            if (std::fabs(qp / cb.step * 2.0) <= 112.0)
                bound += (cb.step / 4.0) * (2.0 * std::fabs(bj) + cb.step / 4.0);
        }
        CHECK(std::fabs((double)got - direct) <= bound * 1.0001 + 1e-3 * direct, "it=%d got=%g direct=%g bound=%g", it,
              got, direct, bound);
    }
}

static void testDispatcher() {
#if defined(AF_EXPECT_SCALAR_ISA)
    CHECK(std::strcmp(sq4u::kernel_isa(), "scalar") == 0,
          "AF_EXPECT_SCALAR_ISA but kernel_isa()=%s (-mno-avx2 not applied?)", sq4u::kernel_isa());
#elif defined(__AVX512VNNI__) && defined(__AVX512BW__)
    CHECK(std::strcmp(sq4u::kernel_isa(), "avx512vnni") == 0, "built with AVX512VNNI but kernel_isa()=%s",
          sq4u::kernel_isa());
#elif defined(__AVX512BW__)
    CHECK(std::strcmp(sq4u::kernel_isa(), "avx512bw") == 0, "built with AVX512BW but kernel_isa()=%s",
          sq4u::kernel_isa());
#elif defined(__AVX2__)
    CHECK(std::strcmp(sq4u::kernel_isa(), "avx2") == 0,
          "built with AVX2 but kernel_isa()=%s (scalar fallback would void timings)", sq4u::kernel_isa());
#else
    CHECK(std::strcmp(sq4u::kernel_isa(), "scalar") == 0, "kernel_isa()=%s", sq4u::kernel_isa());
#endif
}

static void testS4xExact() {
    std::mt19937 rng(91);
    for (int d : {16, 32, 64, 128, 256, 768, 1024}) {
        const int B = sq4u::stride_for(d);
        std::vector<uint8_t> r0((size_t)B), r1((size_t)B), r2((size_t)B), r3((size_t)B);
        std::vector<int8_t> qq((size_t)d), qperm((size_t)2 * B);
        for (int it = 0; it < 200; ++it) {
            uint8_t* recs[4] = {r0.data(), r1.data(), r2.data(), r3.data()};
            for (int k = 0; k < 4; ++k) {
                std::fill(recs[k], recs[k] + B, uint8_t(0));
                for (int i = 0; i < d / 2; ++i) {
                    int c0 = (int)(rng() % 16), c1 = (int)(rng() % 16);
                    if (it % 7 == 0) {
                        c0 = (k & 1) ? 15 : 0;
                        c1 = (k & 2) ? 15 : 0;
                    }
                    recs[k][i] = (uint8_t)(c0 | (c1 << 4));
                }
            }
            for (int i = 0; i < d; ++i) {
                int v = (int)(rng() % 225) - 112;
                if (it % 5 == 0) v = (rng() & 1) ? 112 : -112;
                qq[i] = (int8_t)v;
            }
            sq4u::permute_query(qq.data(), d, B, qperm.data());
            int32_t qq2 = 0;
            for (int i = 0; i < d; ++i) qq2 += (int32_t)qq[i] * qq[i];
            int32_t s4[4] = {0, 0, 0, 0};
            sq4u::S4x_kernel(r0.data(), r1.data(), r2.data(), r3.data(), qperm.data(), B, s4);
            const float step = 0.01f + 0.001f * (float)(it % 11);
            for (int k = 0; k < 4; ++k) {
                const int32_t sr = sq4u::S_ref(recs[k], qq.data(), d);
                CHECK(sr == s4[k], "S4x d=%d B=%d it=%d k=%d ref=%d got=%d", d, B, it, k, sr, s4[k]);
                CHECK(bits(sq4u::dist_from_S(s4[k], qq2, step)) ==
                          bits(sq4u::dist_ref(recs[k], qq.data(), d, qq2, step)),
                      "S4x d=%d it=%d k=%d dist bits differ", d, it, k);
            }
        }
    }
}

static void testPrepareQueryExact() {
    std::mt19937 rng(313);
    for (int d : {32, 64, 128, 256, 512, 1024}) {
        const int B = sq4u::stride_for(d);
        const float step = 0.25f;
        const float k = 2.f / step;
        std::vector<float> lo((size_t)d), q((size_t)d);
        for (int j = 0; j < d; ++j) lo[j] = -3.f + 0.25f * (float)(j % 17);
        std::vector<int8_t> qq((size_t)d), qp((size_t)2 * B), qp_null((size_t)2 * B);
        std::vector<int8_t> ref_qq((size_t)d), ref_qp((size_t)2 * B, 0);
        for (int it = 0; it < 20; ++it) {
            for (int j = 0; j < d; ++j) {
                double t;
                if (it == 0) {
                    static const double edge_t[] = {-200.0, -112.5, -112.0, -2.5,  -1.5,   -0.5, 0.25,
                                                    0.5,    1.5,    2.5,    111.5, 112.25, 200.0};
                    t = edge_t[j % (sizeof(edge_t) / sizeof(edge_t[0]))];
                } else {
                    t = ((int)(rng() % 521) - 260) * 0.5;
                }
                q[j] = lo[j] + static_cast<float>(t / (double)k);
            }
            int32_t qq2 = 0, qq2_null = 0, ref_qq2 = 0;
            for (int j = 0; j < d; ++j) {
                float v = std::floor((q[j] - lo[j]) * k + 0.5f);
                v = std::min(112.f, std::max(-112.f, v));
                ref_qq[j] = static_cast<int8_t>(static_cast<int>(v));
                ref_qq2 += static_cast<int32_t>(ref_qq[j]) * ref_qq[j];
            }
            for (int o = 0; o < B;) {
#if defined(__AVX512BW__)
                const int w = (B - o >= 64) ? 64 : (B - o >= 32) ? 32 : 16;
#else
                const int w = (B - o >= 32) ? 32 : 16;
#endif
                for (int i = 0; i < w; ++i) {
                    const int e = 2 * (o + i), od = e + 1;
                    ref_qp[2 * o + i] = e < d ? ref_qq[e] : int8_t(0);
                    ref_qp[2 * o + w + i] = od < d ? ref_qq[od] : int8_t(0);
                }
                o += w;
            }
            sq4u::prepare_query(q.data(), d, lo.data(), step, B, qq.data(), qp.data(), &qq2);
            sq4u::prepare_query(q.data(), d, lo.data(), step, B, nullptr, qp_null.data(), &qq2_null);
            CHECK(qq == ref_qq, "prepare_query d=%d it=%d qq mismatch", d, it);
            CHECK(qp == ref_qp, "prepare_query d=%d it=%d qperm mismatch", d, it);
            CHECK(qp_null == ref_qp, "prepare_query(null) d=%d it=%d qperm mismatch", d, it);
            CHECK(qq2 == ref_qq2 && qq2_null == ref_qq2, "prepare_query d=%d it=%d qq2 mismatch", d, it);
        }
    }
}

int main() {
    testKernelExact();
    testS4xExact();
    testClampBoundary();
    testPrepareQueryExact();
    testTrainEncode();
    testTrainValues();
    testTrainRecall();
    testQueryRounding();
    testMathEquivalence();
    testDispatcher();
    if (g_fail) {
        std::printf("test_sq4u_kernel: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_sq4u_kernel: OK (isa=%s)\n", sq4u::kernel_isa());
    return 0;
}
#endif
