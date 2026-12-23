#include "arcflare/SRHT.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include <numeric>
#include <random>

static int failures = 0;
#define EXPECT_NEAR(a, b, eps)                                                                                         \
    do {                                                                                                               \
        if (std::abs((double)(a) - (double)(b)) > (eps)) {                                                             \
            fprintf(stderr, "FAIL %s:%d: %f not near %f\n", __FILE__, __LINE__, (double)(a), (double)(b));             \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)
#define EXPECT_TRUE(c)                                                                                                 \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            fprintf(stderr, "FAIL %s:%d: false\n", __FILE__, __LINE__);                                                \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

static void test_norm_preservation_d(int D) {
    ArcFlare::SRHT srht(D, 42);
    std::mt19937 rng(1234);
    std::normal_distribution<float> dist(0.f, 1.f);
    for (int trial = 0; trial < 10; ++trial) {
        std::vector<float> x(D);
        for (auto& v : x) v = dist(rng);
        double norm_before = 0;
        for (float v : x) norm_before += v * v;
        norm_before = std::sqrt(norm_before);
        std::vector<float> y(D);
        srht.apply(x.data(), y.data());
        double norm_after = 0;
        for (float v : y) norm_after += v * v;
        norm_after = std::sqrt(norm_after);
        EXPECT_NEAR(norm_after, norm_before, norm_before * 0.001);
    }
}

static void test_norm_preservation() {
    test_norm_preservation_d(128);
}
static void test_norm_preservation_d256() {
    test_norm_preservation_d(256);
}
static void test_norm_preservation_d512() {
    test_norm_preservation_d(512);
}
static void test_norm_preservation_d1024() {
    test_norm_preservation_d(1024);
}

static void test_deterministic_with_same_seed_d(int D) {
    ArcFlare::SRHT a(D, 99), b(D, 99);
    std::vector<float> x(D, 1.0f), ya(D), yb(D);
    a.apply(x.data(), ya.data());
    b.apply(x.data(), yb.data());
    for (int i = 0; i < D; ++i) EXPECT_NEAR(ya[i], yb[i], 1e-6f);
}

static void test_deterministic_with_same_seed() {
    test_deterministic_with_same_seed_d(128);
}
static void test_deterministic_with_same_seed_d256() {
    test_deterministic_with_same_seed_d(256);
}
static void test_deterministic_with_same_seed_d512() {
    test_deterministic_with_same_seed_d(512);
}
static void test_deterministic_with_same_seed_d1024() {
    test_deterministic_with_same_seed_d(1024);
}

static void test_d1024_exact_vs_scalar() {
    const int D = 1024;
    ArcFlare::SRHT srht(D, 42);
    const auto& diag = srht.diag();
    const float inv_sqrt_d = 1.f / std::sqrt(static_cast<float>(D));
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.f, 1.f);
    for (int trial = 0; trial < 16; ++trial) {
        std::vector<float> x(D), y(D), ref(D);
        for (int i = 0; i < D; ++i) {
            x[i] = dist(rng);
            ref[i] = diag[i] * x[i];
        }
        for (int len = D >> 1; len >= 1; len >>= 1) {
            for (int i = 0; i < D; i += len << 1) {
                for (int j = 0; j < len; ++j) {
                    const float a = ref[i + j];
                    const float b = ref[i + j + len];
                    ref[i + j] = a + b;
                    ref[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < D; ++i) ref[i] *= inv_sqrt_d;
        srht.apply(x.data(), y.data());
        double max_err = 0.0;
        for (int i = 0; i < D; ++i) max_err = std::max(max_err, static_cast<double>(std::abs(y[i] - ref[i])));
        EXPECT_TRUE(max_err < 1e-4);
    }
}

static void test_different_seeds_differ() {
    const int D = 128;
    ArcFlare::SRHT a(D, 1), b(D, 2);
    std::vector<float> x(D, 1.0f), ya(D), yb(D);
    a.apply(x.data(), ya.data());
    b.apply(x.data(), yb.data());
    int matches = 0;
    for (int i = 0; i < D; ++i)
        if (std::abs(ya[i] - yb[i]) < 1e-6f) ++matches;
    EXPECT_TRUE(matches < D);
}

static void test_walshhadamard_d4() {
    // For D=4, WHT of [1,0,0,0] should be [1,1,1,1]/2
    const int D = 4;
    ArcFlare::SRHT srht(D, 0);
    std::vector<float> x = {1.f, 0.f, 0.f, 0.f};
    std::vector<float> y(D);
    srht.apply_hadamard_only(x.data(), y.data());
    for (int i = 0; i < D; ++i) EXPECT_NEAR(y[i], 0.5f, 1e-5f);
}

static void test_paley12_vs_reference(int D) {
    ArcFlare::SRHT srht(D, 2025 + D);
    const auto& diag = srht.diag();
    const int B = D / 12;
    const float inv_sqrt_d = 1.f / std::sqrt(static_cast<float>(D));

    // Build reference Paley-12 matrix H12.
    float H12[12][12]{};
    for (int i = 0; i < 12; ++i) {
        H12[0][i] = 1.0f;
        H12[i][0] = 1.0f;
    }
    auto is_qr = [](int d) -> bool { return d == 1 || d == 3 || d == 4 || d == 5 || d == 9; };
    for (int r = 1; r < 12; ++r) {
        for (int c = 1; c < 12; ++c) {
            if (r == c) {
                H12[r][c] = -1.0f;
            } else {
                const int diff = ((r - c) % 11 + 11) % 11;
                H12[r][c] = is_qr(diff) ? 1.0f : -1.0f;
            }
        }
    }

    auto ref_paley12 = [&](const std::vector<float>& x, bool with_diag) -> std::vector<float> {
        std::vector<float> buf(D), out(D);
        for (int i = 0; i < D; ++i) buf[i] = (with_diag ? diag[i] : 1.0f) * inv_sqrt_d * x[i];
        for (int blk = 0; blk < 12; ++blk) {
            float* p = buf.data() + static_cast<size_t>(blk) * B;
            for (int len = B >> 1; len >= 1; len >>= 1) {
                for (int i = 0; i < B; i += len << 1) {
                    for (int j = 0; j < len; ++j) {
                        const float a = p[i + j];
                        const float b = p[i + j + len];
                        p[i + j] = a + b;
                        p[i + j + len] = a - b;
                    }
                }
            }
        }
        for (int j = 0; j < B; ++j) {
            for (int r = 0; r < 12; ++r) {
                float acc = 0.0f;
                for (int c = 0; c < 12; ++c) acc += H12[r][c] * buf[static_cast<size_t>(c) * B + j];
                out[static_cast<size_t>(r) * B + j] = acc;
            }
        }
        return out;
    };

    std::mt19937 rng(900 + D);
    std::normal_distribution<float> dist(0.f, 1.f);
    for (int trial = 0; trial < 16; ++trial) {
        std::vector<float> x(D), y(D), yh(D);
        for (int i = 0; i < D; ++i) x[i] = dist(rng);
        const std::vector<float> ref = ref_paley12(x, true);
        const std::vector<float> ref_h = ref_paley12(x, false);
        srht.apply(x.data(), y.data());
        srht.apply_hadamard_only(x.data(), yh.data());
        double max_err = 0.0, max_err_h = 0.0;
        double norm_in = 0.0, norm_out = 0.0;
        for (int i = 0; i < D; ++i) {
            max_err = std::max(max_err, static_cast<double>(std::abs(y[i] - ref[i])));
            max_err_h = std::max(max_err_h, static_cast<double>(std::abs(yh[i] - ref_h[i])));
            norm_in += static_cast<double>(x[i]) * x[i];
            norm_out += static_cast<double>(y[i]) * y[i];
        }
        EXPECT_TRUE(max_err < 1e-4);
        EXPECT_TRUE(max_err_h < 1e-4);
        EXPECT_NEAR(std::sqrt(norm_out), std::sqrt(norm_in), std::sqrt(norm_in) * 0.001);
    }
}

int main() {
    test_norm_preservation();
    test_norm_preservation_d256();
    test_norm_preservation_d512();
    test_norm_preservation_d1024();
    test_deterministic_with_same_seed();
    test_deterministic_with_same_seed_d256();
    test_deterministic_with_same_seed_d512();
    test_deterministic_with_same_seed_d1024();
    test_d1024_exact_vs_scalar();
    test_different_seeds_differ();
    test_walshhadamard_d4();
    test_paley12_vs_reference(384);  // B=32
    test_paley12_vs_reference(768);  // B=64
    test_paley12_vs_reference(3072); // B=256
    if (failures == 0) {
        printf("OK (14 tests)\n");
        return 0;
    }
    fprintf(stderr, "%d test(s) FAILED\n", failures);
    return 1;
}
