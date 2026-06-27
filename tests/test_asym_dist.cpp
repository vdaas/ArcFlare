#include "arcflare/AsymDist.h"
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <cstring>

static int failures = 0;
#define EXPECT_NEAR(a,b,eps) do { if (std::abs((double)(a)-(double)(b))>(eps)) { \
    fprintf(stderr,"FAIL %s:%d: %f not near %f\n",__FILE__,__LINE__,(double)(a),(double)(b)); ++failures; } } while(0)
#define EXPECT_TRUE(c) do { if (!(c)) { \
    fprintf(stderr,"FAIL %s:%d: false\n",__FILE__,__LINE__); ++failures; } } while(0)

static void test_tier1_adc_all_same() {
    int8_t q[128]; memset(q, 127, 128);
    uint8_t tier1[16]; memset(tier1, 0xFF, 16);
    float got = ArcFlare::tier1_adc_scalar(q, tier1);
    EXPECT_NEAR(got, 128.f * 127.f, 0.1f);
}

static void test_tier1_adc_all_neg() {
    int8_t q[128]; memset(q, 127, 128);
    uint8_t tier1[16]; memset(tier1, 0x00, 16);
    float got = ArcFlare::tier1_adc_scalar(q, tier1);
    EXPECT_NEAR(got, -128.f * 127.f, 0.1f);
}

static void test_tier1_adc_random_consistency() {
    std::mt19937 rng(42);
    int8_t q[128];
    uint8_t tier1[16];
    for (int trial = 0; trial < 100; ++trial) {
        int32_t q_sum = 0;
        for (int i = 0; i < 128; ++i) {
            q[i] = (int8_t)((rng() % 254) - 127);
            q_sum += q[i];
        }
        for (int i = 0; i < 16; ++i) tier1[i] = (uint8_t)(rng() & 0xFF);
        float scalar_val = ArcFlare::tier1_adc_scalar(q, tier1);
        // tier1_adc_fast requires precomputed q_sum = sum(q[i]) for VNNI/AVX2 paths
        float fast_val   = ArcFlare::tier1_adc_fast(q, tier1, q_sum);
        EXPECT_NEAR(scalar_val, fast_val, 2.f);
    }
}

static int32_t dot_q_sq2_scalar_ref(const int8_t* q_i8, const uint8_t* sq2, int D) {
    const int stride = (D + 3) / 4;
    int32_t dot = 0;
    for (int bi = 0; bi < stride; ++bi) {
        const uint8_t b = sq2[bi];
        const int d = bi * 4;
        dot += (int32_t)q_i8[d]   * (int)(2 * (b & 3) - 3);
        if (d + 1 < D) dot += (int32_t)q_i8[d+1] * (int)(2 * ((b>>2) & 3) - 3);
        if (d + 2 < D) dot += (int32_t)q_i8[d+2] * (int)(2 * ((b>>4) & 3) - 3);
        if (d + 3 < D) dot += (int32_t)q_i8[d+3] * (int)(2 * ((b>>6) & 3) - 3);
    }
    return dot;
}

static void test_dot_q_sq2_correctness() {
    std::mt19937 rng(12345);
    const int dims[] = {64, 128, 256, 960};
    for (int D : dims) {
        const int stride = (D + 3) / 4;
        std::vector<int8_t>  q(D);
        std::vector<uint8_t> sq2(stride);
        for (int trial = 0; trial < 20; ++trial) {
            for (auto& x : q)   x = (int8_t)((int)(rng() % 255) - 127);
            for (auto& x : sq2) x = (uint8_t)(rng() & 0xFF);

            int32_t ref  = dot_q_sq2_scalar_ref(q.data(), sq2.data(), D);
            int32_t got  = ArcFlare::dot_q_sq2(q.data(), sq2.data(), D);
            if (ref != got) {
                fprintf(stderr, "FAIL dot_q_sq2 D=%d trial=%d: ref=%d got=%d\n",
                        D, trial, ref, got);
                ++failures;
            }
        }
    }
}

static void test_tier2_nibble_lookup_scalar() {
    int8_t lut[16][16] = {};
    for (int k = 0; k < 16; ++k)
        for (int d = 0; d < 16; ++d)
            lut[k][d] = (int8_t)((k + d) % 127);
    uint8_t tier2[16] = {};
    for (int i = 0; i < 32; ++i) {
        uint8_t v = (uint8_t)(i % 16);
        if (i & 1) tier2[i>>1] = (tier2[i>>1] & 0x0F) | (uint8_t)(v << 4);
        else        tier2[i>>1] = (tier2[i>>1] & 0xF0) | v;
    }
    float got = ArcFlare::tier2_adc_scalar(lut, tier2);
    float expected = 0.f;
    for (int d = 0; d < 32; ++d) expected += lut[d % 16][d >> 1];
    EXPECT_NEAR(got, expected, 1.f);
}

static int32_t dot_q_sq4_asym_scalar_ref(const int8_t* q_i8, const uint8_t* xc, int D) {
    const int stride = (D + 1) / 2;
    int32_t dot = 0;
    for (int bi = 0; bi < stride; ++bi) {
        const int db = bi * 2;
        dot += (int32_t)(xc[bi] & 0x0F) * (int32_t)q_i8[db];
        if (db + 1 < D) dot += (int32_t)(xc[bi] >> 4) * (int32_t)q_i8[db + 1];
    }
    return dot;
}

static void test_dot_q_sq4_asym_8x_correctness() {
    std::mt19937 rng(9876);
    const int dims[] = {64, 128, 256, 960};
    for (int D : dims) {
        const int stride = (D + 1) / 2;
        std::vector<int8_t>  q(D);
        std::vector<uint8_t> xc[8];
        for (int v = 0; v < 8; ++v) xc[v].resize(stride);
        for (int trial = 0; trial < 50; ++trial) {
            int32_t q_sum = 0;
            for (auto& x : q) { x = (int8_t)((int)(rng() % 255) - 127); q_sum += x; }
            for (int v = 0; v < 8; ++v)
                for (auto& x : xc[v]) x = (uint8_t)(rng() & 0xFF);
            const uint8_t* xcs[8];
            for (int v = 0; v < 8; ++v) xcs[v] = xc[v].data();
            int32_t dots[8];
            ArcFlare::dot_q_sq4_asym_8x(q.data(), q_sum, xcs, D, dots);
            for (int v = 0; v < 8; ++v) {
                int32_t ref = dot_q_sq4_asym_scalar_ref(q.data(), xc[v].data(), D);
                if (ref != dots[v]) {
                    fprintf(stderr,
                            "FAIL dot_q_sq4_asym_8x D=%d trial=%d v=%d: ref=%d got=%d\n",
                            D, trial, v, ref, dots[v]);
                    ++failures;
                }
            }
        }
    }
}

int main() {
    test_tier1_adc_all_same();
    test_tier1_adc_all_neg();
    test_tier1_adc_random_consistency();
    test_tier2_nibble_lookup_scalar();
    test_dot_q_sq2_correctness();
    test_dot_q_sq4_asym_8x_correctness();
#if defined(__AVX512VNNI__)
    printf("  [AVX512VNNI path active]\n");
#elif defined(__AVX2__)
    printf("  [AVX2 path active]\n");
#else
    printf("  [scalar path active]\n");
#endif
    if (failures == 0) { printf("OK (6 tests)\n"); return 0; }
    fprintf(stderr, "%d test(s) FAILED\n", failures); return 1;
}
