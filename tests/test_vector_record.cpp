// tests/arcflare/test_vector_record.cpp
#include "arcflare/VectorRecord.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#if defined(__F16C__)
#include <immintrin.h>
#endif

static int failures = 0;
#define EXPECT_EQ(a, b)                                                                                                \
    do {                                                                                                               \
        if ((a) != (b)) {                                                                                              \
            fprintf(stderr, "FAIL %s:%d: %lld != %lld\n", __FILE__, __LINE__, (long long)(a), (long long)(b));         \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)
#define EXPECT_NEAR(a, b, eps)                                                                                         \
    do {                                                                                                               \
        if (std::abs((double)(a) - (double)(b)) > (eps)) {                                                             \
            fprintf(stderr, "FAIL %s:%d: %f not near %f (eps=%f)\n", __FILE__, __LINE__, (double)(a), (double)(b),     \
                    (double)(eps));                                                                                    \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)
#define EXPECT_TRUE(c)                                                                                                 \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            fprintf(stderr, "FAIL %s:%d: condition false\n", __FILE__, __LINE__);                                      \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

static void test_fp16_roundtrip() {
    float values[] = {0.0f, 1.0f, -1.0f, 3.14159f, 100.0f, -100.0f, 0.001f};
    for (float v : values) {
        uint16_t h = ArcFlare::float_to_fp16(v);
        float back = ArcFlare::fp16_to_float(h);
        float rel_err = (v != 0.0f) ? std::abs(back - v) / std::abs(v) : std::abs(back);
        EXPECT_TRUE(rel_err < 0.005f);
    }
}

static void test_fp16_special() {
    EXPECT_EQ(ArcFlare::float_to_fp16(0.0f), 0);
    EXPECT_NEAR(ArcFlare::fp16_to_float(0), 0.0f, 1e-6f);
}

// Exhaustive fp16 -> fp32 decode check over all 65536 bit patterns against an
// independent reference: F16C hardware (_cvtsh_ss) when compiled with it, otherwise the
// IEEE-754 binary16 definition (subnormal = mant * 2^-24, normal = (1024+mant) * 2^(exp-25)).
// NaN: only NaN-ness is required. Everything else must be bit-identical (incl. +-0, +-inf).
static void test_fp16_decode_all_patterns() {
    int bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const float got = ArcFlare::fp16_to_float((uint16_t)h);
        const uint32_t exp16 = (h >> 10) & 0x1F, mant = h & 0x3FF;
        const bool is_nan = (exp16 == 31 && mant != 0);
#if defined(__F16C__)
        const float ref = _cvtsh_ss((unsigned short)h);
#else
        float ref;
        if (exp16 == 31)
            ref = mant ? NAN : INFINITY;
        else if (exp16 == 0)
            ref = std::ldexp((float)mant, -24);
        else
            ref = std::ldexp((float)(1024 + mant), (int)exp16 - 25);
        if (h & 0x8000) ref = -ref;
#endif
        const bool ok = is_nan ? std::isnan(got) : (std::memcmp(&got, &ref, sizeof got) == 0);
        if (!ok && bad++ < 5) fprintf(stderr, "  fp16 0x%04x: got %a expected %a\n", h, (double)got, (double)ref);
    }
    if (bad) fprintf(stderr, "  %d / 65536 fp16 patterns decoded incorrectly\n", bad);
    EXPECT_EQ(bad, 0);
}

// Encoder(decoder(h)) == h for every non-NaN half: zero, subnormals, normals, inf.
static void test_fp16_encode_decode_roundtrip_exact() {
    int bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const uint32_t exp16 = (h >> 10) & 0x1F, mant = h & 0x3FF;
        if (exp16 == 31 && mant != 0) continue; // NaN
        if (ArcFlare::float_to_fp16(ArcFlare::fp16_to_float((uint16_t)h)) != (uint16_t)h) ++bad;
    }
    EXPECT_EQ(bad, 0);
}

int main() {
    test_fp16_roundtrip();
    test_fp16_special();
    test_fp16_decode_all_patterns();
    test_fp16_encode_decode_roundtrip_exact();
    if (failures == 0) {
        printf("OK (4 tests)\n");
        return 0;
    }
    fprintf(stderr, "%d test(s) FAILED\n", failures);
    return 1;
}
