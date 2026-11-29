// tests/arcflare/test_l2_fp16.cpp — fp32-query vs fp16-stored squared-L2 distance.
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/VectorRecord.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace ArcFlare;
// The assert macro is compiled away under -DNDEBUG (Release), so failures are counted explicitly.
static int g_fail = 0;
#define CHECK_REL(rel, what)                                                            \
    do {                                                                                \
        if (!((rel) < 1e-4f)) {                                                         \
            ++g_fail;                                                                   \
            std::fprintf(stderr, "  FAIL %s:%d: %s (rel=%.2e)\n", __FILE__, __LINE__, what, (double)(rel)); \
        }                                                                               \
    } while (0)
int main() {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    // --- l2_sq_f32_fp16 scalar ---
    for (int D : {1, 7, 13, 64, 65, 128, 256, 784, 960, 1024}) {
        std::vector<float> a(D), b(D); std::vector<uint16_t> bh(D);
        for (int i = 0; i < D; ++i){ a[i]=U(rng); b[i]=U(rng); bh[i]=float_to_fp16(b[i]); }
        float ref = 0.f;
        for (int i = 0; i < D; ++i){ float d=a[i]-fp16_to_float(bh[i]); ref+=d*d; }
        float got = l2_sq_f32_fp16(a.data(), bh.data(), D);
        float rel = std::fabs(got-ref)/(ref+1e-9f);
        printf("l2_sq D=%4d ref=%.6f got=%.6f rel=%.2e\n", D, ref, got, rel);
        CHECK_REL(rel, "l2_sq_f32_fp16 mismatch vs scalar reference");
    }
    // --- l2_sq_f32_fp16_4x & 8x ---
    for (int D : {64, 65, 128, 256, 960}) {
        std::vector<float> q(D);
        std::vector<std::vector<uint16_t>> xh(8, std::vector<uint16_t>(D));
        for (int i = 0; i < D; ++i) q[i] = U(rng);
        for (int v = 0; v < 8; ++v)
            for (int i = 0; i < D; ++i) xh[v][i] = float_to_fp16(U(rng));
        float ref[8];
        for (int v = 0; v < 8; ++v)
            ref[v] = l2_sq_f32_fp16(q.data(), xh[v].data(), D);
        float got4[4];
        l2_sq_f32_fp16_4x(q.data(), xh[0].data(), xh[1].data(), xh[2].data(), xh[3].data(), D, got4);
        for (int v = 0; v < 4; ++v) {
            float rel = std::fabs(got4[v]-ref[v])/(ref[v]+1e-9f);
            CHECK_REL(rel, "l2_sq_f32_fp16_4x mismatch vs scalar reference");
        }
        float got[8];
        l2_sq_f32_fp16_8x(q.data(),
                           xh[0].data(), xh[1].data(), xh[2].data(), xh[3].data(),
                           xh[4].data(), xh[5].data(), xh[6].data(), xh[7].data(),
                           D, got);
        for (int v = 0; v < 8; ++v) {
            float rel = std::fabs(got[v]-ref[v])/(ref[v]+1e-9f);
            printf("l2_sq_8x D=%4d v=%d ref=%.6f got=%.6f rel=%.2e\n", D, v, ref[v], got[v], rel);
            CHECK_REL(rel, "l2_sq_f32_fp16_8x mismatch vs scalar reference");
        }
    }
    // --- ip_f32_fp16, ip_f32_fp16_4x, ip_f32_fp16_8x ---
    for (int D : {1, 7, 13, 25, 64, 65, 128, 256, 784, 960}) {
        std::vector<float> q(D);
        std::vector<std::vector<uint16_t>> xh(8, std::vector<uint16_t>(D));
        for (int i = 0; i < D; ++i) q[i] = U(rng);
        for (int v = 0; v < 8; ++v)
            for (int i = 0; i < D; ++i) xh[v][i] = float_to_fp16(U(rng));
        float ref[8], abs_sum[8];
        for (int v = 0; v < 8; ++v) {
            double s = 0.0, as = 0.0;
            for (int i = 0; i < D; ++i) {
                double prod = (double)q[i] * (double)fp16_to_float(xh[v][i]);
                s += prod;
                as += std::fabs(prod);
            }
            ref[v] = (float)s;
            abs_sum[v] = (float)as + 1e-6f;
            float got1 = ip_f32_fp16(q.data(), xh[v].data(), D);
            float rel1 = std::fabs(got1 - ref[v]) / abs_sum[v];
            CHECK_REL(rel1, "ip_f32_fp16 mismatch vs scalar reference");
        }
        float got4[4];
        ip_f32_fp16_4x(q.data(), xh[0].data(), xh[1].data(), xh[2].data(), xh[3].data(), D, got4);
        for (int v = 0; v < 4; ++v) {
            float rel = std::fabs(got4[v] - ref[v]) / abs_sum[v];
            CHECK_REL(rel, "ip_f32_fp16_4x mismatch vs scalar reference");
        }
        float got[8];
        ip_f32_fp16_8x(q.data(),
                       xh[0].data(), xh[1].data(), xh[2].data(), xh[3].data(),
                       xh[4].data(), xh[5].data(), xh[6].data(), xh[7].data(),
                       D, got);
        for (int v = 0; v < 8; ++v) {
            float rel = std::fabs(got[v] - ref[v]) / abs_sum[v];
            printf("ip_8x     D=%4d v=%d ref=%.6f got=%.6f rel=%.2e\n", D, v, ref[v], got[v], rel);
            CHECK_REL(rel, "ip_f32_fp16_8x mismatch vs scalar reference");
        }
    }
    // --- l2_sq_f32_fp16_prog ---
    for (int D : {64, 128, 256, 784, 960}) {
        std::vector<float> a(D), b(D);
        std::vector<uint16_t> bh(D);
        for (int i = 0; i < D; ++i) {
            a[i] = U(rng);
            b[i] = U(rng);
            bh[i] = float_to_fp16(b[i]);
        }
        const float full = l2_sq_f32_fp16(a.data(), bh.data(), D);
        const float pass = l2_sq_f32_fp16_prog(a.data(), bh.data(), D, full + 1.0f);
        const float rel  = std::fabs(pass - full) / (full + 1e-9f);
        CHECK_REL(rel, "l2_sq_f32_fp16_prog mismatch when dist <= thresh");
        // Prefix > thresh: first 64 dims sum <= small_thr forces early-exit FLT_MAX when D > 64.
        if (D > 64) {
            const float prefix64 = l2_sq_f32_fp16(a.data(), bh.data(), 64);
            const float pruned = l2_sq_f32_fp16_prog(a.data(), bh.data(), D, prefix64 * 0.5f);
            if (pruned != std::numeric_limits<float>::max()) {
                ++g_fail;
                std::fprintf(stderr, "  FAIL D=%d: expected FLT_MAX for tiny threshold, got %g\n", D, pruned);
            }
        }
    }
    if (g_fail) { std::fprintf(stderr, "test_l2_fp16: FAIL (%d mismatches)\n", g_fail); return 1; }
    printf("test_l2_fp16: PASS\n"); return 0;
}
