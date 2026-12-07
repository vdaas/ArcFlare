// tests/arcflare/test_l2_fp16.cpp — fp32-query vs fp16-stored squared-L2 distance.
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/VectorRecord.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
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
    // --- l2_sq_f32_fp16_early_exit ---
    for (int D : {512, 784, 960, 1024}) {
        std::vector<float> q(D);
        for (int i = 0; i < D; ++i) q[i] = U(rng);
        constexpr int N_VEC = 128;
        constexpr int K_TOP = 10;
        std::vector<uint16_t> db(static_cast<size_t>(N_VEC) * D);
        std::vector<float> exact_d(N_VEC);
        std::vector<int> exact_ord(N_VEC);
        for (int v = 0; v < N_VEC; ++v) {
            uint16_t* row = db.data() + static_cast<size_t>(v) * D;
            for (int i = 0; i < D; ++i) row[i] = float_to_fp16(U(rng));
            exact_d[v] = l2_sq_f32_fp16(q.data(), row, D);
            exact_ord[v] = v;
        }
        // Parity when dist <= thresh
        const float full0 = exact_d[0];
        const float pass0 = l2_sq_f32_fp16_early_exit(q.data(), db.data(), D, full0 + 1.0f);
        CHECK_REL(std::fabs(pass0 - full0) / (full0 + 1e-9f), "early_exit mismatch when dist <= thresh");
        // Early prune when thresh is smaller than prefix sum
        const float prefix128 = l2_sq_f32_fp16(q.data(), db.data(), 128);
        const float pruned0 = l2_sq_f32_fp16_early_exit(q.data(), db.data(), D, prefix128 * 0.5f);
        if (!(pruned0 > prefix128 * 0.5f)) {
            ++g_fail;
            std::fprintf(stderr, "  FAIL early_exit D=%d: expected pruned > thresh, got %g\n", D, pruned0);
        }
        // Exact top-k=10 parity using running k-th best threshold
        std::sort(exact_ord.begin(), exact_ord.end(), [&](int a, int b) {
            return (exact_d[a] != exact_d[b]) ? (exact_d[a] < exact_d[b]) : (a < b);
        });
        std::vector<std::pair<float, int>> heap;
        heap.reserve(K_TOP + 1);
        float thresh = std::numeric_limits<float>::infinity();
        for (int v = 0; v < N_VEC; ++v) {
            const float d = l2_sq_f32_fp16_early_exit(q.data(), db.data() + static_cast<size_t>(v) * D, D, thresh);
            if (d <= thresh || static_cast<int>(heap.size()) < K_TOP) {
                heap.emplace_back(d, v);
                std::sort(heap.begin(), heap.end());
                if (static_cast<int>(heap.size()) > K_TOP) heap.pop_back();
                if (static_cast<int>(heap.size()) == K_TOP) thresh = heap.back().first;
            }
        }
        for (int i = 0; i < K_TOP; ++i) {
            if (heap[i].second != exact_ord[i]) {
                ++g_fail;
                std::fprintf(stderr, "  FAIL early_exit top-%d D=%d rank %d: got id=%d (%.6f) exp id=%d (%.6f)\n",
                             K_TOP, D, i, heap[i].second, heap[i].first, exact_ord[i], exact_d[exact_ord[i]]);
            }
        }
    }
    // --- l2_sq_u8_s8 / 4x / 8x exact [0, 255] parity vs double ---
    for (int D : {64, 128, 256, 784}) {
        const int d_pad = (D + 63) & ~63;
        std::vector<float> qf(D);
        std::vector<uint8_t> q_u8(d_pad, 0);
        std::vector<std::vector<int8_t>> xs(8, std::vector<int8_t>(d_pad, 0));
        int32_t x_nsq[8] = {};
        double exp[8] = {};
        std::uniform_int_distribution<int> U8(0, 255);
        for (int i = 0; i < D; ++i) qf[i] = static_cast<float>(U8(rng));
        int32_t q_nsq = 0, q_sum128 = 0;
        if (!try_quantize_query_u8_exact(qf.data(), D, d_pad, q_u8.data(), &q_nsq, &q_sum128)) {
            ++g_fail;
            std::fprintf(stderr, "  FAIL D=%d: try_quantize_query_u8_exact rejected exact ints\n", D);
        }
        for (int v = 0; v < 8; ++v) {
            for (int i = 0; i < D; ++i) {
                int xv = (v == 0) ? 0 : (v == 1) ? 255 : (v == 2) ? ((i & 1) ? 255 : 0) : U8(rng);
                if (v == 0) qf[i] = 255.f;  // also include max-diff vector on v==0 check below
                xs[v][i] = static_cast<int8_t>(xv - 128);
                x_nsq[v] += xv * xv;
                const double d = static_cast<double>(q_u8[i]) - static_cast<double>(xv);
                exp[v] += d * d;
            }
            const float ref = static_cast<float>(exp[v]);
            const float got1 = l2_sq_u8_s8(q_u8.data(), q_nsq, q_sum128, xs[v].data(), x_nsq[v], d_pad);
            if (got1 != ref) {
                ++g_fail;
                std::fprintf(stderr, "  FAIL u8_s8 1x D=%d v=%d: got=%.9g ref=%.9g\n", D, v, got1, ref);
            }
        }
        // Reset qf check (note loop above only wrote qf when v==0 after quantize, re-verify max case):
        {
            std::vector<float> qmax(D, 255.f), qbad(D, 12.5f);
            std::vector<uint8_t> qu_max(d_pad, 0), qu_bad(d_pad, 0);
            int32_t qm_nsq = 0, qm_sum = 0, qb_nsq = 0, qb_sum = 0;
            if (!try_quantize_query_u8_exact(qmax.data(), D, d_pad, qu_max.data(), &qm_nsq, &qm_sum) ||
                try_quantize_query_u8_exact(qbad.data(), D, d_pad, qu_bad.data(), &qb_nsq, &qb_sum)) {
                ++g_fail;
                std::fprintf(stderr, "  FAIL u8_s8 D=%d edge check\n", D);
            }
            const float gmax = l2_sq_u8_s8(qu_max.data(), qm_nsq, qm_sum, xs[0].data(), x_nsq[0], d_pad);
            const float rmax = static_cast<float>(static_cast<double>(D) * 255.0 * 255.0);
            if (gmax != rmax) {
                ++g_fail;
                std::fprintf(stderr, "  FAIL u8_s8 all-255 vs all-0 D=%d: got=%.9g ref=%.9g\n", D, gmax, rmax);
            }
        }
        float got4[4] = {};
        l2_sq_u8_s8_4x(q_u8.data(), q_nsq, q_sum128,
                        xs[0].data(), xs[1].data(), xs[2].data(), xs[3].data(), x_nsq, d_pad, got4);
        for (int v = 0; v < 4; ++v) {
            if (got4[v] != static_cast<float>(exp[v])) {
                ++g_fail;
                std::fprintf(stderr, "  FAIL u8_s8 4x D=%d v=%d: got=%.9g ref=%.9g\n", D, v, got4[v], static_cast<float>(exp[v]));
            }
        }
        const int8_t* x8[8] = {xs[0].data(), xs[1].data(), xs[2].data(), xs[3].data(),
                               xs[4].data(), xs[5].data(), xs[6].data(), xs[7].data()};
        float got8[8] = {};
        l2_sq_u8_s8_8x(q_u8.data(), q_nsq, q_sum128, x8, x_nsq, d_pad, got8);
        for (int v = 0; v < 8; ++v) {
            if (got8[v] != static_cast<float>(exp[v])) {
                ++g_fail;
                std::fprintf(stderr, "  FAIL u8_s8 8x D=%d v=%d: got=%.9g ref=%.9g\n", D, v, got8[v], static_cast<float>(exp[v]));
            }
        }
    }
    if (g_fail) { std::fprintf(stderr, "test_l2_fp16: FAIL (%d mismatches)\n", g_fail); return 1; }
    printf("test_l2_fp16: PASS\n"); return 0;
}
