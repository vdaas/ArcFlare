#include "arcflare/RaBitQ.hpp"

#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using namespace ArcFlare::rabitq;

static void test_rabitq_fastscan_and_bounds() {
#ifdef AF_EXPECT_SCALAR_ISA
    assert(std::strcmp(kernel_isa(), "scalar") == 0);
#endif
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);

    for (int bits : {1, 2}) {
        for (int D : {32, 64, 128, 784, 1024}) {
            const int cb = (bits == 1) ? ((D + 7) / 8) : ((D + 3) / 4);
            std::vector<float> centroid(D, 0.f);
            std::vector<std::vector<float>> vecs(32, std::vector<float>(D));
            for (int i = 0; i < 32; ++i)
                for (int d = 0; d < D; ++d) {
                    vecs[i][d] = nd(rng);
                    centroid[d] += vecs[i][d] / 32.0f;
                }

            MutableSymBlock32 blk;
            blk.init(D, bits);
            std::vector<std::vector<uint8_t>> codes(32, std::vector<uint8_t>(cb));
            std::vector<QuantMeta> metas(32);
            for (int i = 0; i < 32; ++i) {
                encode_vector(vecs[i].data(), centroid.data(), D, bits, codes[i].data(), metas[i]);
                blk.insertSlot(i, static_cast<uint32_t>(i), codes[i].data(), metas[i]);
            }

            std::vector<float> q(D);
            for (int d = 0; d < D; ++d) q[d] = nd(rng);
            QueryPrep qp;
            prepare_query(q.data(), centroid.data(), D, bits, qp);

            alignas(32) float est32[32], lb32[32];
            blk.score32(qp, est32, lb32);

            for (int i = 0; i < 32; ++i) {
                float exact_l2 = 0.0f;
                for (int d = 0; d < D; ++d) {
                    const float diff = q[d] - vecs[i][d];
                    exact_l2 += diff * diff;
                }
                float single_est = 0.f, single_lb = 0.f;
                dist_single(codes[i].data(), metas[i], qp, single_est, single_lb);
                // FastScan 8-bit LUT vs exact dist_single should agree closely
                assert(std::fabs(est32[i] - single_est) <= 0.08f * (1.0f + std::fabs(single_est)));
                // Cauchy-Schwarz lower bound soundness: lb <= exact + fp_eps
                assert(single_lb <= exact_l2 + 1e-2f);
            }

            // O(1) removeSlot test
            blk.removeSlot(5);
            blk.score32(qp, est32, lb32);
            assert(est32[5] == std::numeric_limits<float>::max());
        }
    }
    printf("[test_phase3_kernel] RaBitQ 1/2-bit FastScan + bounds ok (isa=%s)\n", kernel_isa());
}

static void test_pdx_block32_high_d() {
    const int D = 1024;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.f, 1.f);
    PdxBlock32 blk;
    blk.init(D);
    std::vector<std::vector<float>> vecs(32, std::vector<float>(D));
    for (int i = 0; i < 32; ++i) {
        for (int d = 0; d < D; ++d) vecs[i][d] = nd(rng);
        blk.setVec(i, static_cast<uint32_t>(i), vecs[i].data());
    }
    // Make slot 7 very close to query
    std::vector<float> q(D);
    for (int d = 0; d < D; ++d) {
        q[d] = nd(rng);
        vecs[7][d] = q[d] + 0.01f;
    }
    blk.setVec(7, 7u, vecs[7].data());

    alignas(64) float out32[32];
    const uint32_t surv = blk.scoreEarlyExit(q.data(), 1.0f, out32);
    assert((surv & (1u << 7)) != 0);
    float ref7 = 0.0f;
    for (int d = 0; d < D; ++d) {
        const float diff = q[d] - vecs[7][d];
        ref7 += diff * diff;
    }
    assert(std::fabs(out32[7] - ref7) <= 1e-3f);
    printf("[test_phase3_kernel] PdxBlock32 D=1024 early-exit ok\n");
}

int main() {
    test_rabitq_fastscan_and_bounds();
    test_pdx_block32_high_d();
    return 0;
}
