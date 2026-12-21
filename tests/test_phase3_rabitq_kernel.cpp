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
                (void)exact_l2;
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
    (void)surv;
    float ref7 = 0.0f;
    for (int d = 0; d < D; ++d) {
        const float diff = q[d] - vecs[7][d];
        ref7 += diff * diff;
    }
    assert(std::fabs(out32[7] - ref7) <= 1e-3f);
    (void)ref7;
    printf("[test_phase3_kernel] PdxBlock32 D=1024 early-exit ok\n");
}

static void test_block_orthogonal_and_inline_1b_and_ex4b() {
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.f, 1.f);

    // 1. BlockOrthogonalTransform preserves norms and inner products across D (multiple of 64)
    for (int D : {128, 384, 768, 960, 1536}) {
        BlockOrthogonalTransform tr;
        tr.init(D);
        assert(tr.d_pad == ((D + 63) & ~63));
        std::vector<float> x(D), y(D), qx(tr.d_pad), qy(tr.d_pad);
        double nx = 0.0, ny = 0.0, ip = 0.0;
        for (int d = 0; d < D; ++d) {
            x[d] = nd(rng);
            y[d] = nd(rng);
            nx += static_cast<double>(x[d]) * x[d];
            ny += static_cast<double>(y[d]) * y[d];
            ip += static_cast<double>(x[d]) * y[d];
        }
        tr.apply(x.data(), D, qx.data());
        tr.apply(y.data(), D, qy.data());
        double qnx = 0.0, qny = 0.0, qip = 0.0;
        for (int d = 0; d < tr.d_pad; ++d) {
            qnx += static_cast<double>(qx[d]) * qx[d];
            qny += static_cast<double>(qy[d]) * qy[d];
            qip += static_cast<double>(qx[d]) * qy[d];
        }
        assert(std::fabs(qnx - nx) <= 1e-2 * std::max(1.0, nx));
        assert(std::fabs(qny - ny) <= 1e-2 * std::max(1.0, ny));
        assert(std::fabs(qip - ip) <= 1e-2 * std::max(1.0, std::sqrt(nx * ny)));
        (void)nx;
        (void)ny;
        (void)ip;
        (void)qnx;
        (void)qny;
        (void)qip;
    }

    // 2. Inline 1-bit & ExRaBitQ 4-bit kernel parity, Cauchy-Schwarz bounds, and correlation
    for (int D : {384, 768, 1536}) {
        BlockOrthogonalTransform tr;
        tr.init(D);
        const int d_pad = tr.d_pad;
        const size_t rb1 = rec_bytes_1b(d_pad);
        const size_t rb4 = rec_bytes_ex4b(d_pad);

        std::vector<float> centroid(d_pad, 0.f);
        std::vector<std::vector<float>> raw(16, std::vector<float>(D));
        std::vector<std::vector<float>> rot(16, std::vector<float>(d_pad));
        for (int i = 0; i < 16; ++i) {
            for (int d = 0; d < D; ++d) raw[i][d] = nd(rng);
            tr.apply(raw[i].data(), D, rot[i].data());
            for (int d = 0; d < d_pad; ++d) centroid[d] += rot[i][d] / 16.0f;
        }

        std::vector<uint8_t, ArcFlare::AlignedAlloc<uint8_t, 64>> recs1(16 * rb1);
        std::vector<uint8_t, ArcFlare::AlignedAlloc<uint8_t, 64>> recs4(16 * rb4);
        for (int i = 0; i < 16; ++i) {
            encode_vector_ex4b(rot[i].data(), centroid.data(), d_pad, recs1.data() + static_cast<size_t>(i) * rb1,
                               recs4.data() + static_cast<size_t>(i) * rb4);
        }

        std::vector<float> q(D), q_rot(d_pad);
        for (int d = 0; d < D; ++d) q[d] = nd(rng);
        tr.apply(q.data(), D, q_rot.data());

        QueryPrep1b qp1;
        prepare_query_1b(q_rot.data(), centroid.data(), d_pad, qp1);
        QueryPrep4b qp4;
        prepare_query_4b(q_rot.data(), centroid.data(), d_pad, qp4);

        for (int b = 0; b < 16; b += 4) {
            float est4[4], lb4[4];
            score4x_inline_1b(recs1.data() + static_cast<size_t>(b) * rb1,
                              recs1.data() + static_cast<size_t>(b + 1) * rb1,
                              recs1.data() + static_cast<size_t>(b + 2) * rb1,
                              recs1.data() + static_cast<size_t>(b + 3) * rb1, qp1, 0.0f, est4, lb4);
            for (int s = 0; s < 4; ++s) {
                const int idx = b + s;
                float s_est = 0.f, s_lb = 0.f;
                score1x_inline_1b(recs1.data() + static_cast<size_t>(idx) * rb1, qp1, 0.0f, s_est, s_lb);
                assert(std::fabs(est4[s] - s_est) <= 1e-4f);
                assert(std::fabs(lb4[s] - s_lb) <= 1e-4f);

                double exact_l2 = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double diff = q[d] - raw[idx][d];
                    exact_l2 += diff * diff;
                }
                // Exact Cauchy-Schwarz lower bound with c_err <= 0 must never exceed exact L2^2
                assert(s_lb <= exact_l2 + 1e-1f);
                (void)exact_l2;

                // ExRaBitQ 4-bit should closely track exact L2^2
                float e4 = 0.f, l4 = 0.f;
                score1x_ex4b(recs4.data() + static_cast<size_t>(idx) * rb4, qp4, 2.1f, e4, l4);
                assert(std::fabs(e4 - static_cast<float>(exact_l2)) <= 0.12f * static_cast<float>(exact_l2));
            }
        }
    }
    printf("[test_phase3_kernel] BlockOrthogonalTransform + Inline1b + Ex4b ok (isa=%s)\n", kernel_isa());
}

int main() {
    test_rabitq_fastscan_and_bounds();
    test_pdx_block32_high_d();
    test_block_orthogonal_and_inline_1b_and_ex4b();
    return 0;
}
