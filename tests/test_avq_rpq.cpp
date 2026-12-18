// tests/test_avq_rpq.cpp — unit tests for score-aware anisotropic RoutingPQ (AnisoPQ.hpp).
//   1. avq_threshold=NaN path (rpq_train_minL2) is BIT-IDENTICAL to plain per-subspace
//      KMeansCentering::train (the historical min-L2 codebook).
//   2. AVQ (T=0.2) lowers the mean score-aware anisotropic loss vs the min-L2 codebook.
#include "arcflare/AnisoPQ.hpp"
#include "arcflare/KMeansCentering.hpp"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>

using namespace ArcFlare;

int main() {
    const size_t N = 4000;
    const int M = 4, D_sub = 2, K = ROUTING_PQ_K; // 16
    const int d_used = M * D_sub;                  // 8

    // Synthetic anisotropic-ish data: a few dominant directions + noise.
    std::mt19937_64 rng(20260704ull);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<std::vector<float>> sub_data(M);
    for (int s = 0; s < M; ++s) sub_data[s].assign(N * D_sub, 0.f);
    for (size_t i = 0; i < N; ++i) {
        float dir[8];
        for (int d = 0; d < d_used; ++d) dir[d] = g(rng);
        // scale to unit-ish norm so ||x||² ~ 1 (angular regime)
        float n2 = 0.f; for (int d = 0; d < d_used; ++d) n2 += dir[d] * dir[d];
        float inv = 1.f / std::sqrt(std::max(n2, 1e-12f));
        for (int s = 0; s < M; ++s)
            for (int d = 0; d < D_sub; ++d)
                sub_data[s][i * D_sub + d] = dir[s * D_sub + d] * inv;
    }
    std::vector<char> alive(N, 1);

    // ---- Test 1: NaN/min-L2 path bit-identical to canonical per-subspace k-means ----
    std::vector<float> cb_helper;
    rpq_train_minL2(sub_data, N, M, D_sub, K, cb_helper);

    std::vector<float> cb_canon((size_t)M * K * D_sub, 0.f);
    for (int s = 0; s < M; ++s) {
        KMeansCentering km(K, D_sub, (uint64_t)(s + 1000));
        km.train(sub_data[s].data(), N, 262144, 25);
        const float* c = km.centroids_data().data();
        std::copy(c, c + (size_t)K * D_sub, cb_canon.data() + (size_t)s * K * D_sub);
    }
    if (std::memcmp(cb_helper.data(), cb_canon.data(),
                    sizeof(float) * cb_helper.size()) != 0) {
        fprintf(stderr, "FAIL: min-L2 (NaN) codebook != canonical per-subspace k-means\n");
        return 1;
    }
    printf("Test1 OK: min-L2/NaN codebook bit-identical to per-subspace k-means\n");

    // ---- Test 2: AVQ reduces the anisotropic loss vs min-L2 ----
    const float T = 0.2f;
    const double eta = avq_eta(d_used, T);
    std::vector<float> w(N, 0.f);
    for (size_t i = 0; i < N; ++i) {
        double n2 = 0.0;
        for (int s = 0; s < M; ++s) {
            const float* v = sub_data[s].data() + i * D_sub;
            for (int d = 0; d < D_sub; ++d) n2 += (double)v[d] * v[d];
        }
        w[i] = (float)((eta - 1.0) / std::max(n2, 1e-12));
    }

    // min-L2 codebook + min-L2 encode
    std::vector<uint8_t> codes_ml; std::vector<float> nrm_ml;
    rpq_encode_minL2(sub_data, N, M, D_sub, K, cb_helper, alive, codes_ml, nrm_ml);

    // AVQ codebook + AVQ assignment
    std::vector<float> cb_avq; std::vector<uint8_t> codes_avq; std::vector<float> nrm_avq;
    avq_train_and_assign(sub_data, N, M, D_sub, K, T, alive,
                         cb_avq, codes_avq, nrm_avq, 12345ull, 10, 3);

    double loss_ml = 0.0, loss_avq = 0.0;
    for (size_t i = 0; i < N; ++i) {
        loss_ml  += avq_point_loss(sub_data, i, M, D_sub, K, cb_helper.data(),
                                   &codes_ml[i * M], w[i]);
        loss_avq += avq_point_loss(sub_data, i, M, D_sub, K, cb_avq.data(),
                                   &codes_avq[i * M], w[i]);
    }
    loss_ml /= N; loss_avq /= N;
    printf("Test2: eta=%.4f  mean anisotropic loss  min-L2=%.6f  AVQ=%.6f  (%.1f%% lower)\n",
           eta, loss_ml, loss_avq, 100.0 * (loss_ml - loss_avq) / loss_ml);
    if (!(loss_avq < loss_ml)) {
        fprintf(stderr, "FAIL: AVQ loss %.6f not below min-L2 loss %.6f\n", loss_avq, loss_ml);
        return 1;
    }
    printf("Test2 OK: AVQ lowers the score-aware anisotropic loss\n");

    printf("ALL AVQ TESTS PASSED\n");
    return 0;
}
