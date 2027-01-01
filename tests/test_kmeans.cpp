#include "arcflare/KMeansCentering.hpp"
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

static int failures = 0;
#define EXPECT_TRUE(c)                                                                                                 \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            fprintf(stderr, "FAIL %s:%d: false\n", __FILE__, __LINE__);                                                \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)
#define EXPECT_NEAR(a, b, eps)                                                                                         \
    do {                                                                                                               \
        if (std::abs((double)(a) - (double)(b)) > (eps)) {                                                             \
            fprintf(stderr, "FAIL %s:%d: %f != %f\n", __FILE__, __LINE__, (double)(a), (double)(b));                   \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)
#define EXPECT_EQ(a, b)                                                                                                \
    do {                                                                                                               \
        if ((a) != (b)) {                                                                                              \
            fprintf(stderr, "FAIL %s:%d: %lld != %lld\n", __FILE__, __LINE__, (long long)(a), (long long)(b));         \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

static void test_ood_router_rank_weighted_voting() {
    // Cluster 0 has candidate A (id=10) at rank 0 (weight 1.0), 30 at rank 1 (0.5),
    // 40 at rank 2 (0.333), and B (id=20) twice at ranks 8 and 9 (weight 1/9 + 1/10 = 0.211).
    // Under rank-weighted 1/(r+1) voting, A must beat B (unweighted frequency would pick B).
    const int D = 16, K_NBRS = 10;
    const size_t N = 64, N_LEARN = 5;
    std::vector<float> learn(N_LEARN * static_cast<size_t>(D), 0.0f);
    std::vector<int32_t> nbrs(N_LEARN * static_cast<size_t>(K_NBRS), -1);
    // Queries 0 and 1 sit together at [1, 1, ...].
    for (int d = 0; d < D; ++d) {
        learn[0 * D + d] = 1.0f;
        learn[1 * D + d] = 1.0f;
    }
    nbrs[0] = 10;
    nbrs[1] = 30;
    nbrs[8] = 20;
    nbrs[K_NBRS + 2] = 40;
    nbrs[K_NBRS + 9] = 20;
    // Queries 2..4 sit far away so k_clusters=4 puts queries 0 and 1 in one cluster while allowing want=4.
    for (size_t q = 2; q < N_LEARN; ++q) {
        learn[q * static_cast<size_t>(D) + (q - 2)] = 100.0f;
        nbrs[q * static_cast<size_t>(K_NBRS)] = static_cast<int32_t>(50 + q);
    }

    ArcFlare::QuantizedMedoidRouter router;
    router.buildFromOodQueries(learn.data(), N_LEARN, nbrs.data(), K_NBRS, D, N, /*k_clusters=*/4, false,
                               /*seeds_per_cluster=*/4, nullptr, 42);
    EXPECT_TRUE(!router.empty());
    EXPECT_EQ(router.numLevels(), 1);
    uint32_t seeds[4] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    const int ns = router.select(learn.data(), 4, seeds);
    EXPECT_EQ(ns, 4);
    EXPECT_EQ(seeds[0], 10u); // weight 1.0
    EXPECT_EQ(seeds[1], 30u); // weight 0.5
    EXPECT_EQ(seeds[2], 40u); // weight 0.333
    EXPECT_EQ(seeds[3], 20u); // weight 1/9 + 1/10 = 0.211
}

static void test_ood_router_2level_routing() {
    // K=192, D=768 -> K * d_pad = 147,456 > 128 KiB triggers 2-level super-centroid CSR routing.
    const int D = 768, K_CL = 192, K_NBRS = 4;
    const size_t N = 512, N_LEARN = 256;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> learn(N_LEARN * static_cast<size_t>(D));
    for (float& v : learn) v = nd(rng);
    std::vector<int32_t> nbrs(N_LEARN * static_cast<size_t>(K_NBRS));
    for (size_t i = 0; i < N_LEARN; ++i) {
        for (int r = 0; r < K_NBRS; ++r) {
            nbrs[i * static_cast<size_t>(K_NBRS) + static_cast<size_t>(r)] = static_cast<int32_t>((i + r) % N);
        }
    }

    ArcFlare::QuantizedMedoidRouter router;
    router.buildFromOodQueries(learn.data(), N_LEARN, nbrs.data(), K_NBRS, D, N, K_CL, false,
                               /*seeds_per_cluster=*/4, nullptr, 42);
    EXPECT_TRUE(!router.empty());
    EXPECT_EQ(router.numMedoids(), static_cast<uint32_t>(K_CL));
    EXPECT_EQ(router.numLevels(), 2);

    uint32_t seeds[8];
    const int ns = router.select(learn.data(), 8, seeds);
    EXPECT_TRUE(ns >= 4 && ns <= 8);
    for (int i = 0; i < ns; ++i) {
        EXPECT_TRUE(seeds[i] < N);
        for (int j = i + 1; j < ns; ++j) EXPECT_TRUE(seeds[i] != seeds[j]);
    }

    // Verify remap() preserves CSR-reordered cluster_seeds_ cleanly.
    std::vector<uint32_t> o2n(N);
    for (size_t i = 0; i < N; ++i) o2n[i] = static_cast<uint32_t>(N - 1 - i);
    router.remap(o2n, N);
    uint32_t seeds_rm[8];
    const int ns_rm = router.select(learn.data(), 8, seeds_rm);
    EXPECT_EQ(ns_rm, ns);
    for (int i = 0; i < ns; ++i) EXPECT_EQ(seeds_rm[i], static_cast<uint32_t>(N - 1 - seeds[i]));
}

int main() {
    test_ood_router_rank_weighted_voting();
    test_ood_router_2level_routing();
    if (failures == 0) {
        printf("OK (2 tests)\n");
        return 0;
    }
    fprintf(stderr, "%d test(s) FAILED\n", failures);
    return 1;
}
