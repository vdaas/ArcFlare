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

static void test_k_selection() {
    EXPECT_EQ(ArcFlare::select_k(100000), 256u);
    EXPECT_EQ(ArcFlare::select_k(1000000), 1000u);
    EXPECT_EQ(ArcFlare::select_k(10000000), 10000u);
    EXPECT_EQ(ArcFlare::select_k(5000000000ull), 4000000u);
}

static void test_separable_clusters() {
    const int D = 2, N = 200, K = 2;
    std::vector<float> data(N * D);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 0.1f);
    for (int i = 0; i < N / 2; ++i) {
        data[i * D + 0] = 0.f + nd(rng);
        data[i * D + 1] = 0.f + nd(rng);
    }
    for (int i = N / 2; i < N; ++i) {
        data[i * D + 0] = 10.f + nd(rng);
        data[i * D + 1] = 10.f + nd(rng);
    }
    ArcFlare::KMeansCentering km(K, D, 42);
    km.train(data.data(), N);
    std::vector<uint32_t> ids(N);
    km.assign(data.data(), N, ids.data());

    uint32_t label0 = ids[0];
    bool first_ok = true;
    for (int i = 0; i < N / 2; ++i)
        if (ids[i] != label0) {
            first_ok = false;
            break;
        }
    uint32_t label1 = ids[N / 2];
    bool second_ok = (label1 != label0);
    for (int i = N / 2; i < N; ++i)
        if (ids[i] != label1) {
            second_ok = false;
            break;
        }
    EXPECT_TRUE(first_ok && second_ok);
}

static void test_centroid_count() {
    const int D = 4, N = 1000, K = 8;
    std::vector<float> data(N * D, 0.f);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : data) v = nd(rng);
    ArcFlare::KMeansCentering km(K, D, 1);
    km.train(data.data(), N);
    EXPECT_EQ(km.num_clusters(), (uint32_t)K);
}

static void test_residual_subtraction() {
    const int D = 2, N = 4, K = 2;
    std::vector<float> data = {0.f, 0.f, 0.f, 1.f, 10.f, 0.f, 10.f, 1.f};
    ArcFlare::KMeansCentering km(K, D, 42);
    km.train(data.data(), N);
    std::vector<uint32_t> ids(N);
    km.assign(data.data(), N, ids.data());
    std::vector<float> residual(D);
    km.get_residual(data.data(), ids[0], residual.data());
    float r2 = residual[0] * residual[0] + residual[1] * residual[1];
    EXPECT_NEAR(std::sqrt(r2), 0.f, 0.5f);
}

static void test_sq8_centroid_routing() {
    const int D = 100, N = 2000, K = 512;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> data((size_t)N * D);
    for (float& v : data) v = nd(rng);
    for (int i = 0; i < N; ++i) {
        float n2 = 0.f;
        for (int d = 0; d < D; ++d) n2 += data[(size_t)i * D + d] * data[(size_t)i * D + d];
        float inv = 1.f / std::sqrt(n2 + 1e-12f);
        for (int d = 0; d < D; ++d) data[(size_t)i * D + d] *= inv;
    }
    ArcFlare::KMeansCentering km(K, D, 7);
    km.train(data.data(), N, 2000, 10, /*spherical=*/true);
    std::vector<float> q(D);
    for (float& v : q) v = nd(rng);
    std::vector<uint32_t> id_fp16(32), id_sq8(32);
    std::vector<float> d_fp16(32), d_sq8(32);
    km.nearest_n_fp16(q.data(), 32, id_fp16.data(), d_fp16.data());
    km.nearest_n_sq8_rerank(q.data(), 32, id_sq8.data(), d_sq8.data(), false);
    int hits = 0;
    for (uint32_t a : id_sq8)
        if (std::find(id_fp16.begin(), id_fp16.end(), a) != id_fp16.end()) ++hits;
    EXPECT_TRUE(hits == 32);
    EXPECT_NEAR(d_sq8[0], d_fp16[0], 1e-4);

    // Pure SQ8 routing without fp16 rescore: verify >= 30/32 (93.75%) overlap for both L2 and IP.
    std::vector<uint32_t> id_sq8_pure(32), id_ip_fp16(32), id_ip_sq8(32);
    km.nearest_n_sq8(q.data(), 32, id_sq8_pure.data(), false);
    int hits_l2_pure = 0;
    for (uint32_t a : id_sq8_pure)
        if (std::find(id_fp16.begin(), id_fp16.end(), a) != id_fp16.end()) ++hits_l2_pure;
    EXPECT_TRUE(hits_l2_pure >= 30);

    km.nearest_n_ip_fp16(q.data(), 32, id_ip_fp16.data());
    km.nearest_n_sq8(q.data(), 32, id_ip_sq8.data(), true);
    int hits_ip_pure = 0;
    for (uint32_t a : id_ip_sq8)
        if (std::find(id_ip_fp16.begin(), id_ip_fp16.end(), a) != id_ip_fp16.end()) ++hits_ip_pure;
    EXPECT_TRUE(hits_ip_pure >= 30);
}

static void test_sq8_2level_routing() {
    const int D = 100, N = 3000, K = 1024, NC = 32;
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> centers((size_t)NC * D);
    for (float& v : centers) v = nd(rng);
    for (int c = 0; c < NC; ++c) {
        float n2 = 0.f;
        for (int d = 0; d < D; ++d) n2 += centers[(size_t)c * D + d] * centers[(size_t)c * D + d];
        float inv = 1.f / std::sqrt(n2 + 1e-12f);
        for (int d = 0; d < D; ++d) centers[(size_t)c * D + d] *= inv;
    }
    std::vector<float> data((size_t)N * D);
    for (int i = 0; i < N; ++i) {
        int c = i % NC;
        float n2 = 0.f;
        for (int d = 0; d < D; ++d) {
            float v = centers[(size_t)c * D + d] + 0.15f * nd(rng);
            data[(size_t)i * D + d] = v;
            n2 += v * v;
        }
        float inv = 1.f / std::sqrt(n2 + 1e-12f);
        for (int d = 0; d < D; ++d) data[(size_t)i * D + d] *= inv;
    }
    ArcFlare::KMeansCentering km(K, D, 11);
    km.train(data.data(), N, N, 10, /*spherical=*/true);
    km.buildCoarseQuantizer();
    std::vector<float> q(D);
    float qn2 = 0.f;
    for (int d = 0; d < D; ++d) {
        q[d] = centers[d] + 0.15f * nd(rng);
        qn2 += q[d] * q[d];
    }
    float qinv = 1.f / std::sqrt(qn2 + 1e-12f);
    for (float& x : q) x *= qinv;

    std::vector<uint32_t> id_fp16(32), id_sq8(32), id_ip_fp16(32), id_ip_sq8(32);
    km.nearest_n_fp16(q.data(), 32, id_fp16.data());
    km.nearest_n_sq8(q.data(), 32, id_sq8.data(), false);
    int hits_l2 = 0;
    for (uint32_t a : id_sq8)
        if (std::find(id_fp16.begin(), id_fp16.end(), a) != id_fp16.end()) ++hits_l2;
    EXPECT_TRUE(hits_l2 >= 29);

    km.nearest_n_ip_fp16(q.data(), 32, id_ip_fp16.data());
    km.nearest_n_sq8(q.data(), 32, id_ip_sq8.data(), true);
    int hits_ip = 0;
    for (uint32_t a : id_ip_sq8)
        if (std::find(id_ip_fp16.begin(), id_ip_fp16.end(), a) != id_ip_fp16.end()) ++hits_ip;
    EXPECT_TRUE(hits_ip >= 29);
}

static void test_select_top_n_fast() {
    constexpr int K = 2048;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-50.f, 50.f);

    auto check_case = [&](const std::vector<float>& scores, int n, int sort_k) {
        std::vector<uint32_t> ref_ids(K);
        for (int i = 0; i < K; ++i) ref_ids[i] = static_cast<uint32_t>(i);
        std::sort(ref_ids.begin(), ref_ids.end(), [&](uint32_t a, uint32_t b) {
            const float sa = (scores[a] == 0.f) ? 0.f : scores[a];
            const float sb = (scores[b] == 0.f) ? 0.f : scores[b];
            return (sa != sb) ? (sa < sb) : (a < b);
        });

        std::vector<uint32_t> out(n, 0xFFFFFFFFu);
        ArcFlare::KMeansCentering::select_top_n_fast(scores.data(), K, n, out.data(), sort_k);

        const int prefix = std::min(sort_k, n);
        for (int i = 0; i < prefix; ++i) EXPECT_EQ(out[i], ref_ids[i]);

        std::vector<uint32_t> got_sorted = out;
        std::vector<uint32_t> ref_sorted(ref_ids.begin(), ref_ids.begin() + n);
        std::sort(got_sorted.begin(), got_sorted.end());
        std::sort(ref_sorted.begin(), ref_sorted.end());
        for (int i = 0; i < n; ++i) EXPECT_EQ(got_sorted[i], ref_sorted[i]);
    };

    // Case 1: mixed negative/positive, -0.0f/+0.0f, and duplicates.
    std::vector<float> mixed(K);
    for (int i = 0; i < K; ++i) {
        if (i % 17 == 0)
            mixed[i] = -0.0f;
        else if (i % 19 == 0)
            mixed[i] = +0.0f;
        else if (i % 11 == 0)
            mixed[i] = -3.25f;
        else
            mixed[i] = dist(rng);
    }
    for (int n : {1, 4, 32, 50, 116, 410}) {
        for (int sort_k : {0, 4, 32, 50}) {
            check_case(mixed, n, sort_k);
        }
    }

    // Case 2: all-equal scores (boundary condition on histogram min == max).
    std::vector<float> equal_pos(K, 1.5f);
    std::vector<float> equal_negzero(K, -0.0f);
    for (int n : {1, 4, 32, 50, 116, 410}) {
        for (int sort_k : {0, 4, 32, 50}) {
            check_case(equal_pos, n, sort_k);
            check_case(equal_negzero, n, sort_k);
        }
    }
}

int main() {
    test_k_selection();
    test_separable_clusters();
    test_centroid_count();
    test_residual_subtraction();
    test_sq8_centroid_routing();
    test_sq8_2level_routing();
    test_select_top_n_fast();
    if (failures == 0) {
        printf("OK (7 tests)\n");
        return 0;
    }
    fprintf(stderr, "%d test(s) FAILED\n", failures);
    return 1;
}
