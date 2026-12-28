// tests/test_runtime_tuning.cpp
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RuntimeTuning.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using namespace ArcFlare;

static int failures = 0;
#define EXPECT_TRUE(cond)                                                                                              \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL: " #cond "\n";                                          \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

#define EXPECT_EQ(a, b)                                                                                                \
    do {                                                                                                               \
        if ((a) != (b)) {                                                                                              \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL: " #a " == " #b "\n";                                   \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

static std::vector<float> makeIsotropic(size_t n, int dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(n * static_cast<size_t>(dim));
    for (float& x : v) x = dist(rng);
    return v;
}

static std::vector<float> makeClustered(size_t n, int dim, int n_clusters, float sigma, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> c_dist(0.0f, 1.0f);
    std::normal_distribution<float> n_dist(0.0f, sigma);
    std::uniform_int_distribution<int> pick(0, n_clusters - 1);

    std::vector<float> centers(static_cast<size_t>(n_clusters) * dim);
    for (float& x : centers) x = c_dist(rng);

    std::vector<float> v(n * static_cast<size_t>(dim));
    for (size_t i = 0; i < n; ++i) {
        const int c = pick(rng);
        const float* cp = centers.data() + static_cast<size_t>(c) * dim;
        float* dst = v.data() + i * static_cast<size_t>(dim);
        for (int d = 0; d < dim; ++d) {
            dst[d] = cp[d] + n_dist(rng);
        }
    }
    return v;
}

static std::vector<float> makeAnisotropic(size_t n, int dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(n * static_cast<size_t>(dim));
    for (size_t i = 0; i < n; ++i) {
        float* dst = v.data() + i * static_cast<size_t>(dim);
        for (int d = 0; d < dim; ++d) {
            const float scale = (d < 16) ? 10.0f : 0.1f;
            dst[d] = dist(rng) * scale;
        }
    }
    return v;
}

void testProfileDataset() {
    constexpr size_t N = 4096;
    constexpr int D = 128;

    auto iso = makeIsotropic(N, D, 101);
    auto clu = makeClustered(N, D, 16, 0.25f, 202);
    auto ani = makeAnisotropic(N, D, 303);

    auto p_iso = profileDataset(iso.data(), N, D, Metric::L2);
    auto p_clu = profileDataset(clu.data(), N, D, Metric::L2);
    auto p_ani = profileDataset(ani.data(), N, D, Metric::L2);

    std::cout << "[profile] iso: PR=" << p_iso.participation_ratio << " RC=" << p_iso.rel_contrast_1
              << " skew=" << p_iso.d16_skew << " quant=" << static_cast<int>(p_iso.recommendQuantizer()) << "\n";
    std::cout << "[profile] clu: PR=" << p_clu.participation_ratio << " RC=" << p_clu.rel_contrast_1
              << " skew=" << p_clu.d16_skew << " quant=" << static_cast<int>(p_clu.recommendQuantizer()) << "\n";
    std::cout << "[profile] ani: PR=" << p_ani.participation_ratio << " RC=" << p_ani.rel_contrast_1
              << " skew=" << p_ani.d16_skew << " quant=" << static_cast<int>(p_ani.recommendQuantizer()) << "\n";

    EXPECT_TRUE(p_iso.participation_ratio > p_clu.participation_ratio);
    EXPECT_TRUE(p_clu.rel_contrast_1 > p_iso.rel_contrast_1);
    EXPECT_TRUE(p_ani.d16_skew > 1.0f);

    EXPECT_EQ(p_iso.recommendQuantizer(), detail::quantUint7());
    EXPECT_EQ(p_clu.recommendQuantizer(), Quantization::SQ4U);
    EXPECT_EQ(p_ani.recommendQuantizer(), Quantization::PerDimSQ8);

    // Sampling cap test (>16,000 vectors)
    auto big = makeIsotropic(20000, 32, 404);
    auto p_big = profileDataset(big.data(), 20000, 32, Metric::L2);
    EXPECT_EQ(p_big.n_sampled, size_t(16000));
}

void testMedoidEntrySelector(bool bench) {
    constexpr size_t N = 5000;
    constexpr int D = 128;
    constexpr int K = 32;

    auto data = makeClustered(N, D, 16, 0.25f, 505);

    MedoidEntrySelector sel;
    sel.build(data.data(), N, D, Metric::L2, K, 42);
    EXPECT_EQ(sel.numMedoids(), K);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(sel.medoidVecs()) % 64, uintptr_t(0));
    EXPECT_EQ(reinterpret_cast<uintptr_t>(sel.medoidIds()) % 64, uintptr_t(0));

    // Verify all medoid IDs are valid and distinct, and medoidVecs matches data[id].
    for (int i = 0; i < K; ++i) {
        const uint32_t id = sel.medoidIds()[i];
        EXPECT_TRUE(id < N);
        EXPECT_TRUE(std::memcmp(sel.medoidVecs() + static_cast<size_t>(i) * D,
                                data.data() + static_cast<size_t>(id) * D,
                                static_cast<size_t>(D) * sizeof(float)) == 0);
        for (int j = i + 1; j < K; ++j) {
            EXPECT_TRUE(id != sel.medoidIds()[j]);
        }
    }

    // Verify selectEntries matches brute-force over the K medoids exactly.
    auto queries = makeClustered(100, D, 16, 0.25f, 606);
    constexpr int TOP_M = 4;
    uint32_t out_ids[TOP_M];
    for (int q = 0; q < 100; ++q) {
        const float* qp = queries.data() + static_cast<size_t>(q) * D;
        const int got = sel.selectEntries(qp, TOP_M, out_ids);
        EXPECT_EQ(got, TOP_M);

        std::vector<std::pair<float, uint32_t>> ref(K);
        for (int c = 0; c < K; ++c) {
            const uint32_t id = sel.medoidIds()[c];
            float d = 0.0f;
            const float* mp = data.data() + static_cast<size_t>(id) * D;
            for (int j = 0; j < D; ++j) {
                const float diff = qp[j] - mp[j];
                d += diff * diff;
            }
            ref[c] = {d, id};
        }
        std::partial_sort(ref.begin(), ref.begin() + TOP_M, ref.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        for (int i = 0; i < TOP_M; ++i) {
            EXPECT_EQ(out_ids[i], ref[i].second);
        }
    }

    if (bench) {
        constexpr int ITERS = 100000;
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t sink = 0;
        for (int i = 0; i < ITERS; ++i) {
            const float* qp = queries.data() + static_cast<size_t>(i % 100) * D;
            sel.selectEntries(qp, TOP_M, out_ids);
            sink += out_ids[0];
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / ITERS;
        std::cout << "[bench] MedoidEntrySelector::selectEntries (K=" << K << ", D=" << D << "): " << ns
                  << " ns/query (sink=" << sink << ")\n";
    }
}

void testCalibratePrefetch() {
    auto data = makeIsotropic(2048, 128, 707);
    auto cal1 = calibratePrefetch(data.data(), 2048, 128, 42);
    auto cal2 = calibratePrefetch(data.data(), 2048, 128, 42);

    std::cout << "[prefetch] cal1: pf_ahead=" << cal1.pf_ahead << " coloc_pf_bytes=" << cal1.coloc_pf_bytes
              << " best_ns=" << cal1.best_ns_per_vec << " elapsed_ms=" << cal1.elapsed_ms << "\n";

    EXPECT_TRUE(cal1.pf_ahead >= 1 && cal1.pf_ahead <= 16);
    EXPECT_TRUE(cal1.coloc_pf_bytes >= 64 && cal1.coloc_pf_bytes <= 512);
    EXPECT_EQ(cal1.coloc_pf_bytes % 64, 0);
    EXPECT_TRUE(cal1.elapsed_ms > 0.0 && cal1.elapsed_ms < 50.0);

    // Second run must also stay within valid hardware bounds under parallel test load.
    EXPECT_TRUE(cal2.pf_ahead >= 1 && cal2.pf_ahead <= 16);
    EXPECT_TRUE(cal2.coloc_pf_bytes >= 64 && cal2.coloc_pf_bytes <= 512);
    EXPECT_EQ(cal2.coloc_pf_bytes % 64, 0);
}

void testOodQueryRouter() {
    constexpr size_t N = 2000;
    constexpr size_t N_LEARN = 1200;
    constexpr int D = 64;
    constexpr int K_NBRS = 16;

    auto base = makeClustered(N, D, 12, 0.25f, 808);
    auto learn = makeClustered(N_LEARN, D, 12, 0.25f, 809);
    std::vector<int32_t> learn_nbrs(N_LEARN * K_NBRS, 0);
    for (size_t j = 0; j < N_LEARN; ++j) {
        std::vector<std::pair<float, int32_t>> dists;
        dists.reserve(N);
        const float* q = learn.data() + j * D;
        for (size_t i = 0; i < N; ++i) {
            const float* x = base.data() + i * D;
            float s = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float df = q[d] - x[d];
                s += df * df;
            }
            dists.emplace_back(s, static_cast<int32_t>(i));
        }
        std::partial_sort(dists.begin(), dists.begin() + K_NBRS, dists.end());
        for (int r = 0; r < K_NBRS; ++r) learn_nbrs[j * K_NBRS + r] = dists[r].second;
    }

    QuantizedMedoidRouter router;
    router.buildFromOodQueries(learn.data(), N_LEARN, learn_nbrs.data(), K_NBRS, D, N, 32, false, 4, nullptr, 42);
    EXPECT_TRUE(!router.empty());
    EXPECT_EQ(router.seedsPerCluster(), 4);
    EXPECT_EQ(router.numMedoids(), 32u);

    uint32_t seeds[8];
    const int ns = router.select(learn.data(), 8, seeds);
    EXPECT_TRUE(ns >= 4 && ns <= 8);
    for (int i = 0; i < ns; ++i) {
        EXPECT_TRUE(seeds[i] < N);
        for (int j = i + 1; j < ns; ++j) EXPECT_TRUE(seeds[i] != seeds[j]);
    }

    // Verify remap() transforms every cluster seed cleanly (reversed mapping).
    std::vector<uint32_t> o2n(N);
    for (size_t i = 0; i < N; ++i) o2n[i] = static_cast<uint32_t>(N - 1 - i);
    router.remap(o2n, N);
    uint32_t seeds_rm[8];
    const int ns_rm = router.select(learn.data(), 8, seeds_rm);
    EXPECT_EQ(ns_rm, ns);
    for (int i = 0; i < ns; ++i) EXPECT_EQ(seeds_rm[i], static_cast<uint32_t>(N - 1 - seeds[i]));
}

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }

    testProfileDataset();
    testMedoidEntrySelector(bench);
    testCalibratePrefetch();
    testOodQueryRouter();

    if (failures > 0) {
        std::cerr << failures << " test(s) FAILED\n";
        return 1;
    }
    std::cout << "All RuntimeTuning tests PASSED\n";
    return 0;
}
