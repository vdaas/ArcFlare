// tests/test_index.cpp
//
// Integration tests for ArcFlareIndex (standalone).
//
#include "arcflare/Index.h"
#include "arcflare/SignDistance.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Minimal test harness
// ---------------------------------------------------------------------------
static int g_failures = 0;
#define EXPECT_TRUE(c) \
    do { if (!(c)) { std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #c "\n"; ++g_failures; } } while (0)
#define EXPECT_GE(a, b) \
    do { if (!((a) >= (b))) { std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #a " >= " #b " got " << (a) << " vs " << (b) << "\n"; ++g_failures; } } while (0)
#define EXPECT_EQ(a, b) \
    do { if ((a) != (b)) { std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #a " == " #b " got " << (a) << " vs " << (b) << "\n"; ++g_failures; } } while (0)

// ---------------------------------------------------------------------------
// Helper: brute-force L2 nearest neighbors
// ---------------------------------------------------------------------------
static std::vector<uint32_t> bruteForceKNN(
    const std::vector<float>& query,
    const std::vector<std::vector<float>>& dataset,
    int k)
{
    const int D = static_cast<int>(query.size());
    std::vector<std::pair<float, uint32_t>> dists;
    dists.reserve(dataset.size());
    for (size_t i = 0; i < dataset.size(); ++i) {
        float sq = 0.0f;
        for (int j = 0; j < D; ++j) {
            float d = query[j] - dataset[i][j];
            sq += d * d;
        }
        dists.push_back({std::sqrt(sq), static_cast<uint32_t>(i)});
    }
    std::partial_sort(dists.begin(), dists.begin() + k, dists.end());
    std::vector<uint32_t> ids;
    ids.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) ids.push_back(dists[i].second);
    return ids;
}

// ---------------------------------------------------------------------------
// Helper: generate random Gaussian vectors
// ---------------------------------------------------------------------------
static std::vector<std::vector<float>> randomGaussianVectors(
    int N, int D, uint32_t seed = 42)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::vector<float>> vecs(N, std::vector<float>(D));
    for (auto& v : vecs) {
        for (auto& x : v) x = dist(rng);
    }
    return vecs;
}

// ---------------------------------------------------------------------------
// Helper: build ArcFlareIndex by inserting vectors one-by-one
// ---------------------------------------------------------------------------
static ArcFlare::ArcFlareIndex buildIndex(
    const std::vector<std::vector<float>>& vecs,
    int D,
    const ArcFlare::ArcFlareIndex::Property& prop)
{
    ArcFlare::SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(42);
    // Calibrate tau from sample
    std::vector<const float*> ptrs;
    ptrs.reserve(vecs.size());
    for (const auto& v : vecs) ptrs.push_back(v.data());
    bq.calibrateTau(ptrs, 500, prop.metric);

    auto graph = std::make_unique<ArcFlare::SoAGraph>(D / 64);
    std::vector<uint32_t> eps;

    ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::move(graph),
                                std::move(eps), {});
    for (const auto& v : vecs) {
        idx.insert(v);
    }
    return idx;
}

// ---------------------------------------------------------------------------
// Test 1: insert + search — recall@10 >= 0.80
// ---------------------------------------------------------------------------
void testInsertAndSearch() {
    std::cout << "testInsertAndSearch ... " << std::flush;

    const int D = 128;
    const int N  = 300;
    const int Nq = 20;
    auto dataset = randomGaussianVectors(N, D, 42);
    auto queries  = randomGaussianVectors(Nq, D, 99);

    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension       = D;
    prop.n_entry_points  = 8;
    prop.max_edges       = 32;
    prop.k_prime_factor  = 50.0f;
    prop.gamma_enq       = 1000.0f;
    prop.gamma_term      = 1000.0f;
    prop.metric          = ArcFlare::MetricType::L2;

    auto aq = buildIndex(dataset, D, prop);
    EXPECT_GE(aq.size(), static_cast<size_t>(N));

    const int k = 5;
    int total_recalled = 0;
    int total_expected = 0;

    for (const auto& q : queries) {
        auto gt_ids = bruteForceKNN(q, dataset, k);
        std::sort(gt_ids.begin(), gt_ids.end());

        auto results = aq.search(q, k);
        EXPECT_TRUE(!results.empty());

        int recalled = 0;
        for (const auto& r : results) {
            if (std::binary_search(gt_ids.begin(), gt_ids.end(), r.id))
                ++recalled;
        }
        total_recalled += recalled;
        total_expected += k;
    }

    float recall = static_cast<float>(total_recalled) / static_cast<float>(total_expected);
    std::cout << "recall@" << k << " = " << recall << " (min 0.80) ";
    EXPECT_GE(recall, 0.80f);

    // Test save/load round-trip
    std::string save_path = "/tmp/arcflare_test_index.bin";
    aq.save(save_path);
    auto aq2 = ArcFlare::ArcFlareIndex::load(save_path);
    EXPECT_GE(aq2.size(), static_cast<size_t>(N));

    for (int qi = 0; qi < 3 && qi < static_cast<int>(queries.size()); ++qi) {
        const auto& q = queries[static_cast<size_t>(qi)];
        auto r1 = aq.search(q, k);
        auto r2 = aq2.search(q, k);
        EXPECT_EQ(r1.size(), r2.size());
        if (!r1.empty() && !r2.empty()) {
            EXPECT_EQ(r1[0].id, r2[0].id);
        }
    }
    std::filesystem::remove(save_path);

    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
// Test 2: incremental insert and remove
// ---------------------------------------------------------------------------
void testInsertAndRemove() {
    std::cout << "testInsertAndRemove ... " << std::flush;

    const int D = 128;
    const int N = 100;
    auto base_vecs = randomGaussianVectors(N, D, 7);

    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension      = D;
    prop.n_entry_points = 4;
    prop.max_edges      = 16;
    prop.metric         = ArcFlare::MetricType::L2;

    auto aq = buildIndex(base_vecs, D, prop);
    size_t initial_size = aq.size();
    EXPECT_GE(initial_size, static_cast<size_t>(N));

    // Insert a new vector
    auto extra = randomGaussianVectors(1, D, 999);
    const auto& new_vec = extra[0];
    uint32_t new_id = aq.insert(new_vec);
    EXPECT_EQ(aq.size(), initial_size + 1);

    auto results = aq.search(new_vec, 5);
    EXPECT_TRUE(!results.empty());
    for (const auto& r : results) {
        if (r.id == new_id) {
            EXPECT_TRUE(r.distance < 0.1f);  // fp16 storage: roundtrip L2 error ~0.002 for D=128
            break;
        }
    }

    // Remove the inserted node
    aq.remove(new_id);
    EXPECT_EQ(aq.size(), initial_size);

    // Rebuild compacts tombstones
    aq.rebuild();
    EXPECT_EQ(aq.size(), initial_size);

    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main() {
    std::cout << "=== ArcFlareIndex Integration Tests ===\n";
    try {
        testInsertAndSearch();
        testInsertAndRemove();
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        ++g_failures;
    }
    if (g_failures == 0) {
        std::cout << "All tests PASSED\n";
        return 0;
    } else {
        std::cout << g_failures << " test(s) FAILED\n";
        return 1;
    }
}
