// tests/golden_fixture_common.hpp
//
// Deterministic data, parameters and build recipes for the golden on-disk fixtures in tests/data/.
// Shared by tests/gen_golden_fixtures.cpp (writes the fixtures) and the tests that read them, so a
// "fresh build" in a test is by construction the same recipe the fixture was generated from.
//
// Data is derived from raw std::mt19937_64 output with integer arithmetic only: the standard
// distributions (normal_distribution, lognormal_distribution, ...) are implementation-defined and
// would make the fixtures depend on the standard library.
#pragma once
#include "arcflare/Index.hpp"
#include "arcflare/SetIndex.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

namespace golden {

// ---- main ArcFlareIndex (save() output) -------------------------------------------------------
constexpr int kDim = 64; // one 64-bit sign word per plane
constexpr int kN = 160;
constexpr int kNq = 16;
constexpr int kK = 10;

inline float coord(std::mt19937_64& rng) {
    return static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 250.0f; // exact in fp32
}

// 8 centers, points = center + small noise (a navigable mixture, unlike i.i.d. uniform in 64-D).
inline std::vector<std::vector<float>> denseVectors(int n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<std::vector<float>> centers(8, std::vector<float>(kDim));
    for (auto& c : centers)
        for (auto& x : c) x = coord(rng);
    std::vector<std::vector<float>> v(static_cast<size_t>(n), std::vector<float>(kDim));
    for (auto& p : v) {
        const auto& c = centers[rng() % 8];
        for (int j = 0; j < kDim; ++j) p[static_cast<size_t>(j)] = c[static_cast<size_t>(j)] + coord(rng) / 8.0f;
    }
    return v;
}
inline std::vector<std::vector<float>> denseData() {
    return denseVectors(kN, 20261209);
}
inline std::vector<std::vector<float>> denseQueries() {
    return denseVectors(kNq, 20261210);
}

inline ArcFlare::ArcFlareIndex::Property denseProperty() {
    ArcFlare::ArcFlareIndex::Property p;
    p.dimension = kDim;
    p.n_entry_points = 4;
    p.max_edges = 16;
    p.k_prime_factor = 50.0f;
    p.gamma_enq = 1000.0f;
    p.gamma_term = 1000.0f;
    p.metric = ArcFlare::MetricType::L2;
    return p;
}

// Sequential insert() build (insertBatch is multi-threaded): the same recipe as tests/test_index.cpp.
inline ArcFlare::ArcFlareIndex buildDense() {
    const auto vecs = denseData();
    const auto prop = denseProperty();
    ArcFlare::SignQuantizer bq;
    bq.init(kDim);
    bq.setRandomRotation(42);
    std::vector<const float*> ptrs;
    for (const auto& v : vecs) ptrs.push_back(v.data());
    bq.calibrateTau(ptrs, 500, prop.metric);
    auto graph = std::make_unique<ArcFlare::SoAGraph>(kDim / 64);
    ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    for (const auto& v : vecs) idx.insert(v);
    return idx;
}

// ---- SetIndex (SETIDX02) -----------------------------------------------------------------------
using Set = std::vector<uint32_t>;
constexpr uint32_t kSetN = 200, kSetNq = 16, kSetK = 10, kSetVocab = 4096;

inline Set randSet(std::mt19937_64& rng, uint32_t len) {
    Set s;
    for (uint32_t i = 0; i < len; ++i) s.push_back(static_cast<uint32_t>(rng() % kSetVocab));
    std::sort(s.begin(), s.end());
    s.erase(std::unique(s.begin(), s.end()), s.end());
    return s;
}

inline std::vector<Set> setRows(uint32_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<Set> centers;
    for (int c = 0; c < 20; ++c) centers.push_back(randSet(rng, 40));
    std::vector<Set> rows;
    for (uint32_t i = 0; i < n; ++i) {
        const Set& ctr = centers[rng() % centers.size()];
        Set s;
        for (uint32_t x : ctr)
            if (rng() % 100 < 50) s.push_back(x);
        Set noise = randSet(rng, 3 + static_cast<uint32_t>(rng() % 40));
        s.insert(s.end(), noise.begin(), noise.end());
        std::sort(s.begin(), s.end());
        s.erase(std::unique(s.begin(), s.end()), s.end());
        rows.push_back(std::move(s));
    }
    return rows;
}

struct Csr {
    std::vector<uint64_t> off{0};
    std::vector<uint32_t> items;
    uint32_t n = 0;
};
inline Csr toCsr(const std::vector<Set>& rows) {
    Csr c;
    for (const auto& r : rows) {
        c.items.insert(c.items.end(), r.begin(), r.end());
        c.off.push_back(c.items.size());
        ++c.n;
    }
    return c;
}

inline ArcFlare::SetIndexParams setParams() {
    ArcFlare::SetIndexParams p;
    p.R = 16;
    p.nn_k = 24;
    p.sig_bits = 0;
    return p;
}

inline void buildSet(ArcFlare::SetIndex& idx) {
    const Csr c = toCsr(setRows(kSetN, 20261209));
    idx.build(c.off.data(), c.items.data(), c.n, 1);
}

} // namespace golden
