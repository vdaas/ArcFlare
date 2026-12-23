// tests/test_common.hpp — shared synthetic-index helpers for search and quantizer tests.
#pragma once
#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/SearchContext.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace qcbtest {
using namespace ArcFlare;

inline std::vector<std::vector<float>> gaussianVecs(int N, int D, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<std::vector<float>> v(N, std::vector<float>(D));
    for (auto& x : v)
        for (auto& e : x) e = g(rng);
    return v;
}

// Gaussian-mixture data (32 shared centers, per-point noise sigma). Unlike i.i.d. Gaussians (where
// nearest-neighbor structure is nearly absent at D=128 and even an exact beam recalls ~0.4), a mixture
// gives a navigable graph, so recall differences between beam modes reflect the quantizer.
inline std::vector<std::vector<float>> clusteredVecs(int N, int D, uint32_t seed, float sigma = 0.5f) {
    auto centers = gaussianVecs(32, D, 7);
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.f, sigma);
    std::uniform_int_distribution<int> pick(0, 31);
    std::vector<std::vector<float>> v(N, std::vector<float>(D));
    for (auto& x : v) {
        const auto& c = centers[pick(rng)];
        for (int j = 0; j < D; ++j) x[j] = c[j] + g(rng);
    }
    return v;
}

inline std::vector<uint32_t> bruteKNN(const std::vector<float>& q, const std::vector<std::vector<float>>& ds, int k) {
    const int D = (int)q.size();
    std::vector<std::pair<float, uint32_t>> d;
    d.reserve(ds.size());
    for (size_t i = 0; i < ds.size(); ++i) {
        float s = 0.f;
        for (int j = 0; j < D; ++j) {
            float t = q[j] - ds[i][j];
            s += t * t;
        }
        d.push_back({s, (uint32_t)i});
    }
    std::partial_sort(d.begin(), d.begin() + k, d.end());
    std::vector<uint32_t> ids;
    for (int i = 0; i < k; ++i) ids.push_back(d[i].second);
    return ids;
}

inline std::vector<float> flatFromVecs(const std::vector<std::vector<float>>& vecs) {
    std::vector<float> flat;
    if (vecs.empty()) return flat;
    flat.reserve(vecs.size() * vecs[0].size());
    for (const auto& v : vecs) flat.insert(flat.end(), v.begin(), v.end());
    return flat;
}

// Single-threaded insert (deterministic) + buildMultiTier. rpq_m > 0 → rebuildRoutingPQ(rpq_m).
inline ArcFlareIndex buildMTWithProp(const std::vector<std::vector<float>>& vecs, int D,
                                     const ArcFlareIndex::Property& prop, bool multi_tier = true, int n_threads = 1,
                                     int rpq_m = 0) {
    SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(42);
    std::vector<const float*> ptrs;
    ptrs.reserve(vecs.size());
    for (const auto& v : vecs) ptrs.push_back(v.data());
    bq.calibrateTau(ptrs, (int)std::min<size_t>(vecs.size(), 2000), prop.metric);
    auto graph = std::make_unique<SoAGraph>((D + 63) / 64);
    ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    std::vector<float> flat = flatFromVecs(vecs);
    idx.insertBatch(flat.data(), (int)vecs.size(), n_threads);
    if (multi_tier) {
        idx.buildMultiTier();
        if (rpq_m > 0) idx.rebuildRoutingPQ(rpq_m);
    }
    return idx;
}

inline ArcFlareIndex buildMT(const std::vector<std::vector<float>>& vecs, int D, int rpq_m = 0,
                             MetricType metric = MetricType::L2) {
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 32;
    prop.metric = metric;
    return buildMTWithProp(vecs, D, prop, /*multi_tier=*/true, /*n_threads=*/1, rpq_m);
}

inline bool sameResults(const std::vector<SearchResult>& a, const std::vector<SearchResult>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].id != b[i].id || std::memcmp(&a[i].distance, &b[i].distance, sizeof(float)) != 0) return false;
    return true;
}
} // namespace qcbtest
