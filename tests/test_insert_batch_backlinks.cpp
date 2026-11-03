// tests/test_insert_batch_backlinks.cpp
//
// insertBatch() must add a backlink (existing -> new) for every forward edge (new -> existing),
// exactly like insert(). Regression (task T05e): insertBatch() committed forward edges only, so a
// node added to a built index had in-degree 0 and was unreachable from beam search (new-point
// ID-recall ~4% vs ~97% for insert() on fashion-mnist 54000+6000).
//
// Structural and deterministic: no recall threshold. After insertBatch() on an already-built index
// (with and without multi-tier state, two sequential batches):
//   (1) every new node with >=1 forward edge has in-degree > 0 (CSR + overflow lists);
//   (2) for each forward edge new->v, v's CSR or overflow list contains new.
// Stores are private; reached via `#define private public` (deps included first).
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
#define private public
#include "arcflare/Index.hpp"
#undef private

static int g_failures = 0;
#define EXPECT_TRUE(c) \
    do { if (!(c)) { std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #c "\n"; ++g_failures; } } while (0)

using ArcFlare::ArcFlareIndex;

static std::vector<std::vector<float>> gaussian(int N, int D, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::vector<float>> v(N, std::vector<float>(D));
    for (auto& r : v) for (auto& x : r) x = dist(rng);
    return v;
}

static ArcFlareIndex build(const std::vector<std::vector<float>>& vecs, int D,
                           const ArcFlareIndex::Property& prop, bool multi_tier) {
    ArcFlare::SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(42);
    std::vector<const float*> ptrs;
    for (const auto& v : vecs) ptrs.push_back(v.data());
    bq.calibrateTau(ptrs, static_cast<int>(std::min<size_t>(vecs.size(), 2000)), prop.metric);
    auto graph = std::make_unique<ArcFlare::SoAGraph>(D / 64);
    ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    std::vector<float> flat;
    for (const auto& v : vecs) flat.insert(flat.end(), v.begin(), v.end());
    idx.insertBatch(flat.data(), static_cast<int>(vecs.size()), 4);
    if (multi_tier) idx.buildMultiTier();
    return idx;
}

static bool hasEdge(const ArcFlare::SoAGraph& g, uint32_t from, uint32_t to) {
    for (uint32_t x : g.getNeighbors(from)) if (x == to) return true;
    for (uint32_t x : g.getOverflow(from))  if (x == to) return true;
    return false;
}

static void check(const char* label, bool multi_tier, const ArcFlareIndex::Property& prop,
                  const std::vector<std::vector<float>>& base,
                  const std::vector<std::vector<float>>& extra, int D) {
    std::cout << label << " ... " << std::flush;
    const int before = g_failures;
    auto idx = build(base, D, prop, multi_tier);
    const uint32_t n0 = static_cast<uint32_t>(idx.size());
    const int M = static_cast<int>(extra.size());
    std::vector<float> flat;
    for (const auto& v : extra) flat.insert(flat.end(), v.begin(), v.end());
    const int half = M / 2;
    idx.insertBatch(flat.data(), half, 4);
    idx.insertBatch(flat.data() + static_cast<size_t>(half) * D, M - half, 4);
    EXPECT_TRUE(idx.size() == n0 + static_cast<size_t>(M));

    const auto& g = *idx.graph_;
    const uint32_t N = static_cast<uint32_t>(g.size());
    std::vector<uint32_t> indeg(N, 0);
    for (uint32_t v = 0; v < N; ++v) {
        for (uint32_t x : g.getNeighbors(v)) ++indeg[x];
        for (uint32_t x : g.getOverflow(v))  ++indeg[x];
    }
    int no_in = 0, no_back = 0, with_fwd = 0;
    for (uint32_t id = n0; id < N; ++id) {
        auto fwd = g.getNeighbors(id);
        if (fwd.size() == 0) continue;
        ++with_fwd;
        if (indeg[id] == 0) ++no_in;
        for (uint32_t v : fwd)
            if (v < n0 && !hasEdge(g, v, id)) { ++no_back; break; }
    }
    std::cout << "[new=" << M << " with_fwd=" << with_fwd << " in-degree0=" << no_in
              << " missing_backlink=" << no_back << "] " << std::flush;
    EXPECT_TRUE(with_fwd == M);
    EXPECT_TRUE(no_in == 0);
    EXPECT_TRUE(no_back == 0);
    std::cout << (g_failures == before ? "ok" : "FAILED") << "\n";
}

int main() {
    const int D = 128, N0 = 1500, M = 200;
    auto base  = gaussian(N0, D, 2468);
    auto extra = gaussian(M, D, 9753);
    ArcFlareIndex::Property prop;
    prop.dimension      = D;
    prop.n_entry_points = 8;
    prop.max_edges      = 32;
    prop.k_clusters     = 32;
    prop.metric         = ArcFlare::MetricType::L2;

    check("graph-only index", false, prop, base, extra, D);
    check("multi-tier index", true,  prop, base, extra, D);

    if (g_failures) { std::cerr << g_failures << " failure(s)\n"; return 1; }
    std::cout << "all passed\n";
    return 0;
}
