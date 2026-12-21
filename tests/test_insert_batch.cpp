// tests/test_insert_batch.cpp
//
// Verifies insertBatch() invariants:
//   Part A (encode): insertBatch() on a multi-tier index produces byte-equal per-node
//     stores (routing_pq_codes_, routing_pq_norm_sq_, sq4u_rec_, id_to_external_, raw_flat_)
//     compared to sequential insert(), across fresh build, save/load, and reorder+save/load.
//   Part B (backlinks): insertBatch() commits backlinks (existing -> new) for every forward
//     edge so new nodes remain reachable (in-degree > 0 and no missing backlinks).
//
// Stores are private; reached via `#define private public` around `arcflare/Index.hpp` only.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
#include "arcflare/SearchContext.hpp"
#define private public
#include "arcflare/Index.hpp"
#undef private
#include "test_common.hpp"

static int g_failures = 0;
#define EXPECT_TRUE(c)                                                                                                 \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #c "\n";                                              \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

using ArcFlare::ArcFlareIndex;

template <class V> static void expectStoreEqual(const char* name, const V& a, const V& b, size_t n0, size_t stride) {
    using T = typename V::value_type;
    if (a.size() != b.size()) {
        std::cerr << "FAIL store '" << name << "' size batch=" << a.size() << " insert=" << b.size() << "\n";
        ++g_failures;
        return;
    }
    if (a.empty()) return;
    if (std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0) return;
    size_t first = 0;
    for (; first < a.size(); ++first)
        if (std::memcmp(&a[first], &b[first], sizeof(T)) != 0) break;
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) ++bad;
    std::cerr << "FAIL store '" << name << "' differs: " << bad << " elems, first at node " << first / stride
              << (first / stride >= n0 ? " (new node)" : " (OLD node)") << "\n";
    ++g_failures;
}

static ArcFlareIndex::Property makeProp(int D) {
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 32;
    prop.metric = ArcFlare::MetricType::L2;
    return prop;
}

static void expectAllStoresEqual(const ArcFlareIndex& A, const ArcFlareIndex& B, size_t n0, int D) {
    expectStoreEqual("routing_pq_codes_", A.routing_pq_codes_, B.routing_pq_codes_, n0, std::max(1, A.routingPQM()));
    expectStoreEqual("routing_pq_norm_sq_", A.routing_pq_norm_sq_, B.routing_pq_norm_sq_, n0, 1);
    expectStoreEqual("sq4u_rec_", A.sq4u_rec_, B.sq4u_rec_, n0, std::max<size_t>(1, A.sq4u_stride_));
    expectStoreEqual("id_to_external_", A.id_to_external_, B.id_to_external_, n0, 1);
    expectStoreEqual("raw_flat_", A.raw_flat_, B.raw_flat_, n0, D);
}

static void checkEncodePair(const char* label, ArcFlareIndex& A, ArcFlareIndex& B,
                            const std::vector<std::vector<float>>& extra, int D) {
    std::cout << "[encode] " << label << " ... " << std::flush;
    const int g_before = g_failures;
    EXPECT_TRUE(A.has_multi_tier_ && B.has_multi_tier_);
    const size_t n0 = A.size();
    EXPECT_TRUE(B.size() == n0);
    expectAllStoresEqual(A, B, n0, D);
    if (g_failures != g_before) {
        std::cout << "(precondition failed) FAILED\n";
        return;
    }

    const int M = static_cast<int>(extra.size());
    std::vector<float> flat = qcbtest::flatFromVecs(extra);
    const int half = M / 2;
    A.insertBatch(flat.data(), half, 4);
    A.insertBatch(flat.data() + static_cast<size_t>(half) * D, M - half, 4);
    for (const auto& v : extra) B.insert(v);

    EXPECT_TRUE(A.size() == n0 + M && B.size() == n0 + M);
    std::cout << "[stores: rpq=" << A.has_routing_pq_ << " sq4u=" << A.has_sq4u_
              << " idext=" << !A.id_to_external_.empty() << "] " << std::flush;
    expectAllStoresEqual(A, B, n0, D);
    std::cout << (g_failures == g_before ? "ok" : "FAILED") << "\n";
}

static std::pair<ArcFlareIndex, ArcFlareIndex> loadTwice(const ArcFlareIndex& src, const std::string& dir) {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    src.save(dir + "/aqindex");
    src.saveMultiTier(dir);
    auto a = ArcFlareIndex::load(dir + "/aqindex");
    a.loadMultiTier(dir);
    auto b = ArcFlareIndex::load(dir + "/aqindex");
    b.loadMultiTier(dir);
    return {std::move(a), std::move(b)};
}

static bool hasEdge(const ArcFlare::SoAGraph& g, uint32_t from, uint32_t to) {
    for (uint32_t x : g.getNeighbors(from))
        if (x == to) return true;
    for (uint32_t x : g.getOverflow(from))
        if (x == to) return true;
    return false;
}

static void checkBacklinks(const char* label, bool multi_tier, const ArcFlareIndex::Property& prop,
                           const std::vector<std::vector<float>>& base, const std::vector<std::vector<float>>& extra,
                           int D) {
    std::cout << "[backlinks] " << label << " ... " << std::flush;
    const int before = g_failures;
    auto idx = qcbtest::buildMTWithProp(base, D, prop, multi_tier, 4);
    const uint32_t n0 = static_cast<uint32_t>(idx.size());
    const int M = static_cast<int>(extra.size());
    std::vector<float> flat = qcbtest::flatFromVecs(extra);
    const int half = M / 2;
    idx.insertBatch(flat.data(), half, 4);
    idx.insertBatch(flat.data() + static_cast<size_t>(half) * D, M - half, 4);
    EXPECT_TRUE(idx.size() == n0 + static_cast<size_t>(M));

    const auto& g = *idx.graph_;
    const uint32_t N = static_cast<uint32_t>(g.size());
    std::vector<uint32_t> indeg(N, 0);
    for (uint32_t v = 0; v < N; ++v) {
        for (uint32_t x : g.getNeighbors(v)) ++indeg[x];
        for (uint32_t x : g.getOverflow(v)) ++indeg[x];
    }
    int no_in = 0, no_back = 0, with_fwd = 0;
    for (uint32_t id = n0; id < N; ++id) {
        auto fwd = g.getNeighbors(id);
        if (fwd.size() == 0) continue;
        ++with_fwd;
        if (indeg[id] == 0) ++no_in;
        for (uint32_t v : fwd)
            if (v < n0 && !hasEdge(g, v, id)) {
                ++no_back;
                break;
            }
    }
    std::cout << "[new=" << M << " with_fwd=" << with_fwd << " in-degree0=" << no_in << " missing_backlink=" << no_back
              << "] " << std::flush;
    EXPECT_TRUE(with_fwd == M);
    EXPECT_TRUE(no_in == 0);
    EXPECT_TRUE(no_back == 0);
    std::cout << (g_failures == before ? "ok" : "FAILED") << "\n";
}

int main() {
    const int D = 128, N0 = 1500, M = 200;
    auto base = qcbtest::gaussianVecs(N0, D, 2468);
    auto extra = qcbtest::gaussianVecs(M, D, 9753);
    const auto prop = makeProp(D);

    { // Encode (1): fresh buildMultiTier
        auto A = qcbtest::buildMTWithProp(base, D, prop, true, 4);
        auto B = qcbtest::buildMTWithProp(base, D, prop, true, 4);
        checkEncodePair("fresh build", A, B, extra, D);
    }
    const std::string dir = std::filesystem::temp_directory_path().string() + "/arcflare_insert_batch_test";
    { // Encode (3): save/load + loadMultiTier
        auto X = qcbtest::buildMTWithProp(base, D, prop, true, 4);
        auto [A, B] = loadTwice(X, dir);
        checkEncodePair("save/load", A, B, extra, D);
    }
    { // Encode (2): reorderForLocality + save/load
        auto X = qcbtest::buildMTWithProp(base, D, prop, true, 4);
        X.reorderForLocality(ArcFlareIndex::ReorderMode::BFS);
        EXPECT_TRUE(!X.id_to_external_.empty());
        auto [A, B] = loadTwice(X, dir);
        checkEncodePair("reorder+save/load", A, B, extra, D);
    }
    std::filesystem::remove_all(dir);

    checkBacklinks("graph-only index", false, prop, base, extra, D);
    checkBacklinks("multi-tier index", true, prop, base, extra, D);

    if (g_failures) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "all passed\n";
    return 0;
}
