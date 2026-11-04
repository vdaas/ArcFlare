// tests/test_insert_batch_encode.cpp
//
// insertBatch() on an index that already has multi-tier encodings must encode the new nodes
// exactly as insert() does (encodeNewNodeMultiTier). Regression: insertBatch() never called it,
// so batch-added nodes had no RoutingPQ/SQ8/SQ4/SQ2/RaBitQ-x0 rows (stores stayed at the old N).
//
// What this checks, and only this: two indexes in the same multi-tier state (precondition-checked
// byte-equal) receive the same extra vectors, one via insertBatch(), one via insert(); then every
// per-node store (plus raw_flat_ and id_to_external_) must be byte-equal. The encoders depend only
// on the fp16 row and the frozen codebooks, not on graph topology, so this is exact. Three start
// states: (1) fresh buildMultiTier, (2) after reorderForLocality + save/load (non-identity
// id_to_external_), (3) save/load + loadMultiTier.
//
// Deliberately NOT checked: recall. insertBatch() and insert() pick neighbours differently
// (batch searches the pre-batch graph only), so their graphs differ for reasons unrelated to
// encoding. Backlink reachability is covered by test_insert_batch_backlinks.
//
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

static ArcFlareIndex buildMultiTier(const std::vector<std::vector<float>>& vecs, int D,
                                    const ArcFlareIndex::Property& prop) {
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
    idx.buildMultiTier();
    return idx;
}

// Byte-wise store comparison; reports the first differing node row on mismatch.
template <class V>
static void expectStoreEqual(const char* name, const V& a, const V& b, size_t n0, size_t stride) {
    using T = typename V::value_type;
    if (a.size() != b.size()) {
        std::cerr << "FAIL store '" << name << "' size batch=" << a.size()
                  << " insert=" << b.size() << "\n";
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
    std::cerr << "FAIL store '" << name << "' differs: " << bad << " elems, first at node "
              << first / stride << (first / stride >= n0 ? " (new node)" : " (OLD node)") << "\n";
    ++g_failures;
}

static ArcFlareIndex::Property makeProp(int D) {
    ArcFlareIndex::Property prop;
    prop.dimension      = D;
    prop.n_entry_points = 8;
    prop.max_edges      = 32;
    prop.k_clusters     = 32;
    prop.metric         = ArcFlare::MetricType::L2;
    return prop;
}

static void expectAllStoresEqual(const ArcFlareIndex& A, const ArcFlareIndex& B, size_t n0, int D) {
    expectStoreEqual("routing_pq_codes_",   A.routing_pq_codes_,   B.routing_pq_codes_,   n0, std::max(1, A.routingPQM()));
    expectStoreEqual("routing_pq_norm_sq_", A.routing_pq_norm_sq_, B.routing_pq_norm_sq_, n0, 1);
    expectStoreEqual("sq8_codes_",          A.sq8_codes_,          B.sq8_codes_,          n0, std::max<size_t>(1, A.sq8_dim_align_));
    expectStoreEqual("sq8_max_",            A.sq8_max_,            B.sq8_max_,            n0, 1);
    expectStoreEqual("sq8_norm_",           A.sq8_norm_,           B.sq8_norm_,           n0, 1);
    // codes + meta now share one record per node (same bytes as the former two stores, interleaved).
    expectStoreEqual("sq4_rec_",            A.sq4_rec_,            B.sq4_rec_,            n0, std::max<size_t>(1, A.sq4_rstride_));
    expectStoreEqual("sq2_codes_",          A.sq2_codes_,          B.sq2_codes_,          n0, std::max<size_t>(1, A.sq2_stride_));
    expectStoreEqual("sq2_meta_",           A.sq2_meta_,           B.sq2_meta_,           n0, 1);
    expectStoreEqual("global_codes_",       A.global_codes_,       B.global_codes_,       n0, std::max<size_t>(1, A.m_pq_));
    expectStoreEqual("global_pq_norm_sq_",  A.global_pq_norm_sq_,  B.global_pq_norm_sq_,  n0, 1);
    expectStoreEqual("secondary_cid_",      A.secondary_cid_,      B.secondary_cid_,      n0, 1);
    expectStoreEqual("global_sign_codes_",  A.global_sign_codes_,  B.global_sign_codes_,  n0, std::max<size_t>(1, A.bq_stride_));
    expectStoreEqual("rabitq_x0_",          A.rabitq_x0_,          B.rabitq_x0_,          n0, 1);
    expectStoreEqual("id_to_external_",     A.id_to_external_,     B.id_to_external_,     n0, 1);
    expectStoreEqual("raw_flat_",           A.raw_flat_,           B.raw_flat_,           n0, D);
}

// A gets `extra` via insertBatch() (in two calls, so a second batch on an already-grown index
// is covered), B via insert(); all per-node stores must then be byte-equal.
static void checkPair(const char* label, ArcFlareIndex& A, ArcFlareIndex& B,
                      const std::vector<std::vector<float>>& extra, int D) {
    std::cout << label << " ... " << std::flush;
    const int g_before = g_failures;
    EXPECT_TRUE(A.has_multi_tier_ && B.has_multi_tier_);
    const size_t n0 = A.size();
    EXPECT_TRUE(B.size() == n0);
    expectAllStoresEqual(A, B, n0, D);   // precondition: same starting state
    if (g_failures != g_before) { std::cout << "(precondition failed) FAILED\n"; return; }

    const int M = static_cast<int>(extra.size());
    std::vector<float> flat;
    for (const auto& v : extra) flat.insert(flat.end(), v.begin(), v.end());
    const int half = M / 2;
    A.insertBatch(flat.data(), half, 4);
    A.insertBatch(flat.data() + static_cast<size_t>(half) * D, M - half, 4);
    for (const auto& v : extra) B.insert(v);

    EXPECT_TRUE(A.size() == n0 + M && B.size() == n0 + M);
    std::cout << "[stores: rpq=" << A.has_routing_pq_ << " sq8=" << A.has_sq8_
              << " sq4=" << A.has_sq4_ << " sq2=" << A.has_sq2_
              << " x0=" << A.has_rabitq_x0_ << " idext=" << !A.id_to_external_.empty() << "] " << std::flush;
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

int main() {
    const int D = 128, N0 = 1500, M = 200;
    auto base  = gaussian(N0, D, 2468);
    auto extra = gaussian(M, D, 9753);
    const auto prop = makeProp(D);

    {   // (1) fresh buildMultiTier: two identical builds.
        auto A = buildMultiTier(base, D, prop);
        auto B = buildMultiTier(base, D, prop);
        checkPair("fresh build", A, B, extra, D);
    }
    const std::string dir = std::filesystem::temp_directory_path().string() + "/arcflare_insert_batch_encode_test";
    {   // (3) save/load + loadMultiTier.
        auto X = buildMultiTier(base, D, prop);
        auto [A, B] = loadTwice(X, dir);
        checkPair("save/load", A, B, extra, D);
    }
    {   // (2) reorderForLocality (non-identity id_to_external_), then save/load.
        auto X = buildMultiTier(base, D, prop);
        X.reorderForLocality(ArcFlareIndex::ReorderMode::BFS);
        EXPECT_TRUE(!X.id_to_external_.empty());
        auto [A, B] = loadTwice(X, dir);
        checkPair("reorder+save/load", A, B, extra, D);
    }
    std::filesystem::remove_all(dir);

    if (g_failures) { std::cerr << g_failures << " failure(s)\n"; return 1; }
    std::cout << "all passed\n";
    return 0;
}
