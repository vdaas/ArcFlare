// tests/test_reorder_stores.cpp
//
// reorderForLocality() must permute EVERY per-node store registered in
// AF_INDEX_PER_NODE_STORES, not a hand-written subset. Regression for rabitq_x0_,
// secondary_cid_ and global_sign_codes_ being left in pre-permutation order: after the
// reorder node n then read the x0 scale / secondary cluster / sign code of a different node.
//
// The stores are private and have no accessors, so this test reaches them via
// `#define private public` (dependencies are included first so only ArcFlareIndex is affected).
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

// Index.hpp's own dependencies are pulled in first (include guards) so the macro only
// reaches ArcFlareIndex itself; third-party headers such as unordered_dense.h break under it.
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
#define EXPECT_EQ(a, b) \
    do { if ((a) != (b)) { std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #a " == " #b " got " << (a) << " vs " << (b) << "\n"; ++g_failures; } } while (0)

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

// Distinguishable per-node pattern for the sign-code store.
static uint8_t signByte(size_t node, size_t j) { return static_cast<uint8_t>(node * 31 + j * 7 + 1); }

static const char* modeName(ArcFlareIndex::ReorderMode m) {
    switch (m) {
        case ArcFlareIndex::ReorderMode::BFS:    return "BFS";
        case ArcFlareIndex::ReorderMode::RCM:    return "RCM";
        case ArcFlareIndex::ReorderMode::GORDER: return "GORDER";
    }
    return "?";
}

static void testReorderPermutesAllPerNodeStores() {
    std::cout << "testReorderPermutesAllPerNodeStores ... " << std::flush;

    const int D = 128, N = 1500, k = 10, Nq = 20;
    auto dataset = gaussian(N, D, 2468);
    auto queries = gaussian(Nq, D, 1357);

    ArcFlareIndex::Property prop;
    prop.dimension      = D;
    prop.n_entry_points = 8;
    prop.max_edges      = 32;
    prop.k_clusters     = 32;
    prop.metric         = ArcFlare::MetricType::L2;

    auto aq = buildMultiTier(dataset, D, prop);
    aq.enableSoarSecondary();   // has_soar_ + secondary_cid_

    // has_global_sign_ has no production setter yet; activate it the way the registry
    // models it (flag + N*bq_stride_ bytes) so the registered store is exercised too.
    if (aq.bq_stride_ <= 0) aq.bq_stride_ = 8;
    const size_t gs_stride = static_cast<size_t>(aq.bq_stride_);
    aq.global_sign_codes_.resize(static_cast<size_t>(N) * gs_stride);
    for (size_t i = 0; i < static_cast<size_t>(N); ++i)
        for (size_t j = 0; j < gs_stride; ++j) aq.global_sign_codes_[i * gs_stride + j] = signByte(i, j);
    aq.has_global_sign_ = true;

    EXPECT_EQ(aq.size(), static_cast<size_t>(N));
    EXPECT_TRUE(aq.has_rabitq_x0_);
    EXPECT_EQ(aq.rabitq_x0_.size(), static_cast<size_t>(N));
    EXPECT_TRUE(aq.has_soar_);
    EXPECT_EQ(aq.secondary_cid_.size(), static_cast<size_t>(N));
    EXPECT_EQ(aq.global_sign_codes_.size(), static_cast<size_t>(N) * gs_stride);
    // The x0 scales must actually differ per node, otherwise the test could not detect a stale store.
    EXPECT_TRUE(std::set<float>(aq.rabitq_x0_.begin(), aq.rabitq_x0_.end()).size() > 100);
    EXPECT_TRUE(std::set<uint32_t>(aq.secondary_cid_.begin(), aq.secondary_cid_.end()).size() > 4);

    // Snapshots indexed by ORIGINAL node id (id_to_external_ is empty == identity before the reorder).
    EXPECT_TRUE(aq.idToExternal().empty());
    const std::vector<float>    x0_orig  = aq.rabitq_x0_;
    const std::vector<uint32_t> sec_orig = aq.secondary_cid_;
    const std::vector<uint8_t>  gs_orig  = aq.global_sign_codes_;

    std::vector<std::vector<ArcFlare::SearchResult>> before;
    for (const auto& q : queries) before.push_back(aq.search(q, k));

    // Reorders compose through id_to_external_, so one snapshot validates all three modes in sequence.
    for (auto mode : {ArcFlareIndex::ReorderMode::BFS, ArcFlareIndex::ReorderMode::RCM,
                      ArcFlareIndex::ReorderMode::GORDER}) {
        aq.reorderForLocality(mode);
        std::cout << modeName(mode) << " " << std::flush;

        const auto& ext = aq.idToExternal();
        EXPECT_EQ(ext.size(), static_cast<size_t>(N));
        EXPECT_EQ(aq.rabitq_x0_.size(), static_cast<size_t>(N));
        EXPECT_EQ(aq.secondary_cid_.size(), static_cast<size_t>(N));
        EXPECT_EQ(aq.global_sign_codes_.size(), static_cast<size_t>(N) * gs_stride);
        if (ext.size() != static_cast<size_t>(N)) continue;

        // The reorder must actually move nodes, else the check below is vacuous.
        size_t moved = 0;
        for (size_t n = 0; n < ext.size(); ++n) moved += (ext[n] != n);
        EXPECT_TRUE(moved > static_cast<size_t>(N) / 2);

        size_t bad_x0 = 0, bad_sec = 0, bad_gs = 0;
        for (size_t n = 0; n < ext.size(); ++n) {
            const size_t o = ext[n];
            if (std::memcmp(&aq.rabitq_x0_[n], &x0_orig[o], sizeof(float)) != 0) ++bad_x0;
            if (aq.secondary_cid_[n] != sec_orig[o]) ++bad_sec;
            if (std::memcmp(&aq.global_sign_codes_[n * gs_stride], &gs_orig[o * gs_stride], gs_stride) != 0) ++bad_gs;
        }
        if (bad_x0 || bad_sec || bad_gs)
            std::cerr << "\n  " << modeName(mode) << ": nodes with stale rabitq_x0_=" << bad_x0
                      << " secondary_cid_=" << bad_sec << " global_sign_codes_=" << bad_gs << " (of " << N << ")\n";
        EXPECT_EQ(bad_x0, 0u);
        EXPECT_EQ(bad_sec, 0u);
        EXPECT_EQ(bad_gs, 0u);

        // Search results (external ids) must be unchanged by a pure relabelling.
        size_t changed = 0;
        for (int qi = 0; qi < Nq; ++qi) {
            auto after = aq.search(queries[static_cast<size_t>(qi)], k);
            const auto& b = before[static_cast<size_t>(qi)];
            std::vector<uint32_t> ia, ib;
            for (const auto& r : after) ia.push_back(r.id);
            for (const auto& r : b)     ib.push_back(r.id);
            std::sort(ia.begin(), ia.end());
            std::sort(ib.begin(), ib.end());
            if (ia != ib) ++changed;
        }
        if (changed) std::cerr << "\n  " << modeName(mode) << ": " << changed << "/" << Nq << " queries changed result ids\n";
        EXPECT_EQ(changed, 0u);
    }

    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
// id_to_external_ must stay sized to the node count on EVERY insert path once it is
// non-empty (reorderForLocality creates it). Regression: a non-multi-tier index never
// grew it in insert()/insertBatch(), so the next reorderForLocality() permuted N rows into
// an N-k element vector (heap corruption). New nodes get their own internal id as their
// external id, so the map must stay a permutation of 0..nodeCount-1.
// ---------------------------------------------------------------------------
static void expectExternalMapConsistent(const ArcFlareIndex& idx, const char* where) {
    const auto& ext = idx.idToExternal();
    if (ext.size() != idx.nodeCount()) {
        std::cerr << "  " << where << ": id_to_external_.size()=" << ext.size()
                  << " nodeCount()=" << idx.nodeCount() << "\n";
        ++g_failures;
        return;
    }
    std::vector<uint8_t> seen(ext.size(), 0);
    size_t bad = 0;
    for (uint32_t e : ext) { if (e >= ext.size() || seen[e]) ++bad; else seen[e] = 1; }
    if (bad) std::cerr << "  " << where << ": id_to_external_ is not a permutation (" << bad << " bad)\n";
    EXPECT_EQ(bad, 0u);
}

// search(v,10) must rank `want` (an external id) first for most vectors.
static void expectSelfRetrieval(const ArcFlareIndex& idx, const std::vector<std::vector<float>>& vs,
                                const std::vector<uint32_t>& want, const char* where) {
    size_t hit = 0;
    for (size_t i = 0; i < vs.size(); ++i) {
        auto r = idx.search(vs[i], 10);
        if (!r.empty() && r[0].id == want[i]) ++hit;
    }
    if (hit < vs.size() * 9 / 10)
        std::cerr << "  " << where << ": self-retrieval " << hit << "/" << vs.size() << "\n";
    EXPECT_TRUE(hit >= vs.size() * 9 / 10);
}

static void runExternalIdScenario(bool multi_tier) {
    const int D = 128, N = multi_tier ? 1000 : 600, NI = 20, NB = 20;
    auto data = gaussian(N, D, 7);
    auto extra = gaussian(NI + NB, D, 8);

    ArcFlareIndex::Property prop;
    prop.dimension = D; prop.n_entry_points = 8; prop.max_edges = 32; prop.k_clusters = 16;
    prop.metric = ArcFlare::MetricType::L2;

    ArcFlare::SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(42);
    std::vector<const float*> ptrs;
    for (const auto& v : data) ptrs.push_back(v.data());
    bq.calibrateTau(ptrs, N, prop.metric);
    auto graph = std::make_unique<ArcFlare::SoAGraph>(D / 64);
    ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    std::vector<float> flat;
    for (const auto& v : data) flat.insert(flat.end(), v.begin(), v.end());
    idx.insertBatch(flat.data(), N, 2);
    if (multi_tier) idx.buildMultiTier();

    const char* tag = multi_tier ? "multi-tier" : "non-multi-tier";
    std::vector<uint32_t> want_orig(N);
    std::iota(want_orig.begin(), want_orig.end(), 0u);

    idx.reorderForLocality(ArcFlareIndex::ReorderMode::BFS);
    expectExternalMapConsistent(idx, "after reorder 1");
    expectSelfRetrieval(idx, data, want_orig, "originals after reorder 1");

    // New nodes: NI via insert(), NB via insertBatch(); their external id is their insertion id.
    std::vector<std::vector<float>> added;
    std::vector<uint32_t> want_added;
    for (int j = 0; j < NI; ++j) {
        EXPECT_EQ(idx.insert(extra[static_cast<size_t>(j)]), static_cast<uint32_t>(N + j));
        added.push_back(extra[static_cast<size_t>(j)]);
        want_added.push_back(static_cast<uint32_t>(N + j));
    }
    expectExternalMapConsistent(idx, "after insert()");
    // insertBatch() adds forward edges only (backlinks are disabled), so batch-added nodes are
    // not guaranteed to be reachable by search; only the id map is checked for them.
    if (!multi_tier) {   // insertBatch after buildMultiTier does not encode multi-tier stores (separate, pre-existing)
        std::vector<float> bflat;
        for (int j = NI; j < NI + NB; ++j)
            bflat.insert(bflat.end(), extra[static_cast<size_t>(j)].begin(), extra[static_cast<size_t>(j)].end());
        idx.insertBatch(bflat.data(), NB, 2);
        expectExternalMapConsistent(idx, "after insertBatch()");
    }
    expectSelfRetrieval(idx, added, want_added, "inserted before reorder 2");

    std::cout << tag << " reorder2 " << std::flush;
    idx.reorderForLocality(ArcFlareIndex::ReorderMode::BFS);   // previously: heap corruption
    expectExternalMapConsistent(idx, "after reorder 2");
    expectSelfRetrieval(idx, data, want_orig, "originals after reorder 2");
    expectSelfRetrieval(idx, added, want_added, "inserted after reorder 2");

    // reorderForLocality() repairs a short map (size only; the lost externals cannot be
    // recovered, so it is no longer a permutation) rather than overflowing it.
    idx.id_to_external_.resize(idx.id_to_external_.size() - 5);
    idx.reorderForLocality(ArcFlareIndex::ReorderMode::BFS);
    EXPECT_EQ(idx.idToExternal().size(), idx.nodeCount());
}

static void testExternalIdMapGrowsOnEveryInsertPath() {
    std::cout << "testExternalIdMapGrowsOnEveryInsertPath ... " << std::flush;
    runExternalIdScenario(false);
    runExternalIdScenario(true);
    std::cout << "OK\n";
}

int main() {
    std::cout << "=== reorderForLocality per-node store tests ===\n";
    try {
        testReorderPermutesAllPerNodeStores();
        testExternalIdMapGrowsOnEveryInsertPath();
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        ++g_failures;
    }
    if (g_failures == 0) { std::cout << "All tests PASSED\n"; return 0; }
    std::cout << g_failures << " test(s) FAILED\n";
    return 1;
}
