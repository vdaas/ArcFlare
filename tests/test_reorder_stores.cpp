// tests/test_reorder_stores.cpp
//
// reorderForLocality() must permute EVERY per-node store registered in
// AF_INDEX_PER_NODE_STORES, not a hand-written subset.
//
// Internal stores have no public accessors, so this test reaches them via
// `#define private public` (dependencies are included first so only ArcFlareIndex is affected).
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <set>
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
#define EXPECT_EQ(a, b)                                                                                                \
    do {                                                                                                               \
        if ((a) != (b)) {                                                                                              \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #a " == " #b " got " << (a) << " vs " << (b) << "\n"; \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

using ArcFlare::ArcFlareIndex;

static const char* modeName(ArcFlareIndex::ReorderMode m) {
    switch (m) {
    case ArcFlareIndex::ReorderMode::BFS:
        return "BFS";
    case ArcFlareIndex::ReorderMode::RCM:
        return "RCM";
    case ArcFlareIndex::ReorderMode::GORDER:
        return "GORDER";
    }
    return "UNKNOWN";
}

static void testReorderPermutesAllPerNodeStores() {
    const int D = 128, N = 1500, k = 10, Nq = 20;
    auto dataset = qcbtest::gaussianVecs(N, D, 2468);
    auto queries = qcbtest::gaussianVecs(Nq, D, 1357);

    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 32;
    prop.metric = ArcFlare::MetricType::L2;

    auto aq = qcbtest::buildMTWithProp(dataset, D, prop, /*multi_tier=*/true, /*n_threads=*/4);
    aq.buildSQ4U();

    const size_t rpq_m = static_cast<size_t>(aq.routingPQM());
    const size_t sq4u_str = static_cast<size_t>(aq.sq4u_stride_);
    EXPECT_EQ(aq.size(), static_cast<size_t>(N));
    EXPECT_TRUE(aq.has_routing_pq_ && rpq_m > 0);
    EXPECT_EQ(aq.routing_pq_codes_.size(), static_cast<size_t>(N) * rpq_m);
    EXPECT_EQ(aq.routing_pq_norm_sq_.size(), static_cast<size_t>(N));
    EXPECT_TRUE(aq.has_sq4u_ && sq4u_str > 0);
    EXPECT_EQ(aq.sq4u_rec_.size(), static_cast<size_t>(N) * sq4u_str);
    EXPECT_TRUE(std::set<float>(aq.routing_pq_norm_sq_.begin(), aq.routing_pq_norm_sq_.end()).size() > 100);

    // Snapshots indexed by ORIGINAL node id (id_to_external_ is empty == identity before the reorder).
    EXPECT_TRUE(aq.idToExternal().empty());
    const std::vector<uint8_t> rpq_orig(aq.routing_pq_codes_.begin(), aq.routing_pq_codes_.end());
    const std::vector<float> ns_orig = aq.routing_pq_norm_sq_;
    const std::vector<uint8_t> sq4u_orig(aq.sq4u_rec_.begin(), aq.sq4u_rec_.end());

    std::vector<std::vector<ArcFlare::SearchResult>> before;
    for (const auto& q : queries) before.push_back(aq.search(q, k));

    // Reorders compose through id_to_external_, so one snapshot validates all three modes in sequence.
    for (auto mode :
         {ArcFlareIndex::ReorderMode::BFS, ArcFlareIndex::ReorderMode::RCM, ArcFlareIndex::ReorderMode::GORDER}) {
        aq.reorderForLocality(mode);
        std::cout << modeName(mode) << " " << std::flush;

        const auto& ext = aq.idToExternal();
        EXPECT_EQ(ext.size(), static_cast<size_t>(N));
        EXPECT_EQ(aq.routing_pq_codes_.size(), static_cast<size_t>(N) * rpq_m);
        EXPECT_EQ(aq.routing_pq_norm_sq_.size(), static_cast<size_t>(N));
        EXPECT_EQ(aq.sq4u_rec_.size(), static_cast<size_t>(N) * sq4u_str);
        if (ext.size() != static_cast<size_t>(N)) continue;

        // The reorder must actually move nodes, else the check below is vacuous.
        size_t moved = 0;
        for (size_t n = 0; n < ext.size(); ++n) moved += (ext[n] != n);
        EXPECT_TRUE(moved > static_cast<size_t>(N) / 2);

        size_t bad_rpq = 0, bad_ns = 0, bad_sq4u = 0;
        for (size_t n = 0; n < ext.size(); ++n) {
            const size_t o = ext[n];
            if (std::memcmp(&aq.routing_pq_codes_[n * rpq_m], &rpq_orig[o * rpq_m], rpq_m) != 0) ++bad_rpq;
            if (std::memcmp(&aq.routing_pq_norm_sq_[n], &ns_orig[o], sizeof(float)) != 0) ++bad_ns;
            if (std::memcmp(&aq.sq4u_rec_[n * sq4u_str], &sq4u_orig[o * sq4u_str], sq4u_str) != 0) ++bad_sq4u;
        }
        if (bad_rpq || bad_ns || bad_sq4u)
            std::cerr << "\n  " << modeName(mode) << ": nodes with stale rpq=" << bad_rpq
                      << " routing_pq_norm_sq_=" << bad_ns << " sq4u_rec_=" << bad_sq4u << " (of " << N << ")\n";
        EXPECT_EQ(bad_rpq, 0u);
        EXPECT_EQ(bad_ns, 0u);
        EXPECT_EQ(bad_sq4u, 0u);

        // Search results (external ids) must be unchanged by a pure relabelling.
        size_t changed = 0;
        for (int qi = 0; qi < Nq; ++qi) {
            auto after = aq.search(queries[static_cast<size_t>(qi)], k);
            const auto& b = before[static_cast<size_t>(qi)];
            std::vector<uint32_t> ia, ib;
            for (const auto& r : after) ia.push_back(r.id);
            for (const auto& r : b) ib.push_back(r.id);
            std::sort(ia.begin(), ia.end());
            std::sort(ib.begin(), ib.end());
            if (ia != ib) ++changed;
        }
        if (changed)
            std::cerr << "\n  " << modeName(mode) << ": " << changed << "/" << Nq << " queries changed result ids\n";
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
        std::cerr << "  " << where << ": id_to_external_.size()=" << ext.size() << " nodeCount()=" << idx.nodeCount()
                  << "\n";
        ++g_failures;
        return;
    }
    std::vector<uint8_t> seen(ext.size(), 0);
    size_t bad = 0;
    for (uint32_t e : ext) {
        if (e >= ext.size() || seen[e])
            ++bad;
        else
            seen[e] = 1;
    }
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
    if (hit < vs.size() * 9 / 10) std::cerr << "  " << where << ": self-retrieval " << hit << "/" << vs.size() << "\n";
    EXPECT_TRUE(hit >= vs.size() * 9 / 10);
}

static void runExternalIdScenario(bool multi_tier) {
    const int D = 128, N = multi_tier ? 1000 : 600, NI = 20, NB = 20;
    auto data = qcbtest::gaussianVecs(N, D, 7);
    auto extra = qcbtest::gaussianVecs(NI + NB, D, 8);

    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 16;
    prop.metric = ArcFlare::MetricType::L2;

    auto idx = qcbtest::buildMTWithProp(data, D, prop, multi_tier, /*n_threads=*/2);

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
    if (!multi_tier) {
        std::vector<std::vector<float>> bvecs(extra.begin() + NI, extra.begin() + NI + NB);
        std::vector<float> bflat = qcbtest::flatFromVecs(bvecs);
        idx.insertBatch(bflat.data(), NB, 2);
        expectExternalMapConsistent(idx, "after insertBatch()");
    }
    expectSelfRetrieval(idx, added, want_added, "inserted before reorder 2");

    std::cout << tag << " reorder2 " << std::flush;
    idx.reorderForLocality(ArcFlareIndex::ReorderMode::BFS); // previously: heap corruption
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
    if (g_failures == 0) {
        std::cout << "All tests PASSED\n";
        return 0;
    }
    std::cout << g_failures << " test(s) FAILED\n";
    return 1;
}
