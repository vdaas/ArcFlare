// tests/test_overflow_edges.cpp
//
// Unit tests for SoAGraph overflow backlinks (online-insert O(1) backlink store)
// and their reachability through BeamSearcher::route().
//
// Overflow lists let insert() append backlinks in O(1) instead of shifting the dense
// CSR (O(E) per backlink). These tests verify:
//   1. Overflow bookkeeping: addOverflowEdge / hasAnyOverflow / getOverflow.
//   2. consolidateOverflow() folds overflow into the CSR and clears it.
//   3. resetEdges() clears stale overflow (graft/rebuild safety).
//   4. A node reachable ONLY via an overflow backlink is found by route().
//
#include "arcflare/BeamSearcher.hpp"
#include "arcflare/SoAGraph.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <vector>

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

using namespace ArcFlare;

// Build an N-node graph (D=64 → words=1). Node i's sign word = pattern(i) so that
// signDist(query=pattern(t), node t) == 0 (t is the unique nearest to that query).
static std::unique_ptr<SoAGraph> buildGraph(int N) {
    auto gp = std::make_unique<SoAGraph>(/*words=*/1);
    for (int i = 0; i < N; ++i) {
        // Distinct sign word per node; magnitude word constant.
        std::vector<uint64_t> bq(2);
        bq[0] = 0x1111111111111111ULL * static_cast<uint64_t>(i + 1); // sign
        bq[1] = 0xFFFFFFFFFFFFFFFFULL;                                // magnitude
        gp->addNode(bq.data());
    }
    gp->finalizeCSR();
    return gp;
}

// Query encoding matching node `t`'s sign so it is the exact nearest neighbor.
static std::vector<uint64_t> queryFor(int t) {
    return {0x1111111111111111ULL * static_cast<uint64_t>(t + 1), 0xFFFFFFFFFFFFFFFFULL};
}

// ---------------------------------------------------------------------------
// Test 1: overflow bookkeeping
// ---------------------------------------------------------------------------
void testOverflowBookkeeping() {
    std::cout << "testOverflowBookkeeping ... " << std::flush;
    auto gp = buildGraph(6);
    auto& g = *gp;

    EXPECT_TRUE(!g.hasAnyOverflow());
    EXPECT_EQ(g.getOverflow(2).size(), size_t(0));

    g.addOverflowEdge(2, 4);
    g.addOverflowEdge(2, 5);
    g.addOverflowEdge(3, 4);

    EXPECT_TRUE(g.hasAnyOverflow());
    auto ov2 = g.getOverflow(2);
    EXPECT_EQ(ov2.size(), size_t(2));
    EXPECT_EQ(ov2[0], 4u);
    EXPECT_EQ(ov2[1], 5u);
    EXPECT_EQ(g.getOverflow(3).size(), size_t(1));
    EXPECT_EQ(g.getOverflow(0).size(), size_t(0)); // untouched node

    std::cout << (g_failures ? "FAIL\n" : "OK\n");
}

// ---------------------------------------------------------------------------
// Test 2: consolidateOverflow folds into CSR and clears overflow
// ---------------------------------------------------------------------------
void testConsolidate() {
    std::cout << "testConsolidate ... " << std::flush;
    int before = g_failures;
    auto gp = buildGraph(6);
    auto& g = *gp;

    // Seed CSR edges: node 2 → {1}
    g.setNeighbors(2, {1});
    g.addOverflowEdge(2, 4);
    g.addOverflowEdge(2, 5);

    g.consolidateOverflow();
    EXPECT_TRUE(!g.hasAnyOverflow());

    auto nbrs = g.getNeighbors(2);
    std::vector<uint32_t> ids(nbrs.begin(), nbrs.end());
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids.size(), size_t(3));
    EXPECT_TRUE(std::find(ids.begin(), ids.end(), 1u) != ids.end());
    EXPECT_TRUE(std::find(ids.begin(), ids.end(), 4u) != ids.end());
    EXPECT_TRUE(std::find(ids.begin(), ids.end(), 5u) != ids.end());

    // Idempotent: second call is a no-op.
    g.consolidateOverflow();
    EXPECT_EQ(g.getNeighbors(2).size(), size_t(3));

    std::cout << (g_failures > before ? "FAIL\n" : "OK\n");
}

// ---------------------------------------------------------------------------
// Test 3: resetEdges clears stale overflow (graft/rebuild safety)
// ---------------------------------------------------------------------------
void testResetClearsOverflow() {
    std::cout << "testResetClearsOverflow ... " << std::flush;
    int before = g_failures;
    auto gp = buildGraph(6);
    auto& g = *gp;

    g.addOverflowEdge(2, 4);
    EXPECT_TRUE(g.hasAnyOverflow());

    std::vector<std::vector<uint32_t>> adj(6);
    adj[0] = {1};
    adj[1] = {2};
    g.resetEdges(adj);
    g.finalizeCSR();

    EXPECT_TRUE(!g.hasAnyOverflow());
    EXPECT_EQ(g.getOverflow(2).size(), size_t(0));

    std::cout << (g_failures > before ? "FAIL\n" : "OK\n");
}

// ---------------------------------------------------------------------------
// Test 4: a node reachable ONLY via an overflow backlink is found by route()
// ---------------------------------------------------------------------------
void testOverflowReachability() {
    std::cout << "testOverflowReachability ... " << std::flush;
    int before = g_failures;
    const int N = 6, T = 4; // T = target node, reachable only via overflow
    auto gp = buildGraph(N);
    auto& g = *gp;

    // CSR chain 0→1→2→3→5. Node T(4) has NO incoming CSR edge (unreachable via CSR).
    g.setNeighbors(0, {1});
    g.setNeighbors(1, {2});
    g.setNeighbors(2, {3});
    g.setNeighbors(3, {5});

    BeamSearcher searcher;
    searcher.gamma_enq = 1000.0f; // no pruning
    searcher.gamma_term = 1000.0f;
    searcher.k_prime_factor = 4.0f;

    auto q = queryFor(T);

    // Baseline: without overflow, T is unreachable from entry {0}.
    {
        auto res = searcher.route(q.data(), /*k=*/3, g, {0});
        bool found = std::find(res.begin(), res.end(), (uint32_t)T) != res.end();
        EXPECT_TRUE(!found); // T must NOT be reachable via CSR alone
    }

    // Add an overflow backlink 2 → T. Now the beam can reach T when expanding node 2.
    g.addOverflowEdge(2, T);
    {
        auto res = searcher.route(q.data(), /*k=*/3, g, {0});
        bool found = std::find(res.begin(), res.end(), (uint32_t)T) != res.end();
        EXPECT_TRUE(found); // T reachable via overflow backlink
    }

    std::cout << (g_failures > before ? "FAIL\n" : "OK\n");
}

int main() {
    std::cout << "=== SoAGraph Overflow Edge Tests ===\n";
    testOverflowBookkeeping();
    testConsolidate();
    testResetClearsOverflow();
    testOverflowReachability();
    if (g_failures == 0) {
        std::cout << "All overflow tests PASSED\n";
        return 0;
    }
    std::cout << g_failures << " test(s) FAILED\n";
    return 1;
}
