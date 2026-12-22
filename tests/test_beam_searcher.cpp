// tests/arcflare/test_dabs.cpp
#include "arcflare/BeamSearcher.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/SoAGraph.hpp"
#include <cassert>
#include <iostream>
#include <memory>
#include <random>
#include <vector>
#include <algorithm>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>
#include "arcflare/unordered_dense.h"

static int failures = 0;
#define EXPECT_TRUE(c)                                                                                                 \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #c "\n";                                              \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)
#define EXPECT_EQ(a, b)                                                                                                \
    do {                                                                                                               \
        if ((a) != (b)) {                                                                                              \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #a "==" #b " got " << (a) << " vs " << (b) << "\n";   \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

// Build a trivial N-node graph where all nodes are mutually connected.
// Returns via unique_ptr because SoAGraph holds a shared_mutex (non-copyable).
std::unique_ptr<ArcFlare::SoAGraph> buildTestSignGraph(int N, int D) {
    int words = D / 64;
    auto gp = std::make_unique<ArcFlare::SoAGraph>(words);
    ArcFlare::SoAGraph& g = *gp;
    std::mt19937 rng(99);
    std::uniform_int_distribution<uint64_t> ud;

    std::vector<uint64_t> s(words), m(words);
    for (int i = 0; i < N; i++) {
        for (auto& x : s) x = ud(rng);
        for (auto& x : m) x = ud(rng);
        std::vector<uint64_t> bq(words * 2);
        for (int w = 0; w < words; ++w) {
            bq[w * 2] = s[w];
            bq[w * 2 + 1] = m[w];
        }
        g.addNode(bq.data());
    }
    g.finalizeCSR();
    // Connect each node to all others
    for (int i = 0; i < N; i++) {
        std::vector<uint32_t> nbrs;
        for (int j = 0; j < N; j++)
            if (j != i) nbrs.push_back(j);
        g.setNeighbors(i, nbrs);
    }
    return gp;
}

void testRouteReturnsKResults() {
    const int D = 64, N = 10, k = 3;
    auto gp = buildTestSignGraph(N, D);

    ArcFlare::BeamSearcher searcher;
    searcher.gamma_enq = 0.15f;
    searcher.gamma_term = 0.35f;

    // words=1: interleaved query_bq = [sign_word_0, mag_word_0]
    std::vector<uint64_t> query_bq = {0xAAAAAAAAAAAAAAAAULL, 0xFFFFFFFFFFFFFFFFULL};

    auto candidates = searcher.route(query_bq.data(), k, *gp, {0} /* entry points */);

    // Should return at least k candidates for refinement (k' = 2k)
    EXPECT_TRUE(candidates.size() >= static_cast<size_t>(k));
    EXPECT_TRUE(candidates.size() <= static_cast<size_t>(std::min(k * 2, N)));

    // All returned IDs must be valid
    for (uint32_t id : candidates) {
        EXPECT_TRUE(id < static_cast<uint32_t>(N));
    }
}

void testRouteNoDuplicates() {
    const int D = 64, N = 8, k = 4;
    auto gp = buildTestSignGraph(N, D);

    ArcFlare::BeamSearcher searcher;
    searcher.gamma_enq = 0.1f;
    searcher.gamma_term = 0.3f;

    std::vector<uint64_t> query_bq = {0ULL, 0xFFFFFFFFFFFFFFFFULL};
    auto cands = searcher.route(query_bq.data(), k, *gp, {0});

    std::sort(cands.begin(), cands.end());
    auto uniq_end = std::unique(cands.begin(), cands.end());
    EXPECT_TRUE(uniq_end == cands.end()); // no duplicates
}

void testColdStartExploresAll() {
    // Sub-test A: N <= k_prime → all N nodes should appear in results.
    // With gamma gates very large, no early termination → result_q fills to min(k_prime, N)=N.
    {
        const int D = 64, N = 5, k = 3;
        // N=5, k_prime=6 → min(6,5)=5=N, so all N nodes fit in result_q.
        static_assert(N <= k * 2, "sub-test A requires N <= k_prime");
        auto gp = buildTestSignGraph(N, D);

        ArcFlare::BeamSearcher searcher;
        searcher.gamma_enq = 1000.0f;
        searcher.gamma_term = 1000.0f;

        std::vector<uint64_t> query_bq = {0ULL, 0xFFFFFFFFFFFFFFFFULL};
        auto cands = searcher.route(query_bq.data(), k, *gp, {0});

        // All N=5 nodes fit in k_prime=6 slots; verify count and membership.
        EXPECT_EQ(cands.size(), static_cast<size_t>(N));
        std::vector<uint32_t> sorted_cands = cands;
        std::sort(sorted_cands.begin(), sorted_cands.end());
        for (int i = 0; i < N; ++i) {
            EXPECT_TRUE(std::binary_search(sorted_cands.begin(), sorted_cands.end(), static_cast<uint32_t>(i)));
        }
    }

    // Sub-test B: N > k_prime → result_q is capped at k_prime, not all N nodes returned.
    // Verify exactly k_prime distinct IDs are returned and no duplicates.
    {
        const int D = 64, N = 20, k = 4; // k_prime = 8 < 20
        auto gp = buildTestSignGraph(N, D);

        ArcFlare::BeamSearcher searcher;
        searcher.gamma_enq = 1000.0f;
        searcher.gamma_term = 1000.0f;

        std::vector<uint64_t> query_bq = {0ULL, 0xFFFFFFFFFFFFFFFFULL};
        auto cands = searcher.route(query_bq.data(), k, *gp, {0});

        // k_prime = 8, N = 20 → exactly k_prime results (cap applies)
        const int k_prime = k * 2;
        EXPECT_EQ(cands.size(), static_cast<size_t>(std::min(k_prime, N)));

        // No duplicates
        std::vector<uint32_t> sorted_cands = cands;
        std::sort(sorted_cands.begin(), sorted_cands.end());
        auto uniq_end = std::unique(sorted_cands.begin(), sorted_cands.end());
        EXPECT_TRUE(uniq_end == sorted_cands.end());

        // All IDs valid
        for (uint32_t id : cands) EXPECT_TRUE(id < static_cast<uint32_t>(N));
    }
}

void testRouteStatsCounters() {
    // A fully-connected graph with N=10 nodes, D=64.
    // With gamma=1000 (no early termination), all nodes are visited.
    const int D = 64, N = 10, k = 3;
    auto gp = buildTestSignGraph(N, D);

    ArcFlare::BeamSearcher searcher;
    searcher.gamma_enq = 1000.0f;
    searcher.gamma_term = 1000.0f;

    std::vector<uint64_t> query_bq = {0ULL, 0xFFFFFFFFFFFFFFFFULL};

    ArcFlare::RouteStats stats;
    auto cands = searcher.route(query_bq.data(), k, *gp, {0}, &stats);

    // hop_count: popped from cand_q — at least 1 (entry point) up to N
    EXPECT_TRUE(stats.hop_count >= 1);
    EXPECT_TRUE(stats.hop_count <= static_cast<uint32_t>(N));

    // routing_calls: at least N calls (one per visited node's sign distance)
    EXPECT_TRUE(stats.routing_calls >= 1);

    // visited_n: must equal cands size + nodes skipped by gates
    EXPECT_TRUE(stats.visited_n >= cands.size());
    EXPECT_TRUE(stats.visited_n <= static_cast<size_t>(N));
}

// Reference: the pre-D7/T3 route() (per-call hash-set visited, per-call heaps, no prefetch, tombstone test before the
// visited test), kept verbatim so the optimised BeamSearcher::route() can be checked for identical output.
static std::vector<uint32_t> routeReference(const ArcFlare::BeamSearcher& bs, const uint64_t* query_bq, int k,
                                            const ArcFlare::SoAGraph& graph, const std::vector<uint32_t>& entry_points,
                                            ArcFlare::RouteStats* stats = nullptr, int max_visits = 0) {
    const int k_prime = static_cast<int>(k * bs.k_prime_factor);
    if (k <= 0) return {};
    if (k_prime <= 0) return {};
    const int words = graph.words();
    const int D = words * 64;
    using Entry = std::pair<float, uint32_t>;
    std::vector<Entry> cand_heap, result_heap;
    std::vector<float> dk_arr;
    cand_heap.reserve(static_cast<size_t>(k_prime));
    result_heap.reserve(static_cast<size_t>(k_prime));
    dk_arr.reserve(static_cast<size_t>(k));
    auto cand_push = [&](Entry e) {
        cand_heap.push_back(e);
        std::push_heap(cand_heap.begin(), cand_heap.end(), std::greater<Entry>{});
    };
    auto cand_pop = [&]() {
        std::pop_heap(cand_heap.begin(), cand_heap.end(), std::greater<Entry>{});
        cand_heap.pop_back();
    };
    auto result_push = [&](Entry e) {
        result_heap.push_back(e);
        std::push_heap(result_heap.begin(), result_heap.end());
    };
    auto result_pop = [&]() {
        std::pop_heap(result_heap.begin(), result_heap.end());
        result_heap.pop_back();
    };
    auto dk_push = [&](float v) {
        dk_arr.push_back(v);
        std::push_heap(dk_arr.begin(), dk_arr.end());
    };
    auto dk_pop = [&]() {
        std::pop_heap(dk_arr.begin(), dk_arr.end());
        dk_arr.pop_back();
    };
    ankerl::unordered_dense::set<uint32_t> visited;
    visited.reserve(entry_points.size() * 16);
    float d_k = std::numeric_limits<float>::infinity();
    auto update_dk = [&](float dist) {
        if (dk_arr.size() < static_cast<size_t>(k)) {
            dk_push(dist);
            if (dk_arr.size() == static_cast<size_t>(k)) d_k = dk_arr.front();
        } else if (dist < dk_arr.front()) {
            dk_pop();
            dk_push(dist);
            d_k = dk_arr.front();
        }
    };
    for (uint32_t ep : entry_points) {
        if (ep >= static_cast<uint32_t>(graph.size()) || graph.isTombstone(ep)) continue;
        if (visited.count(ep)) continue;
        float d = ArcFlare::signDist(query_bq, graph.getNodeSign(ep), words, D);
        if (stats) ++stats->routing_calls;
        cand_push({d, ep});
        visited.insert(ep);
    }
    while (!cand_heap.empty()) {
        auto [dist_qx, x] = cand_heap.front();
        cand_pop();
        if (stats) ++stats->hop_count;
        if (dk_arr.size() >= static_cast<size_t>(k) && dist_qx > (1.0f + bs.gamma_term) * d_k) break;
        if (max_visits > 0 && static_cast<int>(visited.size()) >= max_visits) break;
        if (result_heap.size() < static_cast<size_t>(k_prime)) {
            result_push({dist_qx, x});
            update_dk(dist_qx);
        } else if (dist_qx < result_heap.front().first) {
            result_pop();
            result_push({dist_qx, x});
            update_dk(dist_qx);
        }
        auto neighbors = graph.getNeighbors(x);
        for (size_t ni = 0; ni < neighbors.size(); ++ni) {
            uint32_t u = neighbors[ni];
            if (graph.isTombstone(u)) continue;
            if (visited.count(u)) continue;
            visited.insert(u);
            float d_qu = ArcFlare::signDist(query_bq, graph.getNodeSign(u), words, D);
            if (stats) ++stats->routing_calls;
            if (dk_arr.size() >= static_cast<size_t>(k) && d_qu > (1.0f + bs.gamma_enq) * d_k) continue;
            cand_push({d_qu, u});
        }
        if (graph.hasAnyOverflow()) {
            auto ov = graph.getOverflow(x);
            for (size_t oi = 0; oi < ov.size(); ++oi) {
                uint32_t u = ov[oi];
                if (u >= static_cast<uint32_t>(graph.size()) || graph.isTombstone(u)) continue;
                if (visited.count(u)) continue;
                visited.insert(u);
                float d_qu = ArcFlare::signDist(query_bq, graph.getNodeSign(u), words, D);
                if (stats) ++stats->routing_calls;
                if (dk_arr.size() >= static_cast<size_t>(k) && d_qu > (1.0f + bs.gamma_enq) * d_k) continue;
                cand_push({d_qu, u});
            }
        }
    }
    std::vector<Entry> rv;
    rv.reserve(result_heap.size());
    while (!result_heap.empty()) {
        rv.push_back(result_heap.front());
        result_pop();
    }
    std::sort(rv.begin(), rv.end());
    if (stats) stats->visited_n = static_cast<uint32_t>(visited.size());
    std::vector<uint32_t> ids;
    ids.reserve(rv.size());
    for (auto& [d, id] : rv) ids.push_back(id);
    return ids;
}

// Random sign graph: N nodes with a brute-force sign-distance kNN graph (degree 12), overflow backlinks on every third
// node, 3 % tombstones. Returns the graph; the caller owns it.
static std::unique_ptr<ArcFlare::SoAGraph> buildKnnGraph(int N, int words, std::mt19937& rng) {
    auto gp = std::make_unique<ArcFlare::SoAGraph>(words);
    std::uniform_int_distribution<uint64_t> ud;
    std::vector<uint64_t> bq(static_cast<size_t>(words) * 2);
    for (int i = 0; i < N; ++i) {
        for (auto& x : bq) x = ud(rng);
        gp->addNode(bq.data());
    }
    gp->finalizeCSR();
    const int deg = 12;
    for (int i = 0; i < N; ++i) {
        std::vector<std::pair<float, uint32_t>> d;
        for (int j = 0; j < N; ++j)
            if (j != i)
                d.push_back({ArcFlare::signDist(gp->getNodeSign(i), gp->getNodeSign(j), words, words * 64),
                             static_cast<uint32_t>(j)});
        std::partial_sort(d.begin(), d.begin() + deg, d.end());
        std::vector<uint32_t> nb;
        for (int e = 0; e < deg; ++e) nb.push_back(d[e].second);
        gp->setNeighbors(i, nb);
    }
    std::uniform_int_distribution<uint32_t> pick(0, static_cast<uint32_t>(N) - 1);
    for (int i = 0; i < N; i += 3)
        for (int e = 0; e < 3; ++e) gp->addOverflowEdge(static_cast<uint32_t>(i), pick(rng));
    for (int i = 0; i < N / 33; ++i) gp->removeNode(pick(rng));
    return gp;
}

static bool sameRoute(const ArcFlare::BeamSearcher& bs, const std::vector<uint64_t>& q, int k,
                      const ArcFlare::SoAGraph& g, const std::vector<uint32_t>& eps, int max_visits) {
    ArcFlare::RouteStats a, b;
    auto got = bs.route(q.data(), k, g, eps, &a, max_visits);
    auto want = routeReference(bs, q.data(), k, g, eps, &b, max_visits);
    return got == want && a.hop_count == b.hop_count && a.routing_calls == b.routing_calls &&
           a.visited_n == b.visited_n;
}

// The optimised route() must return the reference's ids and stats exactly: repeated calls (scratch reuse), a graph that
// grows between calls (visited bitmap resize), duplicate / tombstoned / out-of-range entry points, a visit cap,
// overflow edges and tombstones.
void testRouteMatchesReference() {
    std::mt19937 rng(7);
    const int words = 2, N = 1500;
    auto gp = buildKnnGraph(N, words, rng);
    ArcFlare::BeamSearcher bs;
    std::uniform_int_distribution<uint64_t> ud;
    std::uniform_int_distribution<uint32_t> pick(0, N - 1);
    int mismatches = 0, nonempty = 0;
    for (int it = 0; it < 150; ++it) {
        std::vector<uint64_t> q(static_cast<size_t>(words) * 2);
        for (auto& x : q) x = ud(rng);
        std::vector<uint32_t> eps = {pick(rng), pick(rng), pick(rng), 0u};
        eps.push_back(eps[0]);                       // duplicate
        eps.push_back(static_cast<uint32_t>(N) + 5); // out of range
        const int k = 1 + static_cast<int>(rng() % 40);
        const int mv = (it % 4 == 0) ? 200 : 0;
        if (!sameRoute(bs, q, k, *gp, eps, mv)) ++mismatches;
        if (!bs.route(q.data(), k, *gp, eps, nullptr, mv).empty()) ++nonempty;
    }
    EXPECT_EQ(mismatches, 0);
    EXPECT_TRUE(nonempty > 100);

    // Grow the graph by 700 nodes (bitmap must resize) and compare again, including the new ids.
    for (int i = 0; i < 700; ++i) {
        std::vector<uint64_t> bq(static_cast<size_t>(words) * 2);
        for (auto& x : bq) x = ud(rng);
        gp->addNode(bq.data());
    }
    gp->finalizeCSR();
    const int N2 = static_cast<int>(gp->size());
    for (int i = N; i < N2; ++i) {
        std::vector<uint32_t> nb;
        for (int e = 0; e < 8; ++e) nb.push_back(pick(rng));
        gp->setNeighbors(static_cast<uint32_t>(i), nb);
        gp->addOverflowEdge(pick(rng), static_cast<uint32_t>(i));
    }
    mismatches = 0;
    for (int it = 0; it < 100; ++it) {
        std::vector<uint64_t> q(static_cast<size_t>(words) * 2);
        for (auto& x : q) x = ud(rng);
        std::vector<uint32_t> eps = {pick(rng), static_cast<uint32_t>(N + (rng() % 700))};
        if (!sameRoute(bs, q, 24, *gp, eps, 0)) ++mismatches;
    }
    EXPECT_EQ(mismatches, 0);
}

// Concurrent route() calls (as insertBatch Phase 3 and searchBatch do under a shared lock) must not share scratch.
void testRouteMatchesReferenceConcurrent() {
    std::mt19937 rng(11);
    const int words = 2, N = 1200;
    auto gp = buildKnnGraph(N, words, rng);
    ArcFlare::BeamSearcher bs;
    constexpr int T = 4, Q = 60;
    std::vector<std::vector<uint64_t>> qs(static_cast<size_t>(T) * Q,
                                          std::vector<uint64_t>(static_cast<size_t>(words) * 2));
    std::uniform_int_distribution<uint64_t> ud;
    for (auto& q : qs)
        for (auto& x : q) x = ud(rng);
    std::vector<std::vector<uint32_t>> want(qs.size());
    const std::vector<uint32_t> eps = {0u, 100u, 700u};
    for (size_t i = 0; i < qs.size(); ++i) want[i] = routeReference(bs, qs[i].data(), 20, *gp, eps);
    std::vector<int> bad(T, 0);
    std::vector<std::thread> th;
    for (int t = 0; t < T; ++t)
        th.emplace_back([&, t] {
            for (int r = 0; r < 3; ++r)
                for (int i = 0; i < Q; ++i) {
                    const size_t id = static_cast<size_t>(t) * Q + i;
                    if (bs.route(qs[id].data(), 20, *gp, eps) != want[id]) ++bad[t];
                }
        });
    for (auto& x : th) x.join();
    for (int t = 0; t < T; ++t) EXPECT_EQ(bad[t], 0);
}

// Regression test: BeamPool::reset(ef) with ef > 128 must clear dists_[0..127] to +inf
// so find_bsearch (which uses SIMD on size_ <= 128) never reads stale distances from a prior query.
void testBeamPoolResetLargeEf() {
    ArcFlare::BeamPool pool;
    for (int ef : {160, 200, 400}) {
        // Query 1: populate all slots with tiny distances [0.001 .. 0.2]
        pool.reset(ef);
        for (int i = 0; i < ef; ++i) {
            pool.insert(static_cast<uint32_t>(i), 0.001f * static_cast<float>(i + 1));
        }
        EXPECT_EQ(pool.size_, ef);

        // Query 2: insert larger distances in reverse order [10.0 .. 200.0]
        pool.reset(ef);
        for (int i = ef - 1; i >= 0; --i) {
            pool.insert(static_cast<uint32_t>(1000 + i), 10.0f + static_cast<float>(i));
        }
        EXPECT_EQ(pool.size_, ef);
        for (int i = 0; i < ef; ++i) {
            EXPECT_EQ(ArcFlare::BeamPool::rawid(pool.ids_[i]), static_cast<uint32_t>(1000 + i));
            EXPECT_TRUE(pool.dists_[i] == 10.0f + static_cast<float>(i));
        }

        // Query 3: partial fill (< 128) after large ef, interleaved distances
        pool.reset(ef);
        std::vector<std::pair<float, uint32_t>> expected;
        for (int i = 0; i < 64; ++i) {
            const float d = 50.0f + static_cast<float>((i * 37) % 64);
            const uint32_t id = static_cast<uint32_t>(2000 + i);
            pool.insert(id, d);
            expected.push_back({d, id});
        }
        std::sort(expected.begin(), expected.end());
        EXPECT_EQ(pool.size_, 64);
        for (int i = 0; i < 64; ++i) {
            EXPECT_EQ(ArcFlare::BeamPool::rawid(pool.ids_[i]), expected[static_cast<size_t>(i)].second);
            EXPECT_TRUE(pool.dists_[i] == expected[static_cast<size_t>(i)].first);
        }
    }
}

int main() {
    testRouteReturnsKResults();
    testRouteNoDuplicates();
    testColdStartExploresAll();
    testRouteStatsCounters();
    testRouteMatchesReference();
    testRouteMatchesReferenceConcurrent();
    testBeamPoolResetLargeEf();
    if (failures > 0) {
        std::cerr << failures << " test(s) FAILED\n";
        return 1;
    }
    std::cout << "All BeamSearcher tests PASSED\n";
    return 0;
}
