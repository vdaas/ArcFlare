// tests/test_small_n_batch.cpp
//
// insertBatch() on a small multi-tier index (src/SmallN.cpp).
//   Part A: a few-point index grown by one batch stays navigable: every live node is reachable from entry_points_
//           (layer 0) and search matches an exact scan (distance-threshold recall >= 0.95, top-1 >= 0.9), for L2,
//           Angular and InnerProduct. Before the fix 11 of 38 new nodes had no edges at all (base 4, batch 38).
//   Part B: negative cases: the repair is NOT engaged above kSmallNMaxBefore nodes, above kSmallNMaxAfter after the
//           batch, for max_edges <= 0 (vector-only ingest) and for a non-multi-tier index. "Engaged" is observed as
//           "no overflow backlinks left and < 5% unreachable": the exact rebuild replaces all edges, the regular
//           batch path leaves backlinks in the overflow lists (or, with edgeless entries, unreachable nodes).
//   Part C: engaged batches keep the insertBatch contract: contiguous ids, stored fp16 rows, index stays multi-tier.
//
// Private members are reached via `#define private public` around `arcflare/Index.hpp` only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <utility>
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
#define EXPECT_MSG(c, msg)                                                                                             \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #c " | " << msg << "\n";                              \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

using ArcFlare::ArcFlareIndex;
using ArcFlare::MetricType;
using ArcFlare::SearchContext;
using ArcFlare::SearchParameters;

namespace {

ArcFlareIndex::Property makeProp(int D, MetricType m, int n0, int max_edges = 32) {
    ArcFlareIndex::Property p;
    p.dimension = D;
    p.n_entry_points = 8;
    p.max_edges = max_edges;
    p.k_clusters = std::max(1, std::min(32, n0 / 4));
    p.metric = m;
    return p;
}

// Smaller is better. L2: squared distance, Angular: -cos, IP: -dot.
double score(MetricType m, const std::vector<float>& q, const std::vector<float>& x) {
    double dot = 0, qq = 0, xx = 0, d2 = 0;
    for (size_t j = 0; j < q.size(); ++j) {
        const double t = (double)q[j] - x[j];
        d2 += t * t;
        dot += (double)q[j] * x[j];
        qq += (double)q[j] * q[j];
        xx += (double)x[j] * x[j];
    }
    if (m == MetricType::L2) return d2;
    if (m == MetricType::InnerProduct) return -dot;
    return -dot / std::sqrt(std::max(1e-30, qq * xx));
}

// Share of live nodes that BFS over CSR + overflow from entry_points_ cannot reach.
double unreachedFrac(const ArcFlareIndex& idx) {
    const auto& g = *idx.graph_;
    const uint32_t N = static_cast<uint32_t>(g.size());
    std::vector<char> seen(N, 0);
    std::vector<uint32_t> st;
    for (uint32_t ep : idx.entry_points_)
        if (ep < N && !seen[ep]) {
            seen[ep] = 1;
            st.push_back(ep);
        }
    while (!st.empty()) {
        const uint32_t v = st.back();
        st.pop_back();
        auto visit = [&](uint32_t x) {
            if (x < N && !seen[x]) {
                seen[x] = 1;
                st.push_back(x);
            }
        };
        for (uint32_t x : g.getNeighbors(v)) visit(x);
        for (uint32_t x : g.getOverflow(v)) visit(x);
    }
    uint32_t miss = 0;
    for (uint32_t i = 0; i < N; ++i) miss += !seen[i];
    return N ? static_cast<double>(miss) / N : 0.0;
}

struct Quality {
    double recall, top1;
};

// Distance-threshold recall@k and top-1 over `qs` against an exact scan of `data` (ties and fp16 rounding do not count
// as misses: a hit is a result whose exact score is within 1e-3 relative of the k-th best).
Quality measure(const ArcFlareIndex& idx, MetricType m, const std::vector<std::vector<float>>& data,
                const std::vector<std::vector<float>>& qs, int k) {
    SearchParameters sp;
    sp.k = k;
    sp.ef = 64;
    sp.n_cluster_probe = 8;
    SearchContext ctx;
    double rsum = 0, tsum = 0;
    for (const auto& q : qs) {
        std::vector<double> sc;
        for (const auto& x : data) sc.push_back(score(m, q, x));
        std::vector<double> sorted = sc;
        std::sort(sorted.begin(), sorted.end());
        const int want = std::min<int>(k, static_cast<int>(data.size()));
        const double kth = sorted[want - 1];
        const double tol = 1e-3 * std::fabs(kth) + 1e-4;
        auto res = idx.search(q, sp, ctx);
        int hits = 0;
        for (const auto& r : res) hits += r.id < sc.size() && sc[r.id] <= kth + tol;
        rsum += static_cast<double>(hits) / want;
        tsum +=
            !res.empty() && res[0].id < sc.size() && sc[res[0].id] <= sorted[0] + 1e-3 * std::fabs(sorted[0]) + 1e-4;
    }
    return {rsum / qs.size(), tsum / qs.size()};
}

std::vector<std::vector<float>> gauss(std::mt19937& rng, int n, int D) {
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<std::vector<float>> v(n, std::vector<float>(D));
    for (auto& x : v)
        for (auto& e : x) e = g(rng);
    return v;
}

const char* mname(MetricType m) {
    return m == MetricType::L2 ? "L2" : m == MetricType::Angular ? "Angular" : "IP";
}

// Part A
void testSmallBatchNavigable() {
    const MetricType metrics[] = {MetricType::L2, MetricType::Angular, MetricType::InnerProduct};
    const std::pair<int, int> cfgs[] = {{3, 4}, {16, 7}, {64, 2}, {100, 12}, {7, 1}, {33, 9}}; // {D, n0}
    const int batches[] = {38, 60, 1, 150};
    for (MetricType m : metrics) {
        for (auto [D, n0] : cfgs) {
            for (int bsz : batches) {
                std::mt19937 rng(1000u + D * 31u + n0 * 7u + bsz);
                auto data = gauss(rng, n0, D);
                auto idx = qcbtest::buildMTWithProp(data, D, makeProp(D, m, n0), true, 1);
                auto batch = gauss(rng, bsz, D);
                auto flat = qcbtest::flatFromVecs(batch);
                idx.insertBatch(flat.data(), bsz, 1);
                data.insert(data.end(), batch.begin(), batch.end());
                const std::string tag = std::string(mname(m)) + " D=" + std::to_string(D) +
                                        " n0=" + std::to_string(n0) + " batch=" + std::to_string(bsz);
                EXPECT_MSG(idx.nodeCount() == data.size(), tag);
                EXPECT_MSG(unreachedFrac(idx) == 0.0, tag << " unreached=" << unreachedFrac(idx));
                std::vector<std::vector<float>> qs(data.begin(), data.end());
                auto fresh = gauss(rng, 16, D);
                qs.insert(qs.end(), fresh.begin(), fresh.end());
                const Quality q = measure(idx, m, data, qs, 10);
                EXPECT_MSG(q.recall >= 0.95, tag << " recall=" << q.recall);
                EXPECT_MSG(q.top1 >= 0.9, tag << " top1=" << q.top1);
            }
        }
    }
}

// Repaired <=> no overflow backlinks left (the exact rebuild replaces all edges) and < 5% of the nodes unreachable. The
// regular batch path leaves backlinks in the overflow lists, or, when the entries are edgeless batch nodes, leaves
// nodes unreachable.
bool engaged(const ArcFlareIndex& idx) {
    return !idx.graph_->hasAnyOverflow() && unreachedFrac(idx) < 0.05;
}

ArcFlareIndex buildAndBatch(int n0, int bsz, int D = 8, bool multi_tier = true, int max_edges = 32) {
    std::mt19937 rng(77u + n0 + bsz);
    auto data = gauss(rng, n0, D);
    auto idx = qcbtest::buildMTWithProp(data, D, makeProp(D, MetricType::L2, n0, max_edges), multi_tier, 1);
    auto flat = qcbtest::flatFromVecs(gauss(rng, bsz, D));
    idx.insertBatch(flat.data(), bsz, 1);
    return idx;
}

// Part B
void testNotEngaged() {
    EXPECT_TRUE(engaged(buildAndBatch(10, 20)));  // control: small multi-tier index is repaired
    EXPECT_TRUE(engaged(buildAndBatch(64, 10)));  // boundary: exactly kSmallNMaxBefore nodes before the batch
    EXPECT_TRUE(!engaged(buildAndBatch(65, 10))); // one above: regular path, backlinks stay in overflow
    EXPECT_TRUE(!engaged(buildAndBatch(100, 40)));
    EXPECT_TRUE(engaged(buildAndBatch(10, 2038)));  // total exactly kSmallNMaxAfter
    EXPECT_TRUE(!engaged(buildAndBatch(10, 2039))); // total one above kSmallNMaxAfter
    {                                               // max_edges <= 0: vector-only ingest, no graph work at all
        auto idx = buildAndBatch(10, 30, 8, true, 0);
        EXPECT_TRUE(idx.nodeCount() == 40);
        EXPECT_TRUE(idx.graph_->edgeCount() == 0);
    }
    { // non-multi-tier index: rebuildGraphBruteForce would throw, so the guard must not engage
        bool threw = false;
        try {
            auto idx = buildAndBatch(10, 30, 8, false);
            EXPECT_TRUE(idx.nodeCount() == 40 && !idx.hasMultiTier());
        } catch (const std::exception&) {
            threw = true;
        }
        EXPECT_TRUE(!threw);
    }
}

// Part C
void testBatchContract() {
    const int D = 12, n0 = 5, bsz = 30;
    std::mt19937 rng(5);
    auto data = gauss(rng, n0, D);
    auto idx = qcbtest::buildMTWithProp(data, D, makeProp(D, MetricType::L2, n0), true, 1);
    auto batch = gauss(rng, bsz, D);
    auto flat = qcbtest::flatFromVecs(batch);
    idx.insertBatch(flat.data(), bsz, 1);
    EXPECT_TRUE(idx.nodeCount() == static_cast<size_t>(n0 + bsz));
    EXPECT_TRUE(idx.hasMultiTier());
    const uint16_t* raw = idx.rawFlat();
    bool rows_ok = true;
    for (int i = 0; i < bsz && rows_ok; ++i)
        for (int j = 0; j < D; ++j) {
            const float got = ArcFlare::fp16_to_float(raw[static_cast<size_t>(n0 + i) * D + j]);
            if (std::fabs(got - batch[i][j]) > 2e-3f * std::fabs(batch[i][j]) + 2e-3f) {
                rows_ok = false;
                break;
            }
        }
    EXPECT_TRUE(rows_ok); // ids n0..n0+bsz-1 are the batch rows, in order
    // A second small batch on the grown index keeps working and ids continue.
    auto flat2 = qcbtest::flatFromVecs(gauss(rng, 7, D));
    idx.insertBatch(flat2.data(), 7, 1);
    EXPECT_TRUE(idx.nodeCount() == static_cast<size_t>(n0 + bsz + 7));
    EXPECT_TRUE(unreachedFrac(idx) == 0.0);
}

} // namespace

int main() {
    testSmallBatchNavigable();
    testNotEngaged();
    testBatchContract();
    if (g_failures) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "test_small_n_batch: OK\n";
    return 0;
}
