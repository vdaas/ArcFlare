// tests/test_insert_sq4u_cand.cpp
//
// D7/T3: opt-in SQ4U candidate beam for insert()/insertBatch() (setInsertSq4uCandidates).
//   C1  the beam itself: ids < limit only, no duplicates, no tombstones, true nearest neighbours found, returns false
//       when it cannot serve (no SQ4U store, limit beyond the stored records, ef <= 0).
//   C2  default off / fallback: flag off, and flag on without an SQ4U store, give a graph identical to the untouched
//       route() path (insert() and insertBatch()).
//   C3  flag on: insert() and insertBatch() link new nodes to their true nearest neighbours at least as well as route()
//       does (minus a small tolerance), every new node has forward edges and an in-edge, and the SQ4U path really ran.
//   C4  with an upper hierarchy attached the beam still returns the true nearest neighbours (seeded through descend).
// Private members are reached via `#define private public` around Index.hpp only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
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
#define CHECK(c, ...)                                                                                                  \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::fprintf(stderr, "%s:%d FAIL %s: ", __FILE__, __LINE__, #c);                                           \
            std::fprintf(stderr, "" __VA_ARGS__);                                                                      \
            std::fprintf(stderr, "\n");                                                                                \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

using ArcFlare::ArcFlareIndex;

static ArcFlareIndex::Property makeProp(int D) {
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 32;
    prop.metric = ArcFlare::MetricType::L2;
    return prop;
}

static ArcFlareIndex build(const std::vector<std::vector<float>>& base, int D, bool sq4u) {
    auto idx = qcbtest::buildMTWithProp(base, D, makeProp(D), /*multi_tier=*/true, 1);
    if (sq4u) idx.buildSQ4U();
    return idx;
}

static std::vector<std::vector<uint32_t>> forwardLists(const ArcFlareIndex& idx) {
    std::vector<std::vector<uint32_t>> out(idx.graph_->size());
    for (uint32_t v = 0; v < idx.graph_->size(); ++v) {
        for (uint32_t x : idx.graph_->getNeighbors(v)) out[v].push_back(x);
        out[v].push_back(0xFFFFFFFFu); // separator: CSR | overflow
        for (uint32_t x : idx.graph_->getOverflow(v)) out[v].push_back(x);
    }
    return out;
}

// Mean fraction of the true `k` nearest base vectors found in the new node's forward list (CSR edges).
static double neighbourRecall(const ArcFlareIndex& idx, const std::vector<std::vector<float>>& base,
                              const std::vector<std::vector<float>>& extra, int k) {
    double hit = 0;
    size_t tot = 0;
    for (size_t e = 0; e < extra.size(); ++e) {
        const auto truth = qcbtest::bruteKNN(extra[e], base, k);
        std::set<uint32_t> fwd;
        for (uint32_t x : idx.graph_->getNeighbors(static_cast<uint32_t>(base.size() + e))) fwd.insert(x);
        for (uint32_t t : truth) hit += fwd.count(t);
        tot += truth.size();
    }
    return hit / static_cast<double>(tot);
}

static std::vector<float> asFlat(const std::vector<std::vector<float>>& v) {
    return qcbtest::flatFromVecs(v);
}

int main() {
    const int D = 128, N0 = 2000, M = 120;
    const auto all = qcbtest::clusteredVecs(N0 + M, D, 31337);
    const std::vector<std::vector<float>> base(all.begin(), all.begin() + N0), extra(all.begin() + N0, all.end());

    // ---- C1: the beam ----
    {
        auto idx = build(base, D, true);
        // new rows are appended by insert(); use a stored fp16 row of the existing graph as the "new" row to query
        // with an explicit limit, so limit < graph size exercises the id filter.
        const uint32_t limit = 1500;
        int found_top1 = 0, found_top10 = 0, q = 0;
        for (uint32_t row = 1500; row < 1500 + 60; ++row, ++q) {
            std::vector<uint32_t> out;
            CHECK(idx.sq4uInsertCandidates(row, limit, 64, out), "beam refused a serviceable request");
            CHECK(!out.empty() && out.size() <= 64, "size %zu", out.size());
            std::set<uint32_t> u(out.begin(), out.end());
            CHECK(u.size() == out.size(), "duplicate candidate ids");
            for (uint32_t id : out) CHECK(id < limit, "id %u >= limit", id);
            const std::vector<std::vector<float>> sub(base.begin(), base.begin() + limit);
            const auto truth = qcbtest::bruteKNN(base[row], sub, 10);
            found_top1 += u.count(truth[0]);
            for (uint32_t t : truth) found_top10 += u.count(t);
        }
        std::cout << "[C1] beam ef=64: top1 " << found_top1 << "/" << q << "  top10 " << found_top10 << "/" << q * 10
                  << "\n";
        CHECK(found_top1 >= q * 95 / 100, "top1 recall %d/%d", found_top1, q);
        CHECK(found_top10 >= q * 10 * 90 / 100, "top10 recall %d/%d", found_top10, q * 10);

        // tombstones are never returned
        std::vector<uint32_t> before;
        CHECK(idx.sq4uInsertCandidates(1600, limit, 64, before), "refused");
        for (size_t i = 0; i < 10 && i < before.size(); ++i) idx.graph_->removeNode(before[i]);
        std::vector<uint32_t> after;
        CHECK(idx.sq4uInsertCandidates(1600, limit, 64, after), "refused after remove");
        for (uint32_t id : after) CHECK(!idx.graph_->isTombstone(id), "tombstone %u returned", id);

        // refusals
        std::vector<uint32_t> o;
        CHECK(!idx.sq4uInsertCandidates(1600, limit, 0, o) && o.empty(), "ef=0 must refuse");
        CHECK(!idx.sq4uInsertCandidates(1600, 0, 8, o), "limit=0 must refuse");
        CHECK(!idx.sq4uInsertCandidates(1600, static_cast<uint32_t>(N0) + 50, 8, o),
              "limit beyond stored records must refuse");
        auto nostore = build(base, D, false);
        CHECK(!nostore.sq4uInsertCandidates(1600, limit, 64, o), "no SQ4U store must refuse");
    }

    // ---- C4: seeded through an upper hierarchy ----
    {
        auto idx = build(base, D, true);
        idx.buildNativeUpper();
        CHECK(idx.hasHnswUpper(), "native upper missing");
        int found_top1 = 0, q = 0;
        for (uint32_t row = 1500; row < 1500 + 60; ++row, ++q) {
            std::vector<uint32_t> out;
            CHECK(idx.sq4uInsertCandidates(row, 1500, 64, out), "refused with hierarchy");
            const std::vector<std::vector<float>> sub(base.begin(), base.begin() + 1500);
            const auto truth = qcbtest::bruteKNN(base[row], sub, 1);
            found_top1 += std::count(out.begin(), out.end(), truth[0]);
        }
        std::cout << "[C4] hierarchy-seeded beam: top1 " << found_top1 << "/" << q << "\n";
        CHECK(found_top1 >= q * 95 / 100, "top1 recall %d/%d", found_top1, q);
    }

    // ---- C2: default off and fallback give the route() graph ----
    {
        for (const bool batch : {false, true}) {
            auto ref = build(base, D, true);
            auto off = build(base, D, true);
            off.setInsertSq4uCandidates(false, 64);
            auto bare = build(base, D, false); // flag on, no SQ4U store -> fallback
            bare.setInsertSq4uCandidates(true, 64);
            auto bare_ref = build(base, D, false);
            const auto flat = asFlat(extra);
            for (ArcFlareIndex* p : {&ref, &off, &bare, &bare_ref}) {
                if (batch)
                    p->insertBatch(flat.data(), M, 1);
                else
                    for (const auto& v : extra) p->insert(v);
            }
            CHECK(forwardLists(ref) == forwardLists(off), "%s: flag off differs from default",
                  batch ? "batch" : "single");
            CHECK(forwardLists(bare) == forwardLists(bare_ref), "%s: no-store fallback differs from route()",
                  batch ? "batch" : "single");
        }
        // raw inner product: SQ4U (an L2 order) is refused even when the store exists -> route() graph
        auto ipprop = makeProp(D);
        ipprop.metric = ArcFlare::MetricType::InnerProduct;
        auto ip_on = qcbtest::buildMTWithProp(base, D, ipprop, true, 1);
        ip_on.buildSQ4U();
        auto ip_ref = qcbtest::buildMTWithProp(base, D, ipprop, true, 1);
        ip_ref.buildSQ4U();
        ip_on.setInsertSq4uCandidates(true, 64);
        std::vector<uint32_t> o;
        CHECK(!ip_on.sq4uInsertCandidates(1600, 1500, 64, o), "inner product must refuse");
        for (const auto& v : extra) {
            ip_on.insert(v);
            ip_ref.insert(v);
        }
        CHECK(forwardLists(ip_on) == forwardLists(ip_ref), "inner-product fallback differs from route()");
        std::cout << "[C2] flag off and no-store fallback == route() graph (single + batch)\n";
    }

    // ---- C3: flag on ----
    for (const bool batch : {false, true}) {
        auto route = build(base, D, true);
        auto cand = build(base, D, true);
        cand.setInsertSq4uCandidates(true, 64);
        const auto flat = asFlat(extra);
        if (batch) {
            route.insertBatch(flat.data(), M, 4);
            cand.insertBatch(flat.data(), M, 4);
        } else
            for (const auto& v : extra) {
                route.insert(v);
                cand.insert(v);
            }
        CHECK(cand.size() == static_cast<size_t>(N0 + M), "size %zu", cand.size());
        const double r_route = neighbourRecall(route, base, extra, 10), r_cand = neighbourRecall(cand, base, extra, 10);
        std::cout << "[C3] " << (batch ? "insertBatch" : "insert") << ": true-10NN in forward list route=" << r_route
                  << " sq4u(ef=64)=" << r_cand << "\n";
        CHECK(r_cand >= r_route - 0.02, "sq4u candidates worse than route(): %.3f vs %.3f", r_cand, r_route);
        // insert() keeps every pruned candidate; insertBatch() truncates to max_edges in sign-distance order, which
        // loses ~25 % of the true neighbours for route() and sq4u alike, so the absolute bar applies to insert() only.
        if (!batch) CHECK(r_cand >= 0.9, "forward-list recall %.3f", r_cand);
        // the SQ4U path really ran: the new nodes' forward lists differ from route()'s somewhere
        const auto fr = forwardLists(route), fc = forwardLists(cand);
        int differ = 0;
        for (size_t v = N0; v < fc.size(); ++v) differ += fr[v] != fc[v];
        CHECK(differ > M / 2, "only %d/%d new forward lists differ from route() -> SQ4U path not taken", differ, M);
        // reachability: every new node has forward edges and at least one in-edge
        std::vector<uint32_t> indeg(cand.graph_->size(), 0);
        for (uint32_t v = 0; v < cand.graph_->size(); ++v) {
            for (uint32_t x : cand.graph_->getNeighbors(v)) ++indeg[x];
            for (uint32_t x : cand.graph_->getOverflow(v)) ++indeg[x];
        }
        int no_fwd = 0, no_in = 0;
        for (uint32_t id = N0; id < cand.graph_->size(); ++id) {
            no_fwd += cand.graph_->getNeighbors(id).size() == 0;
            no_in += indeg[id] == 0;
        }
        CHECK(no_fwd == 0 && no_in == 0, "new nodes without forward edges %d / without in-edges %d", no_fwd, no_in);
    }

    // ---- C5: angular (stored rows are L2-normalised; SQ4U ranks them like cosine) ----
    {
        auto nb = base, ne = extra;
        for (auto* set : {&nb, &ne})
            for (auto& v : *set) {
                float n2 = 0.f;
                for (float x : v) n2 += x * x;
                const float inv = 1.f / std::sqrt(n2);
                for (float& x : v) x *= inv;
            }
        auto prop = makeProp(D);
        prop.metric = ArcFlare::MetricType::Angular;
        auto route = qcbtest::buildMTWithProp(nb, D, prop, true, 1);
        route.buildSQ4U();
        auto cand = qcbtest::buildMTWithProp(nb, D, prop, true, 1);
        cand.buildSQ4U();
        cand.setInsertSq4uCandidates(true, 64);
        for (const auto& v : ne) {
            route.insert(v);
            cand.insert(v);
        }
        const double r_route = neighbourRecall(route, nb, ne, 10), r_cand = neighbourRecall(cand, nb, ne, 10);
        std::cout << "[C5] angular insert: true-10NN in forward list route=" << r_route << " sq4u(ef=64)=" << r_cand
                  << "\n";
        CHECK(r_cand >= r_route - 0.02 && r_cand >= 0.9, "angular forward-list recall %.3f vs route %.3f", r_cand,
              r_route);
        const auto fr = forwardLists(route), fc = forwardLists(cand);
        int differ = 0;
        for (size_t v = N0; v < fc.size(); ++v) differ += fr[v] != fc[v];
        CHECK(differ > M / 2, "angular: SQ4U path not taken (%d/%d differ)", differ, M);
    }

    if (g_failures) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "all passed\n";
    return 0;
}
