// tests/test_hnsw_build.cpp
//
// Native HNSW construction (include/arcflare/HnswBuild.hpp).
//   H1  structure : level-0 degree <= 2M, upper degree <= M, no self links / duplicates, links at level l
//                   reach only nodes of level >= l, entry has the max level, geometric level histogram.
//   H2  search    : the installed graph + hierarchy serve hnsw_seed searches (stats prove the path is taken)
//                   with high recall against brute force, single- and multi-threaded builds.
//   H3  determinism: a single-threaded build is a pure function of (data, params).
//   H4  alive mask : excluded nodes get no links and are never linked to (zero-norm / tombstone handling).
//   H5  guards    : wrong order / metric / missing multi-tier are rejected.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <vector>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
#define private public
#include "arcflare/Index.hpp"
#undef private
#include "arcflare/HnswBuild.hpp"
#include "test_common.hpp"

using namespace ArcFlare;
using namespace qcbtest;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

static void checkStructure(const ArcFlareIndex& idx, size_t N, int M, const char* tag) {
    const HnswUpper& up = idx.hnswUpper();
    CHECK(!up.empty(), "%s: hierarchy empty", tag);
    if (up.empty()) return;
    auto levelOf = [&](uint32_t id) -> int { return up.off[id] == HnswUpper::kNone ? 0 : (int)up.pool[up.off[id]]; };
    CHECK(levelOf(up.entry) == up.maxlevel, "%s: entry level %d != maxlevel %d", tag, levelOf(up.entry), up.maxlevel);
    size_t n_up = 0;
    for (uint32_t id = 0; id < N; ++id) {
        const int L = levelOf(id);
        if (L > 0) ++n_up;
        CHECK(L <= up.maxlevel, "%s: node %u level %d above maxlevel", tag, id, L);
        for (int l = 1; l <= L; ++l) {
            const uint32_t* p; uint16_t n;
            CHECK(up.nbrs(id, l, p, n), "%s: nbrs() failed", tag);
            CHECK((int)n <= M, "%s: upper degree %u > M", tag, (unsigned)n);
            std::set<uint32_t> seen;
            for (uint16_t i = 0; i < n; ++i) {
                CHECK(p[i] < N && p[i] != id, "%s: bad upper link", tag);
                CHECK(levelOf(p[i]) >= l, "%s: level-%d link reaches a level-%d node", tag, l, levelOf(p[i]));
                CHECK(seen.insert(p[i]).second, "%s: duplicate upper link", tag);
            }
        }
    }
    // E[#nodes with level >= 1] = N / M.
    CHECK(n_up >= N / (size_t)M / 2 && n_up <= N / (size_t)M * 2, "%s: %zu upper nodes for N=%zu M=%d", tag, n_up, N, M);

    for (uint32_t id = 0; id < N; ++id) {
        const auto nb = idx.graph_->getNeighbors(id);
        CHECK((int)nb.size() <= 2 * M, "%s: level-0 degree %zu > 2M", tag, nb.size());
        std::set<uint32_t> seen;
        for (uint32_t x : nb) {
            CHECK(x < N && x != id, "%s: bad level-0 link", tag);
            CHECK(seen.insert(x).second, "%s: duplicate level-0 link", tag);
        }
    }
}

static double recallAtK(ArcFlareIndex& idx, const std::vector<std::vector<float>>& ds,
                        const std::vector<std::vector<float>>& qs, int k, int ef, uint64_t* seed_evals) {
    SearchParameters p;
    p.k = k; p.ef = ef; p.beam_mode = BeamMode::FP16; p.hnsw_seed = true;
    SearchContext ctx;
    size_t hit = 0;
    uint64_t evals = 0;
    for (const auto& q : qs) {
        const auto truth = bruteKNN(q, ds, k);
        const auto res = idx.search(q, p, ctx);
        evals += ctx.stats.hnsw_seed_evals;
        for (const auto& r : res) hit += std::count(truth.begin(), truth.end(), r.id);
    }
    if (seed_evals) *seed_evals = evals;
    return (double)hit / (double)(qs.size() * (size_t)k);
}

int main() {
    const int N = 4000, D = 32, M = 16;
    auto ds = clusteredVecs(N, D, 11);
    auto qs = clusteredVecs(100, D, 99);

    // H1 + H2: single-threaded build.
    {
        ArcFlareIndex idx = buildMT(ds, D);
        HnswBuildParams bp; bp.M = M; bp.ef_construction = 100; bp.seed = 1; bp.n_threads = 1;
        buildHnswGraph(idx, bp);
        checkStructure(idx, N, M, "1T");
        uint64_t ev = 0;
        const double r = recallAtK(idx, ds, qs, 10, 100, &ev);
        std::printf("1T build: recall@10=%.4f seed_evals=%llu\n", r, (unsigned long long)ev);
        CHECK(r >= 0.97, "recall %.4f < 0.97", r);
        CHECK(ev > 0, "hnsw_seed path was not taken");
    }
    // H2: parallel build.
    {
        ArcFlareIndex idx = buildMT(ds, D);
        HnswBuildParams bp; bp.M = M; bp.ef_construction = 100; bp.seed = 1; bp.n_threads = 4;
        buildHnswGraph(idx, bp);
        checkStructure(idx, N, M, "4T");
        const double r = recallAtK(idx, ds, qs, 10, 100, nullptr);
        std::printf("4T build: recall@10=%.4f\n", r);
        CHECK(r >= 0.97, "recall %.4f < 0.97", r);
    }
    // H3: determinism of the single-threaded builder.
    {
        std::vector<float> flat = flatFromVecs(ds);
        std::vector<char> alive(N, 1);
        HnswBuildParams bp; bp.M = 8; bp.ef_construction = 40; bp.seed = 7; bp.n_threads = 1;
        detail::HnswBuilder a(flat.data(), N, D, false, alive, bp), b(flat.data(), N, D, false, alive, bp);
        a.build(); b.build();
        CHECK(a.level0() == b.level0(), "level-0 differs between identical 1T builds");
        const HnswUpper ua = a.upper(), ub = b.upper();
        CHECK(ua.pool == ub.pool && ua.off == ub.off && ua.entry == ub.entry && ua.maxlevel == ub.maxlevel,
              "upper layers differ between identical 1T builds");
        bp.seed = 8;
        detail::HnswBuilder c(flat.data(), N, D, false, alive, bp);
        c.build();
        CHECK(!(ua.pool == c.upper().pool && ua.off == c.upper().off), "seed has no effect on levels");
    }
    // H4: alive mask (angular, normalized data).
    {
        std::vector<float> flat = flatFromVecs(ds);
        for (int i = 0; i < N; ++i) {
            float n2 = 0.f; for (int d = 0; d < D; ++d) n2 += flat[(size_t)i * D + d] * flat[(size_t)i * D + d];
            const float inv = 1.f / std::sqrt(n2); for (int d = 0; d < D; ++d) flat[(size_t)i * D + d] *= inv;
        }
        std::vector<char> alive(N, 1);
        for (int i = 0; i < N; i += 7) alive[i] = 0;
        HnswBuildParams bp; bp.M = 8; bp.ef_construction = 40; bp.seed = 3; bp.n_threads = 2;
        detail::HnswBuilder b(flat.data(), N, D, true, alive, bp);
        b.build();
        const auto adj = b.level0();
        const HnswUpper up = b.upper();
        size_t edges = 0;
        for (int i = 0; i < N; ++i) {
            if (!alive[i]) {
                CHECK(adj[i].empty(), "dead node %d has links", i);
                CHECK(up.off[i] == HnswUpper::kNone, "dead node %d in upper layers", i);
            }
            for (uint32_t x : adj[i]) { CHECK(alive[x], "link to dead node %u", x); ++edges; }
        }
        CHECK(alive[up.entry], "entry is dead");
        CHECK(edges > (size_t)N * 4, "graph unexpectedly sparse (%zu edges)", edges);
    }
    // H5: guards.
    {
        ArcFlareIndex no_mt = buildMTWithProp(ds, D, [] { ArcFlareIndex::Property p; p.dimension = 32; p.k_clusters = 32; return p; }(),
                                              /*multi_tier=*/false);
        bool threw = false;
        try { buildHnswGraph(no_mt); } catch (const std::exception&) { threw = true; }
        CHECK(threw, "missing multi-tier not rejected");

        ArcFlareIndex idx = buildMT(ds, D);
        idx.reorderForLocality(ArcFlareIndex::ReorderMode::BFS);
        threw = false;
        try { buildHnswGraph(idx); } catch (const std::exception&) { threw = true; }
        CHECK(threw, "build after reorder not rejected");

        ArcFlareIndex ip = buildMT(ds, D, 0, MetricType::InnerProduct);
        threw = false;
        try { buildHnswGraph(ip); } catch (const std::exception&) { threw = true; }
        CHECK(threw, "InnerProduct not rejected");
    }

    if (g_fail) { std::printf("test_hnsw_build FAILED (%d)\n", g_fail); return 1; }
    std::printf("test_hnsw_build OK\n");
    return 0;
}
