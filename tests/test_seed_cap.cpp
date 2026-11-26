// tests/test_seed_cap.cpp
//
// Contract of SearchParameters::cap_cluster_members (L2 seeding), the opt-in knob exposed by the
// bench as --cap-members=N. Measured on sift-1M it trims the seed scan for ~+10% QPS at ~-0.001
// recall, so it must stay strictly opt-in and strictly a no-op at its default.
//   1. cap = 0 (default) is the exact legacy path: two runs bit-identical (ids + distance bits).
//   2. cap >= largest cluster is a no-op: bit-identical to cap = 0 (take = min(size, cap) = size).
//   3. cap = 1 really changes the seed set: results differ from cap = 0 on at least one query
//      (otherwise the knob is dead and the bench flag would measure nothing).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
// hasSQ4() is private; reached via `#define private public` (deps included first), as in test_sq4_layout.
#define private public
#include "arcflare/Index.hpp"
#undef private
#include "qcb_test_common.hpp"

using namespace ArcFlare;
using namespace qcbtest;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

static std::vector<uint32_t> run(const ArcFlareIndex& idx, const std::vector<std::vector<float>>& qs, int cap) {
    std::vector<uint32_t> out;
    SearchParameters p;
    // One seed, one expansion: the seed set is the only thing that can differ (a wider search absorbs it).
    p.k = 10; p.ef = 10; p.n_probe = 1; p.n_cluster_seeds = 1; p.max_visits = 1; p.beam_mode = BeamMode::SQ4;
    p.cap_cluster_members = cap;
    SearchContext ctx;
    for (const auto& q : qs) {
        auto r = idx.search(q, p, ctx);
        for (int j = 0; j < 10; ++j) {
            uint32_t id = 0xFFFFFFFFu, db = 0xFFFFFFFFu;
            if (j < (int)r.size()) { id = r[j].id; std::memcpy(&db, &r[j].distance, 4); }
            out.push_back(id); out.push_back(db);
        }
    }
    return out;
}

int main() {
    constexpr int D = 128, N = 600;
    auto ds = clusteredVecs(N, D, 42);
    auto qs = clusteredVecs(60, D, 99);
    ArcFlareIndex idx = buildMT(ds, D);
#ifndef AF_SQ4
    if (!idx.hasSQ4()) {
        std::printf("test_seed_cap: SKIP (built with AF_SQ4=OFF)\n");
        return 77;
    }
#endif
    CHECK(idx.hasSQ4(), "SQ4 store not built (AF_SQ4=OFF?)");
    if (!idx.hasSQ4()) return 1;

    const auto base = run(idx, qs, 0);
    CHECK(run(idx, qs, 0) == base, "cap=0 is not deterministic across runs");
    CHECK(run(idx, qs, N) == base, "cap >= cluster size must be bit-identical to cap=0");

    const auto capped = run(idx, qs, 1);
    CHECK(capped != base, "cap=1 produced results identical to cap=0 on all queries: knob has no effect");

    if (g_fail) { std::printf("test_seed_cap: %d failure(s)\n", g_fail); return 1; }
    std::printf("test_seed_cap: OK\n");
    return 0;
}
