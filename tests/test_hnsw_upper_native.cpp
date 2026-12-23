// tests/test_hnsw_upper_native.cpp
//
// D7 system U: native, mutable HNSW upper layers (HnswUpper::buildNative / ArcFlareIndex::buildNativeUpper).
//   U1  structure: levels, degree bound, ids < N, entry level == maxlevel, level-l links reach level >= l nodes
//   U2  determinism: same params -> identical bytes; different seed -> different hierarchy
//   U3  descent quality vs the exact-kNN synthetic hierarchy that stands in for a graft
//   U4  staleness fix: after inserts (insert + insertBatch) the descent lands in the inserted region; a
//       non-native (graft-like) hierarchy built before the inserts never does
//   U5  remove: entry repair, physical unlink + local reconnect, whole hierarchy removed, rebuild() keeps it native
//   U6  reorderForLocality remap + build after reorder + insert after reorder
//   U7  persistence: round trip, v1 (no trailer) file loads as non-native, corrupt trailers are ignored
//   U8  flag off is bit-identical with/without a native hierarchy; error paths of buildNativeUpper
//   U9  concurrent search during insert (no torn state; run under TSan in CI-style checks)
//   U10 angular/cosine: zero-norm rows and tombstones are never promoted or linked; cosine descent; insertBatch
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
#define private public
#include "arcflare/Index.hpp"
#undef private
#include "test_common.hpp"

using namespace ArcFlare;
using namespace qcbtest;

static int g_fail = 0;
#define CHECK(c, ...)                                                                                                  \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c);                                                    \
            std::printf(__VA_ARGS__);                                                                                  \
            std::printf("\n");                                                                                         \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

constexpr int D = 128;
static const HnswUpper::NativeParams kP{8, 64, 7}; // small M so a 600-node index has a 3-level hierarchy

static std::string tmpdir() {
    char t[] = "/tmp/af_hnsw_native_XXXXXX";
    char* d = mkdtemp(t);
    return d ? std::string(d) : std::string();
}
static void removeDir(const std::string& d) {
    std::error_code ec;
    std::filesystem::remove_all(d, ec);
}

static float l2(const std::vector<float>& a, const std::vector<float>& b) {
    float s = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        float t = a[i] - b[i];
        s += t * t;
    }
    return s;
}

// Structural validity of a hierarchy over N ids.
static void checkStructure(const HnswUpper& u, size_t N, const char* tag) {
    CHECK(!u.empty(), "%s: empty", tag);
    if (u.empty()) return;
    CHECK(u.entry < N && u.off.size() <= N && u.isUpper(u.entry), "%s: entry %u invalid", tag, u.entry);
    if (!(u.entry < N && u.isUpper(u.entry))) return;
    CHECK((int32_t)u.pool[u.off[u.entry]] == u.maxlevel, "%s: entry level %u != maxlevel %d", tag,
          u.pool[u.off[u.entry]], u.maxlevel);
    uint32_t nodes = 0;
    int deepest = 0;
    for (uint32_t id = 0; id < u.off.size(); ++id) {
        if (!u.isUpper(id)) continue;
        ++nodes;
        const int L = (int)u.pool[u.off[id]];
        deepest = std::max(deepest, L);
        CHECK(L >= 1 && L <= HnswUpper::kMaxLevel, "%s: node %u level %d", tag, id, L);
        for (int l = 1; l <= L; ++l) {
            const uint32_t* p = nullptr;
            uint16_t n = 0;
            CHECK(u.nbrs(id, l, p, n), "%s: node %u level %d unreadable", tag, id, l);
            if (!p) continue;
            CHECK(n <= u.np.M || !u.native, "%s: node %u level %d degree %u > M=%u", tag, id, l, n, u.np.M);
            std::set<uint32_t> seen;
            for (uint16_t i = 0; i < n; ++i) {
                CHECK(p[i] < N, "%s: link %u out of range", tag, p[i]);
                if (p[i] >= N) continue;
                CHECK(p[i] != id, "%s: self link at %u", tag, id);
                CHECK(seen.insert(p[i]).second, "%s: duplicate link %u->%u", tag, id, p[i]);
                CHECK(u.isUpper(p[i]) && (int)u.pool[u.off[p[i]]] >= l, "%s: level-%d link %u->%u reaches a lower node",
                      tag, l, id, p[i]);
            }
        }
    }
    CHECK(deepest == u.maxlevel, "%s: deepest %d != maxlevel %d", tag, deepest, u.maxlevel);
    if (u.native) CHECK(nodes == u.n_nodes, "%s: n_nodes %u != counted %u", tag, u.n_nodes, nodes);
}

static std::vector<std::vector<float>> shifted(std::vector<std::vector<float>> v, float s) {
    for (auto& x : v)
        for (int j = 0; j < D; ++j) x[j] += (j & 1) ? s : -s;
    return v;
}

static ArcFlareIndex buildNative(const std::vector<std::vector<float>>& ds, const HnswUpper::NativeParams& p = kP) {
    ArcFlareIndex idx = buildMT(ds, D);
    idx.buildNativeUpper(p);
    return idx;
}

static std::vector<SearchResult> runOne(const ArcFlareIndex& idx, const std::vector<float>& q, bool seed, BeamMode bm,
                                        int ef, SearchContext& ctx) {
    SearchParameters p;
    p.k = 10;
    p.ef = ef;
    p.beam_mode = bm;
    p.hnsw_seed = seed;
    return idx.search(q, p, ctx);
}

static double recallOf(const ArcFlareIndex& idx, const std::vector<std::vector<float>>& qs,
                       const std::vector<std::vector<float>>& ds, BeamMode bm, int ef, size_t* from_region = nullptr,
                       size_t region_start = 0) {
    size_t hit = 0, tot = 0, in_region = 0;
    SearchContext ctx;
    for (const auto& q : qs) {
        auto r = runOne(idx, q, true, bm, ef, ctx);
        if (ctx.stats.hnsw_seed_id >= region_start) ++in_region;
        auto gt = bruteKNN(q, ds, 10);
        for (const auto& x : r) {
            if (std::find(gt.begin(), gt.end(), x.id) != gt.end()) ++hit;
        }
        tot += 10;
    }
    if (from_region) *from_region = in_region;
    return (double)hit / (double)tot;
}

// Same hierarchy up to pool layout (copy-on-write leaves garbage, so raw off/pool bytes may differ).
static bool sameLinks(const HnswUpper& a, const HnswUpper& b) {
    if (a.entry != b.entry || a.maxlevel != b.maxlevel || a.n_nodes != b.n_nodes) return false;
    for (uint32_t id = 0; id < std::max(a.off.size(), b.off.size()); ++id) {
        if (a.isUpper(id) != b.isUpper(id)) return false;
        if (!a.isUpper(id)) continue;
        if (a.levelsOf(id) != b.levelsOf(id)) return false;
    }
    return true;
}

// ---------- U1 + U2 ----------
static void testStructureAndDeterminism(const std::vector<std::vector<float>>& ds) {
    ArcFlareIndex a = buildMT(ds, D), b = buildMT(ds, D);
    const size_t na = a.buildNativeUpper(kP);
    b.buildNativeUpper(kP);
    const HnswUpper& u = a.hnswUpper();
    CHECK(u.native && u.np.M == kP.M && u.np.seed == kP.seed, "native meta not recorded");
    CHECK(na == u.n_nodes, "returned %zu != n_nodes %u", na, u.n_nodes);
    checkStructure(u, ds.size(), "U1");
    CHECK(u.maxlevel >= 2, "maxlevel %d: expected >= 2 for ~%zu upper nodes at M=8", u.maxlevel, ds.size() / 8);
    const double frac = (double)u.n_nodes / (double)ds.size(); // expected 1/M = 0.125
    CHECK(frac > 0.07 && frac < 0.20, "upper fraction %.3f not ~1/M", frac);
    // the level draw is exactly the pure function (seed, id)
    for (uint32_t id = 0; id < ds.size(); ++id) {
        const int L = HnswUpper::drawLevel(kP.seed, id, kP.M);
        CHECK(u.isUpper(id) == (L >= 1), "id %u: drawn level %d vs upper %d", id, L, (int)u.isUpper(id));
        if (u.isUpper(id)) CHECK((int)u.pool[u.off[id]] == L, "id %u level mismatch", id);
    }
    const HnswUpper& v = b.hnswUpper();
    CHECK(u.entry == v.entry && u.maxlevel == v.maxlevel && u.off == v.off && u.pool == v.pool,
          "build is not deterministic");
    ArcFlareIndex c = buildMT(ds, D);
    c.buildNativeUpper({kP.M, kP.ef_construction, kP.seed + 1});
    CHECK(c.hnswUpper().off != u.off || c.hnswUpper().pool != u.pool, "seed has no effect");
}

// ---------- U3 ----------
// Exact-kNN synthetic hierarchy (same construction as tests/test_hnsw_upper.cpp) = the quality ceiling a graft
// stands in for: level l keeps the 6 exact nearest nodes of level >= l.
static HnswUpper syntheticUpper(const std::vector<std::vector<float>>& ds, uint32_t step1, uint32_t step2) {
    const size_t N = ds.size();
    HnswUpper u;
    u.maxlevel = 2;
    u.entry = 0;
    u.off.assign(N, UINT32_MAX);
    auto lvl = [&](uint32_t id) { return id % step2 == 0 ? 2 : (id % step1 == 0 ? 1 : 0); };
    for (uint32_t id = 0; id < N; ++id) {
        const int L = lvl(id);
        if (!L) continue;
        u.off[id] = (uint32_t)u.pool.size();
        u.pool.push_back((uint32_t)L);
        for (int l = 1; l <= L; ++l) {
            std::vector<std::pair<float, uint32_t>> c;
            for (uint32_t j = 0; j < N; ++j)
                if (j != id && lvl(j) >= l) c.push_back({l2(ds[id], ds[j]), j});
            std::sort(c.begin(), c.end());
            const size_t m = std::min<size_t>(6, c.size());
            u.pool.push_back((uint32_t)m);
            for (size_t i = 0; i < m; ++i) u.pool.push_back(c[i].second);
        }
    }
    u.n_nodes = 0;
    for (uint32_t id = 0; id < N; ++id) u.n_nodes += u.off[id] != UINT32_MAX;
    return u;
}

struct DescentStats {
    int exact = 0;
    double ratio = 0;
};
template <class Alive = bool (*)(uint32_t)>
static DescentStats descentStats(
    const HnswUpper& u, const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs,
    Alive alive = [](uint32_t) { return true; }) {
    DescentStats st;
    for (const auto& q : qs) {
        auto r = u.descend([&](uint32_t id) { return l2(q, ds[id]); }, alive);
        float best = INFINITY;
        for (uint32_t id = 0; id < ds.size(); ++id)
            if (u.isUpper(id) && alive(id)) best = std::min(best, l2(q, ds[id]));
        CHECK(r.id < ds.size() && u.isUpper(r.id), "descent ended on non-upper node %u", r.id);
        CHECK(r.evals < ds.size() / 2, "descent evals %u not sublinear", r.evals);
        st.exact += std::fabs(r.dist - best) <= 1e-3f * std::max(1.f, best);
        st.ratio += r.dist / std::max(best, 1e-9f);
    }
    st.ratio /= (double)qs.size();
    return st;
}

static void testDescentQuality(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs) {
    ArcFlareIndex idx = buildNative(ds);
    const HnswUpper& u = idx.hnswUpper();
    const DescentStats nat = descentStats(u, ds, qs);
    // Synthetic ceiling with a similar node count (every 8th id, every 64th on level 2).
    const HnswUpper syn = syntheticUpper(ds, 8, 64);
    const DescentStats ref = descentStats(syn, ds, qs);
    std::printf("  U3 descent: native nodes=%u exact-nearest %d/%zu mean dist ratio %.3f | exact-kNN ref nodes=%u "
                "exact %d/%zu ratio %.3f\n",
                u.n_nodes, nat.exact, qs.size(), nat.ratio, syn.n_nodes, ref.exact, qs.size(), ref.ratio);
    CHECK(nat.exact >= ref.exact - (int)(0.1 * (double)qs.size()), "native exact-nearest %d vs exact-kNN reference %d",
          nat.exact, ref.exact);
    CHECK(nat.ratio <= ref.ratio + 0.1, "native mean distance ratio %.3f vs reference %.3f", nat.ratio, ref.ratio);
}

// ---------- U4 ----------
static void testInsertReachesNewNodes() {
    const int N0 = 600, NB = 200, NS = 200;
    auto base = clusteredVecs(N0, D, 42);
    auto far1 = shifted(clusteredVecs(NB, D, 1234), 4.f);
    auto far2 = shifted(clusteredVecs(NS, D, 1235), 4.f);
    auto qs = shifted(clusteredVecs(40, D, 77), 4.f);
    std::vector<std::vector<float>> all = base;
    all.insert(all.end(), far1.begin(), far1.end());
    all.insert(all.end(), far2.begin(), far2.end());

    auto grow = [&](ArcFlareIndex& idx) {
        auto flat = flatFromVecs(far1);
        idx.insertBatch(flat.data(), NB, 1);
        for (const auto& v : far2) idx.insert(v);
    };
    ArcFlareIndex nat = buildNative(base);
    const uint32_t nodes_before = nat.hnswUpper().n_nodes;
    // Stale control: a non-native hierarchy attached before the inserts (what graft + insert gives today).
    ArcFlareIndex stale = buildMT(base, D);
    {
        HnswUpper g = nat.hnswUpper(); // same links, but not native => never maintained
        g.native = false;
        stale.setHnswUpper(std::move(g));
    }
    grow(nat);
    grow(stale);
    CHECK(nat.nodeCount() == all.size(), "node count %zu", nat.nodeCount());
    CHECK(nat.hnswUpper().n_nodes > nodes_before, "no inserted node was promoted (%u -> %u)", nodes_before,
          nat.hnswUpper().n_nodes);
    checkStructure(nat.hnswUpper(), all.size(), "U4 native after inserts");
    // every promoted node is exactly the one the level draw says, and only inserted ids were added
    uint32_t expect_new = 0;
    for (uint32_t id = N0; id < all.size(); ++id) {
        const bool p = HnswUpper::drawLevel(kP.seed, id, kP.M) >= 1;
        CHECK(nat.hnswUpper().isUpper(id) == p, "id %u promotion mismatch", id);
        expect_new += p;
    }
    CHECK(nat.hnswUpper().n_nodes == nodes_before + expect_new, "n_nodes %u != %u + %u", nat.hnswUpper().n_nodes,
          nodes_before, expect_new);
    for (uint32_t id = N0; id < all.size(); ++id)
        CHECK(!stale.hnswUpper().isUpper(id), "stale control promoted %u", id);

    size_t nat_seed = 0, stale_seed = 0;
    const double r_nat = recallOf(nat, qs, all, BeamMode::FP16, 32, &nat_seed, N0);
    const double r_stale = recallOf(stale, qs, all, BeamMode::FP16, 32, &stale_seed, N0);
    CHECK(stale_seed == 0, "control: stale hierarchy seeded inside the inserted region %zu times", stale_seed);
    CHECK(nat_seed >= (size_t)(0.8 * (double)qs.size()), "native descent landed in the inserted region only %zu/%zu",
          nat_seed, qs.size());
    CHECK(r_nat >= 0.90, "native recall@10 %.3f in the inserted region", r_nat);
    // A promoted inserted node queried by its own vector is its own nearest upper node: the descent must end there.
    // The reference is the same level draw linked from scratch over all nodes (what a rebuild gives).
    size_t promoted = 0, found = 0, found_stale = 0, found_rebuilt = 0;
    SearchContext ctx;
    ArcFlareIndex rebuilt = buildNative(all);
    for (uint32_t id = N0; id < all.size(); ++id) {
        if (!nat.hnswUpper().isUpper(id)) continue;
        ++promoted;
        (void)runOne(nat, all[id], true, BeamMode::FP16, 32, ctx);
        found += ctx.stats.hnsw_seed_id == id;
        (void)runOne(stale, all[id], true, BeamMode::FP16, 32, ctx);
        found_stale += ctx.stats.hnsw_seed_id == id;
        (void)runOne(rebuilt, all[id], true, BeamMode::FP16, 32, ctx);
        found_rebuilt += ctx.stats.hnsw_seed_id == id;
    }
    CHECK(promoted > 20, "too few promoted nodes (%zu) for the self-query check", promoted);
    CHECK(found >= (size_t)(0.8 * (double)promoted),
          "descent reached only %zu/%zu promoted inserted nodes by their own vector", found, promoted);
    CHECK(found + promoted / 10 >= found_rebuilt, "incremental reach %zu much below rebuilt reach %zu of %zu", found,
          found_rebuilt, promoted);
    CHECK(found_stale == 0, "control: stale hierarchy reached inserted nodes (%zu)", found_stale);
    std::printf("  U4 inserted-region queries: seed in region native %zu/%zu stale %zu/%zu; self-query reach "
                "incremental %zu/%zu rebuilt %zu stale %zu; recall@10 native %.3f stale %.3f\n",
                nat_seed, qs.size(), stale_seed, qs.size(), found, promoted, found_rebuilt, found_stale, r_nat,
                r_stale);
}

// SQ4U dense path: the dense view and per-uid codes must follow the mutated hierarchy.
static void testInsertSq4uCaches() {
    auto base = clusteredVecs(600, D, 42);
    auto more = clusteredVecs(300, D, 43);
    auto qs = clusteredVecs(40, D, 99);
    ArcFlareIndex idx = buildNative(base);
    idx.buildSQ4U();
    SearchParameters p;
    p.k = 10;
    p.ef = 64;
    p.beam_mode = BeamMode::SQ4U;
    p.hnsw_seed = true;
    SearchContext ctx;
    (void)idx.search(qs[0], p, ctx); // materialises dense view + upper codes
    const size_t dense_before = idx.hnswUpper().dense().uid_to_gid.size();
    CHECK(dense_before == idx.hnswUpper().n_nodes &&
              idx.upper_sq4u_codes_.size() == dense_before * (size_t)idx.sq4u_stride_,
          "dense/codes not built before the inserts");
    auto flat = flatFromVecs(more);
    idx.insertBatch(flat.data(), 300, 1);
    std::vector<std::vector<float>> all = base;
    all.insert(all.end(), more.begin(), more.end());
    uint64_t evals = 0;
    size_t hit = 0, tot = 0;
    for (const auto& q : qs) {
        auto r = idx.search(q, p, ctx);
        evals += ctx.stats.hnsw_seed_evals;
        auto gt = bruteKNN(q, all, 10);
        for (const auto& x : r) {
            if (std::find(gt.begin(), gt.end(), x.id) != gt.end()) ++hit;
        }
        tot += 10;
    }
    const size_t n_up = idx.hnswUpper().n_nodes;
    CHECK(n_up > dense_before, "no promotion");
    CHECK(idx.hnswUpper().dense().uid_to_gid.size() == n_up, "dense view not rebuilt: %zu vs %zu",
          idx.hnswUpper().dense().uid_to_gid.size(), n_up);
    CHECK(idx.upper_sq4u_codes_.size() == n_up * (size_t)idx.sq4u_stride_, "upper sq4u codes not rebuilt");
    CHECK(evals > 0, "hnsw descent not taken");
    CHECK((double)hit / (double)tot >= 0.90, "SQ4U recall after insert %.3f", (double)hit / (double)tot);
}

// ---------- U5 ----------
static void testRemove(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs) {
    ArcFlareIndex idx = buildNative(ds);
    const uint32_t old_entry = idx.hnswUpper().entry;
    idx.remove(old_entry);
    {
        const HnswUpper& u = idx.hnswUpper();
        CHECK(u.entry != old_entry && !idx.graph_->isTombstone(u.entry), "entry not repaired (still %u)", u.entry);
        CHECK(u.isUpper(u.entry) && (int32_t)u.pool[u.off[u.entry]] == u.maxlevel, "repaired entry level != maxlevel");
        uint32_t best = 0;
        for (uint32_t id = 0; id < u.off.size(); ++id)
            if (u.isUpper(id) && !idx.graph_->isTombstone(id)) best = std::max(best, u.pool[u.off[id]]);
        CHECK((uint32_t)u.maxlevel == best, "maxlevel %d != highest live level %u", u.maxlevel, best);
        SearchContext ctx;
        for (const auto& q : qs) {
            auto r = runOne(idx, q, true, BeamMode::FP16, 64, ctx);
            CHECK(r.size() == 10, "results %zu", r.size());
            for (const auto& x : r) CHECK(x.id != old_entry && x.id < ds.size(), "bad id %u", x.id);
        }
        CHECK(ctx.stats.hnsw_seed_id != old_entry && ctx.stats.hnsw_seed_evals > 0,
              "descent not taken after entry removal");
    }
    // A quarter of the upper nodes removed: they are physically unlinked, no live node links a tombstone, the
    // structure stays valid, and the descent still finds good seeds.
    std::vector<uint32_t> ups;
    for (uint32_t id = 0; id < ds.size(); ++id)
        if (idx.hnswUpper().isUpper(id)) ups.push_back(id);
    const size_t kill = ups.size() / 4 + 2;
    for (size_t i = 0; i < kill; ++i) idx.remove(ups[(i * 3) % ups.size()]);
    {
        const HnswUpper& u = idx.hnswUpper();
        size_t removed_upper = 0;
        for (uint32_t id = 0; id < ds.size(); ++id)
            removed_upper +=
                idx.graph_->isTombstone(id) && !u.isUpper(id) && std::find(ups.begin(), ups.end(), id) != ups.end();
        CHECK(removed_upper >= kill - 1, "removed upper nodes still in the hierarchy (%zu unlinked of >= %zu)",
              removed_upper, kill - 1);
        for (uint32_t id = 0; id < u.off.size(); ++id) {
            CHECK(!u.isUpper(id) || !idx.graph_->isTombstone(id), "tombstoned node %u still an upper node", id);
            if (!u.isUpper(id)) continue;
            for (int l = 1; l <= (int)u.pool[u.off[id]]; ++l) {
                const uint32_t* p;
                uint16_t n;
                u.nbrs(id, l, p, n);
                for (uint16_t i = 0; i < n; ++i)
                    CHECK(!idx.graph_->isTombstone(p[i]), "live node %u level %d links tombstone %u", id, l, p[i]);
            }
        }
        checkStructure(u, ds.size(), "U5 after removals");
        CHECK(u.n_nodes + removed_upper == ups.size(), "n_nodes %u + removed %zu != %zu", u.n_nodes, removed_upper,
              ups.size());
        // Reference: the same live node set linked from scratch (tombstone first, then build).
        ArcFlareIndex ref = buildMT(ds, D);
        for (uint32_t id : ups)
            if (idx.graph_->isTombstone(id)) ref.remove(id);
        ref.buildNativeUpper(kP);
        auto alive_idx = [&](uint32_t id) { return !idx.graph_->isTombstone(id); };
        const DescentStats st = descentStats(u, ds, qs, alive_idx);
        const DescentStats st_ref = descentStats(ref.hnswUpper(), ds, qs, alive_idx);
        std::printf(
            "  U5 descent after removing %zu/%zu upper nodes: exact-nearest %d/%zu (rebuilt reference %d/%zu)\n", kill,
            ups.size(), st.exact, qs.size(), st_ref.exact, qs.size());
        CHECK(st.exact + (int)(0.15 * (double)qs.size()) >= st_ref.exact,
              "descent after removals %d/%zu far below a rebuilt hierarchy %d", st.exact, qs.size(), st_ref.exact);
    }

    // removing the same id twice must not unlink anything else
    ArcFlareIndex idx2 = buildNative(ds);
    uint32_t some = 0;
    for (uint32_t id = 0; id < ds.size(); ++id)
        if (idx2.hnswUpper().isUpper(id) && id != idx2.hnswUpper().entry) {
            some = id;
            break;
        }
    const uint32_t n_before = idx2.hnswUpper().n_nodes;
    idx2.remove(some);
    idx2.remove(some);
    CHECK(idx2.hnswUpper().n_nodes == n_before - 1, "n_nodes %u after removing one node twice (was %u)",
          idx2.hnswUpper().n_nodes, n_before);

    // every upper node removed -> hierarchy gone, flag-on search falls back
    ArcFlareIndex idx3 = buildNative(ds);
    for (uint32_t id = 0; id < ds.size(); ++id)
        if (idx3.hnswUpper().isUpper(id)) idx3.remove(id);
    CHECK(!idx3.hasHnswUpper(), "hierarchy survives removal of all of its nodes");
    SearchContext ctx;
    CHECK(runOne(idx3, qs[0], true, BeamMode::FP16, 64, ctx).size() == 10, "search after clear");

    // rebuild() keeps a native hierarchy native, and insert still maintains it afterwards
    ArcFlareIndex idx4 = buildNative(ds);
    for (uint32_t id = 3; id < ds.size(); id += 11) idx4.remove(id);
    idx4.rebuild();
    CHECK(idx4.hasHnswUpper() && idx4.hnswUpper().native, "rebuild dropped native hierarchy");
    checkStructure(idx4.hnswUpper(), idx4.nodeCount(), "U5 rebuild");
    const uint32_t before = idx4.hnswUpper().n_nodes;
    auto more = clusteredVecs(200, D, 5);
    for (const auto& v : more) idx4.insert(v);
    uint32_t expect = 0;
    const uint32_t first = (uint32_t)(idx4.nodeCount() - 200);
    for (uint32_t id = first; id < first + 200; ++id) expect += HnswUpper::drawLevel(kP.seed, id, kP.M) >= 1;
    CHECK(idx4.hnswUpper().n_nodes == before + expect && expect > 0, "post-rebuild insert: %u vs %u + %u",
          idx4.hnswUpper().n_nodes, before, expect);
    checkStructure(idx4.hnswUpper(), idx4.nodeCount(), "U5 rebuild+insert");
}

// ---------- U6 ----------
static void testReorder(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs) {
    ArcFlareIndex idx = buildNative(ds);
    idx.reorderForLocality(ArcFlareIndex::ReorderMode::BFS);
    CHECK(idx.hnswUpper().native, "reorder dropped native meta");
    checkStructure(idx.hnswUpper(), ds.size(), "U6 reorder");
    CHECK(recallOf(idx, qs, ds, BeamMode::FP16, 128) >= 0.95, "recall after reorder");
    auto more = clusteredVecs(100, D, 6);
    for (const auto& v : more) idx.insert(v);
    checkStructure(idx.hnswUpper(), ds.size() + 100, "U6 reorder+insert");
    // build after reorder (identity of ids no longer = insertion order)
    ArcFlareIndex b = buildMT(ds, D);
    b.reorderForLocality(ArcFlareIndex::ReorderMode::BFS);
    b.buildNativeUpper(kP);
    checkStructure(b.hnswUpper(), ds.size(), "U6 build after reorder");
    auto all = ds;
    CHECK(recallOf(b, qs, all, BeamMode::FP16, 128) >= 0.95, "recall with upper built after reorder");
}

// ---------- U7 ----------
static void testPersistence(const std::vector<std::vector<float>>& ds) {
    ArcFlareIndex idx = buildNative(ds);
    const std::string dir = tmpdir();
    CHECK(!dir.empty(), "mkdtemp");
    if (dir.empty()) return;
    idx.save(dir + "/aqindex");
    idx.saveMultiTier(dir);
    const std::string sec = dir + "/mt_hnsw_upper.bin";
    auto slurp = [&]() {
        std::ifstream f(sec, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(f)), {});
    };
    auto put = [&](const std::string& s) {
        std::ofstream f(sec, std::ios::binary | std::ios::trunc);
        f.write(s.data(), (std::streamsize)s.size());
    };
    const std::string good = slurp();
    {
        auto a = ArcFlareIndex::load(dir + "/aqindex");
        a.loadMultiTier(dir);
        CHECK(a.hasHnswUpper() && a.hnswUpper().native, "native hierarchy not loaded as native");
        const auto &v = a.hnswUpper(), &u = idx.hnswUpper();
        CHECK(sameLinks(v, u), "round trip differs");
        CHECK(v.np.M == kP.M && v.np.ef_construction == kP.ef_construction && v.np.seed == kP.seed, "params lost");
        CHECK(v.n_nodes == u.n_nodes, "n_nodes lost");
        // a loaded native hierarchy is still maintained
        auto more = clusteredVecs(200, D, 8);
        const uint32_t before = v.n_nodes;
        for (const auto& x : more) a.insert(x);
        CHECK(a.hnswUpper().n_nodes > before, "loaded hierarchy not maintained");
        checkStructure(a.hnswUpper(), ds.size() + 200, "U7 loaded+insert");
    }
    // v1 file without the trailer (graft / older writer): still readable, non-native, same links.
    put(good.substr(0, good.size() - 24));
    {
        auto a = ArcFlareIndex::load(dir + "/aqindex");
        a.loadMultiTier(dir);
        CHECK(a.hasHnswUpper() && !a.hnswUpper().native, "v1 file must load as non-native");
        CHECK(a.hasHnswUpper() && sameLinks(a.hnswUpper(), idx.hnswUpper()), "v1 links differ");
    }
    auto loads_ignored = [&](const char* what) {
        try {
            auto a = ArcFlareIndex::load(dir + "/aqindex");
            a.loadMultiTier(dir);
            CHECK(!a.hasHnswUpper(), "%s: corrupt sidecar accepted", what);
        } catch (const std::exception& e) {
            CHECK(false, "%s: load threw %s", what, e.what());
        }
    };
    put(good.substr(0, good.size() - 4));
    loads_ignored("truncated trailer");
    put(good.substr(0, good.size() - 20));
    loads_ignored("partial trailer");
    {
        std::string b = good;
        b[b.size() - 24] ^= 0x5A;
        put(b);
    }
    loads_ignored("trailer magic");
    {
        std::string b = good;
        b[b.size() - 16] = 0;
        b[b.size() - 15] = 0;
        b[b.size() - 14] = 0;
        b[b.size() - 13] = 0;
        put(b);
    }
    loads_ignored("M = 0");
    {
        std::string b = good;
        b[b.size() - 20] = 9;
        put(b);
    }
    loads_ignored("trailer version");
    put(good + "x");
    loads_ignored("trailing garbage");
    put(good);
    removeDir(dir);
}

// ---------- U8 ----------
static std::vector<uint32_t> bits(const ArcFlareIndex& idx, const std::vector<std::vector<float>>& qs, bool seed) {
    std::vector<uint32_t> out;
    SearchContext ctx;
    for (const auto& q : qs) {
        auto r = runOne(idx, q, seed, BeamMode::FP16, 64, ctx);
        for (const auto& x : r) {
            uint32_t b;
            std::memcpy(&b, &x.distance, 4);
            out.push_back(x.id);
            out.push_back(b);
        }
    }
    return out;
}
static void testFlagOffAndErrors(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs) {
    auto more = clusteredVecs(150, D, 9);
    auto flat = flatFromVecs(more);
    ArcFlareIndex bare = buildMT(ds, D), nat = buildNative(ds);
    bare.insertBatch(flat.data(), 150, 1);
    nat.insertBatch(flat.data(), 150, 1);
    for (const auto& v : more) {
        bare.insert(v);
        nat.insert(v);
    }
    bare.remove(5);
    nat.remove(5);
    CHECK(bits(bare, qs, false) == bits(nat, qs, false),
          "flag off must be bit-identical with/without a native hierarchy");

    ArcFlareIndex e = buildMT(ds, D);
    bool threw = false;
    try {
        e.buildNativeUpper({1, 64, 1});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw, "M=1 accepted");
    threw = false;
    try {
        e.buildNativeUpper({8, 0, 1});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw, "efc=0 accepted");
    CHECK(!e.hasHnswUpper(), "failed build left a hierarchy");
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 32;
    prop.metric = MetricType::InnerProduct;
    auto ip = buildMTWithProp(ds, D, prop);
    threw = false;
    try {
        ip.buildNativeUpper(kP);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw, "inner-product metric accepted");
    SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(42);
    ArcFlareIndex::Property p2;
    p2.dimension = D;
    ArcFlareIndex empty(p2, std::move(bq), std::make_unique<SoAGraph>((D + 63) / 64), {}, {});
    threw = false;
    try {
        empty.buildNativeUpper(kP);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw, "empty index accepted");
}

// ---------- U9 ----------
static void testConcurrent(const std::vector<std::vector<float>>& ds, const std::vector<std::vector<float>>& qs) {
    ArcFlareIndex idx = buildNative(ds);
    idx.buildSQ4U();
    auto more = clusteredVecs(240, D, 10);
    std::atomic<bool> stop{false};
    std::atomic<int> bad{0};
    auto searcher = [&]() {
        SearchParameters p;
        p.k = 10;
        p.ef = 64;
        p.beam_mode = BeamMode::SQ4U;
        p.hnsw_seed = true;
        SearchContext ctx;
        size_t i = 0;
        while (!stop.load()) {
            auto r = idx.search(qs[i++ % qs.size()], p, ctx);
            if (r.size() != 10) ++bad;
            for (const auto& x : r)
                if (x.id >= ds.size() + 2 * more.size()) ++bad;
            // glibc's shared_mutex prefers readers: back-to-back searchers would starve the writer forever.
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    };
    std::thread t1(searcher), t2(searcher);
    for (const auto& v : more) idx.insert(v);
    auto flat = flatFromVecs(more);
    idx.insertBatch(flat.data(), (int)more.size(), 1);
    stop = true;
    t1.join();
    t2.join();
    CHECK(bad.load() == 0, "%d malformed results during concurrent insert", bad.load());
    checkStructure(idx.hnswUpper(), ds.size() + 2 * more.size(), "U9");
}

// ---------- U10 angular / cosine: zero-norm rows and tombstones ----------
static std::vector<float> unit(std::vector<float> v) {
    float n = 0;
    for (float x : v) n += x * x;
    if (n > 0) {
        n = 1.f / std::sqrt(n);
        for (float& x : v) x *= n;
    }
    return v;
}
static void testAngular(const std::vector<std::vector<float>>& qs) {
    auto ds = clusteredVecs(600, D, 42);
    const std::vector<uint32_t> zero = {10, 50, 77, 300};
    for (uint32_t i : zero) std::fill(ds[i].begin(), ds[i].end(), 0.f);
    ArcFlareIndex idx = buildMT(ds, D, 0, MetricType::Angular);
    std::set<uint32_t> excluded(zero.begin(), zero.end());
    for (uint32_t id = 3; id < ds.size(); id += 17) {
        idx.remove(id);
        excluded.insert(id);
    }
    idx.buildNativeUpper(kP);
    const HnswUpper& u = idx.hnswUpper();
    checkStructure(u, ds.size(), "U10 angular build");
    size_t expect = 0;
    for (uint32_t id = 0; id < ds.size(); ++id) {
        const bool want = HnswUpper::drawLevel(kP.seed, id, kP.M) >= 1 && !excluded.count(id);
        CHECK(u.isUpper(id) == want, "id %u: upper=%d expected %d (excluded=%d)", id, (int)u.isUpper(id), (int)want,
              (int)excluded.count(id));
        expect += want;
        if (!u.isUpper(id)) continue;
        for (int l = 1; l <= (int)u.pool[u.off[id]]; ++l) {
            const uint32_t* p;
            uint16_t n;
            u.nbrs(id, l, p, n);
            for (uint16_t i = 0; i < n; ++i) CHECK(!excluded.count(p[i]), "node %u links excluded id %u", id, p[i]);
        }
    }
    CHECK(u.n_nodes == expect, "n_nodes %u != %zu", u.n_nodes, expect);
    // cosine descent quality (distance = 1 - cos on unit vectors)
    std::vector<std::vector<float>> un(ds.size());
    for (size_t i = 0; i < ds.size(); ++i) un[i] = unit(ds[i]);
    auto cosd = [](const std::vector<float>& a, const std::vector<float>& b) {
        float s = 0;
        for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
        return 1.f - s;
    };
    int exact = 0;
    for (const auto& q0 : qs) {
        const auto q = unit(q0);
        auto r = u.descend([&](uint32_t id) { return cosd(q, un[id]); },
                           [&](uint32_t id) { return !idx.graph_->isTombstone(id); });
        float best = INFINITY;
        for (uint32_t id = 0; id < ds.size(); ++id)
            if (u.isUpper(id)) best = std::min(best, cosd(q, un[id]));
        exact += std::fabs(r.dist - best) <= 1e-4f;
    }
    CHECK(exact >= (int)(0.6 * (double)qs.size()), "angular descent found the nearest upper node for %d/%zu queries",
          exact, qs.size());
    // maintenance: zero-norm rows are never promoted, normal rows are, according to the level draw
    auto more = clusteredVecs(240, D, 11);
    for (size_t i = 0; i < more.size(); i += 2) std::fill(more[i].begin(), more[i].end(), 0.f);
    auto flat = flatFromVecs(more);
    idx.insertBatch(flat.data(), (int)more.size(), 1);
    const HnswUpper& v = idx.hnswUpper();
    size_t promoted = 0;
    for (uint32_t i = 0; i < more.size(); ++i) {
        const uint32_t id = (uint32_t)ds.size() + i;
        const bool want = i % 2 == 1 && HnswUpper::drawLevel(kP.seed, id, kP.M) >= 1;
        CHECK(v.isUpper(id) == want, "inserted id %u (%s): upper=%d expected %d", id, i % 2 ? "normal" : "zero",
              (int)v.isUpper(id), (int)want);
        promoted += want;
    }
    CHECK(promoted > 5, "test setup: only %zu normal rows promoted", promoted);
    checkStructure(v, ds.size() + more.size(), "U10 angular after insertBatch");
}

int main() {
    constexpr int N = 600;
    auto ds = clusteredVecs(N, D, 42);
    auto qs = clusteredVecs(40, D, 99);
    testStructureAndDeterminism(ds);
    testDescentQuality(ds, qs);
    testInsertReachesNewNodes();
    testInsertSq4uCaches();
    testRemove(ds, qs);
    testReorder(ds, qs);
    testPersistence(ds);
    testFlagOffAndErrors(ds, qs);
    testConcurrent(ds, qs);
    testAngular(qs);
    if (g_fail) {
        std::printf("test_hnsw_upper_native: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_hnsw_upper_native: OK\n");
    return 0;
}
