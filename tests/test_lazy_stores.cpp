// tests/test_lazy_stores.cpp
//
// D7/T5: insert()/insertBatch() keep the lazy per-node caches (raw u8 store, cluster tables, upper SQ4U codes) current
// instead of dropping them, so the first search after an insert is not an O(N) rebuild. The oracle is the lazy build
// itself: after the inserts, every cache equals what a from-scratch rebuild produces (cluster members/blocks
// bit-identical, raw u8 rows decode to the stored row) and searches return bit-identical results before and after that
// rebuild.
//   L1  D=128 integer data: raw u8 + cluster tables survive 200 inserts (incl. duplicates, i.e. distance ties) and
//   equal a rebuild. L2  D=256 sparse data (raw u8 column permutation active): appended rows use the existing
//   permutation, every row still decodes. L3  a non-integer row drops the raw u8 store (as the lazy build would refuse
//   it) and search still works. L4  a removal since the build drops the cluster tables at the next insert (a rebuild
//   excludes tombstoned members). L5  insertBatch appends the same way. L6  SQ4U + native upper hierarchy: the
//   hnsw_seed + SQ4U beam answers identically before / after dropping every cache. L7  promoted inserts patch the dense
//   upper view and its per-uid SQ4U codes in place: after every promoted insert the view still exists
//       and, expressed in node ids (uid numbering differs), equals a freshly built one; a large insertBatch falls back
//       to a rebuild.
// Private members are reached via `#define private public` around Index.hpp only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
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
using Vec = std::vector<float>;

// Integer vectors in [0, 255]; `sparse` zeroes every odd dimension (the raw u8 store then permutes columns by non-zero
// count).
static std::vector<Vec> intVecs(int N, int D, uint32_t seed, bool sparse) {
    auto v = qcbtest::clusteredVecs(N, D, seed, 0.15f);
    for (auto& x : v)
        for (int j = 0; j < D; ++j)
            x[static_cast<size_t>(j)] =
                (sparse && (j & 1)) ? 0.f
                                    : std::clamp(std::round(128.f + 40.f * x[static_cast<size_t>(j)]), 0.f, 255.f);
    return v;
}

static ArcFlareIndex build(const std::vector<Vec>& base, int D, bool sq4u_upper) {
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 32;
    prop.metric = ArcFlare::MetricType::L2;
    auto idx = qcbtest::buildMTWithProp(base, D, prop, /*multi_tier=*/true, 1);
    if (sq4u_upper) {
        idx.buildSQ4U();
        idx.buildNativeUpper();
    }
    return idx;
}

static std::vector<std::vector<ArcFlare::SearchResult>> answers(ArcFlareIndex& idx, const std::vector<Vec>& qs,
                                                                bool hs) {
    std::vector<std::vector<ArcFlare::SearchResult>> out;
    ArcFlare::SearchParameters p;
    p.k = 10;
    p.ef = 48;
    if (hs) {
        p.sq4u = true;
        p.hnsw_seed = true;
        p.pf2hop = true;
        p.beam_mode = ArcFlare::BeamMode::SQ4U;
    }
    for (const auto& q : qs) out.push_back(hs ? idx.searchBatch({q}, p, 1)[0] : idx.search(q, 10));
    return out;
}
static bool sameAnswers(const std::vector<std::vector<ArcFlare::SearchResult>>& a,
                        const std::vector<std::vector<ArcFlare::SearchResult>>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!qcbtest::sameResults(a[i], b[i])) return false;
    return true;
}

// Every row of the raw u8 store decodes (through the column permutation) to the stored fp16 row, and its norm is right.
static bool rawU8Consistent(const ArcFlareIndex& idx, int D) {
    const size_t n = idx.graph_->size();
    if (!idx.has_raw_u8_ || idx.raw_u8_nsq_.size() != n ||
        idx.raw_s8_.size() != n * static_cast<size_t>(idx.raw_u8_dpad_))
        return false;
    for (size_t i = 0; i < n; ++i) {
        const int8_t* r = idx.raw_s8_.data() + i * static_cast<size_t>(idx.raw_u8_dpad_);
        int32_t nsq = 0;
        for (int d = 0; d < D; ++d) {
            const size_t src =
                idx.raw_u8_perm_.empty() ? static_cast<size_t>(d) : idx.raw_u8_perm_[static_cast<size_t>(d)];
            const int u = r[d] + 128;
            if (static_cast<float>(u) != ArcFlare::fp16_to_float(idx.raw_flat_[i * static_cast<size_t>(D) + src]))
                return false;
            nsq += u * u;
        }
        for (int d = D; d < idx.raw_u8_dpad_; ++d)
            if (r[d] != 0) return false;
        if (nsq != idx.raw_u8_nsq_[i]) return false;
    }
    return true;
}

// Drops every lazy cache the way a structural rebuild would; the next search recomputes them from scratch.
static void dropAll(ArcFlareIndex& idx) {
    idx.invalidateClusterTables();
    idx.invalidateUpperCaches();
}

static Vec jitter(std::mt19937& rng, const Vec& v, int D, bool sparse) {
    Vec o = v;
    for (int j = 0; j < D; ++j) {
        if (sparse && (j & 1)) continue;
        if (rng() % 4 == 0)
            o[static_cast<size_t>(j)] =
                std::clamp(o[static_cast<size_t>(j)] + static_cast<float>(static_cast<int>(rng() % 5) - 2), 0.f, 255.f);
    }
    return o;
}

static void testGrowth(const char* tag, int D, bool sparse) {
    const auto base = intVecs(1500, D, 11, sparse);
    const auto queries = intVecs(24, D, 99, sparse);
    auto idx = build(base, D, false);
    answers(idx, queries, false); // populates the raw u8 store and the cluster tables
    CHECK(idx.has_raw_u8_, "%s: raw u8 store not built by the warm-up search", tag);
    CHECK(!idx.cluster_members_.empty() && !idx.cluster_local_blocks_.empty(),
          "%s: cluster tables not built (RoutingPQ missing?)", tag);
    CHECK(!sparse || idx.raw_u8_perm_.size() == static_cast<size_t>(D), "%s: expected an active column permutation",
          tag);
    const auto perm0 = idx.raw_u8_perm_;

    std::mt19937 rng(5);
    for (int i = 0; i < 200; ++i) {
        // Every third insert repeats an existing row exactly (distance tie to its centroid: must sort after the
        // original).
        const Vec v = (i % 3 == 0) ? base[static_cast<size_t>(rng() % base.size())]
                                   : jitter(rng, base[static_cast<size_t>(rng() % base.size())], D, sparse);
        idx.insert(v);
        CHECK(idx.has_raw_u8_ && !idx.cluster_members_.empty(), "%s: insert %d dropped a cache that can be extended",
              tag, i);
    }
    CHECK(idx.raw_u8_perm_ == perm0, "%s: appended rows must keep the permutation", tag);
    CHECK(rawU8Consistent(idx, D), "%s: raw u8 store does not match raw_flat_ after inserts", tag);
    size_t members = 0;
    for (const auto& m : idx.cluster_members_) members += m.size();
    CHECK(members == idx.graph_->size(), "%s: cluster tables hold %zu of %zu nodes", tag, members, idx.graph_->size());

    const auto inc = answers(idx, queries, false);
    const auto members_inc = idx.cluster_members_;
    const auto blocks_inc = idx.cluster_local_blocks_;
    const auto nbrs_inc = idx.cluster_neighbors_;
    dropAll(idx);
    const auto fresh = answers(idx, queries, false); // rebuilds everything lazily
    CHECK(members_inc == idx.cluster_members_, "%s: cluster_members_ differ from a rebuild", tag);
    CHECK(nbrs_inc == idx.cluster_neighbors_, "%s: cluster_neighbors_ differ from a rebuild", tag);
    bool blocks_same = blocks_inc.size() == idx.cluster_local_blocks_.size();
    for (size_t c = 0; blocks_same && c < blocks_inc.size(); ++c)
        blocks_same = blocks_inc[c].size() == idx.cluster_local_blocks_[c].size() &&
                      std::equal(blocks_inc[c].begin(), blocks_inc[c].end(), idx.cluster_local_blocks_[c].begin());
    CHECK(blocks_same, "%s: cluster_local_blocks_ differ from a rebuild", tag);
    CHECK(rawU8Consistent(idx, D), "%s: rebuilt raw u8 store inconsistent", tag);
    CHECK(sameAnswers(inc, fresh), "%s: search answers differ between the extended and the rebuilt caches", tag);
}

static void testNonInteger() {
    const int D = 128;
    const auto base = intVecs(1200, D, 21, false);
    auto idx = build(base, D, false);
    const auto queries = intVecs(8, D, 77, false);
    answers(idx, queries, false);
    CHECK(idx.has_raw_u8_, "L3: raw u8 store not built");
    Vec odd = base[3];
    odd[7] += 0.5f;
    idx.insert(odd);
    CHECK(!idx.has_raw_u8_, "L3: a non-integer row must drop the raw u8 store");
    const auto a = answers(idx, queries, false);
    CHECK(!idx.has_raw_u8_, "L3: the lazy build must refuse the non-integer data");
    CHECK(!a.empty() && a[0].size() == 10, "L3: search must still answer");
}

static void testRemoveThenInsert() {
    const int D = 128;
    const auto base = intVecs(1200, D, 31, false);
    auto idx = build(base, D, false);
    const auto queries = intVecs(8, D, 78, false);
    answers(idx, queries, false);
    idx.remove(5);
    idx.insert(base[10]);
    CHECK(idx.cluster_members_.empty(), "L4: tables built before a removal must be dropped by the next insert");
    answers(idx, queries, false);
    bool has5 = false;
    for (const auto& m : idx.cluster_members_) has5 |= std::find(m.begin(), m.end(), 5u) != m.end();
    CHECK(!has5, "L4: the rebuilt tables must not list the tombstoned node");
    idx.insert(base[11]);
    CHECK(!idx.cluster_members_.empty(), "L4: after the rebuild, inserts extend the tables again");
}

static void testBatch() {
    const int D = 128;
    const auto base = intVecs(1500, D, 41, false);
    auto idx = build(base, D, false);
    const auto queries = intVecs(16, D, 79, false);
    answers(idx, queries, false);
    const auto more = intVecs(150, D, 42, false);
    const auto flat = qcbtest::flatFromVecs(more);
    idx.insertBatch(flat.data(), static_cast<int>(more.size()), 2);
    CHECK(idx.has_raw_u8_ && !idx.cluster_members_.empty(), "L5: insertBatch dropped a cache that can be extended");
    CHECK(rawU8Consistent(idx, D), "L5: raw u8 store does not match raw_flat_ after insertBatch");
    const auto inc = answers(idx, queries, false);
    const auto members_inc = idx.cluster_members_;
    dropAll(idx);
    const auto fresh = answers(idx, queries, false);
    CHECK(members_inc == idx.cluster_members_, "L5: cluster_members_ differ from a rebuild");
    CHECK(sameAnswers(inc, fresh), "L5: answers differ between the extended and the rebuilt caches");
}

static void testHsUpper() {
    const int D = 128;
    const auto base = intVecs(2000, D, 51, false);
    auto idx = build(base, D, true);
    const auto queries = intVecs(24, D, 80, false);
    answers(idx, queries, true);
    CHECK(!idx.upper_sq4u_codes_.empty(), "L6: upper SQ4U codes not built by the warm-up search");
    idx.setInsertSq4uCandidates(true, 0);
    std::mt19937 rng(9);
    for (int i = 0; i < 150; ++i) idx.insert(jitter(rng, base[static_cast<size_t>(rng() % base.size())], D, false));
    CHECK(idx.has_raw_u8_, "L6: raw u8 store dropped");
    const auto inc = answers(idx, queries, true);
    dropAll(idx);
    const auto fresh = answers(idx, queries, true);
    CHECK(sameAnswers(inc, fresh), "L6: hnsw_seed + SQ4U answers differ between the extended and the rebuilt caches");
}

// Dense upper view in node ids: gid -> neighbour gids per level, plus entry and top level (independent of the uid
// numbering).
struct DenseGid {
    std::map<uint32_t, std::vector<std::vector<uint32_t>>> lists;
    uint32_t entry = 0;
    int ml = 0;
};
static DenseGid denseInGids(const ArcFlareIndex& idx) {
    DenseGid o;
    const auto& d = idx.hnsw_upper_.dense();
    o.entry = d.uid_to_gid[d.entry_uid];
    o.ml = d.maxlevel;
    for (uint32_t u = 0; u < d.uid_to_gid.size(); ++u) {
        std::vector<std::vector<uint32_t>> lv;
        for (int l = 1; l <= static_cast<int>(d.dense_pool[d.dense_off[u]]); ++l) {
            const uint32_t* p;
            uint16_t n;
            d.nbrs(u, l, p, n);
            std::vector<uint32_t> g;
            for (uint16_t i = 0; i < n; ++i) g.push_back(d.uid_to_gid[p[i]]);
            lv.push_back(g);
        }
        o.lists[d.uid_to_gid[u]] = lv;
    }
    return o;
}

static void testDensePatch() {
    const int D = 128;
    const auto base = intVecs(2000, D, 61, false);
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 32;
    prop.metric = ArcFlare::MetricType::L2;
    auto idx = qcbtest::buildMTWithProp(base, D, prop, true, 1);
    idx.buildSQ4U();
    ArcFlare::HnswUpper::NativeParams np;
    np.M = 8;
    np.ef_construction = 64;
    // A seed whose level draw gives one of the next inserts a level above everything built, so the entry and the top
    // level move.
    for (np.seed = 1;; ++np.seed) {
        int top_base = 0, top_new = 0;
        for (uint32_t id = 0; id < 2400; ++id) {
            const int L = ArcFlare::HnswUpper::drawLevel(np.seed, id, np.M);
            (id < 2000 ? top_base : top_new) = std::max(id < 2000 ? top_base : top_new, L);
        }
        if (top_new > top_base && top_new <= 6) break;
    }
    idx.buildNativeUpper(np);
    const auto queries = intVecs(24, D, 81, false);
    answers(idx, queries, true);
    CHECK(idx.hnsw_upper_.hasDense() && !idx.upper_sq4u_codes_.empty(),
          "L7: dense view / upper codes not built by the warm-up search");
    idx.setInsertSq4uCandidates(true, 0);
    std::mt19937 rng(13);
    int promoted = 0;
    const int top0 = idx.hnsw_upper_.maxlevel;
    const size_t stride = static_cast<size_t>(idx.sq4u_stride_);
    for (int i = 0; i < 400; ++i) {
        const uint32_t before = idx.hnsw_upper_.n_nodes;
        idx.insert(jitter(rng, base[static_cast<size_t>(rng() % base.size())], D, false));
        if (idx.hnsw_upper_.n_nodes == before) continue;
        ++promoted;
        CHECK(idx.hnsw_upper_.hasDense(), "L7: promoted insert %d dropped the dense view", i);
        CHECK(idx.upper_sq4u_codes_.size() == idx.hnsw_upper_.dense().uid_to_gid.size() * stride,
              "L7: upper SQ4U codes out of step after insert %d", i);
        // The codes belong to the nodes of their uid.
        const auto& u2g = idx.hnsw_upper_.dense().uid_to_gid;
        bool codes_match = true;
        for (size_t u = 0; u < u2g.size(); ++u)
            codes_match &= std::memcmp(idx.upper_sq4u_codes_.data() + u * stride, idx.sq4uAt(u2g[u]), stride) == 0;
        CHECK(codes_match, "L7: upper SQ4U code of some uid is not its node's record after insert %d", i);
    }
    CHECK(idx.hnsw_upper_.maxlevel > top0, "L7: the entry never moved up (test would not exercise it)");
    CHECK(promoted >= 20, "L7: only %d promoted inserts (test would not exercise the patch)", promoted);
    const auto inc = answers(idx, queries, true);
    const DenseGid patched = denseInGids(idx);
    dropAll(idx);
    const auto fresh = answers(idx, queries, true);
    const DenseGid rebuilt = denseInGids(idx);
    CHECK(patched.entry == rebuilt.entry && patched.ml == rebuilt.ml && patched.lists == rebuilt.lists,
          "L7: patched dense view differs from a rebuilt one");
    CHECK(sameAnswers(inc, fresh), "L7: answers differ between the patched and the rebuilt dense view");

    // A batch whose delta is too large to patch falls back to the lazy rebuild and still answers like it.
    const auto more = intVecs(400, D, 62, false);
    const auto flat = qcbtest::flatFromVecs(more);
    idx.insertBatch(flat.data(), static_cast<int>(more.size()), 2);
    const auto inc2 = answers(idx, queries, true);
    dropAll(idx);
    CHECK(sameAnswers(inc2, answers(idx, queries, true)), "L7: answers differ after a large insertBatch");
}

int main() {
    testGrowth("L1", 128, false);
    testGrowth("L2", 256, true);
    testNonInteger();
    testRemoveThenInsert();
    testBatch();
    testHsUpper();
    testDensePatch();
    if (g_failures) {
        std::fprintf(stderr, "test_lazy_stores: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_lazy_stores: all passed\n");
    return 0;
}
