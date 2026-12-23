// tests/test_insert_concurrent.cpp
//
// D7/T4: insert() = insertPlan() (shared lock: candidate search + prune) + insertCommit() (exclusive lock).
//   S1  serial equivalence: insert() commits the same graph as a commit that discards the plan and searches in-lock
//       (the previous single-lock implementation), for the route() and the SQ4U candidate source.
//   S2  deterministic staleness, plan -> other writers -> commit:
//         a) a node inserted between plan and commit is merged into the candidates (identical vector must be linked),
//         b) a neighbour removed in between is not linked,
//         c) ids renumbered in between (remove + rebuild(), then growth past the planned size) discard the plan,
//         d) more than kInsertMaxWindow nodes in between fall back to the in-lock search,
//         e) a quantizer rebuilt in between (buildSQ4U) discards the prepared multi-tier encoding.
//       Every new node's centroid id / RoutingPQ codes / SQ4U record must equal a fresh encoding of its stored row
//       (also in S1, S3).
//   S4  selectEntryPoints() (refreshed inside the exclusive section every 4*n_entry_points inserts) equals a verbatim
//   copy of the
//       previous implementation (O(N) activeCount() per round, one rng draw per candidate) for several graphs,
//       tombstones, n and seeds.
//   S5  insertBatch's grouped parallel backlink commit (addBatchBacklinks) leaves every overflow row exactly as the
//   serial loop does. S6  writer starvation: with 6 searchers that never sleep, an insert() and a remove() still
//   complete promptly (glibc's reader-preferring
//       shared_mutex otherwise lets overlapping readers keep a writer waiting; the gate is SoAGraph::lockExclusive /
//       yieldToWriters).
//   S3  stress: inserters (incl. identical vectors), an insertBatch thread, searchers and a remover run at once; after
//   every round a
//       single-threaded invariant checker walks the graph (no lost / duplicated ids, rows and sign codes belong to the
//       right id, every new node has bounded out-edges to existing ids and its backlinks, overflow entries are
//       symmetric, every new node is found by its own query, searchers always got k results with no tombstone). 50
//       rounds per configuration.
// No race detector runs on this host (vm.overcommit_memory=2 breaks TSan's shadow mapping): the checker is the oracle.
// Private members are reached via `#define private public` around Index.hpp only.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <thread>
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

static std::atomic<int> g_failures{0};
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

static constexpr int D = 128, N0 = 1500;

static ArcFlareIndex::Property makeProp() {
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 32;
    prop.metric = ArcFlare::MetricType::L2;
    return prop;
}

static ArcFlareIndex build(const std::vector<Vec>& base, bool sq4u, bool upper = false) {
    auto idx = qcbtest::buildMTWithProp(base, D, makeProp(), /*multi_tier=*/true, 1);
    if (sq4u) idx.buildSQ4U();
    if (upper) idx.buildNativeUpper();
    return idx;
}

static std::vector<uint32_t> fwd(const ArcFlareIndex& idx, uint32_t v) {
    std::vector<uint32_t> o;
    for (uint32_t x : idx.graph_->getNeighbors(v)) o.push_back(x);
    return o;
}
static std::vector<uint32_t> ovf(const ArcFlareIndex& idx, uint32_t v) {
    std::vector<uint32_t> o;
    for (uint32_t x : idx.graph_->getOverflow(v)) o.push_back(x);
    return o;
}
static bool has(const std::vector<uint32_t>& l, uint32_t x) {
    return std::find(l.begin(), l.end(), x) != l.end();
}

// Index of the node whose stored fp16 row equals the fp16 conversion of `v` (the newest one on ties), or UINT32_MAX.
static uint32_t findRow(const ArcFlareIndex& idx, const Vec& v) {
    std::vector<uint16_t> row(D);
    for (int j = 0; j < D; ++j) row[static_cast<size_t>(j)] = ArcFlare::float_to_fp16(v[static_cast<size_t>(j)]);
    for (uint32_t id = static_cast<uint32_t>(idx.graph_->size()); id-- > 0;)
        if (std::equal(row.begin(), row.end(), idx.raw_flat_.begin() + static_cast<size_t>(id) * D)) return id;
    return UINT32_MAX;
}

// The per-node multi-tier codes stored for `id` equal a fresh encoding of its stored fp16 row.
static bool encodingMatches(const ArcFlareIndex& idx, uint32_t id) {
    ArcFlareIndex::NodeEncoding e;
    idx.prepareNodeEncoding(idx.raw_flat_.data() + static_cast<size_t>(id) * D, e);
    if (!e.valid) return true;
    bool ok = true;
    if (idx.graph_->hasCids()) ok &= idx.graph_->centroidId(id) == e.cid;
    if (e.has_rpq) {
        const size_t m = e.rpq.size();
        ok &= idx.routing_pq_codes_.size() >= (static_cast<size_t>(id) + 1) * m &&
              std::equal(e.rpq.begin(), e.rpq.end(),
                         idx.routing_pq_codes_.begin() + static_cast<std::ptrdiff_t>(id * m)) &&
              idx.routing_pq_norm_sq_[id] == e.rpq_nsq;
    }
    if (e.has_sq4u) {
        const size_t st = static_cast<size_t>(idx.sq4u_stride_);
        ok &= idx.sq4u_rec_.size() >= (static_cast<size_t>(id) + 1) * st &&
              std::equal(e.sq4u.begin(), e.sq4u.end(), idx.sq4u_rec_.begin() + static_cast<std::ptrdiff_t>(id * st));
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Invariant checker. `added` maps every id inserted since the index was built to the vector that was inserted under it.
// ---------------------------------------------------------------------------------------------------------------------------------
static void checkInvariants(ArcFlareIndex& idx, const std::map<uint32_t, Vec>& added, uint32_t first_new,
                            const char* tag) {
    const size_t n = idx.graph_->size();
    const int max_edges = idx.prop_.max_edges;
    CHECK(idx.raw_flat_.size() == n * D, "%s: raw_flat_ %zu != %zu", tag, idx.raw_flat_.size(), n * D);
    for (uint32_t ep : idx.entry_points_) CHECK(ep < n, "%s: entry point %u >= size", tag, ep);

    // Each id in [first_new, n) was handed out exactly once.
    CHECK(added.size() == n - first_new, "%s: %zu ids returned for %zu new nodes", tag, added.size(), n - first_new);
    uint32_t expect = first_new;
    for (const auto& [id, v] : added) {
        CHECK(id == expect, "%s: id gap/duplicate at %u (expected %u)", tag, id, expect);
        expect = id + 1;
    }

    for (const auto& [id, v] : added) {
        if (id >= n) continue;
        // The row and the sign code stored under the id are the ones of the vector inserted under it.
        bool same_row = true;
        for (int j = 0; j < D; ++j)
            same_row &= idx.raw_flat_[static_cast<size_t>(id) * D + static_cast<size_t>(j)] ==
                        ArcFlare::float_to_fp16(v[static_cast<size_t>(j)]);
        CHECK(same_row, "%s: raw row of %u is not its vector", tag, id);
        std::vector<uint64_t> bq(static_cast<size_t>((D + 63) / 64) * 2, 0u);
        idx.bq_.encode(v.data(), bq.data());
        CHECK(std::equal(bq.begin(), bq.end(), idx.graph_->getNodeSign(id)), "%s: sign code of %u is not its vector's",
              tag, id);
        CHECK(encodingMatches(idx, id), "%s: multi-tier codes of %u are not the encoding of its row", tag, id);

        // Forward edges: present, bounded, unique, existing ids, no self loop.
        const auto f = fwd(idx, id);
        CHECK(!f.empty(), "%s: node %u has no out-edge", tag, id);
        // insert() does not cap at max_edges: it keeps what the alpha-RNG prune accepts from <= 2*max_edges candidates
        // (route) plus the nodes of the commit window.
        const int deg_bound = 2 * max_edges + static_cast<int>(ArcFlareIndex::kInsertMaxWindow);
        CHECK(static_cast<int>(f.size()) <= deg_bound, "%s: node %u out-degree %zu > %d", tag, id, f.size(), deg_bound);
        CHECK(std::set<uint32_t>(f.begin(), f.end()).size() == f.size(), "%s: node %u has duplicate forward edges", tag,
              id);
        for (uint32_t u : f) {
            CHECK(u < n && u != id, "%s: node %u has bad forward edge %u", tag, id, u);
            if (u >= n || u == id) continue;
            // Backlink symmetry: u lists id (overflow, or CSR if u is itself a newer node).
            CHECK(has(ovf(idx, u), id) || has(fwd(idx, u), id), "%s: no backlink %u -> %u", tag, u, id);
        }
        // Overflow bound: a list holds each id at most once, only existing ids, and every entry that comes from a new
        // node is a real forward edge of that node.
        const auto o = ovf(idx, id);
        CHECK(std::set<uint32_t>(o.begin(), o.end()).size() == o.size(), "%s: node %u has duplicate overflow entries",
              tag, id);
        for (uint32_t w : o) {
            CHECK(w < n && w != id, "%s: node %u has bad overflow entry %u", tag, id, w);
            if (w >= first_new && w < n)
                CHECK(has(fwd(idx, w), id), "%s: overflow entry %u of %u is not a forward edge of %u", tag, w, id, w);
        }
        CHECK(!idx.graph_->isTombstone(id), "%s: new node %u is tombstoned", tag, id);
    }
}

// Searches the new vectors; a node counts as found when its own id or an identical vector (distance ~0) is in the
// top 5.
static double selfRecall(ArcFlareIndex& idx, const std::map<uint32_t, Vec>& added) {
    int hit = 0, tot = 0;
    for (const auto& [id, v] : added) {
        const auto r = idx.search(v, 5);
        ++tot;
        for (const auto& e : r)
            if (e.id == id || e.distance < 0.05f) {
                ++hit;
                break;
            }
    }
    return tot ? static_cast<double>(hit) / tot : 1.0;
}

static bool sameGraph(const ArcFlareIndex& a, const ArcFlareIndex& b) {
    if (a.graph_->size() != b.graph_->size() || a.raw_flat_ != b.raw_flat_) return false;
    if (a.routing_pq_codes_ != b.routing_pq_codes_ || a.routing_pq_norm_sq_ != b.routing_pq_norm_sq_ ||
        a.sq4u_rec_ != b.sq4u_rec_)
        return false;
    if (a.graph_->hasCids())
        for (uint32_t v = 0; v < a.graph_->size(); ++v)
            if (a.graph_->centroidId(v) != b.graph_->centroidId(v)) return false;
    for (uint32_t v = 0; v < a.graph_->size(); ++v)
        if (fwd(a, v) != fwd(b, v) || ovf(a, v) != ovf(b, v)) return false;
    return a.entry_points_ == b.entry_points_;
}

// Verbatim copy of the selectEntryPoints() that insert() used before T4.
static std::vector<uint32_t> selectEntryPointsRef(const ArcFlare::SoAGraph& graph, int n, uint32_t seed) {
    if (n <= 0 || graph.size() == 0) return {};
    const int words = graph.words();
    const int Dw = words * 64;
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> pick(0, static_cast<uint32_t>(graph.size()) - 1);
    std::vector<uint32_t> selected;
    for (int attempt = 0; attempt < 1000 && selected.empty(); ++attempt) {
        uint32_t c = pick(rng);
        if (!graph.isTombstone(c)) selected.push_back(c);
    }
    if (selected.empty()) return {};
    while (static_cast<int>(selected.size()) < n) {
        const int cand_size = std::min(200, static_cast<int>(graph.activeCount()));
        if (cand_size == 0) break;
        float best_min_dist = -1.0f;
        uint32_t best_id = selected[0];
        for (int t = 0; t < cand_size; ++t) {
            uint32_t c = pick(rng);
            if (graph.isTombstone(c)) continue;
            bool already = false;
            for (uint32_t s : selected)
                if (s == c) {
                    already = true;
                    break;
                }
            if (already) continue;
            float min_d = std::numeric_limits<float>::infinity();
            for (uint32_t s : selected) {
                float d = ArcFlare::signDist(graph.getNodeSign(s), graph.getNodeSign(c), words, Dw);
                if (d < min_d) min_d = d;
            }
            if (min_d > best_min_dist) {
                best_min_dist = min_d;
                best_id = c;
            }
        }
        if (best_min_dist < 0.0f) break;
        selected.push_back(best_id);
    }
    return selected;
}

int main() {
    std::cout << std::unitbuf;
    const auto all = qcbtest::clusteredVecs(N0 + 1200, D, 31337);
    const std::vector<Vec> base(all.begin(), all.begin() + N0);
    const std::vector<Vec> extra(all.begin() + N0, all.end());

    // ---- S1: serial equivalence with the in-lock search ----
    for (const bool sq4u : {false, true}) {
        auto a = build(base, sq4u), b = build(base, sq4u);
        a.setInsertSq4uCandidates(sq4u, 0);
        b.setInsertSq4uCandidates(sq4u, 0);
        for (int i = 0; i < 120; ++i) {
            const uint32_t ia = a.insert(extra[static_cast<size_t>(i)]);
            ArcFlareIndex::InsertPlan plan;
            b.insertPlan(extra[static_cast<size_t>(i)], plan);
            CHECK(plan.ok, "S1: plan did not run its search");
            plan.ok = false; // discard: the commit searches and encodes in-lock like the previous implementation
            plan.enc = ArcFlareIndex::NodeEncoding{};
            const uint32_t ib = b.insertCommit(plan);
            CHECK(ia == ib, "S1: ids %u vs %u", ia, ib);
        }
        CHECK(sameGraph(a, b), "S1 sq4u=%d: planned insert() differs from the in-lock search", sq4u);
        std::cout << "[S1] sq4u=" << sq4u << " 120 serial inserts: planned == in-lock graph: " << sameGraph(a, b)
                  << "\n";
    }

    // ---- S2: staleness ----
    for (const bool sq4u : {false, true}) {
        const char* tag = sq4u ? "S2/sq4u" : "S2/route";
        // a) a node committed between plan and commit is a candidate
        {
            auto idx = build(base, sq4u);
            idx.setInsertSq4uCandidates(sq4u, 0);
            const Vec& v = extra[0];
            ArcFlareIndex::InsertPlan plan;
            idx.insertPlan(v, plan);
            const uint32_t twin = idx.insert(v); // identical vector, committed after the plan
            CHECK(!has(plan.pruned, twin), "%s a: planned list already contains the twin", tag);
            const uint32_t id = idx.insertCommit(plan);
            CHECK(id == twin + 1, "%s a: id %u", tag, id);
            CHECK(has(fwd(idx, id), twin),
                  "%s a: node committed between plan and commit was not merged into the candidates", tag);
            CHECK(!fwd(idx, id).empty(), "%s a: no out-edge", tag);
        }
        // b) a planned neighbour removed before the commit is not linked
        {
            auto idx = build(base, sq4u);
            idx.setInsertSq4uCandidates(sq4u, 0);
            ArcFlareIndex::InsertPlan plan;
            idx.insertPlan(base[300], plan);
            CHECK(!plan.pruned.empty(), "%s b: empty plan", tag);
            const uint32_t victim = plan.pruned[0];
            idx.remove(victim);
            const uint32_t id = idx.insertCommit(plan);
            const auto f = fwd(idx, id);
            CHECK(!has(f, victim) && !f.empty(), "%s b: removed neighbour %u still linked (degree %zu)", tag, victim,
                  f.size());
            for (uint32_t u : f) CHECK(!idx.graph_->isTombstone(u), "%s b: tombstone %u linked", tag, u);
        }
        // c) ids renumbered between plan and commit: the plan must be discarded even when the graph has grown back past
        // its size
        {
            auto idx = build(base, sq4u);
            idx.setInsertSq4uCandidates(sq4u, 0);
            const Vec& v = base[200];
            ArcFlareIndex::InsertPlan plan;
            idx.insertPlan(v, plan);
            const uint32_t twin_old = findRow(idx, v);
            CHECK(twin_old == 200 && has(plan.pruned, 200), "%s c: plan lacks the twin (%u)", tag, twin_old);
            std::set<uint32_t> eps(idx.entry_points_.begin(), idx.entry_points_.end());
            int removed = 0;
            for (uint32_t id = 0; id < 100 && removed < 40; ++id)
                if (!eps.count(id)) {
                    idx.remove(id);
                    ++removed;
                }
            idx.rebuild(); // compaction: id 200 -> 200 - removed
            CHECK(idx.graph_->size() == static_cast<size_t>(N0 - removed), "%s c: size %zu", tag, idx.graph_->size());
            for (int i = 0; i < removed + 5; ++i)
                idx.insert(extra[static_cast<size_t>(10 + i)]); // size back above plan.size
            const uint32_t twin_new = findRow(idx, v);
            CHECK(twin_new == static_cast<uint32_t>(200 - removed), "%s c: twin at %u", tag, twin_new);
            const uint32_t id = idx.insertCommit(plan);
            const auto f = fwd(idx, id);
            CHECK(has(f, twin_new), "%s c: stale plan used after ids were renumbered (twin %u not linked)", tag,
                  twin_new);
            for (uint32_t u : f) CHECK(u < idx.graph_->size() && u != id, "%s c: bad edge %u", tag, u);
        }
        // d) a window longer than kInsertMaxWindow falls back to the in-lock search
        {
            auto idx = build(base, sq4u);
            idx.setInsertSq4uCandidates(sq4u, 0);
            const Vec& v = extra[0];
            ArcFlareIndex::InsertPlan plan;
            idx.insertPlan(v, plan);
            for (uint32_t i = 0; i < ArcFlareIndex::kInsertMaxWindow + 5; ++i) idx.insert(extra[1 + i]);
            const uint32_t twin = idx.insert(v);
            const uint32_t id = idx.insertCommit(plan);
            CHECK(has(fwd(idx, id), twin), "%s d: long window: in-lock fallback did not find the twin", tag);
        }
        // e) a quantizer rebuilt between plan and commit discards the prepared encoding
        if (!sq4u) {
            auto idx = build(base, false);
            ArcFlareIndex::InsertPlan plan;
            idx.insertPlan(extra[3], plan);
            CHECK(plan.enc.valid && !plan.enc.has_sq4u, "%s e: plan encoding", tag);
            idx.buildSQ4U();
            const uint32_t id = idx.insertCommit(plan);
            CHECK(idx.hasSQ4U() &&
                      idx.sq4u_rec_.size() == (static_cast<size_t>(id) + 1) * static_cast<size_t>(idx.sq4u_stride_),
                  "%s e: SQ4U store not grown", tag);
            CHECK(encodingMatches(idx, id), "%s e: stale encoding applied after buildSQ4U()", tag);
        }
        std::cout << "[S2] " << tag << " staleness cases done\n";
    }

    // ---- S4: selectEntryPoints equivalence ----
    {
        int cmp = 0, bad = 0;
        for (const uint32_t n_nodes : {1u, 2u, 17u, 300u, 1500u}) {
            auto idx = build(std::vector<Vec>(all.begin(), all.begin() + std::max<uint32_t>(n_nodes, 40)), false);
            // tiny graphs: the index above has >= 40 nodes; tombstone most of the rest in the smallest cases
            for (uint32_t t = 0; t < idx.graph_->size(); t += 3)
                if (n_nodes != 1500u) idx.graph_->removeNode(t);
            for (const int n : {1, 2, 8, 32, 64, 5000})
                for (const uint32_t seed : {42u, 7u, 123456u}) {
                    ++cmp;
                    if (ArcFlareIndex::selectEntryPoints(*idx.graph_, n, seed) !=
                        selectEntryPointsRef(*idx.graph_, n, seed))
                        ++bad;
                }
        }
        std::cout << "[S4] selectEntryPoints == previous implementation: " << cmp - bad << "/" << cmp << "\n";
        CHECK(bad == 0, "S4: %d of %d selectEntryPoints calls differ from the previous implementation", bad, cmp);
    }

    // ---- S5: grouped backlinks == serial loop ----
    {
        std::mt19937 r(99);
        int bad = 0, cases = 0;
        for (const int P : {2, 3, 8}) {
            auto a = build(base, false), b = build(base, false);
            std::vector<std::vector<uint32_t>> adj(300);
            for (auto& l : adj) {
                std::set<uint32_t> s;
                while (s.size() < 24) s.insert(r() % 200); // few targets: many rows get ids from many batch nodes
                l.assign(s.begin(), s.end());
            }
            // some rows are non-empty before the batch, in both graphs
            for (uint32_t v = 0; v < 400; v += 7) {
                a.graph_->addOverflowEdge(v, 7777);
                b.graph_->addOverflowEdge(v, 7777);
            }
            a.addBatchBacklinks(N0, adj, 1);
            b.addBatchBacklinks(N0, adj, P);
            ++cases;
            bool same = a.graph_->hasAnyOverflow() == b.graph_->hasAnyOverflow();
            for (uint32_t v = 0; v < a.graph_->size(); ++v) same &= ovf(a, v) == ovf(b, v);
            // getOverflow() reads nothing while the non-empty-row count is 0, so a wrong count shows up in the row
            // comparison above
            if (!same) ++bad;
        }
        std::cout << "[S5] grouped backlinks == serial loop: " << cases - bad << "/" << cases << "\n";
        CHECK(bad == 0, "S5: %d of %d thread counts differ from the serial backlink loop", bad, cases);
    }

    // ---- S6: writers are not starved by saturated searchers ----
    {
        auto idx = build(base, true);
        idx.setInsertSq4uCandidates(true, 0);
        ArcFlare::SearchParameters p;
        p.k = 5;
        std::atomic<bool> stop{false};
        std::atomic<size_t> searches{0};
        std::vector<std::thread> sr;
        for (int s = 0; s < 6; ++s)
            sr.emplace_back([&, s] {
                std::mt19937 r(static_cast<uint32_t>(s));
                while (!stop.load(std::memory_order_relaxed)) {
                    idx.searchBatch({base[r() % base.size()]}, p, 1);
                    ++searches;
                }
            });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        double worst = 0.0;
        std::atomic<bool> writers_done{false};
        const auto t0 = std::chrono::steady_clock::now();
        std::thread writer([&] {
            for (int i = 0; i < 60; ++i) {
                const auto a = std::chrono::steady_clock::now();
                idx.insert(extra[static_cast<size_t>(i)]);
                if (i % 10 == 9) idx.remove(static_cast<uint32_t>(100 + i));
                worst = std::max(worst, std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
            }
            writers_done = true;
        });
        // A starved writer never returns: give up after 20 s instead of hanging the suite.
        while (!writers_done.load() && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(20))
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (!writers_done.load()) {
            std::fprintf(stderr, "%s:%d FAIL S6: writer starved by 6 saturated searchers for 20 s\n", __FILE__,
                         __LINE__);
            std::cout << "FAILED\n";
            std::_Exit(1);
        }
        writer.join();
        const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        stop = true;
        for (auto& th : sr) th.join();
        std::cout << "[S6] 60 inserts + 6 removes against 6 saturated searchers: " << total << " s total, worst call "
                  << worst * 1e3 << " ms, searches done " << searches.load() << "\n";
        CHECK(total < 10.0 && worst < 2.0, "S6: writers starved by searchers (total %.2f s, worst %.3f s)", total,
              worst);
    }

    // ---- S3: stress ----
    struct Cfg {
        const char* name;
        bool sq4u, upper;
    };
    const Cfg cfgs[] = {{"route", false, false}, {"sq4u-cand", true, false}, {"sq4u-cand+native-upper", true, true}};
    const int kRounds = 50, kInserters = 4, kPerThread = 24,
              kBatch = 200; // 200 rows x ~30 edges: the parallel backlink path (>= 4096 pairs)
    for (const Cfg& cfg : cfgs) {
        auto idx = build(base, cfg.sq4u, cfg.upper);
        idx.setInsertSq4uCandidates(cfg.sq4u, 0);
        std::mt19937 rng(1234);
        std::set<uint32_t> protect(idx.entry_points_.begin(), idx.entry_points_.end());
        size_t next_extra = 0, searches = 0, empty_results = 0;
        double worst_recall = 1.0;
        for (int round = 0; round < kRounds; ++round) {
            const uint32_t first_new = static_cast<uint32_t>(idx.graph_->size());
            std::map<uint32_t, Vec> added;
            std::vector<std::vector<std::pair<uint32_t, Vec>>> got(kInserters);
            // Inserter t takes its own slice, except that threads 0 and 1 insert the same vectors (duplicate vectors in
            // flight).
            std::vector<std::vector<Vec>> work(kInserters);
            for (int t = 0; t < kInserters; ++t)
                for (int i = 0; i < kPerThread; ++i) {
                    const int src = (t == 1 ? 0 : t) * kPerThread + i;
                    work[static_cast<size_t>(t)].push_back(
                        extra[(next_extra + static_cast<size_t>(src)) % extra.size()]);
                }
            next_extra += kInserters * kPerThread;
            const bool with_batch = round % 2 == 0, with_remove = round % 3 != 0;
            std::vector<Vec> batch_vecs;
            std::vector<float> batch_flat;
            if (with_batch)
                for (int i = 0; i < kBatch; ++i) {
                    batch_vecs.push_back(extra[(next_extra++) % extra.size()]);
                    batch_flat.insert(batch_flat.end(), batch_vecs.back().begin(), batch_vecs.back().end());
                }

            std::atomic<bool> stop{false};
            std::atomic<size_t> n_search{0}, n_empty{0};
            std::vector<std::thread> threads;
            for (int s = 0; s < 2; ++s)
                threads.emplace_back([&, s] {
                    ArcFlare::SearchParameters p;
                    p.k = 5;
                    if (cfg.sq4u) {
                        p.ef = 48;
                        p.sq4u = true;
                        p.hnsw_seed = cfg.upper;
                        p.pf2hop = cfg.upper;
                        p.beam_mode = ArcFlare::BeamMode::SQ4U;
                    }
                    std::mt19937 r(static_cast<uint32_t>(round * 7 + s));
                    while (!stop.load(std::memory_order_relaxed)) {
                        const Vec& q = base[r() % base.size()];
                        const auto res = idx.searchBatch({q}, p, 1);
                        ++n_search;
                        if (res.empty() || res[0].size() < 5)
                            ++n_empty; // an edgeless node reached by a searcher returns < k
                        std::this_thread::sleep_for(
                            std::chrono::microseconds(50)); // glibc shared_mutex is reader-preferring (T1 finding 2)
                    }
                });
            std::vector<uint32_t> victims;
            if (with_remove)
                for (int i = 0; i < 6; ++i) {
                    uint32_t id;
                    do {
                        id = static_cast<uint32_t>(rng() % N0);
                    } while (protect.count(id) || id < 8);
                    victims.push_back(id);
                }
            std::thread remover([&] {
                for (uint32_t id : victims) {
                    std::this_thread::sleep_for(std::chrono::microseconds(300));
                    idx.remove(id);
                }
            });
            std::thread batcher([&] {
                if (with_batch) idx.insertBatch(batch_flat.data(), kBatch, 4);
            });
            std::vector<std::thread> ins;
            for (int t = 0; t < kInserters; ++t)
                ins.emplace_back([&, t] {
                    for (const Vec& v : work[static_cast<size_t>(t)])
                        got[static_cast<size_t>(t)].push_back({idx.insert(v), v});
                });
            for (auto& th : ins) th.join();
            batcher.join();
            remover.join();
            stop = true;
            for (auto& th : threads) th.join();
            searches += n_search;
            empty_results += n_empty;

            for (int t = 0; t < kInserters; ++t)
                for (auto& [id, v] : got[static_cast<size_t>(t)])
                    CHECK(added.emplace(id, v).second, "S3 %s: id %u returned twice", cfg.name, id);
            // insertBatch ids are not returned: they are the contiguous range that is left over; find it by row
            // identity.
            if (with_batch) {
                for (const Vec& v : batch_vecs) {
                    const uint32_t id = findRow(idx, v);
                    CHECK(id != UINT32_MAX && id >= first_new && !added.count(id), "S3 %s: batch row not found",
                          cfg.name);
                    if (id != UINT32_MAX) added.emplace(id, v);
                }
            }
            const std::string tag = std::string("S3/") + cfg.name + "/round " + std::to_string(round);
            checkInvariants(idx, added, first_new, tag.c_str());
            if (round % 10 == 9) {
                const double r = selfRecall(idx, added);
                worst_recall = std::min(worst_recall, r);
                CHECK(r >= 0.95, "%s: self recall %.3f", tag.c_str(), r);
            }
            if (g_failures.load() > 0) break;
        }
        std::cout << "[S3] " << cfg.name << ": " << kRounds << " rounds, final size " << idx.graph_->size()
                  << ", searches " << searches << " (short results " << empty_results << "), self recall worst "
                  << worst_recall << "\n";
        CHECK(empty_results == 0, "S3 %s: %zu searches returned fewer than k results (edgeless node visible?)",
              cfg.name, empty_results);
        if (g_failures.load() > 0) break;
    }

    if (g_failures.load() != 0) {
        std::cout << "FAILED: " << g_failures.load() << " check(s)\n";
        return 1;
    }
    std::cout << "PASSED\n";
    return 0;
}
