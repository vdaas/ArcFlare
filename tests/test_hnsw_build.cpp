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
#define CHECK(c, ...)                                                                                                  \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c);                                                    \
            std::printf(__VA_ARGS__);                                                                                  \
            std::printf("\n");                                                                                         \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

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
            const uint32_t* p;
            uint16_t n;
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
    CHECK(n_up >= N / (size_t)M / 2 && n_up <= N / (size_t)M * 2, "%s: %zu upper nodes for N=%zu M=%d", tag, n_up, N,
          M);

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
    p.k = k;
    p.ef = ef;
    p.beam_mode = BeamMode::FP16;
    p.hnsw_seed = true;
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
        HnswBuildParams bp;
        bp.M = M;
        bp.ef_construction = 100;
        bp.seed = 1;
        bp.n_threads = 1;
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
        HnswBuildParams bp;
        bp.M = M;
        bp.ef_construction = 100;
        bp.seed = 1;
        bp.n_threads = 4;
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
        HnswBuildParams bp;
        bp.M = 8;
        bp.ef_construction = 40;
        bp.seed = 7;
        bp.n_threads = 1;
        detail::HnswBuilder a(flat.data(), N, D, false, alive, bp), b(flat.data(), N, D, false, alive, bp);
        a.build();
        b.build();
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
            float n2 = 0.f;
            for (int d = 0; d < D; ++d) n2 += flat[(size_t)i * D + d] * flat[(size_t)i * D + d];
            const float inv = 1.f / std::sqrt(n2);
            for (int d = 0; d < D; ++d) flat[(size_t)i * D + d] *= inv;
        }
        std::vector<char> alive(N, 1);
        for (int i = 0; i < N; i += 7) alive[i] = 0;
        HnswBuildParams bp;
        bp.M = 8;
        bp.ef_construction = 40;
        bp.seed = 3;
        bp.n_threads = 2;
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
            for (uint32_t x : adj[i]) {
                CHECK(alive[x], "link to dead node %u", x);
                ++edges;
            }
        }
        CHECK(alive[up.entry], "entry is dead");
        CHECK(edges > (size_t)N * 4, "graph unexpectedly sparse (%zu edges)", edges);
    }
    // H5: guards.
    {
        ArcFlareIndex no_mt = buildMTWithProp(
            ds, D,
            [] {
                ArcFlareIndex::Property p;
                p.dimension = 32;
                p.k_clusters = 32;
                return p;
            }(),
            /*multi_tier=*/false);
        bool threw = false;
        try {
            buildHnswGraph(no_mt);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, "missing multi-tier not rejected");

        ArcFlareIndex idx = buildMT(ds, D);
        idx.reorderForLocality(ArcFlareIndex::ReorderMode::BFS);
        threw = false;
        try {
            buildHnswGraph(idx);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, "build after reorder not rejected");

        ArcFlareIndex ip = buildMT(ds, D, 0, MetricType::InnerProduct);
        threw = false;
        try {
            buildHnswGraph(ip);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, "InnerProduct not rejected");

        threw = false;
        try {
            HnswBuildParams bad;
            bad.alpha = 0.9f;
            std::vector<char> alive(N, 1);
            std::vector<float> flat = flatFromVecs(ds);
            detail::HnswBuilder b(flat.data(), N, D, false, alive, bad);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, "alpha < 1.0 not rejected");
    }
    // H6: exact integer [0, 255] L2 fast path (U8_S8).
    {
        const int Nu = 2000, Du = 128, Mu = 16;
        auto ds_f = clusteredVecs(Nu, Du, 21, 0.4f);
        auto qs_f = clusteredVecs(60, Du, 22, 0.4f);
        auto to_u8_float = [](std::vector<std::vector<float>>& vecs) {
            for (auto& v : vecs)
                for (float& x : v) x = std::clamp(std::round(x * 30.f + 128.f), 0.f, 255.f);
        };
        to_u8_float(ds_f);
        to_u8_float(qs_f);
        ArcFlareIndex idx = buildMT(ds_f, Du);
        HnswBuildParams bp;
        bp.M = Mu;
        bp.ef_construction = 100;
        bp.seed = 5;
        bp.n_threads = 4;
        buildHnswGraph(idx, bp);
        checkStructure(idx, Nu, Mu, "U8_S8");
        uint64_t ev = 0;
        const double r = recallAtK(idx, ds_f, qs_f, 10, 100, &ev);
        std::printf("U8_S8 4T build: recall@10=%.4f seed_evals=%llu\n", r, (unsigned long long)ev);
        CHECK(r >= 0.97, "U8_S8 recall %.4f < 0.97", r);
        CHECK(ev > 0, "U8_S8 hnsw_seed path not taken");

        // Determinism on 1T U8_S8.
        std::vector<float> flat = flatFromVecs(ds_f);
        std::vector<char> alive(Nu, 1);
        bp.n_threads = 1;
        detail::HnswBuilder a(flat.data(), Nu, Du, false, alive, bp), b(flat.data(), Nu, Du, false, alive, bp);
        a.build();
        b.build();
        CHECK(a.level0() == b.level0(), "U8_S8 1T level0 non-deterministic");
    }
    // H7: alpha > 1.0 and keep_pruned = true.
    {
        ArcFlareIndex idx = buildMT(ds, D);
        HnswBuildParams bp;
        bp.M = M;
        bp.ef_construction = 100;
        bp.seed = 9;
        bp.n_threads = 4;
        bp.alpha = 1.15f;
        bp.keep_pruned = true;
        buildHnswGraph(idx, bp);
        checkStructure(idx, N, M, "alpha1.15+kp");
        uint64_t ev = 0;
        const double r = recallAtK(idx, ds, qs, 10, 100, &ev);
        std::printf("alpha=1.15 keep_pruned=1: recall@10=%.4f\n", r);
        CHECK(r >= 0.97, "alpha/keep_pruned recall %.4f < 0.97", r);
    }
    // H8: native HnswUpper integration (native=true, HNSM round-trip, insert/insertBatch/remove + SQ4U).
    {
        ArcFlareIndex idx = buildMT(ds, D);
        HnswBuildParams bp;
        bp.M = M;
        bp.ef_construction = 100;
        bp.seed = 17;
        bp.n_threads = 4;
        buildHnswGraph(idx, bp);
        CHECK(idx.hasHnswUpper() && idx.hnswUpper().native, "H8: native flag not set");
        CHECK(idx.hnswUpper().np.M == (uint32_t)M && idx.hnswUpper().np.ef_construction == 100 &&
                  idx.hnswUpper().np.seed == 17,
              "H8: NativeParams mismatch");
        CHECK(idx.hnswUpper().n_nodes > 0, "H8: n_nodes == 0");

        char tmpl[] = "/tmp/af_hnsw_h8_XXXXXX";
        const char* dir_c = ::mkdtemp(tmpl);
        CHECK(dir_c != nullptr, "H8: mkdtemp failed");
        if (dir_c) {
            const std::string dir(dir_c);
            idx.save(dir + "/aqindex");
            idx.saveMultiTier(dir);

            ArcFlareIndex r = ArcFlareIndex::load(dir + "/aqindex");
            r.loadMultiTier(dir);
            CHECK(r.hasHnswUpper() && r.hnswUpper().native, "H8: HNSM native flag lost after reload");
            CHECK(r.hnswUpper().np.M == (uint32_t)M && r.hnswUpper().np.ef_construction == 100 &&
                      r.hnswUpper().np.seed == 17,
                  "H8: HNSM params lost after reload");
            CHECK(r.hnswUpper().n_nodes == idx.hnswUpper().n_nodes, "H8: n_nodes mismatch after reload");

            // Dynamic insert(), insertBatch(), and remove(entry).
            auto extra = clusteredVecs(250, D, 777);
            std::vector<std::vector<float>> ds_all = ds;
            for (int i = 0; i < 50; ++i) {
                (void)r.insert(extra[i]);
                ds_all.push_back(extra[i]);
            }
            std::vector<float> batch_flat((size_t)200 * D);
            for (int i = 0; i < 200; ++i) {
                std::copy(extra[50 + i].begin(), extra[50 + i].end(), batch_flat.data() + (size_t)i * D);
                ds_all.push_back(extra[50 + i]);
            }
            r.insertBatch(batch_flat.data(), 200, 4);

            const uint32_t old_entry = r.hnswUpper().entry;
            CHECK(old_entry != HnswUpper::kNone, "H8: missing entry before remove");
            r.remove(old_entry);
            CHECK(r.hasHnswUpper(), "H8: hierarchy cleared after entry removal");
            CHECK(r.hnswUpper().entry != old_entry && r.isNodeAlive(r.hnswUpper().entry) &&
                      r.hnswUpper().isUpper(r.hnswUpper().entry),
                  "H8: entry not repaired properly");

            uint64_t ev = 0;
            const double r_fp16 = recallAtK(r, ds_all, qs, 10, 100, &ev);
            CHECK(ev > 0 && r_fp16 >= 0.90, "H8: post-mutation FP16 recall %.4f < 0.90 (ev=%llu)", r_fp16,
                  (unsigned long long)ev);

            r.buildSQ4U();
            SearchParameters sp;
            sp.k = 10;
            sp.ef = 100;
            sp.n_probe = 1;
            sp.beam_mode = BeamMode::SQ4U;
            sp.sq4u = true;
            sp.hnsw_seed = true;
            sp.pf2hop = true;
            SearchContext ctx;
            size_t hits = 0;
            for (const auto& q : qs) {
                auto res = r.search(q, sp, ctx);
                std::vector<std::pair<float, uint32_t>> exact;
                exact.reserve(ds_all.size());
                for (size_t i = 0; i < ds_all.size(); ++i) {
                    if (!r.isNodeAlive((uint32_t)i)) continue;
                    exact.push_back({l2_sq(q.data(), ds_all[i].data(), D), (uint32_t)i});
                }
                std::partial_sort(exact.begin(), exact.begin() + 10, exact.end());
                for (const auto& x : res)
                    for (int j = 0; j < 10; ++j)
                        if (x.id == exact[j].second) {
                            ++hits;
                            break;
                        }
            }
            const double r_sq4u = (double)hits / (qs.size() * 10);
            std::printf("H8 post-mutation: FP16 R@10=%.4f SQ4U R@10=%.4f\n", r_fp16, r_sq4u);
            CHECK(r_sq4u >= 0.90, "H8: post-mutation SQ4U recall %.4f < 0.90", r_sq4u);
        }
    }

    // ---- H9: Custom M0 (< 2*M) + alpha-RNG (alpha=1.15) --------------------
    {
        const int N = 1500, D = 32, M = 16, M0 = 20;
        auto ds = clusteredVecs(N, D, 991);
        auto qs = clusteredVecs(50, D, 992);
        ArcFlareIndex idx = buildMT(ds, D);
        HnswBuildParams bp;
        bp.M = M;
        bp.M0 = M0;
        bp.ef_construction = 64;
        bp.alpha = 1.15f;
        bp.n_threads = 4;
        bp.seed = 23;
        buildHnswGraph(idx, bp);
        for (int i = 0; i < N; ++i) {
            const size_t deg = idx.graph_->getNeighbors(static_cast<uint32_t>(i)).size();
            CHECK(deg <= static_cast<size_t>(M0), "H9: node %d degree %zu > M0=%d", i, deg, M0);
        }
        uint64_t ev = 0;
        const double r = recallAtK(idx, ds, qs, 10, 64, &ev);
        std::printf("H9 (M=%d M0=%d alpha=1.15): R@10=%.4f evals=%llu\n", M, M0, r, (unsigned long long)ev);
        CHECK(ev > 0 && r >= 0.90, "H9: recall %.4f < 0.90", r);
    }

    // ---- H10: Decoupled M_upper (< M) ---------------------------------------
    {
        const int N = 1500, D = 32, M = 32, M0 = 64, M_upper = 16;
        auto ds = clusteredVecs(N, D, 1011);
        auto qs = clusteredVecs(50, D, 1012);
        ArcFlareIndex idx = buildMT(ds, D);
        HnswBuildParams bp;
        bp.M = M;
        bp.M0 = M0;
        bp.M_upper = M_upper;
        bp.ef_construction = 64;
        bp.n_threads = 4;
        bp.seed = 29;
        buildHnswGraph(idx, bp);
        for (int i = 0; i < N; ++i) {
            const size_t deg = idx.graph_->getNeighbors(static_cast<uint32_t>(i)).size();
            CHECK(deg <= static_cast<size_t>(M0), "H10: node %d L0 degree %zu > M0=%d", i, deg, M0);
        }
        const auto& up = idx.hnsw_upper_;
        CHECK(!up.empty(), "H10: upper hierarchy is empty");
        for (size_t i = 0; i < static_cast<size_t>(N); ++i) {
            for (int l = 1; l <= up.maxlevel; ++l) {
                const uint32_t* p = nullptr;
                uint16_t n = 0;
                if (!up.nbrs(static_cast<uint32_t>(i), l, p, n)) break;
                CHECK(n <= static_cast<uint16_t>(M_upper), "H10: node %zu level %d degree %u > M_upper=%d", i, l,
                      (unsigned)n, M_upper);
            }
        }
        uint64_t ev = 0;
        const double r = recallAtK(idx, ds, qs, 10, 64, &ev);
        std::printf("H10 (M=%d M0=%d M_upper=%d): R@10=%.4f evals=%llu\n", M, M0, M_upper, r, (unsigned long long)ev);
        CHECK(ev > 0 && r >= 0.90, "H10: recall %.4f < 0.90", r);
    }

    // ---- H11: buildMultiTierLight() + SQ4U/PDSQ8 + ef=200 + save/load ------
    {
        const int N = 1500, D = 64, M = 24;
        auto ds = clusteredVecs(N, D, 1101);
        auto qs = clusteredVecs(50, D, 1102);

        // L2: buildMultiTierLight -> buildHnswGraph -> reorder -> buildSQ4U -> 1T/Batch/ef=200 -> save/load
        ArcFlareIndex idx = buildMTWithProp(
            ds, D,
            [] {
                ArcFlareIndex::Property p;
                p.dimension = 64;
                p.max_edges = 0;
                p.k_clusters = 32;
                p.metric = MetricType::L2;
                return p;
            }(),
            /*multi_tier=*/false);
        idx.buildMultiTierLight();
        CHECK(idx.hasMultiTier() && !idx.hasRoutingPQ(), "H11: light init flags mismatch");
        HnswBuildParams bp;
        bp.M = M;
        bp.M0 = 48;
        bp.ef_construction = 100;
        bp.n_threads = 4;
        bp.seed = 31;
        buildHnswGraph(idx, bp);
        idx.reorderForLocality(ArcFlareIndex::ReorderMode::BFS);
        idx.buildSQ4U();

        auto recall_sq4u = [&](const ArcFlareIndex& index, int ef, bool batch) -> double {
            SearchParameters sp;
            sp.k = 10;
            sp.ef = ef;
            sp.n_probe = 1;
            sp.rerank_n = 32;
            sp.beam_mode = BeamMode::SQ4U;
            sp.sq4u = true;
            sp.hnsw_seed = true;
            sp.pf2hop = true;
            std::vector<std::vector<SearchResult>> got;
            if (batch) {
                got = index.searchBatch(qs, sp, 4);
            } else {
                SearchContext ctx;
                got.reserve(qs.size());
                for (const auto& q : qs) got.push_back(index.search(q, sp, ctx));
            }
            size_t hits = 0;
            for (size_t qi = 0; qi < qs.size(); ++qi) {
                std::vector<std::pair<float, uint32_t>> exact;
                exact.reserve(N);
                for (int i = 0; i < N; ++i) exact.push_back({l2_sq(qs[qi].data(), ds[i].data(), D), (uint32_t)i});
                std::partial_sort(exact.begin(), exact.begin() + 10, exact.end());
                for (const auto& x : got[qi])
                    for (int j = 0; j < 10; ++j)
                        if (x.id == exact[j].second) {
                            ++hits;
                            break;
                        }
            }
            return (double)hits / (qs.size() * 10);
        };

        const double r120 = recall_sq4u(idx, 120, false);
        const double r200 = recall_sq4u(idx, 200, false);
        const double rb200 = recall_sq4u(idx, 200, true);
        std::printf("H11 L2 Light+SQ4U: R@10(ef=120)=%.4f R@10(ef=200)=%.4f Batch(ef=200)=%.4f\n", r120, r200, rb200);
        CHECK(r120 >= 0.94, "H11: SQ4U R@10(ef=120) %.4f < 0.94", r120);
        CHECK(r200 >= r120 - 0.001, "H11: ef=200 recall %.4f dropped below ef=120 %.4f", r200, r120);
        CHECK(rb200 >= r120 - 0.001, "H11: Batch ef=200 recall %.4f dropped below ef=120 %.4f", rb200, r120);

        // Fallback search (hnsw_seed=false) without kmeans/rpq must not crash.
        {
            SearchParameters sp_fb;
            sp_fb.k = 10;
            sp_fb.ef = 32;
            sp_fb.hnsw_seed = false;
            sp_fb.beam_mode = BeamMode::FP16;
            SearchContext ctx;
            auto res_fb = idx.search(qs[0], sp_fb, ctx);
            CHECK(res_fb.size() == 10, "H11: fallback search size %zu != 10", res_fb.size());
        }

        // Save/load roundtrip with meta_version=5 (no mt_kmeans.bin).
        char tmpl[] = "/tmp/af_hnsw_h11_XXXXXX";
        const char* dir_c = ::mkdtemp(tmpl);
        CHECK(dir_c != nullptr, "H11: mkdtemp failed");
        if (dir_c) {
            const std::string dir(dir_c);
            idx.save(dir + "/aqindex");
            idx.saveMultiTier(dir);
            ArcFlareIndex loaded = ArcFlareIndex::load(dir + "/aqindex");
            loaded.loadMultiTier(dir);
            CHECK(loaded.hasMultiTier() && !loaded.hasRoutingPQ(), "H11: loaded flags mismatch");
            const double rl200 = recall_sq4u(loaded, 200, false);
            CHECK(std::abs(rl200 - r200) < 1e-9, "H11: loaded recall %.4f != %.4f", rl200, r200);
        }

        // Angular: buildMultiTierLight -> buildHnswGraph -> reorder -> perdim_sq8 search.
        ArcFlareIndex idx_ang = buildMTWithProp(
            ds, D,
            [] {
                ArcFlareIndex::Property p;
                p.dimension = 64;
                p.max_edges = 0;
                p.k_clusters = 32;
                p.metric = MetricType::Angular;
                return p;
            }(),
            /*multi_tier=*/false);
        idx_ang.buildMultiTierLight();
        buildHnswGraph(idx_ang, bp);
        idx_ang.reorderForLocality(ArcFlareIndex::ReorderMode::BFS);
        SearchParameters sp_pd;
        sp_pd.k = 10;
        sp_pd.ef = 64;
        sp_pd.hnsw_seed = true;
        sp_pd.perdim_sq8 = true;
        sp_pd.beam_mode = BeamMode::FP16;
        sp_pd.rerank_n = 12;
        SearchContext ctx_pd;
        auto r_pd1 = idx_ang.search(qs[0], sp_pd, ctx_pd);
        auto r_pdb = idx_ang.searchBatch(qs, sp_pd, 4);
        CHECK(r_pd1.size() == 10 && r_pdb.size() == qs.size(), "H11: Angular perdim_sq8 search failed");
    }

    // H12: distance-sorted level-0 CSR (both FP16 and zero-copy raw_s8_).
    {
        constexpr int N12 = 600, D12 = 64, M12 = 16;
        auto ds12 = clusteredVecs(N12, D12, 1212);
        ArcFlareIndex idx_f = buildMTWithProp(
            ds12, D12,
            [] {
                ArcFlareIndex::Property p;
                p.dimension = D12;
                p.max_edges = 0;
                p.k_clusters = 16;
                p.metric = MetricType::L2;
                return p;
            }(),
            /*multi_tier=*/false);
        idx_f.buildMultiTierLight();
        HnswBuildParams bp;
        bp.M = M12;
        bp.ef_construction = 80;
        bp.n_threads = 2;
        bp.seed = 42;
        buildHnswGraph(idx_f, bp);
        for (uint32_t i = 0; i < N12; ++i) {
            const auto nb = idx_f.graph_->getNeighbors(i);
            float prev = -1.0f;
            for (size_t j = 0; j < nb.size(); ++j) {
                const float d = idx_f.rawDistNodes(i, nb[j]);
                CHECK(d + 1e-3f >= prev, "H12 fp16: node %u nbr[%zu]=%u dist %.5f < prev %.5f", i, j, nb[j], d, prev);
                prev = d;
            }
        }

        // Zero-copy raw_s8_ path
        std::mt19937 rng(4242);
        std::uniform_int_distribution<int> ud(0, 255);
        std::vector<uint8_t> u8(static_cast<size_t>(N12) * D12);
        for (auto& v : u8) v = static_cast<uint8_t>(ud(rng));
        ArcFlareIndex::Property pu;
        pu.dimension = D12;
        pu.max_edges = 0;
        pu.k_clusters = 16;
        pu.metric = MetricType::L2;
        SignQuantizer bq;
        bq.init(D12);
        auto g = std::make_unique<SoAGraph>((D12 + 63) / 64);
        ArcFlareIndex idx_u(pu, std::move(bq), std::move(g), {}, {});
        idx_u.releaseSignMag();
        idx_u.setRawU8(u8.data(), N12, D12, 2);
        CHECK(idx_u.hasRawU8Only() && idx_u.rawFlat() == nullptr, "H12 u8: expected raw_s8_-only store");
        idx_u.buildMultiTierLight();
        buildHnswGraph(idx_u, bp);
        CHECK(idx_u.hasRawU8Only() && idx_u.rawFlat() == nullptr, "H12 u8: raw_flat_ materialized unexpectedly");
        for (uint32_t i = 0; i < N12; ++i) {
            const auto nb = idx_u.graph_->getNeighbors(i);
            int64_t prev = -1;
            for (size_t j = 0; j < nb.size(); ++j) {
                int64_t d = 0;
                for (int c = 0; c < D12; ++c) {
                    const int64_t df = static_cast<int64_t>(u8[static_cast<size_t>(i) * D12 + c]) -
                                       u8[static_cast<size_t>(nb[j]) * D12 + c];
                    d += df * df;
                }
                CHECK(d >= prev, "H12 u8: node %u nbr[%zu]=%u dist %lld < prev %lld", i, j, nb[j], (long long)d,
                      (long long)prev);
                prev = d;
            }
        }
    }

    // H13: parallel HnswBuilder publishes bottom-up with serial warmup so zero alive nodes become orphaned.
    {
        constexpr int N13 = 500, D13 = 64;
        std::mt19937 rng13(999);
        std::normal_distribution<float> nd13(0.0f, 1.0f);
        std::vector<float> data13(static_cast<size_t>(N13) * D13);
        for (auto& v : data13) v = nd13(rng13);
        std::vector<char> alive13(static_cast<size_t>(N13), 1);
        HnswBuildParams p13;
        p13.M = 48;
        p13.M0 = 96;
        p13.ef_construction = 256;
        p13.n_threads = 2;
        for (int trial = 0; trial < 10; ++trial) {
            detail::HnswBuilder b(data13.data(), static_cast<size_t>(N13), D13, false, alive13, p13);
            b.build();
            const auto adj = b.level0();
            std::vector<int> in_deg(static_cast<size_t>(N13), 0);
            for (int v = 0; v < N13; ++v) {
                for (uint32_t nb : adj[static_cast<size_t>(v)]) {
                    if (nb < static_cast<uint32_t>(N13)) ++in_deg[nb];
                }
            }
            for (int u = 0; u < N13; ++u) {
                CHECK(in_deg[static_cast<size_t>(u)] >= 1, "H13 trial %d: node %d orphaned (in_deg=0, out_deg=%zu)",
                      trial, u, adj[static_cast<size_t>(u)].size());
            }
        }
    }

    if (g_fail) {
        std::printf("test_hnsw_build FAILED (%d)\n", g_fail);
        return 1;
    }
    std::printf("test_hnsw_build OK\n");
    return 0;
}
