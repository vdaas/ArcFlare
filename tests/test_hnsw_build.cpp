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
#include "arcflare/HnswBuild.hpp"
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

    // H14: duplicate reverse-edge prevention when sz < Mcur.
    {
        constexpr int N14 = 64, D14 = 32;
        auto ds14 = clusteredVecs(N14, D14, 1414);
        std::vector<float> flat14 = flatFromVecs(ds14);
        std::vector<char> alive14(N14, 1);
        HnswBuildParams p14;
        p14.M = 8;
        p14.M0 = 16;
        p14.ef_construction = 32;
        p14.n_threads = 1;
        detail::HnswBuilder b14(flat14.data(), N14, D14, false, alive14, p14);
        b14.levels_.assign(N14, 0);
        b14.l0_.assign(static_cast<size_t>(N14) * b14.stride0_, 0u);
        b14.l0_dist_.assign(static_cast<size_t>(N14) * b14.stride0_dist_, 0.0f);
        b14.pruned_len_.assign(N14, uint16_t{0});
        b14.up_.assign(N14, {});
        b14.prepareCompactVectors();
        b14.single_thread_ = true;
        detail::HnswBuilder::Scratch sc(N14, 16, 32, D14, 0);
        const auto q1 = b14.makeQuery(1, sc.q_f32, sc.q_u8, sc.q_pd_i8);
        const float d01 = b14.dist1(q1, 0);
        // Insert the same reverse edge repeatedly while sz < M0.
        for (int rep = 0; rep < 5; ++rep) b14.addReverseEdge(0, 0, 1, d01, q1, sc);
        const auto adj14 = b14.level0();
        CHECK(adj14[0].size() == 1 && adj14[0][0] == 1, "H14: duplicate reverse edge inserted (sz=%zu)",
              adj14[0].size());
    }

    // H15: negative angular distance clamping under alpha > 1.0.
    {
        constexpr int N15 = 32, D15 = 64;
        std::vector<float> flat15(static_cast<size_t>(N15) * D15, 0.0f);
        for (int i = 0; i < N15; ++i) {
            // Deliberately slightly > 1.0 norm so 1 - ip < 0 without clamping.
            flat15[static_cast<size_t>(i) * D15] = 1.005f;
        }
        std::vector<char> alive15(N15, 1);
        HnswBuildParams p15;
        p15.M = 8;
        p15.M0 = 16;
        p15.ef_construction = 32;
        p15.alpha = 1.5f;
        p15.n_threads = 1;
        detail::HnswBuilder b15(flat15.data(), N15, D15, true, alive15, p15);
        b15.prepareCompactVectors();
        detail::HnswBuilder::Scratch sc(N15, 16, 32, D15, 0);
        const auto q0 = b15.makeQuery(0, sc.q_f32, sc.q_u8, sc.q_pd_i8);
        CHECK(b15.dist1(q0, 1) >= 0.0f, "H15: dist1 returned negative angular distance");
        uint32_t ids4[4] = {1, 2, 3, 4};
        float d4[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
        b15.dist4(q0, ids4, d4);
        for (int j = 0; j < 4; ++j) CHECK(d4[j] >= 0.0f, "H15: dist4[%d]=%f < 0", j, d4[j]);
        uint32_t ids8[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        float d8[8] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
        b15.dist8(q0, ids8, d8);
        for (int j = 0; j < 8; ++j) CHECK(d8[j] >= 0.0f, "H15: dist8[%d]=%f < 0", j, d8[j]);

        // Ensure selectNeighbors completes cleanly with all non-negative distances under alpha > 1.0.
        sc.top.clear();
        for (uint32_t i = 1; i <= 20; ++i) detail::HnswBuilder::pushMax(sc.top, {b15.dist1(q0, i), i});
        const size_t div = b15.selectNeighbors(sc.top, 8, sc);
        CHECK(sc.top.size() == 8 && div <= 8, "H15: unexpected selectNeighbors size=%zu div=%zu", sc.top.size(), div);
        for (const auto& c : sc.top) CHECK(c.first >= 0.0f, "H15: negative distance in selected set");
    }

    // H16: exact parity of incrementalPruneLevel0 vs full selectNeighbors + keep_pruned diverse_cnt fast-reject.
    {
        constexpr int N16 = 256, D16 = 64, M16 = 16;
        auto ds16 = clusteredVecs(N16, D16, 1616);
        std::vector<float> flat16 = flatFromVecs(ds16);
        std::vector<char> alive16(N16, 1);
        std::mt19937 rng16(16160);
        for (bool kp : {false, true}) {
            for (float alpha : {1.0f, 1.2f}) {
                for (bool ang : {false, true}) {
                    std::vector<float> data16 = flat16;
                    if (ang) {
                        for (int i = 0; i < N16; ++i) {
                            float n2 = 0.0f;
                            for (int d = 0; d < D16; ++d)
                                n2 +=
                                    data16[static_cast<size_t>(i) * D16 + d] * data16[static_cast<size_t>(i) * D16 + d];
                            const float inv = 1.0f / std::sqrt(std::max(n2, 1e-12f));
                            for (int d = 0; d < D16; ++d) data16[static_cast<size_t>(i) * D16 + d] *= inv;
                        }
                    }
                    HnswBuildParams p16;
                    p16.M = M16;
                    p16.M0 = M16;
                    p16.ef_construction = 64;
                    p16.alpha = alpha;
                    p16.keep_pruned = kp;
                    p16.n_threads = 1;
                    detail::HnswBuilder b16(data16.data(), N16, D16, ang, alive16, p16);
                    b16.prepareCompactVectors();
                    detail::HnswBuilder::Scratch sc(N16, M16, 64, D16, 0);

                    for (int trial = 0; trial < 20; ++trial) {
                        const uint32_t nb = static_cast<uint32_t>(trial);
                        const auto qnb = b16.makeQuery(nb, sc.q_f32, sc.q_u8, sc.q_pd_i8);
                        // Build a fully RNG-diverse base list of size M16 (skipping trials that backfilled).
                        sc.top.clear();
                        std::vector<uint32_t> pool;
                        for (uint32_t v = 0; v < N16; ++v)
                            if (v != nb) pool.push_back(v);
                        std::shuffle(pool.begin(), pool.end(), rng16);
                        for (int t = 0; t < 80; ++t)
                            detail::HnswBuilder::pushMax(sc.top, {b16.dist1(qnb, pool[t]), pool[t]});
                        const size_t base_div = b16.selectNeighbors(sc.top, M16, sc);
                        if (base_div != static_cast<size_t>(M16)) continue;

                        uint32_t base_ids[M16];
                        float base_dists[M16];
                        for (size_t k = M16; k-- > 0;) {
                            const auto c = detail::HnswBuilder::popMax(sc.top);
                            base_ids[k] = c.second;
                            base_dists[k] = c.first;
                        }
                        // Test inserting several remaining candidates.
                        for (int ci = 80; ci < 95; ++ci) {
                            const uint32_t ins = pool[ci];
                            const float d_ins = b16.dist1(qnb, ins);
                            const auto qins = b16.makeQuery(ins, sc.nb_q_f32, sc.nb_q_u8, sc.nb_q_pd_i8);

                            uint32_t inc_ids[512];
                            float inc_dists[512];
                            size_t inc_len = 0, inc_div = 0;
                            const bool changed = b16.incrementalPruneLevel0(qins, ins, d_ins, base_ids, base_dists, M16,
                                                                            M16, inc_ids, inc_dists, inc_len, inc_div);

                            // Reference: full selectNeighbors.
                            sc.over.clear();
                            detail::HnswBuilder::pushMax(sc.over, {d_ins, ins});
                            for (size_t k = 0; k < M16; ++k)
                                detail::HnswBuilder::pushMax(sc.over, {base_dists[k], base_ids[k]});
                            const size_t ref_div = b16.selectNeighbors(sc.over, M16, sc);
                            const size_t ref_len = sc.over.size();
                            uint32_t ref_ids[M16];
                            float ref_dists[M16];
                            for (size_t k = ref_len; k-- > 0;) {
                                const auto c = detail::HnswBuilder::popMax(sc.over);
                                ref_ids[k] = c.second;
                                ref_dists[k] = c.first;
                            }
                            if (!changed) {
                                CHECK(ref_len == M16 && ref_div == M16, "H16: unchanged mismatch len=%zu div=%zu",
                                      ref_len, ref_div);
                                for (size_t k = 0; k < M16; ++k) {
                                    CHECK(ref_ids[k] == base_ids[k], "H16: unchanged id mismatch at %zu", k);
                                }
                            } else {
                                CHECK(inc_len == ref_len && inc_div == ref_div,
                                      "H16: kp=%d a=%.1f ang=%d len %zu!=%zu div %zu!=%zu", kp ? 1 : 0, alpha,
                                      ang ? 1 : 0, inc_len, ref_len, inc_div, ref_div);
                                for (size_t k = 0; k < std::min(inc_len, ref_len); ++k) {
                                    CHECK(inc_ids[k] == ref_ids[k] && inc_dists[k] == ref_dists[k],
                                          "H16: kp=%d a=%.1f ang=%d mismatch at %zu (%u!=%u)", kp ? 1 : 0, alpha,
                                          ang ? 1 : 0, k, inc_ids[k], ref_ids[k]);
                                }
                            }
                        }
                    }
                }
            }
        }
        // Also verify full 4T build with keep_pruned=true preserves degree invariants and recall.
        ArcFlareIndex idx_kp = buildMT(ds, D);
        HnswBuildParams bp_kp;
        bp_kp.M = M;
        bp_kp.ef_construction = 100;
        bp_kp.alpha = 1.15f;
        bp_kp.keep_pruned = true;
        bp_kp.n_threads = 4;
        bp_kp.seed = 1616;
        buildHnswGraph(idx_kp, bp_kp);
        checkStructure(idx_kp, N, M, "H16_kp");
        const double r_kp = recallAtK(idx_kp, ds, qs, 10, 100, nullptr);
        CHECK(r_kp >= 0.97, "H16: keep_pruned=true recall %.4f < 0.97", r_kp);
    }

    // H17: quantized_build=true (PerDim-SQ8) parity & recall for L2, Cosine, and D >= 768 (+256B prefetch path).
    {
        auto run_qbuild_case = [&](int Nc, int Dc, MetricType metric, const char* tag, double min_recall) {
            auto ds_c = clusteredVecs(Nc, Dc, 1700 + Dc + (metric == MetricType::L2 ? 0 : 100));
            auto qs_c = clusteredVecs(40, Dc, 2700 + Dc + (metric == MetricType::L2 ? 0 : 100));
            if (metric != MetricType::L2) {
                for (auto& v : ds_c) {
                    float n2 = 0.0f;
                    for (float x : v) n2 += x * x;
                    const float inv = 1.0f / std::sqrt(std::max(n2, 1e-12f));
                    for (float& x : v) x *= inv;
                }
                for (auto& v : qs_c) {
                    float n2 = 0.0f;
                    for (float x : v) n2 += x * x;
                    const float inv = 1.0f / std::sqrt(std::max(n2, 1e-12f));
                    for (float& x : v) x *= inv;
                }
            }
            ArcFlareIndex idx_fp = buildMT(ds_c, Dc, 0, metric);
            ArcFlareIndex idx_qb = buildMT(ds_c, Dc, 0, metric);
            HnswBuildParams bp;
            bp.M = 16;
            bp.ef_construction = 80;
            bp.n_threads = 4;
            bp.seed = 1717;
            buildHnswGraph(idx_fp, bp);
            bp.quantized_build = true;
            buildHnswGraph(idx_qb, bp);
            checkStructure(idx_qb, Nc, 16, tag);

            // Check exact FP16 distance-sorted level-0 CSR invariant.
            for (uint32_t i = 0; i < static_cast<uint32_t>(Nc); ++i) {
                const auto nb = idx_qb.graph_->getNeighbors(i);
                float prev = -1.0f;
                for (size_t j = 0; j < nb.size(); ++j) {
                    const float d = idx_qb.rawDistNodes(i, nb[j]);
                    CHECK(d + 1e-2f >= prev, "%s: node %u nbr[%zu]=%u dist %.5f < prev %.5f", tag, i, j, nb[j], d,
                          prev);
                    prev = d;
                }
            }

            auto eval_recall = [&](ArcFlareIndex& idx) -> double {
                SearchParameters sp;
                sp.k = 10;
                sp.ef = 80;
                sp.beam_mode = BeamMode::FP16;
                sp.hnsw_seed = true;
                SearchContext ctx;
                size_t hits = 0;
                for (const auto& q : qs_c) {
                    std::vector<std::pair<float, uint32_t>> exact;
                    exact.reserve(Nc);
                    for (int i = 0; i < Nc; ++i) {
                        float d = 0.0f;
                        if (metric == MetricType::L2) {
                            d = l2_sq(q.data(), ds_c[i].data(), Dc);
                        } else {
                            float ip = 0.0f;
                            for (int dd = 0; dd < Dc; ++dd) ip += q[dd] * ds_c[i][dd];
                            d = 1.0f - ip;
                        }
                        exact.emplace_back(d, static_cast<uint32_t>(i));
                    }
                    std::partial_sort(exact.begin(), exact.begin() + 10, exact.end());
                    const auto res = idx.search(q, sp, ctx);
                    for (const auto& r : res)
                        for (int j = 0; j < 10; ++j)
                            if (r.id == exact[j].second) {
                                ++hits;
                                break;
                            }
                }
                return static_cast<double>(hits) / static_cast<double>(qs_c.size() * 10);
            };
            const double r_fp = eval_recall(idx_fp);
            const double r_qb = eval_recall(idx_qb);
            std::printf("H17 %s: FP16 R@10=%.4f qbuild R@10=%.4f\n", tag, r_fp, r_qb);
            CHECK(r_qb >= min_recall && r_qb >= r_fp - 0.05, "%s: qbuild recall %.4f vs fp16 %.4f", tag, r_qb, r_fp);
        };
        run_qbuild_case(800, 64, MetricType::L2, "H17_L2_64", 0.94);
        run_qbuild_case(800, 64, MetricType::Cosine, "H17_Cos_64", 0.94);
        run_qbuild_case(500, 768, MetricType::L2, "H17_L2_768", 0.90);
        run_qbuild_case(500, 768, MetricType::Angular, "H17_Ang_768", 0.90);

        // Verify temporary PerDim-SQ8 build buffers are cleanly released after build().
        std::vector<float> flat_free = flatFromVecs(ds);
        std::vector<char> alive_free(N, 1);
        HnswBuildParams bp_free;
        bp_free.M = 8;
        bp_free.ef_construction = 40;
        bp_free.n_threads = 2;
        bp_free.quantized_build = true;
        detail::HnswBuilder b_free(flat_free.data(), N, D, false, alive_free, bp_free);
        b_free.build();
        CHECK(!b_free.use_pdsq8_ && b_free.x_pdsq8_.empty() && b_free.x_f32_nsq_.empty() && b_free.pdsq8_lo_.empty() &&
                  b_free.pdsq8_step_.empty() && b_free.pdsq8_inv_step_.empty(),
              "H17: temporary pdsq8 buffers were not freed after build()");
    }

    // H18: shuffle_order determinism + refine_passes=1 graph invariants, recall, and guards.
    {
        std::vector<float> flat = flatFromVecs(ds);
        std::vector<char> alive(N, 1);
        HnswBuildParams bp_sh;
        bp_sh.M = 8;
        bp_sh.ef_construction = 40;
        bp_sh.seed = 42;
        bp_sh.n_threads = 1;
        bp_sh.shuffle_order = true;
        detail::HnswBuilder a(flat.data(), N, D, false, alive, bp_sh), b(flat.data(), N, D, false, alive, bp_sh);
        a.build();
        b.build();
        CHECK(a.level0() == b.level0(), "H18: shuffle_order 1T level0 non-deterministic");
        CHECK(a.upper().pool == b.upper().pool && a.upper().entry == b.upper().entry,
              "H18: shuffle_order 1T upper non-deterministic");

        HnswBuildParams bp_nosh = bp_sh;
        bp_nosh.shuffle_order = false;
        detail::HnswBuilder c(flat.data(), N, D, false, alive, bp_nosh);
        c.build();
        CHECK(a.level0() != c.level0() || a.upper().entry != c.upper().entry,
              "H18: shuffle_order=true had no effect on build order");

        // refine_passes=1 (parallel, with refine_alpha=1.15f and custom refine_efc)
        ArcFlareIndex idx_ref = buildMT(ds, D);
        HnswBuildParams bp_ref;
        bp_ref.M = M;
        bp_ref.ef_construction = 80;
        bp_ref.n_threads = 4;
        bp_ref.seed = 1818;
        bp_ref.shuffle_order = true;
        bp_ref.refine_passes = 1;
        bp_ref.refine_alpha = 1.15f;
        bp_ref.refine_efc = 100;
        buildHnswGraph(idx_ref, bp_ref);
        checkStructure(idx_ref, N, M, "H18_refine1");
        const double r_ref = recallAtK(idx_ref, ds, qs, 10, 100, nullptr);
        std::printf("H18 shuffle+refine1: recall@10=%.4f\n", r_ref);
        CHECK(r_ref >= 0.97, "H18: refine_passes=1 recall %.4f < 0.97", r_ref);

        // Guards on invalid refine_passes / refine_alpha.
        bool threw = false;
        try {
            HnswBuildParams bad;
            bad.refine_passes = -1;
            detail::HnswBuilder bx(flat.data(), N, D, false, alive, bad);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, "H18: refine_passes < 0 not rejected");
        threw = false;
        try {
            HnswBuildParams bad;
            bad.refine_alpha = 0.9f;
            detail::HnswBuilder bx(flat.data(), N, D, false, alive, bad);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw, "H18: refine_alpha < 1.0 not rejected");
    }

    // H19: OOD edge & bridge injection with alpha_ood^2 pruning.
    {
        constexpr int N19 = 600, D19 = 32, NL19 = 80, K19 = 10;
        auto ds19 = clusteredVecs(N19, D19, 1919);
        auto ln19 = clusteredVecs(NL19, D19, 1920);
        std::vector<float> learn_flat = flatFromVecs(ln19);
        std::vector<int32_t> learn_nbrs(static_cast<size_t>(NL19) * K19);
        for (int i = 0; i < NL19; ++i) {
            const auto truth = bruteKNN(ln19[i], ds19, K19);
            for (int r = 0; r < K19; ++r) learn_nbrs[static_cast<size_t>(i) * K19 + r] = static_cast<int32_t>(truth[r]);
        }
        ArcFlareIndex idx19 = buildMTWithProp(
            ds19, D19,
            [] {
                ArcFlareIndex::Property p;
                p.dimension = D19;
                p.k_clusters = 16;
                p.max_edges = 32;
                p.alpha = 1.2f;
                p.metric = MetricType::L2;
                return p;
            }(),
            /*multi_tier=*/true);
        HnswBuildParams bp19;
        bp19.M = 8;
        bp19.M0 = 16;
        bp19.ef_construction = 40;
        bp19.n_threads = 2;
        buildHnswGraph(idx19, bp19);
        idx19.injectOodEdges(learn_nbrs.data(), NL19, K19, K19, 4, 24);
        idx19.injectOodBridgeEdges(learn_flat.data(), learn_nbrs.data(), NL19, K19, 40, 4, 32);
        for (uint32_t i = 0; i < N19; ++i) {
            const auto nb = idx19.graph_->getNeighbors(i);
            CHECK(nb.size() <= 32, "H19: node %u degree %zu > 32", i, nb.size());
            std::set<uint32_t> seen;
            for (uint32_t x : nb) {
                CHECK(x < N19 && x != i, "H19: bad OOD link %u -> %u", i, x);
                CHECK(seen.insert(x).second, "H19: duplicate OOD link %u -> %u", i, x);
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
