// T-m13-dup: Verify top-k search results contain no duplicate node IDs across beam modes,
// term_eps early termination, and scan_tier paths.
#include "arcflare/Index.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <unordered_set>
#include <vector>

using namespace ArcFlare;

static int g_fail = 0;
#define CHECK(c, msg)                                                                                                  \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, msg);                                                   \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

int main() {
    const int N = 600;
    const int D = 64;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> data((size_t)N * D);
    for (auto& x : data) x = nd(rng);

    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 24;
    prop.k_clusters = 16;
    prop.metric = MetricType::L2;

    SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(77);
    std::vector<const float*> ptrs(N);
    for (int i = 0; i < N; ++i) ptrs[i] = data.data() + (size_t)i * D;
    bq.calibrateTau(ptrs, N, prop.metric);

    auto graph = std::make_unique<SoAGraph>(D / 64);
    ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    idx.insertBatch(data.data(), N, 4);
    idx.buildMultiTier();
    idx.buildSQ4U();

    const std::vector<BeamMode> modes = {
        BeamMode::Auto,
        BeamMode::FP16,
        BeamMode::SQ4U,
    };

    SearchContext ctx;
    for (int qi = 0; qi < 10; ++qi) {
        std::vector<float> q(D);
        for (auto& x : q) x = nd(rng);
        for (BeamMode bm : modes) {
            for (float teps : {-1.0f, 0.0f, 0.05f}) {
                for (int k : {1, 10, 50}) {
                    SearchParameters p;
                    p.k = k;
                    p.ef = 64;
                    p.n_cluster_probe = 8;
                    p.beam_mode = bm;
                    p.term_eps = teps;
                    auto res = idx.search(q, p, ctx);
                    CHECK((int)res.size() == k, "expected k results");
                    std::unordered_set<uint32_t> seen;
                    for (size_t i = 0; i < res.size(); ++i) {
                        CHECK(seen.insert(res[i].id).second, "duplicate ID in search results");
                        if (i > 0) CHECK(res[i - 1].distance <= res[i].distance + 1e-6f, "results not sorted");
                    }
                }
            }
        }
        // scan_tier path
        SearchParameters sp;
        sp.k = 20;
        sp.n_cluster_probe = 8;
        sp.scan_reorder = 80;
        auto sres = idx.search(q, sp, ctx);
        CHECK((int)sres.size() == 20, "scan_tier expected k results");
        std::unordered_set<uint32_t> seen_st;
        for (const auto& r : sres) CHECK(seen_st.insert(r.id).second, "duplicate ID in scan_tier results");
    }

    if (g_fail == 0) {
        std::printf("ALL TOPK DEDUP TESTS PASSED\n");
        return 0;
    }
    std::printf("TOPK DEDUP TESTS FAILED: %d\n", g_fail);
    return 1;
}
