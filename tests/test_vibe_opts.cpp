// tests/test_vibe_opts.cpp
#include "arcflare/HnswBuild.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/SoAGraph.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

namespace {

void testZeroCopyHnswAndLockFree1T(ArcFlare::MetricType metric, bool uint8_data, int n_threads) {
    constexpr int N = 1200;
    constexpr int D = 64;
    constexpr int K = 10;
    std::mt19937 rng(42 + static_cast<int>(metric) + n_threads + (uint8_data ? 100 : 0));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> data(static_cast<size_t>(N) * D);
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) {
            if (uint8_data) {
                data[static_cast<size_t>(i) * D + d] = static_cast<float>((rng() % 200));
            } else {
                data[static_cast<size_t>(i) * D + d] = nd(rng);
            }
        }
    }

    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.alpha = 1.2f;
    prop.max_edges = 0;
    prop.k_clusters = 16;
    prop.n_entry_points = 4;
    prop.n_cluster_seeds = 16;
    prop.metric = metric;

    ArcFlare::SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(42);
    std::vector<const float*> ptrs(N);
    for (int i = 0; i < N; ++i) ptrs[i] = data.data() + static_cast<size_t>(i) * D;
    bq.calibrateTau(ptrs, N, metric);

    auto graph = std::make_unique<ArcFlare::SoAGraph>((D + 63) / 64);
    ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    idx.insertBatch(data.data(), N, n_threads);
    idx.buildMultiTierLight();

    ArcFlare::HnswBuildParams hp;
    hp.M = 24;
    hp.ef_construction = 128;
    hp.n_threads = n_threads;
    hp.alpha = 1.0f;
    ArcFlare::buildHnswGraph(idx, hp);
    assert(idx.hasHnswUpper());

    // Verify OOD PCA + OOD edge injection preserves HnswUpper and search works
    std::vector<float> learn(static_cast<size_t>(200) * D);
    std::vector<int32_t> learn_nbrs(static_cast<size_t>(200) * 16);
    for (int i = 0; i < 200; ++i) {
        for (int d = 0; d < D; ++d) {
            learn[static_cast<size_t>(i) * D + d] = uint8_data ? static_cast<float>(rng() % 200) : nd(rng);
        }
        for (int j = 0; j < 16; ++j) {
            learn_nbrs[static_cast<size_t>(i) * 16 + j] = static_cast<int32_t>((i * 7 + j * 13) % N);
        }
    }
    idx.injectOodEdges(learn_nbrs.data(), 200, 16, 16, 12, 64);
    assert(idx.hasHnswUpper());
    idx.reorderForLocality();
    idx.buildSQ4U(32, learn.data(), 200);
    assert(idx.hasSQ4U());

    ArcFlare::SearchParameters sp;
    sp.k = K;
    sp.ef = 128;
    sp.rerank_factor = 128;
    sp.beam_mode = ArcFlare::BeamMode::SQ4U;
    sp.sq4u = true;
    sp.hnsw_seed = true;
    sp.pf2hop = true;
    sp.n_probe = 1;

    ArcFlare::SearchContext ctx;
    // Self-query recall check: query[i] must retrieve id i in top-1
    int hits = 0;
    for (int i = 0; i < 50; ++i) {
        std::vector<float> q(data.begin() + static_cast<size_t>(i) * D,
                             data.begin() + static_cast<size_t>(i + 1) * D);
        auto res = idx.search(q, sp, ctx);
        assert(static_cast<int>(res.size()) == K);
        if (res[0].id == static_cast<uint32_t>(i)) ++hits;
    }
    assert(hits >= 48);
}

}  // namespace

int main() {
    testZeroCopyHnswAndLockFree1T(ArcFlare::MetricType::L2, false, 1);
    testZeroCopyHnswAndLockFree1T(ArcFlare::MetricType::L2, true, 1);
    testZeroCopyHnswAndLockFree1T(ArcFlare::MetricType::Angular, false, 1);
    testZeroCopyHnswAndLockFree1T(ArcFlare::MetricType::Angular, false, 4);
    std::printf("test_vibe_opts: ALL PASSED\n");
    return 0;
}
