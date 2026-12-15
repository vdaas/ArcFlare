#include "arcflare/HnswBuild.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/Index.hpp"

#include "test_common.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <unordered_set>
#include <vector>

using namespace ArcFlare;

static void test_index_rabitq_symphony_pdx_and_migration() {
    const int N = 600, D = 128;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<float>> data(N, std::vector<float>(D));
    for (auto& r : data)
        for (float& x : r) x = nd(rng);

    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.metric = MetricType::L2;
    prop.max_edges = 24;
    prop.k_clusters = 16;
    prop.n_entry_points = 4;
    prop.n_search_threads = 2;

    ArcFlareIndex idx = qcbtest::buildMTWithProp(data, D, prop, true, 1);
    HnswBuildParams hp;
    hp.M = 16;
    hp.ef_construction = 64;
    hp.n_threads = 2;
    buildHnswGraph(idx, hp);

    for (int bits : {1, 2}) {
        idx.buildRaBitQ(bits);
        idx.enableSymphonyDynamic(true);
        idx.enablePdxRerank(true);
        idx.enableErrorBoundPruning(true);
        assert(idx.hasRaBitQ());

        SearchParameters sp;
        sp.k = 10; sp.ef = 64; sp.rerank_n = 64;
        SearchContext ctx;
        int hits = 0;
        for (int qi = 0; qi < 20; ++qi) {
            auto res = idx.searchRaBitQ(data[static_cast<size_t>(qi * 17)], sp, ctx);
            assert(res.size() == 10);
            if (res[0].id == static_cast<uint32_t>(qi * 17)) ++hits;
        }
        printf("[test_phase3] bits=%d self-hits=%d/20\n", bits, hits);
        assert(hits >= 18);

        // Shadow re-quantization migration on page 0 under centroid drift
        std::vector<float> shifted_centroid(idx.dEff(), 0.5f);
        idx.migrateQuantizerPage(0, shifted_centroid);
        assert(idx.quantizerPageGen(0) >= 1u);
        auto res_after = idx.searchRaBitQ(data[0], sp, ctx);
        assert(res_after.size() == 10 && res_after[0].id == 0u);
    }
    printf("[test_phase3] ArcFlareIndex RaBitQ 1/2-bit + Symphony + PDX + QuantizerRing ok\n");
}

int main() {
    test_index_rabitq_symphony_pdx_and_migration();
    return 0;
}
