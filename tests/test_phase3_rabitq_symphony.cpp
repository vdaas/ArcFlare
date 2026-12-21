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
        idx.enableErrorBoundPruning(true);
        assert(idx.hasRaBitQ());

        SearchParameters sp;
        sp.k = 10;
        sp.ef = 64;
        sp.rerank_n = 64;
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

static void test_index_inline_1b_ex4b_batch_and_ip() {
    const int N = 800, D = 384;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<float>> data(N, std::vector<float>(D));
    for (auto& r : data) {
        double nsq = 0.0;
        for (float& x : r) {
            x = nd(rng);
            nsq += static_cast<double>(x) * x;
        }
        const float inv = 1.0f / static_cast<float>(std::sqrt(nsq));
        for (float& x : r) x *= inv;
    }

    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.metric = MetricType::Angular;
    prop.max_edges = 32;
    prop.k_clusters = 16;
    prop.n_entry_points = 4;
    prop.n_search_threads = 2;

    ArcFlareIndex idx = qcbtest::buildMTWithProp(data, D, prop, true, 1);
    HnswBuildParams hp;
    hp.M = 24;
    hp.ef_construction = 80;
    hp.n_threads = 2;
    buildHnswGraph(idx, hp);

    for (int bits : {1, 4}) {
        idx.buildRaBitQ(bits);
        idx.enableSymphonyDynamic(false);
        idx.enableErrorBoundPruning(true);
        idx.enableRaBitQColoc(bits == 1);
        idx.setRaBitQErrorScale(2.1f);

        SearchParameters sp;
        sp.k = 10;
        sp.ef = 64;
        sp.rerank_n = 64;
        sp.hnsw_seed = true;
        sp.term_eps = 0.25f;
        sp.beam_mode = BeamMode::RaBitQ;
        SearchContext ctx;
        int hits = 0;
        for (int qi = 0; qi < 20; ++qi) {
            auto res = idx.search(data[static_cast<size_t>(qi * 19)], sp, ctx);
            assert(res.size() == 10);
            if (res[0].id == static_cast<uint32_t>(qi * 19)) ++hits;
        }
        assert(hits >= 19);

        // Batch dispatch check via BeamMode::RaBitQ
        const int nq = 20;
        std::vector<float> flat_q(static_cast<size_t>(nq) * D);
        for (int qi = 0; qi < nq; ++qi) {
            std::copy(data[static_cast<size_t>(qi * 19)].begin(), data[static_cast<size_t>(qi * 19)].end(),
                      flat_q.data() + static_cast<size_t>(qi) * D);
        }
        std::vector<uint32_t> out_ids(static_cast<size_t>(nq) * sp.k);
        std::vector<float> out_dists(static_cast<size_t>(nq) * sp.k);
        idx.searchBatchFlat(flat_q.data(), nq, D, sp, 2, out_ids.data(), out_dists.data());
        int batch_hits = 0;
        for (int qi = 0; qi < nq; ++qi) {
            if (out_ids[static_cast<size_t>(qi) * sp.k] == static_cast<uint32_t>(qi * 19)) ++batch_hits;
        }
        assert(batch_hits >= 19);
        printf("[test_phase3] Inline/ExRaBitQ bits=%d hnsw+term_eps+ebp hits=%d/20 batch=%d/20\n", bits, hits,
               batch_hits);
    }

    // InnerProduct + enableErrorBoundPruning(true) regression check (no L2^2 vs -ip false pruning)
    ArcFlareIndex::Property ip_prop = prop;
    ip_prop.metric = MetricType::InnerProduct;
    ip_prop.dimension = 128;
    std::vector<std::vector<float>> ip_data(400, std::vector<float>(128));
    for (auto& r : ip_data) {
        for (float& x : r) x = nd(rng) + 1.5f;
    }
    ArcFlareIndex ip_idx = qcbtest::buildMTWithProp(ip_data, 128, ip_prop, true, 1);
    ip_idx.buildRaBitQ(1);
    ip_idx.enableErrorBoundPruning(true);
    SearchParameters ip_sp;
    ip_sp.k = 10;
    ip_sp.ef = 64;
    ip_sp.rerank_n = 64;
    SearchContext ip_ctx;
    int ip_ok = 0;
    for (int qi = 0; qi < 10; ++qi) {
        auto res = ip_idx.searchRaBitQ(ip_data[static_cast<size_t>(qi * 23)], ip_sp, ip_ctx);
        if (res.size() == 10 && res[0].distance < 0.0f) ++ip_ok;
    }
    assert(ip_ok == 10);
    printf("[test_phase3] InnerProduct + error_bound_pruning ok (%d/10)\n", ip_ok);
}

int main() {
    test_index_rabitq_symphony_pdx_and_migration();
    test_index_inline_1b_ex4b_batch_and_ip();
    return 0;
}
