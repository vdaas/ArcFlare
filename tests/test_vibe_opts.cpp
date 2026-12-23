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
        std::vector<float> q(data.begin() + static_cast<size_t>(i) * D, data.begin() + static_cast<size_t>(i + 1) * D);
        auto res = idx.search(q, sp, ctx);
        assert(static_cast<int>(res.size()) == K);
        if (res[0].id == static_cast<uint32_t>(i)) ++hits;
    }
    assert(hits >= 48);
}

void testDecoupledEfAndZeroRerank() {
    constexpr int N = 400;
    constexpr int D = 128;
    constexpr int K = 100;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> data(static_cast<size_t>(N) * D);
    for (auto& v : data) v = nd(rng);

    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.alpha = 1.2f;
    prop.max_edges = 0;
    prop.k_clusters = 8;
    prop.n_entry_points = 4;
    prop.metric = ArcFlare::MetricType::L2;

    ArcFlare::SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(777);
    std::vector<const float*> ptrs(N);
    for (int i = 0; i < N; ++i) ptrs[i] = data.data() + static_cast<size_t>(i) * D;
    bq.calibrateTau(ptrs, N, ArcFlare::MetricType::L2);

    auto graph = std::make_unique<ArcFlare::SoAGraph>((D + 63) / 64);
    ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    idx.insertBatch(data.data(), N, 2);
    idx.buildMultiTierLight();
    ArcFlare::HnswBuildParams hp;
    hp.M = 24;
    hp.ef_construction = 96;
    hp.n_threads = 2;
    hp.alpha = 1.0f;
    ArcFlare::buildHnswGraph(idx, hp);
    idx.buildSQ4U();
    assert(idx.hasSQ4U());

    ArcFlare::SearchParameters sp;
    sp.k = K;
    sp.ef = 32;
    sp.rerank_n = -1;
    sp.beam_mode = ArcFlare::BeamMode::SQ4U;
    sp.sq4u = true;
    sp.hnsw_seed = true;
    sp.pf2hop = true;

    ArcFlare::SearchContext ctx;
    std::vector<float> q0(data.begin(), data.begin() + D);
    auto res = idx.search(q0, sp, ctx);
    assert(static_cast<int>(res.size()) == K);
    assert(ctx.stats.visits <= 32);
    for (int i = 0; i < K; ++i) {
        assert(res[i].id < N);
        if (i > 0) assert(res[i - 1].distance <= res[i].distance);
        for (int j = i + 1; j < K; ++j) assert(res[i].id != res[j].id);
    }

    // Batch flat path with rerank_n = -1 and ef = 32 < k = 100.
    constexpr int NQ = 8;
    std::vector<uint32_t> b_ids(NQ * K, UINT32_MAX);
    std::vector<float> b_dists(NQ * K, 0.0f);
    idx.searchBatchFlat(data.data(), NQ, D, sp, 2, b_ids.data(), b_dists.data());
    for (int q = 0; q < NQ; ++q) {
        assert(b_ids[static_cast<size_t>(q) * K] == static_cast<uint32_t>(q));
        for (int i = 0; i < K; ++i) {
            assert(b_ids[static_cast<size_t>(q) * K + i] < N);
            if (i > 0) {
                assert(b_dists[static_cast<size_t>(q) * K + i - 1] <= b_dists[static_cast<size_t>(q) * K + i]);
            }
        }
    }

    // Large-k RerankEarlyStop path (k=100, rerank_n=200).
    ArcFlare::SearchParameters sp_rr = sp;
    sp_rr.ef = 200;
    sp_rr.rerank_n = 200;
    std::vector<uint32_t> rr_ids(K, UINT32_MAX);
    std::vector<float> rr_dists(K, 0.0f);
    idx.searchFlat(data.data(), D, sp_rr, ctx, rr_ids.data(), rr_dists.data());
    assert(rr_ids[0] == 0);
}

void testLargeDimPdsq8AndSq4u(int D) {
    constexpr int N = 300;
    constexpr int K = 10;
    std::mt19937 rng(1000 + D);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> data(static_cast<size_t>(N) * D);
    for (int i = 0; i < N; ++i) {
        float nsq = 0.0f;
        for (int j = 0; j < D; ++j) {
            const float v = nd(rng);
            data[static_cast<size_t>(i) * D + j] = v;
            nsq += v * v;
        }
        const float inv = 1.0f / std::sqrt(nsq);
        for (int j = 0; j < D; ++j) data[static_cast<size_t>(i) * D + j] *= inv;
    }

    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.alpha = 1.2f;
    prop.max_edges = 0;
    prop.k_clusters = 8;
    prop.n_entry_points = 4;
    prop.metric = ArcFlare::MetricType::Angular;

    ArcFlare::SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(1000 + D);
    std::vector<const float*> ptrs(N);
    for (int i = 0; i < N; ++i) ptrs[i] = data.data() + static_cast<size_t>(i) * D;
    bq.calibrateTau(ptrs, N, ArcFlare::MetricType::Angular);

    auto graph = std::make_unique<ArcFlare::SoAGraph>((D + 63) / 64);
    ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    idx.insertBatch(data.data(), N, 2);
    idx.buildMultiTierLight();
    ArcFlare::HnswBuildParams hp;
    hp.M = 24;
    hp.ef_construction = 96;
    hp.n_threads = 2;
    hp.alpha = 1.0f;
    ArcFlare::buildHnswGraph(idx, hp);
    idx.buildSQ4U();
    assert(idx.hasSQ4U());

    // 1) perdim_sq8 at D=512 / D=640 (normal + rerank_n=-1 + ef<k).
    ArcFlare::SearchParameters sp_pd;
    sp_pd.k = K;
    sp_pd.ef = 64;
    sp_pd.beam_mode = ArcFlare::BeamMode::FP16;
    sp_pd.perdim_sq8 = true;
    sp_pd.hnsw_seed = true;
    sp_pd.rerank_n = 32;
    ArcFlare::SearchContext ctx;
    int pd_hits = 0;
    for (int i = 0; i < 20; ++i) {
        std::vector<float> q(data.begin() + static_cast<size_t>(i) * D, data.begin() + static_cast<size_t>(i + 1) * D);
        auto res = idx.search(q, sp_pd, ctx);
        assert(static_cast<int>(res.size()) == K);
        if (res[0].id == static_cast<uint32_t>(i)) ++pd_hits;
    }
    assert(pd_hits >= 19);

    constexpr int NQ = 16;
    std::vector<uint32_t> out_ids(NQ * K, UINT32_MAX);
    std::vector<float> out_dists(NQ * K, 0.0f);
    idx.searchBatchFlat(data.data(), NQ, D, sp_pd, 2, out_ids.data(), out_dists.data());
    for (int q = 0; q < NQ; ++q) assert(out_ids[static_cast<size_t>(q) * K] == static_cast<uint32_t>(q));

    sp_pd.rerank_n = -1;
    idx.searchBatchFlat(data.data(), NQ, D, sp_pd, 2, out_ids.data(), out_dists.data());
    for (int q = 0; q < NQ; ++q) assert(out_ids[static_cast<size_t>(q) * K] == static_cast<uint32_t>(q));

    // 2) Full-dim SQ4U at D=512 (stride=256) / D=640 (stride=512) (normal + rerank_n=-1).
    ArcFlare::SearchParameters sp_sq;
    sp_sq.k = K;
    sp_sq.ef = 64;
    sp_sq.beam_mode = ArcFlare::BeamMode::SQ4U;
    sp_sq.sq4u = true;
    sp_sq.hnsw_seed = true;
    sp_sq.pf2hop = true;
    sp_sq.rerank_n = 32;
    int sq_hits = 0;
    for (int i = 0; i < 20; ++i) {
        std::vector<float> q(data.begin() + static_cast<size_t>(i) * D, data.begin() + static_cast<size_t>(i + 1) * D);
        auto res = idx.search(q, sp_sq, ctx);
        assert(static_cast<int>(res.size()) == K);
        assert(ctx.stats.sq4u_beam_evals > 0);
        if (res[0].id == static_cast<uint32_t>(i)) ++sq_hits;
    }
    assert(sq_hits >= 19);

    sp_sq.rerank_n = -1;
    idx.searchBatchFlat(data.data(), NQ, D, sp_sq, 2, out_ids.data(), out_dists.data());
    for (int q = 0; q < NQ; ++q) assert(out_ids[static_cast<size_t>(q) * K] == static_cast<uint32_t>(q));

    std::printf("testLargeDimPdsq8AndSq4u D=%d: OK (pd_hits=%d/20, sq_hits=%d/20)\n", D, pd_hits, sq_hits);
}

void testSearchBatchExactFlatMetric(ArcFlare::MetricType metric, int N, int NQ, bool with_deletes, bool with_idmap) {
    constexpr int D = 64;
    constexpr int K = 10;
    std::mt19937 rng(31415 + static_cast<int>(metric) * 17 + N + NQ + (with_deletes ? 1 : 0) + (with_idmap ? 2 : 0));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> data(static_cast<size_t>(N) * D);
    const bool is_ang = (metric == ArcFlare::MetricType::Angular);
    for (int i = 0; i < N; ++i) {
        float nsq = 0.0f;
        for (int d = 0; d < D; ++d) {
            const float v = nd(rng);
            data[static_cast<size_t>(i) * D + d] = v;
            nsq += v * v;
        }
        if (is_ang && nsq > 0.0f) {
            const float inv = 1.0f / std::sqrt(nsq);
            for (int d = 0; d < D; ++d) data[static_cast<size_t>(i) * D + d] *= inv;
        }
    }

    std::vector<float> queries(static_cast<size_t>(NQ) * D);
    for (int q = 0; q < NQ; ++q) {
        for (int d = 0; d < D; ++d) queries[static_cast<size_t>(q) * D + d] = nd(rng) * (is_ang ? 2.5f : 1.0f);
    }

    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.alpha = 1.2f;
    prop.max_edges = 0;
    prop.k_clusters = 8;
    prop.n_entry_points = 4;
    prop.metric = metric;

    ArcFlare::SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(42);
    auto graph = std::make_unique<ArcFlare::SoAGraph>((D + 63) / 64);
    ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    idx.insertBatch(data.data(), N, 2);

    if (with_idmap) {
        idx.reorderForLocality();
        assert(!idx.idToExternal().empty());
    }

    std::vector<bool> dead(static_cast<size_t>(N), false);
    if (with_deletes) {
        const auto& i2e = idx.idToExternal();
        for (int i = 0; i < N; i += 7) {
            const uint32_t ext_id = (!i2e.empty() && static_cast<size_t>(i) < i2e.size()) ? i2e[static_cast<size_t>(i)]
                                                                                          : static_cast<uint32_t>(i);
            dead[ext_id] = true;
            idx.remove(static_cast<uint32_t>(i));
        }
    }
    assert(!idx.hasMultiTier());

    ArcFlare::SearchParameters sp;
    sp.k = K;
    std::vector<uint32_t> got_ids(static_cast<size_t>(NQ) * K, UINT32_MAX);
    std::vector<float> got_dists(static_cast<size_t>(NQ) * K, 0.0f);
    idx.searchBatchFlat(queries.data(), NQ, D, sp, 4, got_ids.data(), got_dists.data());

    // Exact brute-force reference via single-query !has_multi_tier_ exact scan (uses evalExactStoreDist).
    ArcFlare::SearchContext ctx;
    for (int q = 0; q < NQ; ++q) {
        std::vector<float> qv(queries.begin() + static_cast<size_t>(q) * D,
                              queries.begin() + static_cast<size_t>(q + 1) * D);
        if (is_ang) {
            float nsq = 0.0f;
            for (float v : qv) nsq += v * v;
            const float inv = (nsq > 0.0f) ? (1.0f / std::sqrt(nsq)) : 0.0f;
            for (float& v : qv) v *= inv;
        }
        auto ref = idx.search(qv, sp, ctx);
        const int got_n = static_cast<int>(ref.size());
        assert(got_n == std::min(K, N - (with_deletes ? ((N + 6) / 7) : 0)));
        for (int j = 0; j < got_n; ++j) {
            const uint32_t gid = got_ids[static_cast<size_t>(q) * K + j];
            const float gd = got_dists[static_cast<size_t>(q) * K + j];
            assert(gid < static_cast<uint32_t>(N));
            assert(!dead[gid]);
            if (j > 0) assert(got_dists[static_cast<size_t>(q) * K + j - 1] <= gd);
            // Allow tie permutation with equal distance.
            const float ref_d = ref[static_cast<size_t>(j)].distance;
            const float diff = std::fabs(gd - ref_d);
            assert(diff <= 1e-4f * (1.0f + std::fabs(ref_d)));
            bool found = false;
            for (int r = 0; r < got_n; ++r) {
                if (ref[static_cast<size_t>(r)].id == gid) {
                    found = true;
                    break;
                }
            }
            assert(found);
        }
        for (int j = got_n; j < K; ++j) {
            assert(got_ids[static_cast<size_t>(q) * K + j] == UINT32_MAX);
        }
    }
    std::printf("testSearchBatchExactFlat metric=%d N=%d NQ=%d del=%d idmap=%d: OK (recall=1.0000)\n",
                static_cast<int>(metric), N, NQ, with_deletes ? 1 : 0, with_idmap ? 1 : 0);
}

} // namespace

int main() {
    testZeroCopyHnswAndLockFree1T(ArcFlare::MetricType::L2, false, 1);
    testZeroCopyHnswAndLockFree1T(ArcFlare::MetricType::L2, true, 1);
    testZeroCopyHnswAndLockFree1T(ArcFlare::MetricType::Angular, false, 1);
    testZeroCopyHnswAndLockFree1T(ArcFlare::MetricType::Angular, false, 4);
    testDecoupledEfAndZeroRerank();
    testLargeDimPdsq8AndSq4u(512);
    testLargeDimPdsq8AndSq4u(640);
    testSearchBatchExactFlatMetric(ArcFlare::MetricType::L2, 300, 72, false, false);
    testSearchBatchExactFlatMetric(ArcFlare::MetricType::Angular, 300, 72, false, false);
    testSearchBatchExactFlatMetric(ArcFlare::MetricType::InnerProduct, 300, 72, false, false);
    testSearchBatchExactFlatMetric(ArcFlare::MetricType::L2, 4200, 12, true, true);
    testSearchBatchExactFlatMetric(ArcFlare::MetricType::Angular, 300, 16, true, true);
    std::printf("test_vibe_opts: ALL PASSED\n");
    return 0;
}
