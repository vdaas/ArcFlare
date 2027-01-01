// tests/test_vibe_opts.cpp
#include "arcflare/ArcFlare.hpp"
#include "arcflare/HnswBuild.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/PCAProjector.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/SoAGraph.hpp"
#include "arcflare/Sq42u.hpp"
#include "../src/IndexSearchInternal.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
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

    // Large-k full rerank path (k=100, rerank_n=200).
    ArcFlare::SearchParameters sp_rr = sp;
    sp_rr.ef = 200;
    sp_rr.rerank_n = 200;
    std::vector<uint32_t> rr_ids(K, UINT32_MAX);
    std::vector<float> rr_dists(K, 0.0f);
    idx.searchFlat(data.data(), D, sp_rr, ctx, rr_ids.data(), rr_dists.data());
    assert(rr_ids[0] == 0);

    // Ensure large-k FP16 rerank does not early-stop prematurely on noisy SQ4U candidate order.
    {
        constexpr int NF = 400;
        constexpr int DF = 256;
        constexpr int KF = 100;
        std::mt19937 rf(777);
        std::normal_distribution<float> ndf(0.0f, 1.0f);
        std::vector<float> xf(static_cast<size_t>(NF) * DF);
        for (int i = 0; i < NF; ++i) {
            float nsq = 0.0f;
            for (int j = 0; j < DF; ++j) {
                const float v = ndf(rf);
                xf[static_cast<size_t>(i) * DF + j] = v;
                nsq += v * v;
            }
            const float inv = 1.0f / std::sqrt(nsq);
            for (int j = 0; j < DF; ++j) xf[static_cast<size_t>(i) * DF + j] *= inv;
        }
        ArcFlare::ArcFlareIndex::Property pf;
        pf.dimension = DF;
        pf.alpha = 1.0f;
        pf.max_edges = 0;
        pf.k_clusters = 8;
        pf.n_entry_points = 4;
        pf.metric = ArcFlare::MetricType::Angular;
        ArcFlare::SignQuantizer bqf;
        bqf.init(DF);
        bqf.setRandomRotation(777);
        std::vector<const float*> ptrsf(NF);
        for (int i = 0; i < NF; ++i) ptrsf[i] = xf.data() + static_cast<size_t>(i) * DF;
        bqf.calibrateTau(ptrsf, NF, ArcFlare::MetricType::Angular);
        auto gf = std::make_unique<ArcFlare::SoAGraph>((DF + 63) / 64);
        ArcFlare::ArcFlareIndex idxf(pf, std::move(bqf), std::move(gf), {}, {});
        idxf.insertBatch(xf.data(), NF, 2);
        idxf.buildMultiTierLight();
        ArcFlare::HnswBuildParams hpf;
        hpf.M = 24;
        hpf.M0 = 48;
        hpf.ef_construction = 200;
        hpf.n_threads = 2;
        ArcFlare::buildHnswGraph(idxf, hpf);
        idxf.buildSQ4U(64, nullptr, 0); // noisy 64D projection forces non-monotonic FP16 distances

        ArcFlare::SearchParameters spf;
        spf.k = KF;
        spf.ef = 350;
        spf.rerank_n = 350;
        spf.sq4u = true;
        spf.beam_mode = ArcFlare::BeamMode::SQ4U;
        spf.hnsw_seed = true;
        spf.rerank_factor = 1;
        ArcFlare::SearchContext ctxf;
        std::vector<uint32_t> out_ids(KF, UINT32_MAX);
        std::vector<float> out_dists(KF, 0.0f);
        idxf.searchFlat(xf.data(), DF, spf, ctxf, out_ids.data(), out_dists.data());
        std::vector<std::pair<float, uint32_t>> exact(NF);
        for (int i = 0; i < NF; ++i) {
            float dot = 0.0f;
            for (int j = 0; j < DF; ++j) dot += xf[j] * xf[static_cast<size_t>(i) * DF + j];
            exact[i] = {1.0f - dot, static_cast<uint32_t>(i)};
        }
        std::sort(exact.begin(), exact.end());
        std::vector<uint32_t> gt_set(KF);
        for (int i = 0; i < KF; ++i) gt_set[i] = exact[i].second;
        int hits = 0;
        for (int i = 0; i < KF; ++i) {
            if (std::find(gt_set.begin(), gt_set.end(), out_ids[i]) != gt_set.end()) ++hits;
        }
        assert(hits >= 95);
    }

    // Decoupled pool_cap path (k=100, ef=32, rerank_n=128): retain >100 candidates without extra expansions.
    ArcFlare::SearchParameters sp_cap = sp;
    sp_cap.ef = 32;
    sp_cap.rerank_n = 128;
    auto res_cap = idx.search(q0, sp_cap, ctx);
    assert(static_cast<int>(res_cap.size()) == K);
    assert(ctx.stats.visits <= 32);
    assert(ctx.stats.pool > static_cast<uint64_t>(K));
    assert(res_cap[0].id == 0);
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

void testOodRouterAndHighDRaBitQ() {
    // 1. OOD build with query-space medoid router + multi-hub RoarGraph edges (PerDimSQ8 IntBeamPool).
    {
        constexpr int N = 1500;
        constexpr int N_LEARN = 1200;
        constexpr int D = 64;
        constexpr int K_NBRS = 32;
        std::mt19937 rng(991);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> base(static_cast<size_t>(N) * D), learn(static_cast<size_t>(N_LEARN) * D);
        for (float& x : base) x = nd(rng);
        for (float& x : learn) x = nd(rng);
        auto norm_rows = [&](std::vector<float>& v, int rows) {
            for (int r = 0; r < rows; ++r) {
                float s = 0.0f;
                for (int d = 0; d < D; ++d) s += v[static_cast<size_t>(r) * D + d] * v[static_cast<size_t>(r) * D + d];
                const float inv = 1.0f / std::sqrt(std::max(s, 1e-12f));
                for (int d = 0; d < D; ++d) v[static_cast<size_t>(r) * D + d] *= inv;
            }
        };
        norm_rows(base, N);
        norm_rows(learn, N_LEARN);
        std::vector<int32_t> learn_nbrs(static_cast<size_t>(N_LEARN) * K_NBRS);
        for (int j = 0; j < N_LEARN; ++j) {
            std::vector<std::pair<float, int32_t>> ds(N);
            const float* q = learn.data() + static_cast<size_t>(j) * D;
            for (int i = 0; i < N; ++i) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += q[d] * base[static_cast<size_t>(i) * D + d];
                ds[i] = {-dot, i};
            }
            std::partial_sort(ds.begin(), ds.begin() + K_NBRS, ds.end());
            for (int r = 0; r < K_NBRS; ++r) learn_nbrs[static_cast<size_t>(j) * K_NBRS + r] = ds[r].second;
        }
        ArcFlare::Config cfg;
        cfg.dimension = D;
        cfg.metric = ArcFlare::Metric::Cosine;
        cfg.m = 24;
        cfg.ef_construction = 100;
        cfg.quantization = ArcFlare::Quantization::PerDimSQ8;
        ArcFlare::Index idx(cfg);
        idx.buildOod(base.data(), N, learn.data(), N_LEARN, learn_nbrs.data(), K_NBRS);
        ArcFlare::SearchConfig sc;
        sc.k = 10;
        sc.ef = 96;
        sc.advanced.term_eps = 0.05f;
        int hits = 0;
        for (int j = 0; j < 20; ++j) {
            auto res = idx.search(learn.data() + static_cast<size_t>(j) * D, sc);
            assert(static_cast<int>(res.size()) == 10);
            for (const auto& r : res) {
                for (int g = 0; g < 10; ++g) {
                    if (static_cast<int32_t>(r.id) == learn_nbrs[static_cast<size_t>(j) * K_NBRS + g]) {
                        ++hits;
                        break;
                    }
                }
            }
        }
        const float rec = static_cast<float>(hits) / 200.0f;
        assert(rec >= 0.85f);
        std::printf("testOodRouterPerDimSQ8IntPool: OK (recall@10=%.3f)\n", rec);
    }

    // 2. High-D RaBitQFS (D=2048) with direct pool rerank.
    {
        constexpr int N = 400;
        constexpr int D = 2048;
        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> base(static_cast<size_t>(N) * D);
        for (float& x : base) x = nd(rng);
        for (int r = 0; r < N; ++r) {
            float s = 0.0f;
            for (int d = 0; d < D; ++d)
                s += base[static_cast<size_t>(r) * D + d] * base[static_cast<size_t>(r) * D + d];
            const float inv = 1.0f / std::sqrt(std::max(s, 1e-12f));
            for (int d = 0; d < D; ++d) base[static_cast<size_t>(r) * D + d] *= inv;
        }
        ArcFlare::Config cfg;
        cfg.dimension = D;
        cfg.metric = ArcFlare::Metric::Cosine;
        cfg.m = 16;
        cfg.ef_construction = 64;
        cfg.quantization = ArcFlare::Quantization::RaBitQFS;
        ArcFlare::Index idx(cfg);
        idx.build(base.data(), N);
        ArcFlare::SearchConfig sc;
        sc.k = 10;
        sc.ef = 64;
        sc.advanced.rerank_n = 64;
        auto res = idx.search(base.data(), sc);
        assert(static_cast<int>(res.size()) == 10);
        assert(res[0].id == 0u);
        std::printf("testHighDRaBitQFSDirectPool(D=2048): OK (top1=%u d=%.4f)\n", res[0].id, res[0].distance);
    }
}

void testSq2uSq42uAndV6Io() {
    constexpr int N = 600;
    constexpr int D = 384;
    constexpr int K = 10;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> data(static_cast<size_t>(N) * D);
    for (auto& v : data) v = nd(rng);

    // 1. PCAProjector::eigenvalues() accessor check.
    {
        ArcFlare::PCAProjector pca(D, 16, 42ULL);
        pca.fit(data.data(), 500);
        const auto& ev = pca.eigenvalues();
        assert(ev.size() == 16);
        assert(ev[0] >= ev[15] && ev[0] > 0.f);
    }

    auto make_base_idx = [&]() {
        ArcFlare::ArcFlareIndex::Property prop;
        prop.dimension = D;
        prop.alpha = 1.0f;
        prop.max_edges = 0;
        prop.k_clusters = 8;
        prop.n_entry_points = 4;
        prop.metric = ArcFlare::MetricType::L2;
        ArcFlare::SignQuantizer bq;
        bq.init(D);
        bq.setRandomRotation(2026);
        std::vector<const float*> ptrs(N);
        for (int i = 0; i < N; ++i) ptrs[i] = data.data() + static_cast<size_t>(i) * D;
        bq.calibrateTau(ptrs, N, ArcFlare::MetricType::L2);
        auto graph = std::make_unique<ArcFlare::SoAGraph>((D + 63) / 64);
        ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
        idx.insertBatch(data.data(), N, 2);
        idx.buildMultiTierLight();
        ArcFlare::HnswBuildParams hp;
        hp.M = 24;
        hp.M0 = 48;
        hp.ef_construction = 128;
        hp.n_threads = 2;
        ArcFlare::buildHnswGraph(idx, hp);
        return idx;
    };

    const std::string tmp_dir = (std::filesystem::temp_directory_path() / "af_test_sq42u_v6").string();
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    // 2. SQ2U 256D (64B coloc), SQ42U 192D (64B coloc), SQ42U 384D (128B) + v6 save/load round-trip.
    struct Case {
        ArcFlare::sq42u::Sq4uLayout layout;
        int pca_dim;
        const char* name;
    };
    const Case cases[] = {
        {ArcFlare::sq42u::Sq4uLayout::Compact2b, 256, "SQ2U_256D_64B"},
        {ArcFlare::sq42u::Sq4uLayout::Mixed42b, 192, "SQ42U_192D_64B"},
        {ArcFlare::sq42u::Sq4uLayout::Mixed42b, 384, "SQ42U_384D_128B"},
    };
    for (const auto& c : cases) {
        auto idx = make_base_idx();
        {
            ArcFlare::sq42u::ScopedBuildLayout guard(c.layout);
            idx.buildSQ4U(c.pca_dim, data.data(), N);
        }
        assert(idx.hasSQ4U());
        const std::string cdir = tmp_dir + "/" + c.name;
        std::filesystem::create_directories(cdir);
        idx.save(cdir + "/index.bin");
        idx.saveMultiTier(cdir);

        ArcFlare::ArcFlareIndex loaded = ArcFlare::ArcFlareIndex::load(cdir + "/index.bin");
        loaded.loadMultiTier(cdir);
        assert(loaded.hasSQ4U());

        ArcFlare::SearchParameters sp;
        sp.k = K;
        sp.ef = 128;
        sp.rerank_n = 128;
        sp.sq4u = true;
        sp.beam_mode = ArcFlare::BeamMode::SQ4U;
        sp.hnsw_seed = true;
        sp.pf2hop = true;
        ArcFlare::SearchContext ctx;
        int hits1 = 0;
        for (int i = 0; i < 40; ++i) {
            std::vector<uint32_t> ids(K, UINT32_MAX);
            std::vector<float> dists(K, 0.f);
            loaded.searchFlat(data.data() + static_cast<size_t>(i) * D, D, sp, ctx, ids.data(), dists.data());
            if (ids[0] == static_cast<uint32_t>(i)) ++hits1;
        }
        assert(hits1 >= 38);

        // Batch path sanity check (G=4 interleaved, full tile + tail).
        constexpr int NQ = 37;
        std::vector<uint32_t> bids(NQ * K, UINT32_MAX);
        std::vector<float> bdists(NQ * K, 0.f);
        loaded.searchBatchFlat(data.data(), NQ, D, sp, 2, bids.data(), bdists.data());
        int bhits = 0;
        for (int i = 0; i < NQ; ++i) {
            if (bids[static_cast<size_t>(i) * K] == static_cast<uint32_t>(i)) ++bhits;
        }
        assert(bhits >= 35);

        // Batch vs 1T exact top-1 parity across all NQ queries.
        int b_top1_match = 0;
        for (int i = 0; i < NQ; ++i) {
            std::vector<uint32_t> sids(K, UINT32_MAX);
            std::vector<float> sdists(K, 0.f);
            loaded.searchFlat(data.data() + static_cast<size_t>(i) * D, D, sp, ctx, sids.data(), sdists.data());
            if (bids[static_cast<size_t>(i) * K] == sids[0]) ++b_top1_match;
        }
        assert(b_top1_match >= NQ - 1);

        // Small batch fallback (nq < 4 -> single-query path).
        {
            constexpr int NQ_SMALL = 3;
            std::vector<uint32_t> s3ids(NQ_SMALL * K, UINT32_MAX);
            std::vector<float> s3dists(NQ_SMALL * K, 0.f);
            loaded.searchBatchFlat(data.data(), NQ_SMALL, D, sp, 2, s3ids.data(), s3dists.data());
            for (int i = 0; i < NQ_SMALL; ++i) {
                assert(s3ids[static_cast<size_t>(i) * K] == static_cast<uint32_t>(i));
            }
        }

        // term_eps stopping path (1T and G=4 batch).
        {
            ArcFlare::SearchParameters sp_t = sp;
            sp_t.term_eps = 0.2f;
            std::vector<uint32_t> tids(NQ * K, UINT32_MAX);
            std::vector<float> tdists(NQ * K, 0.f);
            loaded.searchBatchFlat(data.data(), NQ, D, sp_t, 2, tids.data(), tdists.data());
            int thits_b = 0, thits_1 = 0;
            for (int i = 0; i < NQ; ++i) {
                if (tids[static_cast<size_t>(i) * K] == static_cast<uint32_t>(i)) ++thits_b;
                std::vector<uint32_t> sids(K, UINT32_MAX);
                std::vector<float> sdists(K, 0.f);
                loaded.searchFlat(data.data() + static_cast<size_t>(i) * D, D, sp_t, ctx, sids.data(), sdists.data());
                if (sids[0] == static_cast<uint32_t>(i)) ++thits_1;
            }
            assert(thits_1 >= 34 && thits_b >= 34);
        }

        // Medoid router seeding path (1T and G=4 batch).
        {
            loaded.buildMedoidRouter(8);
            assert(loaded.hasMedoidRouter());
            std::vector<uint32_t> mids(NQ * K, UINT32_MAX);
            std::vector<float> mdists(NQ * K, 0.f);
            loaded.searchBatchFlat(data.data(), NQ, D, sp, 2, mids.data(), mdists.data());
            int mhits_b = 0, mhits_1 = 0;
            for (int i = 0; i < NQ; ++i) {
                if (mids[static_cast<size_t>(i) * K] == static_cast<uint32_t>(i)) ++mhits_b;
                std::vector<uint32_t> sids(K, UINT32_MAX);
                std::vector<float> sdists(K, 0.f);
                loaded.searchFlat(data.data() + static_cast<size_t>(i) * D, D, sp, ctx, sids.data(), sdists.data());
                if (sids[0] == static_cast<uint32_t>(i)) ++mhits_1;
            }
            assert(mhits_1 >= 35 && mhits_b >= 35);
        }
        std::printf("testSq2uSq42u(%s): OK (1T=%d/40 batch=%d/%d)\n", c.name, hits1, bhits, NQ);
    }

    // 3. v5 backward compatibility (Uniform4b PCA 128D) save/load round-trip.
    {
        auto idx = make_base_idx();
        idx.buildSQ4U(128, data.data(), N);
        const std::string cdir = tmp_dir + "/v5_uniform4b_128";
        std::filesystem::create_directories(cdir);
        idx.save(cdir + "/index.bin");
        idx.saveMultiTier(cdir);
        ArcFlare::ArcFlareIndex loaded = ArcFlare::ArcFlareIndex::load(cdir + "/index.bin");
        loaded.loadMultiTier(cdir);
        assert(loaded.hasSQ4U());
        ArcFlare::SearchParameters sp;
        sp.k = K;
        sp.ef = 128;
        sp.rerank_n = 128;
        sp.sq4u = true;
        sp.beam_mode = ArcFlare::BeamMode::SQ4U;
        sp.hnsw_seed = true;
        ArcFlare::SearchContext ctx;
        std::vector<uint32_t> ids(K, UINT32_MAX);
        std::vector<float> dists(K, 0.f);
        loaded.searchFlat(data.data(), D, sp, ctx, ids.data(), dists.data());
        assert(ids[0] == 0u);
        std::printf("testSq4uV5Compat: OK\n");
    }

    std::filesystem::remove_all(tmp_dir);
}

void testQaesInvarianceAndGuard() {
    // 1. Exact affine invariance on float & integer cross-multiply (incl. negative IP distances).
    const int32_t d1 = -2000, dk = -1000, dw = -200, dx = -500;
    const int32_t tau_q10 = 1024; // tau = 1.0
    const int m_base = ArcFlare::qaes_stall_mult_i32(dx, d1, dk, dw, tau_q10);
    for (int32_t scale : {1, 7, 100}) {
        for (int32_t shift : {-500000, 0, 500000}) {
            const int m_aff = ArcFlare::qaes_stall_mult_i32(scale * dx + shift, scale * d1 + shift, scale * dk + shift,
                                                            scale * dw + shift, tau_q10);
            assert(m_aff == m_base);
        }
    }
    const float g0 = ArcFlare::qaes_gamma_f32(15.f, 2.f, 10.f, 22.f);
    const float g1 =
        ArcFlare::qaes_gamma_f32(15.f * 3.5f - 100.f, 2.f * 3.5f - 100.f, 10.f * 3.5f - 100.f, 22.f * 3.5f - 100.f);
    assert(std::fabs(g0 - g1) < 1e-5f);

    // 2. Branchless multiplier covers [1..5].
    assert(ArcFlare::qaes_stall_mult_i32(100, 0, 100, 200, 1024) == 1);
    assert(ArcFlare::qaes_stall_mult_i32(250, 0, 100, 200, 1024) == 2);
    assert(ArcFlare::qaes_stall_mult_i32(350, 0, 100, 200, 1024) == 3);
    assert(ArcFlare::qaes_stall_mult_i32(450, 0, 100, 200, 1024) == 4);
    assert(ArcFlare::qaes_stall_mult_i32(600, 0, 100, 200, 1024) == 5);

    // 3. Tie-aware id_k tracking resets stall_credits on same-distance boundary churn.
    ArcFlare::IntBeamPool lp;
    lp.reset(8);
    lp.insert(10, 100);
    lp.insert(11, 200);
    ArcFlare::QaesState st;
    st.reset(1.0f, 10);
    assert(!ArcFlare::qaes_check_stop_i32(200, lp, 2, 1, st));
    assert(st.stall_credits == 0);
    assert(!ArcFlare::qaes_check_stop_i32(200, lp, 2, 1, st));
    assert(st.stall_credits == 1);
    lp.ids_[1] = 99; // tie at d_k == 200 with different node id
    assert(!ArcFlare::qaes_check_stop_i32(200, lp, 2, 1, st));
    assert(st.stall_credits == 0);

    // 4. Late bridge improvement (stall_credits >= limit/2) sets hard_guard=1 and disables acceleration.
    st.stall_credits = 5;
    lp.dists_[1] = 150;
    assert(!ArcFlare::qaes_check_stop_i32(1000, lp, 2, 1, st));
    assert(st.hard_guard == 1);
    assert(st.stall_credits == 0);
    assert(!ArcFlare::qaes_check_stop_i32(10000, lp, 2, 1, st));
    assert(st.stall_credits == 1); // un-accelerated despite huge dx!

    // 5. End-to-end zero-diff when adaptive_stop == 0.0f and recall check when adaptive_stop > 0.0f.
    constexpr int N = 500;
    constexpr int D = 64;
    constexpr int K = 10;
    std::mt19937 rng(9001);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> data(static_cast<size_t>(N) * D);
    for (auto& v : data) v = nd(rng);
    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.alpha = 1.0f;
    prop.k_clusters = 8;
    prop.n_entry_points = 4;
    prop.metric = ArcFlare::MetricType::L2;
    ArcFlare::SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(9001);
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
    ArcFlare::buildHnswGraph(idx, hp);
    idx.buildSQ4U();

    ArcFlare::SearchParameters sp_off;
    sp_off.k = K;
    sp_off.ef = 96;
    sp_off.rerank_n = 96;
    sp_off.sq4u = true;
    sp_off.beam_mode = ArcFlare::BeamMode::SQ4U;
    sp_off.hnsw_seed = true;
    sp_off.adaptive_stop = 0.0f;
    ArcFlare::SearchParameters sp_on = sp_off;
    sp_on.adaptive_stop = 1.5f;

    ArcFlare::SearchContext ctx_a, ctx_b;
    std::vector<uint32_t> id_a(K), id_b(K), id_q(K);
    std::vector<float> d_a(K), d_b(K), d_q(K);
    idx.searchFlat(data.data(), D, sp_off, ctx_a, id_a.data(), d_a.data());
    idx.searchFlat(data.data(), D, sp_off, ctx_b, id_b.data(), d_b.data());
    assert(id_a == id_b && d_a == d_b);
    idx.searchFlat(data.data(), D, sp_on, ctx_b, id_q.data(), d_q.data());
    assert(id_q[0] == 0u);
    assert(ctx_b.stats.visits <= ctx_a.stats.visits);
    std::printf("testQaesInvarianceAndGuard: OK (visits off=%llu on=%llu)\n",
                static_cast<unsigned long long>(ctx_a.stats.visits),
                static_cast<unsigned long long>(ctx_b.stats.visits));
}

void testSq4uHtEligibleSpillGuard() {
    // Non-coloc agnews-like M=32 (avg_deg~52) at k=100: ef_req=28..32 must NOT select the 2048-slot HT.
    for (int ef_req = 28; ef_req <= 32; ++ef_req) {
        assert(!ArcFlare::detail::sq4u_ht_eligible(false, 12022ULL, 100, ef_req, 52ULL));
    }
    // Small-ef non-coloc and coloc paths remain HT-eligible.
    assert(ArcFlare::detail::sq4u_ht_eligible(false, 15625ULL, 16, 16, 24ULL));
    assert(ArcFlare::detail::sq4u_ht_eligible(true, 15625ULL, 32, 32, 48ULL));
    std::printf("testSq4uHtEligibleSpillGuard: OK\n");
}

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
    testOodRouterAndHighDRaBitQ();
    testSq2uSq42uAndV6Io();
    testQaesInvarianceAndGuard();
    testSq4uHtEligibleSpillGuard();
    std::printf("test_vibe_opts: ALL PASSED\n");
    return 0;
}
