// tests/test_uint7_kernel.cpp
#include "arcflare/ArcFlare.hpp"
#include "arcflare/HnswBuild.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/SoAGraph.hpp"
#include "arcflare/Uint7.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <vector>

namespace {

using namespace ArcFlare;

void test_kernel_exactness() {
    std::mt19937 rng(1337);
    const int dims[] = {16, 48, 64, 100, 128, 192, 256, 784, 960, 2048};
    for (int D : dims) {
        const int stride = u7::stride_for(D);
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> a(static_cast<size_t>(stride), uint8_t(0));
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> b(static_cast<size_t>(stride), uint8_t(0));
        assert(reinterpret_cast<uintptr_t>(a.data()) % 64 == 0);
        assert(reinterpret_cast<uintptr_t>(b.data()) % 64 == 0);

        for (int it = 0; it < 200; ++it) {
            for (int j = 0; j < D; ++j) {
                if (it == 0) {
                    a[j] = 0;
                    b[j] = 127;
                } else if (it == 1) {
                    a[j] = 127;
                    b[j] = 0;
                } else if (it == 2) {
                    a[j] = 127;
                    b[j] = 127;
                } else {
                    a[j] = static_cast<uint8_t>(rng() % 128);
                    b[j] = static_cast<uint8_t>(rng() % 128);
                }
            }
            const uint32_t ref = u7::l2_sq_u7_ref(a.data(), b.data(), D);
            const uint32_t got = u7::l2_sq_u7_u7(a.data(), b.data(), D);
            if (got != ref) {
                std::printf("FAIL exactness D=%d it=%d ref=%u got=%u\n", D, it, ref, got);
                std::abort();
            }
            if ((D % 64) == 0) {
                uint32_t aligned_got = 0;
                if (D == 64)
                    aligned_got = u7::l2_sq_u7_u7_t<64>(a.data(), b.data(), D);
                else if (D == 128)
                    aligned_got = u7::l2_sq_u7_u7_t<128>(a.data(), b.data(), D);
                else if (D == 192)
                    aligned_got = u7::l2_sq_u7_u7_t<192>(a.data(), b.data(), D);
                else if (D == 256)
                    aligned_got = u7::l2_sq_u7_u7_t<256>(a.data(), b.data(), D);
                else if (D == 960)
                    aligned_got = u7::l2_sq_u7_u7_t<960>(a.data(), b.data(), D);
                else
                    aligned_got = u7::l2_sq_u7_u7_t<0, u7::ResidualMode::Aligned64>(a.data(), b.data(), D);
                assert(aligned_got == ref);
            }
        }
    }
}

void test_kernel_4x_parity() {
    std::mt19937 rng(4242);
    const int dims[] = {16, 48, 64, 100, 128, 192, 256, 784, 960, 2048};
    for (int D : dims) {
        const int stride = u7::stride_for(D);
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> q(static_cast<size_t>(stride), uint8_t(0));
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> p0(static_cast<size_t>(stride), uint8_t(0));
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> p1(static_cast<size_t>(stride), uint8_t(0));
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> p2(static_cast<size_t>(stride), uint8_t(0));
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> p3(static_cast<size_t>(stride), uint8_t(0));

        for (int it = 0; it < 50; ++it) {
            for (int j = 0; j < D; ++j) {
                q[j] = static_cast<uint8_t>(rng() % 128);
                p0[j] = static_cast<uint8_t>(rng() % 128);
                p1[j] = static_cast<uint8_t>(rng() % 128);
                p2[j] = static_cast<uint8_t>(rng() % 128);
                p3[j] = static_cast<uint8_t>(rng() % 128);
            }
            uint32_t out4[4] = {};
            u7::l2_sq_u7_4x(q.data(), p0.data(), p1.data(), p2.data(), p3.data(), D, out4);
            assert(out4[0] == u7::l2_sq_u7_ref(q.data(), p0.data(), D));
            assert(out4[1] == u7::l2_sq_u7_ref(q.data(), p1.data(), D));
            assert(out4[2] == u7::l2_sq_u7_ref(q.data(), p2.data(), D));
            assert(out4[3] == u7::l2_sq_u7_ref(q.data(), p3.data(), D));

            uint32_t out4_aligned[4] = {};
            u7::l2_sq_u7_4x_t<0, u7::ResidualMode::Aligned64>(q.data(), p0.data(), p1.data(), p2.data(), p3.data(),
                                                              stride, out4_aligned);
            assert(out4_aligned[0] == out4[0] && out4_aligned[1] == out4[1] && out4_aligned[2] == out4[2] &&
                   out4_aligned[3] == out4[3]);
        }
    }
}

void test_quantize_clamp() {
    constexpr int D = 100;
    constexpr int stride = u7::stride_for(D);
    std::vector<float> lo(D, -1.0f);
    std::vector<float> inv_scale(D, 127.0f / 2.0f);
    std::vector<float> src(D);
    for (int j = 0; j < D; ++j) {
        if (j % 3 == 0)
            src[j] = -100.0f;
        else if (j % 3 == 1)
            src[j] = 100.0f;
        else
            src[j] = 0.0f;
    }
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> dst(stride, uint8_t(255));
    u7::quantize_u7_per_dim(src.data(), D, stride, lo.data(), inv_scale.data(), dst.data());
    for (int j = 0; j < D; ++j) {
        assert(dst[j] <= 127);
    }
    for (int j = D; j < stride; ++j) {
        assert(dst[j] == 0);
    }
}

void test_unified_index_uint7_recall() {
    constexpr int N = 1000;
    constexpr int NQ = 50;
    constexpr int D = 96;
    constexpr int K = 10;

    std::mt19937 rng(2025);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> base(static_cast<size_t>(N) * D);
    for (auto& v : base) v = nd(rng);
    std::vector<float> queries(static_cast<size_t>(NQ) * D);
    for (auto& v : queries) v = nd(rng);

    Config cfg;
    cfg.dimension = D;
    cfg.metric = Metric::L2;
    cfg.m = 16;
    cfg.ef_construction = 128;
    cfg.quantization = Quantization::Uint7;
    cfg.advanced.n_threads = 2;

    Index idx(cfg);
    idx.build(base.data(), N);
    assert(idx.resolvedQuantization() == Quantization::Uint7);
    assert(idx.rawDense() != nullptr);
    assert(idx.rawDense()->hasUint7());

    SearchConfig sc;
    sc.k = K;
    sc.ef = 64;

    int hits = 0;
    for (int q = 0; q < NQ; ++q) {
        const float* qvec = queries.data() + static_cast<size_t>(q) * D;
        std::vector<std::pair<float, uint32_t>> exact(N);
        for (int i = 0; i < N; ++i) {
            float d = 0.0f;
            const float* bvec = base.data() + static_cast<size_t>(i) * D;
            for (int j = 0; j < D; ++j) {
                const float diff = qvec[j] - bvec[j];
                d += diff * diff;
            }
            exact[i] = {d, static_cast<uint32_t>(i)};
        }
        std::partial_sort(exact.begin(), exact.begin() + K, exact.end());

        auto res = idx.search(qvec, sc);
        assert(res.size() == K);
        for (const auto& r : res) {
            for (int t = 0; t < K; ++t) {
                if (r.id == exact[t].second) {
                    ++hits;
                    break;
                }
            }
        }
    }
    const double recall = static_cast<double>(hits) / static_cast<double>(NQ * K);
    std::printf("UnifiedIndex Uint7 L2 recall@%d: %.4f\n", K, recall);
    assert(recall >= 0.90);

    // Verify batch search + save/load roundtrip
    auto batch_res = idx.searchBatch(queries.data(), 4, sc);
    assert(batch_res.size() == 4);
    for (int q = 0; q < 4; ++q) {
        auto single = idx.search(queries.data() + static_cast<size_t>(q) * D, sc);
        assert(batch_res[q].size() == K);
        assert(batch_res[q][0].id == single[0].id);
    }

    const std::string dir = "/tmp/af_test_uint7_unified";
    std::filesystem::remove_all(dir);
    idx.save(dir);
    auto loaded = Index::load(dir);
    assert(loaded.resolvedQuantization() == Quantization::Uint7);
    assert(loaded.rawDense() != nullptr && loaded.rawDense()->hasUint7());
    auto loaded_res = loaded.search(queries.data(), sc);
    assert(loaded_res.size() == K);
    std::filesystem::remove_all(dir);
}

void test_unified_index_uint7_cosine_recall_qps() {
    for (int D : {100, 200}) {
        constexpr int N = 2000;
        constexpr int NQ = 100;
        constexpr int K = 10;

        std::mt19937 rng(D == 100 ? 7100u : 7200u);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        auto gen_normed = [&](int count) {
            std::vector<float> v(static_cast<size_t>(count) * D);
            for (int i = 0; i < count; ++i) {
                float* row = v.data() + static_cast<size_t>(i) * D;
                double nsq = 0.0;
                for (int j = 0; j < D; ++j) {
                    row[j] = nd(rng);
                    nsq += static_cast<double>(row[j]) * row[j];
                }
                const float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, nsq)));
                for (int j = 0; j < D; ++j) row[j] *= inv;
            }
            return v;
        };

        std::vector<float> base = gen_normed(N);
        std::vector<float> queries = gen_normed(NQ);

        Config cfg;
        cfg.dimension = D;
        cfg.metric = Metric::Cosine;
        cfg.m = 32;
        cfg.ef_construction = 200;
        cfg.quantization = Quantization::Uint7;
        cfg.advanced.n_threads = 1;

        Index idx(cfg);
        idx.build(base.data(), N);
        assert(idx.resolvedQuantization() == Quantization::Uint7);
        assert(idx.rawDense() != nullptr && idx.rawDense()->hasUint7());

        SearchConfig sc;
        sc.k = K;
        sc.ef = 256;

        // Compute exact Cosine ground truth (1 - <q, x>)
        std::vector<std::vector<uint32_t>> gt(NQ);
        for (int q = 0; q < NQ; ++q) {
            const float* qvec = queries.data() + static_cast<size_t>(q) * D;
            std::vector<std::pair<float, uint32_t>> exact(N);
            for (int i = 0; i < N; ++i) {
                const float* bvec = base.data() + static_cast<size_t>(i) * D;
                double dot = 0.0;
                for (int j = 0; j < D; ++j) dot += static_cast<double>(qvec[j]) * bvec[j];
                exact[i] = {static_cast<float>(1.0 - dot), static_cast<uint32_t>(i)};
            }
            std::partial_sort(exact.begin(), exact.begin() + K, exact.end());
            gt[q].resize(K);
            for (int t = 0; t < K; ++t) gt[q][t] = exact[t].second;
        }

        const auto t0 = std::chrono::steady_clock::now();
        int hits = 0;
        for (int q = 0; q < NQ; ++q) {
            auto res = idx.search(queries.data() + static_cast<size_t>(q) * D, sc);
            assert(res.size() == K);
            for (const auto& r : res) {
                for (int t = 0; t < K; ++t) {
                    if (r.id == gt[q][t]) {
                        ++hits;
                        break;
                    }
                }
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double qps = static_cast<double>(NQ) / std::max(1e-9, sec);
        const double recall = static_cast<double>(hits) / static_cast<double>(NQ * K);
        std::printf("UnifiedIndex Uint7 Cosine D=%d recall@%d: %.4f  QPS=%.1f\n", D, K, recall, qps);
        assert(recall >= 0.99);
    }
}

void test_uint7_fast_beam_direct() {
    for (int D : {100, 200}) {
        constexpr int N = 256;
        constexpr int NQ = 32;
        constexpr int K = 10;
        const int stride = u7::stride_for(D);

        std::mt19937 rng(D == 100 ? 8100u : 8200u);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        auto gen_normed = [&](int count) {
            std::vector<float> v(static_cast<size_t>(count) * D);
            for (int i = 0; i < count; ++i) {
                float* row = v.data() + static_cast<size_t>(i) * D;
                double nsq = 0.0;
                for (int j = 0; j < D; ++j) {
                    row[j] = nd(rng);
                    nsq += static_cast<double>(row[j]) * row[j];
                }
                const float inv = static_cast<float>(1.0 / std::sqrt(std::max(1e-12, nsq)));
                for (int j = 0; j < D; ++j) row[j] *= inv;
            }
            return v;
        };

        std::vector<float> base = gen_normed(N);
        std::vector<float> queries = gen_normed(NQ);

        // Unnormalized queries (random positive scale) to verify is_angular normalization before UINT7 quantization.
        std::vector<float> queries_unnorm = queries;
        for (int q = 0; q < NQ; ++q) {
            const float scale = 0.5f + static_cast<float>(q % 7);
            for (int j = 0; j < D; ++j) queries_unnorm[static_cast<size_t>(q) * D + j] *= scale;
        }

        std::vector<float> u7_min, u7_scale, u7_inv_scale;
        u7::fit_u7_per_dim(base.data(), N, D, u7_min, u7_scale, u7_inv_scale);
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> u7_codes;
        u7::encode_u7_dataset_per_dim(base.data(), N, D, stride, u7_min.data(), u7_inv_scale.data(), u7_codes);

        std::vector<uint16_t> raw_flat(static_cast<size_t>(N) * D);
        for (size_t i = 0; i < raw_flat.size(); ++i) raw_flat[i] = float_to_fp16(base[i]);

        SoAGraph graph(0);
        for (int i = 0; i < N; ++i) graph.addNode(nullptr);
        graph.finalizeCSR();
        for (int i = 0; i < N; ++i) {
            std::vector<std::pair<float, uint32_t>> nbrs;
            nbrs.reserve(N - 1);
            const float* vi = base.data() + static_cast<size_t>(i) * D;
            for (int j = 0; j < N; ++j) {
                if (i == j) continue;
                const float* vj = base.data() + static_cast<size_t>(j) * D;
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += vi[d] * vj[d];
                nbrs.emplace_back(1.0f - dot, static_cast<uint32_t>(j));
            }
            std::partial_sort(nbrs.begin(), nbrs.begin() + 24, nbrs.end());
            std::vector<uint32_t> adj;
            adj.reserve(32);
            for (int t = 0; t < 24; ++t) adj.push_back(nbrs[t].second);
            for (int t = 0; t < 8; ++t) {
                uint32_t r = static_cast<uint32_t>(rng() % N);
                if (r != static_cast<uint32_t>(i)) adj.push_back(r);
            }
            graph.setNeighbors(static_cast<uint32_t>(i), adj);
        }

        const uint32_t eps[1] = {0};
        detail::Uint7IndexView view;
        view.graph = &graph;
        view.uint7_codes = u7_codes.data();
        view.uint7_min = u7_min.data();
        view.uint7_inv_scale = u7_inv_scale.data();
        view.raw_flat = raw_flat.data();
        view.raw_flat_size = raw_flat.size();
        view.entry_points = eps;
        view.n_entry_points = 1;
        view.prop_dim = D;
        view.uint7_stride = stride;
        view.is_angular = true;
        view.n_threads_default = 2;

        SearchParameters sp;
        sp.k = K;
        sp.ef = 64;
        sp.rerank_n = 64;

        SearchContext ctx;
        int hits = 0;
        std::vector<uint32_t> batch_ids(static_cast<size_t>(NQ) * K);
        std::vector<float> batch_dists(static_cast<size_t>(NQ) * K);
        detail::searchBatchUint7(view, queries_unnorm.data(), NQ, D, sp, 2, batch_ids.data(), batch_dists.data());

        for (int q = 0; q < NQ; ++q) {
            const float* qvec = queries.data() + static_cast<size_t>(q) * D;
            std::vector<std::pair<float, uint32_t>> exact(N);
            for (int i = 0; i < N; ++i) {
                const float* bvec = base.data() + static_cast<size_t>(i) * D;
                double dot = 0.0;
                for (int j = 0; j < D; ++j) dot += static_cast<double>(qvec[j]) * bvec[j];
                exact[i] = {static_cast<float>(1.0 - dot), static_cast<uint32_t>(i)};
            }
            std::partial_sort(exact.begin(), exact.begin() + K, exact.end());

            uint32_t out_ids[K];
            float out_dists[K];
            detail::searchUint7(view, queries_unnorm.data() + static_cast<size_t>(q) * D, D, sp, ctx, out_ids,
                                out_dists);
            assert(out_ids[0] == batch_ids[static_cast<size_t>(q) * K]);
            for (int i = 0; i < K; ++i) {
                for (int t = 0; t < K; ++t) {
                    if (out_ids[i] == exact[t].second) {
                        ++hits;
                        break;
                    }
                }
            }
        }
        const double recall = static_cast<double>(hits) / static_cast<double>(NQ * K);
        std::printf("searchUint7 direct Cosine D=%d recall@%d: %.4f\n", D, K, recall);
        assert(recall >= 0.99);

        // Also exercise term_eps early stopping path.
        sp.term_eps = 0.25f;
        uint32_t eps_ids[K];
        float eps_dists[K];
        detail::searchUint7(view, queries_unnorm.data(), D, sp, ctx, eps_ids, eps_dists);
        assert(eps_ids[0] < N);
    }
}

void test_uint7_d2048_vibe_opts() {
    constexpr int N = 256;
    constexpr int D = 2048;
    constexpr int K = 100;
    std::mt19937 rng(2048);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> data(static_cast<size_t>(N) * D);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) data[static_cast<size_t>(i) * D + j] = nd(rng);
    }

    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.alpha = 1.2f;
    prop.max_edges = 32;
    prop.k_clusters = 8;
    prop.n_entry_points = 4;
    prop.metric = MetricType::L2;

    SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(7);
    std::vector<const float*> ptrs(N);
    for (int i = 0; i < N; ++i) ptrs[i] = data.data() + static_cast<size_t>(i) * D;
    bq.calibrateTau(ptrs, N, MetricType::L2);

    auto graph = std::make_unique<SoAGraph>((D + 63) / 64);
    ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    idx.insertBatch(data.data(), N, 2);
    idx.buildMultiTierLight();
    HnswBuildParams hp;
    hp.M = 24;
    hp.ef_construction = 96;
    hp.n_threads = 2;
    hp.alpha = 1.0f;
    buildHnswGraph(idx, hp);
    idx.buildUint7();
    assert(idx.hasUint7());

    // Exact kernel check at STRIDE=2048 (both template and dynamic stride=0).
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> a(D, 0), b(D, 0);
    for (int j = 0; j < D; ++j) {
        a[j] = static_cast<uint8_t>(rng() % 128);
        b[j] = static_cast<uint8_t>(rng() % 128);
    }
    const uint32_t ref = u7::l2_sq_u7_ref(a.data(), b.data(), D);
    assert(u7::l2_sq_u7_u7_t<2048>(a.data(), b.data(), D) == ref);
    assert((u7::l2_sq_u7_u7_t<0, u7::ResidualMode::Aligned64>(a.data(), b.data(), D) == ref));

    // Zero-rerank fast path (rerank_n = -1) + decoupled ef < k (k=100, ef=32) + pf2hop=true.
    SearchParameters sp;
    sp.k = K;
    sp.ef = 32;
    sp.rerank_n = -1;
    sp.hnsw_seed = true;
    sp.pf2hop = true;
    SearchContext ctx;
    std::vector<uint32_t> out_ids(K, UINT32_MAX);
    std::vector<float> out_dists(K, 0.0f);
    idx.searchUint7(data.data(), D, sp, ctx, out_ids.data(), out_dists.data());
    assert(ctx.stats.visits <= 32);
    assert(out_ids[0] == 0);
    for (int i = 0; i < K; ++i) {
        assert(out_ids[i] < N);
        if (i > 0) assert(out_dists[i - 1] <= out_dists[i]);
        for (int j = i + 1; j < K; ++j) assert(out_ids[i] != out_ids[j]);
    }
    // Batch path parity check on self-queries.
    constexpr int NQ = 8;
    std::vector<uint32_t> b_ids(NQ * K, UINT32_MAX);
    std::vector<float> b_dists(NQ * K, 0.0f);
    idx.searchBatchUint7(data.data(), NQ, D, sp, 2, b_ids.data(), b_dists.data());
    for (int q = 0; q < NQ; ++q) {
        assert(b_ids[static_cast<size_t>(q) * K] == static_cast<uint32_t>(q));
        for (int i = 0; i < K; ++i) {
            assert(b_ids[static_cast<size_t>(q) * K + i] < N);
        }
    }
    std::printf("test_uint7_d2048_vibe_opts: OK (visits=%llu, pf2hop=%llu)\n",
                static_cast<unsigned long long>(ctx.stats.visits),
                static_cast<unsigned long long>(ctx.stats.pf2hop_hops));
}

void run_bench() {
    constexpr int D = 256;
    constexpr int N = 4096;
    constexpr int ITERS = 200;

    std::mt19937 rng(99);
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> u7_q(D);
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> u7_db(static_cast<size_t>(N) * D);
    std::vector<int8_t, AlignedAlloc<int8_t, 64>> s8_q(D);
    std::vector<int8_t, AlignedAlloc<int8_t, 64>> s8_db(static_cast<size_t>(N) * D);
    std::vector<float, AlignedAlloc<float, 64>> f32_q(D);
    std::vector<uint16_t, AlignedAlloc<uint16_t, 64>> fp16_db(static_cast<size_t>(N) * D);

    for (int j = 0; j < D; ++j) {
        u7_q[j] = static_cast<uint8_t>(rng() % 128);
        s8_q[j] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
        f32_q[j] = static_cast<float>(s8_q[j]) * 0.01f;
    }
    for (size_t i = 0; i < static_cast<size_t>(N) * D; ++i) {
        u7_db[i] = static_cast<uint8_t>(rng() % 128);
        s8_db[i] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
        fp16_db[i] = float_to_fp16(static_cast<float>(s8_db[i]) * 0.01f);
    }

    auto bench_fn = [&](const char* name, auto&& fn) {
        volatile double sink = 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) {
            double s = 0.0;
            for (int i = 0; i < N; ++i) {
                s += fn(i);
            }
            sink += s;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double gops = (static_cast<double>(ITERS) * N * D) / (sec * 1e9);
        std::printf("[bench] %-20s isa=%-8s  %.3f ms  (%.2f Gdim/s)  sink=%.1f\n", name, u7::kernel_isa_name(),
                    sec * 1e3, gops, static_cast<double>(sink));
    };

    bench_fn("l2_sq_u7_u7<256>", [&](int i) {
        return static_cast<double>(u7::l2_sq_u7_u7_t<256>(u7_q.data(), u7_db.data() + static_cast<size_t>(i) * D, D));
    });
    bench_fn("l2_sq_u7_u7", [&](int i) {
        return static_cast<double>(u7::l2_sq_u7_u7(u7_q.data(), u7_db.data() + static_cast<size_t>(i) * D, D));
    });
    bench_fn("l2_sq_s8_s8", [&](int i) {
        return static_cast<double>(l2_sq_s8_s8(s8_q.data(), s8_db.data() + static_cast<size_t>(i) * D, D));
    });
    bench_fn("l2_sq_f32_fp16", [&](int i) {
        return static_cast<double>(l2_sq_f32_fp16(f32_q.data(), fp16_db.data() + static_cast<size_t>(i) * D, D));
    });
}

} // namespace

int main(int argc, char** argv) {
    std::printf("test_uint7_kernel ISA: %s\n", ArcFlare::u7::kernel_isa_name());
    test_kernel_exactness();
    test_kernel_4x_parity();
    test_quantize_clamp();
    test_unified_index_uint7_recall();
    test_unified_index_uint7_cosine_recall_qps();
    test_uint7_fast_beam_direct();
    test_uint7_d2048_vibe_opts();
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            run_bench();
        }
    }
    std::printf("PASS test_uint7_kernel\n");
    return 0;
}
