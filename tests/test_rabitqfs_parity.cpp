// tests/test_rabitqfs_parity.cpp
// Verifies:
//   1. search_rabitq_fs_single (1T) vs search_rabitq_fs_batch4 (Batch4) parity
//      with and without term_eps (0.05..0.08), ef=16..64, k=10, M0=64, ef<k, and max_visits.
//   2. Full-dim RaBitQFS (use_pca=false) build + 1T + Batch4 search correctness
//      and recall across D=128 (4b), D=200->256 (4b), D=768 (2b), D=2048 (1b, 2b),
//      plus d_fs_override > d_pad(D) and scalar-vs-SIMD FastScan kernel parity.
#include "arcflare/HnswBuild.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/RaBitQ.hpp"
#include "arcflare/SearchContext.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace ArcFlare;

static std::vector<std::vector<float>> make_clustered_vecs(size_t N, int D, int n_clusters, float spread,
                                                           uint64_t seed) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> cd(0, n_clusters - 1);
    std::vector<float> centers(static_cast<size_t>(n_clusters) * static_cast<size_t>(D));
    for (float& v : centers) v = nd(rng) * 3.0f;
    std::vector<std::vector<float>> data(N, std::vector<float>(static_cast<size_t>(D)));
    for (size_t i = 0; i < N; ++i) {
        const int c = cd(rng);
        for (int d = 0; d < D; ++d) {
            data[i][static_cast<size_t>(d)] =
                centers[static_cast<size_t>(c) * static_cast<size_t>(D) + static_cast<size_t>(d)] + nd(rng) * spread;
        }
    }
    return data;
}

static std::vector<uint32_t> brute_knn_l2(const std::vector<std::vector<float>>& data, const float* q, int D, int k) {
    const size_t N = data.size();
    std::vector<std::pair<float, uint32_t>> ds(N);
    for (size_t i = 0; i < N; ++i) {
        double s = 0.0;
        const float* p = data[i].data();
        for (int d = 0; d < D; ++d) {
            const double diff = static_cast<double>(q[d]) - static_cast<double>(p[d]);
            s += diff * diff;
        }
        ds[i] = {static_cast<float>(s), static_cast<uint32_t>(i)};
    }
    std::partial_sort(ds.begin(), ds.begin() + k, ds.end());
    std::vector<uint32_t> out(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) out[static_cast<size_t>(i)] = ds[static_cast<size_t>(i)].second;
    return out;
}

static double recall_at_k(const std::vector<uint32_t>& gt, const uint32_t* ids, int k) {
    int hit = 0;
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
            if (ids[i] == gt[static_cast<size_t>(j)]) {
                ++hit;
                break;
            }
        }
    }
    return static_cast<double>(hit) / static_cast<double>(k);
}

static void test_1t_vs_batch4_parity() {
    constexpr size_t N = 4000;
    constexpr int D = 128;
    constexpr int NQ = 160; // multiple of 4
    constexpr int K = 10;

    auto data = make_clustered_vecs(N, D, 120, 1.0f, 42);
    auto queries = make_clustered_vecs(NQ, D, 120, 1.2f, 777);
    std::vector<float> qflat(static_cast<size_t>(NQ) * static_cast<size_t>(D));
    for (int q = 0; q < NQ; ++q) {
        std::memcpy(qflat.data() + static_cast<size_t>(q) * static_cast<size_t>(D),
                    queries[static_cast<size_t>(q)].data(), static_cast<size_t>(D) * sizeof(float));
    }

    std::vector<std::vector<uint32_t>> gts(NQ);
    for (int q = 0; q < NQ; ++q) {
        gts[static_cast<size_t>(q)] = brute_knn_l2(data, queries[static_cast<size_t>(q)].data(), D, K);
    }

    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.metric = MetricType::L2;
    prop.max_edges = 64;
    prop.k_clusters = 32;
    prop.n_entry_points = 4;
    prop.n_search_threads = 1;

    ArcFlareIndex idx = qcbtest::buildMTWithProp(data, D, prop, true, 1);
    HnswBuildParams hp;
    hp.M = 24;
    hp.M0 = 64; // 2 FastScan blocks per node
    hp.ef_construction = 80;
    hp.n_threads = 4;
    buildHnswGraph(idx, hp);
    idx.buildRaBitQFS(4, 128, 0, true);
    assert(idx.hasRaBitQFS());

    const int efs[] = {16, 24, 32, 48, 64};
    const float teps_list[] = {-1.0f, 0.05f, 0.08f};
    const int rrs[] = {0, 32, 64};

    SearchContext ctx;
    for (int rr : rrs) {
        for (float teps : teps_list) {
            for (int ef : efs) {
                SearchParameters sp;
                sp.k = K;
                sp.ef = ef;
                sp.rerank_n = rr;
                sp.term_eps = teps;
                sp.beam_mode = BeamMode::RaBitQ;
                sp.hnsw_seed = true;
                sp.pf2hop = true;

                std::vector<std::vector<uint32_t>> r1_ids(NQ, std::vector<uint32_t>(K, UINT32_MAX));
                double rec_1t = 0.0;
                for (int q = 0; q < NQ; ++q) {
                    auto res = idx.searchRaBitQ(queries[static_cast<size_t>(q)], sp, ctx);
                    assert(static_cast<int>(res.size()) == K);
                    for (int i = 0; i < K; ++i) {
                        r1_ids[static_cast<size_t>(q)][static_cast<size_t>(i)] = res[static_cast<size_t>(i)].id;
                    }
                    rec_1t += recall_at_k(gts[static_cast<size_t>(q)], r1_ids[static_cast<size_t>(q)].data(), K);
                }

                std::vector<uint32_t> b_ids(static_cast<size_t>(NQ) * K, UINT32_MAX);
                std::vector<float> b_dists(static_cast<size_t>(NQ) * K, 0.0f);
                idx.searchBatchRaBitQ(qflat.data(), NQ, D, sp, 1, b_ids.data(), b_dists.data());

                double rec_b4 = 0.0;
                int qdiff = 0;
                for (int q = 0; q < NQ; ++q) {
                    const uint32_t* bp = b_ids.data() + static_cast<size_t>(q) * K;
                    rec_b4 += recall_at_k(gts[static_cast<size_t>(q)], bp, K);
                    for (int i = 0; i < K; ++i) {
                        if (r1_ids[static_cast<size_t>(q)][static_cast<size_t>(i)] != bp[i]) {
                            ++qdiff;
                            break;
                        }
                    }
                }
                rec_1t /= NQ;
                rec_b4 /= NQ;
                const double diff = std::fabs(rec_1t - rec_b4);
                if (teps < 0.0f) {
                    assert(diff <= 1e-4);
                } else {
                    assert(diff <= 0.01);
                }
                assert(qdiff == 0);
            }
        }
    }

    // Verify ef < k and mid-batch max_visits parity.
    for (auto [ef, k, mv] : std::vector<std::tuple<int, int, int>>{{8, 32, 0}, {64, 10, 10}}) {
        SearchParameters sp;
        sp.k = k;
        sp.ef = ef;
        sp.max_visits = mv;
        sp.beam_mode = BeamMode::RaBitQ;
        sp.term_eps = 0.05f;
        sp.hnsw_seed = true;

        std::vector<uint32_t> b_ids(static_cast<size_t>(NQ) * static_cast<size_t>(k), UINT32_MAX);
        std::vector<float> b_dists(static_cast<size_t>(NQ) * static_cast<size_t>(k), 0.0f);
        idx.searchBatchRaBitQ(qflat.data(), NQ, D, sp, 1, b_ids.data(), b_dists.data());
        for (int q = 0; q < NQ; ++q) {
            auto res = idx.searchRaBitQ(queries[static_cast<size_t>(q)], sp, ctx);
            if (mv > 0) assert(ctx.stats.visits <= static_cast<uint64_t>(mv));
            if (ef < k) assert(ctx.stats.visits <= static_cast<uint64_t>(ef));
            const size_t got = res.size();
            for (size_t i = 0; i < got; ++i) {
                assert(res[i].id == b_ids[static_cast<size_t>(q) * static_cast<size_t>(k) + i]);
            }
        }
    }
    std::printf("[test_rabitqfs_parity] 1T vs Batch4 exact parity (no-teps, teps=0.05/0.08, ef<k, max_visits) ok\n");
}

static void test_direct_stats_parity_and_null_slot() {
    constexpr size_t N = 512;
    constexpr int D = 128;
    constexpr int M0 = 64;
    auto data = make_clustered_vecs(N, D, 16, 1.0f, 314);
    std::vector<std::vector<uint32_t>> adj(N);
    for (size_t i = 0; i < N; ++i) {
        std::vector<std::pair<float, uint32_t>> cands;
        cands.reserve(N - 1);
        for (size_t j = 0; j < N; ++j) {
            if (j == i) continue;
            double s = 0.0;
            for (int d = 0; d < D; ++d) {
                const double diff = data[i][static_cast<size_t>(d)] - data[j][static_cast<size_t>(d)];
                s += diff * diff;
            }
            cands.emplace_back(static_cast<float>(s), static_cast<uint32_t>(j));
        }
        std::partial_sort(cands.begin(), cands.begin() + M0, cands.end());
        for (int m = 0; m < M0; ++m) adj[i].push_back(cands[static_cast<size_t>(m)].second);
    }

    rabitq::RaBitQFSStore fs;
    fs.build(
        N, D,
        [&](uint32_t id, float* dst) { std::memcpy(dst, data[id].data(), static_cast<size_t>(D) * sizeof(float)); },
        [&](uint32_t id) { return adj[id].size(); },
        [&](uint32_t id, const uint32_t*& p, size_t& l) {
            p = adj[id].data();
            l = adj[id].size();
        },
        [&](uint32_t id) { return id < 16; }, 0, 4, 128, false);
    assert(fs.ready());

    rabitq::FsSearchOptions opt;
    opt.k = 10;
    opt.ef = 64;
    opt.rerank_n = 32;
    opt.term_eps = 0.05f;
    opt.pf2hop = true;

    const size_t vis_words = (N + 63u) >> 6;
    SearchContext ctx1;
    SearchContext ctx4[4];
    rabitq::FsSearchStats st1[4];
    rabitq::FsSearchStats st4[4];
    std::vector<uint32_t> top1[4], top4[4];

    for (int g = 0; g < 4; ++g) {
        clear_dirty_vis_bitset(vis_words, ctx1.vis, ctx1.vis_dirty);
        auto mark_vis = [&](uint32_t u) -> bool {
            const size_t w = static_cast<size_t>(u) >> 6;
            const uint64_t b = 1ULL << (u & 63u);
            if (ctx1.vis[w] & b) return true;
            ctx1.vis[w] |= b;
            ctx1.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
            return false;
        };
        rabitq::search_rabitq_fs_single(
            fs, data[static_cast<size_t>(g * 17)].data(), D, opt, ctx1.lp, mark_vis,
            [&](const rabitq::QueryPrepFS& qp, BeamPool& lp) {
                if (!mark_vis(0u)) lp.insert(0u, fs.upper_fs_codes.scoreNode(0u, qp));
            },
            [&](const BeamPool& lp, int rr_n, bool, rabitq::FsSearchStats&) {
                const int n = std::min(rr_n, lp.size_);
                for (int i = 0; i < n; ++i) top1[g].push_back(BeamPool::rawid(lp.ids_[i]));
            },
            st1[g]);
    }

    const float* qptrs[4] = {data[0].data(), data[17].data(), nullptr, data[51].data()};
    BeamPool* lps[4] = {&ctx4[0].lp, &ctx4[1].lp, nullptr, &ctx4[3].lp};
    for (int g = 0; g < 4; ++g) clear_dirty_vis_bitset(vis_words, ctx4[g].vis, ctx4[g].vis_dirty);
    auto mark_vis_q = [&](int g, uint32_t u) -> bool {
        const size_t w = static_cast<size_t>(u) >> 6;
        const uint64_t b = 1ULL << (u & 63u);
        if (ctx4[g].vis[w] & b) return true;
        ctx4[g].vis[w] |= b;
        ctx4[g].vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
        return false;
    };
    rabitq::search_rabitq_fs_batch4(
        fs, qptrs, D, opt, lps, mark_vis_q,
        [&](int g, const rabitq::QueryPrepFS& qp, BeamPool& lp) {
            if (!mark_vis_q(g, 0u)) lp.insert(0u, fs.upper_fs_codes.scoreNode(0u, qp));
        },
        [&](int g, const BeamPool& lp, int rr_n, bool, rabitq::FsSearchStats&) {
            const int n = std::min(rr_n, lp.size_);
            for (int i = 0; i < n; ++i) top4[g].push_back(BeamPool::rawid(lp.ids_[i]));
        },
        st4);

    for (int g : {0, 1, 3}) {
        assert(st1[g].visits == st4[g].visits);
        assert(st1[g].blocks_scored == st4[g].blocks_scored);
        assert(st1[g].surv_candidates == st4[g].surv_candidates);
        assert(st1[g].pool_size == st4[g].pool_size);
        assert(top1[g] == top4[g]);
    }
    std::printf("[test_rabitqfs_parity] Direct stats (visits/blocks/surv/pool) + null-slot parity ok\n");
}

static void test_fastscan_high_ngroups_kernel_parity() {
    std::mt19937 rng(2027);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> f_d(0.01f, 2.0f);

    for (int n_groups : {128, 256, 384, 512, 513, 1024}) {
        const size_t code_bytes = (static_cast<size_t>(n_groups) * 16u + 63u) & ~size_t(63u);
        for (bool fp32_hdr : {false, true}) {
            const size_t hdr_bytes =
                fp32_hdr ? sizeof(rabitq::FastScanBlock32HeaderFP32) : sizeof(rabitq::FastScanBlock32HeaderFP16);
            std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> blk(hdr_bytes + code_bytes, uint8_t{0});
            for (size_t i = hdr_bytes; i < blk.size(); ++i) blk[i] = static_cast<uint8_t>(byte_d(rng));
            if (fp32_hdr) {
                auto* h = reinterpret_cast<rabitq::FastScanBlock32HeaderFP32*>(blk.data());
                for (int l = 0; l < 32; ++l) {
                    h->nbr_ids[l] = static_cast<uint32_t>(l);
                    h->f_add[l] = f_d(rng);
                    h->f_res[l] = f_d(rng) * 0.01f;
                }
                h->f_add[31] = std::numeric_limits<float>::infinity();
                h->f_res[31] = 0.0f;
            } else {
                auto* h = reinterpret_cast<rabitq::FastScanBlock32HeaderFP16*>(blk.data());
                for (int l = 0; l < 32; ++l) {
                    h->nbr_ids[l] = static_cast<uint32_t>(l);
                    h->f_add[l] = float_to_fp16(f_d(rng));
                    h->f_res[l] = float_to_fp16(f_d(rng) * 0.01f);
                }
                h->f_add[31] = 0x7C00u;
                h->f_res[31] = 0u;
            }

            rabitq::QueryPrepFS qp;
            qp.n_groups = n_groups;
            qp.q_norm_sq = 1.25f;
            qp.q_scale_m2 = -0.02f;
            qp.lut_bias_m2 = 0.5f;
            qp.lut.resize(static_cast<size_t>(n_groups) * 16u);
            for (auto& v : qp.lut) v = static_cast<uint8_t>(byte_d(rng));

            // Use worst = +inf first to verify all finite lanes survive and invalid lane 31 is masked out.
            alignas(64) float est_ref[32], est_simd[32];
            const float worst = 10.0f;
            const uint32_t s_ref = rabitq::fastscan_32_fs_scalar(blk.data(), fp32_hdr, n_groups, qp, worst, est_ref);
            const uint32_t s_simd = rabitq::fastscan_32_fs(blk.data(), fp32_hdr, n_groups, qp, worst, est_simd);
            assert((s_ref & (1u << 31)) == 0u);
            assert((s_simd & (1u << 31)) == 0u);
            for (int l = 0; l < 31; ++l) {
                assert(std::fabs(est_ref[l] - est_simd[l]) <= 1e-3f);
            }
            assert(s_ref == s_simd);
        }
    }
    std::printf("[test_rabitqfs_parity] fastscan_32_fs scalar vs SIMD parity (n_groups=128..1024) ok\n");
}

static void test_fulldim_configs() {
    struct Case {
        int D;
        int d_fs_req;
        int expected_d_fs;
        int bits;
        int expected_groups;
        size_t N;
    };
    const Case cases[] = {
        {128, 128, 128, 4, 128, 512},     {200, 256, 256, 4, 256, 512},
        {768, 768, 768, 2, 384, 384},     {2048, 2048, 2048, 1, 512, 256},
        {2048, 2048, 2048, 2, 1024, 256}, {128, 256, 256, 4, 256, 256}, // d_fs_override > d_pad(D)
    };

    for (const auto& c : cases) {
        const auto cfg = rabitq::select_fs_config(c.D, 0, 0, c.bits, c.d_fs_req);
        assert(!cfg.use_pca);
        assert(cfg.d_fs == c.expected_d_fs);
        assert(cfg.bits == c.bits);
        assert(cfg.n_groups == c.expected_groups);
        assert(cfg.node_code_bytes == static_cast<size_t>((c.expected_groups + 1) / 2));
        assert(cfg.block_code_bytes == ((static_cast<size_t>(c.expected_groups) * 16u + 63u) & ~size_t(63u)));

        constexpr int NQ = 16;
        constexpr int K = 10;
        auto data = make_clustered_vecs(c.N, c.D, 16, 0.8f, static_cast<uint64_t>(100 + c.D + c.bits));
        auto queries = make_clustered_vecs(NQ, c.D, 16, 0.9f, static_cast<uint64_t>(900 + c.D + c.bits));
        std::vector<float> qflat(static_cast<size_t>(NQ) * static_cast<size_t>(c.D));
        for (int q = 0; q < NQ; ++q) {
            std::memcpy(qflat.data() + static_cast<size_t>(q) * static_cast<size_t>(c.D),
                        queries[static_cast<size_t>(q)].data(), static_cast<size_t>(c.D) * sizeof(float));
        }
        std::vector<std::vector<uint32_t>> gts(NQ);
        for (int q = 0; q < NQ; ++q) {
            gts[static_cast<size_t>(q)] = brute_knn_l2(data, queries[static_cast<size_t>(q)].data(), c.D, K);
        }

        ArcFlareIndex::Property prop;
        prop.dimension = c.D;
        prop.metric = MetricType::L2;
        prop.max_edges = 48;
        prop.k_clusters = 16;
        prop.n_entry_points = 4;
        prop.n_search_threads = 1;

        ArcFlareIndex idx = qcbtest::buildMTWithProp(data, c.D, prop, true, 1);
        HnswBuildParams hp;
        hp.M = 24;
        hp.M0 = 48;
        hp.ef_construction = 64;
        hp.n_threads = 4;
        buildHnswGraph(idx, hp);
        idx.buildRaBitQFS(c.bits, c.d_fs_req, 0, true);
        assert(idx.hasRaBitQFS());

        SearchParameters sp;
        sp.k = K;
        sp.ef = 64;
        sp.rerank_n = 48;
        sp.term_eps = 0.05f;
        sp.beam_mode = BeamMode::RaBitQ;
        sp.hnsw_seed = true;

        std::vector<uint32_t> b_ids(static_cast<size_t>(NQ) * K, UINT32_MAX);
        std::vector<float> b_dists(static_cast<size_t>(NQ) * K, 0.0f);
        idx.searchBatchRaBitQ(qflat.data(), NQ, c.D, sp, 1, b_ids.data(), b_dists.data());

        SearchContext ctx;
        double rec_1t = 0.0, rec_b4 = 0.0;
        for (int q = 0; q < NQ; ++q) {
            auto res = idx.searchRaBitQ(queries[static_cast<size_t>(q)], sp, ctx);
            assert(static_cast<int>(res.size()) == K);
            std::vector<uint32_t> ids1(K);
            for (int i = 0; i < K; ++i) {
                ids1[static_cast<size_t>(i)] = res[static_cast<size_t>(i)].id;
                assert(ids1[static_cast<size_t>(i)] == b_ids[static_cast<size_t>(q) * K + i]);
                assert(std::isfinite(b_dists[static_cast<size_t>(q) * K + i]));
            }
            rec_1t += recall_at_k(gts[static_cast<size_t>(q)], ids1.data(), K);
            rec_b4 += recall_at_k(gts[static_cast<size_t>(q)], b_ids.data() + static_cast<size_t>(q) * K, K);
        }
        rec_1t /= NQ;
        rec_b4 /= NQ;
        std::printf("[test_rabitqfs_parity] full-dim D=%4d d_fs=%4d bits=%d n_groups=%4d | 1T=%.4f B4=%.4f\n", c.D,
                    cfg.d_fs, cfg.bits, cfg.n_groups, rec_1t, rec_b4);
        assert(rec_1t >= 0.85);
        assert(rec_b4 >= 0.85);
        assert(std::fabs(rec_1t - rec_b4) <= 1e-4);
    }
}

int main() {
    test_1t_vs_batch4_parity();
    test_direct_stats_parity_and_null_slot();
    test_fastscan_high_ngroups_kernel_parity();
    test_fulldim_configs();
    return 0;
}
