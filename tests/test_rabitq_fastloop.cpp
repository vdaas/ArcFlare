// tests/test_rabitq_fastloop.cpp
// Standalone verification for:
//   1. rabitq::fastscan_32 exactness (incl. 1024+ group overflow chunk boundary & 0..255 extremes)
//   2. ArcFlareIndex RaBitQ (bits=1, 2, 4) with VisitedHashTable, kMultiPop, term_eps, skip_rerank (rerank_n=-1),
//      and Symphony dynamic path.
#include "arcflare/HnswBuild.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/RaBitQ.hpp"
#include "arcflare/SearchContext.hpp"

#include "test_common.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace ArcFlare;

static void fastscan_ref_32(const uint8_t* blk, const uint8_t* lut, int n_groups, int32_t out32[32]) {
    std::memset(out32, 0, 32 * sizeof(int32_t));
    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* gl = lut + static_cast<size_t>(g) * 16u;
        const uint8_t* gb = blk + static_cast<size_t>(g) * 16u;
        for (int i = 0; i < 16; ++i) {
            out32[2 * i] += gl[gb[i] & 0x0Fu];
            out32[2 * i + 1] += gl[(gb[i] >> 4) & 0x0Fu];
        }
    }
}

static void test_fastscan_exact() {
    std::mt19937 rng(101);
    for (int ng : {1, 2, 3, 4, 5, 7, 8, 16, 32, 64, 128, 256, 512, 1024, 1025, 1100}) {
        const size_t bytes = static_cast<size_t>(ng) * 16u;
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> blk(bytes), lut(bytes);
        for (int mode = 0; mode < 2; ++mode) {
            for (size_t i = 0; i < bytes; ++i) {
                blk[i] = static_cast<uint8_t>(rng() & 0xFFu);
                lut[i] = (mode == 0) ? uint8_t(255) : static_cast<uint8_t>(rng() & 0xFFu);
            }
            alignas(64) int32_t ref[32], got[32];
            fastscan_ref_32(blk.data(), lut.data(), ng, ref);
            rabitq::fastscan_32(blk.data(), lut.data(), ng, got);
            for (int s = 0; s < 32; ++s) {
                assert(got[s] == ref[s]);
            }
        }
    }
    std::printf("[test_rabitq_fastloop] fastscan_32 exact ok\n");
}

static void test_index_rabitq_fast_loop_and_skip_rerank() {
    const int N = 1000, D = 128;
    std::mt19937 rng(404);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<float>> data(N, std::vector<float>(static_cast<size_t>(D)));
    for (auto& row : data) {
        double nsq = 0.0;
        for (float& x : row) {
            x = nd(rng);
            nsq += static_cast<double>(x) * x;
        }
        const float inv = 1.0f / static_cast<float>(std::sqrt(nsq));
        for (float& x : row) x *= inv;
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

    for (int bits : {1, 2, 4}) {
        idx.buildRaBitQ(bits);
        idx.enableSymphonyDynamic(bits == 2);
        idx.enableErrorBoundPruning(true);
        idx.enableRaBitQColoc(bits == 1);

        SearchContext ctx;
        // 1a. Exact rerank without early stop (verifies high recall with VisitedHashTable + kMultiPop)
        {
            SearchParameters sp;
            sp.k = 10;
            sp.ef = 80;
            sp.rerank_n = 80;
            sp.hnsw_seed = true;
            sp.term_eps = -1.0f;
            int hits = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (int qi = 0; qi < 50; ++qi) {
                auto res = idx.searchRaBitQ(data[static_cast<size_t>(qi * 17)], sp, ctx);
                assert(res.size() == 10);
                if (res[0].id == static_cast<uint32_t>(qi * 17)) ++hits;
            }
            const double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50.0;
            assert(hits >= 49);
            std::printf("[test_rabitq_fastloop] bits=%d rerank=80 no_teps hits=%d/50 avg=%.1f us/q\n", bits, hits, us);
        }
        // 1b. Exact rerank + term_eps=0.25 + kMultiPop
        {
            SearchParameters sp;
            sp.k = 10;
            sp.ef = 80;
            sp.rerank_n = 80;
            sp.hnsw_seed = true;
            sp.term_eps = 0.25f;
            int hits = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (int qi = 0; qi < 50; ++qi) {
                auto res = idx.searchRaBitQ(data[static_cast<size_t>(qi * 17)], sp, ctx);
                assert(res.size() == 10);
                if (res[0].id == static_cast<uint32_t>(qi * 17)) ++hits;
            }
            const double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50.0;
            assert(hits >= (bits == 1 ? 42 : 47));
            std::printf("[test_rabitq_fastloop] bits=%d rerank=80 teps=0.25 hits=%d/50 avg=%.1f us/q\n", bits, hits,
                        us);
        }
        // 2. skip_rerank (rerank_n < 0)
        {
            SearchParameters sp;
            sp.k = 10;
            sp.ef = 80;
            sp.rerank_n = -1;
            sp.hnsw_seed = true;
            sp.term_eps = 0.25f;
            int hits = 0;
            for (int qi = 0; qi < 50; ++qi) {
                auto res = idx.searchRaBitQ(data[static_cast<size_t>(qi * 17)], sp, ctx);
                assert(res.size() == 10);
                if (res[0].id == static_cast<uint32_t>(qi * 17)) ++hits;
            }
            assert(hits >= 42);
            std::printf("[test_rabitq_fastloop] bits=%d skip_rerank(rr=-1) hits=%d/50 ok\n", bits, hits);
        }
        // 3. max_visits cap respected
        {
            SearchParameters sp;
            sp.k = 10;
            sp.ef = 128;
            sp.max_visits = 12;
            sp.rerank_n = -1;
            auto res = idx.searchRaBitQ(data[0], sp, ctx);
            assert(!res.empty());
            assert(ctx.stats.visits <= 12u);
        }
        // 4. term_eps == 0.0f triggers early stop (>= 0.0f fix, vs disabled -1.0f)
        {
            SearchParameters sp_no;
            sp_no.k = 10;
            sp_no.ef = 80;
            sp_no.rerank_n = -1;
            sp_no.term_eps = -1.0f;
            auto r_no = idx.searchRaBitQ(data[0], sp_no, ctx);
            const uint64_t v_no = ctx.stats.visits;
            assert(!r_no.empty());

            SearchParameters sp_z = sp_no;
            sp_z.term_eps = 0.0f;
            auto r_z = idx.searchRaBitQ(data[0], sp_z, ctx);
            const uint64_t v_z = ctx.stats.visits;
            assert(!r_z.empty());
            assert(v_z <= v_no);
            (void)v_no;
            (void)v_z;
        }
    }
}

static void test_rbq_pool_multi_query_reset_regression() {
    rabitq::RbqPool pool;
    // Query 1 populates 64 small finite distances so stale lanes linger past size_ on query 2.
    pool.reset(64, 64);
    for (int i = 0; i < 64; ++i) {
        pool.insert(static_cast<uint32_t>(i), 0.001f * static_cast<float>(i + 1), 0.0f);
    }
    assert(pool.size_ == 64);

    // Query 2 inserts only a few larger distances; stale [size_..63] must NOT corrupt ordering.
    pool.reset(64, 64);
    assert(pool.size_ == 0);
    pool.insert(100u, 2.0f, 1.0f);
    pool.insert(101u, 1.0f, 0.5f);
    pool.insert(102u, 0.5f, 0.25f);
    pool.insert(103u, 1.5f, 0.75f);
    assert(pool.size_ == 4);
    for (int i = 1; i < pool.size_; ++i) {
        assert(pool.dists_[i - 1] <= pool.dists_[i]);
    }
    assert(rabitq::RbqPool::rawid(pool.ids_[0]) == 102u);
    assert(rabitq::RbqPool::rawid(pool.ids_[1]) == 101u);
    assert(rabitq::RbqPool::rawid(pool.ids_[2]) == 103u);
    assert(rabitq::RbqPool::rawid(pool.ids_[3]) == 100u);

    // Small capacity (<= 33) check: verify no out-of-bounds read/corrupt order in AVX2/AVX-512 find_pos.
    pool.reset(33, 33);
    for (int i = 0; i < 33; ++i) {
        pool.insert(static_cast<uint32_t>(500 + i), static_cast<float>(33 - i), 0.0f);
    }
    assert(pool.size_ == 33);
    for (int i = 1; i < pool.size_; ++i) {
        assert(pool.dists_[i - 1] <= pool.dists_[i]);
    }
    pool.reset(33, 33);
    pool.insert(1u, 10.0f, 0.0f);
    pool.insert(2u, 5.0f, 0.0f);
    assert(pool.dists_[0] == 5.0f && pool.dists_[1] == 10.0f);
    std::printf("[test_rabitq_fastloop] RbqPool multi-query reset regression ok\n");
}

static void test_rabitq_fs_recall_and_qps() {
    std::mt19937 rng(9001);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int D : {128, 256, 384}) {
        const int N = 1000;
        const int M0 = (D == 128) ? 48 : 64; // explicitly test M0 > 32
        std::vector<std::vector<float>> data(static_cast<size_t>(N), std::vector<float>(static_cast<size_t>(D)));
        std::vector<uint16_t> raw_fp16(static_cast<size_t>(N) * static_cast<size_t>(D));
        for (int i = 0; i < N; ++i) {
            double nsq = 0.0;
            for (int d = 0; d < D; ++d) {
                const float v = nd(rng);
                data[static_cast<size_t>(i)][static_cast<size_t>(d)] = v;
                nsq += static_cast<double>(v) * v;
            }
            const float inv = 1.0f / static_cast<float>(std::sqrt(nsq));
            for (int d = 0; d < D; ++d) {
                data[static_cast<size_t>(i)][static_cast<size_t>(d)] *= inv;
                raw_fp16[static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
                    float_to_fp16(data[static_cast<size_t>(i)][static_cast<size_t>(d)]);
            }
        }
        // Build approximate k-NN graph with degree M0 > 32.
        std::vector<std::vector<uint32_t>> adj(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) {
            std::vector<std::pair<float, uint32_t>> cands;
            cands.reserve(static_cast<size_t>(N - 1));
            for (int j = 0; j < N; ++j) {
                if (j == i) continue;
                const float d2 = l2_sq(data[static_cast<size_t>(i)].data(), data[static_cast<size_t>(j)].data(), D);
                cands.emplace_back(d2, static_cast<uint32_t>(j));
            }
            std::partial_sort(cands.begin(), cands.begin() + M0, cands.end());
            adj[static_cast<size_t>(i)].reserve(static_cast<size_t>(M0));
            for (int m = 0; m < M0; ++m) adj[static_cast<size_t>(i)].push_back(cands[static_cast<size_t>(m)].second);
        }

        rabitq::RaBitQFSStore fs;
        fs.build(
            static_cast<size_t>(N), D,
            [&](uint32_t id, float* dst) { std::memcpy(dst, data[id].data(), static_cast<size_t>(D) * sizeof(float)); },
            [&](uint32_t id) { return adj[id].size(); },
            [&](uint32_t id, const uint32_t*& p, size_t& l) {
                p = adj[id].data();
                l = adj[id].size();
            },
            [&](uint32_t id) { return id < 32; });
        assert(fs.ready());

        rabitq::FsSearchOptions opt;
        opt.k = 10;
        opt.ef = 64;
        opt.rerank_n = 64;
        opt.term_eps = 0.0f; // exercise >= 0.0f
        opt.pf2hop = true;

        SearchContext ctx;
        const size_t vis_words = (static_cast<size_t>(N) + 63u) >> 6;
        int hits_1 = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int qi = 0; qi < 50; ++qi) {
            clear_dirty_vis_bitset(vis_words, ctx.vis, ctx.vis_dirty);
            auto mark_vis = [&](uint32_t u) -> bool {
                const size_t w = static_cast<size_t>(u) >> 6;
                const uint64_t b = 1ULL << (u & 63u);
                if (ctx.vis[w] & b) return true;
                ctx.vis[w] |= b;
                ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                return false;
            };
            rabitq::FsSearchStats st;
            std::vector<SearchResult> res;
            rabitq::search_rabitq_fs_single(
                fs, data[static_cast<size_t>(qi * 17)].data(), D, opt, ctx.lp, mark_vis,
                [&](const rabitq::QueryPrepFS& qp, BeamPool& lp) {
                    const uint32_t ep = 0u;
                    if (!mark_vis(ep)) lp.insert(ep, fs.upper_fs_codes.scoreNode(ep, qp));
                },
                [&](const BeamPool& lp, int rr_n, bool, rabitq::FsSearchStats& s) {
                    rabitq::rerank_fs_fp16_early_exit(data[static_cast<size_t>(qi * 17)].data(), raw_fp16.data(),
                                                      static_cast<size_t>(D), false, false, lp, opt.k, rr_n, res,
                                                      s.rerank_early_exits);
                },
                st);
            assert(res.size() == 10);
            if (res[0].id == static_cast<uint32_t>(qi * 17)) ++hits_1;
        }
        const double us_1 =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50.0;
        assert(hits_1 >= 48);

        // G=4 interleaved batch parity & smoke check
        SearchContext ctx4[4];
        int hits_4 = 0;
        const auto tb = std::chrono::steady_clock::now();
        for (int qb = 0; qb < 48; qb += 4) {
            const float* qptrs[4];
            BeamPool* lps[4];
            for (int g = 0; g < 4; ++g) {
                qptrs[g] = data[static_cast<size_t>((qb + g) * 17)].data();
                lps[g] = &ctx4[g].lp;
                clear_dirty_vis_bitset(vis_words, ctx4[g].vis, ctx4[g].vis_dirty);
            }
            auto mark_vis_q = [&](int g, uint32_t u) -> bool {
                const size_t w = static_cast<size_t>(u) >> 6;
                const uint64_t b = 1ULL << (u & 63u);
                if (ctx4[g].vis[w] & b) return true;
                ctx4[g].vis[w] |= b;
                ctx4[g].vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                return false;
            };
            rabitq::FsSearchStats st4[4];
            std::vector<SearchResult> res4[4];
            rabitq::search_rabitq_fs_batch4(
                fs, qptrs, D, opt, lps, mark_vis_q,
                [&](int g, const rabitq::QueryPrepFS& qp, BeamPool& lp) {
                    const uint32_t ep = 0u;
                    if (!mark_vis_q(g, ep)) lp.insert(ep, fs.upper_fs_codes.scoreNode(ep, qp));
                },
                [&](int g, const BeamPool& lp, int rr_n, bool, rabitq::FsSearchStats& s) {
                    rabitq::rerank_fs_fp16_early_exit(qptrs[g], raw_fp16.data(), static_cast<size_t>(D), false, false,
                                                      lp, opt.k, rr_n, res4[g], s.rerank_early_exits);
                },
                st4);
            for (int g = 0; g < 4; ++g) {
                assert(res4[g].size() == 10);
                if (res4[g][0].id == static_cast<uint32_t>((qb + g) * 17)) ++hits_4;
            }
        }
        const double us_4 =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tb).count() / 48.0;
        assert(hits_4 >= 46);
        std::printf(
            "[test_rabitq_fastloop] RaBitQFS D=%d M0=%d bits=%d fp32=%d 1T=%d/50 (%.1f us/q) G4=%d/48 (%.1f us/q)\n", D,
            M0, fs.cfg.bits, fs.arena.use_fp32_header ? 1 : 0, hits_1, us_1, hits_4, us_4);
    }
}

static void test_rabitq_fs_multipop_teps_and_angular_parity() {
    std::mt19937 rng(7777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int N = 1000, D = 384, M0 = 64, QN = 40;
    std::vector<std::vector<float>> data(static_cast<size_t>(N), std::vector<float>(static_cast<size_t>(D)));
    std::vector<uint16_t> raw_fp16(static_cast<size_t>(N) * static_cast<size_t>(D));
    auto normalize_vec = [&](std::vector<float>& v) {
        double nsq = 0.0;
        for (float x : v) nsq += static_cast<double>(x) * x;
        const float inv = 1.0f / static_cast<float>(std::sqrt(nsq));
        for (float& x : v) x *= inv;
    };
    for (int i = 0; i < N; ++i) {
        for (int d = 0; d < D; ++d) data[static_cast<size_t>(i)][static_cast<size_t>(d)] = nd(rng);
        normalize_vec(data[static_cast<size_t>(i)]);
        for (int d = 0; d < D; ++d) {
            raw_fp16[static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
                float_to_fp16(data[static_cast<size_t>(i)][static_cast<size_t>(d)]);
        }
    }
    std::vector<std::vector<uint32_t>> adj(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
        std::vector<std::pair<float, uint32_t>> cands;
        cands.reserve(static_cast<size_t>(N - 1));
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            cands.emplace_back(l2_sq(data[static_cast<size_t>(i)].data(), data[static_cast<size_t>(j)].data(), D),
                               static_cast<uint32_t>(j));
        }
        std::partial_sort(cands.begin(), cands.begin() + M0, cands.end());
        for (int m = 0; m < M0; ++m) adj[static_cast<size_t>(i)].push_back(cands[static_cast<size_t>(m)].second);
    }

    // Create out-of-sample queries (perturbed DB vectors) to test real recall@10.
    std::vector<std::vector<float>> queries(static_cast<size_t>(QN), std::vector<float>(static_cast<size_t>(D)));
    std::vector<std::vector<uint32_t>> gt(static_cast<size_t>(QN));
    for (int qi = 0; qi < QN; ++qi) {
        const auto& base = data[static_cast<size_t>(qi * 23)];
        for (int d = 0; d < D; ++d)
            queries[static_cast<size_t>(qi)][static_cast<size_t>(d)] = base[static_cast<size_t>(d)] + 0.03f * nd(rng);
        normalize_vec(queries[static_cast<size_t>(qi)]);
        std::vector<std::pair<float, uint32_t>> cands;
        cands.reserve(static_cast<size_t>(N));
        for (int j = 0; j < N; ++j) {
            cands.emplace_back(eval_fp16_metric(queries[static_cast<size_t>(qi)].data(),
                                                raw_fp16.data() + static_cast<size_t>(j) * static_cast<size_t>(D), D,
                                                false, false),
                               static_cast<uint32_t>(j));
        }
        std::partial_sort(cands.begin(), cands.begin() + 10, cands.end());
        for (int r = 0; r < 10; ++r) gt[static_cast<size_t>(qi)].push_back(cands[static_cast<size_t>(r)].second);
    }

    rabitq::RaBitQFSStore fs;
    fs.build(
        static_cast<size_t>(N), D,
        [&](uint32_t id, float* dst) { std::memcpy(dst, data[id].data(), static_cast<size_t>(D) * sizeof(float)); },
        [&](uint32_t id) { return adj[id].size(); },
        [&](uint32_t id, const uint32_t*& p, size_t& l) {
            p = adj[id].data();
            l = adj[id].size();
        },
        [&](uint32_t id) { return id < 32; });
    assert(fs.ready());

    // Exercise prefetchBlock on both default (8 L1) and small L1 hint (2 L1 + remaining L2)
    fs.arena.prefetchBlock(0, 8);
    fs.arena.prefetchBlock(0, 2);

    const size_t vis_words = (static_cast<size_t>(N) + 63u) >> 6;
    SearchContext ctx;
    for (int ef : {16, 32, 64}) {
        uint64_t surv_disabled = 0, surv_teps = 0;
        for (float teps : {-1.0f, 0.0f, 0.25f}) {
            for (bool is_ang : {false, true}) {
                int recall_hits = 0;
                uint64_t total_surv = 0;
                for (int qi = 0; qi < QN; ++qi) {
                    clear_dirty_vis_bitset(vis_words, ctx.vis, ctx.vis_dirty);
                    auto mark_vis = [&](uint32_t u) -> bool {
                        const size_t w = static_cast<size_t>(u) >> 6;
                        const uint64_t b = 1ULL << (u & 63u);
                        if (ctx.vis[w] & b) return true;
                        ctx.vis[w] |= b;
                        ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                        return false;
                    };
                    rabitq::FsSearchOptions opt;
                    opt.k = 10;
                    opt.ef = ef;
                    opt.rerank_n = ef;
                    opt.term_eps = teps;
                    opt.pf2hop = true;
                    opt.is_angular = is_ang;
                    opt.is_inner_product = false;

                    rabitq::FsSearchStats st;
                    std::vector<SearchResult> res, ref;
                    rabitq::search_rabitq_fs_single(
                        fs, queries[static_cast<size_t>(qi)].data(), D, opt, ctx.lp, mark_vis,
                        [&](const rabitq::QueryPrepFS& qp, BeamPool& lp) {
                            const uint32_t ep = 0u;
                            if (!mark_vis(ep)) lp.insert(ep, fs.upper_fs_codes.scoreNode(ep, qp));
                        },
                        [&](const BeamPool& lp, int rr_n, bool, rabitq::FsSearchStats& s) {
                            rabitq::rerank_fs_fp16_early_exit(queries[static_cast<size_t>(qi)].data(), raw_fp16.data(),
                                                              static_cast<size_t>(D), is_ang, false, lp, opt.k, rr_n,
                                                              res, s.rerank_early_exits);
                            const int n_rr = std::min(rr_n, lp.size_);
                            ref.reserve(static_cast<size_t>(n_rr));
                            for (int r = 0; r < n_rr; ++r) {
                                const uint32_t rid = BeamPool::rawid(lp.ids_[r]);
                                const float ed = eval_fp16_metric(queries[static_cast<size_t>(qi)].data(),
                                                                  raw_fp16.data() +
                                                                      static_cast<size_t>(rid) * static_cast<size_t>(D),
                                                                  D, is_ang, false);
                                ref.push_back(SearchResult{rid, ed, lp.dists_[r]});
                            }
                            std::sort(ref.begin(), ref.end(), [](const SearchResult& a, const SearchResult& b) {
                                return a.distance < b.distance;
                            });
                            ref.resize(static_cast<size_t>(std::min(opt.k, n_rr)));
                        },
                        st);
                    assert(res.size() == ref.size());
                    for (size_t i = 0; i < res.size(); ++i) {
                        assert(res[i].id == ref[i].id);
                        assert(std::fabs(res[i].distance - ref[i].distance) <= 1e-4f);
                    }
                    total_surv += st.surv_candidates;
                    for (const auto& r : res) {
                        if (std::find(gt[static_cast<size_t>(qi)].begin(), gt[static_cast<size_t>(qi)].end(), r.id) !=
                            gt[static_cast<size_t>(qi)].end()) {
                            ++recall_hits;
                        }
                    }
                }
                const double recall = static_cast<double>(recall_hits) / static_cast<double>(QN * 10);
                if (!is_ang && teps < 0.0f) surv_disabled = total_surv;
                if (!is_ang && teps == 0.0f) surv_teps = total_surv;
                if (ef >= 32) assert(recall >= 0.75);
                if (ef == 64 && teps < 0.0f) assert(recall >= 0.90);
                (void)recall;
            }
        }
        assert(surv_teps <= surv_disabled);
        (void)surv_teps;
        (void)surv_disabled;
    }
    std::printf("[test_rabitq_fastloop] RaBitQFS multi-pop + term_eps cutoff + L2/Angular rerank parity ok\n");

    // Verify search_rabitq_fs_single vs search_rabitq_fs_batch4 recall parity under term_eps=0.08, ef=64, rerank_n=32.
    {
        rabitq::FsSearchOptions opt;
        opt.k = 10;
        opt.ef = 64;
        opt.rerank_n = 32;
        opt.term_eps = 0.08f;
        opt.pf2hop = true;
        opt.is_angular = true;
        opt.is_inner_product = false;

        int hits_1t = 0, hits_b4 = 0;
        for (int qi = 0; qi < QN; ++qi) {
            clear_dirty_vis_bitset(vis_words, ctx.vis, ctx.vis_dirty);
            auto mark_vis = [&](uint32_t u) -> bool {
                const size_t w = static_cast<size_t>(u) >> 6;
                const uint64_t b = 1ULL << (u & 63u);
                if (ctx.vis[w] & b) return true;
                ctx.vis[w] |= b;
                ctx.vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                return false;
            };
            rabitq::FsSearchStats st;
            std::vector<SearchResult> res;
            rabitq::search_rabitq_fs_single(
                fs, queries[static_cast<size_t>(qi)].data(), D, opt, ctx.lp, mark_vis,
                [&](const rabitq::QueryPrepFS& qp, BeamPool& lp) {
                    const uint32_t ep = 0u;
                    if (!mark_vis(ep)) lp.insert(ep, fs.upper_fs_codes.scoreNode(ep, qp));
                },
                [&](const BeamPool& lp, int rr_n, bool, rabitq::FsSearchStats& s) {
                    rabitq::rerank_fs_fp16_early_exit(queries[static_cast<size_t>(qi)].data(), raw_fp16.data(),
                                                      static_cast<size_t>(D), true, false, lp, opt.k, rr_n, res,
                                                      s.rerank_early_exits);
                },
                st);
            for (const auto& r : res) {
                if (std::find(gt[static_cast<size_t>(qi)].begin(), gt[static_cast<size_t>(qi)].end(), r.id) !=
                    gt[static_cast<size_t>(qi)].end()) {
                    ++hits_1t;
                }
            }
        }
        SearchContext ctx4[4];
        for (int base = 0; base + 4 <= QN; base += 4) {
            const float* qptrs[4] = {
                queries[static_cast<size_t>(base + 0)].data(),
                queries[static_cast<size_t>(base + 1)].data(),
                queries[static_cast<size_t>(base + 2)].data(),
                queries[static_cast<size_t>(base + 3)].data(),
            };
            BeamPool* lp4[4] = {&ctx4[0].lp, &ctx4[1].lp, &ctx4[2].lp, &ctx4[3].lp};
            for (int g = 0; g < 4; ++g) clear_dirty_vis_bitset(vis_words, ctx4[g].vis, ctx4[g].vis_dirty);
            rabitq::FsSearchStats st4[4];
            std::vector<SearchResult> res4[4];
            auto mark_vis_q = [&](int g, uint32_t u) -> bool {
                const size_t w = static_cast<size_t>(u) >> 6;
                const uint64_t b = 1ULL << (u & 63u);
                if (ctx4[g].vis[w] & b) return true;
                ctx4[g].vis[w] |= b;
                ctx4[g].vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                return false;
            };
            rabitq::search_rabitq_fs_batch4(
                fs, qptrs, D, opt, lp4, mark_vis_q,
                [&](int g, const rabitq::QueryPrepFS& qp, BeamPool& lp) {
                    const uint32_t ep = 0u;
                    if (!mark_vis_q(g, ep)) lp.insert(ep, fs.upper_fs_codes.scoreNode(ep, qp));
                },
                [&](int g, const BeamPool& lp, int rr_n, bool, rabitq::FsSearchStats& s) {
                    rabitq::rerank_fs_fp16_early_exit(qptrs[g], raw_fp16.data(), static_cast<size_t>(D), true, false,
                                                      lp, opt.k, rr_n, res4[g], s.rerank_early_exits);
                },
                st4);
            for (int g = 0; g < 4; ++g) {
                for (const auto& r : res4[g]) {
                    if (std::find(gt[static_cast<size_t>(base + g)].begin(), gt[static_cast<size_t>(base + g)].end(),
                                  r.id) != gt[static_cast<size_t>(base + g)].end()) {
                        ++hits_b4;
                    }
                }
            }
        }
        const double rec_1t = static_cast<double>(hits_1t) / static_cast<double>(QN * 10);
        const double rec_b4 = static_cast<double>(hits_b4) / static_cast<double>(QN * 10);
        std::printf("[test_rabitq_fastloop] term_eps=0.08 parity: 1T=%.4f B4=%.4f\n", rec_1t, rec_b4);
        assert(rec_1t >= 0.80);
        assert(rec_b4 >= 0.80);
        assert(std::fabs(rec_1t - rec_b4) <= 0.05);
    }
}

int main() {
    test_fastscan_exact();
    test_rbq_pool_multi_query_reset_regression();
    test_index_rabitq_fast_loop_and_skip_rerank();
    test_rabitq_fs_recall_and_qps();
    test_rabitq_fs_multipop_teps_and_angular_parity();
    return 0;
}
