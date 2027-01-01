// tests/test_rabitq_fastloop.cpp
// Standalone verification for ArcFlareIndex RaBitQFS recall, QPS, kMultiPop, term_eps, and angular parity.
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
    test_rabitq_fs_recall_and_qps();
    test_rabitq_fs_multipop_teps_and_angular_parity();
    return 0;
}
