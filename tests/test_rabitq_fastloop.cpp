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
    }
}

int main() {
    test_fastscan_exact();
    test_index_rabitq_fast_loop_and_skip_rerank();
    return 0;
}
