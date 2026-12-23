#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

#include "arcflare/PagedAdj.hpp"
#include "arcflare/SearchContext.hpp"

#define private public
#include "arcflare/SoAGraph.hpp"
#include "arcflare/Index.hpp"
#undef private

#include "arcflare/HnswBuild.hpp"

#include "test_common.hpp"

namespace fs = std::filesystem;
using namespace ArcFlare;

static void test_paged_adj_seqlock_and_prune() {
    PagedAdj adj(16);
    for (uint32_t i = 0; i < 100; ++i) adj.ensureNode(i);

    // Concurrent seqlock test: writer writes [v, v, v, v] (4 copies of v); reader must never see mixed values
    std::atomic<bool> stop{false};
    std::thread writer([&]() {
        uint32_t buf[4];
        for (uint32_t iter = 1; iter <= 50000; ++iter) {
            for (int j = 0; j < 4; ++j) buf[j] = iter;
            adj.setRow(0, buf, 4);
        }
        stop.store(true, std::memory_order_release);
    });
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&]() {
            uint32_t buf[16];
            while (!stop.load(std::memory_order_acquire)) {
                uint32_t deg = adj.readRow(0, buf, 16);
                if (deg > 0) {
                    assert(deg == 4);
                    for (uint32_t j = 1; j < deg; ++j) assert(buf[j] == buf[0]);
                }
            }
        });
    }
    writer.join();
    for (auto& r : readers) r.join();

    // Bounded in-place backlink prune test: insert 100 backlinks into node 1 with max_deg=16
    auto dist_fn = [](uint32_t a, uint32_t b) -> float {
        const float d = static_cast<float>(a) - static_cast<float>(b);
        return d * d;
    };
    for (uint32_t u = 2; u < 100; ++u) {
        adj.addEdgeOrPrune(1, u, dist_fn, 1.2f);
    }
    uint32_t out[32];
    const uint32_t deg1 = adj.readRow(1, out, 32);
    assert(deg1 > 0 && deg1 <= 16);
    printf("[test_phase2] PagedAdj seqlock + bounded prune ok (deg=%u)\n", deg1);
}

static void test_steady_state_10k_churn_and_save_load() {
    const int N = 1000, D = 64;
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
    idx.buildSQ4U();
    idx.enablePagedDynamic(24);
    idx.enableSlotReuse(true);
    assert(!idx.graph_->hasAnyOverflow());

    // 10,000 steady-state updates (10x N!) -> nodeCount() must stay bounded (0% unbounded growth)
    std::vector<std::vector<float>> latest = data;
    for (int step = 0; step < 10000; ++step) {
        const uint32_t ext_id = static_cast<uint32_t>(step % N);
        for (float& x : latest[ext_id]) x = nd(rng);
        idx.update(ext_id, latest[ext_id]);
    }
    assert(idx.nodeCount() <= static_cast<size_t>(N + 32));
    assert(idx.size() == static_cast<size_t>(N));
    assert(!idx.graph_->hasAnyOverflow());

    // Search recall against updated ground truth
    SearchParameters sp;
    sp.k = 10;
    sp.ef = 48;
    sp.hnsw_seed = true;
    sp.sq4u = true;
    sp.beam_mode = BeamMode::SQ4U;
    SearchContext ctx;
    double hits = 0.0;
    const int NQ = 50;
    for (int qi = 0; qi < NQ; ++qi) {
        const auto& q = latest[qi * 19];
        auto res = idx.search(q, sp, ctx);
        assert(res.size() == 10);
        assert(res[0].id == static_cast<uint32_t>(qi * 19));
        hits += 1.0;
    }
    assert(hits / NQ >= 0.98);

    // Save / load roundtrip
    const std::string path = "/tmp/af_test_p2_paged_" + std::to_string(getpid());
    idx.save(path);
    ArcFlareIndex loaded = ArcFlareIndex::load(path);
    assert(loaded.nodeCount() == idx.nodeCount());
    fs::remove(path);
    printf("[test_phase2] 10K steady-state churn (nodeCount=%zu/%d) + save/load ok\n", idx.nodeCount(), N);
}

static void test_8_readers_4_writers_concurrent() {
    const int N = 600, D = 64;
    std::mt19937 rng(77);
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
    idx.buildSQ4U();
    idx.enablePagedDynamic(24);
    idx.enableSlotReuse(true);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> total_reads{0};
    std::vector<std::thread> readers;
    for (int r = 0; r < 8; ++r) {
        readers.emplace_back([&, r]() {
            std::mt19937 rrng(1000 + r);
            std::normal_distribution<float> rnd(0.f, 1.f);
            std::vector<float> q(D);
            SearchParameters sp;
            sp.k = 10;
            sp.ef = 32;
            sp.hnsw_seed = true;
            sp.sq4u = true;
            sp.beam_mode = BeamMode::SQ4U;
            SearchContext ctx;
            while (!stop.load(std::memory_order_acquire)) {
                for (float& x : q) x = rnd(rrng);
                auto res = idx.search(q, sp, ctx);
                assert(!res.empty());
                for (const auto& sr : res) assert(sr.id != UINT32_MAX);
                total_reads.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    std::vector<std::thread> writers;
    for (int w = 0; w < 4; ++w) {
        writers.emplace_back([&, w]() {
            std::mt19937 wrng(2000 + w);
            std::normal_distribution<float> wnd(0.f, 1.f);
            std::vector<float> v(D);
            for (int iter = 0; iter < 150; ++iter) {
                for (float& x : v) x = wnd(wrng);
                if (iter % 3 == 0) {
                    const uint32_t ext_id = static_cast<uint32_t>((w * 100 + iter) % N);
                    idx.update(ext_id, v);
                } else if (iter % 3 == 1) {
                    uint32_t id = idx.insert(v);
                    assert(id != UINT32_MAX);
                } else {
                    const uint32_t ext_id = static_cast<uint32_t>((w * 50 + iter) % N);
                    idx.remove(ext_id);
                    idx.update(ext_id, v);
                }
            }
        });
    }

    for (auto& w : writers) w.join();
    stop.store(true, std::memory_order_release);
    for (auto& r : readers) r.join();
    printf("[test_phase2] 8 readers + 4 writers concurrent stress ok (reads=%llu)\n",
           static_cast<unsigned long long>(total_reads.load()));
}

int main() {
    test_paged_adj_seqlock_and_prune();
    test_steady_state_10k_churn_and_save_load();
    test_8_readers_4_writers_concurrent();
    return 0;
}
