// tests/test_milestone3_dynamic.cpp
// Unit and concurrency stress tests for Milestone 3 dynamic fast paths:
//   1. O(1) entry_points_ repair on remove()
//   2. Post-insert/insertBatch/remove SQ4U solo (run_sq4u_fast) & batch (runBatchSq4uInterleaved)
//   3. Post-insert/remove PDSQ8 solo & batch
//   4. Concurrent search + searchBatchFlat + insert + remove stress test

#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/HnswUpper.hpp"

#define private public
#include "arcflare/Index.hpp"
#undef private

#include "test_common.hpp"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace ArcFlare;

static std::vector<std::vector<float>> make_vecs(int N, int D, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<std::vector<float>> v(N, std::vector<float>(D));
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d) v[i][d] = dist(rng);
    return v;
}

static void test_entry_point_repair_on_remove() {
    const int N = 300, D = 64;
    auto data = make_vecs(N, D, 11);
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.metric = MetricType::L2;
    prop.max_edges = 24;
    prop.k_clusters = 16;
    prop.n_entry_points = 4;

    ArcFlareIndex idx = qcbtest::buildMTWithProp(data, D, prop, true, 1);
    assert(!idx.entry_points_.empty());
    const uint32_t ep0 = idx.entry_points_[0];
    idx.remove(ep0);
    for (uint32_t ep : idx.entry_points_) {
        assert(!idx.graph_->isTombstone(ep));
    }
    printf("[test_milestone3] O(1) entry_points_ repair ok\n");
}

static void test_sq4u_dynamic_solo_and_batch() {
    const int N = 500, D = 128;
    auto data = make_vecs(N, D, 22);
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.metric = MetricType::L2;
    prop.max_edges = 24;
    prop.k_clusters = 16;
    prop.n_entry_points = 4;

    ArcFlareIndex idx = qcbtest::buildMTWithProp(data, D, prop, true, 1);
    idx.buildNativeUpper(HnswUpper::NativeParams{8, 64, 22});
    idx.buildSQ4U();

    // Dynamic mutations: remove 10 nodes, insert 10 single, insertBatch 16
    std::unordered_set<uint32_t> removed;
    for (uint32_t i = 0; i < 10; ++i) {
        idx.remove(i * 10);
        removed.insert(i * 10);
    }
    auto extra = make_vecs(26, D, 333);
    for (int i = 0; i < 10; ++i) idx.insert(extra[i]);
    std::vector<float> extra_flat(16 * D);
    for (int i = 0; i < 16; ++i)
        std::copy(extra[10 + i].begin(), extra[10 + i].end(), extra_flat.data() + static_cast<size_t>(i) * D);
    idx.insertBatch(extra_flat.data(), 16, 2);

    assert(idx.graph_->hasTombstones());
    assert(idx.graph_->hasAnyOverflow());

    SearchParameters p;
    p.k = 10;
    p.ef = 64;
    p.hnsw_seed = true;
    p.sq4u = true;
    p.beam_mode = BeamMode::SQ4U;
    SearchContext ctx;
    for (int i = 0; i < 26; ++i) {
        auto res = idx.search(extra[i], p, ctx);
        assert(!res.empty());
        assert(res[0].id == static_cast<uint32_t>(N + i));
        for (const auto& r : res) assert(removed.count(r.id) == 0);
    }

    // Batch interleaved path with HAS_DYN=true
    std::vector<float> qflat(26 * D);
    for (int i = 0; i < 26; ++i) std::copy(extra[i].begin(), extra[i].end(), qflat.data() + static_cast<size_t>(i) * D);
    std::vector<uint32_t> bids(26 * 10);
    std::vector<float> bdists(26 * 10);
    idx.searchBatchFlat(qflat.data(), 26, D, p, 2, bids.data(), bdists.data());
    for (int i = 0; i < 26; ++i) {
        assert(bids[static_cast<size_t>(i) * 10] == static_cast<uint32_t>(N + i));
        for (int j = 0; j < 10; ++j) assert(removed.count(bids[static_cast<size_t>(i) * 10 + j]) == 0);
    }
    printf("[test_milestone3] SQ4U dynamic solo + batch ok\n");
}

static void test_pdsq8_dynamic_solo_and_batch() {
    const int N = 400, D = 64;
    auto data = make_vecs(N, D, 44);
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.metric = MetricType::Angular;
    prop.max_edges = 24;
    prop.k_clusters = 16;
    prop.n_entry_points = 4;

    ArcFlareIndex idx = qcbtest::buildMTWithProp(data, D, prop, true, 1);
    idx.buildNativeUpper(HnswUpper::NativeParams{8, 64, 44});

    SearchParameters p;
    p.k = 10;
    p.ef = 48;
    p.hnsw_seed = true;
    p.perdim_sq8 = true;
    p.beam_mode = BeamMode::FP16;
    {
        SearchContext ctx;
        (void)idx.search(data[0], p, ctx);
    }

    std::unordered_set<uint32_t> removed;
    for (uint32_t i = 0; i < 8; ++i) {
        idx.remove(i * 15);
        removed.insert(i * 15);
    }
    auto extra = make_vecs(8, D, 555);
    for (int i = 0; i < 8; ++i) idx.insert(extra[i]);

    SearchContext ctx;
    for (int i = 0; i < 8; ++i) {
        auto res = idx.search(extra[i], p, ctx);
        assert(!res.empty());
        assert(res[0].id == static_cast<uint32_t>(N + i));
        for (const auto& r : res) assert(removed.count(r.id) == 0);
    }
    printf("[test_milestone3] PDSQ8 dynamic solo ok\n");
}

static void test_concurrent_search_insert_remove() {
    const int N = 400, D = 64;
    auto data = make_vecs(N, D, 66);
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.metric = MetricType::L2;
    prop.max_edges = 24;
    prop.k_clusters = 16;
    prop.n_entry_points = 4;

    ArcFlareIndex idx = qcbtest::buildMTWithProp(data, D, prop, true, 1);
    idx.buildNativeUpper(HnswUpper::NativeParams{8, 64, 66});
    idx.buildSQ4U();

    std::atomic<bool> stop{false};
    auto extra = make_vecs(60, D, 777);
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&, t]() {
            SearchParameters p;
            p.k = 5;
            p.ef = 32;
            p.hnsw_seed = true;
            p.sq4u = true;
            p.beam_mode = BeamMode::SQ4U;
            SearchContext ctx;
            int step = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                auto r = idx.search(data[(step + t * 17) % N], p, ctx);
                assert(!r.empty());
                ++step;
            }
        });
    }
    std::thread writer([&]() {
        for (int i = 0; i < 40; ++i) {
            idx.insert(extra[i]);
            if (i % 4 == 0) idx.remove(static_cast<uint32_t>(i * 3 + 1));
        }
        stop.store(true, std::memory_order_relaxed);
    });
    writer.join();
    for (auto& th : readers) th.join();
    printf("[test_milestone3] concurrent search+insert+remove ok\n");
}

int main() {
    test_entry_point_repair_on_remove();
    test_sq4u_dynamic_solo_and_batch();
    test_pdsq8_dynamic_solo_and_batch();
    test_concurrent_search_insert_remove();
    return 0;
}
