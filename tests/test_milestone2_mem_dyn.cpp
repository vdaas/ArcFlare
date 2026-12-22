// tests/test_milestone2_mem_dyn.cpp
// Unit tests for Milestone 2 memory/dynamic optimizations:
//   1. 1-bit tombstones + SoAGraph serialize/deserialize roundtrip (including words==0)
//   2. Lazy RPQ load (loadMultiTier(dir, true)) + on-demand ensureRpqLoaded() + releaseSignMag()
//   3. releaseRedundantRawFp16() + exact u8/float search parity + non-u8 dynamic insert promotion
//   4. appendRawU8() non-wipe on float/angular insert & appendRawPerDimU8() incremental update
//   5. Dynamic insert() / insertBatch() when words == 0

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

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <sstream>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace ArcFlare;

static std::vector<std::vector<float>> make_u8_data(int N, int D, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    std::vector<std::vector<float>> v(N, std::vector<float>(D));
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d) v[i][d] = static_cast<float>(dist(rng));
    return v;
}

static std::vector<std::vector<float>> make_float_data(int N, int D, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<std::vector<float>> v(N, std::vector<float>(D));
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d) v[i][d] = dist(rng);
    return v;
}

static void test_soa_1bit_tombstones_and_zero_words() {
    SoAGraph g(2);
    uint64_t bq[4] = {1, 2, 3, 4};
    for (int i = 0; i < 200; ++i) g.addNode(bq);
    g.finalizeCSR();
    assert(g.size() == 200);
    assert(g.activeCount() == 200);
    assert(!g.hasTombstones());

    g.removeNode(0);
    g.removeNode(63);
    g.removeNode(64);
    g.removeNode(199);
    g.removeNode(64); // idempotent
    assert(g.hasTombstones());
    assert(g.activeCount() == 196);
    assert(g.isTombstone(0) && g.isTombstone(63) && g.isTombstone(64) && g.isTombstone(199));
    assert(!g.isTombstone(1) && !g.isTombstone(62) && !g.isTombstone(65));

    std::stringstream ss;
    g.serialize(ss);
    SoAGraph g2(0);
    g2.deserialize(ss);
    assert(g2.size() == 200);
    assert(g2.activeCount() == 196);
    assert(g2.hasTombstones());
    assert(g2.isTombstone(0) && g2.isTombstone(63) && g2.isTombstone(64) && g2.isTombstone(199));
    assert(!g2.isTombstone(1));

    // words == 0 roundtrip
    g2.releaseSignMag();
    assert(g2.words() == 0);
    std::stringstream ss0;
    g2.serialize(ss0);
    SoAGraph g0(0);
    g0.deserialize(ss0);
    assert(g0.words() == 0 && g0.size() == 200 && g0.activeCount() == 196);
    g0.rebuild();
    assert(g0.words() == 0 && g0.size() == 196 && !g0.hasTombstones());
    printf("[test_milestone2] 1-bit tombstones + words==0 ok\n");
}

static void test_lazy_rpq_and_raw_fp16_release() {
    const int N = 400, D = 128;
    auto data = make_u8_data(N, D, 42);
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.metric = MetricType::L2;
    prop.max_edges = 24;
    prop.k_clusters = 16;
    prop.n_entry_points = 4;
    prop.n_search_threads = 2;

    ArcFlareIndex idx = qcbtest::buildMTWithProp(data, D, prop, true, 1);
    idx.buildNativeUpper(HnswUpper::NativeParams{8, 64, 42});
    idx.buildSQ4U();

    const std::string dir = "/tmp/af_test_m2_lazy_" + std::to_string(getpid());
    fs::remove_all(dir);
    fs::create_directories(dir);
    idx.save(dir + "/aqindex");
    idx.saveMultiTier(dir);
    idx.saveHnswUpper(dir);
    idx.saveSQ4U(dir);

    auto q_u8 = make_u8_data(10, D, 99);
    auto q_f32 = make_float_data(5, D, 123);
    for (auto& q : q_f32)
        for (float& x : q) x = x * 50.0f + 128.5f; // non-integer float query

    SearchParameters p;
    p.k = 10;
    p.ef = 48;
    p.hnsw_seed = true;
    p.sq4u = true;
    p.beam_mode = BeamMode::SQ4U;
    std::vector<std::vector<SearchResult>> ref_u8, ref_f32;
    {
        SearchContext ctx;
        for (const auto& q : q_u8) ref_u8.push_back(idx.search(q, p, ctx));
        for (const auto& q : q_f32) ref_f32.push_back(idx.search(q, p, ctx));
    }

    // Load with lazy_rpq_store = true + releaseRedundantRawFp16()
    ArcFlareIndex lazy = ArcFlareIndex::load(dir + "/aqindex");
    lazy.loadMultiTier(dir, true);
    lazy.releaseRedundantRawFp16();
    assert(!lazy.hasRoutingPQ());
    assert(lazy.graph_->words() == 0);
    assert(lazy.raw_flat_.empty());
    assert(lazy.hasRawStore());

    {
        SearchContext ctx;
        for (size_t i = 0; i < q_u8.size(); ++i) {
            auto r = lazy.search(q_u8[i], p, ctx);
            assert(r.size() == ref_u8[i].size());
            for (size_t j = 0; j < r.size(); ++j) assert(r[j].id == ref_u8[i][j].id);
        }
        for (size_t i = 0; i < q_f32.size(); ++i) {
            auto r = lazy.search(q_f32[i], p, ctx);
            assert(r.size() == ref_f32[i].size());
            for (size_t j = 0; j < r.size(); ++j) assert(r[j].id == ref_f32[i][j].id);
        }
    }
    // Still lazy after HNSW+SQ4U search
    assert(!lazy.hasRoutingPQ());
    assert(lazy.raw_flat_.empty());

    // Fallback search (hnsw_seed = false) triggers ensureRpqLoaded()
    SearchParameters p_rpq = p;
    p_rpq.hnsw_seed = false;
    {
        SearchContext ctx;
        auto r = lazy.search(q_u8[0], p_rpq, ctx);
        assert(!r.empty());
    }
    assert(lazy.hasRoutingPQ());

    // Dynamic insert when words == 0 and raw_flat_ was released (non-integer float promotes raw_flat_)
    lazy.insert(q_f32[0]);
    assert(lazy.graph_->size() == static_cast<size_t>(N + 1));
    assert(!lazy.raw_flat_.empty());

    fs::remove_all(dir);
    printf("[test_milestone2] lazy RPQ + raw_fp16 release + words==0 insert ok\n");
}

static void test_append_perdim_u8_and_non_wipe() {
    const int N = 300, D = 64;
    auto data = make_float_data(N, D, 777);
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.metric = MetricType::Angular;
    prop.max_edges = 16;
    prop.k_clusters = 8;
    prop.n_entry_points = 4;
    prop.n_search_threads = 2;

    ArcFlareIndex idx = qcbtest::buildMTWithProp(data, D, prop, true, 1);
    idx.buildNativeUpper(HnswUpper::NativeParams{8, 64, 777});

    // Warm up pdsq8 store
    SearchParameters p;
    p.k = 10;
    p.ef = 32;
    p.hnsw_seed = true;
    p.perdim_sq8 = true;
    p.beam_mode = BeamMode::FP16;
    {
        SearchContext ctx;
        (void)idx.search(data[0], p, ctx);
    }
    assert(!idx.raw_pdsq8_codes_.empty());
    const size_t before_sz = idx.raw_pdsq8_codes_.size();
    assert(before_sz == static_cast<size_t>(N) * 64);

    // Dynamic insert on angular index must NOT wipe raw_pdsq8_codes_; it must append!
    auto extra = make_float_data(5, D, 888);
    idx.insert(extra[0]);
    assert(idx.raw_pdsq8_codes_.size() == static_cast<size_t>(N + 1) * 64);

    std::vector<float> extra_flat(4 * D);
    for (int i = 0; i < 4; ++i)
        std::copy(extra[i + 1].begin(), extra[i + 1].end(), extra_flat.data() + static_cast<size_t>(i) * D);
    idx.insertBatch(extra_flat.data(), 4, 2);
    assert(idx.raw_pdsq8_codes_.size() == static_cast<size_t>(N + 5) * 64);
    printf("[test_milestone2] appendRawPerDimU8 + non-wipe ok\n");
}

int main() {
    test_soa_1bit_tombstones_and_zero_words();
    test_lazy_rpq_and_raw_fp16_release();
    test_append_perdim_u8_and_non_wipe();
    return 0;
}
