#include "arcflare/ArcFlare.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

namespace fs = std::filesystem;

static void test_dense_l2_and_save_load() {
    constexpr int N = 400;
    constexpr int D = 64;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> data(static_cast<size_t>(N) * D);
    for (auto& v : data) v = nd(rng);

    ArcFlare::Config cfg;
    cfg.dimension       = D;
    cfg.metric          = ArcFlare::Metric::L2;
    cfg.m               = 16;
    cfg.ef_construction = 100;
    cfg.advanced.n_threads = 2;

    ArcFlare::Index idx(cfg);
    idx.build(data.data(), N);
    assert(idx.size() == N);
    assert(!idx.isBinary());
    assert(idx.resolvedQuantization() == ArcFlare::Quantization::SQ4U);

    ArcFlare::SearchConfig sc;
    sc.k  = 10;
    sc.ef = 64;
    auto res = idx.search(data.data(), sc);
    assert(res.size() == 10);
    assert(res[0].id == 0);

    // Zero-alloc searchInto + searchBatch
    ArcFlare::SearchContext ctx;
    std::vector<uint32_t> out_ids(10);
    std::vector<float> out_dists(10);
    idx.searchInto(data.data(), sc, ctx, out_ids.data(), out_dists.data());
    assert(out_ids[0] == 0);

    std::vector<uint32_t> b_ids(20);
    std::vector<float> b_dists(20);
    idx.searchBatch(data.data(), 2, sc, b_ids.data(), b_dists.data());
    assert(b_ids[0] == 0);
    assert(b_ids[10] == 1);

    // Dynamic insert + remove
    std::vector<float> extra(D, 0.25f);
    uint32_t new_id = idx.insert(extra.data());
    assert(new_id == N);
    assert(idx.size() == N + 1);
    assert(idx.remove(new_id));

    // Save + load roundtrip
    const std::string dir = "/tmp/af_test_unified_dense";
    fs::remove_all(dir);
    idx.save(dir);
    auto loaded = ArcFlare::Index::load(dir);
    assert(loaded.dimension() == D);
    assert(loaded.metric() == ArcFlare::Metric::L2);
    auto res2 = loaded.search(data.data(), sc);
    assert(!res2.empty() && res2[0].id == 0);
    fs::remove_all(dir);
}

static void test_cosine_ip_uint8_ood() {
    constexpr int N = 350;
    constexpr int D = 48;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> data(static_cast<size_t>(N) * D);
    for (int i = 0; i < N; ++i) {
        float s = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = nd(rng);
            data[static_cast<size_t>(i) * D + d] = v;
            s += v * v;
        }
        float inv = 1.0f / std::sqrt(s);
        for (int d = 0; d < D; ++d) data[static_cast<size_t>(i) * D + d] *= inv;
    }

    // Cosine + PerDimSQ8
    {
        ArcFlare::Config cfg;
        cfg.dimension    = D;
        cfg.metric       = ArcFlare::Metric::Cosine;
        cfg.m            = 16;
        cfg.quantization = ArcFlare::Quantization::PerDimSQ8;
        cfg.advanced.n_threads = 1;
        ArcFlare::Index idx(cfg);
        idx.build(data.data(), N);
        ArcFlare::SearchConfig sc;
        sc.k = 5;
        sc.ef = 64;
        auto res = idx.search(data.data() + 3 * D, sc);
        assert(!res.empty() && res[0].id == 3);
    }

    // InnerProduct (automatic spherical transform) + OOD
    {
        ArcFlare::Config cfg;
        cfg.dimension = D;
        cfg.metric    = ArcFlare::Metric::InnerProduct;
        cfg.m         = 16;
        cfg.advanced.n_threads = 1;
        ArcFlare::Index idx(cfg);

        std::vector<int32_t> learn_nbrs(20 * 8);
        for (int i = 0; i < 20 * 8; ++i) learn_nbrs[i] = i % N;
        idx.buildOod(data.data(), N, data.data(), 20, learn_nbrs.data(), 8);

        ArcFlare::SearchConfig sc;
        sc.k = 5;
        sc.ef = 64;
        auto res = idx.search(data.data() + 5 * D, sc);
        assert(!res.empty() && res[0].id == 5);
    }

    // Uint8 L2
    {
        std::vector<uint8_t> u8(static_cast<size_t>(N) * D);
        for (size_t i = 0; i < u8.size(); ++i) u8[i] = static_cast<uint8_t>(i % 251);
        ArcFlare::Config cfg;
        cfg.dimension = D;
        cfg.metric    = ArcFlare::Metric::L2;
        cfg.m         = 16;
        cfg.advanced.n_threads = 1;
        ArcFlare::Index idx(cfg);
        idx.buildUint8(u8.data(), N);
        assert(idx.size() == N);
    }
}

static void test_unified_hamming() {
    constexpr int N = 300;
    constexpr int BITS = 256;
    constexpr int BYTES = BITS / 8;
    std::mt19937 rng(99);

    std::vector<uint8_t> data(static_cast<size_t>(N) * BYTES);
    for (auto& b : data) b = static_cast<uint8_t>(rng() & 0xFFu);

    ArcFlare::Config cfg;
    cfg.dimension = BITS;
    cfg.metric    = ArcFlare::Metric::Hamming;
    cfg.m         = 16;
    cfg.ef_construction = 100;
    cfg.advanced.n_threads = 1;

    ArcFlare::Index idx(cfg);
    idx.buildBinary(data.data(), N);
    assert(idx.isBinary());
    assert(idx.size() == N);

    ArcFlare::SearchConfig sc;
    sc.k  = 5;
    sc.ef = 64;
    auto res = idx.searchBinary(data.data() + 7 * BYTES, sc);
    assert(res.size() == 5);
    assert(res[0].id == 7);
    assert(res[0].distance == 0.0f);

    std::vector<int64_t> b_ids(10);
    std::vector<uint32_t> b_dists(10);
    idx.searchBinaryBatch(data.data(), 2, sc, b_ids.data(), b_dists.data());
    assert(b_ids[0] == 0 && b_dists[0] == 0);
    assert(b_ids[5] == 1 && b_dists[5] == 0);

    const std::string dir = "/tmp/af_test_unified_bin";
    fs::remove_all(dir);
    idx.save(dir);
    auto loaded = ArcFlare::Index::load(dir);
    assert(loaded.isBinary());
    assert(loaded.dimension() == BITS);
    auto res2 = loaded.searchBinary(data.data() + 7 * BYTES, sc);
    assert(!res2.empty() && res2[0].id == 7);
    fs::remove_all(dir);
}

int main() {
    test_dense_l2_and_save_load();
    test_cosine_ip_uint8_ood();
    test_unified_hamming();
    std::cout << "test_unified_index: ALL PASSED\n";
    return 0;
}
