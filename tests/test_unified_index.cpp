#include "arcflare/ArcFlare.hpp"
#include "arcflare/SRHT.hpp"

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
    cfg.dimension = D;
    cfg.metric = ArcFlare::Metric::L2;
    cfg.m = 16;
    cfg.ef_construction = 100;
    cfg.advanced.n_threads = 2;

    ArcFlare::Index idx(cfg);
    idx.build(data.data(), N);
    assert(idx.size() == N);
    assert(!idx.isBinary());
    assert(idx.resolvedQuantization() == ArcFlare::Quantization::SQ4U);

    ArcFlare::SearchConfig sc;
    sc.k = 10;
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
        cfg.dimension = D;
        cfg.metric = ArcFlare::Metric::Cosine;
        cfg.m = 16;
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
        cfg.metric = ArcFlare::Metric::InnerProduct;
        cfg.m = 16;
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

        // Verify searchPreparedInto, searchBatchPrepared, and repeated IP batches.
        auto sp = idx.resolveSearchParameters(sc);
        ArcFlare::SearchContext ctx;
        std::vector<uint32_t> p_ids(5);
        std::vector<float> p_dists(5);
        idx.searchPreparedInto(data.data() + 3 * D, sp, ctx, p_ids.data(), p_dists.data());
        assert(p_ids[0] == 3);

        std::vector<uint32_t> b_ids(15);
        std::vector<float> b_dists(15);
        idx.searchBatchPrepared(data.data(), 3, sp, 1, b_ids.data(), b_dists.data());
        assert(b_ids[0] == 0 && b_ids[5] == 1 && b_ids[10] == 2);
        idx.searchBatchPrepared(data.data(), 2, sp, 1, b_ids.data(), b_dists.data());
        assert(b_ids[0] == 0 && b_ids[5] == 1);
    }

    // Uint8 L2 + buildOodUint8 + ReorderMode::BFS save/load
    {
        std::vector<uint8_t> u8(static_cast<size_t>(N) * D);
        std::uniform_int_distribution<int> ud(0, 255);
        for (size_t i = 0; i < u8.size(); ++i) u8[i] = static_cast<uint8_t>(ud(rng));
        ArcFlare::Config cfg;
        cfg.dimension = D;
        cfg.metric = ArcFlare::Metric::L2;
        cfg.m = 16;
        cfg.advanced.n_threads = 1;
        cfg.advanced.reorder_mode = ArcFlare::ReorderMode::BFS;
        ArcFlare::Index idx(cfg);
        idx.buildUint8(u8.data(), N);
        assert(idx.size() == N);

        std::vector<float> learn_f32(20 * D);
        std::vector<int32_t> learn_nbrs(20 * 8);
        for (int i = 0; i < 20 * D; ++i) learn_f32[i] = static_cast<float>(u8[i]);
        for (int i = 0; i < 20 * 8; ++i) learn_nbrs[i] = i % N;

        ArcFlare::Index ood_idx(cfg);
        ood_idx.buildOodUint8(u8.data(), N, learn_f32.data(), 20, learn_nbrs.data(), 8);
        assert(ood_idx.size() == N);

        const std::string dir = "/tmp/af_test_unified_u8_bfs";
        fs::remove_all(dir);
        ood_idx.save(dir);
        auto loaded = ArcFlare::Index::load(dir);
        assert(loaded.config().advanced.reorder_mode == ArcFlare::ReorderMode::BFS);
        std::vector<float> q0(D);
        for (int d = 0; d < D; ++d) q0[d] = static_cast<float>(u8[d]);
        ArcFlare::SearchConfig sc;
        sc.k = 5;
        sc.ef = 64;
        auto res = loaded.search(q0.data(), sc);
        assert(!res.empty() && res[0].id == 0);
        fs::remove_all(dir);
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
    cfg.metric = ArcFlare::Metric::Hamming;
    cfg.m = 16;
    cfg.ef_construction = 100;
    cfg.advanced.n_threads = 1;

    ArcFlare::Index idx(cfg);
    idx.buildBinary(data.data(), N);
    assert(idx.isBinary());
    assert(idx.size() == N);

    ArcFlare::SearchConfig sc;
    sc.k = 5;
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

static void test_code_review_regressions() {
    constexpr int N = 400;
    constexpr int D = 64;
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> data(static_cast<size_t>(N) * D);
    for (auto& v : data) v = nd(rng);

    // 1.1 External ID remove + double-remove + nonexistent ID
    {
        ArcFlare::Config cfg;
        cfg.dimension = D;
        cfg.metric = ArcFlare::Metric::L2;
        cfg.m = 16;
        cfg.ef_construction = 100;
        cfg.advanced.reorder = true;
        cfg.advanced.n_threads = 2;

        ArcFlare::Index idx(cfg);
        idx.build(data.data(), N);
        assert(idx.remove(0) == true);
        assert(idx.size() == N - 1);
        assert(idx.remove(0) == false);
        assert(idx.remove(99999) == false);

        ArcFlare::SearchConfig sc;
        sc.k = 10;
        sc.ef = 64;
        auto r0 = idx.search(data.data(), sc);
        for (const auto& r : r0) assert(r.id != 0);
        auto r1 = idx.search(data.data() + D, sc);
        assert(!r1.empty() && r1[0].id == 1);
    }

    // 1.2 Overwrite save removes stale mt_idmap.bin
    {
        const std::string dir = "/tmp/af_test_overwrite_idmap";
        fs::remove_all(dir);
        {
            ArcFlare::Config cfg;
            cfg.dimension = D;
            cfg.metric = ArcFlare::Metric::L2;
            cfg.m = 16;
            cfg.ef_construction = 100;
            cfg.advanced.reorder = true;
            ArcFlare::Index idx(cfg);
            idx.build(data.data(), N);
            idx.save(dir);
        }
        {
            ArcFlare::Config cfg;
            cfg.dimension = D;
            cfg.metric = ArcFlare::Metric::L2;
            cfg.m = 16;
            cfg.ef_construction = 100;
            cfg.advanced.reorder = false;
            ArcFlare::Index idx(cfg);
            idx.build(data.data(), N);
            idx.save(dir);
        }
        auto loaded = ArcFlare::Index::load(dir);
        ArcFlare::SearchConfig sc;
        sc.k = 5;
        sc.ef = 64;
        auto res = loaded.search(data.data(), sc);
        assert(!res.empty() && res[0].id == 0);
        fs::remove_all(dir);
    }

    // 1.3 rebuild() + insert() preserves unique external IDs
    {
        ArcFlare::Config cfg;
        cfg.dimension = D;
        cfg.metric = ArcFlare::Metric::L2;
        cfg.m = 16;
        cfg.ef_construction = 100;
        cfg.advanced.reorder = true;
        ArcFlare::Index idx(cfg);
        idx.build(data.data(), N);
        assert(idx.remove(5));
        idx.rawDense()->rebuild();
        std::vector<float> extra(D, 1.5f);
        uint32_t new_id = idx.insert(extra.data());
        assert(new_id >= N);
        ArcFlare::SearchConfig sc;
        sc.k = 5;
        sc.ef = 64;
        auto r_new = idx.search(extra.data(), sc);
        assert(!r_new.empty() && r_new[0].id == new_id);
        auto r_last = idx.search(data.data() + static_cast<size_t>(N - 1) * D, sc);
        assert(!r_last.empty() && r_last[0].id == N - 1);
    }

    // 1.4 RaBitQ1 & RaBitQ4 dynamic insert + search
    for (auto qmode : {ArcFlare::Quantization::RaBitQ1, ArcFlare::Quantization::RaBitQ4}) {
        ArcFlare::Config cfg;
        cfg.dimension = D;
        cfg.metric = ArcFlare::Metric::L2;
        cfg.m = 16;
        cfg.ef_construction = 100;
        cfg.quantization = qmode;
        ArcFlare::Index idx(cfg);
        idx.build(data.data(), N);
        std::vector<float> extra(D, 2.0f);
        uint32_t nid = idx.insert(extra.data());
        assert(nid == N);
        ArcFlare::SearchConfig sc;
        sc.k = 5;
        sc.ef = 64;
        auto res = idx.search(extra.data(), sc);
        assert(!res.empty());
    }

    // 1.5 Fresh index insert() + search() without build()
    {
        ArcFlare::Config cfg;
        cfg.dimension = D;
        cfg.metric = ArcFlare::Metric::L2;
        ArcFlare::Index idx(cfg);
        uint32_t id0 = idx.insert(data.data());
        assert(id0 == 0);
        ArcFlare::SearchConfig sc;
        sc.k = 5;
        sc.ef = 64;
        auto res = idx.search(data.data(), sc);
        assert(res.size() == 1 && res[0].id == 0);
    }

    // 2.1 MIPS insert() exceeding ip_max_norm_ throws
    {
        ArcFlare::Config cfg;
        cfg.dimension = D;
        cfg.metric = ArcFlare::Metric::InnerProduct;
        ArcFlare::Index idx(cfg);
        std::vector<float> unit(D, 0.0f);
        unit[0] = 1.0f;
        idx.build(unit.data(), 1);
        std::vector<float> big(D, 0.0f);
        big[0] = 2.0f;
        bool threw = false;
        try {
            idx.insert(big.data());
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }

    // 2.3 SQ4U insert() + save() + load() preserves SQ4U
    {
        const std::string dir = "/tmp/af_test_sq4u_insert_reload";
        fs::remove_all(dir);
        ArcFlare::Config cfg;
        cfg.dimension = D;
        cfg.metric = ArcFlare::Metric::L2;
        cfg.m = 16;
        cfg.ef_construction = 100;
        cfg.quantization = ArcFlare::Quantization::SQ4U;
        ArcFlare::Index idx(cfg);
        idx.build(data.data(), N);
        std::vector<float> extra(D, 0.5f);
        idx.insert(extra.data());
        idx.save(dir);
        auto loaded = ArcFlare::Index::load(dir);
        assert(loaded.resolvedQuantization() == ArcFlare::Quantization::SQ4U);
        assert(loaded.size() == N + 1);
        fs::remove_all(dir);
    }

    // 2.5 BinaryIndex post-delete search widens ef when top candidates are deleted
    {
        constexpr int BN = 200;
        constexpr int BITS = 128;
        constexpr int BYTES = BITS / 8;
        std::mt19937 brng(321);
        std::vector<uint8_t> bdata(static_cast<size_t>(BN) * BYTES);
        for (auto& b : bdata) b = static_cast<uint8_t>(brng() & 0xFFu);
        ArcFlare::Config cfg;
        cfg.dimension = BITS;
        cfg.metric = ArcFlare::Metric::Hamming;
        cfg.m = 16;
        cfg.ef_construction = 100;
        ArcFlare::Index idx(cfg);
        idx.buildBinary(bdata.data(), BN);
        ArcFlare::SearchConfig sc;
        sc.k = 10;
        sc.ef = 16;
        auto init_hits = idx.searchBinary(bdata.data(), sc);
        for (const auto& h : init_hits) idx.remove(h.id);
        auto after_hits = idx.searchBinary(bdata.data(), sc);
        assert(after_hits.size() == 10);
        for (const auto& h : after_hits) {
            for (const auto& d : init_hits) assert(h.id != d.id);
        }
    }
}

static void test_ood_bridge_edges() {
    constexpr int N = 600;
    constexpr int N_LEARN = 60;
    constexpr int K_NBRS = 10;
    constexpr int D = 64;
    std::mt19937 rng(2027);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> base(static_cast<size_t>(N) * D);
    for (auto& v : base) v = nd(rng);

    std::vector<float> learn(static_cast<size_t>(N_LEARN) * D);
    for (size_t j = 0; j < N_LEARN; ++j) {
        for (int d = 0; d < D; ++d) learn[j * D + d] = nd(rng) + 1.5f; // OOD shift
    }

    std::vector<int32_t> learn_nbrs(static_cast<size_t>(N_LEARN) * K_NBRS);
    for (size_t j = 0; j < N_LEARN; ++j) {
        std::vector<std::pair<float, int32_t>> dists;
        dists.reserve(N);
        for (int i = 0; i < N; ++i) {
            float s = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float df = learn[j * D + d] - base[static_cast<size_t>(i) * D + d];
                s += df * df;
            }
            dists.emplace_back(s, i);
        }
        std::partial_sort(dists.begin(), dists.begin() + K_NBRS, dists.end());
        for (int r = 0; r < K_NBRS; ++r) learn_nbrs[j * K_NBRS + r] = dists[static_cast<size_t>(r)].second;
    }

    ArcFlare::Config cfg;
    cfg.dimension = D;
    cfg.metric = ArcFlare::Metric::L2;
    cfg.m = 16;
    cfg.ef_construction = 80;
    cfg.advanced.n_threads = 2;
    ArcFlare::Index idx(cfg);
    idx.buildOod(base.data(), N, learn.data(), N_LEARN, learn_nbrs.data(), K_NBRS);
    assert(idx.size() == N);

    ArcFlare::SearchConfig sc;
    sc.k = 10;
    sc.ef = 64;
    size_t hits = 0;
    for (size_t j = 0; j < 20; ++j) {
        auto res = idx.search(learn.data() + j * D, sc);
        assert(res.size() == 10);
        for (const auto& r : res) {
            for (int g = 0; g < 10; ++g) {
                if (static_cast<int32_t>(r.id) == learn_nbrs[j * K_NBRS + g]) {
                    ++hits;
                    break;
                }
            }
        }
    }
    const double recall = static_cast<double>(hits) / 200.0;
    assert(recall >= 0.85);
}

static void test_paley12_srht_orthogonality() {
    assert(!ArcFlare::SRHT::isPaley12Dim(96) && ArcFlare::SRHT::effectiveDim(96) == 128);
    assert(!ArcFlare::SRHT::isPaley12Dim(192) && ArcFlare::SRHT::effectiveDim(192) == 256);
    for (int D : {384, 768, 1536}) {
        assert(ArcFlare::SRHT::isPaley12Dim(D));
        assert(ArcFlare::SRHT::effectiveDim(D) == D);
        ArcFlare::SRHT rot(D, 12345ULL);
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x(D), y(D), z(D), yz(D);
        for (float& v : x) v = nd(rng);
        for (float& v : z) v = nd(rng);
        rot.apply(x.data(), y.data());
        rot.apply(z.data(), yz.data());
        double nx = 0.0, ny = 0.0, ip_in = 0.0, ip_out = 0.0;
        for (int i = 0; i < D; ++i) {
            nx += static_cast<double>(x[i]) * x[i];
            ny += static_cast<double>(y[i]) * y[i];
            ip_in += static_cast<double>(x[i]) * z[i];
            ip_out += static_cast<double>(y[i]) * yz[i];
        }
        assert(std::fabs(nx - ny) <= 1e-3 * nx);
        assert(std::fabs(ip_in - ip_out) <= 1e-3 * nx + 1e-3);
    }
}

int main() {
    test_dense_l2_and_save_load();
    test_cosine_ip_uint8_ood();
    test_unified_hamming();
    test_code_review_regressions();
    test_ood_bridge_edges();
    test_paley12_srht_orthogonality();
    std::cout << "test_unified_index: ALL PASSED\n";
    return 0;
}
