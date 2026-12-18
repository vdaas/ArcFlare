#include "arcflare_c.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <vector>

namespace fs = std::filesystem;

int main() {
    // 1. Dense L2 unified C API + save/load
    {
        constexpr int N = 300;
        constexpr int D = 32;
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> data(static_cast<size_t>(N) * D);
        for (auto& v : data) v = nd(rng);

        ArcFlare_Config cfg = arcflare_config_default(D, ARCFLARE_METRIC_L2);
        cfg.m = 16;
        cfg.ef_construction = 100;
        cfg.advanced.n_threads = 1;

        ArcFlare_Index* idx = arcflare_create(&cfg);
        assert(idx != nullptr);
        assert(arcflare_build_f32(idx, data.data(), N) == 0);
        assert(arcflare_size(idx) == N);
        assert(arcflare_dim(idx) == D);

        ArcFlare_SearchConfig sc = arcflare_search_config_default(5, 64);
        std::vector<ArcFlare_SearchResult> out(5);
        int got = arcflare_query(idx, data.data(), &sc, out.data());
        assert(got == 5 && out[0].id == 0);

        std::vector<ArcFlare_SearchResult> bout(10);
        assert(arcflare_query_batch(idx, data.data(), 2, &sc, bout.data()) == 0);
        assert(bout[0].id == 0 && bout[5].id == 1);

        const std::string dir = "/tmp/af_c_unified_dense";
        fs::remove_all(dir);
        assert(arcflare_save(idx, dir.c_str()) == 0);
        arcflare_free(idx);

        ArcFlare_Index* loaded = nullptr;
        assert(arcflare_load(&loaded, dir.c_str()) == 0);
        assert(loaded != nullptr && arcflare_size(loaded) == N);
        got = arcflare_query(loaded, data.data(), &sc, out.data());
        assert(got == 5 && out[0].id == 0);

        uint32_t f_ids[5];
        float f_dists[5];
        assert(arcflare_query_flat(loaded, data.data(), &sc, f_ids, f_dists) == 0);
        assert(f_ids[0] == 0);

        uint32_t fb_ids[10];
        float fb_dists[10];
        assert(arcflare_query_batch_flat(loaded, data.data(), 2, &sc, fb_ids, fb_dists) == 0);
        assert(fb_ids[0] == 0 && fb_ids[5] == 1);

        arcflare_free(loaded);
        fs::remove_all(dir);
    }

    // 2. Unified Hamming C API
    {
        constexpr int N = 250;
        constexpr int BITS = 128;
        constexpr int BYTES = BITS / 8;
        std::mt19937 rng(7);
        std::vector<uint8_t> data(static_cast<size_t>(N) * BYTES);
        for (auto& b : data) b = static_cast<uint8_t>(rng() & 0xFFu);

        ArcFlare_Config cfg = arcflare_config_default(BITS, ARCFLARE_METRIC_HAMMING);
        cfg.m = 16;
        cfg.ef_construction = 100;
        cfg.advanced.n_threads = 1;

        ArcFlare_Index* idx = arcflare_create(&cfg);
        assert(idx != nullptr);
        assert(arcflare_build_binary(idx, data.data(), N) == 0);
        assert(arcflare_size(idx) == N);

        ArcFlare_SearchConfig sc = arcflare_search_config_default(5, 64);
        std::vector<ArcFlare_SearchResult> out(5);
        int got = arcflare_query_binary(idx, data.data() + 3 * BYTES, &sc, out.data());
        assert(got == 5 && out[0].id == 3 && out[0].distance == 0.0f);

        std::vector<ArcFlare_SearchResult> bout(10);
        assert(arcflare_query_binary_batch(idx, data.data(), 2, &sc, bout.data()) == 0);
        assert(bout[0].id == 0 && bout[5].id == 1);

        int64_t hb_ids[5];
        uint32_t hb_dists[5];
        assert(arcflare_query_binary_flat(idx, data.data() + 3 * BYTES, &sc, hb_ids, hb_dists) == 0);
        assert(hb_ids[0] == 3 && hb_dists[0] == 0);

        int64_t hbb_ids[10];
        assert(arcflare_query_binary_batch_flat(idx, data.data(), 2, &sc, hbb_ids, nullptr) == 0);
        assert(hbb_ids[0] == 0 && hbb_ids[5] == 1);

        arcflare_free(idx);
    }

    // 3. Uint8 OOD + ARCFLARE_REORDER_BFS
    {
        constexpr int N = 250;
        constexpr int D = 32;
        std::vector<uint8_t> u8(static_cast<size_t>(N) * D);
        for (size_t i = 0; i < u8.size(); ++i) u8[i] = static_cast<uint8_t>(i % 251);
        std::vector<float> learn(20 * D);
        for (int i = 0; i < 20 * D; ++i) learn[i] = static_cast<float>(u8[i]);
        std::vector<int32_t> nbrs(20 * 4);
        for (int i = 0; i < 20 * 4; ++i) nbrs[i] = i % N;

        ArcFlare_Config cfg = arcflare_config_default(D, ARCFLARE_METRIC_L2);
        cfg.m = 16;
        cfg.ef_construction = 80;
        cfg.advanced.n_threads = 1;
        cfg.advanced.reorder_mode = ARCFLARE_REORDER_BFS;

        ArcFlare_Index* idx = arcflare_create(&cfg);
        assert(idx != nullptr);
        assert(arcflare_build_ood_u8(idx, u8.data(), N, learn.data(), 20, nbrs.data(), 4) == 0);
        assert(arcflare_size(idx) == N);

        std::vector<float> q0(D);
        for (int d = 0; d < D; ++d) q0[d] = static_cast<float>(u8[d]);
        ArcFlare_SearchConfig sc = arcflare_search_config_default(5, 64);
        ArcFlare_SearchResult out[5];
        int got = arcflare_query(idx, q0.data(), &sc, out);
        assert(got == 5 && out[0].id == 0);
        arcflare_free(idx);
    }

    std::printf("test_c_unified_api: ALL PASSED\n");
    return 0;
}
