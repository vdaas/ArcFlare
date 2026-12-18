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
        assert(arcflare_save_unified(idx, dir.c_str()) == 0);
        arcflare_free(idx);

        ArcFlare_Index* loaded = nullptr;
        assert(arcflare_load_unified(&loaded, dir.c_str()) == 0);
        assert(loaded != nullptr && arcflare_size(loaded) == N);
        got = arcflare_query(loaded, data.data(), &sc, out.data());
        assert(got == 5 && out[0].id == 0);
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

        arcflare_free(idx);
    }

    std::printf("test_c_unified_api: ALL PASSED\n");
    return 0;
}
