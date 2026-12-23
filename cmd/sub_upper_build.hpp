#pragma once
// cmd/sub_upper_build.hpp — arcflare upper-build subcommand (D7 / system U)
#include "cli_common.hpp"
#include <cstdio>
#include <exception>
#include <string>

// Builds the native HNSW upper layers (no hnswlib) from an existing index and writes ONLY <out_dir>/mt_hnsw_upper.bin,
// so <out_dir> may be a directory of symlinks to a read-only index. Opt-in at search time via bench --hnsw-seed=1.
inline int run_upper_build(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
                "Usage: %s <idx_dir> [out_dir=<idx_dir>] [--m=32] [--efc=200] [--seed=42]\n"
                "  Writes <out_dir>/mt_hnsw_upper.bin (replaces a grafted hierarchy; insert()/remove() maintain it).\n",
                argv[0]);
        return 1;
    }
    const std::string idx_dir = argv[1];
    std::string out_dir = idx_dir;
    ArcFlare::HnswUpper::NativeParams p;
    try {
        for (int i = 2; i < argc; ++i) {
            std::string a(argv[i]);
            if (a.rfind("--m=", 0) == 0)
                p.M = static_cast<uint32_t>(parse_int_arg(a.substr(4), "m"));
            else if (a.rfind("--efc=", 0) == 0)
                p.ef_construction = static_cast<uint32_t>(parse_int_arg(a.substr(6), "efc"));
            else if (a.rfind("--seed=", 0) == 0)
                p.seed = static_cast<uint64_t>(parse_int_arg(a.substr(7), "seed"));
            else if (out_dir == idx_dir)
                out_dir = a;
            else
                throw std::invalid_argument("unexpected argument: " + a);
        }
        auto idx = ArcFlare::ArcFlareIndex::load(idx_dir + "/aqindex");
        idx.loadMultiTier(idx_dir);
        double t0 = now_sec();
        const size_t n_up = idx.buildNativeUpper(p);
        fprintf(stderr, "  buildNativeUpper done in %.2fs  upper_nodes=%zu maxlevel=%d M=%u efc=%u seed=%llu\n",
                now_sec() - t0, n_up, idx.hnswUpper().maxlevel, p.M, p.ef_construction, (unsigned long long)p.seed);
        idx.saveHnswUpper(out_dir);
        fprintf(stderr, "[upper-build] wrote %s/mt_hnsw_upper.bin\n", out_dir.c_str());
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] upper-build: %s\n", e.what());
        return 1;
    }
    return 0;
}
