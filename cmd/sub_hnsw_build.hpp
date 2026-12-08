#pragma once
// cmd/sub_hnsw_build.hpp — arcflare hnsw-build subcommand
#include "arcflare/HnswBuild.hpp"
#include "cli_common.hpp"
#include <cstdio>
#include <string>

inline int run_hnsw_build(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: %s <idx_dir> [M=32] [ef_construction=200] [reorder=none] [n_threads=0] [seed=42]\n"
            "  Loads <idx_dir>/aqindex + multi-tier files, builds a native HNSW graph (level 0 + upper\n"
            "  layers for --hnsw-seed) from the stored vectors, optionally reorders (gorder|bfs|rcm|none)\n"
            "  and saves in place. Replaces the graph edges: run it before 'sq4u-build'.\n"
            "  Note: reordering remaps internal IDs.\n",
            argv[0]);
        return 1;
    }
    const char* idx_dir = argv[1];
    ArcFlare::HnswBuildParams bp;
    std::string reorder_str = "none";
    try {
        if (argc > 2) bp.M               = parse_int_arg(argv[2], "M");
        if (argc > 3) bp.ef_construction = parse_int_arg(argv[3], "ef_construction");
        if (argc > 4) reorder_str        = argv[4];
        if (argc > 5) bp.n_threads       = parse_int_arg(argv[5], "n_threads");
        if (argc > 6) bp.seed            = static_cast<uint64_t>(parse_int_arg(argv[6], "seed"));
        if (bp.M < 2) throw std::invalid_argument("M must be >= 2");
        if (bp.ef_construction < 1) throw std::invalid_argument("ef_construction must be >= 1");
        const auto rmode = parse_reorder_mode(reorder_str);

        auto idx = ArcFlare::ArcFlareIndex::load(std::string(idx_dir) + "/aqindex");
        idx.loadMultiTier(idx_dir);
        const double t0 = now_sec();
        ArcFlare::buildHnswGraph(idx, bp);
        if (rmode) {
            fprintf(stderr, "[hnsw-build] reorderForLocality mode=%s...\n", reorder_str.c_str());
            idx.reorderForLocality(*rmode);
        }
        fprintf(stderr, "[hnsw-build] total %.2fs\n", now_sec() - t0);
        save_index_dir(idx, idx_dir);
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] %s\n", e.what());
        return 1;
    }
    return 0;
}
