#pragma once
// cmd/sub_hnsw_build.hpp — arcflare hnsw-build subcommand
#include "arcflare/HnswBuild.hpp"
#include "cli_common.hpp"
#include <cstdio>
#include <string>

inline int run_hnsw_build(int argc, char** argv) {
    if (argc < 2 || std::string_view(argv[1]) == "-h" || std::string_view(argv[1]) == "--help") {
        const bool is_help =
            (argc >= 2 && (std::string_view(argv[1]) == "-h" || std::string_view(argv[1]) == "--help"));
        fprintf(is_help ? stdout : stderr,
                "Usage: %s <idx_dir> [M=32] [ef_construction=200] [reorder=none] [n_threads=0] [seed=42] [--alpha=1.0] "
                "[--keep-pruned=0] [--m0=0] [--upper-m=0]\n"
                "  Loads <idx_dir>/aqindex + multi-tier files, builds a native HNSW graph (level 0 + upper\n"
                "  layers for --hnsw-seed) from the stored vectors, optionally reorders (gorder|bfs|none)\n"
                "  and saves in place. Replaces the graph edges: run it before 'sq4u-build'.\n"
                "  Note: reordering remaps internal IDs.\n",
                argv[0]);
        return is_help ? 0 : 1;
    }
    const char* idx_dir = argv[1];
    ArcFlare::HnswBuildParams bp;
    std::string reorder_str = "none";
    try {
        int pos = 0;
        for (int i = 2; i < argc; ++i) {
            const std::string a(argv[i]);
            if (a.rfind("--alpha=", 0) == 0) {
                bp.alpha = parse_float_arg(a.substr(8), "alpha");
            } else if (a.rfind("--keep-pruned=", 0) == 0) {
                bp.keep_pruned = (parse_int_arg(a.substr(14), "keep-pruned") != 0);
            } else if (a.rfind("--m0=", 0) == 0) {
                bp.M0 = parse_int_arg(a.substr(5), "m0");
            } else if (a.rfind("--upper-m=", 0) == 0) {
                bp.M_upper = parse_int_arg(a.substr(10), "upper-m");
            } else {
                if (pos == 0)
                    bp.M = parse_int_arg(a, "M");
                else if (pos == 1)
                    bp.ef_construction = parse_int_arg(a, "ef_construction");
                else if (pos == 2)
                    reorder_str = a;
                else if (pos == 3)
                    bp.n_threads = parse_int_arg(a, "n_threads");
                else if (pos == 4)
                    bp.seed = static_cast<uint64_t>(parse_int_arg(a, "seed"));
                ++pos;
            }
        }
        if (bp.M < 2) throw std::invalid_argument("M must be >= 2");
        if (bp.ef_construction < 1) throw std::invalid_argument("ef_construction must be >= 1");
        if (!(bp.alpha >= 1.0f)) throw std::invalid_argument("alpha must be >= 1.0");
        if (bp.M0 < 0) throw std::invalid_argument("m0 must be >= 0");
        if (bp.M_upper < 0) throw std::invalid_argument("upper-m must be >= 0");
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
