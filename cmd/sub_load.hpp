#pragma once
// cmd/sub_load.hpp — arcflare load subcommand (verify + inspect)
#include "common.hpp"
#include <cstdio>
#include <string>

inline int run_load(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: %s <idx_dir>\n"
            "  Loads and verifies the index at <idx_dir>.\n"
            "  Reports graph size, whether multi-tier was loaded, and basic stats.\n",
            argv[0]);
        return 1;
    }

    const char* idx_dir = argv[1];
    const std::string graph_path = std::string(idx_dir) + "/aqindex";

    if (!std::filesystem::exists(graph_path)) {
        fprintf(stderr, "[Error] %s not found\n", graph_path.c_str());
        return 1;
    }

    fprintf(stderr, "[Load] graph from %s...\n", graph_path.c_str());
    double t0 = now_sec();
    ArcFlare::ArcFlareIndex idx = ArcFlare::ArcFlareIndex::load(graph_path);
    fprintf(stderr, "  graph loaded  N=%zu  D=%d  (%.2fs)\n",
            idx.size(), idx.dim(), now_sec() - t0);

    bool mt_ok = false;
    t0 = now_sec();
    try {
        idx.loadMultiTier(idx_dir);
        mt_ok = true;
        fprintf(stderr, "  multi-tier loaded  routing_pq_m=%d  (%.2fs)\n",
                idx.routingPQM(), now_sec() - t0);
    } catch (const std::exception& e) {
        fprintf(stderr, "  multi-tier not found (%s)\n", e.what());
    }

    printf("[OK] index loaded\n");
    printf("  N=%zu  D=%d  metric=%s  multi_tier=%s\n",
           idx.size(), idx.dim(),
           idx.isAngular() ? "angular" : "l2",
           mt_ok ? "yes" : "no");
    return 0;
}
