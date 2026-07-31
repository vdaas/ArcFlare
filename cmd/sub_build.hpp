#pragma once
// cmd/sub_build.hpp — arcflare build subcommand
#include "common.hpp"
#include <cstdio>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

inline int run_build(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: %s <idx_dir>"
            " [k_clusters=256] [alpha=1.2] [reorder=gorder] [n_threads=0]\n"
            "  reorder: gorder | bfs | rcm | none\n"
            "  Loads graph from <idx_dir>/aqindex, builds multi-tier ADC,\n"
            "  optionally reorders for cache locality, saves both.\n"
            "  Note: 'build' remaps internal IDs. Existing IDs from get-object/remove/update are invalidated.\n",
            argv[0]);
        return 1;
    }

    const char* idx_dir = argv[1];
    int   k_clusters    = 256;
    float alpha         = 1.2f;
    std::string reorder_str = "gorder";
    int   n_threads     = 0;

    try {
        if (argc > 2) k_clusters    = std::stoi(argv[2]);
        if (argc > 3) alpha         = std::stof(argv[3]);
        if (argc > 4) reorder_str   = argv[4];
        if (argc > 5) n_threads     = std::stoi(argv[5]);
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] invalid argument: %s\n", e.what());
        return 1;
    }

#ifdef _OPENMP
    if (n_threads <= 0) n_threads = omp_get_max_threads();
    omp_set_num_threads(n_threads);
#else
    n_threads = 1;
#endif

    fprintf(stderr, "[Load] graph from %s/aqindex...\n", idx_dir);
    ArcFlare::ArcFlareIndex idx =
        ArcFlare::ArcFlareIndex::load(std::string(idx_dir) + "/aqindex");

    if (k_clusters > 0) idx.prop().k_clusters = k_clusters;
    idx.prop().alpha = alpha;

    fprintf(stderr, "[buildMultiTier] k_clusters=%d  alpha=%.2f  threads=%d...\n",
            idx.prop().k_clusters, idx.prop().alpha, n_threads);
    double t0 = now_sec();
    idx.buildMultiTier();
    fprintf(stderr, "  buildMultiTier done in %.2fs\n", now_sec() - t0);

    if (reorder_str != "none") {
        ArcFlare::ArcFlareIndex::ReorderMode rmode =
            ArcFlare::ArcFlareIndex::ReorderMode::GORDER;
        if (reorder_str == "bfs") rmode = ArcFlare::ArcFlareIndex::ReorderMode::BFS;
        else if (reorder_str == "rcm") rmode = ArcFlare::ArcFlareIndex::ReorderMode::RCM;
        fprintf(stderr, "[reorderForLocality] mode=%s...\n", reorder_str.c_str());
        t0 = now_sec();
        idx.reorderForLocality(rmode);
        fprintf(stderr, "  reorder done in %.2fs\n", now_sec() - t0);
    }

    fprintf(stderr, "[Save] graph + multi-tier -> %s\n", idx_dir);
    t0 = now_sec();
    idx.save(std::string(idx_dir) + "/aqindex");
    idx.saveMultiTier(idx_dir);
    fprintf(stderr, "  Save done in %.2fs\n", now_sec() - t0);
    return 0;
}
