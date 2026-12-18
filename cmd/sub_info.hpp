#pragma once
// cmd/sub_info.hpp — arcflare info subcommand
#include "cli_common.hpp"
#include <cstdio>
#include <filesystem>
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
           idx.isInnerProduct() ? "inner_product" : (idx.isAngular() ? "angular" : "l2"),
           mt_ok ? "yes" : "no");
    return 0;
}

inline int run_info(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: %s <idx_dir>\n"
            "  Displays index metadata (size, dimension, multi-tier state, file sizes).\n"
            "  Note: internal IDs change after 'arcflare build'.\n",
            argv[0]);
        return 1;
    }

    const char* idx_dir = argv[1];
    const std::string graph_path = std::string(idx_dir) + "/aqindex";

    if (!std::filesystem::exists(graph_path)) {
        fprintf(stderr, "[Error] %s not found\n", graph_path.c_str());
        return 1;
    }

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = load_index(idx_dir);
    const auto& prop = idx.prop();

    printf("=== ArcFlare Index Info ===\n");
    printf("Path        : %s\n", idx_dir);
    printf("N (size)    : %zu\n", idx.size());
    printf("Dimension   : %d\n", idx.dim());
    printf("Metric      : %s\n", idx.isInnerProduct() ? "inner_product" : (idx.isAngular() ? "angular" : "l2"));
    printf("max_edges   : %d\n", prop.max_edges);
    printf("n_entry_pts : %d\n", prop.n_entry_points);
    printf("k_clusters  : %d\n", prop.k_clusters);
    printf("alpha       : %.3f\n", prop.alpha);
    printf("multi_tier  : %s\n", idx.hasMultiTier() ? "yes" : "no");

    // File sizes
    namespace fs = std::filesystem;
    auto show_size = [](const std::string& p) {
        if (fs::exists(p))
            printf("  %-30s  %.1f MB\n", p.c_str(),
                   (double)fs::file_size(p) / (1024.0 * 1024.0));
    };
    printf("Files:\n");
    show_size(graph_path);
    try {
        for (const auto& entry : fs::directory_iterator(idx_dir)) {
            const std::string ep = entry.path().string();
            if (ep != graph_path && fs::is_regular_file(ep))
                show_size(ep);
        }
    } catch (const fs::filesystem_error& e) {
        fprintf(stderr, "[Warning] directory scan failed: %s\n", e.what());
    }

    return 0;
}
