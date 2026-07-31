#pragma once
// cmd/sub_info.hpp — arcflare info subcommand
#include "common.hpp"
#include <cstdio>
#include <filesystem>
#include <string>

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
    printf("Metric      : %s\n", idx.isAngular() ? "angular" : "l2");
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
