#pragma once
// cmd/sub_config.hpp — arcflare config subcommand
#include "cli_common.hpp"
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>

inline int run_config(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <idx_dir>\n", argv[0]);
        return 1;
    }

    const char* idx_dir = argv[1];

    if (std::filesystem::exists(std::string(idx_dir) + "/aqindex")) {
        try {
            auto idx = load_index(idx_dir);
            const auto& prop = idx.prop();
            printf("\n=== Index Parameters (%s) ===\n", idx_dir);
            printf("  dimension       = %d\n", prop.dimension);
            printf("  metric          = %s\n",
                   idx.isInnerProduct() ? "inner_product" : (idx.isAngular() ? "angular" : "l2"));
            printf("  max_edges       = %d\n", prop.max_edges);
            printf("  n_entry_points  = %d\n", prop.n_entry_points);
            printf("  alpha           = %.3f\n", prop.alpha);
            printf("  kappa           = %.3f\n", prop.kappa);
            printf("  k_clusters      = %d\n", prop.k_clusters);
            printf("  n_cluster_seeds = %d\n", prop.n_cluster_seeds);
            printf("  multi_tier      = %s\n", idx.hasMultiTier() ? "yes" : "no");
            printf("  routing_pq_m    = %d\n", idx.routingPQM());
        } catch (const std::exception& e) {
            fprintf(stderr, "[Error] failed to load index: %s\n", e.what());
            return 1;
        }
    }

    return 0;
}
