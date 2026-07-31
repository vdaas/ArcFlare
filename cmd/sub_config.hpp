#pragma once
// cmd/sub_config.hpp — arcflare config subcommand
#include "common.hpp"
#include <cstdio>
#include <optional>
#include <string>

inline int run_config(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <idx_dir>\n", argv[0]);
        return 1;
    }

    const char* idx_dir = argv[1];

    printf("=== ArcFlare Build-time Flags ===\n");
#ifdef AF_BATCH_ROUTING
    printf("  AF_BATCH_ROUTING    = ON\n");
#else
    printf("  AF_BATCH_ROUTING    = OFF\n");
#endif
#ifdef AF_DIST_LUT
    printf("  AF_DIST_LUT         = ON\n");
#else
    printf("  AF_DIST_LUT         = OFF\n");
#endif
#ifdef AF_FP16_BEAM
    printf("  AF_FP16_BEAM        = ON\n");
#else
    printf("  AF_FP16_BEAM        = OFF\n");
#endif
#ifdef AF_SQ4
    printf("  AF_SQ4              = ON\n");
#else
    printf("  AF_SQ4              = OFF\n");
#endif
#ifdef AF_SQ8
    printf("  AF_SQ8              = ON\n");
#else
    printf("  AF_SQ8              = OFF\n");
#endif
#ifdef AF_SQ2
    printf("  AF_SQ2              = ON\n");
#else
    printf("  AF_SQ2              = OFF\n");
#endif
#ifdef AF_BAPQ
    printf("  AF_BAPQ             = ON\n");
#else
    printf("  AF_BAPQ             = OFF\n");
#endif
#ifdef AF_SAQ
    printf("  AF_SAQ              = ON\n");
#else
    printf("  AF_SAQ              = OFF\n");
#endif

    if (std::filesystem::exists(std::string(idx_dir) + "/aqindex")) {
        std::optional<ArcFlare::ArcFlareIndex> idx_opt;
        try {
            idx_opt.emplace(load_index(idx_dir));
        } catch (const std::exception& e) {
            fprintf(stderr, "[Error] failed to load index: %s\n", e.what());
            return 1;
        }
        auto& idx = *idx_opt;
        const auto& prop = idx.prop();
        printf("\n=== Index Parameters (%s) ===\n", idx_dir);
        printf("  dimension       = %d\n", prop.dimension);
        printf("  metric          = %s\n", idx.isAngular() ? "angular" : "l2");
        printf("  max_edges       = %d\n", prop.max_edges);
        printf("  n_entry_points  = %d\n", prop.n_entry_points);
        printf("  alpha           = %.3f\n", prop.alpha);
        printf("  kappa           = %.3f\n", prop.kappa);
        printf("  gamma_enq       = %.3f\n", prop.gamma_enq);
        printf("  gamma_term      = %.3f\n", prop.gamma_term);
        printf("  k_prime_factor  = %.3f\n", prop.k_prime_factor);
        printf("  k_clusters      = %d\n", prop.k_clusters);
        printf("  n_cluster_seeds = %d\n", prop.n_cluster_seeds);
        printf("  seeds_per_cluster = %d\n", prop.seeds_per_cluster);
        printf("  multi_tier      = %s\n", idx.hasMultiTier() ? "yes" : "no");
        printf("  routing_pq_m    = %d\n", idx.routingPQM());
    }

    return 0;
}
