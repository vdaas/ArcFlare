#pragma once
// cmd/sub_config.hpp — arcflare config subcommand
#include "cli_args.hpp"
#include "cli_common.hpp"
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>

inline int run_config(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv);
    if (pa.help || pa.pos.empty()) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out, "Usage: %s <idx_dir> [--json] [-q]\n", argv[0]);
        return pa.help ? 0 : 1;
    }

    const std::string idx_dir = pa.pos[0];

    try {
        if (is_unified_index_dir(idx_dir)) {
            ArcFlare::Index idx = ArcFlare::Index::load(idx_dir);
            if (pa.json) {
                printf("{\"format\":\"unified\",\"dimension\":%d,\"metric\":\"%s\",\"quantization\":\"%s\"}\n",
                       idx.dimension(), metric_name_unified(idx.metric()),
                       quant_name_unified(idx.resolvedQuantization()));
            } else {
                printf("\n=== Index Parameters (%s) ===\n", idx_dir.c_str());
                printf("  format       = unified\n");
                printf("  dimension    = %d\n", idx.dimension());
                printf("  metric       = %s\n", metric_name_unified(idx.metric()));
                printf("  quantization = %s\n", quant_name_unified(idx.resolvedQuantization()));
            }
            return 0;
        }

        if (std::filesystem::exists(idx_dir + "/aqindex")) {
            auto idx = load_index(idx_dir);
            const auto& prop = idx.prop();
            const char* ms = idx.isInnerProduct() ? "inner_product" : (idx.isAngular() ? "angular" : "l2");
            if (pa.json) {
                printf("{\"format\":\"legacy\",\"dimension\":%d,\"metric\":\"%s\",\"max_edges\":%d,"
                       "\"n_entry_points\":%d,\"alpha\":%.3f,\"kappa\":%.3f,\"k_clusters\":%d,"
                       "\"n_cluster_seeds\":%d,\"multi_tier\":%s}\n",
                       prop.dimension, ms, prop.max_edges, prop.n_entry_points, prop.alpha, prop.kappa, prop.k_clusters,
                       prop.n_cluster_seeds, idx.hasMultiTier() ? "true" : "false");
            } else {
                printf("\n=== Index Parameters (%s) ===\n", idx_dir.c_str());
                printf("  dimension       = %d\n", prop.dimension);
                printf("  metric          = %s\n", ms);
                printf("  max_edges       = %d\n", prop.max_edges);
                printf("  n_entry_points  = %d\n", prop.n_entry_points);
                printf("  alpha           = %.3f\n", prop.alpha);
                printf("  kappa           = %.3f\n", prop.kappa);
                printf("  k_clusters      = %d\n", prop.k_clusters);
                printf("  n_cluster_seeds = %d\n", prop.n_cluster_seeds);
                printf("  multi_tier      = %s\n", idx.hasMultiTier() ? "yes" : "no");
            }
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] failed to load index: %s\n", e.what());
        return 1;
    }

    return 0;
}
