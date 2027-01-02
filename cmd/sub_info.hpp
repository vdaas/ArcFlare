#pragma once
// cmd/sub_info.hpp — arcflare load & info subcommands (Unified + legacy auto-detect)
#include "cli_args.hpp"
#include "cli_common.hpp"
#include <cstdio>
#include <filesystem>
#include <string>

inline int run_load(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv);
    if (pa.help || pa.pos.empty()) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <idx_dir> [--json] [-q]\n"
                "  Loads and verifies the index at <idx_dir> (auto-detects Unified or legacy format).\n",
                argv[0]);
        return pa.help ? 0 : 1;
    }
    const std::string idx_dir = pa.pos[0];
    if (is_unified_index_dir(idx_dir)) {
        double t0 = now_sec();
        ArcFlare::Index idx = ArcFlare::Index::load(idx_dir);
        const double dt = now_sec() - t0;
        cli_log("  unified index loaded  N=%zu  D=%d  (%.2fs)\n", idx.size(), idx.dimension(), dt);
        if (pa.json) {
            printf("{\"ok\":true,\"format\":\"unified\",\"size\":%zu,\"dimension\":%d,\"metric\":\"%s\","
                   "\"quantization\":\"%s\"}\n",
                   idx.size(), idx.dimension(), metric_name_unified(idx.metric()),
                   quant_name_unified(idx.resolvedQuantization()));
        } else {
            printf("[OK] index loaded\n");
            printf("  N=%zu  D=%d  metric=%s  format=unified  quant=%s\n", idx.size(), idx.dimension(),
                   metric_name_unified(idx.metric()), quant_name_unified(idx.resolvedQuantization()));
        }
        return 0;
    }
    const std::string graph_path = idx_dir + "/aqindex";
    if (!std::filesystem::exists(graph_path)) {
        fprintf(stderr, "[Error] %s not found\n", graph_path.c_str());
        return 1;
    }
    cli_log("[Load] graph from %s...\n", graph_path.c_str());
    double t0 = now_sec();
    ArcFlare::ArcFlareIndex idx = ArcFlare::ArcFlareIndex::load(graph_path);
    cli_log("  graph loaded  N=%zu  D=%d  (%.2fs)\n", idx.size(), idx.dim(), now_sec() - t0);
    bool mt_ok = false;
    t0 = now_sec();
    try {
        idx.loadMultiTier(idx_dir);
        mt_ok = true;
        cli_log("  multi-tier loaded  (%.2fs)\n", now_sec() - t0);
    } catch (const std::exception& e) {
        cli_log("  multi-tier not found (%s)\n", e.what());
    }
    const char* ms = idx.isInnerProduct() ? "inner_product" : (idx.isAngular() ? "angular" : "l2");
    if (pa.json) {
        printf("{\"ok\":true,\"format\":\"legacy\",\"size\":%zu,\"dimension\":%d,\"metric\":\"%s\","
               "\"multi_tier\":%s}\n",
               idx.size(), idx.dim(), ms, mt_ok ? "true" : "false");
    } else {
        printf("[OK] index loaded\n");
        printf("  N=%zu  D=%d  metric=%s  multi_tier=%s\n", idx.size(), idx.dim(), ms, mt_ok ? "yes" : "no");
    }
    return 0;
}

inline int run_info(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv);
    if (pa.help || pa.pos.empty()) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <idx_dir> [--json] [-q]\n"
                "  Displays index metadata (size, dimension, multi-tier state, file sizes).\n"
                "  Auto-detects Unified and legacy index formats.\n",
                argv[0]);
        return pa.help ? 0 : 1;
    }

    namespace fs = std::filesystem;
    const std::string idx_dir = pa.pos[0];
    if (is_unified_index_dir(idx_dir)) {
        ArcFlare::Index idx = ArcFlare::Index::load(idx_dir);
        uint64_t total_bytes = 0;
        if (pa.json) {
            printf("{\"format\":\"unified\",\"path\":\"%s\",\"size\":%zu,\"dimension\":%d,\"metric\":\"%s\","
                   "\"quantization\":\"%s\",\"files\":[",
                   json_escape(idx_dir).c_str(), idx.size(), idx.dimension(), metric_name_unified(idx.metric()),
                   quant_name_unified(idx.resolvedQuantization()));
            bool first = true;
            for (const auto& entry : fs::directory_iterator(idx_dir)) {
                std::error_code ec;
                if (entry.is_symlink(ec) || ec || !entry.is_regular_file(ec) || ec) continue;
                const uint64_t sz = entry.file_size(ec);
                if (ec) continue;
                total_bytes += sz;
                if (!first) printf(",");
                first = false;
                printf("{\"path\":\"%s\",\"bytes\":%llu}", json_escape(entry.path().string()).c_str(),
                       static_cast<unsigned long long>(sz));
            }
            printf("],\"total_bytes\":%llu}\n", static_cast<unsigned long long>(total_bytes));
        } else {
            printf("=== ArcFlare Index Info (Unified) ===\n");
            printf("Path         : %s\n", idx_dir.c_str());
            printf("N (size)     : %zu\n", idx.size());
            printf("Dimension    : %d\n", idx.dimension());
            printf("Metric       : %s\n", metric_name_unified(idx.metric()));
            printf("Quantization : %s\n", quant_name_unified(idx.resolvedQuantization()));
            printf("Files:\n");
            for (const auto& entry : fs::directory_iterator(idx_dir)) {
                std::error_code ec;
                if (!entry.is_symlink(ec) && !ec && entry.is_regular_file(ec) && !ec) {
                    const uint64_t sz = entry.file_size(ec);
                    if (!ec) {
                        printf("  %-30s  %.2f MB\n", entry.path().string().c_str(),
                               static_cast<double>(sz) / (1024.0 * 1024.0));
                    }
                }
            }
        }
        return 0;
    }

    const std::string graph_path = idx_dir + "/aqindex";
    if (!fs::exists(graph_path)) {
        fprintf(stderr, "[Error] %s not found\n", graph_path.c_str());
        return 1;
    }

    cli_log("[Load] index from %s...\n", idx_dir.c_str());
    auto idx = load_index(idx_dir);
    const auto& prop = idx.prop();
    const char* ms = idx.isInnerProduct() ? "inner_product" : (idx.isAngular() ? "angular" : "l2");

    if (pa.json) {
        printf("{\"format\":\"legacy\",\"path\":\"%s\",\"size\":%zu,\"dimension\":%d,\"metric\":\"%s\","
               "\"max_edges\":%d,\"n_entry_points\":%d,\"k_clusters\":%d,\"alpha\":%.3f,\"multi_tier\":%s}\n",
               json_escape(idx_dir).c_str(), idx.size(), idx.dim(), ms, prop.max_edges, prop.n_entry_points,
               prop.k_clusters, prop.alpha, idx.hasMultiTier() ? "true" : "false");
        return 0;
    }

    printf("=== ArcFlare Index Info ===\n");
    printf("Path        : %s\n", idx_dir.c_str());
    printf("N (size)    : %zu\n", idx.size());
    printf("Dimension   : %d\n", idx.dim());
    printf("Metric      : %s\n", ms);
    printf("max_edges   : %d\n", prop.max_edges);
    printf("n_entry_pts : %d\n", prop.n_entry_points);
    printf("k_clusters  : %d\n", prop.k_clusters);
    printf("alpha       : %.3f\n", prop.alpha);
    printf("multi_tier  : %s\n", idx.hasMultiTier() ? "yes" : "no");

    auto show_size = [](const std::string& p) {
        if (fs::exists(p)) printf("  %-30s  %.1f MB\n", p.c_str(), (double)fs::file_size(p) / (1024.0 * 1024.0));
    };
    printf("Files:\n");
    show_size(graph_path);
    try {
        for (const auto& entry : fs::directory_iterator(idx_dir)) {
            const std::string ep = entry.path().string();
            if (ep != graph_path && fs::is_regular_file(ep)) show_size(ep);
        }
    } catch (const fs::filesystem_error& e) {
        fprintf(stderr, "[Warning] directory scan failed: %s\n", e.what());
    }

    return 0;
}
