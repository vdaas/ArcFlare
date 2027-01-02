#pragma once
// cmd/sub_build.hpp — arcflare build subcommand
#include "cli_args.hpp"
#include "cli_common.hpp"
#include <cstdio>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

inline int run_build(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv, {"k-clusters", "alpha", "reorder", "threads"});
    if (pa.help || pa.pos.empty()) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <idx_dir>"
                " [k_clusters=256] [alpha=1.2] [reorder=gorder] [n_threads=0]\n"
                "  reorder: gorder | bfs | none\n"
                "  Loads graph from <idx_dir>/aqindex, builds multi-tier ADC,\n"
                "  optionally reorders for cache locality, saves both.\n",
                argv[0]);
        return pa.help ? 0 : 1;
    }

    const std::string idx_dir = pa.pos[0];
    int k_clusters = 256;
    float alpha = 1.2f;
    std::string reorder_str = pa.get_opt("reorder", "gorder");
    int n_threads = 0;

    try {
        if (pa.has_opt("k-clusters"))
            k_clusters = parse_int_arg(pa.get_opt("k-clusters"), "k_clusters");
        else if (pa.pos.size() > 1)
            k_clusters = parse_int_arg(pa.pos[1], "k_clusters");
        if (pa.has_opt("alpha"))
            alpha = parse_float_arg(pa.get_opt("alpha"), "alpha");
        else if (pa.pos.size() > 2)
            alpha = parse_float_arg(pa.pos[2], "alpha");
        if (!pa.has_opt("reorder") && pa.pos.size() > 3) reorder_str = pa.pos[3];
        if (pa.has_opt("threads"))
            n_threads = parse_int_arg(pa.get_opt("threads"), "n_threads");
        else if (pa.pos.size() > 4)
            n_threads = parse_int_arg(pa.pos[4], "n_threads");
        (void)parse_reorder_mode(reorder_str);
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

    cli_log("[Load] graph from %s/aqindex...\n", idx_dir.c_str());
    ArcFlare::ArcFlareIndex idx = ArcFlare::ArcFlareIndex::load(idx_dir + "/aqindex");

    if (k_clusters > 0) idx.prop().k_clusters = k_clusters;
    idx.prop().alpha = alpha;

    cli_log("[buildMultiTier] alpha=%.2f  threads=%d...\n", idx.prop().alpha, n_threads);
    double t0 = now_sec();
    idx.buildMultiTierLight();
    cli_log("  buildMultiTierLight done in %.2fs\n", now_sec() - t0);

    if (auto rmode = parse_reorder_mode(reorder_str)) {
        cli_log("[reorderForLocality] mode=%s...\n", reorder_str.c_str());
        t0 = now_sec();
        idx.reorderForLocality(*rmode);
        cli_log("  reorder done in %.2fs\n", now_sec() - t0);
    }

    cli_log("[Save] graph + multi-tier -> %s\n", idx_dir.c_str());
    t0 = now_sec();
    save_index_dir(idx, idx_dir);
    cli_log("  Save done in %.2fs\n", now_sec() - t0);
    if (pa.json) printf("{\"ok\":true,\"path\":\"%s\",\"size\":%zu}\n", json_escape(idx_dir).c_str(), idx.size());
    return 0;
}
