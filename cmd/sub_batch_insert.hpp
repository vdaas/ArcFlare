#pragma once
// cmd/sub_batch_insert.hpp — arcflare batch-insert subcommand
#include "cli_args.hpp"
#include "cli_common.hpp"
#include "vector_io.hpp"
#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

inline int run_batch_insert(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv, {"max-edges", "metric", "threads", "batch-size", "dataset"});
    if (pa.help || pa.pos.size() < 2) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <idx_dir> <file|->"
                " [max_edges=64] [metric=l2] [n_threads=0] [batch_size=50000]\n"
                "  Creates a new index if <idx_dir>/aqindex does not exist.\n"
                "  Supports .h5/.hdf5 (when built with HDF5), .fvecs, .bvecs, .csv, .jsonl, and stdin '-'.\n",
                argv[0]);
        return pa.help ? 0 : 1;
    }

    const std::string idx_dir = pa.pos[0];
    const std::string input_path = pa.pos[1];
    int max_edges = 64;
    std::string metric_str = pa.get_opt("metric", "l2");
    int n_threads = 0;
    int batch_size = 50000;
    const std::string dataset = pa.get_opt("dataset", "train");

    try {
        if (pa.has_opt("max-edges"))
            max_edges = parse_int_arg(pa.get_opt("max-edges"), "max_edges");
        else if (pa.pos.size() > 2)
            max_edges = parse_int_arg(pa.pos[2], "max_edges");
        if (!pa.has_opt("metric") && pa.pos.size() > 3) metric_str = pa.pos[3];
        if (pa.has_opt("threads"))
            n_threads = parse_int_arg(pa.get_opt("threads"), "n_threads");
        else if (pa.pos.size() > 4)
            n_threads = parse_int_arg(pa.pos[4], "n_threads");
        if (pa.has_opt("batch-size"))
            batch_size = parse_int_arg(pa.get_opt("batch-size"), "batch_size");
        else if (pa.pos.size() > 5)
            batch_size = parse_int_arg(pa.pos[5], "batch_size");
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] invalid argument: %s\n", e.what());
        return 1;
    }
    if (max_edges <= 0 || batch_size <= 0) {
        fprintf(stderr, "[Error] max_edges and batch_size must be > 0\n");
        return 1;
    }

#ifdef _OPENMP
    if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
    n_threads = 1;
#endif

    double t0 = now_sec();
    cli_log("[Load] reading %s from %s...\n", dataset.c_str(), input_path.c_str());
    FloatMatrix train = load_vectors(input_path, "auto", dataset);
    const int N = train.n_rows, D = train.n_cols;
    cli_log("  N=%d  D=%d  (%.2fs)\n", N, D, now_sec() - t0);

    if (N < 0 || D <= 0) throw std::invalid_argument("batch-insert: train dataset has invalid dimensions");

    const std::string graph_path = idx_dir + "/aqindex";
    const bool exists = std::filesystem::exists(graph_path);

    ArcFlare::ArcFlareIndex idx = [&]() -> ArcFlare::ArcFlareIndex {
        if (exists) {
            cli_log("[Load] existing index from %s (appending)\n", graph_path.c_str());
            auto loaded = load_index(idx_dir);
            if (loaded.dim() != D)
                throw std::runtime_error("batch-insert: train dimension does not match existing index dimension");
            return loaded;
        }
        cli_log("[New] creating index  max_edges=%d  metric=%s\n", max_edges, metric_str.c_str());
        ArcFlare::ArcFlareIndex::Property prop;
        prop.dimension = D;
        prop.metric = parse_metric(metric_str);
        prop.max_edges = max_edges;
        prop.n_entry_points = 32; // fixed default; use build_index for advanced tuning
        prop.alpha = 1.2f;

        ArcFlare::SignQuantizer bq;
        bq.init(D);
        bq.setRandomRotation(42);
        std::vector<const float*> ptrs;
        ptrs.reserve(N);
        for (int i = 0; i < N; ++i) ptrs.push_back(train.data.data() + (size_t)i * D);
        cli_log("[Calibrate] tau on %d samples...\n", std::min(N, 50000));
        bq.calibrateTau(ptrs, std::min(N, 50000), prop.metric);

        auto graph = std::make_unique<ArcFlare::SoAGraph>((D + 63) / 64);
        return ArcFlare::ArcFlareIndex(prop, std::move(bq), std::move(graph), {}, {});
    }();

    cli_log("[Insert] %d vectors  batch=%d  threads=%d...\n", N, batch_size, n_threads);
    t0 = now_sec();
    for (int b = 0; b < N;) {
        int bn = std::min(batch_size, N - b);
        idx.insertBatch(train.data.data() + (size_t)b * D, bn, n_threads);
        b += bn;
        cli_log("  %d / %d  (%.1fs)\n", b, N, now_sec() - t0);
    }
    cli_log("  Insert done in %.2fs\n", now_sec() - t0);

    cli_log("[Save] graph -> %s\n", graph_path.c_str());
    t0 = now_sec();
    save_index_dir(idx, idx_dir);
    cli_log("  Save done in %.2fs  size=%zu\n", now_sec() - t0, idx.size());
    if (pa.json) {
        printf("{\"ok\":true,\"path\":\"%s\",\"size\":%zu,\"dimension\":%d}\n", json_escape(idx_dir).c_str(),
               idx.size(), D);
    }
    return 0;
}
