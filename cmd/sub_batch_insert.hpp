#pragma once
// cmd/sub_batch_insert.hpp — arcflare batch-insert subcommand
#include "cli_common.hpp"
#include "hdf5_io.hpp"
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
    if (argc < 3) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <hdf5>"
            " [max_edges=64] [metric=l2] [n_threads=0] [batch_size=50000]\n"
            "  Creates a new index if <idx_dir>/aqindex does not exist.\n",
            argv[0]);
        return 1;
    }

    const char* idx_dir    = argv[1];
    const char* hdf5_path  = argv[2];
    int         max_edges  = 64;
    std::string metric_str = "l2";
    int         n_threads  = 0;
    int         batch_size = 50000;

    try {
        if (argc > 3) max_edges  = parse_int_arg(argv[3], "max_edges");
        if (argc > 4) metric_str = argv[4];
        if (argc > 5) n_threads  = parse_int_arg(argv[5], "n_threads");
        if (argc > 6) batch_size = parse_int_arg(argv[6], "batch_size");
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
    fprintf(stderr, "[Load] reading train split from %s...\n", hdf5_path);
    H5FloatDataset train = h5_read_float(hdf5_path, "train");
    const int N = train.n_rows, D = train.n_cols;
    fprintf(stderr, "  N=%d  D=%d  (%.2fs)\n", N, D, now_sec() - t0);

    if (N < 0 || D <= 0)
        throw std::invalid_argument("batch-insert: train dataset has invalid dimensions");

    const std::string graph_path = std::string(idx_dir) + "/aqindex";
    const bool exists = std::filesystem::exists(graph_path);

    ArcFlare::ArcFlareIndex idx = [&]() -> ArcFlare::ArcFlareIndex {
        if (exists) {
            fprintf(stderr, "[Load] existing index from %s (appending)\n", graph_path.c_str());
            auto loaded = load_index(idx_dir);
            if (loaded.dim() != D)
                throw std::runtime_error("batch-insert: train dimension does not match existing index dimension");
            return loaded;
        }
        fprintf(stderr, "[New] creating index  max_edges=%d  metric=%s\n",
                max_edges, metric_str.c_str());
        ArcFlare::ArcFlareIndex::Property prop;
        prop.dimension      = D;
        prop.metric         = parse_metric(metric_str);
        prop.max_edges      = max_edges;
        prop.n_entry_points = 32;  // fixed default; use build_index for advanced tuning
        prop.alpha          = 1.2f;

        ArcFlare::SignQuantizer bq;
        bq.init(D);
        bq.setRandomRotation(42);
        std::vector<const float*> ptrs;
        ptrs.reserve(N);
        for (int i = 0; i < N; ++i)
            ptrs.push_back(train.data.data() + (size_t)i * D);
        fprintf(stderr, "[Calibrate] tau on %d samples...\n", std::min(N, 50000));
        bq.calibrateTau(ptrs, std::min(N, 50000), prop.metric);

        auto graph = std::make_unique<ArcFlare::SoAGraph>((D + 63) / 64);
        return ArcFlare::ArcFlareIndex(prop, std::move(bq), std::move(graph), {}, {});
    }();

    fprintf(stderr, "[Insert] %d vectors  batch=%d  threads=%d...\n",
            N, batch_size, n_threads);
    t0 = now_sec();
    for (int b = 0; b < N;) {
        int bn = std::min(batch_size, N - b);
        idx.insertBatch(train.data.data() + (size_t)b * D, bn, n_threads);
        b += bn;
        fprintf(stderr, "  %d / %d  (%.1fs)\n", b, N, now_sec() - t0);
    }
    fprintf(stderr, "  Insert done in %.2fs\n", now_sec() - t0);

    fprintf(stderr, "[Save] graph -> %s\n", graph_path.c_str());
    t0 = now_sec();
    save_index_dir(idx, idx_dir);
    fprintf(stderr, "  Save done in %.2fs  size=%zu\n", now_sec() - t0, idx.size());
    return 0;
}
