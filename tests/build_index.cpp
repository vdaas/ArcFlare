// tests/build_index.cpp
// Build an ArcFlare multi-tier index from an ANN-Benchmarks HDF5 file.
// Usage: build_index <hdf5_path> <out_dir> [max_edges=64] [k_clusters=256]
//                   [alpha=1.2] [metric=l2] [reorder=gorder] [rebuild_k=0]
//                   [n_threads=0] [batch_size=50000] [n_entry_points=32]
//                   [n_cluster_seeds=128]
//   metric: l2 | angular | cosine
//   reorder: gorder | bfs | rcm | none
//   rebuild_k > 0: run rebuildGraphSelf after buildMultiTier
//   n_threads=0: use omp_get_max_threads()
//   batch_size: vectors per insertBatch call (tune for your L3 cache size)
//   n_entry_points: graph entry points (default 32 — higher = better recall, slower build)
//   n_cluster_seeds: seeds per cluster probe during build (default 128)
#include "arcflare/Index.hpp"
#include "hdf5_io.hpp"
#include "../cmd/common.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
            "Usage: %s <hdf5_path> <out_dir> [max_edges=64] [k_clusters=256]"
            " [alpha=1.2] [metric=l2] [reorder=gorder] [rebuild_k=0]"
            " [n_threads=0] [batch_size=50000] [n_entry_points=32]"
            " [n_cluster_seeds=128]\n",
            argv[0]);
        return 1;
    }
    const char* hdf5_path  = argv[1];
    const char* out_dir    = argv[2];
    int   max_edges        = (argc > 3)  ? std::stoi(argv[3])  : 64;
    int   k_clusters       = (argc > 4)  ? std::stoi(argv[4])  : 256;
    float alpha            = (argc > 5)  ? std::stof(argv[5])  : 1.2f;
    std::string metric_str  = (argc > 6) ? argv[6] : "l2";
    std::string reorder_str = (argc > 7) ? argv[7] : "gorder";
    int   rebuild_k        = (argc > 8)  ? std::stoi(argv[8])  : 0;
    int   n_threads        = (argc > 9)  ? std::stoi(argv[9])  : 0;
    int   batch_size       = (argc > 10) ? std::stoi(argv[10]) : 50000;
    int   n_entry_points   = (argc > 11) ? std::stoi(argv[11]) : 32;
    int   n_cluster_seeds  = (argc > 12) ? std::stoi(argv[12]) : 128;

#ifdef _OPENMP
    if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
    n_threads = 1;
#endif

    ArcFlare::MetricType metric = ArcFlare::MetricType::L2;
    if (metric_str == "angular" || metric_str == "cosine")
        metric = ArcFlare::MetricType::Angular;

    fprintf(stderr, "[build_index] hdf5=%s  out=%s  max_edges=%d  k_clusters=%d"
            "  alpha=%.2f  metric=%s  reorder=%s  rebuild_k=%d"
            "  n_threads=%d  batch_size=%d  ep=%d  cs=%d\n",
            hdf5_path, out_dir, max_edges, k_clusters, alpha,
            metric_str.c_str(), reorder_str.c_str(), rebuild_k,
            n_threads, batch_size, n_entry_points, n_cluster_seeds);

    // Load training vectors
    double t0 = now_sec();
    fprintf(stderr, "[Load] reading train split...\n");
    H5FloatDataset train = h5_read_float(hdf5_path, "train");
    const int N = train.n_rows, D = train.n_cols;
    fprintf(stderr, "  N=%d  D=%d  (%.2fs)\n", N, D, now_sec() - t0);

    // Build index properties
    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension       = D;
    prop.metric          = metric;
    prop.max_edges       = max_edges;
    prop.n_entry_points  = n_entry_points;
    prop.alpha           = alpha;
    prop.gamma_enq       = 0.15f;
    prop.gamma_term      = 0.35f;
    prop.k_prime_factor  = 2.0f;
    prop.k_clusters      = k_clusters;
    prop.n_cluster_seeds = n_cluster_seeds;

    // Build SignQuantizer
    ArcFlare::SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(42);

    std::vector<const float*> ptrs;
    ptrs.reserve(N);
    for (int i = 0; i < N; ++i)
        ptrs.push_back(train.data.data() + (size_t)i * D);
    fprintf(stderr, "[Calibrate] tau calibration on %d sample pairs...\n",
            std::min(N, 50000));
    bq.calibrateTau(ptrs, std::min(N, 50000), metric);

    auto graph = std::make_unique<ArcFlare::SoAGraph>(D / 64);
    ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});

    // Insert vectors using parallel batch insertion
    fprintf(stderr, "[Insert] inserting %d vectors  batch=%d  threads=%d...\n",
            N, batch_size, n_threads);
    t0 = now_sec();
    for (int b = 0; b < N; b += batch_size) {
        int bn = std::min(batch_size, N - b);
        idx.insertBatch(train.data.data() + (size_t)b * D, bn, n_threads);
        fprintf(stderr, "  %d / %d  (%.1fs)\n", b + bn, N, now_sec() - t0);
    }
    fprintf(stderr, "  Insert done in %.2fs\n", now_sec() - t0);

    // Free raw training buffers before buildMultiTier allocates PQ workspaces.
    ptrs.clear();
    ptrs.shrink_to_fit();
    train.data.clear();
    train.data.shrink_to_fit();

    // Build multi-tier ADC structures
    fprintf(stderr, "[buildMultiTier] training quantizers...\n");
    t0 = now_sec();
    idx.buildMultiTier();
    fprintf(stderr, "  buildMultiTier done in %.2fs\n", now_sec() - t0);

    // Optional: rebuild graph using ADC search for better graph quality
    if (rebuild_k > 0) {
        fprintf(stderr, "[rebuildGraphSelf] k_search=%d...\n", rebuild_k);
        t0 = now_sec();
        idx.rebuildGraphSelf(rebuild_k, 0.30f, n_threads,
                             alpha, max_edges);
        fprintf(stderr, "  rebuildGraphSelf done in %.2fs\n", now_sec() - t0);
    }

    // Reorder for cache locality
    ArcFlare::ArcFlareIndex::ReorderMode rmode = ArcFlare::ArcFlareIndex::ReorderMode::GORDER;
    if (reorder_str == "bfs") rmode = ArcFlare::ArcFlareIndex::ReorderMode::BFS;
    else if (reorder_str == "rcm") rmode = ArcFlare::ArcFlareIndex::ReorderMode::RCM;
    else if (reorder_str == "none") goto skip_reorder;

    fprintf(stderr, "[reorderForLocality] mode=%s...\n", reorder_str.c_str());
    t0 = now_sec();
    idx.reorderForLocality(rmode);
    fprintf(stderr, "  reorder done in %.2fs\n", now_sec() - t0);

skip_reorder:
    // Save
    std::filesystem::create_directories(out_dir);
    fprintf(stderr, "[Save] writing to %s...\n", out_dir);
    t0 = now_sec();
    idx.save(std::string(out_dir) + "/aqindex");
    idx.saveMultiTier(out_dir);
    fprintf(stderr, "  Save done in %.2fs\n", now_sec() - t0);
    fprintf(stderr, "[Done] index size=%zu\n", idx.size());
    return 0;
}
