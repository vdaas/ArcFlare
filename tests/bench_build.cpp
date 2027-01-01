// tests/bench_build.cpp
// Index build-time driver (not a ctest). Runs the ann-benchmarks build sequence (arcflare.py fit()) in process and
// prints one wall time per phase, so the numbers are comparable across revisions. Only long-standing public API is used
// by default.
//
// Usage: bench_build <hdf5> [--count=N] [--n-threads=T] [--batch-size=B] [--max-edges=M] [--k-clusters=K] [--alpha=A]
//                    [--reorder=gorder|bfs|rcm|none] [--second-mt=0|1] [--sq4u=0|1] [--upper=0|1] [--save=DIR]
//   Sequence (annb): calibrate -> insertBatch loop -> buildMultiTier -> rebuildGraphBruteForce -> buildMultiTier
//   (--second-mt=1, the annb default: build_multi_tier() is called again after rebuild_brute_force) ->
//   reorderForLocality -> [buildSQ4U] -> [buildNativeUpper].
//   --count=N  build over the first N train rows (default all). --save=DIR writes aqindex + multi-tier (+ SQ4U / upper
//   sidecars).
// Prints "PHASE <name> <seconds>" lines and "RESULT total_s=<sum of the timed phases> n=<N> threads=<T>".
#include "arcflare/Index.hpp"
#include "hdf5_io.hpp"
#include "cli_common.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <hdf5> [--count=N] [--n-threads=T] ...\n", argv[0]);
        return 1;
    }
    const std::string h5 = argv[1];
    long count = -1;
    int n_threads = 0, batch_size = 50000, max_edges = 64, k_clusters = 256;
    float alpha = 1.5f;
    std::string reorder_str = "gorder", save_dir;
    bool second_mt = true, want_sq4u = false, want_upper = false;
    try {
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a.rfind("--count=", 0) == 0)
                count = parse_int_arg(a.substr(8), "count");
            else if (a.rfind("--n-threads=", 0) == 0)
                n_threads = parse_int_arg(a.substr(12), "n-threads");
            else if (a.rfind("--batch-size=", 0) == 0)
                batch_size = parse_int_arg(a.substr(13), "batch-size");
            else if (a.rfind("--max-edges=", 0) == 0)
                max_edges = parse_int_arg(a.substr(12), "max-edges");
            else if (a.rfind("--k-clusters=", 0) == 0)
                k_clusters = parse_int_arg(a.substr(13), "k-clusters");
            else if (a.rfind("--alpha=", 0) == 0)
                alpha = parse_float_arg(a.substr(8), "alpha");
            else if (a.rfind("--reorder=", 0) == 0)
                reorder_str = a.substr(10);
            else if (a.rfind("--second-mt=", 0) == 0)
                second_mt = parse_int_arg(a.substr(12), "second-mt") != 0;
            else if (a.rfind("--sq4u=", 0) == 0)
                want_sq4u = parse_int_arg(a.substr(7), "sq4u") != 0;
            else if (a.rfind("--upper=", 0) == 0)
                want_upper = parse_int_arg(a.substr(8), "upper") != 0;
            else if (a.rfind("--save=", 0) == 0)
                save_dir = a.substr(7);
            else
                throw std::invalid_argument("unknown argument: " + a);
        }
        if (batch_size <= 0) throw std::invalid_argument("--batch-size must be > 0");
#ifdef _OPENMP
        if (n_threads <= 0) n_threads = omp_get_max_threads();
        omp_set_num_threads(n_threads);
#else
        n_threads = 1;
#endif
        H5FloatDataset train = h5_read_float(h5, "train");
        const int D = train.n_cols;
        const int N = count < 0 ? train.n_rows : static_cast<int>(std::min<long>(count, train.n_rows));
        double total = 0.0;
        auto phase = [&](const char* name, double t0) {
            const double dt = now_sec() - t0;
            total += dt;
            printf("PHASE %-24s %9.3f\n", name, dt);
            fflush(stdout);
        };

        ArcFlare::ArcFlareIndex::Property prop;
        prop.dimension = D;
        prop.metric = ArcFlare::MetricType::L2;
        prop.max_edges = max_edges;
        prop.n_entry_points = 32;
        prop.alpha = alpha;
        prop.gamma_enq = 0.15f;
        prop.gamma_term = 0.35f;
        prop.k_prime_factor = 2.0f;
        prop.k_clusters = k_clusters;
        prop.n_cluster_seeds = 128;

        double t0 = now_sec();
        ArcFlare::SignQuantizer bq;
        bq.init(D);
        bq.setRandomRotation(42);
        std::vector<const float*> ptrs;
        ptrs.reserve(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) ptrs.push_back(train.data.data() + static_cast<size_t>(i) * D);
        bq.calibrateTau(ptrs, std::min(N, 50000), prop.metric);
        auto graph = std::make_unique<ArcFlare::SoAGraph>((D + 63) / 64);
        ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
        phase("calibrate", t0);

        t0 = now_sec();
        for (int b = 0; b < N;) {
            const int bn = std::min(batch_size, N - b);
            idx.insertBatch(train.data.data() + static_cast<size_t>(b) * D, bn, n_threads);
            b += bn;
        }
        phase("insertBatch", t0);

        t0 = now_sec();
        idx.buildMultiTier();
        phase("buildMultiTier#1", t0);

        t0 = now_sec();
        idx.rebuildGraphBruteForce(max_edges, n_threads, alpha, max_edges);
        phase("rebuildGraphBruteForce", t0);

        if (second_mt) {
            t0 = now_sec();
            idx.buildMultiTier();
            phase("buildMultiTier#2", t0);
        }

        if (auto rmode = parse_reorder_mode(reorder_str)) {
            t0 = now_sec();
            idx.reorderForLocality(*rmode);
            phase("reorderForLocality", t0);
        }
        if (want_sq4u) {
            t0 = now_sec();
            idx.buildSQ4U(0);
            phase("buildSQ4U", t0);
        }
#ifndef BENCH_NO_UPPER // set when building against a revision that predates buildNativeUpper
        if (want_upper) {
            t0 = now_sec();
            idx.buildNativeUpper({});
            phase("buildNativeUpper", t0);
        }
#else
        if (want_upper) throw std::runtime_error("--upper=1: not available in this build");
#endif
        printf("RESULT total_s=%.3f n=%d threads=%d\n", total, N, n_threads);
        if (!save_dir.empty()) {
            save_index_dir(idx, save_dir);
            if (want_sq4u) idx.saveSQ4U(save_dir);
#ifndef BENCH_NO_UPPER
            if (want_upper) idx.saveHnswUpper(save_dir);
#endif
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] %s\n", e.what());
        return 1;
    }
    return 0;
}
