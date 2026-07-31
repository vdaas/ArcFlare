// tests/bench_aniso_rpq.cpp
// Sweep benchmark for AF_RPQ_ANISO_POWER (anisotropic RoutingPQ training).
//
// For each power value, calls rebuildRoutingPQ() which re-trains the PQ codebook
// with per-sample weights proportional to ||x_sub||^(2*power).  The graph topology
// is unchanged; only the routing codebook quality differs.
//
// Usage:
//   bench_aniso_rpq <idx_dir> <hdf5_path>
//     [k=10] [n_probe=16] [ef=60] [n_cluster_seeds=128] [n_threads=4]
//
// Output (stdout): CSV  power,recall,qps,p50_us,p99_us
// Note: each row incurs a rebuildRoutingPQ() call before the benchmark.
#include "bench_experiment_common.hpp"
#include "arcflare/Index.hpp"
#include "hdf5_io.hpp"
#include <cstdio>
#include <cstdlib>   // setenv
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <hdf5_path>"
            " [k=10] [n_probe=16] [ef=60] [n_cluster_seeds=128] [n_threads=4]\n",
            argv[0]);
        return 1;
    }
    const char* idx_dir   = argv[1];
    const char* hdf5_path = argv[2];
    int k               = (argc > 3) ? std::stoi(argv[3]) : 10;
    int n_probe         = (argc > 4) ? std::stoi(argv[4]) : 16;
    int ef              = (argc > 5) ? std::stoi(argv[5]) : 60;
    int n_cluster_seeds = (argc > 6) ? std::stoi(argv[6]) : 128;
    int n_threads       = (argc > 7) ? std::stoi(argv[7]) : 4;

    fprintf(stderr, "[bench_aniso_rpq] Loading index: %s\n", idx_dir);
    ArcFlare::ArcFlareIndex idx =
        ArcFlare::ArcFlareIndex::load(std::string(idx_dir) + "/aqindex");
    idx.loadMultiTier(idx_dir);

    fprintf(stderr, "[bench_aniso_rpq] Loading dataset: %s\n", hdf5_path);
    H5FloatDataset test_ds = h5_read_float(hdf5_path, "test");
    H5IntDataset   gt_ds   = h5_read_int(hdf5_path, "neighbors");
    const int nq    = test_ds.n_rows;
    const int D     = test_ds.n_cols;
    const int D_eff = idx.dEff();

    std::vector<std::vector<float>> queries(nq, std::vector<float>(D_eff, 0.f));
    for (int qi = 0; qi < nq; ++qi) {
        const float* src = test_ds.data.data() + static_cast<size_t>(qi) * D;
        std::copy(src, src + D, queries[qi].begin());
    }
    fprintf(stderr,
        "  nq=%d  D=%d  D_eff=%d  k=%d  n_probe=%d  ef=%d  ncs=%d  threads=%d\n",
        nq, D, D_eff, k, n_probe, ef, n_cluster_seeds, n_threads);

    ArcFlare::SearchParameters base_params;
    base_params.k               = k;
    base_params.n_probe         = n_probe;
    base_params.ef              = ef;
    base_params.n_cluster_seeds = n_cluster_seeds;

    // power=0 → standard (baseline).  power>0 → anisotropic weighting.
    static const float POWERS[] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f};
    static const int   N_POWERS = static_cast<int>(sizeof(POWERS) / sizeof(POWERS[0]));

    printf("# bench_aniso_rpq  idx=%s  hdf5=%s\n", idx_dir, hdf5_path);
    printf("# k=%d  n_probe=%d  ef=%d  ncs=%d  threads=%d  nq=%d\n",
           k, n_probe, ef, n_cluster_seeds, n_threads, nq);
    printf("# Note: rebuildRoutingPQ() runs before each row (codebook only, graph unchanged)\n");
    printf("power,recall,qps,p50_us,p99_us\n");
    fflush(stdout);

    for (int pi = 0; pi < N_POWERS; ++pi) {
        const float power = POWERS[pi];

        // Set env var before rebuildRoutingPQ so env_float("AF_RPQ_ANISO_POWER") picks it up.
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.4f", power);
        ::setenv("AF_RPQ_ANISO_POWER", buf, /*overwrite=*/1);

        fprintf(stderr, "  [%d/%d] power=%.4f  rebuilding RoutingPQ codebook ...",
                pi + 1, N_POWERS, power);
        fflush(stderr);

        idx.rebuildRoutingPQ();  // re-trains with AF_RPQ_ANISO_POWER=power

        fprintf(stderr, " done. benchmarking ...");
        fflush(stderr);

        auto r = BenchExp::run(idx, queries, gt_ds, base_params, k, n_threads);

        fprintf(stderr, "  recall=%.4f  qps=%.0f  p50=%.1fus  p99=%.1fus\n",
                r.recall, r.qps, r.p50_us, r.p99_us);
        printf("%.4f,%.6f,%.1f,%.2f,%.2f\n",
               power, r.recall, r.qps, r.p50_us, r.p99_us);
        fflush(stdout);
    }

    // Restore original env (if any) or unset.
    ::unsetenv("AF_RPQ_ANISO_POWER");
    return 0;
}
