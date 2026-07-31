// tests/bench_fp16_early_exit.cpp
// Sweep benchmark for AF_FP16_EARLY_EXIT_FACTOR.
//
// Measures the recall@k vs QPS tradeoff of the fp16 early-exit gate applied
// in the angular post-beam expansion path.  The gate prunes expansion candidates
// whose partial L2² sum already exceeds (1+factor)*d_k at the D/2 midpoint.
//
// Usage:
//   bench_fp16_early_exit <idx_dir> <hdf5_path>
//     [k=10] [n_probe=16] [ef=60] [n_cluster_seeds=128] [n_threads=4]
//
// Output (stdout): CSV with columns
//   factor,recall,qps,p50_us,p99_us
// Progress/labels go to stderr.
//
// Typical sweep: factor=-1 is baseline (gate off); larger values prune more
// aggressively.  Expect recall to drop and QPS to rise as factor decreases.
#include "bench_experiment_common.hpp"
#include "arcflare/Index.hpp"
#include "hdf5_io.hpp"
#include <cstdio>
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

    fprintf(stderr, "[bench_fp16_early_exit] Loading index: %s\n", idx_dir);
    ArcFlare::ArcFlareIndex idx =
        ArcFlare::ArcFlareIndex::load(std::string(idx_dir) + "/aqindex");
    idx.loadMultiTier(idx_dir);

    fprintf(stderr, "[bench_fp16_early_exit] Loading dataset: %s\n", hdf5_path);
    H5FloatDataset test_ds = h5_read_float(hdf5_path, "test");
    H5IntDataset   gt_ds   = h5_read_int(hdf5_path, "neighbors");
    const int nq = test_ds.n_rows;
    const int D  = test_ds.n_cols;
    const int D_eff = idx.dEff();

    std::vector<std::vector<float>> queries(nq, std::vector<float>(D_eff, 0.f));
    for (int qi = 0; qi < nq; ++qi) {
        const float* src = test_ds.data.data() + static_cast<size_t>(qi) * D;
        std::copy(src, src + D, queries[qi].begin());
    }
    fprintf(stderr,
        "  nq=%d  D=%d  D_eff=%d  k=%d  n_probe=%d  ef=%d  ncs=%d  threads=%d\n",
        nq, D, D_eff, k, n_probe, ef, n_cluster_seeds, n_threads);

    // Base params (shared across sweep)
    ArcFlare::SearchParameters base_params;
    base_params.k               = k;
    base_params.n_probe         = n_probe;
    base_params.ef              = ef;
    base_params.n_cluster_seeds = n_cluster_seeds;

    // Sweep values: -1 = gate off (baseline), then increasing gate aggressiveness.
    // 0.0 = prune when partial > d_k (aggressive), 1.0 = prune when partial > 2*d_k (lenient).
    static const float FACTORS[] = {-1.0f, 0.0f, 0.05f, 0.1f, 0.15f, 0.2f, 0.3f, 0.5f, 0.8f, 1.2f};
    static const int   N_FACTORS = static_cast<int>(sizeof(FACTORS) / sizeof(FACTORS[0]));

    // CSV header
    printf("# bench_fp16_early_exit  idx=%s  hdf5=%s\n", idx_dir, hdf5_path);
    printf("# k=%d  n_probe=%d  ef=%d  ncs=%d  threads=%d  nq=%d\n",
           k, n_probe, ef, n_cluster_seeds, n_threads, nq);
    printf("factor,recall,qps,p50_us,p99_us\n");
    fflush(stdout);

    for (int fi = 0; fi < N_FACTORS; ++fi) {
        const float factor = FACTORS[fi];
        ArcFlare::SearchParameters params = base_params;
        params.fp16_early_exit_factor = factor;

        fprintf(stderr, "  [%d/%d] factor=%.4f ...", fi + 1, N_FACTORS, factor);
        fflush(stderr);

        auto r = BenchExp::run(idx, queries, gt_ds, params, k, n_threads);

        fprintf(stderr, "  recall=%.4f  qps=%.0f  p50=%.1fus  p99=%.1fus\n",
                r.recall, r.qps, r.p50_us, r.p99_us);
        printf("%.6f,%.6f,%.1f,%.2f,%.2f\n",
               factor, r.recall, r.qps, r.p50_us, r.p99_us);
        fflush(stdout);
    }

    return 0;
}
