// tests/bench_finger.cpp
// Sweep benchmark for AF_FINGER_GATE_FACTOR (FINGER triangle-inequality pruning).
//
// Flow:
//   1. Baseline recall/QPS on the loaded index (no edge_lens).
//   2. rebuildGraphSelf() with AF_FINGER_GATE_FACTOR=0 set — populates edge_lens_
//      in-memory.  This re-prunes the graph, so a post-rebuild baseline is also
//      measured (gate disabled, same graph quality as subsequent FINGER rows).
//   3. Sweep finger_gate_factor: gate prunes neighbor u when
//        (sqrt(d_qx) - sqrt(d_xu))^2 > factor * d_k
//      factor=0 = most aggressive; factor=2 = very lenient.
//
// Usage:
//   bench_finger <idx_dir> <hdf5_path>
//     [k=10] [n_probe=16] [ef=60] [n_cluster_seeds=128]
//     [rebuild_k=40] [n_threads=4]
//
// Output (stdout): CSV  variant,factor,recall,qps,p50_us,p99_us
// Note: rebuildGraphSelf is expensive; progress is printed to stderr.
#include "bench_experiment_common.hpp"
#include "arcflare/Index.hpp"
#include "hdf5_io.hpp"
#include <cstdio>
#include <cstdlib>   // setenv
#include <string>
#include <vector>

int main(int argc, char** argv) {
    // Must set AF_FINGER_GATE_FACTOR BEFORE any searchConfig() initialization,
    // which happens on the first search() or rebuildGraphSelf() call.
    // Setting it here ensures the SearchConfig singleton picks it up.
    ::setenv("AF_FINGER_GATE_FACTOR", "0", /*overwrite=*/0);

    if (argc < 3) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <hdf5_path>"
            " [k=10] [n_probe=16] [ef=60] [n_cluster_seeds=128]"
            " [rebuild_k=40] [n_threads=4]\n",
            argv[0]);
        return 1;
    }
    const char* idx_dir   = argv[1];
    const char* hdf5_path = argv[2];
    int k               = (argc > 3) ? std::stoi(argv[3]) : 10;
    int n_probe         = (argc > 4) ? std::stoi(argv[4]) : 16;
    int ef              = (argc > 5) ? std::stoi(argv[5]) : 60;
    int n_cluster_seeds = (argc > 6) ? std::stoi(argv[6]) : 128;
    int rebuild_k       = (argc > 7) ? std::stoi(argv[7]) : 40;
    int n_threads       = (argc > 8) ? std::stoi(argv[8]) : 4;

    fprintf(stderr, "[bench_finger] Loading index: %s\n", idx_dir);
    ArcFlare::ArcFlareIndex idx =
        ArcFlare::ArcFlareIndex::load(std::string(idx_dir) + "/aqindex");
    idx.loadMultiTier(idx_dir);

    fprintf(stderr, "[bench_finger] Loading dataset: %s\n", hdf5_path);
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
        "  nq=%d  D=%d  D_eff=%d  k=%d  n_probe=%d  ef=%d  ncs=%d"
        "  rebuild_k=%d  threads=%d\n",
        nq, D, D_eff, k, n_probe, ef, n_cluster_seeds, rebuild_k, n_threads);

    ArcFlare::SearchParameters base_params;
    base_params.k               = k;
    base_params.n_probe         = n_probe;
    base_params.ef              = ef;
    base_params.n_cluster_seeds = n_cluster_seeds;

    printf("# bench_finger  idx=%s  hdf5=%s\n", idx_dir, hdf5_path);
    printf("# k=%d  n_probe=%d  ef=%d  ncs=%d  rebuild_k=%d  threads=%d  nq=%d\n",
           k, n_probe, ef, n_cluster_seeds, rebuild_k, n_threads, nq);
    printf("# variant: baseline_pre=loaded graph; baseline_post=after rebuildGraphSelf; finger=gate active\n");
    printf("variant,factor,recall,qps,p50_us,p99_us\n");
    fflush(stdout);

    // --- Row 0: baseline on loaded graph (no edge_lens, no rebuild) ---
    {
        fprintf(stderr, "[bench_finger] Baseline (pre-rebuild) ...");
        fflush(stderr);
        ArcFlare::SearchParameters p = base_params;
        p.finger_gate_factor = -1.0f;  // gate disabled
        auto r = BenchExp::run(idx, queries, gt_ds, p, k, n_threads);
        fprintf(stderr, "  recall=%.4f  qps=%.0f\n", r.recall, r.qps);
        printf("baseline_pre,-1.000000,%.6f,%.1f,%.2f,%.2f\n",
               r.recall, r.qps, r.p50_us, r.p99_us);
        fflush(stdout);
    }

    // --- rebuildGraphSelf: re-prunes graph AND builds edge_lens_ ---
    // AF_FINGER_GATE_FACTOR=0 was set at startup; SearchConfig singleton will
    // pick it up on the first internal search call inside rebuildGraphSelf.
    fprintf(stderr,
        "[bench_finger] rebuildGraphSelf(k=%d, threads=%d) — building edge_lens ...\n",
        rebuild_k, n_threads);
    fflush(stderr);
    idx.rebuildGraphSelf(rebuild_k, /*gamma=*/0.30f, n_threads);
    fprintf(stderr, "[bench_finger] rebuildGraphSelf done.\n");

    // --- Row 1: baseline after rebuild (gate disabled, post-rebuild graph) ---
    {
        fprintf(stderr, "[bench_finger] Baseline (post-rebuild, gate off) ...");
        fflush(stderr);
        ArcFlare::SearchParameters p = base_params;
        p.finger_gate_factor = -1.0f;
        auto r = BenchExp::run(idx, queries, gt_ds, p, k, n_threads);
        fprintf(stderr, "  recall=%.4f  qps=%.0f\n", r.recall, r.qps);
        printf("baseline_post,-1.000000,%.6f,%.1f,%.2f,%.2f\n",
               r.recall, r.qps, r.p50_us, r.p99_us);
        fflush(stdout);
    }

    // --- FINGER gate sweep ---
    // factor=0: lb > d_k → prune (aggressive)
    // factor=2: lb > 3*d_k → prune (very lenient)
    static const float FACTORS[] = {0.0f, 0.1f, 0.2f, 0.3f, 0.5f, 0.8f, 1.0f, 1.5f, 2.0f};
    static const int   N_FACTORS = static_cast<int>(sizeof(FACTORS) / sizeof(FACTORS[0]));

    for (int fi = 0; fi < N_FACTORS; ++fi) {
        const float factor = FACTORS[fi];
        ArcFlare::SearchParameters p = base_params;
        p.finger_gate_factor = factor;

        fprintf(stderr, "  [%d/%d] factor=%.3f ...", fi + 1, N_FACTORS, factor);
        fflush(stderr);

        auto r = BenchExp::run(idx, queries, gt_ds, p, k, n_threads);

        fprintf(stderr, "  recall=%.4f  qps=%.0f  p50=%.1fus  p99=%.1fus\n",
                r.recall, r.qps, r.p50_us, r.p99_us);
        printf("finger,%.6f,%.6f,%.1f,%.2f,%.2f\n",
               factor, r.recall, r.qps, r.p50_us, r.p99_us);
        fflush(stdout);
    }

    return 0;
}
