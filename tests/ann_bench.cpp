// tests/ann_bench.cpp
// ANN-Benchmarks harness for ArcFlare (7-parameter format).
// Usage: ann_bench <idx_dir> <hdf5_path> [k=10] [n_probe=16] [ef=60]
//                  [n_cluster_seeds=128] [presort_seed_mult=0]
//                  [crinn_no_improve_limit=-1] [beam_rpq_gate_margin=-1.0]
//                  [term_eps_fp16=-1.0] [n_threads=4]
//
// Outputs recall@k, agg_QPS, P50(us), P99(us).
// Exit 0 if recall >= 0.99, else 1.
#include "arcflare/Index.h"
#include "hdf5_io.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

static double now_us() {
  using namespace std::chrono;
  return duration<double, std::micro>(steady_clock::now().time_since_epoch())
      .count();
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr,
            "Usage: %s <idx_dir> <hdf5_path>"
            " [k=10] [n_probe=16] [ef=60] [n_cluster_seeds=128]"
            " [presort_seed_mult=0] [crinn_no_improve_limit=-1]"
            " [beam_rpq_gate_margin=-1.0] [term_eps_fp16=-1.0]"
            " [n_threads=4] [beam_mode=auto]\n",
            argv[0]);
    return 1;
  }

  const char *idx_dir  = argv[1];
  const char *hdf5_path = argv[2];
  int   k                    = (argc > 3)  ? std::stoi(argv[3])  : 10;
  int   n_probe              = (argc > 4)  ? std::stoi(argv[4])  : 16;
  int   ef                   = (argc > 5)  ? std::stoi(argv[5])  : 60;
  int   n_cluster_seeds      = (argc > 6)  ? std::stoi(argv[6])  : 128;
  int   presort_seed_mult    = (argc > 7)  ? std::stoi(argv[7])  : 0;
  int   crinn                = (argc > 8)  ? std::stoi(argv[8])  : -1;
  float beam_rpq_gate_margin = (argc > 9)  ? std::stof(argv[9])  : -1.0f;
  float term_eps_fp16        = (argc > 10) ? std::stof(argv[10]) : -1.0f;
  int   n_threads            = (argc > 11) ? std::stoi(argv[11]) : 4;
  std::string beam_mode_str  = (argc > 12) ? argv[12] : "auto";

  fprintf(stderr, "[Load] ArcFlareIndex from: %s\n", idx_dir);
  ArcFlare::ArcFlareIndex idx =
      ArcFlare::ArcFlareIndex::load(std::string(idx_dir) + "/aqindex");
  idx.loadMultiTier(idx_dir);

  ArcFlare::SearchParameters params;
  params.k = k;
  if (n_probe > 0)          params.n_probe          = n_probe;
  if (ef > 0)               params.ef               = ef;
  if (n_cluster_seeds > 0)  params.n_cluster_seeds  = n_cluster_seeds;
  params.presort_seed_mult      = presort_seed_mult;
  params.crinn_no_improve_limit = crinn;
  params.beam_rpq_gate_margin   = beam_rpq_gate_margin;
  params.term_eps_fp16          = term_eps_fp16;
  if      (beam_mode_str == "fp16") params.beam_mode = ArcFlare::BeamMode::FP16;
  else if (beam_mode_str == "sq8")  params.beam_mode = ArcFlare::BeamMode::SQ8;
  else if (beam_mode_str == "sq4")  params.beam_mode = ArcFlare::BeamMode::SQ4;
  else if (beam_mode_str == "sq2")  params.beam_mode = ArcFlare::BeamMode::SQ2;
  // else: Auto (default)

  const int D_eff = idx.dEff();

  fprintf(stderr, "[Load] HDF5 from: %s\n", hdf5_path);
  H5FloatDataset test_ds = h5_read_float(hdf5_path, "test");
  H5IntDataset   gt_ds   = h5_read_int(hdf5_path, "neighbors");
  const int nq = test_ds.n_rows;
  const int D  = test_ds.n_cols;
  fprintf(stderr,
          "  nq=%d  D=%d  D_eff=%d  k=%d  n_probe=%d  ef=%d"
          "  ncs=%d  psm=%d  crinn=%d  rpqgm=%.2f  eps=%.2f  beam=%s  threads=%d\n",
          nq, D, D_eff, k, n_probe, ef, n_cluster_seeds, presort_seed_mult,
          crinn, beam_rpq_gate_margin, term_eps_fp16, beam_mode_str.c_str(), n_threads);

  std::vector<std::vector<float>> queries(nq, std::vector<float>(D_eff, 0.f));
  for (int qi = 0; qi < nq; ++qi) {
    const float *src = test_ds.data.data() + (size_t)qi * D;
    std::copy(src, src + D, queries[qi].begin());
  }

  // Warmup
  const int WARMUP = std::min(200, nq);
  {
    ArcFlare::SearchContext warm_ctx;
    for (int qi = 0; qi < WARMUP; ++qi)
      idx.search(queries[qi % nq], params, warm_ctx);
  }

  // Parallel benchmark
  std::vector<std::vector<int>> results(nq);
  std::vector<double> latencies(nq, 0.0);
  std::atomic<int> next_qi{0};
  std::vector<std::thread> threads;
  threads.reserve(n_threads);

  const double t_start = now_us();
  for (int t = 0; t < n_threads; ++t) {
    threads.emplace_back([&]() {
      ArcFlare::SearchContext ctx;
      for (;;) {
        int qi = next_qi.fetch_add(1, std::memory_order_relaxed);
        if (qi >= nq) break;
        const double t0 = now_us();
        auto sr = idx.search(queries[qi], params, ctx);
        const double t1 = now_us();
        latencies[qi] = t1 - t0;
        results[qi].resize(sr.size());
        for (int i = 0; i < (int)sr.size(); ++i)
          results[qi][i] = (int)sr[i].id;
      }
    });
  }
  for (auto &th : threads) th.join();
  const double elapsed_s = (now_us() - t_start) / 1e6;

  const double qps    = nq / elapsed_s;
  const double recall = compute_recall_k(gt_ds, results, k);
  std::vector<double> lats = latencies;
  std::sort(lats.begin(), lats.end());
  const double p50 = lats[(size_t)(nq * 0.50)];
  const double p99 = lats[(size_t)(nq * 0.99)];

  printf("=== ANN-Benchmarks Result ===\n");
  printf("Index   : %s\n", idx_dir);
  printf("Dataset : %s  nq=%d  D=%d  D_eff=%d\n", hdf5_path, nq, D, D_eff);
  printf("Config  : k=%d  n_probe=%d  ef=%d  ncs=%d  psm=%d"
         "  crinn=%d  rpqgm=%.2f  eps=%.2f  threads=%d\n",
         k, n_probe, ef, n_cluster_seeds, presort_seed_mult,
         crinn, beam_rpq_gate_margin, term_eps_fp16, n_threads);
  printf("recall@%d  = %.4f%s\n", k, recall,
         recall >= 0.99 ? "  *** >=0.99 ***" : "");
  printf("agg_QPS   = %.0f\n", qps);
  printf("P50(us)   = %.1f\n", p50);
  printf("P99(us)   = %.1f\n", p99);

  return (recall >= 0.99) ? 0 : 1;
}
