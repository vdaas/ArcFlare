// tests/bench_experiment_common.hpp
// Shared parallel benchmark loop for experiment sweep binaries.
// Included by bench_fp16_early_exit.cpp, bench_aniso_rpq.cpp, bench_finger.cpp.
#pragma once
#include "arcflare/Index.hpp"
#include "hdf5_io.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

namespace BenchExp {

static inline double now_us() {
    using namespace std::chrono;
    return duration<double, std::micro>(
        steady_clock::now().time_since_epoch()).count();
}

struct Result {
    double recall  = 0.0;
    double qps     = 0.0;
    double p50_us  = 0.0;
    double p99_us  = 0.0;
};

// Run benchmark: warmup then parallel query loop.
// params is taken by value so callers can freely mutate per-sweep.
static Result run(ArcFlare::ArcFlareIndex& idx,
                  const std::vector<std::vector<float>>& queries,
                  const H5IntDataset& gt,
                  ArcFlare::SearchParameters params,
                  int k, int n_threads) {
    const int nq = static_cast<int>(queries.size());

    // Warmup: single-threaded to avoid cold-start bias.
    {
        ArcFlare::SearchContext wctx;
        const int nwarm = std::min(200, nq);
        for (int qi = 0; qi < nwarm; ++qi)
            idx.search(queries[qi % nq], params, wctx);
    }

    std::vector<std::vector<int>> results(nq);
    std::vector<double> latencies(nq, 0.0);
    std::atomic<int> next_qi{0};
    std::vector<std::thread> threads;
    threads.reserve(n_threads);

    const double t0 = now_us();
    for (int t = 0; t < n_threads; ++t) {
        threads.emplace_back([&]() {
            ArcFlare::SearchContext ctx;
            for (;;) {
                int qi = next_qi.fetch_add(1, std::memory_order_relaxed);
                if (qi >= nq) break;
                const double ts = now_us();
                auto sr = idx.search(queries[qi], params, ctx);
                latencies[qi] = now_us() - ts;
                results[qi].resize(sr.size());
                for (int i = 0; i < (int)sr.size(); ++i)
                    results[qi][i] = static_cast<int>(sr[i].id);
            }
        });
    }
    for (auto& th : threads) th.join();
    const double elapsed_s = (now_us() - t0) / 1e6;

    std::vector<double> lats = latencies;
    std::sort(lats.begin(), lats.end());

    return {
        compute_recall_k(gt, results, k),
        nq / elapsed_s,
        lats[static_cast<size_t>(nq * 0.50)],
        lats[static_cast<size_t>(nq * 0.99)],
    };
}

} // namespace BenchExp
