// tests/bench_save_load.cpp
//
// Times ArcFlareIndex::save() and ::load() on a synthetic mid-size index (no dataset needed).
// Usage: bench_save_load <n> <dim> <file> [reps]
// The index is built once with insertBatch (not timed), then save and load are each timed `reps`
// times (default 5) with a warm page cache; min and median are printed. With n == 0 the index is
// instead loaded from <file> (dim is ignored), which skips the build. Build the same source against
// two library revisions to compare writer/loader cost.
#include "arcflare/Index.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static void report(const char* what, std::vector<double> t) {
    std::sort(t.begin(), t.end());
    std::printf("%-5s min %.1f ms  median %.1f ms  (n=%zu)\n", what, t.front(), t[t.size() / 2], t.size());
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <n> <dim> <file> [reps]\n", argv[0]);
        return 2;
    }
    const int n = std::atoi(argv[1]), dim = std::atoi(argv[2]);
    const std::string path = argv[3];
    const int reps = argc > 4 ? std::atoi(argv[4]) : 5;
    if (n < 0 || reps <= 0 || (n > 0 && (dim <= 0 || dim % 64 != 0))) {
        std::fprintf(stderr, "n>=0, reps>0 and (n==0 or dim a positive multiple of 64) required\n");
        return 2;
    }

    auto build = [&]() {
        std::mt19937 rng(1);
        std::normal_distribution<float> g(0.f, 1.f);
        std::vector<float> flat(static_cast<size_t>(n) * dim);
        for (auto& x : flat) x = g(rng);

        ArcFlare::ArcFlareIndex::Property prop;
        prop.dimension = dim;
        ArcFlare::SignQuantizer bq;
        bq.init(dim);
        bq.setRandomRotation(42);
        std::vector<const float*> ptrs;
        for (int i = 0; i < std::min(n, 2000); ++i) ptrs.push_back(flat.data() + static_cast<size_t>(i) * dim);
        bq.calibrateTau(ptrs, 500, prop.metric);
        ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::make_unique<ArcFlare::SoAGraph>(dim / 64), {}, {});
        idx.insertBatch(flat.data(), n, 0);
        return idx;
    };
    ArcFlare::ArcFlareIndex idx = n > 0 ? build() : ArcFlare::ArcFlareIndex::load(path);
    const size_t nodes = idx.nodeCount();

    std::vector<double> ts, tl;
    for (int r = 0; r < reps; ++r) {
        auto t0 = Clock::now();
        idx.save(path);
        auto t1 = Clock::now();
        ts.push_back(ms(t0, t1));
    }
    for (int r = 0; r < reps; ++r) {
        auto t0 = Clock::now();
        auto loaded = ArcFlare::ArcFlareIndex::load(path);
        auto t1 = Clock::now();
        tl.push_back(ms(t0, t1));
        if (loaded.nodeCount() != nodes) {
            std::fprintf(stderr, "node count mismatch\n");
            return 1;
        }
    }
    report("save", ts);
    report("load", tl);
    return 0;
}
