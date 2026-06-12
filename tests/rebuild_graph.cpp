// tests/rebuild_graph.cpp
// Load an existing ArcFlare index and run rebuildGraphSelf (with optional parameters),
// then save back. Useful to improve graph quality without re-running the full build.
//
// Usage: rebuild_graph <index_dir> [rebuild_k=50] [gamma=0.30] [n_threads=0]
//                      [alpha=1.2] [max_edges=64] [n_passes=1]
#include "arcflare/Index.h"

#include <chrono>
#include <cstdio>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

static double now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: %s <index_dir> [rebuild_k=50] [gamma=0.30] [n_threads=0]"
            " [alpha=1.2] [max_edges=64] [n_passes=1]\n",
            argv[0]);
        return 1;
    }
    const char* dir     = argv[1];
    int   rebuild_k  = (argc > 2) ? std::stoi(argv[2]) : 50;
    float gamma      = (argc > 3) ? std::stof(argv[3]) : 0.30f;
    int   n_threads  = (argc > 4) ? std::stoi(argv[4]) : 0;
    float alpha      = (argc > 5) ? std::stof(argv[5]) : 1.2f;
    int   max_edges  = (argc > 6) ? std::stoi(argv[6]) : 64;
    int   n_passes   = (argc > 7) ? std::stoi(argv[7]) : 1;

#ifdef _OPENMP
    if (n_threads <= 0) n_threads = omp_get_max_threads();
#else
    n_threads = 1;
#endif

    fprintf(stderr, "[rebuild_graph] dir=%s  rebuild_k=%d  gamma=%.2f  n_threads=%d"
            "  alpha=%.2f  max_edges=%d  n_passes=%d\n",
            dir, rebuild_k, gamma, n_threads, alpha, max_edges, n_passes);

    double t0 = now_sec();
    fprintf(stderr, "[Load] loading index from %s...\n", dir);
    ArcFlare::ArcFlareIndex idx = ArcFlare::ArcFlareIndex::load(
        std::string(dir) + "/aqindex");
    idx.loadMultiTier(dir);
    fprintf(stderr, "  Loaded %zu vectors (%.2fs)\n", idx.size(), now_sec() - t0);

    // Pass 0: brute-force intra-cluster KNN (breaks bad-graph→bad-search cycle)
    fprintf(stderr, "[rebuildGraphBruteForce] building true KNN from intra-cluster pairs...\n");
    t0 = now_sec();
    idx.rebuildGraphBruteForce(rebuild_k, n_threads, alpha, max_edges);
    fprintf(stderr, "  BruteForce done in %.2fs\n", now_sec() - t0);

    // Subsequent passes: ADC-search refinement (now graph is navigable)
    for (int pass = 0; pass < n_passes; ++pass) {
        fprintf(stderr, "[rebuildGraphSelf] pass %d/%d  k=%d...\n",
                pass + 1, n_passes, rebuild_k);
        t0 = now_sec();
        idx.rebuildGraphSelf(rebuild_k, gamma, n_threads, alpha, max_edges);
        fprintf(stderr, "  Pass %d done in %.2fs\n", pass + 1, now_sec() - t0);
    }

    t0 = now_sec();
    fprintf(stderr, "[Save] writing back to %s...\n", dir);
    idx.save(std::string(dir) + "/aqindex");
    idx.saveMultiTier(dir);
    fprintf(stderr, "  Save done in %.2fs\n", now_sec() - t0);
    fprintf(stderr, "[Done] index size=%zu\n", idx.size());
    return 0;
}
