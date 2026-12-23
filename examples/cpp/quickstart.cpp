// examples/cpp/quickstart.cpp
// Fastest-path C++ quickstart using Config / SearchConfig, zero-alloc searchInto, and searchBatch.
#include "arcflare/ArcFlare.hpp"

#include <iostream>
#include <random>
#include <vector>

int main() {
    constexpr int N = 2000;
    constexpr int D = 128;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> data(static_cast<size_t>(N) * D);
    for (float& v : data) v = nd(rng);

    // Simple primary configuration: only dimension, metric, graph degree, build beam, quantizer.
    ArcFlare::Config cfg;
    cfg.dimension = D;
    cfg.metric = ArcFlare::Metric::L2; // or Cosine, InnerProduct, Hamming
    cfg.m = 24;
    cfg.ef_construction = 200;

    ArcFlare::Index index(cfg);
    index.build(data.data(), N);

    // 1) Simple single-query search
    ArcFlare::SearchConfig sc;
    sc.k = 10;
    sc.ef = 64;
    auto hits = index.search(data.data(), sc);
    if (hits.empty()) return 1;
    std::cout << "quickstart top-1 id=" << hits[0].id << " dist=" << hits[0].distance << "\n";

    // 2) Zero-allocation single-query hot path (reuse SearchContext & output buffers)
    ArcFlare::SearchContext ctx;
    std::vector<uint32_t> ids(sc.k);
    std::vector<float> dists(sc.k);
    index.searchInto(data.data() + D, sc, ctx, ids.data(), dists.data());
    std::cout << "searchInto top-1 id=" << ids[0] << " dist=" << dists[0] << "\n";

    // 3) Parallel batch search across all OpenMP threads
    constexpr size_t NQ = 16;
    std::vector<uint32_t> b_ids(NQ * sc.k);
    std::vector<float> b_dists(NQ * sc.k);
    index.searchBatch(data.data(), NQ, sc, b_ids.data(), b_dists.data());
    std::cout << "searchBatch query[5] top-1 id=" << b_ids[5 * sc.k] << "\n";
    return 0;
}
