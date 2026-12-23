#include "arcflare/ArcFlare.hpp"

#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

int main() {
    constexpr size_t N = 1000;
    constexpr int D = 32;
    std::mt19937_64 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> data(N * D);
    for (auto& x : data) x = dist(rng);

    ArcFlare::Config cfg;
    cfg.dimension = D;
    cfg.metric = ArcFlare::Metric::L2;
    ArcFlare::Index idx(cfg);
    idx.build(data.data(), N);

    for (uint32_t i = 0; i < N; ++i) {
        idx.setAttrInt(i, "group", static_cast<int64_t>(i % 10));
        idx.setAttrDouble(i, "score", static_cast<double>(i));
    }

    ArcFlare::SearchConfig sc;
    sc.k = 5;
    sc.ef = 64;

    // 1. Unified search() with declarative Filter AST
    auto expr = ArcFlare::Filter::eq("group", int64_t{3}) && ArcFlare::Filter::between("score", 100.0, 500.0);
    auto r1 = idx.search(data.data(), expr, sc);
    if (r1.size() != 5) {
        std::cerr << "expected 5 AST results, got " << r1.size() << "\n";
        return 1;
    }

    // 2. Zero-allocation searchInto() with FilterView bitset
    std::vector<uint64_t> mask((N + 63) / 64, 0ULL);
    for (size_t i = 0; i < N; i += 2) mask[i >> 6] |= (1ULL << (i & 63));
    ArcFlare::SearchContext ctx;
    std::vector<uint32_t> ids(sc.k);
    std::vector<float> dists(sc.k);
    idx.searchInto(data.data(), ArcFlare::FilterView::fromBitset(mask.data(), N), sc, ctx, ids.data(), dists.data());
    for (uint32_t id : ids) {
        if ((id % 2) != 0) {
            std::cerr << "filtered id " << id << " is not even\n";
            return 1;
        }
    }

    std::cout << "filtered_search example passed (top id=" << ids[0] << ")\n";
    return 0;
}
