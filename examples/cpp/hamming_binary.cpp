// examples/cpp/hamming_binary.cpp
// Binary Hamming search via the unified ArcFlare::Config(Metric::Hamming).
#include "arcflare/ArcFlare.hpp"

#include <iostream>
#include <random>
#include <vector>

int main() {
    constexpr int N    = 2000;
    constexpr int BITS = 512; // bit count (must be divisible by 8)
    constexpr int ROW_BYTES = BITS / 8;

    std::mt19937 rng(7);
    std::vector<uint8_t> packed(static_cast<size_t>(N) * ROW_BYTES);
    for (uint8_t& b : packed) b = static_cast<uint8_t>(rng() & 0xFFu);

    ArcFlare::Config cfg;
    cfg.dimension       = BITS;
    cfg.metric          = ArcFlare::Metric::Hamming;
    cfg.m               = 24;
    cfg.ef_construction = 200;

    ArcFlare::Index index(cfg);
    index.buildBinary(packed.data(), N);

    ArcFlare::SearchConfig sc;
    sc.k  = 10;
    sc.ef = 100;
    auto hits = index.searchBinary(packed.data() + 3 * ROW_BYTES, sc);
    std::cout << "hamming top-1 id=" << hits[0].id << " dist=" << hits[0].distance << "\n";
    return 0;
}
