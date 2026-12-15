// include/arcflare/TlsVisited.hpp
// O(visited) thread-local bitset with RAII cleanup for graph traversal.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ArcFlare {

struct TlsVisitedState {
    std::vector<uint64_t> bits;
    std::vector<uint32_t> touched;
};

class ScopedVisitedBitset {
public:
    ScopedVisitedBitset(TlsVisitedState& st, size_t n_nodes) : st_(st) {
        const size_t words = (n_nodes + 63u) >> 6;
        if (st_.bits.size() < words) st_.bits.assign(words, 0ull);
        st_.touched.clear();
    }

    ~ScopedVisitedBitset() {
        for (uint32_t w : st_.touched) st_.bits[w] = 0ull;
        st_.touched.clear();
    }

    ScopedVisitedBitset(const ScopedVisitedBitset&) = delete;
    ScopedVisitedBitset& operator=(const ScopedVisitedBitset&) = delete;

    [[nodiscard]] bool contains(uint32_t u) const noexcept {
        const uint32_t w = u >> 6;
        const uint64_t m = 1ull << (u & 63u);
        return (st_.bits[w] & m) != 0;
    }

    void mark(uint32_t u) {
        const uint32_t w = u >> 6;
        const uint64_t m = 1ull << (u & 63u);
        if (st_.bits[w] == 0) st_.touched.push_back(w);
        st_.bits[w] |= m;
    }

    [[nodiscard]] bool test_and_set(uint32_t u) {
        const uint32_t w = u >> 6;
        const uint64_t m = 1ull << (u & 63u);
        const uint64_t prev = st_.bits[w];
        if ((prev & m) != 0) return true;
        if (prev == 0) st_.touched.push_back(w);
        st_.bits[w] = prev | m;
        return false;
    }

    [[nodiscard]] size_t touchedWords() const noexcept { return st_.touched.size(); }

private:
    TlsVisitedState& st_;
};

}  // namespace ArcFlare
