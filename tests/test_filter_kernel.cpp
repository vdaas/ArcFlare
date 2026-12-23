#include "arcflare/Filter.hpp"

#include <cassert>
#include <cstdint>
#include <random>
#include <vector>

using namespace ArcFlare;

static void verify_n(size_t n, bool invert, bool with_tomb, uint64_t seed) {
    const size_t n_words = (n + 63u) >> 6;
    std::mt19937_64 rng(seed);
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> allow(std::max<size_t>(1u, n_words), 0ULL);
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> tomb(std::max<size_t>(1u, n_words), 0ULL);
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> out(std::max<size_t>(1u, n_words), 0ULL);

    for (size_t w = 0; w < n_words; ++w) {
        allow[w] = rng();
        tomb[w] = with_tomb ? rng() : 0ULL;
    }

    const size_t pop = fuseAllowAndNotTomb(allow.data(), with_tomb ? tomb.data() : nullptr, out.data(), n, invert);

    std::vector<uint32_t> expected_ids;
    for (size_t i = 0; i < n; ++i) {
        const bool a = ((allow[i >> 6] >> (i & 63u)) & 1ULL) != 0ULL;
        const bool t = with_tomb && (((tomb[i >> 6] >> (i & 63u)) & 1ULL) != 0ULL);
        const bool pass = (invert ? !a : a) && !t;
        assert(testBit(out.data(), n, static_cast<uint32_t>(i)) == pass);
        if (pass) expected_ids.push_back(static_cast<uint32_t>(i));
    }
    assert(pop == expected_ids.size());

    // Unused tail bits in final word must be masked to 0
    if (n > 0 && (n & 63u) != 0) {
        const uint64_t tail_mask = (1ULL << (n & 63u)) - 1ULL;
        assert((out[n_words - 1] & ~tail_mask) == 0ULL);
    }

    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> extracted(n + 16u, 0u);
    const size_t ext_cnt = extractSetBits(out.data(), n, extracted.data());
    assert(ext_cnt == expected_ids.size());
    for (size_t i = 0; i < ext_cnt; ++i) {
        assert(extracted[i] == expected_ids[i]);
    }
}

int main() {
    const size_t sizes[] = {0, 1, 7, 63, 64, 65, 511, 512, 513, 1024, 2051};
    uint64_t seed = 100;
    for (size_t n : sizes) {
        for (bool inv : {false, true}) {
            for (bool tomb : {false, true}) {
                verify_n(n, inv, tomb, ++seed);
            }
        }
    }
    return 0;
}
