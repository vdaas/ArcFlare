// tests/test_binary_index.cpp
#include "arcflare/BinaryIndex.hpp"
#include "arcflare/HammingSIMD.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <set>
#include <vector>

namespace {

uint32_t scalarHammingBytes(const uint8_t* a, const uint8_t* b, size_t nbytes) {
    uint32_t total = 0;
    for (size_t i = 0; i < nbytes; ++i) {
        total += static_cast<uint32_t>(std::popcount(static_cast<uint8_t>(a[i] ^ b[i])));
    }
    return total;
}

void testSimdParity() {
    std::mt19937_64 rng(12345);
    for (size_t nb : {size_t{1}, size_t{7}, size_t{8}, size_t{16}, size_t{32},
                      size_t{64}, size_t{96}, size_t{128}, size_t{131},
                      size_t{192}, size_t{256}, size_t{384}, size_t{512}}) {
        const size_t words = (nb + 7) / 8;
        std::vector<uint8_t> ba(nb), bb0(nb), bb1(nb), bb2(nb), bb3(nb);
        for (size_t i = 0; i < nb; ++i) {
            ba[i]  = static_cast<uint8_t>(rng());
            bb0[i] = static_cast<uint8_t>(rng());
            bb1[i] = static_cast<uint8_t>(rng());
            bb2[i] = static_cast<uint8_t>(rng());
            bb3[i] = static_cast<uint8_t>(rng());
        }
        auto pack = [&](const std::vector<uint8_t>& src) {
            std::vector<uint64_t> w(words, 0);
            std::memcpy(w.data(), src.data(), nb);
            return w;
        };
        auto wa = pack(ba), wb0 = pack(bb0), wb1 = pack(bb1), wb2 = pack(bb2), wb3 = pack(bb3);
        assert(ArcFlare::hammingDist(wa.data(), wb0.data(), words) == scalarHammingBytes(ba.data(), bb0.data(), nb));
        uint32_t d4[4]{};
        ArcFlare::hammingDist4x(wa.data(), wb0.data(), wb1.data(), wb2.data(), wb3.data(), words, d4);
        assert(d4[0] == scalarHammingBytes(ba.data(), bb0.data(), nb));
        assert(d4[1] == scalarHammingBytes(ba.data(), bb1.data(), nb));
        assert(d4[2] == scalarHammingBytes(ba.data(), bb2.data(), nb));
        assert(d4[3] == scalarHammingBytes(ba.data(), bb3.data(), nb));
    }
}

void testBuildRecallAndDynamic(size_t nb, int n_threads, bool reorder) {
    constexpr size_t N = 1500;
    constexpr size_t NQ = 30;
    constexpr int K = 10;
    std::mt19937_64 rng(777 + nb + static_cast<size_t>(n_threads));

    // Clustered binary data so NN structure is non-trivial
    std::vector<uint8_t> data(N * nb);
    std::vector<uint8_t> centers(16 * nb);
    for (auto& c : centers) c = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < N; ++i) {
        const uint8_t* c = centers.data() + (i % 16) * nb;
        for (size_t j = 0; j < nb; ++j) {
            // Flip ~12% of bits from cluster center
            uint8_t mask = 0;
            for (int b = 0; b < 8; ++b) {
                if ((rng() & 7) == 0) mask |= static_cast<uint8_t>(1u << b);
            }
            data[i * nb + j] = c[j] ^ mask;
        }
    }

    ArcFlare::BinaryIndex idx(nb);
    ArcFlare::BinaryBuildParams bp;
    bp.M = 24;
    bp.ef_construction = 128;
    bp.n_threads = n_threads;
    bp.reorder = reorder;
    idx.build(data.data(), N, bp);
    assert(idx.size() == N);
    assert(idx.liveSize() == N);

    double recall_sum = 0.0;
    std::vector<int64_t> got(K);
    std::vector<uint32_t> got_d(K);
    for (size_t qi = 0; qi < NQ; ++qi) {
        std::vector<uint8_t> q(nb);
        const uint8_t* c = centers.data() + (qi % 16) * nb;
        for (size_t j = 0; j < nb; ++j) {
            uint8_t mask = 0;
            for (int b = 0; b < 8; ++b) {
                if ((rng() & 7) == 0) mask |= static_cast<uint8_t>(1u << b);
            }
            q[j] = c[j] ^ mask;
        }
        std::vector<uint32_t> all_d(N);
        for (size_t i = 0; i < N; ++i) {
            all_d[i] = scalarHammingBytes(q.data(), data.data() + i * nb, nb);
        }
        std::vector<uint32_t> sorted_d = all_d;
        std::nth_element(sorted_d.begin(), sorted_d.begin() + K - 1, sorted_d.end());
        const uint32_t kth = sorted_d[K - 1];

        const int cnt = idx.searchSingle1T(q.data(), K, 128, got.data(), got_d.data());
        assert(cnt == K);
        std::set<int64_t> uniq;
        int hits = 0;
        for (int i = 0; i < K; ++i) {
            assert(got[i] >= 0 && static_cast<size_t>(got[i]) < N);
            assert(uniq.insert(got[i]).second);
            assert(got_d[i] == all_d[static_cast<size_t>(got[i])]);
            if (got_d[i] <= kth) ++hits;
        }
        recall_sum += static_cast<double>(hits) / K;
    }
    const double mean_rec = recall_sum / NQ;
    assert(mean_rec >= 0.95);

    // Dynamic insert + remove + save/load
    std::vector<uint8_t> extra(nb, 0xAA);
    const uint32_t new_id = idx.insert(extra.data());
    assert(new_id == N);
    assert(idx.size() == N + 1);
    assert(idx.liveSize() == N + 1);
    int cnt = idx.searchSingle1T(extra.data(), 1, 64, got.data(), got_d.data());
    assert(cnt == 1 && got[0] == static_cast<int64_t>(new_id) && got_d[0] == 0);

    assert(idx.remove(new_id));
    assert(!idx.remove(new_id));
    assert(idx.liveSize() == N);
    cnt = idx.searchSingle1T(extra.data(), K, 64, got.data(), got_d.data());
    assert(cnt == K);
    for (int i = 0; i < K; ++i) {
        assert(got[i] != static_cast<int64_t>(new_id));
    }

    const auto tmp = std::filesystem::temp_directory_path() / "af_binary_test.bin";
    idx.save(tmp.string());
    ArcFlare::BinaryIndex idx2(nb);
    idx2.load(tmp.string());
    std::filesystem::remove(tmp);
    assert(idx2.size() == N + 1);
    assert(idx2.liveSize() == N);
    std::vector<int64_t> got2(K);
    idx2.searchSingle1T(extra.data(), K, 64, got2.data(), nullptr);
    assert(got == got2);

    // term_eps > 0 early termination returns valid sorted unique results
    std::vector<int64_t> got_eps(K);
    std::vector<uint32_t> dist_eps(K);
    const int cnt_eps = idx2.searchSingle1T(extra.data(), K, 64, got_eps.data(), dist_eps.data(), 0.05f);
    assert(cnt_eps == K);
    for (int i = 1; i < K; ++i) assert(dist_eps[i - 1] <= dist_eps[i]);
}

void testEdgeCases() {
    ArcFlare::BinaryIndex empty(16);
    std::vector<int64_t> out(5, 99);
    assert(empty.searchSingle1T(nullptr, 5, 10, out.data()) == 0);
    for (auto v : out) assert(v == -1);

    std::vector<uint8_t> one(16, 0x55);
    empty.build(one.data(), 1);
    assert(empty.searchSingle1T(one.data(), 5, 10, out.data()) == 1);
    assert(out[0] == 0 && out[1] == -1);
}

}  // namespace

int main() {
    testSimdParity();
    testBuildRecallAndDynamic(96, 1, true);   // 768-bit, 1T + BFS reorder
    testBuildRecallAndDynamic(128, 4, true);  // 1024-bit, 4T + BFS reorder
    testBuildRecallAndDynamic(67, 2, false);  // non-8-byte-aligned, 2T, no reorder
    testEdgeCases();
    std::printf("test_binary_index: ALL PASSED\n");
    return 0;
}
