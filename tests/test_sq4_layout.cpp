// tests/test_sq4_layout.cpp
//
// SQ4 record-layout guard (T-sq4-layout). Each node's SQ4 codes and SQ4Meta must live in ONE
// 16B-aligned record so a neighbor evaluation touches one contiguous region instead of two
// independent random cache lines. The ON-DISK format (sq4.bin) must not change, and search
// results must not depend on the in-memory layout.
//   1. contiguity: record base 16B-aligned, meta inside the same record as its codes.
//   2. sq4.bin written by saveMultiTier == bytes reconstructed from the accessors in the
//      documented format  [u64 n][u32 stride][n*stride codes][n max][n norm][n min].
//   3. save -> load round trip: SQ4 records and SQ4-beam search results bit-identical.
//   4. insert() growth keeps the invariant for new nodes.
//   5. a corrupt sq4.bin (stride not 16B-multiple / not the expected code size / n larger than the
//      file) disables SQ4 on load instead of misaligning the record cast or over-allocating.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
// SQ4 stores are private; reached via `#define private public` (deps included first).
#define private public
#include "arcflare/Index.hpp"
#undef private
#include "qcb_test_common.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <unistd.h>

using namespace ArcFlare;
using namespace qcbtest;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); ++g_fail; } } while (0)

static void checkContiguous(const ArcFlareIndex& idx, size_t n, const char* tag) {
    const size_t rs = idx.sq4RecordStride();
    const size_t cs = (size_t)idx.sq4_stride_;
    CHECK(rs >= cs + sizeof(ArcFlareIndex::SQ4Meta), "%s: record stride %zu too small for codes %zu + meta", tag, rs, cs);
    CHECK(rs % 16 == 0, "%s: record stride %zu not a multiple of 16", tag, rs);
    size_t bad = 0;
    for (uint32_t i = 0; i < n && bad < 5; ++i) {
        const auto* c = idx.sq4CodesAt(i);
        const auto* m = reinterpret_cast<const uint8_t*>(&idx.sq4MetaAt(i));
        const bool ok = (reinterpret_cast<uintptr_t>(c) % 16 == 0) && m >= c &&
                        (size_t)(m - c) + sizeof(ArcFlareIndex::SQ4Meta) <= rs &&
                        (i == 0 || (size_t)(c - idx.sq4CodesAt(i - 1)) == rs);
        if (!ok) { ++bad; std::printf("  %s: node %u codes=%p meta=%p (stride %zu)\n", tag, i, (const void*)c, (const void*)m, rs); }
    }
    CHECK(bad == 0, "%s: %zu nodes violate the contiguity invariant", tag, bad);
}

static std::vector<uint8_t> readFile(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

static std::vector<uint8_t> expectedSq4Bin(const ArcFlareIndex& idx) {
    const uint64_t n = idx.sq4NodeCount();
    const uint32_t st = (uint32_t)idx.sq4_stride_;
    std::vector<uint8_t> out;
    auto put = [&](const void* p, size_t len) { out.insert(out.end(), (const uint8_t*)p, (const uint8_t*)p + len); };
    put(&n, 8); put(&st, 4);
    for (uint32_t i = 0; i < n; ++i) put(idx.sq4CodesAt(i), st);
    for (uint32_t i = 0; i < n; ++i) put(&idx.sq4MetaAt(i).max, 4);
    for (uint32_t i = 0; i < n; ++i) put(&idx.sq4MetaAt(i).norm, 4);
    for (uint32_t i = 0; i < n; ++i) put(&idx.sq4MetaAt(i).min, 4);
    return out;
}

static std::vector<uint32_t> run(const ArcFlareIndex& idx, const std::vector<std::vector<float>>& qs) {
    std::vector<uint32_t> out;
    SearchParameters p; p.k = 10; p.ef = 64; p.n_cluster_probe = 8; p.beam_mode = BeamMode::SQ4;
    SearchContext ctx;
    for (const auto& q : qs) {
        auto r = idx.search(q, p, ctx);
        for (int j = 0; j < 10; ++j) {
            uint32_t id = 0xFFFFFFFFu, db = 0xFFFFFFFFu;
            if (j < (int)r.size()) { id = r[j].id; std::memcpy(&db, &r[j].distance, 4); }
            out.push_back(id); out.push_back(db);
        }
    }
    return out;
}

int main() {
    constexpr int D = 128, N = 600;
    auto ds = clusteredVecs(N, D, 42);
    auto qs = clusteredVecs(40, D, 99);
    ArcFlareIndex idx = buildMT(ds, D);
#ifndef AF_SQ4
    if (!idx.hasSQ4()) {
        std::printf("test_sq4_layout: SKIP (built with AF_SQ4=OFF)\n");
        return 77;
    }
#endif
    CHECK(idx.hasSQ4(), "SQ4 store not built (AF_SQ4=OFF?)");
    if (!idx.hasSQ4()) return 1;
    CHECK(idx.sq4NodeCount() == (size_t)N, "node count %zu", idx.sq4NodeCount());

    checkContiguous(idx, N, "build");

    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("test_sq4_layout_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    idx.save((dir / "index.bin").string());
    idx.saveMultiTier(dir.string());
    auto got = readFile((dir / "sq4.bin").string());
    auto want = expectedSq4Bin(idx);
    CHECK(got == want, "sq4.bin differs from documented on-disk format (got %zu bytes, want %zu)", got.size(), want.size());
    CHECK(got.size() == 12 + (size_t)N * (idx.sq4_stride_ + 12), "sq4.bin size %zu", got.size());

    auto ref = run(idx, qs);
    {
        ArcFlareIndex L = ArcFlareIndex::load((dir / "index.bin").string());
        L.loadMultiTier(dir.string());
        CHECK(L.hasSQ4() && L.sq4NodeCount() == (size_t)N, "loaded index lacks SQ4");
        checkContiguous(L, N, "load");
        CHECK(expectedSq4Bin(L) == want, "loaded SQ4 records differ");
        CHECK(run(L, qs) == ref, "SQ4 search results differ after save/load");
    }

    // insert() growth path: new nodes must land in the same contiguous layout.
    auto extra = clusteredVecs(20, D, 1234);
    for (const auto& v : extra) idx.insert(v);
    CHECK(idx.sq4NodeCount() == (size_t)N + extra.size(), "node count after insert %zu", idx.sq4NodeCount());
    checkContiguous(idx, N + extra.size(), "insert");
    for (uint32_t i = 0; i < (uint32_t)N; ++i)  // old nodes unchanged by growth
        if (std::memcmp(idx.sq4CodesAt(i), want.data() + 12 + (size_t)i * idx.sq4_stride_, idx.sq4_stride_) != 0) {
            CHECK(false, "node %u codes changed by growth", i); break;
        }

    // Corrupt sq4.bin header: load must not crash and must leave SQ4 disabled.
    struct Bad { const char* name; uint64_t n; uint32_t st; };
    const uint32_t okst = (uint32_t)idx.sq4_stride_;
    for (const Bad& bd : {Bad{"stride%16!=0", (uint64_t)N, okst + 8}, Bad{"stride!=expected", (uint64_t)N, okst + 16},
                          Bad{"n>file", (uint64_t)1 << 40, okst}}) {
        const fs::path d2 = dir.string() + "_bad";  // sibling: copying into a subdir of itself recurses
        fs::remove_all(d2);
        fs::copy(dir, d2, fs::copy_options::recursive);
        {
            std::fstream f(d2 / "sq4.bin", std::ios::in | std::ios::out | std::ios::binary);
            f.write(reinterpret_cast<const char*>(&bd.n), 8);
            f.write(reinterpret_cast<const char*>(&bd.st), 4);
        }
        ArcFlareIndex L = ArcFlareIndex::load((d2 / "index.bin").string());
        L.loadMultiTier(d2.string());
        CHECK(!L.hasSQ4(), "corrupt sq4.bin (%s) still enabled SQ4", bd.name);
        fs::remove_all(d2);
    }

    fs::remove_all(dir);
    std::printf(g_fail ? "FAILED (%d)\n" : "OK\n", g_fail);
    return g_fail ? 1 : 0;
}
