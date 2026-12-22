// tests/test_degenerate_inputs.cpp
//
// Focused regressions for three defects found by the oracle fuzzer (tests/test_fuzz_oracle.cpp):
//   A. Angular query with fp32 |q|^2 <= 1e-12 was not normalized: ranking was right, reported distances were wrong.
//   B. Dimension 1: buildSQ4U() wrote past a 0-byte record (sq4u::stride_for(1) == 0) and loadMultiTier() rejected the
//      valid 1-entry mt_srht.bin header.
//   C. load() -> fixHoleTombstones() tombstoned genuine tiny vectors (norm^2 < 1e-12) together with true zero rows,
//      so size() shrank after save -> load. Only exact zero rows (all fp16 +-0) are holes. Angular build/insertBatch
//      stored tiny non-zero vectors as zeros (indistinguishable from holes); they are now normalized.
// Every positive check has a negative twin (corrupt header, zero rows still tombstoned, wrong id not returned).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/Sq4u.hpp"
#define private public
#include "arcflare/Index.hpp"
#undef private
#include "test_common.hpp"

namespace fs = std::filesystem;
using ArcFlare::ArcFlareIndex;
using ArcFlare::BeamMode;
using ArcFlare::MetricType;
using ArcFlare::SearchContext;
using ArcFlare::SearchParameters;
using ArcFlare::SearchResult;

static int g_failures = 0;
#define EXPECT_TRUE(c)                                                                                                 \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #c "\n";                                              \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)
#define EXPECT_EQ(a, b)                                                                                                \
    do {                                                                                                               \
        const auto va_ = (a);                                                                                          \
        const auto vb_ = (b);                                                                                          \
        if (!(va_ == vb_)) {                                                                                           \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #a " == " #b " (" << va_ << " vs " << vb_ << ")\n";   \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

ArcFlareIndex::Property makeProp(int D, MetricType m) {
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 4;
    prop.max_edges = 16;
    prop.k_clusters = 4;
    prop.metric = m;
    return prop;
}

std::string tmpDir(const char* tag) {
    const std::string d = (fs::temp_directory_path() / ("af_degen_" + std::string(tag))).string();
    fs::remove_all(d);
    fs::create_directories(d);
    return d;
}

ArcFlareIndex roundTrip(ArcFlareIndex& idx, const std::string& dir) {
    idx.save(dir + "/aqindex");
    idx.saveMultiTier(dir);
    auto loaded = ArcFlareIndex::load(dir + "/aqindex");
    loaded.loadMultiTier(dir);
    return loaded;
}

float rowNorm2(const ArcFlareIndex& idx, size_t row, int D) {
    float n2 = 0.f;
    for (int j = 0; j < D; ++j) {
        const float f = ArcFlare::fp16_to_float(idx.rawFlat()[row * D + j]);
        n2 += f * f;
    }
    return n2;
}

bool rowIsZeroBits(const ArcFlareIndex& idx, size_t row, int D) {
    for (int j = 0; j < D; ++j)
        if ((idx.rawFlat()[row * D + j] & 0x7fffu) != 0) return false;
    return true;
}

// ---- A: Angular tiny queries ----------------------------------------------------------------------------------
void testAngularTinyQuery() {
    const int D = 16;
    auto v = qcbtest::gaussianVecs(60, D, 7);
    auto prop = makeProp(D, MetricType::Angular);
    auto idx = qcbtest::buildMTWithProp(v, D, prop, true, 1, /*rpq_m=*/4);
    EXPECT_TRUE(idx.has_routing_pq_); // the scan_tier variant below needs it

    SearchParameters beam;
    beam.k = 5;
    SearchParameters scan;
    scan.k = 5;
    scan.scan_reorder = 64;
    for (const SearchParameters* sp : {&beam, &scan}) {
        SearchContext ref_ctx;
        const auto ref = idx.search(v[5], *sp, ref_ctx); // unit-scale query: the reference answer
        EXPECT_EQ(ref.size(), size_t(5));
        EXPECT_TRUE(!ref.empty() && ref[0].id == 5u);
        // 1e-7 -> |q|^2 ~ 1e-13 (the old threshold region), 1e-12 -> 1e-23, 1e-14 -> 1e-27: all scale-invariant now.
        for (const float s : {1e-7f, 1e-12f, 1e-14f}) {
            std::vector<float> q = v[5];
            for (auto& x : q) x *= s;
            SearchContext ctx;
            const auto r = idx.search(q, *sp, ctx);
            EXPECT_EQ(r.size(), ref.size());
            for (size_t i = 0; i < r.size() && i < ref.size(); ++i) {
                EXPECT_EQ(r[i].id, ref[i].id);
                EXPECT_TRUE(std::fabs(r[i].distance - ref[i].distance) < 2e-3f);
            }
            EXPECT_TRUE(!r.empty() && r[0].distance < 0.05f); // exact match; was 1.414 before the fix
        }
    }
    // Negative twin: a zero query is still accepted and returns finite distances (it has no direction to normalize).
    SearchContext ctx;
    const auto z = idx.search(std::vector<float>(D, 0.f), beam, ctx);
    EXPECT_EQ(z.size(), size_t(5));
    for (const auto& r : z) EXPECT_TRUE(std::isfinite(r.distance));
    // Negative twin: a query for another vector must not return id 5 first.
    std::vector<float> q9 = v[9];
    for (auto& x : q9) x *= 1e-7f;
    SearchContext c9;
    const auto r9 = idx.search(q9, beam, c9);
    EXPECT_TRUE(!r9.empty() && r9[0].id == 9u);
}

// ---- B: dimension 1 ---------------------------------------------------------------------------------------------
void testStrideFor() {
    auto old_formula = [](int d) { return ((d / 2) + 15) & ~15; };
    // Every even d (all that d_eff can be besides 1) keeps its exact stride: existing mt_sq4u.bin files stay valid.
    for (int d = 2; d <= (1 << 12); d += 2) EXPECT_EQ(ArcFlare::sq4u::stride_for(d), old_formula(d));
    for (int d = 1 << 13; d <= (1 << 20); d <<= 1) EXPECT_EQ(ArcFlare::sq4u::stride_for(d), old_formula(d));
    // d = 1 used to give 0 (zero-byte record, heap overflow in encode).
    EXPECT_EQ(ArcFlare::sq4u::stride_for(1), 16);
    for (int d = 1; d <= 2048; ++d) {
        const int s = ArcFlare::sq4u::stride_for(d);
        EXPECT_TRUE(s % 16 == 0 && s >= (d + 1) / 2);
    }
}

void testDim1() {
    const int D = 1;
    auto v = qcbtest::gaussianVecs(40, D, 99);
    auto idx = qcbtest::buildMTWithProp(v, D, makeProp(D, MetricType::L2), true, 1);
    bool threw = false;
    try {
        idx.buildSQ4U();
    } catch (const std::exception& e) {
        threw = true;
        std::cerr << "buildSQ4U threw: " << e.what() << "\n";
    }
    EXPECT_TRUE(!threw);
    EXPECT_TRUE(idx.hasSQ4U());
    EXPECT_EQ(idx.sq4u_stride_, 16);

    SearchParameters sq;
    sq.k = 5;
    sq.beam_mode = BeamMode::SQ4U;
    SearchParameters dflt;
    dflt.k = 5;
    std::vector<std::vector<SearchResult>> before;
    for (int qi = 0; qi < 8; ++qi) {
        std::vector<float> q = {v[qi * 3][0] + 0.01f};
        for (const SearchParameters* sp : {&sq, &dflt}) {
            SearchContext ctx;
            auto r = idx.search(q, *sp, ctx);
            EXPECT_EQ(r.size(), size_t(5));
            std::unordered_set<uint32_t> ids;
            for (const auto& x : r) {
                EXPECT_TRUE(ids.insert(x.id).second);
                // reported distance is the real |q - x| (stored as fp16: 2e-3 relative slack)
                EXPECT_TRUE(std::fabs(x.distance - std::fabs(q[0] - v[x.id][0])) <=
                            2e-3f * std::fabs(v[x.id][0]) + 2e-3f);
            }
            EXPECT_TRUE(!r.empty() && r[0].id == qcbtest::bruteKNN(q, v, 1)[0]);
            before.push_back(std::move(r));
        }
    }

    const std::string dir = tmpDir("dim1");
    auto loaded = roundTrip(idx, dir);
    EXPECT_EQ(loaded.size(), idx.size());
    EXPECT_TRUE(loaded.hasSQ4U());
    size_t k = 0;
    for (int qi = 0; qi < 8; ++qi) {
        std::vector<float> q = {v[qi * 3][0] + 0.01f};
        for (const SearchParameters* sp : {&sq, &dflt}) {
            SearchContext ctx;
            EXPECT_TRUE(qcbtest::sameResults(loaded.search(q, *sp, ctx), before[k++]));
        }
    }

    // Negative twins: a header that is not a power of two, zero, or a truncated body is still rejected.
    for (const uint32_t bad : {0u, 3u, 2u}) { // 2 != dEff() == 1
        auto fresh = ArcFlareIndex::load(dir + "/aqindex");
        {
            std::fstream f(dir + "/mt_srht.bin", std::ios::in | std::ios::out | std::ios::binary);
            f.write(reinterpret_cast<const char*>(&bad), sizeof bad);
        }
        bool rejected = false;
        try {
            fresh.loadMultiTier(dir);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        EXPECT_TRUE(rejected);
    }
    {
        const uint32_t one = 1; // valid header, body (1 float) cut off
        std::ofstream f(dir + "/mt_srht.bin", std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(&one), sizeof one);
        f.close();
        auto fresh = ArcFlareIndex::load(dir + "/aqindex");
        bool rejected = false;
        try {
            fresh.loadMultiTier(dir);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        EXPECT_TRUE(rejected);
    }
    fs::remove_all(dir);
}

// ---- C: tiny and zero vectors across save -> load ------------------------------------------------------------------
void testTinyL2Load() {
    const int D = 16, N = 24;
    auto v = qcbtest::gaussianVecs(N, D, 99);
    // id 7: +0 row, id 9: -0 row, id 11: tiny (fp16 subnormals, norm^2 ~2e-13 < 1e-12),
    // id 13: a single fp16 subnormal 2^-24 (norm^2 3.6e-15), id 15: tiny with norm^2 just below 1e-12 in fp32.
    v[7] = std::vector<float>(D, 0.f);
    v[9] = std::vector<float>(D, -0.f);
    for (int j = 0; j < D; ++j) v[11][j] = (j % 2 ? -1.f : 1.f) * 1e-7f;
    v[13] = std::vector<float>(D, 0.f);
    v[13][3] = std::ldexp(1.f, -24);
    for (int j = 0; j < D; ++j) v[15][j] = 2.4e-7f; // 16 * 5.76e-14 = 9.2e-13
    auto idx = qcbtest::buildMTWithProp(v, D, makeProp(D, MetricType::L2), true, 1);
    EXPECT_EQ(idx.size(), size_t(N)); // before save: all live
    for (size_t r : {11u, 13u, 15u}) EXPECT_TRUE(!rowIsZeroBits(idx, r, D) && rowNorm2(idx, r, D) < 1e-12f);
    EXPECT_TRUE(rowIsZeroBits(idx, 7, D) && rowIsZeroBits(idx, 9, D));

    const std::string dir = tmpDir("tiny_l2");
    auto loaded = roundTrip(idx, dir);
    fs::remove_all(dir);
    // The three tiny rows survive; only the two exact-zero rows (holes) are tombstoned.
    EXPECT_EQ(loaded.size(), size_t(N - 2));
    for (uint32_t id : {11u, 13u, 15u}) EXPECT_TRUE(!loaded.graph_->isTombstone(id));
    for (uint32_t id : {7u, 9u}) EXPECT_TRUE(loaded.graph_->isTombstone(id));

    SearchParameters sp;
    sp.k = N;
    sp.ef = 64;
    sp.n_cluster_probe = 4;
    for (uint32_t id : {11u, 15u}) {
        SearchContext ctx;
        const auto r = loaded.search(v[id], sp, ctx);
        EXPECT_TRUE(!r.empty() && r[0].id == id && r[0].distance < 1e-5f);
        for (const auto& x : r) EXPECT_TRUE(x.id != 7u && x.id != 9u); // holes never come back
    }
}

void testTinyAngular() {
    const int D = 16, N = 40;
    auto v = qcbtest::gaussianVecs(N, D, 5);
    v[7] = std::vector<float>(D, 0.f); // zero: stored as a hole
    for (auto& x : v[11]) x *= 1e-7f;  // |v|^2 ~ 1.6e-13 < 1e-12: used to be stored as zeros
    for (auto& x : v[13]) x *= 1e-12f; // |v|^2 ~ 1.6e-23
    for (auto& x : v[15]) x *= 1e-25f; // fp32 sum of squares underflows to 0, still non-zero
    const auto prop = makeProp(D, MetricType::Angular);
    auto idx = qcbtest::buildMTWithProp(v, D, prop, true, 1); // build goes through insertBatch()

    // Every encoder must store the unit vector of its input (zero row for the zero vector), tiny inputs included.
    auto expectUnitRows = [&](const ArcFlareIndex& ix, const char* what) {
        for (size_t r = 0; r < size_t(N); ++r) {
            if (r == 7) {
                EXPECT_TRUE(rowIsZeroBits(ix, r, D));
                continue;
            }
            double n2 = 0;
            for (float x : v[r]) n2 += double(x) * x;
            for (int j = 0; j < D; ++j) {
                const double want = v[r][j] / std::sqrt(n2);
                const double got = ArcFlare::fp16_to_float(ix.rawFlat()[r * D + j]);
                if (!(std::fabs(got - want) <= 2e-3 * std::fabs(want) + 1e-4))
                    std::cerr << what << ": row " << r << " dim " << j << " got " << got << " want " << want << "\n";
                EXPECT_TRUE(std::fabs(got - want) <= 2e-3 * std::fabs(want) + 1e-4);
            }
        }
    };
    expectUnitRows(idx, "build (insert + insertBatch bootstrap)");
    { // insertBatch() proper: first 20 vectors via the bootstrap-free path need a non-empty index, so append a batch.
        std::vector<std::vector<float>> extra(3, std::vector<float>(D));
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < D; ++j) extra[i][j] = v[11][j] * float(i + 1);
        extra[2] = std::vector<float>(D, 0.f);
        const auto flat = qcbtest::flatFromVecs(extra);
        auto copy = qcbtest::buildMTWithProp(v, D, prop, true, 1);
        copy.insertBatch(flat.data(), 3, 1);
        for (size_t r = N; r < size_t(N) + 2; ++r) EXPECT_TRUE(std::fabs(rowNorm2(copy, r, D) - 1.f) < 4e-3f);
        EXPECT_TRUE(rowIsZeroBits(copy, size_t(N) + 2, D));
    }
    // setRawFlat() is the other encoder (build_index path).
    {
        const auto flat = qcbtest::flatFromVecs(v);
        auto copy = qcbtest::buildMTWithProp(v, D, prop, true, 1);
        copy.setRawFlat(flat.data(), N, D);
        expectUnitRows(copy, "setRawFlat");
    }

    const std::string dir = tmpDir("tiny_ang");
    auto loaded = roundTrip(idx, dir);
    fs::remove_all(dir);
    EXPECT_EQ(loaded.size(), size_t(N - 1)); // only the true zero vector is gone
    EXPECT_TRUE(loaded.graph_->isTombstone(7));
    for (uint32_t id : {11u, 13u, 15u}) EXPECT_TRUE(!loaded.graph_->isTombstone(id));

    SearchParameters sp;
    sp.k = 5;
    sp.ef = 64;
    sp.n_cluster_probe = 4;
    for (uint32_t id : {11u, 13u}) { // queries of the same tiny magnitude find themselves with ~0 distance
        SearchContext ctx;
        const auto r = loaded.search(v[id], sp, ctx);
        EXPECT_TRUE(!r.empty() && r[0].id == id && r[0].distance < 0.05f);
    }
    // insert() (third encoder) already normalized tiny vectors; it must agree with the batch encoder.
    std::vector<float> extra = v[11];
    for (auto& x : extra) x *= 3.f;
    const uint32_t nid = loaded.insert(extra);
    EXPECT_TRUE(std::fabs(rowNorm2(loaded, nid, D) - 1.f) < 4e-3f);
}

} // namespace

int main() {
    testAngularTinyQuery();
    testStrideFor();
    testDim1();
    testTinyL2Load();
    testTinyAngular();
    if (g_failures) {
        std::cerr << g_failures << " FAILED\n";
        return 1;
    }
    std::cout << "test_degenerate_inputs: all passed\n";
    return 0;
}
