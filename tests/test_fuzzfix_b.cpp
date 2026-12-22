// tests/test_fuzzfix_b.cpp
//
// Regression tests for two defects found by tests/test_fuzz_oracle.cpp.
//
//   BUG 1  insert() normalized Angular/Cosine rows after rounding to fp16 (double rounding), while insertBatch() and
//          setRawFlat() normalize in fp32 and round once. The same vector therefore got different stored bits
//          depending on the insertion path, so exact duplicates stopped tying (chordal distances differ by ~1e-2
//          because of the sqrt) and the search could not resolve them.
//   BUG 3  remove() only tombstones. Seeds and edges that point at removed nodes are dropped, so the beam can end
//          with fewer than k results (even none) while >= k nodes are live. The fix (an exact scan of the live rows
//          when the beam comes up short) is NOT shipped: it changes the search path and failed the no-regression A/B
//          (docs/design-decisions.md#negative-results). Until it lands, the short-result checks below are
//          XFAIL (non-fatal; AF_FUZZ_STRICT=1 makes them fatal, as in test_fuzz_oracle); the invariants that hold
//          without the fix (no removed id, no duplicate, sorted, correct distances) stay hard.
#include "arcflare/Index.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/SoAGraph.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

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
        if (!((a) == (b))) {                                                                                           \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #a " == " #b " got " << (a) << " vs " << (b) << "\n"; \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

using namespace ArcFlare;

namespace {

ArcFlareIndex::Property makeProp(int D, MetricType m, int n) {
    ArcFlareIndex::Property p;
    p.dimension = D;
    p.n_entry_points = 8;
    p.max_edges = 32;
    p.k_clusters = std::max(1, std::min(32, n / 4));
    p.metric = m;
    return p;
}

std::vector<uint16_t> row(const ArcFlareIndex& idx, uint32_t id, int D) {
    return std::vector<uint16_t>(idx.rawFlat() + static_cast<size_t>(id) * D,
                                 idx.rawFlat() + static_cast<size_t>(id + 1) * D);
}

// Library-unit distance of stored row `i` to `q`, computed in double from the stored fp16 row.
double oracleDist(const ArcFlareIndex& idx, uint32_t i, const std::vector<float>& q, int D, MetricType m) {
    double qq = 0, dot = 0, d2 = 0;
    for (int j = 0; j < D; ++j) {
        const double s = fp16_to_float(idx.rawFlat()[static_cast<size_t>(i) * D + j]);
        qq += static_cast<double>(q[j]) * q[j];
        dot += s * q[j];
        d2 += (q[j] - s) * (q[j] - s);
    }
    if (m == MetricType::L2) return std::sqrt(d2);
    if (m == MetricType::InnerProduct) return -dot;
    return std::sqrt(std::max(0.0, 2.0 - 2.0 * dot / std::sqrt(qq)));
}

// ---------------------------------------------------------------------------------------------------------
// BUG 1: stored bits of Angular / Cosine rows do not depend on the insertion path and are correctly rounded
// ---------------------------------------------------------------------------------------------------------
void testNormalizedRowsAgreeAcrossPaths() {
    int diff_paths = 0, not_nearest = 0, rows = 0;
    for (MetricType m : {MetricType::Angular, MetricType::Cosine}) {
        for (int D : {7, 17, 64}) {
            std::mt19937 rng(1234 + D);
            std::normal_distribution<float> g(0.f, 1.f);
            // 40 filler rows so the next insert()/insertBatch() hit a non-empty index (insertBatch on an empty
            // index routes its first rows through insert()).
            auto fill = qcbtest::gaussianVecs(40, D, 99);
            auto idx = qcbtest::buildMTWithProp(fill, D, makeProp(D, m, 40), /*multi_tier=*/false);
            for (int t = 0; t < 12; ++t) {
                std::vector<float> v(D);
                for (auto& e : v) e = g(rng);
                const uint32_t a = idx.insert(v);
                const auto flat = qcbtest::flatFromVecs({v});
                idx.insertBatch(flat.data(), 1, 1);
                const uint32_t b = a + 1;
                ++rows;
                if (row(idx, a, D) != row(idx, b, D)) ++diff_paths;
                // Correct rounding: every stored component is the fp16 nearest to the exactly normalized value
                // (error <= half an fp16 ulp; 0.51 leaves room for the fp32 normalization error).
                double n2 = 0;
                for (float e : v) n2 += static_cast<double>(e) * e;
                const double inv = 1.0 / std::sqrt(n2);
                for (int j = 0; j < D; ++j) {
                    const double exact = v[j] * inv;
                    const double got = fp16_to_float(idx.rawFlat()[static_cast<size_t>(a) * D + j]);
                    int e2 = 0;
                    std::frexp(exact, &e2);
                    const double ulp = std::ldexp(1.0, e2 - 11);
                    if (std::fabs(got - exact) > 0.51 * ulp) ++not_nearest;
                }
            }
        }
    }
    EXPECT_TRUE(rows == 72);
    EXPECT_EQ(diff_paths, 0);  // insert() and insertBatch() store identical bits
    EXPECT_EQ(not_nearest, 0); // single rounding: no component is more than half an ulp off
}

// Negative cases: the fix is scoped to Angular / Cosine. L2 and InnerProduct rows stay the plain fp16 of the input.
void testOtherMetricsStoreRawFp16() {
    for (MetricType m : {MetricType::L2, MetricType::InnerProduct}) {
        const int D = 17;
        auto fill = qcbtest::gaussianVecs(40, D, 5);
        auto idx = qcbtest::buildMTWithProp(fill, D, makeProp(D, m, 40), /*multi_tier=*/false);
        std::mt19937 rng(7);
        std::normal_distribution<float> g(0.f, 3.f);
        std::vector<float> v(D);
        for (auto& e : v) e = g(rng);
        const uint32_t id = idx.insert(v);
        bool ok = true;
        for (int j = 0; j < D; ++j) ok = ok && idx.rawFlat()[static_cast<size_t>(id) * D + j] == float_to_fp16(v[j]);
        EXPECT_TRUE(ok);
    }
}

// Negative case: a zero vector stays an all-zero row (no NaN from 1/0) and a scaled copy of a vector gets the same bits
// (the scale is divided out before rounding).
void testZeroAndScaledVectors() {
    const int D = 16;
    auto fill = qcbtest::gaussianVecs(40, D, 11);
    auto idx = qcbtest::buildMTWithProp(fill, D, makeProp(D, MetricType::Angular, 40), /*multi_tier=*/false);
    const uint32_t z = idx.insert(std::vector<float>(D, 0.f));
    bool all_zero = true;
    for (int j = 0; j < D; ++j) all_zero = all_zero && idx.rawFlat()[static_cast<size_t>(z) * D + j] == 0;
    EXPECT_TRUE(all_zero);
    std::vector<float> v = fill[3], v8 = fill[3];
    for (auto& e : v8) e *= 8.f; // power of two: exact in fp32, so normalization sees identical values
    const uint32_t a = idx.insert(v), b = idx.insert(v8);
    EXPECT_TRUE(row(idx, a, D) == row(idx, b, D));
}

// End-to-end symptom: exact duplicates inserted through both paths tie in a search (before the fix the batch rows
// were ~1e-2 closer in chordal distance than the single-insert rows and the search missed them).
void testDuplicatesTieAcrossPaths() {
    const int D = 7;
    for (uint32_t seed = 1; seed <= 40; ++seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> g(0.f, 1.f);
        std::vector<float> v(D);
        for (auto& e : v) e = g(rng);
        std::vector<std::vector<float>> dup(500, v);
        auto idx = qcbtest::buildMTWithProp(dup, D, makeProp(D, MetricType::Angular, 500), /*multi_tier=*/true);
        std::vector<float> flat;
        for (int i = 0; i < 26; ++i) flat.insert(flat.end(), v.begin(), v.end());
        idx.insertBatch(flat.data(), 26, 1);
        SearchContext ctx;
        SearchParameters sp;
        sp.k = 10;
        sp.ef = 64;
        sp.n_cluster_probe = 8;
        sp.beam_mode = BeamMode::FP16;
        const auto res = idx.search(v, sp, ctx);
        EXPECT_EQ(res.size(), size_t(10));
        double best = 1e30;
        for (uint32_t i = 0; i < idx.nodeCount(); ++i)
            best = std::min(best, oracleDist(idx, i, v, D, MetricType::Angular));
        // The best row is a copy of the query, so the top result must be as close as the closest stored copy.
        if (!res.empty()) EXPECT_TRUE(res.front().distance <= best + 1e-3);
        if (res.size() == 10) EXPECT_TRUE(res.back().distance - res.front().distance < 1e-6f);
    }
}

// ---------------------------------------------------------------------------------------------------------
// BUG 3: search after remove() returns min(k, live) results even when the graph is shattered
// ---------------------------------------------------------------------------------------------------------
struct ShatterResult {
    int short_q = 0, incomplete = 0;
};

ShatterResult checkShatteredGraph(MetricType m, int n, int D, int live) {
    auto data = qcbtest::gaussianVecs(n, D, 321);
    auto idx = qcbtest::buildMTWithProp(data, D, makeProp(D, m, n), /*multi_tier=*/true);
    std::vector<uint32_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0u);
    std::mt19937 rng(17);
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<char> alive(n, 0);
    for (int i = 0; i < live; ++i) alive[ids[i]] = 1;
    for (int i = live; i < n; ++i) idx.remove(ids[i]);

    SearchContext ctx;
    SearchParameters sp;
    sp.k = 10;
    const int want = std::min(sp.k, live);
    ShatterResult out;
    int dead = 0, dups = 0, unsorted = 0, wrong = 0;
    std::normal_distribution<float> g(0.f, 1.f);
    for (int t = 0; t < 40; ++t) {
        std::vector<float> q(D);
        for (auto& e : q) e = g(rng);
        const auto res = idx.search(q, sp, ctx);
        if (static_cast<int>(res.size()) != want) ++out.short_q;
        std::unordered_set<uint32_t> seen;
        for (size_t i = 0; i < res.size(); ++i) {
            if (res[i].id >= alive.size() || !alive[res[i].id]) ++dead;
            if (!seen.insert(res[i].id).second) ++dups;
            if (i && res[i - 1].distance > res[i].distance) ++unsorted;
        }
        for (const auto& r : res) {
            if (r.id >= alive.size()) continue;
            const double d = oracleDist(idx, r.id, q, D, m);
            if (std::fabs(r.distance - d) > 1e-3 * (1.0 + std::fabs(d))) {
                ++wrong;
                break;
            }
        }
        if (live <= sp.k) { // every live node is an answer
            for (uint32_t i = 0; i < alive.size(); ++i)
                if (alive[i] && !seen.count(i)) {
                    ++out.incomplete;
                    break;
                }
        }
    }
    EXPECT_EQ(dead, 0); // a removed id is never returned
    EXPECT_EQ(dups, 0);
    EXPECT_EQ(unsorted, 0);
    EXPECT_EQ(wrong, 0); // reported distances are right
    return out;
}

void testRemoveShortResult() {
    ShatterResult total;
    auto add = [&](ShatterResult r) {
        total.short_q += r.short_q;
        total.incomplete += r.incomplete;
    };
    for (MetricType m : {MetricType::L2, MetricType::Angular, MetricType::InnerProduct})
        add(checkShatteredGraph(m, 500, 16, /*live=*/20)); // 96% removed: all entry points / probe seeds tombstoned
    add(checkShatteredGraph(MetricType::L2, 500, 16, /*live=*/12));
    // Negative cases: fewer live nodes than k must return exactly the live nodes; one live node returns that node.
    add(checkShatteredGraph(MetricType::L2, 300, 16, /*live=*/5));
    add(checkShatteredGraph(MetricType::L2, 300, 16, /*live=*/1));
    static const bool strict = std::getenv("AF_FUZZ_STRICT") != nullptr;
    if (total.short_q == 0 && total.incomplete == 0) {
        std::cout << "BUG 3 (short result after remove): FIXED\n";
    } else if (strict) {
        EXPECT_EQ(total.short_q, 0);
        EXPECT_EQ(total.incomplete, 0);
    } else {
        std::cout << "XFAIL BUG 3 (short result after remove): " << total.short_q << " short queries, "
                  << total.incomplete << " incomplete live sets (see docs/design-decisions.md#negative-results)\n";
    }
}

// Negative case: a healthy index with a few removals keeps returning k live results (the fallback must not change a
// full answer): same set of returned ids with and without it is covered by the fuzz oracle; here only invariants.
void testLightRemovalUnaffected() {
    const int n = 500, D = 16;
    auto data = qcbtest::gaussianVecs(n, D, 55);
    auto idx = qcbtest::buildMTWithProp(data, D, makeProp(D, MetricType::L2, n), true);
    std::vector<char> alive(n, 1);
    for (int i = 0; i < n; i += 10) {
        idx.remove(static_cast<uint32_t>(i));
        alive[i] = 0;
    }
    SearchContext ctx;
    SearchParameters sp;
    sp.k = 10;
    int bad = 0;
    for (int t = 0; t < 30; ++t) {
        const auto res = idx.search(data[(t * 17 + 3) % n], sp, ctx);
        if (res.size() != 10) ++bad;
        for (const auto& r : res)
            if (!alive[r.id]) ++bad;
    }
    EXPECT_EQ(bad, 0);
}

} // namespace

int main() {
    testNormalizedRowsAgreeAcrossPaths();
    testOtherMetricsStoreRawFp16();
    testZeroAndScaledVectors();
    testDuplicatesTieAcrossPaths();
    testRemoveShortResult();
    testLightRemovalUnaffected();
    if (g_failures) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "test_fuzzfix_b: all passed\n";
    return 0;
}
