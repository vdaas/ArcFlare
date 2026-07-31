// tests/test_prefetch_tune.cpp
//
// Round-5C prefetch auto-tuner unit tests.
//
//   (1) Correctness invariance: SW prefetch is a hint only — it never changes which
//       vector components are read, so top-k (id + bitwise distance) MUST be identical
//       across every PrefetchTune / SearchParameters depth (including 0/disabled, the
//       constexpr default, minimal, and oversized depths), and after optimizePrefetch().
//   (2) Determinism: selectPrefetchDepth() (the argmax + min_gain gate + tie-break core)
//       is a pure function of (grid, qps) — no clock — and must be reproducible.
//
#include "arcflare/Index.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

// ---------------------------------------------------------------------------
static int g_failures = 0;
#define EXPECT_TRUE(c) \
    do { if (!(c)) { std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #c "\n"; ++g_failures; } } while (0)
#define EXPECT_EQ(a, b) \
    do { auto _a=(a); auto _b=(b); if (!(_a == _b)) { std::cerr << __FILE__ << ":" << __LINE__ \
         << " FAIL " #a " == " #b " got " << _a << " vs " << _b << "\n"; ++g_failures; } } while (0)

// ---------------------------------------------------------------------------
static std::vector<std::vector<float>> randomGaussianVectors(int N, int D, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::vector<float>> v(N, std::vector<float>(D));
    for (auto& row : v) for (auto& x : row) x = dist(rng);
    return v;
}

static bool bitEqual(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

static bool sameResults(const std::vector<ArcFlare::SearchResult>& a,
                        const std::vector<ArcFlare::SearchResult>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].id != b[i].id) return false;
        if (!bitEqual(a[i].distance, b[i].distance)) return false;
        if (!bitEqual(a[i].routing_distance, b[i].routing_distance)) return false;
    }
    return true;
}

// Build a small L2 multi-tier index (fp16 beam path exercised in the default build).
static ArcFlare::ArcFlareIndex buildMultiTierIndex(
    const std::vector<std::vector<float>>& vecs, int D) {
    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension       = D;
    prop.metric          = ArcFlare::MetricType::L2;
    prop.max_edges       = 32;
    prop.n_entry_points  = 8;
    prop.k_clusters      = 16;
    prop.n_cluster_seeds = 32;
    prop.gamma_enq       = 0.15f;
    prop.gamma_term      = 0.35f;
    prop.k_prime_factor  = 2.0f;

    ArcFlare::SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(42);
    std::vector<const float*> ptrs;
    ptrs.reserve(vecs.size());
    for (const auto& v : vecs) ptrs.push_back(v.data());
    bq.calibrateTau(ptrs, static_cast<int>(vecs.size()), prop.metric);

    auto graph = std::make_unique<ArcFlare::SoAGraph>(D / 64);
    ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});

    // Flatten and batch-insert.
    std::vector<float> flat;
    flat.reserve(vecs.size() * (size_t)D);
    for (const auto& v : vecs) flat.insert(flat.end(), v.begin(), v.end());
    idx.insertBatch(flat.data(), static_cast<int>(vecs.size()), 1);
    idx.buildMultiTier();
    return idx;
}

static ArcFlare::SearchParameters baseParams(int k) {
    ArcFlare::SearchParameters p;
    p.k          = k;
    p.gamma_enq  = 0.2f;
    p.gamma_term = 0.4f;
    p.beam_mode  = ArcFlare::BeamMode::FP16;
    return p;
}

// ---------------------------------------------------------------------------
// Test 1: results are bit-identical across all prefetch depths (tune + params).
// ---------------------------------------------------------------------------
void testPrefetchInvariance(int N, int Nq) {
    std::cout << "testPrefetchInvariance ... " << std::flush;
    const int D = 128, k = 10;
    auto data    = randomGaussianVectors(N, D, 42);
    auto queries = randomGaussianVectors(Nq, D, 99);
    auto idx = buildMultiTierIndex(data, D);

    ArcFlare::SearchParameters base = baseParams(k);
    ArcFlare::SearchContext ctx;

    // Reference: tuner disabled, no per-query overrides.
    idx.clearPrefetchTune();
    std::vector<std::vector<ArcFlare::SearchResult>> ref(Nq);
    for (int qi = 0; qi < Nq; ++qi) ref[qi] = idx.search(queries[qi], base, ctx);
    // Sanity: index actually returns results (otherwise the test is vacuous).
    size_t nonempty = 0;
    for (auto& r : ref) nonempty += !r.empty();
    EXPECT_TRUE(nonempty == (size_t)Nq);

    // (a) via setPrefetchTune(): minimal, oversized, mixed, and disabled configs.
    auto mk = [](int beam, int seed, int pl) {
        ArcFlare::PrefetchTune t; t.active = true;
        t.beam_pfah = beam; t.seed_pfah = seed; t.beam_pl = pl; return t;
    };
    std::vector<ArcFlare::PrefetchTune> tunes = {
        mk(1, 0, 0), mk(64, 0, 0), mk(0, 1, 0), mk(0, 64, 0),
        mk(0, 0, 1), mk(0, 0, 2), mk(64, 64, 1), mk(8, 8, 0),
        ArcFlare::PrefetchTune{/*active=false*/},
    };
    for (size_t ti = 0; ti < tunes.size(); ++ti) {
        idx.setPrefetchTune(tunes[ti]);
        for (int qi = 0; qi < Nq; ++qi) {
            auto r = idx.search(queries[qi], base, ctx);
            if (!sameResults(ref[qi], r)) {
                std::cerr << "\n  tune #" << ti << " query " << qi << " diverged\n";
                ++g_failures;
            }
        }
    }
    idx.clearPrefetchTune();

    // (b) via SearchParameters per-query overrides (tuner inactive).
    std::vector<ArcFlare::SearchParameters> pset;
    { auto p = base; p.beam_pfah = 1;                            pset.push_back(p); }
    { auto p = base; p.beam_pfah = 64;                           pset.push_back(p); }
    { auto p = base; p.seed_pfah = 64; p.beam_pfah = 1; p.beam_pl = 2; pset.push_back(p); }
    { auto p = base; p.beam_pl = 1;                              pset.push_back(p); }
    for (size_t pi = 0; pi < pset.size(); ++pi) {
        for (int qi = 0; qi < Nq; ++qi) {
            auto r = idx.search(queries[qi], pset[pi], ctx);
            if (!sameResults(ref[qi], r)) {
                std::cerr << "\n  params #" << pi << " query " << qi << " diverged\n";
                ++g_failures;
            }
        }
    }

    // (c) params override wins over an (opposite) active tune — still invariant.
    idx.setPrefetchTune(mk(64, 64, 1));
    { auto p = base; p.beam_pfah = 8; p.seed_pfah = 8;
      for (int qi = 0; qi < Nq; ++qi)
          if (!sameResults(ref[qi], idx.search(queries[qi], p, ctx))) ++g_failures; }
    idx.clearPrefetchTune();

    // (d) property test: 100 random (po/pl) combinations across the full depth grid
    //     — including 0 (=constexpr default), the minimal depth 1, and oversized depths
    //     far beyond fp_cnt/N — routed via BOTH the tune member and per-query params.
    //     Every one MUST reproduce the reference top-k bit-for-bit. This is the core
    //     "prefetch is a hint, never changes results" invariant (design §4.1).
    {
        std::mt19937 prng(20260709u);
        // Depth pool spans below-default, default, above-default and pathological values.
        const int pool[] = {0, 1, 2, 4, 8, 12, 16, 24, 32, 36, 48, 64, 128, 1000};
        const int P = (int)(sizeof(pool) / sizeof(pool[0]));
        auto pick = [&]() { return pool[prng() % P]; };
        int diverged = 0;
        for (int c = 0; c < 100; ++c) {
            const int beam = pick(), seed = pick(), sq8 = pick(), sq2 = pick(), pl = pick();
            const bool via_params = (c & 1);   // alternate between the two override paths
            if (via_params) {
                idx.clearPrefetchTune();
                auto p = base;
                p.beam_pfah = beam; p.seed_pfah = seed;
                p.sq8_pfah = sq8;   p.sq2_pfah = sq2; p.beam_pl = pl;
                for (int qi = 0; qi < Nq; ++qi)
                    if (!sameResults(ref[qi], idx.search(queries[qi], p, ctx))) ++diverged;
            } else {
                ArcFlare::PrefetchTune t; t.active = true;
                t.beam_pfah = beam; t.seed_pfah = seed;
                t.sq8_pfah = sq8;   t.sq2_pfah = sq2; t.beam_pl = pl;
                idx.setPrefetchTune(t);
                for (int qi = 0; qi < Nq; ++qi)
                    if (!sameResults(ref[qi], idx.search(queries[qi], base, ctx))) ++diverged;
            }
        }
        idx.clearPrefetchTune();
        if (diverged) {
            std::cerr << "\n  property test: " << diverged << " divergences over 100 combos\n";
            g_failures += diverged;
        }
    }

    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
// Test 2: optimizePrefetch() — never regresses correctness; results identical after tuning.
// ---------------------------------------------------------------------------
void testOptimizeInvariance() {
    std::cout << "testOptimizeInvariance ... " << std::flush;
    const int D = 128, N = 2000, Nq = 40, k = 10;  // native only (too slow under SDE)
    auto data    = randomGaussianVectors(N, D, 7);
    auto queries = randomGaussianVectors(Nq, D, 123);
    auto idx = buildMultiTierIndex(data, D);

    ArcFlare::SearchParameters base = baseParams(k);
    ArcFlare::SearchContext ctx;

    idx.clearPrefetchTune();
    std::vector<std::vector<ArcFlare::SearchResult>> ref(Nq);
    for (int qi = 0; qi < Nq; ++qi) ref[qi] = idx.search(queries[qi], base, ctx);

    ArcFlare::PrefetchTuneOptions opt;
    opt.po_grid       = {8, 16, 36};   // small grid → fast
    opt.pl_grid       = {0};
    opt.repeats       = 1;
    opt.stability_runs= 1;
    auto res = idx.optimizePrefetch(queries, base, opt);
    EXPECT_TRUE(!res.log.empty());
    EXPECT_TRUE(res.default_qps > 0.0);

    // Whatever config was adopted, search output MUST match the reference bit-for-bit.
    for (int qi = 0; qi < Nq; ++qi) {
        auto r = idx.search(queries[qi], base, ctx);
        if (!sameResults(ref[qi], r)) {
            std::cerr << "\n  post-optimize query " << qi << " diverged\n";
            ++g_failures;
        }
    }
    idx.clearPrefetchTune();
    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
// Test 3: selectPrefetchDepth() — deterministic argmax + gate + tie-break.
// ---------------------------------------------------------------------------
void testSelectDeterminism() {
    std::cout << "testSelectDeterminism ... " << std::flush;
    using Idx = ArcFlare::ArcFlareIndex;
    const std::vector<int> grid = {0, 8, 16, 36};  // 0 = default anchor, ascending
    const float mg = 0.03f;

    // (a) argmax among candidates that clear the gate (thresh = 100*1.03 ≈ 103).
    EXPECT_EQ(Idx::selectPrefetchDepth(grid, {100, 90, 130, 128}, 0, mg), 2);

    // (b) no candidate clears the gate → keep default.
    EXPECT_EQ(Idx::selectPrefetchDepth(grid, {100, 101, 102, 101}, 0, mg), 0);

    // (c) tie in QPS among gate-clearing candidates → smaller grid value (→ smaller index).
    EXPECT_EQ(Idx::selectPrefetchDepth(grid, {100, 130, 130, 90}, 0, mg), 1);

    // (d) a large win adopts even the last (biggest) depth.
    EXPECT_EQ(Idx::selectPrefetchDepth(grid, {100, 105, 110, 200}, 0, mg), 3);

    // (e) determinism: identical inputs → identical output across repeated calls.
    for (int rep = 0; rep < 5; ++rep)
        EXPECT_EQ(Idx::selectPrefetchDepth(grid, {100, 90, 130, 128}, 0, mg), 2);

    // (f) degenerate inputs → default_idx (no crash).
    EXPECT_EQ(Idx::selectPrefetchDepth({}, {}, 0, mg), 0);
    EXPECT_EQ(Idx::selectPrefetchDepth(grid, {1, 2}, 0, mg), 0);  // size mismatch

    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
// Test 4: selectStableConfig() — the "unstable → all-default" integration contract.
// Deterministic (no clock): hand-built per-run coordinate-descent results.
// ---------------------------------------------------------------------------
void testStableConfigContract() {
    std::cout << "testStableConfigContract ... " << std::flush;
    using Idx = ArcFlare::ArcFlareIndex;
    auto mk = [](int beam, int seed) {
        ArcFlare::PrefetchTune t; t.active = true; t.beam_pfah = beam; t.seed_pfah = seed;
        return t;
    };
    bool stable = true;

    // (a) all runs identical & non-default → stable, adopted, active=true.
    {
        std::vector<ArcFlare::PrefetchTune> runs = {mk(8, 0), mk(8, 0), mk(8, 0)};
        auto c = Idx::selectStableConfig(runs, stable);
        EXPECT_TRUE(stable);
        EXPECT_TRUE(c.active);
        EXPECT_EQ(c.beam_pfah, 8);
    }
    // (b) alternating winner (8,8,0) → unstable → all-default, active=false.
    {
        std::vector<ArcFlare::PrefetchTune> runs = {mk(8, 0), mk(8, 0), mk(0, 0)};
        auto c = Idx::selectStableConfig(runs, stable);
        EXPECT_TRUE(!stable);
        EXPECT_TRUE(!c.active);
        EXPECT_EQ(c.beam_pfah, 0);
        EXPECT_EQ(c.seed_pfah, 0);
    }
    // (c) identical but all-default runs → stable yet active=false (genuine no-op).
    {
        std::vector<ArcFlare::PrefetchTune> runs = {mk(0, 0), mk(0, 0), mk(0, 0)};
        auto c = Idx::selectStableConfig(runs, stable);
        EXPECT_TRUE(stable);
        EXPECT_TRUE(!c.active);
    }
    // (d) a differing axis other than beam (seed) also trips instability.
    {
        std::vector<ArcFlare::PrefetchTune> runs = {mk(8, 16), mk(8, 24), mk(8, 16)};
        auto c = Idx::selectStableConfig(runs, stable);
        EXPECT_TRUE(!stable);
        EXPECT_TRUE(!c.active);
    }
    // (e) empty runs → not stable, all-default (no crash).
    {
        std::vector<ArcFlare::PrefetchTune> runs;
        auto c = Idx::selectStableConfig(runs, stable);
        EXPECT_TRUE(!stable);
        EXPECT_TRUE(!c.active);
    }
    // (f) single run → stable, adopts it.
    {
        std::vector<ArcFlare::PrefetchTune> runs = {mk(16, 0)};
        auto c = Idx::selectStableConfig(runs, stable);
        EXPECT_TRUE(stable);
        EXPECT_TRUE(c.active);
        EXPECT_EQ(c.beam_pfah, 16);
    }
    std::cout << "OK\n";
}

// ---------------------------------------------------------------------------
int main() {
    std::cout << "=== Round-5C Prefetch Tuner Tests ===\n";
    try {
        testSelectDeterminism();     // pure, cheap — run first
        testStableConfigContract();  // pure, cheap
        testPrefetchInvariance(/*N=*/2000, /*Nq=*/60);
        testOptimizeInvariance();
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        ++g_failures;
    }
    if (g_failures == 0) { std::cout << "All tests PASSED\n"; return 0; }
    std::cout << g_failures << " test(s) FAILED\n";
    return 1;
}
