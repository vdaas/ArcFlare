// tests/qcb_test_common.hpp — shared synthetic-index helpers for the QCB (beam_mode=rpq) tests.
#pragma once
#include "arcflare/Index.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/SoAGraph.hpp"
#include "arcflare/VectorRecord.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace qcbtest {
using namespace ArcFlare;

inline std::vector<std::vector<float>> gaussianVecs(int N, int D, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<std::vector<float>> v(N, std::vector<float>(D));
    for (auto& x : v) for (auto& e : x) e = g(rng);
    return v;
}

// Gaussian-mixture data (32 shared centers, per-point noise sigma). Unlike i.i.d. Gaussians (where
// nearest-neighbor structure is nearly absent at D=128 and even an exact beam recalls ~0.4), a mixture
// gives a navigable graph, so recall differences between beam modes reflect the quantizer.
inline std::vector<std::vector<float>> clusteredVecs(int N, int D, uint32_t seed, float sigma = 0.5f) {
    auto centers = gaussianVecs(32, D, 7);
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.f, sigma);
    std::uniform_int_distribution<int> pick(0, 31);
    std::vector<std::vector<float>> v(N, std::vector<float>(D));
    for (auto& x : v) { const auto& c = centers[pick(rng)]; for (int j = 0; j < D; ++j) x[j] = c[j] + g(rng); }
    return v;
}

inline std::vector<uint32_t> bruteKNN(const std::vector<float>& q,
                                      const std::vector<std::vector<float>>& ds, int k) {
    const int D = (int)q.size();
    std::vector<std::pair<float, uint32_t>> d;
    d.reserve(ds.size());
    for (size_t i = 0; i < ds.size(); ++i) {
        float s = 0.f;
        for (int j = 0; j < D; ++j) { float t = q[j] - ds[i][j]; s += t * t; }
        d.push_back({s, (uint32_t)i});
    }
    std::partial_sort(d.begin(), d.begin() + k, d.end());
    std::vector<uint32_t> ids;
    for (int i = 0; i < k; ++i) ids.push_back(d[i].second);
    return ids;
}

// beam_mode=rpq / result_expansion. Written against the raw enum value and a requires-probe so the
// RED commit (before the enum value / field exist) still compiles and the tests fail at run time.
inline constexpr BeamMode kRPQ = static_cast<BeamMode>(5);
template <class P> inline constexpr bool kHasRE = requires(P p) { p.result_expansion; };
inline constexpr bool kHaveResultExpansion = kHasRE<SearchParameters>;
template <class P = SearchParameters>
inline void setResultExpansion([[maybe_unused]] P& p, [[maybe_unused]] int v) {
    if constexpr (kHasRE<P>) p.result_expansion = v;
}

// SearchContext::stats (per-query counters). Probed so the RED commit compiles before it exists.
template <class C> inline constexpr bool kHasStats = requires(C c) { c.stats.exact_trav; };
struct Stats { uint64_t exact_trav = 0, exact_rerank = 0, visits = 0, pool = 0; };
template <class C = SearchContext>
inline Stats statsOf([[maybe_unused]] const C& c) {
    Stats s;
    if constexpr (kHasStats<C>) {
        s.exact_trav = c.stats.exact_trav; s.exact_rerank = c.stats.exact_rerank;
        s.visits = c.stats.visits; s.pool = c.stats.pool;
    }
    return s;
}

// SearchContext.hpp pool_eps_stop (the term_eps stop rule). Feature-macro probe so the RED commit compiles
// (and fails at run time) before the function exists.
#ifdef AF_HAS_POOL_EPS_STOP
template <class = void> inline constexpr bool kHasEpsRule = true;
inline bool epsStop(float dx, float coeff, float dk, bool rpq) { return ArcFlare::pool_eps_stop(dx, coeff, dk, rpq); }
#else
template <class = void> inline constexpr bool kHasEpsRule = false;
inline bool epsStop(float, float, float, bool) { return false; }
#endif

// fp16 reference using the LIBRARY's own encoder (not _Float16): the encoder rounds differently from
// IEEE round-to-nearest-even in rare cases, and the index stores exactly what float_to_fp16 produces.
inline float fp16Round(float x) { return fp16_to_float(float_to_fp16(x)); }

// Everything that can change the bits of a search result in a given build. The golden test only
// compares when this string is identical to the one stored in the golden.
inline std::string buildFingerprint() {
    std::ostringstream o;
#if defined(__clang__)
    o << "clang " << __clang_version__;
#elif defined(__GNUC__)
    o << "gcc " << __VERSION__;
#else
    o << "unknown-compiler";
#endif
    o << " | isa:"
#ifdef __AVX2__
      << " avx2"
#endif
#ifdef __FMA__
      << " fma"
#endif
#ifdef __F16C__
      << " f16c"
#endif
#ifdef __BMI2__
      << " bmi2"
#endif
#ifdef __AVX512F__
      << " avx512f"
#endif
#ifdef __AVX512BW__
      << " avx512bw"
#endif
#ifdef __AVX512VL__
      << " avx512vl"
#endif
#ifdef __AVX512VNNI__
      << " avx512vnni"
#endif
#ifdef __FAST_MATH__
      << " fast-math"
#endif
#ifdef __FP_FAST_FMA
      << " fp-fast-fma"
#endif
      << " | af:"
#ifdef AF_SQ4
      << " SQ4"
#endif
#ifdef AF_SQ8
      << " SQ8"
#endif
#ifdef AF_SQ2
      << " SQ2"
#endif
#ifdef AF_FP16_BEAM
      << " FP16_BEAM"
#endif
#ifdef AF_BATCH_ROUTING
      << " BATCH_ROUTING"
#endif
#ifdef AF_DIST_LUT
      << " DIST_LUT"
#endif
#ifdef AF_BAPQ
      << " BAPQ"
#endif
#ifdef AF_SAQ
      << " SAQ"
#endif
#ifdef AF_PROFILE
      << " PROFILE"
#endif
      ;
    return o.str();
}

// Single-threaded insert (deterministic) + buildMultiTier. rpq_m > 0 → rebuildRoutingPQ(rpq_m).
inline ArcFlareIndex buildMT(const std::vector<std::vector<float>>& vecs, int D, int rpq_m = 0,
                             MetricType metric = MetricType::L2) {
    ArcFlareIndex::Property prop;
    prop.dimension = D; prop.n_entry_points = 8; prop.max_edges = 32;
    prop.k_clusters = 32; prop.metric = metric;
    SignQuantizer bq; bq.init(D); bq.setRandomRotation(42);
    std::vector<const float*> ptrs; for (const auto& v : vecs) ptrs.push_back(v.data());
    bq.calibrateTau(ptrs, (int)std::min<size_t>(vecs.size(), 2000), prop.metric);
    auto graph = std::make_unique<SoAGraph>(D / 64);
    ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    std::vector<float> flat; flat.reserve(vecs.size() * (size_t)D);
    for (const auto& v : vecs) flat.insert(flat.end(), v.begin(), v.end());
    idx.insertBatch(flat.data(), (int)vecs.size(), 1);
    idx.buildMultiTier();
    if (rpq_m > 0) idx.rebuildRoutingPQ(rpq_m);
    return idx;
}
}  // namespace qcbtest
