// tests/test_qcb_rpq.cpp
//
// D1 (QCB, beam_mode=rpq): quantized-complete beam. Traversal uses only RoutingPQ distances; exact
// fp16 distances are computed only in the final rerank of the top result_expansion*k pool entries.
//   (A) correctness: recall rises with result_expansion and approaches the exact (fp16) beam; returned
//       distances after rerank are exact L2.
//   (B) no exact distance during traversal: with rerank_factor=-1 (return the pool's own distances,
//       skipping the rerank) the distances are RoutingPQ estimates, NOT exact L2; implicit_rerank and
//       term_eps_fp16 have no effect in this mode.
//   (C) D3 hook: term_eps works in RPQ distance space — monotone recall in eps, always k distinct results.
#include "qcb_test_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>

using namespace ArcFlare;
using namespace qcbtest;

static int g_fail = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, msg); ++g_fail; } } while (0)

static constexpr int D = 128, N = 8000, NQ = 100, K = 10;

static SearchParameters rpqParams(int ef, int re) {
    SearchParameters p;
    p.k = K; p.ef = ef; p.n_cluster_probe = 8;
    p.beam_mode = kRPQ;
    setResultExpansion(p, re);
    return p;
}

// Reference for "exact fp16 distance": query in fp32 vs the DB vector rounded to fp16 BY THE LIBRARY'S OWN
// ENCODER (float_to_fp16), i.e. exactly what raw_flat_ holds. Plain fp32 L2 would differ by ~0.3% (same order
// as the RPQ error), and _Float16 rounding differs from the library encoder in rare carry cases.
static float exactL2(const std::vector<float>& q, const std::vector<float>& x) {
    float s = 0.f;
    for (int j = 0; j < D; ++j) { float t = q[j] - fp16Round(x[j]); s += t * t; }
    return s;
}
static constexpr float kTol = 1e-4f;

static double recallOf(ArcFlareIndex& idx, const SearchParameters& p,
                       const std::vector<std::vector<float>>& qs,
                       const std::vector<std::vector<uint32_t>>& gt, bool* distinct_ok = nullptr) {
    SearchContext ctx;
    long hit = 0;
    bool ok = true;
    for (size_t i = 0; i < qs.size(); ++i) {
        auto r = idx.search(qs[i], p, ctx);
        std::set<uint32_t> ids;
        for (auto& x : r) ids.insert(x.id);
        ok = ok && (int)r.size() == K && (int)ids.size() == K;
        for (uint32_t g : gt[i]) hit += ids.count(g);
    }
    if (distinct_ok) *distinct_ok = ok;
    return (double)hit / (double)(qs.size() * K);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    CHECK(kHaveResultExpansion, "SearchParameters::result_expansion must exist");
    auto ds = clusteredVecs(N, D, 42);
    auto qs = clusteredVecs(NQ, D, 99);
    auto idx = buildMT(ds, D, /*rpq_m=*/64);
    std::vector<std::vector<uint32_t>> gt;
    for (auto& q : qs) gt.push_back(bruteKNN(q, ds, K));

    // ---- (A) correctness ---------------------------------------------------------
    SearchParameters pe; pe.k = K; pe.ef = 256; pe.n_cluster_probe = 8; pe.beam_mode = BeamMode::FP16;
    const double r_exact = recallOf(idx, pe, qs, gt);
    std::printf("[A] exact fp16 beam ef=256 recall=%.4f\n", r_exact);
    double prev = -1.0, r_big = 0.0;
    for (int re : {1, 4, 16, 64, 256}) {
        bool distinct = false;
        double r = recallOf(idx, rpqParams(256, re), qs, gt, &distinct);
        std::printf("[A] rpq ef=256 result_expansion=%-3d recall=%.4f\n", re, r);
        CHECK(distinct, "rpq returns k distinct ids");
        CHECK(r + 0.01 >= prev, "recall non-decreasing in result_expansion (tol 0.01)");
        prev = r; r_big = r;
    }
    CHECK(r_big >= r_exact - 0.05, "rpq recall at result_expansion=256 approaches exact beam (within 0.05)");
    {   // returned distances after the final rerank are exact L2 (fp16-store tolerance)
        SearchContext ctx;
        int bad = 0, tot = 0;
        for (int i = 0; i < 20; ++i) {
            for (auto& x : idx.search(qs[i], rpqParams(256, 1), ctx)) {
                float e = std::sqrt(exactL2(qs[i], ds[x.id]));   // final distance is L2 (not squared)
                bad += std::fabs(x.distance - e) > kTol * std::max(e, 1.f);
                ++tot;
            }
        }
        std::printf("[A] final distances matching exact fp16 L2: %d/%d\n", tot - bad, tot);
        CHECK(tot > 0 && bad == 0, "rpq final distances are exact L2 (post-rerank)");
    }

    // ---- (B) no exact distance during traversal -----------------------------------
    {
        SearchParameters p = rpqParams(128, 10);
        p.rerank_factor = -1;   // early return of the pool's own distances (Index.cpp "rerank_factor < 0")
        SearchContext ctx;
        int exact_like = 0, tot = 0;
        for (int i = 0; i < NQ; ++i) {
            for (auto& x : idx.search(qs[i], p, ctx)) {
                float e = exactL2(qs[i], ds[x.id]);
                exact_like += std::fabs(x.distance - e) <= kTol * std::max(e, 1.f);
                ++tot;
            }
        }
        std::printf("[B] pool distances matching exact L2: %d/%d\n", exact_like, tot);
        CHECK(tot > 0 && exact_like * 4 < tot, "traversal pool holds RPQ estimates, not exact fp16 distances");

        auto ids_dists = [&](SearchParameters q) {
            std::vector<uint32_t> v; SearchContext c;
            for (int i = 0; i < 30; ++i) for (auto& x : idx.search(qs[i], q, c)) {
                v.push_back(x.id); uint32_t b; std::memcpy(&b, &x.distance, 4); v.push_back(b); }
            return v;
        };
        SearchParameters a = rpqParams(128, 10), b = a, c = a;
        b.implicit_rerank = false;
        c.term_eps_fp16 = 0.3f;
        auto va = ids_dists(a);
        CHECK(va == ids_dists(b), "implicit_rerank has no effect under beam_mode=rpq");
        CHECK(va == ids_dists(c), "term_eps_fp16 has no effect under beam_mode=rpq (no fp16 gate in beam)");
    }

    // ---- (D) the rpq beam traverses with RoutingPQ block scores (not SQ4/SQ8 codes) -----------------
    // Oracle: without AF_SQ2, beam_mode=SQ2 is not available and falls through to the pre-existing coarse
    // RoutingPQ block-scoring branch (implicit rerank off => no exact distances). With rerank_factor=-1 both
    // return the raw pool distances, so rpq must be bit-identical to that branch, and must differ from the
    // SQ4/SQ8 beams (which this index has: hasSQ4/hasSQ8) -- otherwise routing rpq through them would pass.
#ifndef AF_SQ2
    for (MetricType metric : {MetricType::L2, MetricType::Angular}) {
        auto idx2 = buildMT(clusteredVecs(6000, D, 42), D, 64, metric);
        auto q2 = clusteredVecs(30, D, 99);
        auto hashOf = [&](BeamMode m, bool rpqMode) {
            SearchParameters p; p.k = K; p.ef = 128; p.n_cluster_probe = 8; p.rerank_factor = -1;
            p.beam_mode = m; p.implicit_rerank = false;
            if (rpqMode) setResultExpansion(p, 10);
            SearchContext c; uint64_t h = 1469598103934665603ull;
            for (auto& q : q2) for (auto& r : idx2.search(q, p, c)) {
                uint32_t b; std::memcpy(&b, &r.distance, 4);
                h = (h ^ r.id) * 1099511628211ull; h = (h ^ b) * 1099511628211ull;
            }
            return h;
        };
        const uint64_t hr = hashOf(kRPQ, true), hc = hashOf(BeamMode::SQ2, false);
        const uint64_t h4 = hashOf(BeamMode::SQ4, false), h8 = hashOf(BeamMode::SQ8, false);
        std::printf("[D] metric=%d rpq=%llx coarse-RPQ branch=%llx sq4=%llx sq8=%llx\n", (int)metric,
                    (unsigned long long)hr, (unsigned long long)hc, (unsigned long long)h4, (unsigned long long)h8);
        CHECK(hr == hc, "rpq pool distances are the RoutingPQ block-scoring branch's");
#if defined(AF_SQ4)
        CHECK(hr != h4, "rpq is not the SQ4 beam");
#endif
#if defined(AF_SQ8)
        CHECK(hr != h8, "rpq is not the SQ8 beam");
#endif
    }
#else
    std::printf("[D] skipped: AF_SQ2 build has a real SQ2 beam, so the coarse-branch oracle is unavailable\n");
#endif

    // ---- (C) D3 hook: term_eps in RPQ distance space ------------------------------
    {
        double last = -1.0;
        for (float eps : {0.0f, 0.1f, 0.3f, 1.0f, -1.0f}) {
            SearchParameters p = rpqParams(256, 16);
            p.term_eps = eps;
            bool distinct = false;
            double r = recallOf(idx, p, qs, gt, &distinct);
            std::printf("[C] rpq ef=256 re=16 term_eps=%.1f recall=%.4f\n", eps, r);
            CHECK(distinct, "term_eps rpq: k distinct results");
            CHECK(r + 0.01 >= last, "recall non-decreasing as term_eps relaxes");
            last = r;
        }
    }

    if (g_fail == 0) { std::printf("ALL QCB RPQ TESTS PASSED\n"); return 0; }
    std::printf("QCB RPQ TESTS FAILED: %d\n", g_fail);
    return 1;
}
