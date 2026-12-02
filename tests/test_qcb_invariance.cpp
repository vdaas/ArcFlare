// tests/test_qcb_invariance.cpp — PORTABLE guard (runs in every build, no golden, no fingerprint).
//
// result_expansion is read ONLY by beam_mode=rpq. For every other beam mode (Auto/FP16/SQ8/SQ4/SQ2 and
// scan_tier), on both an L2 and an Angular index, and with implicit rerank on and off (the off variants
// exercise the explicit rerank_n / refine path that result_expansion would corrupt), the search output
// (ids and distance bits) with result_expansion in {0, 1, 7, 1000} must be bit-identical to the output
// with the field left at its default. A second block repeats this on hard angular data with an early-stopped
// beam, where the angular post-beam expansion decides the result (and asserts it is exercised).
#include "qcb_test_common.hpp"

#include <cstdio>
#include <cstring>

using namespace ArcFlare;
using namespace qcbtest;

static int g_fail = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, msg); ++g_fail; } } while (0)

static constexpr int D = 128, N = 3000, NQ = 30, K = 10;

static std::vector<uint32_t> run(const ArcFlareIndex& idx, const std::vector<std::vector<float>>& qs,
                                 const SearchParameters& p) {
    SearchContext ctx;
    std::vector<uint32_t> out;
    for (auto& q : qs)
        for (auto& r : idx.search(q, p, ctx)) {
            uint32_t b; std::memcpy(&b, &r.distance, 4);
            out.push_back(r.id); out.push_back(b);
        }
    return out;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    CHECK(kHaveResultExpansion, "SearchParameters::result_expansion must exist");
    auto qs = clusteredVecs(NQ, D, 99);
    struct M { const char* name; BeamMode m; int scan; };
    const M modes[] = {{"auto", BeamMode::Auto, -1}, {"fp16", BeamMode::FP16, -1}, {"sq8", BeamMode::SQ8, -1},
                       {"sq4", BeamMode::SQ4, -1},   {"sq2", BeamMode::SQ2, -1},   {"scan_tier", BeamMode::Auto, 100}};
    for (MetricType metric : {MetricType::L2, MetricType::Angular}) {
        const char* mn = metric == MetricType::L2 ? "L2" : "Angular";
        auto idx = buildMT(clusteredVecs(N, D, 42), D, 0, metric);
        for (const auto& m : modes) {
            for (bool implicit : {true, false}) {
                SearchParameters p;
                p.k = K; p.ef = 64; p.n_cluster_probe = 8;
                p.beam_mode = m.m; p.scan_reorder = m.scan; p.implicit_rerank = implicit;
                const auto ref = run(idx, qs, p);
                CHECK(!ref.empty(), "reference run returned results");
                int bad = 0;
                for (int re : {0, 1, 7, 1000}) {
                    SearchParameters q = p;
                    setResultExpansion(q, re);
                    bad += run(idx, qs, q) != ref;
                }
                std::printf("[%-7s %-9s implicit=%d] %s\n", mn, m.name, (int)implicit, bad ? "MISMATCH" : "identical for re in {0,1,7,1000}");
                CHECK(bad == 0, "non-rpq output must not depend on result_expansion");
            }
        }
    }
    // ---- Hard angular data + early-stopped beam (term_eps=0, 4 seeds) ------------------------------------------
    // On the clustered data above the angular post-beam expansion never changes the top-k, so a mutant that lets
    // result_expansion switch the expansion off for non-rpq modes survived. Here the expansion DECIDES the result:
    // angular_expand_n is left at its default, so the default expansion runs, and any dependence on
    // result_expansion (e.g. skipping the expansion when re>0) changes the output.
    {
        auto idx = buildMT(gaussianVecs(4000, D, 43), D, 0, MetricType::Angular);
        auto qg = gaussianVecs(NQ, D, 99);
        for (const auto& m : modes) {
            for (bool implicit : {true, false}) {
                SearchParameters p;
                p.k = K; p.ef = 64; p.n_cluster_probe = 8; p.term_eps = 0.0f; p.n_cluster_seeds = 4;
                p.beam_mode = m.m; p.scan_reorder = m.scan; p.implicit_rerank = implicit;
                const auto ref = run(idx, qg, p);
                int bad = 0;
                for (int re : {0, 1, 7, 1000}) { SearchParameters q = p; setResultExpansion(q, re); bad += run(idx, qg, q) != ref; }
                std::printf("[Angular-hard %-9s implicit=%d] %s\n", m.name, (int)implicit, bad ? "MISMATCH" : "identical for re in {0,1,7,1000}");
                CHECK(bad == 0, "non-rpq output must not depend on result_expansion (hard angular, early stop)");
            }
            // non-vacuity: in this setup the expansion really changes the output (explicit 1 vs 200 nodes)
            if (m.scan < 0 && m.m != BeamMode::SQ8) {
                SearchParameters p;
                p.k = K; p.ef = 64; p.n_cluster_probe = 8; p.term_eps = 0.0f; p.n_cluster_seeds = 4; p.beam_mode = m.m;
                SearchParameters a = p, b = p; a.angular_expand_n = 1; b.angular_expand_n = 200;
                const bool alive = run(idx, qg, a) != run(idx, qg, b);
                std::printf("[Angular-hard %-9s] expansion exercised: %s\n", m.name, alive ? "yes" : "NO (vacuous)");
                CHECK(alive, "hard-angular early-stop config exercises the post-beam expansion (test is not vacuous)");
            }
        }
    }
    if (g_fail == 0) { std::printf("ALL QCB INVARIANCE TESTS PASSED\n"); return 0; }
    std::printf("QCB INVARIANCE TESTS FAILED: %d\n", g_fail);
    return 1;
}
