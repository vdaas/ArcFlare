// tests/test_qcb_stats.cpp — observable counters for beam_mode=rpq (SearchContext::stats).
// Recall plateaus once result_expansion >= ~16, so recall cannot detect a wrong rerank size, a leaked exact
// distance, or a dead term_eps. These counters can:
//   (1) traversal exact calls == 0 under rpq, whatever implicit_rerank / term_eps_fp16 / term_eps say
//   (2) final rerank scores exactly min(pool, result_expansion*k) vectors (default re=10; rerank_n wins)
//   (3) term_eps changes the number of expanded nodes (visits) and is monotone in eps
//   (4) the d_k<=0 guard, tested on the pure rule pool_eps_stop() only: in AF_DIST_LUT builds RPQ distances are
//       never <= 0, so the guard cannot be exercised through search(). A call site that passes rpq=false would
//       therefore NOT be caught here (it is only observable in an AF_DIST_LUT=OFF build).
//   (5) the non-rpq angular post-beam expansion stays alive; rpq skips it by default.
//   (6) angular ef < max_edges: the ef->max_edges clamp is lifted for rpq (ef is honored) and kept for the others.
// Counters are verified non-vacuous: the fp16 beam shows traversal exact calls > 0.
#include "qcb_test_common.hpp"

#include <cstdio>

using namespace ArcFlare;
using namespace qcbtest;

static int g_fail = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, msg); ++g_fail; } } while (0)

static constexpr int D = 128, K = 10;

static SearchParameters rpq(int ef, int re) {
    SearchParameters p;
    p.k = K; p.ef = ef; p.n_cluster_probe = 8; p.beam_mode = kRPQ;
    setResultExpansion(p, re);
    return p;
}

// Sum of per-query stats over `nq` queries.
static Stats sum(const ArcFlareIndex& idx, const std::vector<std::vector<float>>& qs, const SearchParameters& p, int nq,
                 bool per_query_check_rerank = false, uint64_t expect = 0) {
    SearchContext ctx;
    Stats t;
    for (int i = 0; i < nq; ++i) {
        idx.search(qs[i], p, ctx);
        Stats s = statsOf(ctx);
        t.exact_trav += s.exact_trav; t.exact_rerank += s.exact_rerank; t.visits += s.visits; t.pool += s.pool;
        if (per_query_check_rerank && s.exact_rerank != expect) {
            std::printf("  query %d: exact_rerank=%llu expected %llu (pool=%llu)\n", i,
                        (unsigned long long)s.exact_rerank, (unsigned long long)expect, (unsigned long long)s.pool);
            ++g_fail;
        }
    }
    return t;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    CHECK(kHaveResultExpansion, "SearchParameters::result_expansion must exist");
    CHECK(kHasStats<SearchContext>, "SearchContext::stats must exist");
    if (!kHaveResultExpansion || !kHasStats<SearchContext>) { std::printf("QCB STATS TESTS FAILED (feature missing)\n"); return 1; }

    const int NQ = 30;
    auto qs = clusteredVecs(NQ, D, 99);
    auto idxL2  = buildMT(clusteredVecs(8000, D, 42), D, 64, MetricType::L2);
    auto idxAng = buildMT(clusteredVecs(4000, D, 42), D, 64, MetricType::Angular);
    struct I { const char* name; const ArcFlareIndex* idx; };
    const I idxs[] = {{"L2", &idxL2}, {"Angular", &idxAng}};

    // ---- non-vacuity: the fp16 beam does exact work in traversal --------------------------------
    {
        SearchParameters p; p.k = K; p.ef = 128; p.n_cluster_probe = 8; p.beam_mode = BeamMode::FP16;
        Stats s = sum(idxL2, qs, p, NQ);
        std::printf("[0] fp16 beam: exact_trav=%llu over %d queries\n", (unsigned long long)s.exact_trav, NQ);
        CHECK(s.exact_trav > 0, "counter is alive: fp16 beam scores exact distances in traversal");
    }

    for (const auto& ix : idxs) {
        // ---- (1) no exact distance in traversal --------------------------------------------------
        struct V { const char* name; SearchParameters p; };
        std::vector<V> vs;
        vs.push_back({"default", rpq(128, 10)});
        { auto p = rpq(128, 10); p.implicit_rerank = true;  vs.push_back({"implicit_rerank=1", p}); }
        { auto p = rpq(128, 10); p.term_eps_fp16 = 0.3f;    vs.push_back({"term_eps_fp16=0.3", p}); }
        { auto p = rpq(128, 10); p.term_eps = 0.2f;         vs.push_back({"term_eps=0.2", p}); }
        { auto p = rpq(128, 10); p.rerank_factor = -1;      vs.push_back({"rerank_factor=-1", p}); }
        for (auto& v : vs) {
            Stats s = sum(*ix.idx, qs, v.p, NQ);
            std::printf("[1] %-7s %-18s exact_trav=%llu\n", ix.name, v.name, (unsigned long long)s.exact_trav);
            CHECK(s.exact_trav == 0, "rpq: zero exact fp16 distances during traversal");
        }
        // ---- (2) final rerank size ----------------------------------------------------------------
        for (int re : {1, 2, 5, 7})
            sum(*ix.idx, qs, rpq(256, re), NQ, true, (uint64_t)re * K);
        sum(*ix.idx, qs, rpq(256, 0), NQ, true, 10u * K);                       // default result_expansion = 10
        { auto p = rpq(256, 2); p.rerank_n = 33; sum(*ix.idx, qs, p, NQ, true, 33); }   // rerank_n wins over re*k
        { auto p = rpq(256, 0); p.rerank_n = 33; sum(*ix.idx, qs, p, NQ, true, 33); }
        {
            Stats s = sum(*ix.idx, qs, rpq(256, 100000), NQ);                   // huge re: rerank the whole pool
            std::printf("[2] %-7s re=1e5: exact_rerank=%llu pool=%llu\n", ix.name, (unsigned long long)s.exact_rerank, (unsigned long long)s.pool);
            CHECK(s.exact_rerank == s.pool && s.pool > (uint64_t)NQ * 10 * K, "huge result_expansion reranks the whole pool");
        }
    }

    // ---- (3) term_eps shrinks the traversal, monotonically in eps ----------------------------------
    for (const auto& ix : idxs) {
        uint64_t prev = 0; bool first = true;
        for (float eps : {0.0f, 0.1f, 0.3f, 1.0f, -1.0f}) {
            auto p = rpq(512, 16); p.term_eps = eps;
            Stats s = sum(*ix.idx, qs, p, NQ);
            std::printf("[3] %-7s term_eps=%5.1f visits=%llu\n", ix.name, eps, (unsigned long long)s.visits);
            if (!first) CHECK(s.visits >= prev, "visits non-decreasing as term_eps relaxes");
            prev = s.visits; first = false;
            if (eps == 0.0f) {
                auto off = rpq(512, 16);
                Stats so = sum(*ix.idx, qs, off, NQ);
                CHECK(s.visits < so.visits, "term_eps=0 expands strictly fewer nodes than term_eps off");
            }
        }
    }
    // ---- (4) d_k<=0 guard (pure rule; RPQ distances are >= 0 in DIST_LUT builds so it is unreachable there) --
    CHECK(kHasEpsRule<>, "pool_eps_stop must exist");
    if constexpr (kHasEpsRule<>) {
        CHECK(!epsStop(1.0f, 1.2f, -0.5f, true),  "rpq: d_k < 0 -> eps rule does not stop");
        CHECK(!epsStop(1.0f, 1.2f,  0.0f, true),  "rpq: d_k == 0 -> eps rule does not stop");
        CHECK( epsStop(1.0f, 1.2f,  0.5f, true),  "rpq: d_k > 0 and dx > coeff*d_k -> stop");
        CHECK(!epsStop(0.5f, 1.2f,  0.5f, true),  "rpq: d_k > 0 and dx <= coeff*d_k -> go on");
        CHECK( epsStop(1.0f, 1.2f, -0.5f, false), "non-rpq: rule is the plain dx > coeff*d_k (unchanged)");
        CHECK(!epsStop(-1.0f, 1.2f, -0.5f, false), "non-rpq: plain comparison, negative d_k");
    }
    // ---- (5) non-rpq angular post-beam expansion stays alive (portable twin of the golden's angular configs) ----
    // QCB skips the expansion only for rpq. Early-stopped beam (term_eps=0, 4 seeds) on hard angular data: the
    // top-k must depend on angular_expand_n for the non-rpq modes, and rpq must NOT expand by default.
    {
        auto idxG = buildMT(gaussianVecs(4000, D, 43), D, 0, MetricType::Angular);
        auto qg = gaussianVecs(NQ, D, 99);
        auto hash = [&](SearchParameters p) {
            SearchContext c; uint64_t h = 1469598103934665603ull;
            for (auto& q : qg) for (auto& r : idxG.search(q, p, c)) h = (h ^ r.id) * 1099511628211ull;
            return h;
        };
        for (BeamMode m : {BeamMode::Auto, BeamMode::SQ4, BeamMode::SQ2}) {
            SearchParameters p; p.k = K; p.ef = 64; p.n_cluster_probe = 8; p.beam_mode = m; p.term_eps = 0.0f; p.n_cluster_seeds = 4;
            SearchParameters p1 = p, p2 = p; p1.angular_expand_n = 1; p2.angular_expand_n = 200;
            std::printf("[5] angular beam_mode=%d expand 1 vs 200 %s\n", (int)m, hash(p1) != hash(p2) ? "differ" : "IDENTICAL");
            CHECK(hash(p1) != hash(p2), "non-rpq angular post-beam expansion changes the result (is alive)");
        }
        // rpq: default skips the expansion (exact_rerank == re*k); explicit angular_expand_n re-enables it
        SearchParameters r = rpq(64, 5); r.term_eps = 0.0f; r.n_cluster_seeds = 4;
        SearchContext c;
        idxG.search(qg[0], r, c);
        CHECK(statsOf(c).exact_rerank == 5u * K, "rpq on angular: no post-beam expansion by default");
        r.angular_expand_n = 200;
        idxG.search(qg[0], r, c);
        CHECK(statsOf(c).exact_rerank > 5u * K, "rpq on angular: explicit angular_expand_n re-enables the expansion");
    }
    // ---- (6) angular ef < max_edges: rpq honors ef; non-rpq keeps the max_edges clamp --------------------------
    // buildMT uses max_edges=32. rpq: ef=16 must expand fewer nodes than ef=32. fp16/sq4: ef=16 is clamped to 32,
    // so the result is identical to ef=32.
    {
        constexpr int M = 32;
        const auto rp = [&](int ef) { SearchParameters p = rpq(ef, 10); p.term_eps = -1.0f; return p; };
        Stats lo = sum(idxAng, qs, rp(16), NQ), hi = sum(idxAng, qs, rp(M), NQ);
        std::printf("[6] angular rpq visits ef=16: %llu  ef=%d: %llu\n", (unsigned long long)lo.visits, M, (unsigned long long)hi.visits);
        CHECK(lo.visits < hi.visits, "rpq on angular: ef < max_edges is honored (fewer expansions than ef=max_edges)");
        auto hash = [&](SearchParameters p) {
            SearchContext c; uint64_t h = 1469598103934665603ull;
            for (auto& q : qs) for (auto& r : idxAng.search(q, p, c)) h = (h ^ r.id) * 1099511628211ull;
            return h;
        };
        for (BeamMode m : {BeamMode::FP16, BeamMode::SQ4}) {
            SearchParameters p; p.k = K; p.n_cluster_probe = 8; p.beam_mode = m;
            SearchParameters p1 = p, p2 = p; p1.ef = 16; p2.ef = M;
            std::printf("[6] angular beam_mode=%d ef=16 vs ef=%d %s\n", (int)m, M, hash(p1) == hash(p2) ? "identical" : "DIFFER");
            CHECK(hash(p1) == hash(p2), "non-rpq angular: ef < max_edges is clamped to max_edges (results identical)");
        }
    }
    if (g_fail == 0) { std::printf("ALL QCB STATS TESTS PASSED\n"); return 0; }
    std::printf("QCB STATS TESTS FAILED: %d\n", g_fail);
    return 1;
}
