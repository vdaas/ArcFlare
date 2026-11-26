// tests/test_scantier_batch_order_independence.cpp
//
// scantier-partition-major-batch-impl task (arcflare-world1 mission).
//
// Part A (Step 0 / F1 tie-breaking, TDAD-first): proves searchScanTier()'s new (score,id)
// full-order tie-breaking makes results independent of partition scan order, using:
//   (i)  a debug env hook (AF_SCANTIER_REVERSE_PROBE) that reverses probe_clusters scan order
//   (ii) a synthetic dataset with many exact-duplicate vectors (guarantees boundary ties at
//        the top-k cutoff -- ordinary random Gaussian data almost never produces exact score
//        ties, so it would only pass Part A by accident).
//
// Part B (Step 4): searchScanTierBatch() order-independence / bit-identity with the (now
// order-independent, per Part A) single-query path, across chunk sizes, query permutations,
// reversed partition-scan order, SOAR on/off, L2/angular, adaptive_probe_ratio on/off, ragged
// chunk sizes, and post-insert dynamic-update parity.
#include "arcflare/Index.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <unistd.h>
#include <vector>

using namespace ArcFlare;

static int g_fail = 0;
#define CHECK(c, msg) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, msg); ++g_fail; } } while (0)

static std::vector<std::vector<float>> gaussianVecs(int N, int D, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<std::vector<float>> v(N, std::vector<float>(D));
    for (auto& x : v) for (auto& e : x) e = g(rng);
    return v;
}

// Dataset with heavy exact-duplication: every "cluster" of DUP vectors is an identical copy
// of one base vector. Guarantees the scan_tier heap sees many exact-score ties at the
// boundary, which is the case Step 0's tie-breaking exists to make deterministic.
static std::vector<std::vector<float>> dupHeavyVecs(int n_base, int dup, int D, uint32_t seed) {
    auto base = gaussianVecs(n_base, D, seed);
    std::vector<std::vector<float>> v;
    v.reserve(static_cast<size_t>(n_base) * dup);
    for (auto& b : base) for (int i = 0; i < dup; ++i) v.push_back(b);
    return v;
}

static ArcFlareIndex buildMT(const std::vector<std::vector<float>>& vecs, int D,
                             MetricType metric, bool soar) {
    ArcFlareIndex::Property prop;
    prop.dimension = D; prop.n_entry_points = 8; prop.max_edges = 32;
    prop.k_clusters = 24; prop.metric = metric;
    SignQuantizer bq; bq.init(D); bq.setRandomRotation(42);
    std::vector<const float*> ptrs; for (const auto& v : vecs) ptrs.push_back(v.data());
    bq.calibrateTau(ptrs, (int)std::min<size_t>(vecs.size(), 2000), metric);
    auto graph = std::make_unique<SoAGraph>((D + 63) / 64);
    ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    std::vector<float> flat; flat.reserve(vecs.size() * (size_t)D);
    for (const auto& v : vecs) flat.insert(flat.end(), v.begin(), v.end());
    idx.insertBatch(flat.data(), (int)vecs.size(), 4);
    idx.buildMultiTier();
    if (soar) idx.enableSoarSecondary(/*orthogonal=*/true);
    return idx;
}

static SearchParameters mkParams(int k, int n_probe, int scan_reorder, float apr) {
    SearchParameters p;
    p.k = k;
    p.n_probe = n_probe;
    p.scan_reorder = scan_reorder;
    p.adaptive_probe_ratio = apr;
    return p;
}

static bool sameResults(const std::vector<SearchResult>& a, const std::vector<SearchResult>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].id != b[i].id) return false;
        if (a[i].distance != b[i].distance) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Part A: Step 0 tie-breaking order-independence
// ---------------------------------------------------------------------------
static void partA(const ArcFlareIndex& idx_dup, const std::vector<std::vector<float>>& qs, int D) {
    (void)D;
    SearchContext c1, c2;
    int mismatches = 0;
    for (const auto& q : qs) {
        auto p = mkParams(10, 24, 12, 0.0f);
        setenv("AF_SCANTIER_REVERSE_PROBE", "", 0);
        unsetenv("AF_SCANTIER_REVERSE_PROBE");
        auto fwd = idx_dup.search(q, p, c1);
        setenv("AF_SCANTIER_REVERSE_PROBE", "1", 1);
        auto rev = idx_dup.search(q, p, c2);
        unsetenv("AF_SCANTIER_REVERSE_PROBE");
        if (!sameResults(fwd, rev)) ++mismatches;
    }
    std::printf("[PartA dup-heavy reverse-probe] mismatches=%d/%zu\n", mismatches, qs.size());
    CHECK(mismatches == 0, "Step0: reversing partition scan order on a duplicate-heavy "
                            "dataset must not change scan_tier top-k (bit-identical ids+dist)");
}

// ---------------------------------------------------------------------------
// Part B: searchScanTierBatch() order-independence / bit-identity with the single-query
// path (Step 4). Exercised entirely through the PUBLIC ArcFlareIndex::searchBatch(queries,
// SearchParameters, n_threads) overload (Index.cpp, scantier-partition-major-batch-impl
// Step 3a) rather than reaching into the private searchScanTierBatch()/scanTierPrepare()/
// scanTierScanPartition()/scanTierFinalize() directly -- there is no friend/test-hook
// precedent elsewhere in this codebase for reaching private ArcFlareIndex methods, and adding
// one just for this test would be scope drift beyond what the reviewed plan asked for.
//
// NOTE on chunk sizes: searchBatch's production chunk size (8 queries per
// searchScanTierBatch() call) is a fixed internal constant, not caller-controllable. Passing
// nq total queries in {1,4,7,8} to searchBatch therefore drives searchScanTierBatch's
// nq_chunk parameter to exactly that value (single chunk) -- covering the reviewed plan's
// {1,4,8} directly and its ragged {1,7,9}'s {1,7} directly. nq=9 and nq=16 are exercised as
// TWO chunks (8+1 and 8+8) rather than one chunk of size 9 or 16; this is a strictly harder
// test (it additionally exercises cross-chunk isolation / the thread_local scratch's lazy-
// clear-and-reuse between consecutive chunks on the same thread) so it is kept as the
// public-API-reachable substitute for the plan's literal "nq_chunk=16" case.
// ---------------------------------------------------------------------------

// Runs a full single-query reference pass, then compares ArcFlareIndex::searchBatch() against
// it for nq in {1,4,7,8,9,16} (see NOTE above). Every mismatch is reported by label.
static void checkBatchMatchesSingle(const ArcFlareIndex& idx,
                                     const std::vector<std::vector<float>>& qs,
                                     const SearchParameters& params, const char* label) {
    SearchContext single_ctx;
    std::vector<std::vector<SearchResult>> single(qs.size());
    for (size_t i = 0; i < qs.size(); ++i) single[i] = idx.search(qs[i], params, single_ctx);

    for (int nq_total : {1, 4, 7, 8, 9, 16}) {
        if (static_cast<size_t>(nq_total) > qs.size()) continue;
        std::vector<std::vector<float>> subset(qs.begin(), qs.begin() + nq_total);
        auto batch = idx.searchBatch(subset, params, /*n_threads=*/1);
        int mism = 0;
        for (int i = 0; i < nq_total; ++i)
            if (!sameResults(batch[static_cast<size_t>(i)], single[static_cast<size_t>(i)])) ++mism;
        std::printf("[PartB %s] nq=%d mismatches=%d/%d\n", label, nq_total, mism, nq_total);
        CHECK(mism == 0, "searchBatch must be bit-identical to per-query search() for this nq");
    }
}

// Query-order permutation invariance: a query's batch result must not depend on which other
// queries share its chunk or their relative order. Verified transitively -- both the original
// and a permuted submission are checked against the single-query ground truth per query
// identity (checkBatchMatchesSingle above already proves original-order equality; this adds
// the permuted-order equality, so by identity both submissions equal the same per-query truth
// and therefore each other).
static void checkPermutationInvariance(const ArcFlareIndex& idx,
                                        const std::vector<std::vector<float>>& qs,
                                        const SearchParameters& params, const char* label) {
    const int nq = static_cast<int>(std::min<size_t>(qs.size(), 16));
    std::vector<std::vector<float>> orig(qs.begin(), qs.begin() + nq);
    std::vector<int> perm(static_cast<size_t>(nq));
    for (int i = 0; i < nq; ++i) perm[static_cast<size_t>(i)] = nq - 1 - i;  // reverse permutation
    std::vector<std::vector<float>> permuted(static_cast<size_t>(nq));
    for (int i = 0; i < nq; ++i) permuted[static_cast<size_t>(i)] = orig[static_cast<size_t>(perm[static_cast<size_t>(i)])];

    SearchContext single_ctx;
    std::vector<std::vector<SearchResult>> single_by_orig_idx(static_cast<size_t>(nq));
    for (int i = 0; i < nq; ++i) single_by_orig_idx[static_cast<size_t>(i)] = idx.search(orig[static_cast<size_t>(i)], params, single_ctx);

    auto batch_permuted = idx.searchBatch(permuted, params, /*n_threads=*/1);
    int mism = 0;
    for (int i = 0; i < nq; ++i) {
        const int orig_idx = perm[static_cast<size_t>(i)];
        if (!sameResults(batch_permuted[static_cast<size_t>(i)], single_by_orig_idx[static_cast<size_t>(orig_idx)])) ++mism;
    }
    std::printf("[PartB %s permutation] mismatches=%d/%d\n", label, mism, nq);
    CHECK(mism == 0, "batch result for a query must not depend on chunk order/composition");
}

// Reversed partition-scan order invariance through the BATCH entry point (Part A only
// exercised this through the single-query path).
static void checkReverseProbeBatch(const ArcFlareIndex& idx,
                                    const std::vector<std::vector<float>>& qs,
                                    const SearchParameters& params, const char* label) {
    const int nq = static_cast<int>(std::min<size_t>(qs.size(), 9));
    std::vector<std::vector<float>> subset(qs.begin(), qs.begin() + nq);
    unsetenv("AF_SCANTIER_REVERSE_PROBE");
    auto fwd = idx.searchBatch(subset, params, /*n_threads=*/1);
    setenv("AF_SCANTIER_REVERSE_PROBE", "1", 1);
    auto rev = idx.searchBatch(subset, params, /*n_threads=*/1);
    unsetenv("AF_SCANTIER_REVERSE_PROBE");
    int mism = 0;
    for (int i = 0; i < nq; ++i)
        if (!sameResults(fwd[static_cast<size_t>(i)], rev[static_cast<size_t>(i)])) ++mism;
    std::printf("[PartB %s reverse-probe batch] mismatches=%d/%d\n", label, mism, nq);
    CHECK(mism == 0, "reversing partition scan order must not change batched scan_tier results");
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int D = 64;

    // ---- Part A dataset: 200 base vectors x 20 exact duplicates = 4000 nodes ----
    auto dup_ds = dupHeavyVecs(200, 20, D, 7);
    auto idx_dup = buildMT(dup_ds, D, MetricType::L2, /*soar=*/false);
    auto qs = gaussianVecs(60, D, 999);
    partA(idx_dup, qs, D);

    // ---- Part B: 5(SOAR x metric x apr) + 6(dup-heavy) + 7(ragged, folded into
    //      checkBatchMatchesSingle's nq sweep) + 8(dynamic update) ----
    auto gauss_ds = gaussianVecs(3000, D, 11);
    auto bqs      = gaussianVecs(20, D, 4242);

    struct Combo { MetricType metric; bool soar; const char* label; };
    const Combo combos[] = {
        {MetricType::L2, false, "L2-noSOAR"},
        {MetricType::L2, true,  "L2-SOAR"},
        {MetricType::Angular, false, "Ang-noSOAR"},
        {MetricType::Angular, true,  "Ang-SOAR"},
    };
    for (const auto& combo : combos) {
        auto idx = buildMT(gauss_ds, D, combo.metric, combo.soar);
        for (float apr : {0.0f, 0.6f}) {
            auto p = mkParams(10, 24, 16, apr);
            std::string label = std::string(combo.label) + "-apr" + std::to_string(apr);
            checkBatchMatchesSingle(idx, bqs, p, label.c_str());
        }
        auto p_perm = mkParams(10, 24, 16, 0.0f);
        checkPermutationInvariance(idx, bqs, p_perm, combo.label);
        checkReverseProbeBatch(idx, bqs, p_perm, combo.label);
    }

    // ---- Test 6 (dup-heavy) through the batch entry point, tighter cap to stress the
    //      approx-score-tie boundary (same parameterization validated to be discriminating
    //      in Part A's disprove-then-confirm cycle). ----
    {
        auto p_tight = mkParams(10, 24, 12, 0.0f);
        checkBatchMatchesSingle(idx_dup, qs, p_tight, "dup-heavy-tightcap");
    }

    // ---- Test 8: dynamic update (insert) parity between single-query and batch paths ----
    {
        auto idx = buildMT(gauss_ds, D, MetricType::L2, /*soar=*/false);
        auto extra = gaussianVecs(50, D, 777);
        for (const auto& v : extra) idx.insert(v);
        auto p = mkParams(10, 24, 16, 0.0f);
        auto mixed_qs = bqs;                       // old queries
        for (auto& v : extra) mixed_qs.push_back(v); // + the newly-inserted vectors themselves
        checkBatchMatchesSingle(idx, mixed_qs, p, "post-insert");
    }

    // ---- Test 9: Wave 3 unpadded raw-space RoutingPQ (D=65 -> M=33, D_sub=2) + AVQ + save/load ----
    {
        const int D65 = 65;
        auto ds65 = gaussianVecs(1200, D65, 515);
        auto qs65 = gaussianVecs(20, D65, 616);
        auto idx65 = buildMT(ds65, D65, MetricType::Angular, /*soar=*/false);
        idx65.rebuildRoutingPQ(33, 0.2f, /*raw_space=*/true);
        const std::string tmpdir = "/tmp/af_test_raw_rpq_" + std::to_string((long)::getpid());
        std::filesystem::create_directories(tmpdir);
        idx65.save(tmpdir + "/aqindex");
        idx65.saveMultiTier(tmpdir);
        ArcFlareIndex loaded = ArcFlareIndex::load(tmpdir + "/aqindex");
        loaded.loadMultiTier(tmpdir);
        auto p65 = mkParams(10, 24, 64, 0.0f);
        checkBatchMatchesSingle(loaded, qs65, p65, "Ang-raw-M33-loaded");
        std::filesystem::remove_all(tmpdir);
    }

    // ---- Test 10: Wave 7 Residual-PQ + 4Q + Global 2-Band ScanTier bit-identity & save/load ----
    {
        const int D100 = 100;
        auto ds_res = gaussianVecs(1600, D100, 717);
        auto qs_res = gaussianVecs(260, D100, 818);
        ArcFlareIndex::Property prop;
        prop.dimension = D100; prop.n_entry_points = 8; prop.max_edges = 32;
        prop.k_clusters = 120; prop.metric = MetricType::Angular;
        SignQuantizer bq; bq.init(D100); bq.setRandomRotation(42);
        std::vector<const float*> ptrs; for (const auto& v : ds_res) ptrs.push_back(v.data());
        bq.calibrateTau(ptrs, (int)ds_res.size(), MetricType::Angular);
        auto graph = std::make_unique<SoAGraph>((D100 + 63) / 64);
        ArcFlareIndex idx_res(prop, std::move(bq), std::move(graph), {}, {});
        std::vector<float> flat; flat.reserve(ds_res.size() * D100);
        for (const auto& v : ds_res) flat.insert(flat.end(), v.begin(), v.end());
        idx_res.insertBatch(flat.data(), (int)ds_res.size(), 4);
        idx_res.buildMultiTier();
        idx_res.rebuildRoutingPQ(50, 0.2f, /*raw_space=*/true, /*residual=*/true);

        const std::string tmpdir = "/tmp/af_test_res_rpq_" + std::to_string((long)::getpid());
        std::filesystem::create_directories(tmpdir);
        idx_res.save(tmpdir + "/aqindex");
        idx_res.saveMultiTier(tmpdir);
        ArcFlareIndex loaded = ArcFlareIndex::load(tmpdir + "/aqindex");
        loaded.loadMultiTier(tmpdir);

        for (int np : {24, 110, 220}) {
            auto p_res = mkParams(10, np, 48, 0.0f);
            // Reverse probe single-query check (proves scan_cid_bias is permutation-invariant).
            int rev_mis = 0;
            {
                SearchContext c1, c2;
                for (int i = 0; i < 20; ++i) {
                    unsetenv("AF_SCANTIER_REVERSE_PROBE");
                    auto fwd = idx_res.search(qs_res[i], p_res, c1);
                    setenv("AF_SCANTIER_REVERSE_PROBE", "1", 1);
                    auto rev = idx_res.search(qs_res[i], p_res, c2);
                    unsetenv("AF_SCANTIER_REVERSE_PROBE");
                    if (!sameResults(fwd, rev)) ++rev_mis;
                }
            }
            CHECK(rev_mis == 0, ("Residual-PQ reverse-probe mismatch np=" + std::to_string(np)).c_str());

            // Pre-save single vs loaded batch (both AF_SCAN_GLOBAL=0 and AF_SCAN_GLOBAL=1, nq=260 >= 256).
            std::vector<std::vector<SearchResult>> singles(qs_res.size());
            {
                SearchContext cs;
                for (size_t i = 0; i < qs_res.size(); ++i)
                    singles[i] = idx_res.search(qs_res[i], p_res, cs);
            }
            for (const char* glob_val : {"0", "1"}) {
                setenv("AF_SCAN_GLOBAL", glob_val, 1);
                auto bat = loaded.searchBatch(qs_res, p_res, 8);
                unsetenv("AF_SCAN_GLOBAL");
                int bmis = 0;
                for (size_t i = 0; i < qs_res.size(); ++i)
                    if (!sameResults(singles[i], bat[i])) ++bmis;
                std::printf("[Test10 Res-PQ np=%d global=%s] mismatches=%d/%zu\n",
                            np, glob_val, bmis, qs_res.size());
                CHECK(bmis == 0, ("Residual-PQ batch vs single mismatch np=" + std::to_string(np) +
                                  " global=" + glob_val).c_str());
            }
        }
        std::filesystem::remove_all(tmpdir);
    }

    if (g_fail == 0) { std::printf("ALL SCANTIER_BATCH_ORDER_INDEPENDENCE TESTS PASSED\n"); return 0; }
    std::printf("SCANTIER_BATCH_ORDER_INDEPENDENCE TESTS FAILED: %d\n", g_fail);
    return 1;
}
