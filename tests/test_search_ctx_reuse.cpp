// tests/test_search_ctx_reuse.cpp
//
// ArcFlareIndex::search with a REUSED SearchContext must be bit-identical to search with a
// FRESH SearchContext, including when the context was last used by a different index.
// Regression guard for per-query state (BeamPool lp, q_sq8, probe_dists, ...) leaking
// between queries: lp is only reset when the batch-routing path is active, but is read by
// the adaptive-ef and angular fp16-early-exit paths.
#include "arcflare/Index.hpp"
#include "arcflare/SearchContext.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using ArcFlare::ArcFlareIndex;
using ArcFlare::BeamMode;
using ArcFlare::SearchContext;
using ArcFlare::SearchParameters;
using ArcFlare::SearchResult;

static int g_failures = 0;
#define EXPECT_TRUE(c) \
    do { if (!(c)) { std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #c "\n"; ++g_failures; } } while (0)

static std::vector<float> make_flat(int n, int dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> v(static_cast<size_t>(n) * dim);
    for (auto& x : v) x = nd(rng);
    return v;
}

static ArcFlareIndex build(const std::vector<float>& flat, int n, int dim, bool angular, int k_clusters = 32) {
    ArcFlareIndex::Property prop;
    prop.dimension      = dim;
    prop.max_edges      = 32;
    prop.k_clusters     = k_clusters;
    prop.n_entry_points = 4;
    prop.metric = angular ? ArcFlare::MetricType::Angular : ArcFlare::MetricType::L2;
    ArcFlare::SignQuantizer bq;
    bq.init(dim);
    bq.setRandomRotation(42);
    std::vector<const float*> ptrs;
    for (int i = 0; i < std::min(n, 2000); ++i) ptrs.push_back(flat.data() + static_cast<size_t>(i) * dim);
    bq.calibrateTau(ptrs, static_cast<int>(ptrs.size()), prop.metric);
    auto graph = std::make_unique<ArcFlare::SoAGraph>((dim + 63) / 64);
    ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    idx.insertBatch(flat.data(), n, 4);
    idx.buildMultiTier();
    return idx;
}

// Persist idx, drop the RoutingPQ codebook (legacy layout), and load it back: the loaded
// index has hasRoutingPQ()==false, so search() takes the non-batch path where lp is not reset.
static std::unique_ptr<ArcFlareIndex> reload_without_routing_pq(const ArcFlareIndex& idx, const std::string& dir) {
    fs::create_directories(dir);
    idx.save(dir + "/graph.bin");
    idx.saveMultiTier(dir);
    fs::remove(dir + "/mt_routing_pq_codebook.bin");
    auto loaded = std::make_unique<ArcFlareIndex>(ArcFlareIndex::load(dir + "/graph.bin"));
    loaded->loadMultiTier(dir);
    return loaded;
}

static bool same(const std::vector<SearchResult>& a, const std::vector<SearchResult>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].id != b[i].id || std::memcmp(&a[i].distance, &b[i].distance, sizeof(float)) != 0) return false;
    return true;
}

// Alternate warm (batch-path) and target indexes through ONE context; every result must
// equal the fresh-context result.
static void check(const char* name, const ArcFlareIndex& warm, const ArcFlareIndex& target,
                  const std::vector<float>& wq, const std::vector<float>& tq, int wdim, int tdim,
                  const SearchParameters& p, const SearchParameters* wp_in = nullptr) {
    const SearchParameters& wp = wp_in ? *wp_in : p;
    SearchContext shared;
    int bad = 0;
    for (int q = 0; q < 32; ++q) {
        std::vector<float> w(wq.begin() + static_cast<size_t>(q) * wdim, wq.begin() + static_cast<size_t>(q + 1) * wdim);
        std::vector<float> t(tq.begin() + static_cast<size_t>(q) * tdim, tq.begin() + static_cast<size_t>(q + 1) * tdim);
        SearchContext f1, f2;
        if (!same(warm.search(w, wp, shared), warm.search(w, wp, f1))) ++bad;
        if (!same(target.search(t, p, shared), target.search(t, p, f2))) ++bad;
        // White-box: per-query state left in the context must reflect only the target query
        // (lp is never written on the non-batch path; q_sq8/probe_* are not re-filled there).
        if (shared.lp.size_ != f2.lp.size_ || shared.q_sq8 != f2.q_sq8 ||
            shared.probe_dists != f2.probe_dists || shared.probe_clusters != f2.probe_clusters) {
            ++bad;
            std::cerr << "  [" << name << "] stale ctx state: lp.size_=" << shared.lp.size_ << " (fresh "
                      << f2.lp.size_ << ") q_sq8=" << shared.q_sq8.size() << " (fresh " << f2.q_sq8.size()
                      << ") probe_dists=" << shared.probe_dists.size() << " (fresh " << f2.probe_dists.size()
                      << ") probe_clusters=" << shared.probe_clusters.size() << " (fresh "
                      << f2.probe_clusters.size() << ")\n";
        }
        // consecutive queries on the same index
        SearchContext f3;
        if (!same(target.search(t, p, shared), target.search(t, p, f3))) ++bad;
    }
    if (bad) std::cerr << "  [" << name << "] " << bad << " reused-vs-fresh mismatches\n";
    else     std::cout << "  [" << name << "] OK\n";
    EXPECT_TRUE(bad == 0);
}

int main() {
    const int N = 1500;
    const int NQ = 32;
    const int DW = 128, DT = 64;   // d_eff>=128: batch beam active; the target is reloaded without RPQ
    // Warm index: tight duplicate clusters so its pool's k-th distance is ~0. A stale lp then
    // yields a near-zero feef threshold that visibly prunes the target's angular expansion.
    auto wcent = make_flat(N / 10, DW, 1);
    auto wnoise = make_flat(N, DW, 5);
    std::vector<float> wflat(static_cast<size_t>(N) * DW);
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < DW; ++d)
            wflat[static_cast<size_t>(i) * DW + d] =
                wcent[static_cast<size_t>(i / 10) * DW + d] + 1e-4f * wnoise[static_cast<size_t>(i) * DW + d];
    auto tflat = make_flat(N, DT, 2);
    std::vector<float> wq(wcent.begin(), wcent.begin() + static_cast<size_t>(NQ) * DW);
    auto tq = make_flat(NQ, DT, 4);

    const std::string tmp = (fs::temp_directory_path() / "af_ctx_reuse_test").string();
    fs::remove_all(tmp);

    auto warm = build(wflat, N, DW, /*angular=*/true, /*k_clusters=*/64);

    for (bool angular : {true, false}) {
        auto full = build(tflat, N, DT, angular);
        auto legacy = reload_without_routing_pq(full, tmp + (angular ? "_ang" : "_l2"));
        std::cout << (angular ? "angular" : "l2") << ": legacy hasRoutingPQ=" << legacy->hasRoutingPQ() << "\n";
        EXPECT_TRUE(!legacy->hasRoutingPQ());

        SearchParameters base;
        base.k = 10;
        base.ef = 10;
        base.max_visits = 15;  // truncate the beam so angular expansion contributes to the top-k
        check("default", warm, *legacy, wq, tq, DW, DT, base);

        SearchParameters feef = base;
        feef.fp16_early_exit_factor = 0.0f;
        check("feef", warm, *legacy, wq, tq, DW, DT, feef);

        // The warm index fills ctx.probe_dists (n_probe>1 centroid scan); the RoutingPQ-less target
        // takes the non-scan branch, which must not trim probe_clusters with those stale distances.
        SearchParameters ap = base;
        ap.n_probe = 40;
        ap.adaptive_probe_ratio = 0.1f;
        check("adaptive_probe", warm, *legacy, wq, tq, DW, DT, ap);

        // Graph-entry seeding (n_probe<0, full index: the RoutingPQ-less one cannot seed this way) never touches probe_clusters/probe_dists: they must not
        // carry the warm index's values.
        SearchParameters ge = ap;
        ge.n_probe = -1;
        check("graph_entry", warm, full, wq, tq, DW, DT, ge, &ap);

        SearchParameters ad = base;
        ad.adaptive_ef_threshold = 0.0f;
        ad.adaptive_ef_extended = 200;
        check("adaptive_ef", warm, *legacy, wq, tq, DW, DT, ad);

        for (BeamMode m : {BeamMode::FP16, BeamMode::SQ8, BeamMode::SQ4, BeamMode::SQ2, BeamMode::RPQ}) {
            SearchParameters bm = feef;
            bm.beam_mode = m;
            bm.adaptive_ef_threshold = 0.0f;
            bm.adaptive_ef_extended = 200;
            check(("beam_mode=" + std::to_string(static_cast<int>(m))).c_str(), warm, *legacy, wq, tq, DW, DT, bm);
        }
    }
    fs::remove_all(tmp + "_ang");
    fs::remove_all(tmp + "_l2");

    if (g_failures) { std::cerr << g_failures << " FAILED\n"; return 1; }
    std::cout << "test_search_ctx_reuse: all OK\n";
    return 0;
}
