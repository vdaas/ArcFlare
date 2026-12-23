// tests/test_search_invariants.cpp
//
// Search robustness & context invariants:
//   Part A (rpq-less search): search() with params.n_probe < 0 ("graph_entry" seeding)
//     on a multi-tier index missing RoutingPQ sidecars must not crash across all BeamModes
//     and scan_reorder values (executed in forked children to trap signals cleanly).
//   Part B (context reuse): search() with a reused SearchContext across distinct indices
//     and search modes must remain bit-identical to a fresh SearchContext.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "test_common.hpp"

static int g_failures = 0;
#define EXPECT_TRUE(c)                                                                                                 \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #c "\n";                                              \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

using ArcFlare::ArcFlareIndex;
using ArcFlare::BeamMode;
using ArcFlare::SearchContext;
using ArcFlare::SearchParameters;
using ArcFlare::SearchResult;
namespace fs = std::filesystem;

namespace {

constexpr int D_RPQ = 128, N0_RPQ = 1500, K_RPQ = 10;

int searchInChild(const ArcFlareIndex& idx, const std::vector<float>& q, BeamMode bm, int scan_reorder, int n_probe) {
    fflush(stdout);
    fflush(stderr);
    const pid_t p = fork();
    if (p < 0) return -1;
    if (p == 0) {
        try {
            SearchParameters params;
            params.k = K_RPQ;
            params.n_probe = n_probe;
            params.beam_mode = bm;
            params.scan_reorder = scan_reorder;
            SearchContext ctx;
            const auto r = idx.search(q, params, ctx);
            bool ok = static_cast<int>(r.size()) == K_RPQ;
            for (const auto& x : r)
                ok = ok && x.id < static_cast<uint32_t>(N0_RPQ) && std::isfinite(x.distance) && x.distance >= 0.f;
            _exit(ok ? 0 : 4);
        } catch (...) {
            _exit(3);
        }
    }
    int st = 0;
    if (waitpid(p, &st, 0) < 0) return -1;
    if (WIFSIGNALED(st)) return 128 + WTERMSIG(st);
    return WEXITSTATUS(st);
}

void sweep(const char* label, const ArcFlareIndex& idx, const std::vector<float>& q, int n_probe) {
    const std::pair<const char*, BeamMode> modes[] = {
        {"Auto", BeamMode::Auto}, {"FP16", BeamMode::FP16}, {"SQ4U", BeamMode::SQ4U}};
    for (int sr : {-1, 0, 64})
        for (const auto& [name, bm] : modes) {
            const int rc = searchInChild(idx, q, bm, sr, n_probe);
            if (rc != 0)
                std::cerr << label << " n_probe=" << n_probe << " scan_reorder=" << sr << " beam=" << name
                          << ": child rc=" << rc << (rc > 128 ? " (signal " + std::to_string(rc - 128) + ")" : "")
                          << "\n";
            EXPECT_TRUE(rc == 0);
        }
}

void runRpqlessSearchTests() {
    const auto base = qcbtest::gaussianVecs(N0_RPQ, D_RPQ, 2468);
    const auto q = qcbtest::gaussianVecs(1, D_RPQ, 1357)[0];

    ArcFlareIndex::Property prop;
    prop.dimension = D_RPQ;
    prop.n_entry_points = 8;
    prop.max_edges = 32;
    prop.k_clusters = 32;
    prop.metric = ArcFlare::MetricType::L2;

    const std::string dir =
        (fs::temp_directory_path() / ("arcflare_rpqless_search_" + std::to_string(getpid()))).string();
    fs::remove_all(dir);
    fs::create_directories(dir);
    {
        auto X = qcbtest::buildMTWithProp(base, D_RPQ, prop, true, 4);
        X.save(dir + "/aqindex");
        X.saveMultiTier(dir);
        std::cout << "[rpqless] with RoutingPQ, n_probe=-1 ... " << std::flush;
        const int before = g_failures;
        EXPECT_TRUE(X.hasRoutingPQ());
        sweep("with-rpq", X, q, -1);
        std::cout << (g_failures == before ? "ok" : "FAILED") << "\n";
    }
    for (const char* f : {"mt_routing_pq_codebook.bin", "mt_routing_pq_codes.bin", "mt_routing_pq_store.bin"})
        fs::remove(dir + "/" + f);

    auto L = ArcFlareIndex::load(dir + "/aqindex");
    L.loadMultiTier(dir);
    std::cout << "[rpqless] RoutingPQ-less (sidecars removed) ... " << std::flush;
    const int before = g_failures;
    EXPECT_TRUE(L.hasMultiTier());
    EXPECT_TRUE(!L.hasRoutingPQ());
    sweep("rpq-less", L, q, 0);
    sweep("rpq-less", L, q, 8);
    sweep("rpq-less", L, q, -1);
    std::cout << (g_failures == before ? "ok" : "FAILED") << "\n";
    fs::remove_all(dir);
}

std::vector<float> make_flat(int n, int dim, uint32_t seed) {
    return qcbtest::flatFromVecs(qcbtest::gaussianVecs(n, dim, seed));
}

ArcFlareIndex buildFromFlat(const std::vector<float>& flat, int n, int dim, bool angular, int k_clusters = 32) {
    std::vector<std::vector<float>> vecs(static_cast<size_t>(n), std::vector<float>(static_cast<size_t>(dim)));
    for (int i = 0; i < n; ++i)
        std::copy_n(flat.data() + static_cast<size_t>(i) * dim, dim, vecs[static_cast<size_t>(i)].data());
    ArcFlareIndex::Property prop;
    prop.dimension = dim;
    prop.max_edges = 32;
    prop.k_clusters = k_clusters;
    prop.n_entry_points = 4;
    prop.metric = angular ? ArcFlare::MetricType::Angular : ArcFlare::MetricType::L2;
    return qcbtest::buildMTWithProp(vecs, dim, prop, /*multi_tier=*/true, /*n_threads=*/4);
}

std::unique_ptr<ArcFlareIndex> reload_without_routing_pq(const ArcFlareIndex& idx, const std::string& dir) {
    fs::create_directories(dir);
    idx.save(dir + "/graph.bin");
    idx.saveMultiTier(dir);
    fs::remove(dir + "/mt_routing_pq_codebook.bin");
    auto loaded = std::make_unique<ArcFlareIndex>(ArcFlareIndex::load(dir + "/graph.bin"));
    loaded->loadMultiTier(dir);
    return loaded;
}

void checkCtxReuse(const char* name, const ArcFlareIndex& warm, const ArcFlareIndex& target,
                   const std::vector<float>& wq, const std::vector<float>& tq, int wdim, int tdim,
                   const SearchParameters& p, const SearchParameters* wp_in = nullptr) {
    const SearchParameters& wp = wp_in ? *wp_in : p;
    SearchContext shared;
    int bad = 0;
    for (int q = 0; q < 32; ++q) {
        std::vector<float> w(wq.begin() + static_cast<size_t>(q) * wdim,
                             wq.begin() + static_cast<size_t>(q + 1) * wdim);
        std::vector<float> t(tq.begin() + static_cast<size_t>(q) * tdim,
                             tq.begin() + static_cast<size_t>(q + 1) * tdim);
        SearchContext f1, f2;
        if (!qcbtest::sameResults(warm.search(w, wp, shared), warm.search(w, wp, f1))) ++bad;
        if (!qcbtest::sameResults(target.search(t, p, shared), target.search(t, p, f2))) ++bad;
        if (shared.lp.size_ != f2.lp.size_ || shared.probe_dists != f2.probe_dists ||
            shared.probe_clusters != f2.probe_clusters) {
            ++bad;
            std::cerr << "  [" << name << "] stale ctx state: lp.size_=" << shared.lp.size_ << " (fresh " << f2.lp.size_
                      << ") probe_dists=" << shared.probe_dists.size() << " (fresh " << f2.probe_dists.size()
                      << ") probe_clusters=" << shared.probe_clusters.size() << " (fresh " << f2.probe_clusters.size()
                      << ")\n";
        }
        SearchContext f3;
        if (!qcbtest::sameResults(target.search(t, p, shared), target.search(t, p, f3))) ++bad;
    }
    if (bad)
        std::cerr << "  [ctx_reuse/" << name << "] " << bad << " reused-vs-fresh mismatches\n";
    else
        std::cout << "  [ctx_reuse/" << name << "] OK\n";
    EXPECT_TRUE(bad == 0);
}

void runCtxReuseTests() {
    const int N = 1500, NQ = 32, DW = 128, DT = 64;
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

    auto warm = buildFromFlat(wflat, N, DW, /*angular=*/true, /*k_clusters=*/64);

    for (bool angular : {true, false}) {
        auto full = buildFromFlat(tflat, N, DT, angular);
        auto legacy = reload_without_routing_pq(full, tmp + (angular ? "_ang" : "_l2"));
        std::cout << (angular ? "angular" : "l2") << ": legacy hasRoutingPQ=" << legacy->hasRoutingPQ() << "\n";
        EXPECT_TRUE(!legacy->hasRoutingPQ());

        SearchParameters base;
        base.k = 10;
        base.ef = 10;
        base.max_visits = 15;
        checkCtxReuse("default", warm, *legacy, wq, tq, DW, DT, base);

        SearchParameters ap = base;
        ap.n_probe = 40;
        ap.adaptive_probe_ratio = 0.1f;
        checkCtxReuse("adaptive_probe", warm, *legacy, wq, tq, DW, DT, ap);

        SearchParameters ge = ap;
        ge.n_probe = -1;
        checkCtxReuse("graph_entry", warm, full, wq, tq, DW, DT, ge, &ap);

        for (BeamMode m : {BeamMode::Auto, BeamMode::FP16, BeamMode::SQ4U}) {
            SearchParameters bm = base;
            bm.beam_mode = m;
            checkCtxReuse(("beam_mode=" + std::to_string(static_cast<int>(m))).c_str(), warm, *legacy, wq, tq, DW, DT,
                          bm);
        }
    }
    fs::remove_all(tmp + "_ang");
    fs::remove_all(tmp + "_l2");
}

} // namespace

int main() {
    runRpqlessSearchTests();
    runCtxReuseTests();
    if (g_failures) {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "all passed\n";
    return 0;
}
