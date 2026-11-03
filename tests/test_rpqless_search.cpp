// tests/test_rpqless_search.cpp
//
// search() with params.n_probe < 0 ("graph_entry" seeding) on an index that has multi-tier state but
// NO RoutingPQ (the mt_routing_pq_* sidecars are missing at loadMultiTier) must not crash.
// Regression: graph_entry seeding called coarse_dist() -> routingPQDist() unconditionally, which
// dereferences the empty routing_pq_codes_ (data()==nullptr + node_id*M) -> SIGSEGV on the first query.
// n_probe >= 0 never crashed (it falls back to the ADC tier-2 seeding path when !hasRoutingPQ()).
//
// Contract checked: for every BeamMode x scan_reorder, n_probe=-1 on a RoutingPQ-less index
// returns a valid result (k hits, ids < N, finite non-negative distances) -- i.e. it falls back to
// the standard seeding path like n_probe=0 does. Each search runs in a forked child so a crash is
// reported as a test failure instead of killing ctest.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
#define private public
#include "arcflare/Index.hpp"
#undef private

static int g_failures = 0;
#define EXPECT_TRUE(c) \
    do { if (!(c)) { std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #c "\n"; ++g_failures; } } while (0)

using ArcFlare::ArcFlareIndex;
using ArcFlare::BeamMode;
namespace fs = std::filesystem;

static constexpr int D = 128, N0 = 1500, K = 10;

static std::vector<std::vector<float>> gaussian(int N, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::vector<float>> v(N, std::vector<float>(D));
    for (auto& r : v) for (auto& x : r) x = dist(rng);
    return v;
}

static ArcFlareIndex buildMultiTier(const std::vector<std::vector<float>>& vecs) {
    ArcFlareIndex::Property prop;
    prop.dimension      = D;
    prop.n_entry_points = 8;
    prop.max_edges      = 32;
    prop.k_clusters     = 32;
    prop.metric         = ArcFlare::MetricType::L2;
    ArcFlare::SignQuantizer bq;
    bq.init(D);
    bq.setRandomRotation(42);
    std::vector<const float*> ptrs;
    for (const auto& v : vecs) ptrs.push_back(v.data());
    bq.calibrateTau(ptrs, static_cast<int>(std::min<size_t>(vecs.size(), 2000)), prop.metric);
    auto graph = std::make_unique<ArcFlare::SoAGraph>(D / 64);
    ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    std::vector<float> flat;
    for (const auto& v : vecs) flat.insert(flat.end(), v.begin(), v.end());
    idx.insertBatch(flat.data(), static_cast<int>(vecs.size()), 4);
    idx.buildMultiTier();
    return idx;
}

// Runs one search in a forked child. Returns 0 on a valid result, 4 on an invalid result,
// 3 on an exception, 128+sig if the child was killed by a signal.
static int searchInChild(const ArcFlareIndex& idx, const std::vector<float>& q, BeamMode bm,
                         int scan_reorder, int n_probe) {
    fflush(stdout); fflush(stderr);
    const pid_t p = fork();
    if (p < 0) return -1;
    if (p == 0) {
        try {
            auto params = idx.buildLegacyParams(K, 0.2f, 0.4f, 0, 0);
            params.n_probe      = n_probe;
            params.beam_mode    = bm;
            params.scan_reorder = scan_reorder;
            ArcFlare::SearchContext ctx;
            const auto r = idx.search(q, params, ctx);
            bool ok = static_cast<int>(r.size()) == K;
            for (const auto& x : r)
                ok = ok && x.id < static_cast<uint32_t>(N0) && std::isfinite(x.distance) && x.distance >= 0.f;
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

static void sweep(const char* label, const ArcFlareIndex& idx, const std::vector<float>& q, int n_probe) {
    const std::pair<const char*, BeamMode> modes[] = {
        {"Auto", BeamMode::Auto}, {"FP16", BeamMode::FP16}, {"SQ8", BeamMode::SQ8},
        {"SQ4", BeamMode::SQ4},   {"SQ2", BeamMode::SQ2}};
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

int main() {
    const auto base = gaussian(N0, 2468);
    const auto q    = gaussian(1, 1357)[0];

    const std::string dir = (fs::temp_directory_path() / ("arcflare_rpqless_search_" + std::to_string(getpid()))).string();
    fs::remove_all(dir);
    fs::create_directories(dir);
    {
        auto X = buildMultiTier(base);
        X.save(dir + "/aqindex");
        X.saveMultiTier(dir);
        // Control: with RoutingPQ, n_probe=-1 works in every mode.
        std::cout << "with RoutingPQ, n_probe=-1 ... " << std::flush;
        const int before = g_failures;
        EXPECT_TRUE(X.hasRoutingPQ());
        sweep("with-rpq", X, q, -1);
        std::cout << (g_failures == before ? "ok" : "FAILED") << "\n";
    }
    for (const char* f : {"mt_routing_pq_codebook.bin", "mt_routing_pq_codes.bin", "mt_routing_pq_store.bin"})
        fs::remove(dir + "/" + f);

    auto L = ArcFlareIndex::load(dir + "/aqindex");
    L.loadMultiTier(dir);
    std::cout << "RoutingPQ-less (sidecars removed) ... " << std::flush;
    const int before = g_failures;
    EXPECT_TRUE(L.has_multi_tier_);
    EXPECT_TRUE(!L.hasRoutingPQ());
    sweep("rpq-less", L, q, 0);    // control: standard seeding path, always worked
    sweep("rpq-less", L, q, 8);
    sweep("rpq-less", L, q, -1);   // graph_entry seeding: crashed
    std::cout << (g_failures == before ? "ok" : "FAILED") << "\n";

    fs::remove_all(dir);
    if (g_failures) { std::cerr << g_failures << " failure(s)\n"; return 1; }
    std::cout << "all passed\n";
    return 0;
}
