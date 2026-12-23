// tests/bench_reach_probe.cpp
// Read-only diagnostic: how much of a built index is reachable by BFS over layer 0 from the entry
// points and from the seeds the benchmark search path really uses (upper-layer descent endpoints).
//
// Usage: bench_reach_probe <idx_dir> <hdf5> <mode: sq4u|fp16_hs|default> [ef=64]
//
// Reports (one "key = value" per line, grep-friendly):
//   live nodes, edges, zero in-degree / zero out-degree live nodes,
//   unreached live nodes from entry_points_, from the hnsw upper entry, from the union of descent
//   endpoints over all test queries, and the worst single-endpoint reach,
//   ground-truth exposure: share of (query, top-k GT) pairs whose node is NOT reached from the seed union.
// No library state is modified.
#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
#include "arcflare/SearchContext.hpp"
#define private public
#include "arcflare/Index.hpp"
#undef private
#include "cli_common.hpp"
#include "hdf5_io.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using ArcFlare::ArcFlareIndex;

namespace {

struct Adj {
    const ArcFlare::SoAGraph* g;
    uint32_t N;
    template <class F> void each(uint32_t v, F&& f) const {
        for (uint32_t x : g->getNeighbors(v)) f(x);
        for (uint32_t x : g->getOverflow(v)) f(x);
    }
};

// BFS from `seeds` over live nodes; returns visited flags and the visited count.
size_t bfs(const Adj& a, const std::vector<uint32_t>& seeds, std::vector<char>& seen) {
    seen.assign(a.N, 0);
    std::vector<uint32_t> st;
    size_t cnt = 0;
    for (uint32_t s : seeds)
        if (s < a.N && !seen[s]) {
            seen[s] = 1;
            st.push_back(s);
            ++cnt;
        }
    while (!st.empty()) {
        const uint32_t v = st.back();
        st.pop_back();
        a.each(v, [&](uint32_t x) {
            if (x < a.N && !seen[x]) {
                seen[x] = 1;
                st.push_back(x);
                ++cnt;
            }
        });
    }
    return cnt;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <idx_dir> <hdf5> <sq4u|fp16_hs|default> [ef=64]\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1], h5 = argv[2], mode = argv[3];
    const int ef = argc > 4 ? atoi(argv[4]) : 64;

    auto idx = ArcFlare::ArcFlareIndex::load(dir + "/aqindex");
    idx.loadMultiTier(dir);
    const auto& g = *idx.graph_;
    const uint32_t N = (uint32_t)g.size();
    Adj a{&g, N};

    std::vector<char> live(N, 1);
    uint32_t n_live = 0;
    for (uint32_t i = 0; i < N; ++i) {
        live[i] = !g.isTombstone(i);
        n_live += live[i];
    }
    std::vector<uint32_t> indeg(N, 0);
    uint64_t edges = 0, zero_out = 0;
    for (uint32_t v = 0; v < N; ++v) {
        uint32_t deg = 0;
        a.each(v, [&](uint32_t x) {
            if (x < N) {
                ++indeg[x];
                ++deg;
            }
        });
        edges += deg;
        if (live[v] && deg == 0) ++zero_out;
    }
    uint64_t zero_in = 0;
    for (uint32_t v = 0; v < N; ++v) zero_in += (live[v] && indeg[v] == 0);
    printf("N = %u\nlive = %u\nedges = %llu\navg_deg = %.2f\nhas_overflow = %d\nzero_indeg_live = "
           "%llu\nzero_outdeg_live = %llu\n",
           N, n_live, (unsigned long long)edges, (double)edges / std::max<uint32_t>(N, 1), (int)g.hasAnyOverflow(),
           (unsigned long long)zero_in, (unsigned long long)zero_out);
    printf("entry_points = %zu\nhas_hnsw_upper = %d\nhas_sq4u = %d\nhas_rpq = %d\n", idx.entry_points_.size(),
           (int)idx.hasHnswUpper(), (int)idx.hasSQ4U(), (int)idx.hasRoutingPQ());

    auto report = [&](const char* name, const std::vector<char>& seen, size_t cnt) {
        uint32_t miss = 0;
        for (uint32_t i = 0; i < N; ++i) miss += (live[i] && !seen[i]);
        printf("unreached[%s] = %u  frac = %.6f  (reached %zu)\n", name, miss, n_live ? (double)miss / n_live : 0.0,
               cnt);
        return miss;
    };

    std::vector<char> seen;
    size_t c = bfs(a, idx.entry_points_, seen);
    report("entry_points_", seen, c);
    if (idx.hasHnswUpper()) {
        c = bfs(a, {idx.hnswUpper().entry}, seen);
        report("hnsw_upper_entry", seen, c);
    }

    // Seeds the search path really uses.
    ArcFlare::SearchParameters params;
    params.k = 10;
    params.ef = ef;
    if (mode == "sq4u") {
        params.hnsw_seed = true;
        params.sq4u = true;
        params.pf2hop = true;
        params.beam_mode = ArcFlare::BeamMode::SQ4U;
    } else if (mode == "fp16_hs") {
        params.hnsw_seed = true;
        params.perdim_sq8 = true;
        params.beam_mode = ArcFlare::BeamMode::FP16;
        params.n_cluster_seeds = 64;
        params.presort_seed_mult = 24;
    } else if (mode != "default") {
        fprintf(stderr, "bad mode\n");
        return 1;
    }
    H5FloatDataset test = h5_read_float(h5, "test");
    H5IntDataset gt = h5_read_int(h5, "neighbors");
    const int D_eff = idx.dEff();
    std::vector<uint32_t> endpoints;
    size_t seeded = 0;
    {
        ArcFlare::SearchContext ctx;
        std::vector<float> q(D_eff, 0.f);
        for (int qi = 0; qi < test.n_rows; ++qi) {
            std::fill(q.begin(), q.end(), 0.f);
            std::copy(test.row(qi), test.row(qi) + std::min(test.n_cols, D_eff), q.begin());
            idx.search(q, params, ctx);
            if (ctx.stats.hnsw_seed_evals > 0) {
                ++seeded;
                endpoints.push_back(ctx.stats.hnsw_seed_id);
            }
        }
    }
    printf("queries = %d\nqueries_with_descent_seed = %zu\n", test.n_rows, seeded);
    std::vector<uint32_t> distinct = endpoints;
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    printf("distinct_descent_endpoints = %zu\n", distinct.size());

    std::vector<char> seed_seen;
    std::vector<uint32_t> union_seeds = distinct;
    for (uint32_t e : idx.entry_points_) union_seeds.push_back(e);
    if (idx.hasHnswUpper()) union_seeds.push_back(idx.hnswUpper().entry);
    c = bfs(a, union_seeds, seed_seen);
    const uint32_t miss_union =
        report(distinct.empty() ? "entry+hnsw_entry (no descent)" : "union_seed_set", seed_seen, c);

    // Worst single endpoint (what one query sees if it starts there).
    size_t worst = SIZE_MAX, nsamp = 0;
    for (size_t i = 0; i < distinct.size() && nsamp < 200; i += std::max<size_t>(1, distinct.size() / 200), ++nsamp) {
        const size_t r = bfs(a, {distinct[i]}, seen);
        worst = std::min(worst, r);
    }
    if (nsamp)
        printf("single_endpoint_reach_min = %zu  frac_of_live = %.6f  (over %zu sampled endpoints)\n", worst,
               n_live ? (double)worst / n_live : 0.0, nsamp);

    // Ground-truth exposure.
    const auto& i2e = idx.idToExternal();
    uint32_t E = (uint32_t)N;
    for (uint32_t e : i2e) E = std::max(E, e + 1);
    std::vector<uint32_t> ext2int(E, UINT32_MAX);
    for (uint32_t i = 0; i < N; ++i) ext2int[i2e.empty() ? i : i2e[i]] = i;
    uint64_t pairs = 0, pairs_miss = 0, pairs_zero_in = 0, pairs_unmapped = 0, q_aff = 0;
    for (int qi = 0; qi < gt.n_rows; ++qi) {
        bool aff = false;
        for (int j = 0; j < std::min(10, gt.n_cols); ++j) {
            const int32_t e = gt.row(qi)[j];
            if (e < 0 || (uint32_t)e >= E || ext2int[e] == UINT32_MAX) {
                ++pairs_unmapped;
                continue;
            }
            const uint32_t v = ext2int[e];
            ++pairs;
            if (!live[v]) continue;
            if (!seed_seen[v]) {
                ++pairs_miss;
                aff = true;
            }
            if (indeg[v] == 0) ++pairs_zero_in;
        }
        q_aff += aff;
    }
    printf("gt_pairs = %llu\ngt_pairs_unmapped = %llu\ngt_pairs_unreached_from_seeds = %llu  frac = "
           "%.7f\ngt_pairs_zero_indeg = %llu\n"
           "queries_with_unreached_gt = %llu\n",
           (unsigned long long)pairs, (unsigned long long)pairs_unmapped, (unsigned long long)pairs_miss,
           pairs ? (double)pairs_miss / pairs : 0.0, (unsigned long long)pairs_zero_in, (unsigned long long)q_aff);
    printf("RESULT unreached_union = %u of %u live\n", miss_union, n_live);
    return 0;
}
