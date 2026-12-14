// Scratch: static dup-heavy Angular/L2 index with and without DedupMap (fuzz 'dup' kind shape: N rows drawn from a
// small pool of distinct vectors). Reports distance-threshold recall (oracle k-th + 4e-3 chordal) and result-count shortfall.
#include "arcflare/DedupMap.hpp"
#include "arcflare/Index.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace ArcFlare;

static double dist(MetricType m, const float* a, const float* b, int D) {
    double s = 0, na = 0, nb = 0, dot = 0;
    for (int i = 0; i < D; ++i) { double t = (double)a[i] - b[i]; s += t * t; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i]; dot += (double)a[i] * b[i]; }
    if (m == MetricType::Angular) { double c = dot / std::sqrt(na * nb); return std::sqrt(std::max(0.0, 2 - 2 * c)); }
    return std::sqrt(s);
}

int main() {
    const int D = 16, N = 1000, K = 10;
    for (MetricType m : {MetricType::Angular, MetricType::L2}) {
        for (int pool_n : {1, 2, 3, N / 16, N / 4}) {
            double rec[2] = {0, 0}, short_[2] = {0, 0}; int cnt[2] = {0, 0};
            for (int seed = 0; seed < 5; ++seed) {
                std::mt19937 rng(100 + seed); std::normal_distribution<float> g(0.f, 1.f);
                std::vector<float> pool((size_t)pool_n * D); for (auto& x : pool) x = g(rng);
                std::vector<float> data((size_t)N * D);
                for (int i = 0; i < N; ++i) std::copy_n(&pool[(size_t)(rng() % pool_n) * D], D, &data[(size_t)i * D]);
                for (int variant = 0; variant < 2; ++variant) {
                    std::vector<uint32_t> rows; DedupMap dm;
                    std::vector<float> use;
                    if (variant) { dm = DedupMap::build(data.data(), N, D, &rows); use.resize(rows.size() * D); for (size_t i = 0; i < rows.size(); ++i) std::copy_n(&data[(size_t)rows[i] * D], D, &use[i * D]); }
                    else use = data;
                    const int n = (int)(use.size() / D);
                    ArcFlareIndex::Property prop; prop.dimension = D; prop.n_entry_points = 8; prop.max_edges = 24; prop.k_clusters = 16; prop.metric = m;
                    SignQuantizer bq; bq.init(D); bq.setRandomRotation(77);
                    std::vector<const float*> ptrs(n); for (int i = 0; i < n; ++i) ptrs[i] = &use[(size_t)i * D];
                    bq.calibrateTau(ptrs, n, m);
                    ArcFlareIndex idx(prop, std::move(bq), std::make_unique<SoAGraph>((D + 63) / 64), {}, {});
                    idx.insertBatch(use.data(), n, 2); idx.buildMultiTier();
                    SearchContext ctx;
                    for (int qi = 0; qi < 20; ++qi) {
                        std::vector<float> q(D); for (int j = 0; j < D; ++j) q[j] = pool[(size_t)(qi % pool_n) * D + j] + 0.05f * g(rng);
                        SearchParameters p; p.k = K; p.ef = 128; p.n_cluster_probe = 8;
                        auto r = idx.search(q, p, ctx);
                        if (variant) dm.expand(r, K);
                        std::vector<double> d(N); for (int i = 0; i < N; ++i) d[i] = dist(m, q.data(), &data[(size_t)i * D], D);
                        std::vector<double> sd = d; std::sort(sd.begin(), sd.end());
                        int hit = 0; for (auto& e : r) if (e.id < (uint32_t)N && d[e.id] <= sd[K - 1] + 4e-3) ++hit;
                        rec[variant] += (double)hit / K; short_[variant] += (K - (int)r.size()); ++cnt[variant];
                    }
                }
            }
            std::printf("%-8s pool=%4d  recall plain=%.3f dedup=%.3f | mean shortfall plain=%.2f dedup=%.2f\n", m == MetricType::Angular ? "Angular" : "L2", pool_n,
                        rec[0] / cnt[0], rec[1] / cnt[1], short_[0] / cnt[0], short_[1] / cnt[1]);
        }
    }
    return 0;
}
