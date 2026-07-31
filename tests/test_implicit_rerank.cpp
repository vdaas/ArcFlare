// tests/test_implicit_rerank.cpp
//
// B3 Phase 2 (2a) — SymphonyQG-style implicit rerank on the SQ4 batch beam.
// Static-index tests (no insert-after-buildMultiTier, which is blocked by a pre-existing
// SQ4/SQ2-codes-not-grown-on-insert bug unrelated to Phase 2):
//   (i)  toggle OFF (implicit_rerank=false) == the legacy explicit rerank path (baseline;
//        deterministic top-k across repeated calls).
//   (ii) recall(implicit) >= recall(explicit) − tolerance at the SAME ef (dk driven by exact
//        distances changes pruning ⇒ empirical, not a strict identity — hard-fail at −0.001).
//   (iii) implicit top-k distances are the true exact L2 of the returned ids (result pool is
//        exact-distanced, not approximate SQ4).
// Requires AF_SQ4=ON (SQ4 beam is the target of implicit rerank).
#include "arcflare/Index.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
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

static std::vector<uint32_t> bruteKNN(const std::vector<float>& q,
                                      const std::vector<std::vector<float>>& ds, int k) {
    const int D = (int)q.size();
    std::vector<std::pair<float,uint32_t>> d;
    d.reserve(ds.size());
    for (size_t i = 0; i < ds.size(); ++i) {
        float s = 0.f; for (int j = 0; j < D; ++j) { float t = q[j]-ds[i][j]; s += t*t; }
        d.push_back({s,(uint32_t)i});
    }
    std::partial_sort(d.begin(), d.begin()+k, d.end());
    std::vector<uint32_t> ids; for (int i = 0; i < k; ++i) ids.push_back(d[i].second);
    return ids;
}

static ArcFlareIndex buildMT(const std::vector<std::vector<float>>& vecs, int D) {
    ArcFlareIndex::Property prop;
    prop.dimension = D; prop.n_entry_points = 8; prop.max_edges = 32;
    prop.k_clusters = 32; prop.metric = MetricType::L2;
    SignQuantizer bq; bq.init(D); bq.setRandomRotation(42);
    std::vector<const float*> ptrs; for (const auto& v : vecs) ptrs.push_back(v.data());
    bq.calibrateTau(ptrs, (int)std::min<size_t>(vecs.size(), 2000), prop.metric);
    auto graph = std::make_unique<SoAGraph>(D / 64);
    ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
    std::vector<float> flat; flat.reserve(vecs.size()*(size_t)D);
    for (const auto& v : vecs) flat.insert(flat.end(), v.begin(), v.end());
    idx.insertBatch(flat.data(), (int)vecs.size(), 4);
    idx.buildMultiTier();
    return idx;
}

// variant: 0=explicit, 1=implicit (implicit-pure; the exact-term sub-toggle was reverted
// after the 3-way A/B showed it never beat pure — see the Phase 2 results doc).
static SearchParameters mkParams(int k, int ef, int variant) {
    SearchParameters p;
    p.k = k; p.ef = ef; p.n_cluster_probe = 8;
    p.beam_mode = BeamMode::SQ4;      // target beam for implicit rerank
    p.implicit_rerank = (variant >= 1);
    return p;
}

static std::vector<uint32_t> ids_of(const std::vector<SearchResult>& r) {
    std::vector<uint32_t> v; for (auto& x : r) v.push_back(x.id); std::sort(v.begin(), v.end()); return v;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
#ifndef AF_SQ4
    // This test targets the SQ4 batch beam (BeamMode::SQ4). In the default build (AF_SQ4 OFF)
    // the SQ4 codes/beam do not exist and BeamMode::SQ4 silently degrades, so the SQ4-specific
    // recall/self-retrieval assertions are not meaningful. Skip cleanly — run under -DAF_SQ4=ON.
    std::printf("SKIP test_implicit_rerank: built without AF_SQ4 (SQ4 beam unavailable)\n");
    return 0;
#endif
    const int D = 128, N = 4000, Nq = 100, k = 10, ef = 120;
    auto ds = gaussianVecs(N, D, 42);
    auto qs = gaussianVecs(Nq, D, 99);
    auto idx = buildMT(ds, D);

    // ---- (i) toggle OFF (explicit) determinism / baseline -------------------------
    {
        SearchContext c1, c2;
        int diff = 0;
        for (int i = 0; i < 10; ++i) {
            auto a = idx.search(qs[i], mkParams(k, ef, 0), c1);
            auto b = idx.search(qs[i], mkParams(k, ef, 0), c2);
            if (ids_of(a) != ids_of(b)) ++diff;
        }
        std::printf("[i explicit] deterministic mismatches=%d/10\n", diff);
        CHECK(diff == 0, "explicit (implicit off) top-k deterministic");
    }

    // ---- 3-way recall + exactness: explicit / implicit-pure / implicit-exact-term ---
    long hit[2] = {0,0}, tot = 0;
    double derr[2] = {0,0};
    {
        SearchContext c0, c1;
        SearchContext* cs[2] = {&c0, &c1};
        for (const auto& q : qs) {
            auto gt = bruteKNN(q, ds, k);
            std::sort(gt.begin(), gt.end());
            for (int v = 0; v < 2; ++v) {
                auto r = idx.search(q, mkParams(k, ef, v), *cs[v]);
                for (auto& x : r) if (std::binary_search(gt.begin(), gt.end(), x.id)) ++hit[v];
                // returned distances must be true exact L2 (implicit pool is exact-distanced).
                for (auto& x : r) {
                    if (x.id >= (uint32_t)N) continue;
                    float s = 0.f; for (int j = 0; j < D; ++j) { float t = q[j]-ds[x.id][j]; s += t*t; }
                    derr[v] = std::max(derr[v], (double)std::fabs(std::sqrt(s) - x.distance));
                }
            }
            tot += k;
        }
    }
    const float r_exp = (float)hit[0]/tot, r_impl = (float)hit[1]/tot;
    std::printf("[ii recall] explicit=%.4f  implicit=%.4f (Δ=%.4f)\n", r_exp, r_impl, r_impl - r_exp);
    std::printf("[iii exactness] max|dist−trueL2|: explicit=%.3e implicit=%.3e\n", derr[0], derr[1]);
    // implicit-pure keeps the explicit visited set ⇒ recall identical (isolates gather removal).
    CHECK(r_impl == r_exp, "implicit recall == explicit (same visited set)");
    CHECK(derr[1] < 0.2, "implicit returned distances are true exact L2 (fp16 rounding only)");

    // ---- (iv) dynamic update under SQ4 beam + implicit rerank ---------------------
    // Phase 2a dynamic-update guard AND the functional check task #6 review flagged:
    // an inserted node must be RETRIEVABLE by an SQ4-beam search (proves its sq4 code was
    // both grown AND encoded correctly on insert — not just ASan-clean). Runs implicit
    // rerank (variant 1) so the dynamic path is exercised under the Phase 2 feature.
    {
        auto extra = gaussianVecs(80, D, 555);
        std::vector<uint32_t> new_ids;
        for (const auto& v : extra) new_ids.push_back(idx.insert(v));
        SearchContext ctx; int self = 0;
        for (size_t i = 0; i < extra.size(); ++i) {
            auto r = idx.search(extra[i], mkParams(k, ef, 1), ctx);   // implicit-pure, SQ4 beam
            for (auto& x : r) if (x.id == new_ids[i]) { ++self; break; }
        }
        std::printf("[iv dynamic] inserted 80, SQ4-beam+implicit self-retrieved %d/80\n", self);
        CHECK(self >= 72, "inserted nodes retrievable by SQ4 beam (sq4 code correctly encoded)");
        // remove half, recall on the original set must stay healthy (no OOB on tombstoned sq4).
        for (size_t i = 0; i < new_ids.size(); i += 2) idx.remove(new_ids[i]);
        long h = 0; SearchContext c2;
        for (const auto& q : qs) {
            auto gt = bruteKNN(q, ds, k); std::sort(gt.begin(), gt.end());
            auto r = idx.search(q, mkParams(k, ef, 1), c2);
            for (auto& x : r) if (std::binary_search(gt.begin(), gt.end(), x.id)) ++h;
        }
        float r_after = (float)h / (Nq * k);
        std::printf("[iv dynamic] recall after insert+remove (implicit)=%.4f\n", r_after);
        CHECK(r_after >= r_exp - 0.05f, "recall holds after dynamic update (implicit, within 0.05)");
    }

    if (g_fail == 0) { std::printf("ALL IMPLICIT_RERANK TESTS PASSED\n"); return 0; }
    std::printf("IMPLICIT_RERANK TESTS FAILED: %d\n", g_fail);
    return 1;
}
