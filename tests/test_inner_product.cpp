// tests/test_inner_product.cpp
//
// Wave 2 (W2-metrics): true MetricType::InnerProduct (MIPS, minimizing -dot(q, x)).
// Uses non-unit-norm vectors where top-k by -dot(q, x) disagrees with both Cosine and L2,
// verifying non-MT search, MT FP16/SQ4U/RoutingPQ/ScanTier, and persistence round-trip.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <unistd.h>
#include <vector>
#include "arcflare/ArcFlare.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
#define private public
#include "arcflare/Index.hpp"
#undef private
#include "test_common.hpp"

using namespace ArcFlare;
using namespace qcbtest;

static int g_fail = 0;
#define CHECK(c, ...)                                                                                                  \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c);                                                    \
            std::printf(__VA_ARGS__);                                                                                  \
            std::printf("\n");                                                                                         \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

static std::vector<uint32_t> bruteMIPS(const std::vector<float>& q, const std::vector<std::vector<float>>& ds, int k) {
    const int D = (int)q.size();
    std::vector<std::pair<float, uint32_t>> d;
    d.reserve(ds.size());
    for (size_t i = 0; i < ds.size(); ++i) {
        double ip = 0.0;
        for (int j = 0; j < D; ++j) ip += (double)q[j] * ds[i][j];
        d.push_back({-(float)ip, (uint32_t)i});
    }
    std::partial_sort(d.begin(), d.begin() + k, d.end());
    std::vector<uint32_t> out;
    for (int i = 0; i < k; ++i) out.push_back(d[i].second);
    return out;
}

static std::vector<uint32_t> bruteCosine(const std::vector<float>& q, const std::vector<std::vector<float>>& ds,
                                         int k) {
    const int D = (int)q.size();
    double qn2 = 0.0;
    for (float x : q) qn2 += (double)x * x;
    double qn = std::sqrt(qn2);
    std::vector<std::pair<float, uint32_t>> d;
    d.reserve(ds.size());
    for (size_t i = 0; i < ds.size(); ++i) {
        double ip = 0.0, xn2 = 0.0;
        for (int j = 0; j < D; ++j) {
            ip += (double)q[j] * ds[i][j];
            xn2 += (double)ds[i][j] * ds[i][j];
        }
        double cosv = ip / (qn * std::sqrt(xn2) + 1e-12);
        d.push_back({1.f - (float)cosv, (uint32_t)i});
    }
    std::partial_sort(d.begin(), d.begin() + k, d.end());
    std::vector<uint32_t> out;
    for (int i = 0; i < k; ++i) out.push_back(d[i].second);
    return out;
}

static double recallAtK(const std::vector<std::vector<uint32_t>>& got, const std::vector<std::vector<uint32_t>>& gt) {
    size_t hit = 0, tot = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        for (uint32_t id : got[i]) {
            if (std::find(gt[i].begin(), gt[i].end(), id) != gt[i].end()) ++hit;
            ++tot;
        }
    }
    return tot ? (double)hit / (double)tot : 0.0;
}

static float exactNegDotFp16(const std::vector<float>& q, const std::vector<float>& x) {
    std::vector<uint16_t> hx(x.size());
    for (size_t i = 0; i < x.size(); ++i) hx[i] = float_to_fp16(x[i]);
    return -ip_f32_fp16(q.data(), hx.data(), (int)q.size());
}

static void runSearchCheck(const ArcFlareIndex& idx, const std::vector<std::vector<float>>& ds,
                           const std::vector<std::vector<float>>& qs, const std::vector<std::vector<uint32_t>>& gt_mips,
                           SearchParameters p, const char* label, double min_rec) {
    std::vector<std::vector<uint32_t>> got;
    SearchContext ctx;
    for (size_t qi = 0; qi < qs.size(); ++qi) {
        auto res = idx.search(qs[qi], p, ctx);
        CHECK((int)res.size() == p.k, "%s: returned %zu != %d", label, res.size(), p.k);
        std::vector<uint32_t> ids;
        for (size_t r = 0; r < res.size(); ++r) {
            ids.push_back(res[r].id);
            float want = exactNegDotFp16(qs[qi], ds[res[r].id]);
            CHECK(std::abs(res[r].distance - want) <= 1e-3f * (1.f + std::abs(want)),
                  "%s q=%zu r=%zu id=%u dist=%g want=%g", label, qi, r, res[r].id, res[r].distance, want);
            if (r > 0) CHECK(res[r - 1].distance <= res[r].distance + 1e-6f, "%s: unsorted", label);
        }
        got.push_back(std::move(ids));
    }
    const double rec = recallAtK(got, gt_mips);
    std::printf("  [%s] recall_mips=%.4f\n", label, rec);
    CHECK(rec >= min_rec, "%s: recall %.4f < %.4f", label, rec, min_rec);
}

int main() {
    constexpr int D = 64, N = 400;
    std::mt19937 rng(77);
    std::normal_distribution<float> g(0.f, 0.25f);
    auto centers = gaussianVecs(16, D, 11);
    for (auto& c : centers) {
        double n2 = 0.0;
        for (float x : c) n2 += (double)x * x;
        float inv = 1.f / (float)std::sqrt(n2);
        for (float& x : c) x *= inv;
    }

    // Build vectors with large radial norm variation: cluster-even has norm ~ 0.2,
    // cluster-odd has norm ~ 6.0 so MIPS (-dot) picks very different winners than Cosine or L2.
    std::vector<std::vector<float>> ds(N, std::vector<float>(D));
    for (int i = 0; i < N; ++i) {
        int c = i % 16;
        float rad = (c & 1) ? 6.0f : 0.2f;
        for (int j = 0; j < D; ++j) ds[i][j] = centers[c][j] * rad + g(rng) * (rad * 0.2f);
    }
    // Queries match even centers closely (cos ~ 0.99 to small-norm clusters, cos ~ 0.3 to big-norm),
    // ensuring L2/Cosine prefer small-norm clusters while MIPS prefers large-norm vectors.
    std::vector<std::vector<float>> qs;
    for (int qi = 0; qi < 25; ++qi) {
        std::vector<float> q(D);
        int c_even = (qi % 8) * 2;
        int c_odd = c_even + 1;
        for (int j = 0; j < D; ++j) q[j] = centers[c_even][j] * 0.9f + centers[c_odd][j] * 0.45f + g(rng) * 0.1f;
        qs.push_back(std::move(q));
    }

    std::vector<std::vector<uint32_t>> gt_mips(qs.size()), gt_cos(qs.size()), gt_l2(qs.size());
    for (size_t i = 0; i < qs.size(); ++i) {
        gt_mips[i] = bruteMIPS(qs[i], ds, 10);
        gt_cos[i] = bruteCosine(qs[i], ds, 10);
        gt_l2[i] = bruteKNN(qs[i], ds, 10);
    }
    const double overlap_cos = recallAtK(gt_mips, gt_cos);
    const double overlap_l2 = recallAtK(gt_mips, gt_l2);
    std::printf("GT overlap: mips-vs-cos=%.3f mips-vs-l2=%.3f\n", overlap_cos, overlap_l2);
    CHECK(overlap_cos < 0.7 && overlap_l2 < 0.7, "synthetic dataset failed to separate MIPS from Cosine/L2");

    // 1. Non-multi-tier InnerProduct (BQ sign routing narrows within aligned direction,
    // then MIPS exact -dot prefers large-norm rad=5 over L2-nearest rad=1 in same cluster)
    {
        std::vector<std::vector<float>> nmt_ds(N, std::vector<float>(D));
        for (int i = 0; i < N; ++i) {
            int c = i % 16;
            float rad = (i & 1) ? 5.0f : 1.0f;
            for (int j = 0; j < D; ++j) nmt_ds[i][j] = centers[c][j] * rad + g(rng) * 0.05f;
        }
        std::vector<std::vector<float>> nmt_qs;
        for (int qi = 0; qi < 16; ++qi) {
            std::vector<float> q(D);
            for (int j = 0; j < D; ++j) q[j] = centers[qi][j] * 1.0f + g(rng) * 0.02f;
            nmt_qs.push_back(std::move(q));
        }
        std::vector<std::vector<uint32_t>> nmt_gt_mips(16), nmt_gt_l2(16);
        for (size_t i = 0; i < 16; ++i) {
            nmt_gt_mips[i] = bruteMIPS(nmt_qs[i], nmt_ds, 10);
            nmt_gt_l2[i] = bruteKNN(nmt_qs[i], nmt_ds, 10);
        }
        CHECK(recallAtK(nmt_gt_mips, nmt_gt_l2) < 0.3, "non-MT test must separate MIPS from L2");

        ArcFlareIndex::Property prop;
        prop.dimension = D;
        prop.n_entry_points = 8;
        prop.max_edges = 32;
        prop.k_clusters = 16;
        prop.metric = MetricType::InnerProduct;
        prop.k_prime_factor = 4.0f;
        SignQuantizer bq;
        bq.init(D);
        bq.setRandomRotation(42);
        std::vector<const float*> ptrs;
        for (const auto& v : nmt_ds) ptrs.push_back(v.data());
        bq.calibrateTau(ptrs, N, prop.metric);
        auto graph = std::make_unique<SoAGraph>(D / 64);
        ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});
        std::vector<float> flat;
        for (const auto& v : nmt_ds) flat.insert(flat.end(), v.begin(), v.end());
        idx.insertBatch(flat.data(), N, 1);

        std::vector<std::vector<uint32_t>> got;
        for (size_t qi = 0; qi < nmt_qs.size(); ++qi) {
            auto res = idx.search(nmt_qs[qi], 10);
            CHECK(res.size() == 10, "non-MT search count");
            std::vector<uint32_t> ids;
            for (size_t r = 0; r < res.size(); ++r) {
                ids.push_back(res[r].id);
                float want = exactNegDotFp16(nmt_qs[qi], nmt_ds[res[r].id]);
                CHECK(std::abs(res[r].distance - want) <= 1e-3f * (1.f + std::abs(want)),
                      "non-MT dist mismatch: got=%g want=%g", res[r].distance, want);
            }
            got.push_back(std::move(ids));
        }
        const double rec = recallAtK(got, nmt_gt_mips);
        std::printf("  [non-MT InnerProduct] recall_mips=%.4f (vs L2=%.4f)\n", rec, recallAtK(got, nmt_gt_l2));
        CHECK(rec >= 0.85, "non-MT InnerProduct recall %.4f too low", rec);
    }

    // 2. Multi-tier InnerProduct (FP16, SQ4U, ScanTier, persistence)
    ArcFlareIndex idx = buildMT(ds, D, 0, MetricType::InnerProduct);
    CHECK(idx.isInnerProduct() && !idx.isAngular(), "expected isInnerProduct=1 isAngular=0");

    SearchParameters p;
    p.k = 10;
    p.ef = 128;
    p.n_probe = 8;
    p.beam_mode = BeamMode::FP16;
    runSearchCheck(idx, ds, qs, gt_mips, p, "MT-FP16", 0.95);

    idx.buildSQ4U();
    if (idx.hasSQ4U()) {
        SearchParameters psq4u = p;
        psq4u.beam_mode = BeamMode::SQ4U;
        runSearchCheck(idx, ds, qs, gt_mips, psq4u, "MT-SQ4U", 0.90);
    }
    if (idx.hasRoutingPQ()) {
        SearchParameters pst;
        pst.k = 10;
        pst.n_probe = 16;
        pst.scan_reorder = 200;
        runSearchCheck(idx, ds, qs, gt_mips, pst, "MT-ScanTier", 0.85);
    }

    char tmpl[] = "/tmp/af_ip_XXXXXX";
    char* d = mkdtemp(tmpl);
    CHECK(d != nullptr, "mkdtemp failed");
    if (d) {
        std::string dir(d);
        idx.save(dir + "/aqindex");
        idx.saveMultiTier(dir);
        ArcFlareIndex loaded = ArcFlareIndex::load(dir + "/aqindex");
        loaded.loadMultiTier(dir);
        CHECK(loaded.isInnerProduct() && !loaded.isAngular(), "loaded flags wrong");
        runSearchCheck(loaded, ds, qs, gt_mips, p, "MT-FP16-loaded", 0.95);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    // Unified Index InnerProduct with D > 256: auto pca_dim resolves to 0 (full-dim) and chunked spherical transform
    // builds and inserts cleanly with high recall.
    {
        constexpr int D_HI = 320;
        constexpr int N_HI = 600;
        constexpr int N_ADD = 100;
        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> base(static_cast<size_t>(N_HI) * D_HI);
        std::vector<float> extra(static_cast<size_t>(N_ADD) * D_HI);
        for (auto& v : base) v = nd(rng);
        for (auto& v : extra) v = nd(rng);

        ArcFlare::Config cfg;
        cfg.dimension = D_HI;
        cfg.metric = ArcFlare::Metric::InnerProduct;
        cfg.m = 16;
        cfg.ef_construction = 80;
        cfg.advanced.pca_dim = -1;
        cfg.advanced.batch_size = 128; // force multiple spherical transform chunks
        cfg.advanced.n_threads = 2;

        ArcFlare::Index idx(cfg);
        idx.build(base.data(), N_HI);
        CHECK(idx.resolvedPcaDim() == 0, "expected full-dim (pca_dim=0) for IP D=%d, got %d", D_HI,
              idx.resolvedPcaDim());
        idx.insertBatch(extra.data(), N_ADD, 2);
        CHECK(idx.size() == N_HI + N_ADD, "unexpected size after IP insertBatch: %zu", idx.size());

        std::vector<std::vector<float>> all_vecs(N_HI + N_ADD, std::vector<float>(D_HI));
        for (int i = 0; i < N_HI; ++i)
            std::copy_n(base.data() + static_cast<size_t>(i) * D_HI, D_HI, all_vecs[static_cast<size_t>(i)].data());
        for (int i = 0; i < N_ADD; ++i)
            std::copy_n(extra.data() + static_cast<size_t>(i) * D_HI, D_HI,
                        all_vecs[static_cast<size_t>(N_HI + i)].data());

        ArcFlare::SearchConfig sc;
        sc.k = 10;
        sc.ef = 128;
        int hits = 0;
        for (int q = 0; q < 20; ++q) {
            const auto& qv = all_vecs[static_cast<size_t>(q)];
            auto gt = bruteMIPS(qv, all_vecs, 10);
            auto res = idx.search(qv.data(), sc);
            for (const auto& r : res) {
                for (uint32_t g : gt) {
                    if (r.id == g) {
                        ++hits;
                        break;
                    }
                }
            }
        }
        const double recall = static_cast<double>(hits) / 200.0;
        CHECK(recall >= 0.85, "Unified IP D=320 recall too low: %.3f", recall);
    }

    if (g_fail) {
        std::printf("test_inner_product: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("test_inner_product: OK\n");
    return 0;
}
