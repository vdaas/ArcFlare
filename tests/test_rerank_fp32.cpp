// Focused unit tests for RerankEarlyStop tail truncation fix and opt-in FP32 rerank
// across Metric::L2, Metric::Cosine, and Metric::InnerProduct.

#include "arcflare/BeamSearcher.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/QueryNorm.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/SoAGraph.hpp"

#define private public
#include "arcflare/Index.hpp"
#undef private

#include "arcflare/ArcFlare.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

static void test_rerank_early_stop_tail() {
    constexpr int D = 16;
    constexpr size_t N = 256;
    constexpr int K = 10;

    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.metric = ArcFlare::MetricType::L2;
    prop.alpha = 1.2f;
    prop.max_edges = 0;

    ArcFlare::SignQuantizer bq;
    bq.init(D);
    auto graph = std::make_unique<ArcFlare::SoAGraph>((D + 63) / 64);

    std::vector<float> db(N * D, 10.0f);
    std::vector<float> query(D, 0.0f);
    // True top-1 sits at rank 120; ranks 0..119 are tied at equal distance so early-stop
    // patience (16) would trigger well before rank 120 if enabled for valid_n = 256.
    for (int d = 0; d < D; ++d) {
        db[120 * D + d] = 0.0f;
    }

    std::vector<uint16_t> raw_flat(N * D);
    for (size_t i = 0; i < N; ++i) {
        ArcFlare::encode_fp16_row(db.data() + i * D, D, false, raw_flat.data() + i * D);
    }

    ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, std::move(raw_flat));
    idx.is_angular_ = false;
    idx.is_inner_product_ = false;

    std::vector<uint32_t> ids(N);
    std::iota(ids.begin(), ids.end(), 0u);

    // valid_n = 256 (> 96): RerankEarlyStop must be disabled, finding rank 120.
    std::vector<ArcFlare::ArcFlareIndex::DirectCand> cands256(N);
    const size_t scored256 = idx.rerankDirectPoolFp16(ids.data(), N, query.data(), D, D, cands256.data(), K);
    assert(scored256 == N);
    std::partial_sort(cands256.begin(), cands256.begin() + K, cands256.begin() + scored256,
                      [](const auto& a, const auto& b) { return a.dist < b.dist; });
    assert(cands256[0].id == 120u);
    assert(std::fabs(cands256[0].dist) < 1e-6f);

    // valid_n = 96 (<= 96): RerankEarlyStop remains enabled for mid-recall speed.
    std::vector<ArcFlare::ArcFlareIndex::DirectCand> cands96(96);
    const size_t scored96 = idx.rerankDirectPoolFp16(ids.data(), 96, query.data(), D, D, cands96.data(), K);
    assert(scored96 < 96);

    std::cout << "test_rerank_early_stop_tail: PASSED (scored256=" << scored256 << ", scored96=" << scored96 << ")\n";
}

static void test_set_raw_f32_validation() {
    ArcFlare::ArcFlareIndex::Property prop;
    prop.dimension = 8;
    prop.metric = ArcFlare::MetricType::L2;
    ArcFlare::SignQuantizer bq;
    bq.init(8);
    auto graph = std::make_unique<ArcFlare::SoAGraph>(1);
    ArcFlare::ArcFlareIndex idx(prop, std::move(bq), std::move(graph), {}, {});

    assert(!idx.hasRawF32());
    std::vector<float> dummy(16, 1.0f);

    bool threw = false;
    try {
        idx.setRawF32(dummy.data(), 2, 8, ArcFlare::ArcFlareIndex::RawF32Metric::None);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    idx.setRawF32(dummy.data(), 2, 8, ArcFlare::ArcFlareIndex::RawF32Metric::Cosine);
    assert(idx.hasRawF32());
    assert(idx.raw_f32_metric_ == ArcFlare::ArcFlareIndex::RawF32Metric::Cosine);
    // Verify Cosine rows were unit-normalized.
    double nsq = 0.0;
    for (int d = 0; d < 8; ++d) nsq += static_cast<double>(idx.raw_f32_[d]) * idx.raw_f32_[d];
    assert(std::fabs(nsq - 1.0) < 1e-5);

    // Clearing with n = 0 resets store and metric.
    idx.setRawF32(nullptr, 0, 8, ArcFlare::ArcFlareIndex::RawF32Metric::None);
    assert(!idx.hasRawF32());
    assert(idx.raw_f32_dim_ == 0);
    assert(idx.raw_f32_metric_ == ArcFlare::ArcFlareIndex::RawF32Metric::None);

    std::cout << "test_set_raw_f32_validation: PASSED\n";
}

static std::vector<float> make_vectors(size_t n, int d, uint32_t seed, bool varying_norm, bool giant_distractor) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> scale_dist(0.25f, 4.0f);
    std::vector<float> v(n * d);
    for (size_t i = 0; i < n; ++i) {
        double nsq = 0.0;
        for (int j = 0; j < d; ++j) {
            const float x = nd(rng);
            v[i * d + j] = x;
            nsq += static_cast<double>(x) * x;
        }
        float scale = 1.0f;
        if (giant_distractor && i == 0) {
            scale = 50.0f;
        } else if (varying_norm) {
            scale = scale_dist(rng);
        }
        const float inv = scale / static_cast<float>(std::sqrt(nsq));
        for (int j = 0; j < d; ++j) v[i * d + j] *= inv;
    }
    return v;
}

static void check_metric_fp32_rerank(ArcFlare::Metric metric, const char* name, bool varying_norm,
                                     bool giant_distractor, bool use_ood) {
    constexpr size_t N = 1200;
    constexpr size_t NQ = 24;
    constexpr int D = 64;
    constexpr int K = 10;

    std::vector<float> data = make_vectors(N, D, 100u + static_cast<uint32_t>(metric), varying_norm, giant_distractor);
    std::vector<float> queries = make_vectors(NQ, D, 200u + static_cast<uint32_t>(metric), varying_norm, false);

    // For giant distractor IP test, orthogonalize queries against node 0 so small-norm vectors win.
    if (giant_distractor) {
        double norm0 = 0.0;
        for (int d = 0; d < D; ++d) norm0 += static_cast<double>(data[d]) * data[d];
        for (size_t q = 0; q < NQ; ++q) {
            double dot0 = 0.0;
            for (int d = 0; d < D; ++d) dot0 += static_cast<double>(queries[q * D + d]) * data[d];
            const float proj = static_cast<float>(dot0 / norm0);
            for (int d = 0; d < D; ++d) queries[q * D + d] -= proj * data[d];
        }
    }

    // Ground truth in double precision.
    std::vector<std::vector<uint32_t>> gt_ids(NQ, std::vector<uint32_t>(K));
    std::vector<std::vector<float>> gt_dists(NQ, std::vector<float>(K));
    for (size_t q = 0; q < NQ; ++q) {
        const float* qp = queries.data() + q * D;
        double qn2 = 0.0;
        for (int d = 0; d < D; ++d) qn2 += static_cast<double>(qp[d]) * qp[d];
        const double qn = std::sqrt(qn2);

        std::vector<std::pair<double, uint32_t>> scores(N);
        for (size_t i = 0; i < N; ++i) {
            const float* xp = data.data() + i * D;
            double s = 0.0;
            if (metric == ArcFlare::Metric::L2) {
                double d2 = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double diff = static_cast<double>(qp[d]) - xp[d];
                    d2 += diff * diff;
                }
                s = std::sqrt(std::max(0.0, d2));
            } else if (metric == ArcFlare::Metric::Cosine) {
                double dot = 0.0, xn2 = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += static_cast<double>(qp[d]) * xp[d];
                    xn2 += static_cast<double>(xp[d]) * xp[d];
                }
                const double cos_sim = dot / (qn * std::sqrt(xn2));
                s = std::max(0.0, 1.0 - cos_sim);
            } else {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += static_cast<double>(qp[d]) * xp[d];
                s = -dot;
            }
            scores[i] = {s, static_cast<uint32_t>(i)};
        }
        std::partial_sort(scores.begin(), scores.begin() + K, scores.end());
        for (int r = 0; r < K; ++r) {
            gt_ids[q][r] = scores[r].second;
            gt_dists[q][r] = static_cast<float>(scores[r].first);
        }
    }

    // Confirm fp32_rerank = false allocates nothing.
    {
        ArcFlare::Config cfg_off;
        cfg_off.dimension = D;
        cfg_off.metric = metric;
        cfg_off.m = 24;
        cfg_off.ef_construction = 128;
        cfg_off.quantization = ArcFlare::Quantization::SQ4U;
        cfg_off.advanced.fp32_rerank = false;
        cfg_off.advanced.n_threads = 1;
        ArcFlare::Index idx_off(cfg_off);
        idx_off.build(data.data(), N);
        assert(!idx_off.rawDense()->hasRawF32());
        assert(idx_off.rawDense()->raw_f32_.empty());
    }

    ArcFlare::Config cfg;
    cfg.dimension = D;
    cfg.metric = metric;
    cfg.m = 32;
    cfg.ef_construction = 200;
    cfg.quantization = ArcFlare::Quantization::SQ4U;
    cfg.advanced.reorder = true;
    cfg.advanced.reorder_mode = ArcFlare::ReorderMode::Gorder;
    cfg.advanced.fp32_rerank = true;
    cfg.advanced.n_threads = 1; // deterministic graph build; batch search still exercises n_threads = 2

    ArcFlare::Index idx(cfg);
    if (use_ood) {
        idx.buildOod(data.data(), N, nullptr, 0, nullptr, 0);
    } else {
        idx.build(data.data(), N);
    }
    assert(idx.rawDense()->hasRawF32());

    auto verify_mode = [&](const char* mode_label, bool batch, int ef_val, int rr_n, bool require_exact) {
        ArcFlare::SearchConfig sc;
        sc.k = K;
        sc.ef = ef_val;
        sc.advanced.rerank_n = rr_n;
        sc.n_threads = batch ? 2 : 1;

        std::vector<uint32_t> ids(NQ * K);
        std::vector<float> dists(NQ * K);
        if (batch) {
            idx.searchBatch(queries.data(), NQ, sc, ids.data(), dists.data());
        } else {
            for (size_t q = 0; q < NQ; ++q) {
                auto res = idx.search(queries.data() + q * D, sc);
                assert(res.size() == K);
                for (int r = 0; r < K; ++r) {
                    ids[q * K + r] = res[r].id;
                    dists[q * K + r] = res[r].distance;
                }
            }
        }

        size_t hits = 0;
        for (size_t q = 0; q < NQ; ++q) {
            for (int r = 1; r < K; ++r) {
                assert(dists[q * K + r - 1] <= dists[q * K + r] + 1e-5f);
            }
            for (int r = 0; r < K; ++r) {
                const uint32_t got_id = ids[q * K + r];
                if (std::find(gt_ids[q].begin(), gt_ids[q].end(), got_id) != gt_ids[q].end()) {
                    ++hits;
                }
                if (require_exact && (metric == ArcFlare::Metric::L2 || metric == ArcFlare::Metric::Cosine)) {
                    assert(std::fabs(dists[q * K + r] - gt_dists[q][r]) < 1e-4f);
                }
            }
        }
        const double recall = static_cast<double>(hits) / static_cast<double>(NQ * K);
        std::cout << "  [" << name << (use_ood ? "/ood" : "") << " " << mode_label << " ef=" << ef_val << " rr=" << rr_n
                  << "] recall=" << recall << "\n";
        const double min_rec = (giant_distractor && ef_val < static_cast<int>(N)) ? 0.65 : 0.90;
        if (require_exact) {
            assert(recall == 1.0);
        } else {
            assert(recall >= min_rec);
        }
    };

    const bool exact_full = !giant_distractor;
    // Use ef_full = 2 * N so NO_IMPROVE_LIMIT (= ef * 2 / 3) exceeds N and full-graph checks visit all nodes.
    const int ef_full = static_cast<int>(N) * 2;
    // direct_pool (rr <= 1024), heap_cands (rr = 1200, ef = 2400), and !direct_pool (rr = 1200, ef = 600).
    verify_mode("1T-direct", false, ef_full, 1024, exact_full);
    verify_mode("Batch-direct", true, ef_full, 1024, exact_full);
    verify_mode("1T-heap", false, ef_full, static_cast<int>(N), exact_full);
    verify_mode("Batch-heap", true, ef_full, static_cast<int>(N), exact_full);
    verify_mode("1T-indirect", false, 600, static_cast<int>(N), false);
    verify_mode("Batch-indirect", true, 600, static_cast<int>(N), false);
}

} // namespace

int main() {
    test_rerank_early_stop_tail();
    test_set_raw_f32_validation();
    check_metric_fp32_rerank(ArcFlare::Metric::L2, "L2", true, false, false);
    check_metric_fp32_rerank(ArcFlare::Metric::Cosine, "Cosine", true, false, false);
    check_metric_fp32_rerank(ArcFlare::Metric::InnerProduct, "InnerProduct-var", true, false, false);
    check_metric_fp32_rerank(ArcFlare::Metric::InnerProduct, "InnerProduct-wide", true, true, false);
    check_metric_fp32_rerank(ArcFlare::Metric::L2, "L2", true, false, true);
    check_metric_fp32_rerank(ArcFlare::Metric::Cosine, "Cosine", true, false, true);
    check_metric_fp32_rerank(ArcFlare::Metric::InnerProduct, "InnerProduct-var", true, false, true);
    check_metric_fp32_rerank(ArcFlare::Metric::InnerProduct, "InnerProduct-wide", true, true, true);
    std::cout << "test_rerank_fp32: ALL PASSED\n";
    return 0;
}
