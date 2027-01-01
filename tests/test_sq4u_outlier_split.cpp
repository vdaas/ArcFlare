// tests/test_sq4u_outlier_split.cpp
// Unit tests for outlier-split INT8 SQ4U projection (single + batch),
// lazy column-major transpose lifecycle, angular normalization parity,
// and high-stride / ef<k / coloc_ok smoke coverage.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/BeamSearcher.hpp"
#include "arcflare/HnswUpper.hpp"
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

static std::vector<float> fp32_ref(const ArcFlareIndex& idx, const float* q, bool normalize) {
    const int R = idx.sq4u_dim_;
    const int C = idx.prop_.dimension;
    float inv = 1.0f;
    if (normalize) {
        double nsq = 0.0;
        for (int c = 0; c < C; ++c) nsq += static_cast<double>(q[c]) * q[c];
        if (nsq > 1e-12) inv = static_cast<float>(1.0 / std::sqrt(nsq));
    }
    std::vector<float> ref(static_cast<size_t>(R), 0.0f);
    for (int r = 0; r < R; ++r) {
        double acc = 0.0;
        const float* mr = idx.sq4u_proj_mat_.data() + static_cast<size_t>(r) * C;
        for (int c = 0; c < C; ++c) {
            acc += static_cast<double>(mr[c]) * static_cast<double>(q[c] * inv);
        }
        ref[static_cast<size_t>(r)] = static_cast<float>(acc);
    }
    return ref;
}

static double rel_l2(const float* got, const std::vector<float>& ref) {
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        err2 += d * d;
        ref2 += static_cast<double>(ref[i]) * ref[i];
    }
    return (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
}

static HnswUpper makeHierarchy(const std::vector<std::vector<float>>& ds, uint32_t step1, uint32_t step2,
                               uint32_t entry) {
    const size_t N = ds.size();
    HnswUpper u;
    u.maxlevel = 2;
    u.entry = entry;
    u.off.assign(N, UINT32_MAX);
    auto lvl = [&](uint32_t id) { return id % step2 == 0 ? 2 : (id % step1 == 0 ? 1 : 0); };
    auto nearest = [&](uint32_t id, int level, int m) {
        std::vector<std::pair<float, uint32_t>> c;
        for (uint32_t j = 0; j < N; ++j) {
            if (j == id || lvl(j) < level) continue;
            float s = 0;
            for (size_t d = 0; d < ds[id].size(); ++d) {
                float t = ds[id][d] - ds[j][d];
                s += t * t;
            }
            c.push_back({s, j});
        }
        std::sort(c.begin(), c.end());
        std::vector<uint32_t> r;
        for (int i = 0; i < m && i < (int)c.size(); ++i) r.push_back(c[i].second);
        return r;
    };
    for (uint32_t id = 0; id < N; ++id) {
        const int L = lvl(id);
        if (!L) continue;
        u.off[id] = (uint32_t)u.pool.size();
        u.pool.push_back((uint32_t)L);
        for (int l = 1; l <= L; ++l) {
            auto nb = nearest(id, l, 6);
            u.pool.push_back((uint32_t)nb.size());
            for (uint32_t x : nb) u.pool.push_back(x);
        }
    }
    return u;
}

static ArcFlareIndex make_synthetic_proj_index(int C, int R, bool angular, bool with_perm) {
    ArcFlareIndex::Property prop;
    prop.dimension = C;
    prop.metric = angular ? MetricType::Cosine : MetricType::L2;
    auto graph = std::make_unique<SoAGraph>((C + 63) / 64);
    ArcFlareIndex idx(prop, SignQuantizer{}, std::move(graph), {}, {});
    idx.is_angular_ = angular;
    idx.has_sq4u_proj_ = true;
    idx.sq4u_dim_ = R;
    idx.sq4u_proj_mat_.resize(static_cast<size_t>(R) * C);

    std::mt19937 rng(202604);
    std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(static_cast<float>(C)));
    for (auto& v : idx.sq4u_proj_mat_) v = nd(rng);

    if (with_perm) {
        idx.has_raw_u8_ = true;
        idx.raw_u8_dpad_ = (C + 63) & ~63;
        idx.raw_u8_perm_.resize(static_cast<size_t>(C));
        for (int c = 0; c < C; ++c) idx.raw_u8_perm_[static_cast<size_t>(c)] = static_cast<uint32_t>(c);
        std::shuffle(idx.raw_u8_perm_.begin(), idx.raw_u8_perm_.end(), rng);
    }
    idx.resetSq4uProjI8();
    return idx;
}

static std::vector<float> make_sparse_outlier_query(int C, int n_outliers, float bg_val, float out_scale,
                                                    uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ubg(-bg_val, bg_val);
    std::vector<float> q(static_cast<size_t>(C), 0.0f);
    if (bg_val > 0.0f) {
        for (int c = 0; c < C; ++c) q[static_cast<size_t>(c)] = ubg(rng);
    }
    std::vector<int> pos(static_cast<size_t>(C));
    for (int c = 0; c < C; ++c) pos[static_cast<size_t>(c)] = c;
    std::shuffle(pos.begin(), pos.end(), rng);
    std::uniform_real_distribution<float> uout(0.8f, 1.2f);
    for (int i = 0; i < n_outliers; ++i) {
        const float sign = (i & 1) ? -1.0f : 1.0f;
        q[static_cast<size_t>(pos[static_cast<size_t>(i)])] = sign * out_scale * uout(rng);
    }
    return q;
}

static void testOutlierSplitCore(bool with_perm) {
    constexpr int C = 2048;
    constexpr int R = 256;
    ArcFlareIndex idx = make_synthetic_proj_index(C, R, /*angular=*/false, with_perm);

    // Non-outlier query must NOT allocate sq4u_proj_col_f32_.
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        std::vector<float> q_norm(C);
        for (auto& v : q_norm) v = ud(rng);
        std::vector<float> out(R);
        idx.sq4uProjectQuery(q_norm.data(), out.data());
        CHECK(idx.sq4u_proj_col_f32_.empty(), "col_f32 must stay empty on non-outlier query (perm=%d)", with_perm);
        const auto ref = fp32_ref(idx, q_norm.data(), false);
        CHECK(rel_l2(out.data(), ref) < 0.02, "normal query rel_l2 too high (perm=%d): %.5f", with_perm,
              rel_l2(out.data(), ref));
    }

    // Helper: make query with guaranteed outlier count > thr = 12 * l1 / C.
    // For bg=0.05 (mean |bg|=0.025, sum ~51), and out_scale=100:
    // n=1: l1~151, thr~0.88 -> 1 outlier
    // n=8: l1~851, thr~4.98 -> 8 outliers
    // n=24: l1~2451, thr~14.4 -> 24 outliers
    // n=32: l1~3251, thr~19.0 -> 32 outliers
    // n=40: l1~4051, thr~23.7 -> 40 outliers (exceeds 32 -> FP32 fallback)
    struct Case {
        const char* name;
        int n_out;
        float bg;
        double max_rel;
    };
    const Case cases[] = {
        {"1_out_bg", 1, 0.05f, 1e-2},     {"8_out_bg", 8, 0.05f, 1e-2},       {"24_out_bg", 24, 0.05f, 1e-2},
        {"32_out_bg", 32, 0.05f, 1e-2},   {"40_out_bg", 40, 0.05f, 1e-5},     {"1_out_zero_bg", 1, 0.0f, 1e-5},
        {"8_out_zero_bg", 8, 0.0f, 1e-5}, {"24_out_zero_bg", 24, 0.0f, 1e-5},
    };

    const int qdim = C + 5;
    std::vector<float> q_batch(sizeof(cases) / sizeof(cases[0]) * static_cast<size_t>(qdim), 999.0f);
    std::vector<std::vector<float>> refs;
    std::vector<std::vector<float>> singles;
    int bi = 0;
    for (const auto& tc : cases) {
        auto q = make_sparse_outlier_query(C, tc.n_out, tc.bg, 100.0f, 1000u + static_cast<uint32_t>(bi));
        std::memcpy(q_batch.data() + static_cast<size_t>(bi) * qdim, q.data(), C * sizeof(float));
        std::vector<float> got(R, -123.0f);
        idx.sq4uProjectQuery(q.data(), got.data());
        const auto ref = fp32_ref(idx, q.data(), false);
        const double err = rel_l2(got.data(), ref);
        CHECK(err < tc.max_rel, "single %s (perm=%d) rel_l2=%.6g >= %.6g", tc.name, with_perm, err, tc.max_rel);
        refs.push_back(ref);
        singles.push_back(got);
        ++bi;
    }
    CHECK(idx.sq4u_proj_col_f32_.size() == static_cast<size_t>(C) * R,
          "col_f32 should be lazily allocated after outlier queries (perm=%d)", with_perm);

    // Batch projection parity with FP32 reference and single projection.
    const int B = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
    std::vector<float> got_batch(static_cast<size_t>(B) * R, -456.0f);
    idx.sq4uProjectQueryBatch(q_batch.data(), B, qdim, got_batch.data());
    for (int i = 0; i < B; ++i) {
        const float* gb = got_batch.data() + static_cast<size_t>(i) * R;
        const double err_ref = rel_l2(gb, refs[static_cast<size_t>(i)]);
        const double err_sgl = rel_l2(gb, singles[static_cast<size_t>(i)]);
        CHECK(err_ref < cases[i].max_rel, "batch %s (perm=%d) rel_l2=%.6g >= %.6g", cases[i].name, with_perm, err_ref,
              cases[i].max_rel);
        CHECK(err_sgl < 1e-4, "batch!=single %s (perm=%d) rel_l2=%.6g", cases[i].name, with_perm, err_sgl);
    }

    // Verify resetSq4uProjI8() frees col_f32 and resets once_flag so a later outlier query rebuilds it.
    idx.resetSq4uProjI8();
    CHECK(idx.sq4u_proj_col_f32_.empty(), "resetSq4uProjI8 must free col_f32");
    {
        auto q = make_sparse_outlier_query(C, 8, 0.0f, 100.0f, 7777u);
        std::vector<float> got(R);
        idx.sq4uProjectQuery(q.data(), got.data());
        const auto ref = fp32_ref(idx, q.data(), false);
        CHECK(idx.sq4u_proj_col_f32_.size() == static_cast<size_t>(C) * R, "col_f32 must rebuild after reset");
        CHECK(rel_l2(got.data(), ref) < 1e-5, "post-reset outlier rel_l2=%.6g", rel_l2(got.data(), ref));
    }

    idx.clearSQ4U();
    CHECK(idx.sq4u_proj_col_f32_.empty(), "clearSQ4U must free col_f32");
}

static void testOutlierSplitAngularBatch() {
    constexpr int C = 2048;
    constexpr int R = 256;
    ArcFlareIndex idx = make_synthetic_proj_index(C, R, /*angular=*/true, /*with_perm=*/false);
    // Disable exact u8 path so float outlier split runs.
    idx.has_raw_u8_ = false;

    const auto q1 = make_sparse_outlier_query(C, 8, 0.05f, 100.0f, 41u);
    const auto q2 = make_sparse_outlier_query(C, 8, 0.0f, 100.0f, 42u); // nonconst == 0, n_out == 8
    const auto q3 = make_sparse_outlier_query(C, 40, 0.05f, 100.0f, 43u);
    std::vector<float> q_batch(3 * static_cast<size_t>(C));
    std::memcpy(q_batch.data(), q1.data(), C * sizeof(float));
    std::memcpy(q_batch.data() + C, q2.data(), C * sizeof(float));
    std::memcpy(q_batch.data() + 2 * C, q3.data(), C * sizeof(float));

    std::vector<float> got(3 * static_cast<size_t>(R));
    idx.sq4uProjectQueryBatch(q_batch.data(), 3, C, got.data());
    CHECK(rel_l2(got.data(), fp32_ref(idx, q1.data(), true)) < 1e-2, "angular batch q1 mismatch");
    CHECK(rel_l2(got.data() + R, fp32_ref(idx, q2.data(), true)) < 1e-5, "angular batch zero-bg q2 mismatch");
    CHECK(rel_l2(got.data() + 2 * R, fp32_ref(idx, q3.data(), true)) < 1e-5, "angular batch 40-out q3 mismatch");
}

static void testHighStrideAndEfLtKSmoke() {
    // STRIDE=512 (D=1024) exercises pf_sq4u_rec_t01<512>, kPfCapEff=8, and mp_eff_ef at ef<k.
    constexpr int D = 1024;
    constexpr int N = 256;
    constexpr int NQ = 8;
    auto ds = clusteredVecs(N, D, 123);
    auto qs = clusteredVecs(NQ, D, 456);

    ArcFlareIndex idx = buildMT(ds, D);
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    idx.buildSQ4U();
    CHECK(idx.hasSQ4U() && idx.sq4u_stride_ == 512, "expected stride=512, got %d", idx.sq4u_stride_);

    std::vector<float> flat_qs(static_cast<size_t>(NQ) * D);
    for (int i = 0; i < NQ; ++i) std::copy(qs[i].begin(), qs[i].end(), flat_qs.data() + static_cast<size_t>(i) * D);

    // Search with ef < k (ef=16, k=64) to exercise ef_lt_k mp_eff_ef branch.
    SearchParameters p;
    p.k = 64;
    p.ef = 16;
    p.beam_mode = BeamMode::SQ4U;
    p.hnsw_seed = true;
    p.sq4u = true;
    p.pf2hop = true;
    std::vector<uint32_t> out_ids(static_cast<size_t>(NQ) * p.k);
    std::vector<float> out_dists(static_cast<size_t>(NQ) * p.k);
    idx.searchBatchFlat(flat_qs.data(), NQ, D, p, 1, out_ids.data(), out_dists.data());
    for (int qi = 0; qi < NQ; ++qi) {
        CHECK(out_ids[static_cast<size_t>(qi) * p.k] < N, "invalid top-1 id for qi=%d", qi);
    }

    // Normal ef >= k smoke check on stride=512.
    p.k = 10;
    p.ef = 64;
    idx.searchBatchFlat(flat_qs.data(), NQ, D, p, 1, out_ids.data(), out_dists.data());
    for (int qi = 0; qi < NQ; ++qi) {
        CHECK(out_ids[static_cast<size_t>(qi) * p.k] < N, "invalid top-1 id (ef=64) for qi=%d", qi);
    }

    // Verify coloc_ok cap logic with stride=128 (explicit cap vs default cap).
    auto ds128 = clusteredVecs(N, 256, 789);
    ArcFlareIndex idx128 = buildMT(ds128, 256);
    idx128.setHnswUpper(makeHierarchy(ds128, 8, 64, 0));
    idx128.setColocRamCapBytes(64ULL << 20);
    idx128.buildSQ4U();
    CHECK(idx128.sq4u_stride_ == 128, "expected stride=128, got %d", idx128.sq4u_stride_);
    idx128.ensureSq4uNbrBlocks();
    CHECK(!idx128.sq4u_nbr_blocks_.empty(), "explicit coloc cap should allow stride=128 coloc blocks");
    std::vector<float> q128(256, 0.1f);
    std::vector<uint32_t> id128(10);
    std::vector<float> d128(10);
    idx128.searchBatchFlat(q128.data(), 1, 256, p, 1, id128.data(), d128.data());
    CHECK(id128[0] < N, "invalid stride=128 coloc top-1");
}

int main() {
    testOutlierSplitCore(/*with_perm=*/false);
    testOutlierSplitCore(/*with_perm=*/true);
    testOutlierSplitAngularBatch();
    testHighStrideAndEfLtKSmoke();
    if (g_fail != 0) {
        std::printf("FAIL test_sq4u_outlier_split: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS test_sq4u_outlier_split\n");
    return 0;
}
