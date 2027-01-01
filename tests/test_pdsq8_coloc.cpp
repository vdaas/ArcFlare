// tests/test_pdsq8_coloc.cpp
// Verifies opt-in PerDimSQ8 neighbor co-location (pdsq8_nbr_blocks_) and SBV kernel:
//   - default coloc_ram_cap_bytes == 0 allocates 0 bytes
//   - explicit cap (API & ARCFLARE_COLOC_RAM_CAP_GB=1) allocates edgeCount() * dmain
//   - exact top-k ID and bitwise distance parity across D=64,128,192,200(256),320,384,512
//   - ef<k, rerank_n=-1, rerank_n>0, term_eps>=0, emeans_clusters=64 (medoid router)
//   - InnerProduct leaves pdsq8_nbr_blocks_ unallocated and unchanged
//   - dynamic insert frees pdsq8_nbr_blocks_
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "arcflare/BeamSearcher.hpp"
#include "arcflare/HnswUpper.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/SoAGraph.hpp"
#include "arcflare/Sq42u.hpp"
#define private public
#include "arcflare/Index.hpp"
#undef private
#include "../src/IndexSearchInternal.hpp"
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

struct ScopedUnsetEnv {
    const char* name;
    bool had = false;
    std::string val;
    explicit ScopedUnsetEnv(const char* n) : name(n) {
        if (const char* cur = std::getenv(n)) {
            had = true;
            val = cur;
        }
        unsetenv(name);
    }
    ~ScopedUnsetEnv() {
        if (had)
            setenv(name, val.c_str(), 1);
        else
            unsetenv(name);
    }
    ScopedUnsetEnv(const ScopedUnsetEnv&) = delete;
    ScopedUnsetEnv& operator=(const ScopedUnsetEnv&) = delete;
};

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
            float s = 0.f;
            for (size_t d = 0; d < ds[id].size(); ++d) {
                const float t = ds[id][d] - ds[j][d];
                s += t * t;
            }
            c.push_back({s, j});
        }
        std::sort(c.begin(), c.end());
        std::vector<uint32_t> r;
        for (int i = 0; i < m && i < static_cast<int>(c.size()); ++i) r.push_back(c[i].second);
        return r;
    };
    for (uint32_t id = 0; id < N; ++id) {
        const int L = lvl(id);
        if (!L) continue;
        u.off[id] = static_cast<uint32_t>(u.pool.size());
        u.pool.push_back(static_cast<uint32_t>(L));
        for (int l = 1; l <= L; ++l) {
            auto nb = nearest(id, l, 6);
            u.pool.push_back(static_cast<uint32_t>(nb.size()));
            for (uint32_t x : nb) u.pool.push_back(x);
        }
    }
    return u;
}

static bool sameF32Bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static ArcFlareIndex buildSmallMTMetric(const std::vector<std::vector<float>>& ds, int D, MetricType metric) {
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 24;
    prop.k_clusters = 32;
    prop.metric = metric;
    return buildMTWithProp(ds, D, prop, /*multi_tier=*/true, /*n_threads=*/1, /*rpq_m=*/0);
}

struct QueryCase {
    const char* name;
    int k;
    int ef;
    int rerank_n;
    float term_eps;
};

static void checkParityAllModes(ArcFlareIndex& idx, const std::vector<std::vector<float>>& qs, int D, int N,
                                int expected_dmain, const char* label, bool expect_alloc) {
    std::vector<float> flat_qs = flatFromVecs(qs);
    const int NQ = static_cast<int>(qs.size());
    const QueryCase cases[] = {
        {"default", 10, 64, 0, -1.0f},    {"ef_lt_k", 10, 6, 0, -1.0f},   {"skip_rerank", 10, 64, -1, -1.0f},
        {"rerank_32", 10, 64, 32, -1.0f}, {"term_eps", 10, 64, 0, 0.05f},
    };

    auto makeParams = [](const QueryCase& qc) {
        SearchParameters p;
        p.k = qc.k;
        p.ef = qc.ef;
        p.rerank_n = qc.rerank_n;
        p.term_eps = qc.term_eps;
        p.beam_mode = BeamMode::Auto;
        p.perdim_sq8 = true;
        p.hnsw_seed = true;
        p.sq4u = false;
        p.pf2hop = true;
        return p;
    };

    auto run1T = [&](const SearchParameters& p) {
        std::vector<uint32_t> ids(static_cast<size_t>(NQ) * p.k);
        std::vector<float> dists(static_cast<size_t>(NQ) * p.k);
        SearchContext ctx;
        for (int qi = 0; qi < NQ; ++qi) {
            const auto res = idx.search(qs[qi], p, ctx);
            CHECK(static_cast<int>(res.size()) == p.k, "%s: 1T qi=%d returned %zu (want %d)", label, qi, res.size(),
                  p.k);
            for (int j = 0; j < p.k && j < static_cast<int>(res.size()); ++j) {
                ids[static_cast<size_t>(qi) * p.k + j] = res[j].id;
                dists[static_cast<size_t>(qi) * p.k + j] = res[j].distance;
            }
        }
        return std::make_pair(std::move(ids), std::move(dists));
    };

    auto runBatch = [&](const SearchParameters& p) {
        std::vector<uint32_t> ids(static_cast<size_t>(NQ) * p.k);
        std::vector<float> dists(static_cast<size_t>(NQ) * p.k);
        idx.searchBatchFlat(flat_qs.data(), NQ, D, p, 2, ids.data(), dists.data());
        return std::make_pair(std::move(ids), std::move(dists));
    };

    // Baseline: default coloc_ram_cap_bytes == 0 must NOT allocate pdsq8_nbr_blocks_.
    CHECK(idx.colocRamCapBytes() == 0, "%s: expected default coloc cap 0", label);
    idx.ensurePdsq8NbrBlocks();
    CHECK(idx.pdsq8_nbr_blocks_.empty(), "%s: default cap=0 must not allocate pdsq8_nbr_blocks_", label);

    std::vector<std::pair<std::vector<uint32_t>, std::vector<float>>> base_1t;
    std::vector<std::pair<std::vector<uint32_t>, std::vector<float>>> base_batch;
    for (const auto& qc : cases) {
        const auto p = makeParams(qc);
        base_1t.push_back(run1T(p));
        base_batch.push_back(runBatch(p));
        CHECK(idx.pdsq8_nbr_blocks_.empty(), "%s/%s: cap=0 search must leave pdsq8_nbr_blocks_ empty", label, qc.name);
        CHECK(base_1t.back().first[0] < static_cast<uint32_t>(N), "%s/%s: invalid 1T top-1 id", label, qc.name);
    }

    // Opt-in: explicit cap 256 MiB.
    idx.setColocRamCapBytes(256ULL << 20);
    idx.pdsq8_nbr_once_ = std::make_unique<std::once_flag>();
    idx.ensurePdsq8NbrBlocks();
    if (expect_alloc) {
        CHECK(idx.raw_pdsq8_dmain_ == expected_dmain, "%s: expected dmain=%d, got %d", label, expected_dmain,
              idx.raw_pdsq8_dmain_);
        const size_t expected_bytes = idx.graph_->edgeCount() * static_cast<size_t>(expected_dmain);
        CHECK(expected_bytes > 0 && idx.pdsq8_nbr_blocks_.size() == expected_bytes,
              "%s: expected coloc bytes=%zu, got %zu", label, expected_bytes, idx.pdsq8_nbr_blocks_.size());
    } else {
        CHECK(idx.pdsq8_nbr_blocks_.empty(), "%s: expected pdsq8_nbr_blocks_ empty", label);
    }

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto p = makeParams(cases[ci]);
        const auto [s_ids_on, s_dists_on] = run1T(p);
        const auto [b_ids_on, b_dists_on] = runBatch(p);
        CHECK(s_ids_on == base_1t[ci].first, "%s/%s: 1T COLOC vs non-COLOC IDs mismatch", label, cases[ci].name);
        CHECK(sameF32Bits(s_dists_on, base_1t[ci].second), "%s/%s: 1T COLOC vs non-COLOC dists mismatch", label,
              cases[ci].name);
        CHECK(b_ids_on == base_batch[ci].first, "%s/%s: Batch COLOC vs non-COLOC IDs mismatch", label, cases[ci].name);
        CHECK(sameF32Bits(b_dists_on, base_batch[ci].second), "%s/%s: Batch COLOC vs non-COLOC dists mismatch", label,
              cases[ci].name);
    }
}

static void checkDimCase(const char* label, int D, int expected_dmain, bool with_medoid_router,
                         bool expect_alloc = true) {
    constexpr int N = 256;
    constexpr int NQ = 16;
    auto ds = clusteredVecs(N, D, static_cast<uint32_t>(3000 + D + (with_medoid_router ? 77 : 0)));
    auto qs = clusteredVecs(NQ, D, static_cast<uint32_t>(4000 + D + (with_medoid_router ? 77 : 0)));

    ArcFlareIndex idx = buildSmallMTMetric(ds, D, MetricType::Cosine);
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    if (with_medoid_router) {
        idx.buildMedoidRouter(64);
        CHECK(idx.hasMedoidRouter(), "%s: medoid router failed to build", label);
    }
    checkParityAllModes(idx, qs, D, N, expected_dmain, label, expect_alloc);
}

static void checkInnerProduct() {
    constexpr int D = 128;
    constexpr int N = 256;
    constexpr int NQ = 16;
    auto ds = clusteredVecs(N, D, 5128);
    auto qs = clusteredVecs(NQ, D, 6128);
    ArcFlareIndex idx = buildSmallMTMetric(ds, D, MetricType::InnerProduct);
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    // PerDimSQ8 is gated on is_angular_ && !is_inner_product_, so InnerProduct must stay unallocated and unchanged.
    checkParityAllModes(idx, qs, D, N, 128, "InnerProduct_D128", /*expect_alloc=*/false);
}

static void checkEnvOverrideAndDynamicReset() {
    constexpr int D = 128;
    constexpr int N = 256;
    auto ds = clusteredVecs(N, D, 7128);
    auto qs = clusteredVecs(8, D, 8128);
    ArcFlareIndex idx = buildSmallMTMetric(ds, D, MetricType::Cosine);
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    idx.ensureRawPerDimU8();
    CHECK(idx.colocRamCapBytes() == 0, "env test: expected API cap 0");

    // ARCFLARE_COLOC_RAM_CAP_GB=0 must NOT allocate.
    setenv("ARCFLARE_COLOC_RAM_CAP_GB", "0", 1);
    idx.ensurePdsq8NbrBlocks();
    CHECK(idx.pdsq8_nbr_blocks_.empty(), "env test: cap=0 env must not allocate");

    // Reset once_flag and verify ARCFLARE_COLOC_RAM_CAP_GB=1 triggers allocation.
    idx.pdsq8_nbr_once_ = std::make_unique<std::once_flag>();
    setenv("ARCFLARE_COLOC_RAM_CAP_GB", "1", 1);
    idx.ensurePdsq8NbrBlocks();
    const size_t expected_bytes = idx.graph_->edgeCount() * 128ULL;
    CHECK(expected_bytes > 0 && idx.pdsq8_nbr_blocks_.size() == expected_bytes,
          "env test: expected coloc bytes=%zu, got %zu", expected_bytes, idx.pdsq8_nbr_blocks_.size());

    std::vector<float> flat_qs = flatFromVecs(qs);
    SearchParameters p;
    p.k = 10;
    p.ef = 64;
    p.beam_mode = BeamMode::Auto;
    p.perdim_sq8 = true;
    p.hnsw_seed = true;
    p.sq4u = false;
    p.pf2hop = true;
    std::vector<uint32_t> ids(8 * 10);
    std::vector<float> dists(8 * 10);
    idx.searchBatchFlat(flat_qs.data(), 8, D, p, 2, ids.data(), dists.data());
    CHECK(ids[0] < N, "env test: invalid top-1 id");

    // Dynamic insert must free pdsq8_nbr_blocks_ capacity.
    std::vector<float> extra(static_cast<size_t>(D), 0.1f);
    idx.insert(extra);
    CHECK(idx.pdsq8_nbr_blocks_.capacity() == 0, "dynamic insert must release pdsq8_nbr_blocks_ capacity");

    unsetenv("ARCFLARE_COLOC_RAM_CAP_GB");
}

static void checkSbvKernelDirect() {
    constexpr int kStrides[] = {64, 128};
    constexpr uint32_t kN = 1024;
    constexpr size_t kCnt = 37; // exercises multiple 8-wide chunks + <8 tail
    constexpr int kCap = 11;    // triggers fill -> full-pool SBV mid-chunk
    std::mt19937 rng(98765);
    std::uniform_int_distribution<int> u8d(0, 255);
    std::uniform_int_distribution<int> qd(-63, 63);
    std::uniform_int_distribution<uint32_t> idd(0, kN - 1);

    for (int stride : kStrides) {
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> blk(kCnt * static_cast<size_t>(stride));
        std::vector<int8_t, AlignedAlloc<int8_t, 64>> q(static_cast<size_t>(stride));
        std::vector<uint32_t> ids(kCnt);
        for (auto& b : blk) b = static_cast<uint8_t>(u8d(rng));
        for (auto& x : q) x = static_cast<int8_t>(qd(rng));
        for (size_t i = 0; i < kCnt; ++i) ids[i] = idd(rng);
        // Inject duplicates and an out-of-range sentinel.
        ids[5] = ids[2];
        ids[13] = kN;
        ids[20] = ids[0];
        ids[35] = kN + 7;

        // Reference: scalar pdsq8_dot_1x + visited set + IntBeamPool.
        IntBeamPool ref_lp;
        ref_lp.reset(kCap, kCap);
        std::vector<uint8_t> seen(kN, 0);
        for (size_t i = 0; i < kCnt; ++i) {
            const uint32_t u = ids[i];
            if (u >= kN || seen[u]) continue;
            seen[u] = 1;
            const int32_t sv = detail::pdsq8_dot_1x(blk.data() + i * static_cast<size_t>(stride), q.data(), stride);
            ref_lp.insert(u, -sv);
        }

        auto check_mode = [&](const char* mode, bool use_ht, size_t ht_max_n) {
            IntBeamPool lp;
            lp.reset(kCap, kCap);
            VisitedHashTable ht;
            std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> vis((kN + 63) / 64, 0);
            std::vector<uint64_t> dirty(((kN + 63) / 64 + 511) / 512, 0);
            if (use_ht) ht.reset(1024, ht_max_n);
            detail::pdsq8_score_coloc_sbv_ilp<0, true>(stride, q.data(), ids.data(), blk.data(), kCnt, kN, lp, use_ht,
                                                       ht, vis, dirty);
            CHECK(lp.size_ == ref_lp.size_, "sbv stride=%d mode=%s: size %d != %d", stride, mode, lp.size_,
                  ref_lp.size_);
            for (int i = 0; i < lp.size_ && i < ref_lp.size_; ++i) {
                CHECK(lp.dists_[i] == ref_lp.dists_[i], "sbv stride=%d mode=%s: dist[%d] %d != %d", stride, mode, i,
                      lp.dists_[i], ref_lp.dists_[i]);
                CHECK(IntBeamPool::rawid(lp.ids_[i]) == IntBeamPool::rawid(ref_lp.ids_[i]),
                      "sbv stride=%d mode=%s: id[%d] %u != %u", stride, mode, i, IntBeamPool::rawid(lp.ids_[i]),
                      IntBeamPool::rawid(ref_lp.ids_[i]));
            }
        };
        check_mode("bitset", false, kN);
        check_mode("ht_epoch", true, kN);
        check_mode("ht_large", true, SIZE_MAX);
    }
}

int main() {
    ScopedUnsetEnv guard("ARCFLARE_COLOC_RAM_CAP_GB");

    checkSbvKernelDirect();

    checkDimCase("Cosine_D64", 64, 64, false, true);
    checkDimCase("Cosine_D128", 128, 128, false, true);
    checkDimCase("Cosine_D128_emeans64", 128, 128, true, true);
    checkDimCase("Cosine_D192_nocoloc", 192, 192, false, false);
    checkDimCase("Cosine_D200_dmain256_nocoloc", 200, 256, false, false);
    checkDimCase("Cosine_D320_nocoloc", 320, 320, false, false);
    checkDimCase("Cosine_D384_nocoloc", 384, 384, false, false);
    checkDimCase("Cosine_D512_nocoloc", 512, 512, false, false);

    checkInnerProduct();
    checkEnvOverrideAndDynamicReset();

    if (g_fail != 0) {
        std::printf("FAIL test_pdsq8_coloc: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS test_pdsq8_coloc\n");
    return 0;
}
