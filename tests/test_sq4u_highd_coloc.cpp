// tests/test_sq4u_highd_coloc.cpp
// Verifies explicit-cap high-D COLOC (sq4u_nbr_blocks_) up to STRIDE <= 512,
// default coloc_ram_cap_bytes == 0 guard (no alloc for stride > 64),
// and Compact2b non-64-multiple stride dispatch (e.g. D=384 -> stride=96).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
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

static ArcFlareIndex buildSmallMT(const std::vector<std::vector<float>>& ds, int D) {
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    // Keep n_edges * 512 below tiny_l3_skip's 8 MiB threshold while preserving
    // >16 neighbors per node so high-D COLOC SIMD + prefetch loops execute.
    prop.max_edges = 16;
    prop.k_clusters = 32;
    prop.metric = MetricType::L2;
    return buildMTWithProp(ds, D, prop, /*multi_tier=*/true, /*n_threads=*/1, /*rpq_m=*/0);
}

static void checkCase(const char* label, sq42u::Sq4uLayout layout, int D, int expected_stride) {
    constexpr int N = 256;
    constexpr int NQ = 16;
    constexpr int k = 10;
    constexpr int ef = 64;

    auto ds = clusteredVecs(N, D, static_cast<uint32_t>(1000 + D + static_cast<int>(layout)));
    auto qs = clusteredVecs(NQ, D, static_cast<uint32_t>(2000 + D + static_cast<int>(layout)));

    ArcFlareIndex idx = buildSmallMT(ds, D);
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    {
        sq42u::ScopedBuildLayout scoped(layout);
        idx.buildSQ4U();
    }
    CHECK(idx.hasSQ4U(), "%s: buildSQ4U failed", label);
    CHECK(idx.sq4u_stride_ == expected_stride, "%s: expected stride=%d, got %d", label, expected_stride,
          idx.sq4u_stride_);
    if (!idx.hasSQ4U() || idx.sq4u_stride_ != expected_stride) return;

    const auto meta = sq42u::read_meta(idx.sq4u_lo_, idx.sq4u_dim_, idx.sq4u_step_, idx.sq4u_stride_);
    CHECK(meta.layout == layout, "%s: unexpected meta layout=%d", label, static_cast<int>(meta.layout));

    SearchParameters p;
    p.k = k;
    p.ef = ef;
    p.beam_mode = BeamMode::SQ4U;
    p.hnsw_seed = true;
    p.sq4u = true;
    p.pf2hop = true;

    std::vector<float> flat_qs = flatFromVecs(qs);
    auto run1T = [&]() {
        std::vector<uint32_t> ids(static_cast<size_t>(NQ) * k);
        std::vector<float> dists(static_cast<size_t>(NQ) * k);
        SearchContext ctx;
        for (int qi = 0; qi < NQ; ++qi) {
            const auto res = idx.search(qs[qi], p, ctx);
            CHECK(static_cast<int>(res.size()) == k, "%s: 1T qi=%d returned %zu results", label, qi, res.size());
            for (int j = 0; j < k && j < static_cast<int>(res.size()); ++j) {
                ids[static_cast<size_t>(qi) * k + j] = res[j].id;
                dists[static_cast<size_t>(qi) * k + j] = res[j].distance;
            }
        }
        return std::make_pair(std::move(ids), std::move(dists));
    };
    auto runBatch = [&]() {
        std::vector<uint32_t> ids(static_cast<size_t>(NQ) * k);
        std::vector<float> dists(static_cast<size_t>(NQ) * k);
        idx.searchBatchFlat(flat_qs.data(), NQ, D, p, 2, ids.data(), dists.data());
        return std::make_pair(std::move(ids), std::move(dists));
    };

    // 1. Default coloc_ram_cap_bytes == 0 must NOT allocate sq4u_nbr_blocks_ for stride > 64.
    CHECK(idx.colocRamCapBytes() == 0, "%s: expected default coloc cap 0", label);
    idx.ensureSq4uNbrBlocks();
    CHECK(idx.sq4u_nbr_blocks_.empty(), "%s: default cap=0 must not allocate coloc blocks for stride=%d", label,
          idx.sq4u_stride_);

    const auto [s_ids_off, s_dists_off] = run1T();
    const auto [b_ids_off, b_dists_off] = runBatch();
    CHECK(idx.sq4u_nbr_blocks_.empty(), "%s: default cap=0 search must leave coloc blocks empty", label);

    for (int qi = 0; qi < NQ; ++qi) {
        CHECK(s_ids_off[static_cast<size_t>(qi) * k] < N, "%s: invalid 1T top-1 id", label);
        CHECK(b_ids_off[static_cast<size_t>(qi) * k] < N, "%s: invalid batch top-1 id", label);
    }

    // 2. Explicit cap must allocate sq4u_nbr_blocks_ and match non-COLOC exactly.
    idx.setColocRamCapBytes(512ULL << 20);
    idx.sq4u_nbr_once_ = std::make_unique<std::once_flag>();
    idx.ensureSq4uNbrBlocks();
    const size_t expected_bytes = idx.graph_->edgeCount() * static_cast<size_t>(expected_stride);
    CHECK(expected_bytes > 0 && idx.sq4u_nbr_blocks_.size() == expected_bytes, "%s: expected coloc bytes=%zu, got %zu",
          label, expected_bytes, idx.sq4u_nbr_blocks_.size());

    const auto [s_ids_on, s_dists_on] = run1T();
    const auto [b_ids_on, b_dists_on] = runBatch();

    CHECK(s_ids_on == s_ids_off, "%s: 1T COLOC vs non-COLOC IDs mismatch", label);
    CHECK(sameF32Bits(s_dists_on, s_dists_off), "%s: 1T COLOC vs non-COLOC dists mismatch", label);
    CHECK(b_ids_on == b_ids_off, "%s: Batch COLOC vs non-COLOC IDs mismatch", label);
    CHECK(sameF32Bits(b_dists_on, b_dists_off), "%s: Batch COLOC vs non-COLOC dists mismatch", label);
}

static void checkEnvOverride() {
    constexpr int D = 768;
    constexpr int N = 256;
    auto ds = clusteredVecs(N, D, 4242);
    ArcFlareIndex idx = buildSmallMT(ds, D);
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    idx.buildSQ4U();
    CHECK(idx.sq4u_stride_ == 384, "env test: expected stride=384, got %d", idx.sq4u_stride_);
    CHECK(idx.colocRamCapBytes() == 0, "env test: expected API cap 0");

    setenv("ARCFLARE_COLOC_RAM_CAP_GB", "1", 1);
    idx.ensureSq4uNbrBlocks();
    const size_t expected_bytes = idx.graph_->edgeCount() * 384ULL;
    CHECK(idx.sq4u_nbr_blocks_.size() == expected_bytes, "env test: expected coloc bytes=%zu, got %zu", expected_bytes,
          idx.sq4u_nbr_blocks_.size());

    std::vector<float> flat_qs = flatFromVecs(clusteredVecs(8, D, 4243));
    SearchParameters p;
    p.k = 10;
    p.ef = 64;
    p.beam_mode = BeamMode::SQ4U;
    p.hnsw_seed = true;
    p.sq4u = true;
    p.pf2hop = true;
    std::vector<uint32_t> ids(8 * 10);
    std::vector<float> dists(8 * 10);
    idx.searchBatchFlat(flat_qs.data(), 8, D, p, 2, ids.data(), dists.data());
    CHECK(ids[0] < N, "env test: invalid top-1 id");
    unsetenv("ARCFLARE_COLOC_RAM_CAP_GB");
}

int main() {
    ScopedUnsetEnv guard("ARCFLARE_COLOC_RAM_CAP_GB");

    // Uniform4b high-D COLOC parity
    checkCase("Uniform4b_D384_S192", sq42u::Sq4uLayout::Uniform4b, 384, 192);
    checkCase("Uniform4b_D512_S256", sq42u::Sq4uLayout::Uniform4b, 512, 256);
    checkCase("Uniform4b_D768_S384", sq42u::Sq4uLayout::Uniform4b, 768, 384);
    checkCase("Uniform4b_D1024_S512", sq42u::Sq4uLayout::Uniform4b, 1024, 512);

    // Compact2b high-D COLOC parity (including non-64-multiple stride=96)
    checkCase("Compact2b_D384_S96", sq42u::Sq4uLayout::Compact2b, 384, 96);
    checkCase("Compact2b_D768_S192", sq42u::Sq4uLayout::Compact2b, 768, 192);
    checkCase("Compact2b_D1024_S256", sq42u::Sq4uLayout::Compact2b, 1024, 256);
    checkCase("Compact2b_D2048_S512", sq42u::Sq4uLayout::Compact2b, 2048, 512);

    // Env override path for stride > 64
    checkEnvOverride();

    if (g_fail != 0) {
        std::printf("FAIL test_sq4u_highd_coloc: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS test_sq4u_highd_coloc\n");
    return 0;
}
