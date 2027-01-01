// tests/test_sq42u_turbo.cpp
// Verifies Sq42u 8-wide 2-bit kernel parity, Compact2b/Mixed42b SBV + s_thr
// rejection, and COLOC multi-pop (K=2..4) behavior across 1T and Batch paths.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "arcflare/AlignedAlloc.hpp"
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

static void testS2u8xKernelParity() {
    std::mt19937 rng(0x5A2E8001u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> q_dist(-3.5f, 3.5f);
    std::uniform_real_distribution<float> lo_dist(-1.0f, 1.0f);

    static constexpr int kSizes[] = {16, 32, 48, 64, 96, 128, 192, 256, 384, 512};
    for (int nb : kSizes) {
        const int d = nb * 4;
        std::vector<float> lo(static_cast<size_t>(d));
        std::vector<float> qf(static_cast<size_t>(d));
        std::vector<int8_t> qq(static_cast<size_t>(d));
        std::vector<int8_t, AlignedAlloc<int8_t, 64>> qp(static_cast<size_t>(4 * nb));
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> contig(static_cast<size_t>(8 * nb));
        std::vector<std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>> sep(8);
        for (int r = 0; r < 8; ++r) sep[r].resize(static_cast<size_t>(nb));

        const float step_lo = 0.04f;
        for (int trial = 0; trial < 8; ++trial) {
            for (int j = 0; j < d; ++j) {
                lo[static_cast<size_t>(j)] = lo_dist(rng);
                qf[static_cast<size_t>(j)] = q_dist(rng);
            }
            for (int r = 0; r < 8; ++r) {
                for (int b = 0; b < nb; ++b) {
                    uint8_t v = static_cast<uint8_t>(byte_dist(rng));
                    if (trial == 0) v = 0x00; // all 0 codes
                    if (trial == 1) v = 0xFF; // all 3 codes
                    sep[r][static_cast<size_t>(b)] = v;
                    contig[static_cast<size_t>(r * nb + b)] = v;
                }
            }
            if (trial == 0) {
                std::fill(qf.begin(), qf.end(), -1000.0f); // saturates qq to -124
            } else if (trial == 1) {
                std::fill(qf.begin(), qf.end(), 1000.0f); // saturates qq to +124
            }
            int32_t qq2 = 0;
            sq42u::prepare_query_2b(qf.data(), d, lo.data(), step_lo, nb, qq.data(), qp.data(), &qq2);

            int32_t ref8[8];
            for (int r = 0; r < 8; ++r) {
                ref8[r] = sq42u::S2u_ref(sep[r].data(), qq.data(), d);
            }

            alignas(32) int32_t got_sep[8] = {};
            alignas(32) int32_t got_contig[8] = {};
            sq42u::S2u_8x_kernel(sep[0].data(), sep[1].data(), sep[2].data(), sep[3].data(), sep[4].data(),
                                 sep[5].data(), sep[6].data(), sep[7].data(), qp.data(), nb, got_sep);
            sq42u::S2u_8x_contig(contig.data(), nb, qp.data(), got_contig);

            for (int r = 0; r < 8; ++r) {
                CHECK(got_sep[r] == ref8[r], "S2u_8x_kernel nb=%d trial=%d r=%d: got %d ref %d", nb, trial, r,
                      got_sep[r], ref8[r]);
                CHECK(got_contig[r] == ref8[r], "S2u_8x_contig nb=%d trial=%d r=%d: got %d ref %d", nb, trial, r,
                      got_contig[r], ref8[r]);
            }

            // Verify pointer aliasing safety on S2u_8x_kernel.
            alignas(32) int32_t got_alias[8] = {};
            sq42u::S2u_8x_kernel(sep[0].data(), sep[0].data(), sep[2].data(), sep[2].data(), sep[5].data(),
                                 sep[5].data(), sep[5].data(), sep[7].data(), qp.data(), nb, got_alias);
            CHECK(got_alias[0] == ref8[0] && got_alias[1] == ref8[0] && got_alias[2] == ref8[2] &&
                      got_alias[3] == ref8[2] && got_alias[4] == ref8[5] && got_alias[5] == ref8[5] &&
                      got_alias[6] == ref8[5] && got_alias[7] == ref8[7],
                  "S2u_8x_kernel alias nb=%d trial=%d mismatch", nb, trial);

            // Verify vector helper when available.
#if defined(__AVX512BW__) || defined(__AVX2__)
            alignas(32) int32_t got_vec[8] = {};
            _mm256_store_si256(reinterpret_cast<__m256i*>(got_vec),
                               sq42u::S2u_8x_contig_vec(contig.data(), nb, qp.data()));
            for (int r = 0; r < 8; ++r) {
                CHECK(got_vec[r] == ref8[r], "S2u_8x_contig_vec nb=%d trial=%d r=%d: got %d ref %d", nb, trial, r,
                      got_vec[r], ref8[r]);
            }
#endif
        }
    }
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

static ArcFlareIndex buildSmallMT(const std::vector<std::vector<float>>& ds, int D) {
    ArcFlareIndex::Property prop;
    prop.dimension = D;
    prop.n_entry_points = 8;
    prop.max_edges = 24;
    prop.k_clusters = 32;
    prop.metric = MetricType::L2;
    return buildMTWithProp(ds, D, prop, /*multi_tier=*/true, /*n_threads=*/1, /*rpq_m=*/0);
}

static bool sameF32Bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

static void checkResultsValid(const char* label, const char* cfg_name, const std::vector<uint32_t>& ids,
                              const std::vector<float>& dists, int nq, int k, size_t N) {
    for (int qi = 0; qi < nq; ++qi) {
        std::unordered_set<uint32_t> seen;
        float prev_d = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < k; ++j) {
            const size_t idx = static_cast<size_t>(qi) * k + j;
            const uint32_t id = ids[idx];
            const float d = dists[idx];
            CHECK(id < N, "%s/%s qi=%d j=%d: invalid id=%u (N=%zu)", label, cfg_name, qi, j, id, N);
            CHECK(std::isfinite(d), "%s/%s qi=%d j=%d: non-finite dist=%f", label, cfg_name, qi, j, d);
            CHECK(d >= prev_d - 1e-6f, "%s/%s qi=%d j=%d: unsorted dist %f < %f", label, cfg_name, qi, j, d, prev_d);
            CHECK(seen.insert(id).second, "%s/%s qi=%d j=%d: duplicate id=%u", label, cfg_name, qi, j, id);
            prev_d = d;
        }
    }
}

static double topkOverlap(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, int nq, int k) {
    size_t hit = 0;
    for (int qi = 0; qi < nq; ++qi) {
        std::unordered_set<uint32_t> sa;
        for (int j = 0; j < k; ++j) sa.insert(a[static_cast<size_t>(qi) * k + j]);
        for (int j = 0; j < k; ++j) {
            if (sa.count(b[static_cast<size_t>(qi) * k + j])) ++hit;
        }
    }
    return static_cast<double>(hit) / static_cast<double>(static_cast<size_t>(nq) * k);
}

struct SearchCfg {
    const char* name;
    int k;
    int ef;
    float term_eps;
    int rerank_n;
    bool expect_exact_1t; // true when multi-pop is inactive and SBV matches non-COLOC exactly
};

static void checkLayoutColocParity(const char* label, sq42u::Sq4uLayout layout, int D, int expected_stride) {
    const int N = (layout == sq42u::Sq4uLayout::Mixed42b && D >= 256) ? 512 : 256;
    constexpr int NQ = 16;

    auto ds = clusteredVecs(N, D, static_cast<uint32_t>(3000 + D + static_cast<int>(layout)));
    auto qs = clusteredVecs(NQ, D, static_cast<uint32_t>(4000 + D + static_cast<int>(layout)));
    std::vector<float> flat_qs = flatFromVecs(qs);

    ArcFlareIndex idx = buildSmallMT(ds, D);
    idx.setHnswUpper(makeHierarchy(ds, 8, 64, 0));
    {
        sq42u::ScopedBuildLayout scoped(layout);
        if (layout == sq42u::Sq4uLayout::Mixed42b) {
            std::vector<float> flat_ds = flatFromVecs(ds);
            idx.buildSQ4U(D, flat_ds.data(), N);
        } else {
            idx.buildSQ4U();
        }
    }
    CHECK(idx.hasSQ4U(), "%s: buildSQ4U failed", label);
    CHECK(idx.sq4u_stride_ == expected_stride, "%s: stride=%d expected=%d", label, idx.sq4u_stride_, expected_stride);
    if (!idx.hasSQ4U() || idx.sq4u_stride_ != expected_stride) return;
    const auto meta = sq42u::read_meta(idx.sq4u_lo_, idx.sq4u_dim_, idx.sq4u_step_, idx.sq4u_stride_);
    CHECK(meta.layout == layout, "%s: unexpected meta layout=%d", label, static_cast<int>(meta.layout));

    static constexpr SearchCfg kCfgs[] = {
        // ef < k, mp_k == 1 (exact parity)
        {"ef_lt_k_no_rr", 10, 5, -1.0f, -1, true},
        {"ef_lt_k_rr32", 10, 5, -1.0f, 32, true},
        // ef >= 64, multi-pop active (K=4)
        {"ef64_no_rr", 10, 64, -1.0f, -1, false},
        {"ef64_rr64", 10, 64, -1.0f, 64, false},
        {"ef64_rr128", 10, 64, -1.0f, 128, false},
        // term_eps >= 0
        {"ef64_term0", 10, 64, 0.0f, -1, false},
        {"ef64_term01_rr64", 10, 64, 0.1f, 64, false},
        {"ef16_term0_no_mp", 10, 16, 0.0f, -1, true},
        // k >= 64 with ef < k keeps mp_k == 1 (exact parity, no low-ef recall drop)
        {"k64_ef20_no_mp", 64, 20, -1.0f, -1, true},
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

    // Baseline: non-COLOC (disable coloc blocks explicitly)
    idx.setColocRamCapBytes(0);
    idx.sq4u_nbr_blocks_.clear();
    idx.sq4u_nbr_once_ = std::make_unique<std::once_flag>();

    struct Baseline {
        std::vector<uint32_t> s_ids, b_ids;
        std::vector<float> s_dists, b_dists;
    };
    std::vector<Baseline> base;
    for (const auto& c : kCfgs) {
        SearchParameters p;
        p.k = c.k;
        p.ef = c.ef;
        p.term_eps = c.term_eps;
        p.rerank_n = c.rerank_n;
        p.beam_mode = BeamMode::SQ4U;
        p.hnsw_seed = true;
        p.sq4u = true;
        p.pf2hop = true;
        auto [si, sd] = run1T(p);
        auto [bi, bd] = runBatch(p);
        checkResultsValid(label, c.name, si, sd, NQ, c.k, N);
        checkResultsValid(label, c.name, bi, bd, NQ, c.k, N);
        base.push_back({std::move(si), std::move(bi), std::move(sd), std::move(bd)});
    }

    // Enable COLOC
    idx.setColocRamCapBytes(512ULL << 20);
    idx.sq4u_nbr_once_ = std::make_unique<std::once_flag>();
    idx.ensureSq4uNbrBlocks();
    const size_t expected_bytes = idx.graph_->edgeCount() * static_cast<size_t>(expected_stride);
    CHECK(expected_bytes > 0 && idx.sq4u_nbr_blocks_.size() == expected_bytes, "%s: expected coloc bytes=%zu got %zu",
          label, expected_bytes, idx.sq4u_nbr_blocks_.size());

    for (size_t ci = 0; ci < sizeof(kCfgs) / sizeof(kCfgs[0]); ++ci) {
        const auto& c = kCfgs[ci];
        SearchParameters p;
        p.k = c.k;
        p.ef = c.ef;
        p.term_eps = c.term_eps;
        p.rerank_n = c.rerank_n;
        p.beam_mode = BeamMode::SQ4U;
        p.hnsw_seed = true;
        p.sq4u = true;
        p.pf2hop = true;

        auto [si, sd] = run1T(p);
        auto [bi, bd] = runBatch(p);
        checkResultsValid(label, c.name, si, sd, NQ, c.k, N);
        checkResultsValid(label, c.name, bi, bd, NQ, c.k, N);

        if (c.expect_exact_1t) {
            CHECK(si == base[ci].s_ids, "%s/%s: 1T COLOC vs non-COLOC IDs mismatch", label, c.name);
            CHECK(sameF32Bits(sd, base[ci].s_dists), "%s/%s: 1T COLOC vs non-COLOC dists mismatch", label, c.name);
        } else {
            const double ov = topkOverlap(si, base[ci].s_ids, NQ, c.k);
            CHECK(ov >= 0.90, "%s/%s: 1T COLOC vs non-COLOC overlap too low: %.4f", label, c.name, ov);
        }
        // Batch path uses single-pop COLOC, so it must match non-COLOC Batch bit-for-bit.
        CHECK(bi == base[ci].b_ids, "%s/%s: Batch COLOC vs non-COLOC IDs mismatch", label, c.name);
        CHECK(sameF32Bits(bd, base[ci].b_dists), "%s/%s: Batch COLOC vs non-COLOC dists mismatch", label, c.name);
    }
}

int main() {
    ScopedUnsetEnv guard("ARCFLARE_COLOC_RAM_CAP_GB");

    testS2u8xKernelParity();

    checkLayoutColocParity("Compact2b_D384_S96", sq42u::Sq4uLayout::Compact2b, 384, 96);
    checkLayoutColocParity("Compact2b_D768_S192", sq42u::Sq4uLayout::Compact2b, 768, 192);
    checkLayoutColocParity("Compact2b_D1024_S256", sq42u::Sq4uLayout::Compact2b, 1024, 256);
    checkLayoutColocParity("Compact2b_D2048_S512", sq42u::Sq4uLayout::Compact2b, 2048, 512);

    checkLayoutColocParity("Mixed42b_D192_S64", sq42u::Sq4uLayout::Mixed42b, 192, 64);
    checkLayoutColocParity("Mixed42b_D384_S128", sq42u::Sq4uLayout::Mixed42b, 384, 128);

    if (g_fail != 0) {
        std::printf("FAIL test_sq42u_turbo: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS test_sq42u_turbo (isa=%s)\n", sq42u::kernel_isa());
    return 0;
}
