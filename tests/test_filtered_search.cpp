#include "arcflare/ArcFlare.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

using namespace ArcFlare;

static std::vector<float> make_vecs(size_t n, int d, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(n * static_cast<size_t>(d));
    for (auto& x : v) x = dist(rng);
    return v;
}

static std::vector<uint8_t> make_bin(size_t n, int d_bits, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> v(n * static_cast<size_t>(d_bits / 8));
    for (auto& b : v) b = static_cast<uint8_t>(rng() & 0xFFu);
    return v;
}

static std::vector<uint32_t> exact_filtered_topk(const float* data, size_t n, int d, Metric m, const float* q,
                                                 const std::vector<uint8_t>& allowed, int k) {
    std::vector<std::pair<float, uint32_t>> sc;
    for (size_t i = 0; i < n; ++i) {
        if (!allowed[i]) continue;
        const float* bp = data + i * static_cast<size_t>(d);
        float s = 0.0f;
        if (m == Metric::L2) {
            for (int j = 0; j < d; ++j) {
                float df = q[j] - bp[j];
                s += df * df;
            }
        } else if (m == Metric::InnerProduct) {
            float ip = 0.0f;
            for (int j = 0; j < d; ++j) ip += q[j] * bp[j];
            s = -ip;
        } else {
            float ip = 0.0f, nq2 = 0.0f, nb2 = 0.0f;
            for (int j = 0; j < d; ++j) {
                ip += q[j] * bp[j];
                nq2 += q[j] * q[j];
                nb2 += bp[j] * bp[j];
            }
            s = 1.0f - ip / std::sqrt(nq2 * nb2 + 1e-12f);
        }
        sc.emplace_back(s, static_cast<uint32_t>(i));
    }
    const size_t got = std::min<size_t>(static_cast<size_t>(k), sc.size());
    std::partial_sort(sc.begin(), sc.begin() + static_cast<std::ptrdiff_t>(got), sc.end());
    std::vector<uint32_t> out(got);
    for (size_t i = 0; i < got; ++i) out[i] = sc[i].second;
    return out;
}

static void test_selectivity_sweep(Metric m, Quantization qm) {
    const size_t N = 5000;
    const size_t nq = 25;
    const int D = 64;
    const int K = 10;
    auto data = make_vecs(N, D, 42);
    auto queries = make_vecs(nq, D, 99);

    Config cfg;
    cfg.dimension = D;
    cfg.metric = m;
    cfg.m = 24;
    cfg.ef_construction = 200;
    cfg.quantization = qm;
    Index idx(cfg);
    idx.build(data.data(), N);

    SearchConfig sc;
    sc.k = K;
    sc.ef = 128;

    const double sels[] = {0.0, 0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 0.90, 1.0};
    for (double sel : sels) {
        std::vector<uint8_t> allowed(N, 0);
        std::vector<uint64_t> mask((N + 63u) >> 6, 0ULL);
        std::mt19937_64 rng(static_cast<uint64_t>(sel * 100000.0) + 7);
        size_t s_cnt = 0;
        for (size_t i = 0; i < N; ++i) {
            if (sel == 1.0 || (sel > 0.0 && (rng() % 10000) < static_cast<uint64_t>(sel * 10000.0))) {
                allowed[i] = 1;
                mask[i >> 6] |= (1ULL << (i & 63u));
                ++s_cnt;
            }
        }
        const FilterView fv = FilterView::fromBitset(mask.data(), N, FilterScope::External);
        double recall_sum = 0.0;
        for (size_t qi = 0; qi < nq; ++qi) {
            const float* qp = queries.data() + qi * D;
            auto res = idx.searchFiltered(qp, fv, sc);
            if (s_cnt == 0) {
                assert(res.empty());
                continue;
            }
            const size_t expected_len = std::min<size_t>(K, s_cnt);
            assert(res.size() == expected_len);
            for (const auto& r : res) {
                assert(r.id < N);
                assert(allowed[r.id] == 1);
            }
            auto gt = exact_filtered_topk(data.data(), N, D, m, qp, allowed, K);
            std::unordered_set<uint32_t> gt_set(gt.begin(), gt.end());
            int hit = 0;
            for (const auto& r : res)
                if (gt_set.count(r.id)) ++hit;
            recall_sum += static_cast<double>(hit) / static_cast<double>(expected_len);
        }
        if (s_cnt > 0) {
            const double avg_recall = recall_sum / static_cast<double>(nq);
            const double min_req = (m == Metric::InnerProduct) ? 0.65 : 0.90;
            if (avg_recall < min_req) {
                std::fprintf(stderr, "FAIL metric=%d quant=%d sel=%.4f avg_recall=%.4f < %.4f\n", static_cast<int>(m),
                             static_cast<int>(qm), sel, avg_recall, min_req);
            }
            assert(avg_recall >= min_req);
        }
    }

    // Shared batch filtered search
    std::vector<uint64_t> mask10((N + 63u) >> 6, 0ULL);
    for (size_t i = 0; i < N; i += 10) mask10[i >> 6] |= (1ULL << (i & 63u));
    std::vector<uint32_t> batch_ids(nq * K, UINT32_MAX);
    std::vector<float> batch_dists(nq * K, 0.0f);
    idx.searchBatchFiltered(queries.data(), nq, FilterView::fromBitset(mask10.data(), N, FilterScope::External), sc,
                            batch_ids.data(), batch_dists.data());
    for (size_t i = 0; i < nq * K; ++i) {
        assert(batch_ids[i] < N);
        assert((batch_ids[i] % 10) == 0);
    }
}

static void test_declarative_ast_and_errors() {
    const size_t N = 2000;
    const int D = 32;
    auto data = make_vecs(N, D, 77);
    auto queries = make_vecs(10, D, 88);

    Config cfg;
    cfg.dimension = D;
    cfg.metric = Metric::L2;
    Index idx(cfg);
    idx.build(data.data(), N);

    for (uint32_t i = 0; i < N; ++i) {
        idx.setAttrInt(i, "cat", static_cast<int64_t>(i % 5));
        idx.setAttrDouble(i, "score", static_cast<double>(i) * 0.5);
        idx.setAttrString(i, "env", (i % 2 == 0) ? "prod" : "dev");
    }

    const Filter f = (Filter::eq("cat", int64_t{2}) && Filter::between("score", 100.0, 400.0)) &&
                     !Filter::eq("env", std::string("dev"));
    SearchConfig sc;
    sc.k = 10;
    sc.ef = 64;
    auto res = idx.searchFiltered(queries.data(), f, sc);
    assert(res.size() == 10);
    for (const auto& r : res) {
        assert((r.id % 5) == 2);
        assert((r.id % 2) == 0);
        assert(r.id * 0.5 >= 100.0 && r.id * 0.5 <= 400.0);
    }

    // Error handling: unknown field, NaN, lo > hi
    bool threw = false;
    try {
        (void)idx.searchFiltered(queries.data(), Filter::eq("missing", int64_t{1}), sc);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    threw = false;
    try {
        (void)idx.searchFiltered(queries.data(), Filter::between("score", 50.0, 10.0), sc);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    threw = false;
    try {
        (void)idx.searchFiltered(queries.data(), Filter::gt("score", std::numeric_limits<double>::quiet_NaN()), sc);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

static void test_binary_filtered() {
    const size_t N = 2000;
    const int D_BITS = 256;
    auto data = make_bin(N, D_BITS, 11);
    auto queries = make_bin(10, D_BITS, 22);

    Config cfg;
    cfg.dimension = D_BITS;
    cfg.metric = Metric::Hamming;
    Index idx(cfg);
    idx.buildBinary(data.data(), N);

    for (uint32_t i = 0; i < N; ++i) idx.setAttrInt(i, "grp", static_cast<int64_t>(i % 20));
    SearchConfig sc;
    sc.k = 10;
    sc.ef = 64;
    auto res = idx.searchBinaryFiltered(queries.data(), Filter::eq("grp", int64_t{7}), sc);
    assert(res.size() == 10);
    for (const auto& r : res) assert((r.id % 20) == 7);
}

static void test_csr_tag_index() {
    const size_t N = 4000;
    const int D = 64;
    auto data = make_vecs(N, D, 1337);

    Config cfg;
    cfg.dimension = D;
    cfg.metric = Metric::L2;
    cfg.m = 16;
    cfg.ef_construction = 100;
    cfg.quantization = Quantization::SQ4U;
    Index idx(cfg);
    idx.build(data.data(), N);

    // Assign tags: tag 0 = even IDs, tag 1 = IDs % 5 == 0, tag 2 = IDs < 200
    std::vector<uint64_t> doc_indptr(N + 1u, 0ULL);
    std::vector<uint32_t> doc_tags;
    for (size_t i = 0; i < N; ++i) {
        if (i % 2 == 0) doc_tags.push_back(0);
        if (i % 5 == 0) doc_tags.push_back(1);
        if (i < 200) doc_tags.push_back(2);
        doc_indptr[i + 1] = doc_tags.size();
    }
    idx.buildTags(doc_indptr.data(), doc_tags.data(), N, 3);

    // 4 queries:
    // q0: 1 tag (tag 0 -> even, 2000 docs)
    // q1: 2 tags (tag 0 & tag 1 -> %10==0, 400 docs)
    // q2: 2 tags (tag 1 & tag 2 -> %5==0 && <200, 40 docs)
    // q3: 0 tags (unfiltered)
    std::vector<float> q(4 * D);
    std::memcpy(q.data(), data.data(), 4 * D * sizeof(float));
    std::vector<uint64_t> q_indptr = {0, 1, 3, 5, 5};
    std::vector<uint32_t> q_tags = {0, 0, 1, 1, 2};
    const int k = 10;
    std::vector<uint32_t> out_ids(4 * k);
    SearchConfig sc;
    sc.k = k;
    sc.ef = 64;
    idx.searchBatchTags(q.data(), 4, q_indptr.data(), q_tags.data(), sc, out_ids.data());

    for (int j = 0; j < k; ++j) {
        assert(out_ids[0 * k + j] != UINT32_MAX && (out_ids[0 * k + j] % 2) == 0);
        assert(out_ids[1 * k + j] != UINT32_MAX && (out_ids[1 * k + j] % 10) == 0);
        assert(out_ids[2 * k + j] != UINT32_MAX && (out_ids[2 * k + j] % 5) == 0 && out_ids[2 * k + j] < 200);
    }
    assert(out_ids[0] == 0);
    assert(out_ids[3 * k + 0] == 3);
}

static void test_filtered_batch_mixed_tags_sorted_order() {
    const size_t N = 6000;
    const int D = 64;
    auto data = make_vecs(N, D, 2026);

    Config cfg;
    cfg.dimension = D;
    cfg.metric = Metric::L2;
    cfg.m = 16;
    cfg.ef_construction = 100;
    cfg.quantization = Quantization::SQ4U;
    Index idx(cfg);
    idx.build(data.data(), N);

    // 4 tags with different cardinalities (>= kTagExactThresh=1024 for subgraphs on tags 0, 1, 2):
    // tag 0: i % 2 == 0 (~3000)
    // tag 1: i % 3 == 0 (~2000)
    // tag 2: i % 5 == 0 (~1200)
    // tag 3: i % 20 == 0 (~300)
    std::vector<uint64_t> doc_indptr(N + 1u, 0ULL);
    std::vector<uint32_t> doc_tags;
    for (size_t i = 0; i < N; ++i) {
        if (i % 2 == 0) doc_tags.push_back(0);
        if (i % 3 == 0) doc_tags.push_back(1);
        if (i % 5 == 0) doc_tags.push_back(2);
        if (i % 20 == 0) doc_tags.push_back(3);
        doc_indptr[i + 1] = doc_tags.size();
    }
    idx.buildTags(doc_indptr.data(), doc_tags.data(), N, 4);

    const int nq = 48;
    const int k = 10;
    auto queries = make_vecs(static_cast<size_t>(nq), D, 9001);
    std::vector<uint64_t> q_indptr(static_cast<size_t>(nq) + 1u, 0ULL);
    std::vector<uint32_t> q_tags;
    for (int q = 0; q < nq; ++q) {
        switch (q % 5) {
        case 0:
            q_tags.push_back(0);
            break;
        case 1:
            q_tags.push_back(2);
            q_tags.push_back(0);
            break;
        case 2:
            q_tags.push_back(0);
            q_tags.push_back(1);
            q_tags.push_back(2);
            break;
        case 3:
            break; // 0-tag
        case 4:
            q_tags.push_back(1);
            q_tags.push_back(3);
            break;
        }
        q_indptr[static_cast<size_t>(q) + 1u] = q_tags.size();
    }

    SearchConfig sc;
    sc.k = k;
    sc.ef = 64;

    std::vector<uint32_t> batch_ids(static_cast<size_t>(nq) * k, UINT32_MAX);
    std::vector<float> batch_dists(static_cast<size_t>(nq) * k, -1.0f);
    idx.searchBatchTags(queries.data(), static_cast<size_t>(nq), q_indptr.data(), q_tags.data(), sc, batch_ids.data(),
                        batch_dists.data());

    std::vector<uint32_t> single_ids(static_cast<size_t>(k), UINT32_MAX);
    std::vector<float> single_dists(static_cast<size_t>(k), -1.0f);
    for (int q = 0; q < nq; ++q) {
        const uint64_t s = q_indptr[static_cast<size_t>(q)];
        const uint64_t e = q_indptr[static_cast<size_t>(q) + 1u];
        const uint64_t s_indptr[2] = {0ULL, e - s};
        idx.searchBatchTags(queries.data() + static_cast<size_t>(q) * D, 1, s_indptr,
                            (e > s) ? (q_tags.data() + s) : nullptr, sc, single_ids.data(), single_dists.data());
        for (int j = 0; j < k; ++j) {
            const uint32_t bid = batch_ids[static_cast<size_t>(q) * k + j];
            const float bdist = batch_dists[static_cast<size_t>(q) * k + j];
            assert(bid == single_ids[static_cast<size_t>(j)]);
            assert(std::fabs(bdist - single_dists[static_cast<size_t>(j)]) <= 1e-6f);
        }
    }
}

static void test_tag_subgraph_free_adj_and_nonheavy_packed() {
    const size_t N = 8000;
    const int D = 64;
    // Use integer values in [0, 255] to also exercise the raw_s8 exact rerank path.
    std::mt19937_64 rng(2027);
    std::uniform_int_distribution<int> u8_dist(0, 255);
    std::vector<float> data(N * static_cast<size_t>(D));
    for (auto& x : data) x = static_cast<float>(u8_dist(rng));

    Config cfg;
    cfg.dimension = D;
    cfg.metric = Metric::L2;
    cfg.m = 24;
    cfg.ef_construction = 100;
    cfg.quantization = Quantization::SQ4U;
    Index idx(cfg);
    idx.build(data.data(), N);

    // tag 0: ~6000 docs (>= 5000 -> TagSubGraph packed into sg_coloc, sg.adj freed)
    // tag 1: ~2000 docs (64 < cnt < 5000 -> small_packed_arena)
    // tag 2: ~5500 docs (5000 <= cnt < 32000 -> TagSubGraph, NON-heavy)
    std::vector<uint64_t> doc_indptr(N + 1u, 0ULL);
    std::vector<uint32_t> doc_tags;
    for (size_t i = 0; i < N; ++i) {
        if ((i % 4) != 0) doc_tags.push_back(0); // 6000 docs
        if ((i % 4) == 0) doc_tags.push_back(1); // 2000 docs
        if (i < 5500) doc_tags.push_back(2);     // 5500 docs
        doc_indptr[i + 1] = doc_tags.size();
    }
    idx.buildTags(doc_indptr.data(), doc_tags.data(), N, 3);

    const int nq = 24;
    const int k = 10;
    std::vector<float> queries(static_cast<size_t>(nq) * D);
    for (auto& x : queries) x = static_cast<float>(u8_dist(rng));

    // 1. TagSubGraph 1-tag (tag 0): batch vs single parity + high recall against brute force
    {
        std::vector<uint64_t> q_indptr(static_cast<size_t>(nq) + 1u);
        std::vector<uint32_t> q_tags(static_cast<size_t>(nq), 0u);
        for (int q = 0; q <= nq; ++q) q_indptr[static_cast<size_t>(q)] = static_cast<uint64_t>(q);

        SearchConfig sc;
        sc.k = k;
        sc.ef = 64;
        std::vector<uint32_t> b_ids(static_cast<size_t>(nq) * k, UINT32_MAX);
        std::vector<float> b_dists(static_cast<size_t>(nq) * k, -1.0f);
        idx.searchBatchTags(queries.data(), static_cast<size_t>(nq), q_indptr.data(), q_tags.data(), sc, b_ids.data(),
                            b_dists.data());

        std::vector<uint8_t> allow0(N, 0);
        for (size_t i = 0; i < N; ++i) allow0[i] = ((i % 4) != 0) ? 1 : 0;

        double recall_sum = 0.0;
        for (int q = 0; q < nq; ++q) {
            const float* qp = queries.data() + static_cast<size_t>(q) * D;
            const uint64_t sp[2] = {0ULL, 1ULL};
            const uint32_t st[1] = {0u};
            std::vector<uint32_t> s_ids(k, UINT32_MAX);
            std::vector<float> s_dists(k, -1.0f);
            idx.searchBatchTags(qp, 1, sp, st, sc, s_ids.data(), s_dists.data());

            auto gt = exact_filtered_topk(data.data(), N, D, Metric::L2, qp, allow0, k);
            std::unordered_set<uint32_t> gt_set(gt.begin(), gt.end());
            int hit = 0;
            for (int j = 0; j < k; ++j) {
                assert(b_ids[static_cast<size_t>(q) * k + j] == s_ids[static_cast<size_t>(j)]);
                assert(std::fabs(b_dists[static_cast<size_t>(q) * k + j] - s_dists[static_cast<size_t>(j)]) <= 1e-4f);
                assert(allow0[s_ids[static_cast<size_t>(j)]] == 1);
                if (gt_set.count(s_ids[static_cast<size_t>(j)])) ++hit;
            }
            recall_sum += static_cast<double>(hit) / static_cast<double>(k);
        }
        const double avg_r = recall_sum / static_cast<double>(nq);
        std::printf("[test_tag_subgraph_free_adj] ef=64 avg_r=%.4f\n", avg_r);
        assert(avg_r >= 0.75);
    }

    // 2. 2-tag non-heavy packed scan (tag 1: 2000 docs in small_packed_arena, tag 2: 5500 docs non-heavy)
    {
        std::vector<uint8_t> allow12(N, 0);
        for (size_t i = 0; i < N; ++i) allow12[i] = ((i % 4) == 0 && i < 5500) ? 1 : 0;

        for (int ef : {16, 64}) {
            SearchConfig sc;
            sc.k = k;
            sc.ef = ef;
            double recall_sum = 0.0;
            for (int q = 0; q < nq; ++q) {
                const float* qp = queries.data() + static_cast<size_t>(q) * D;
                const uint64_t sp[2] = {0ULL, 2ULL};
                const uint32_t st[2] = {1u, 2u};
                std::vector<uint32_t> out_ids(k, UINT32_MAX);
                std::vector<float> out_dists(k, -1.0f);
                idx.searchBatchTags(qp, 1, sp, st, sc, out_ids.data(), out_dists.data());

                auto gt = exact_filtered_topk(data.data(), N, D, Metric::L2, qp, allow12, k);
                std::unordered_set<uint32_t> gt_set(gt.begin(), gt.end());
                int hit = 0;
                for (int j = 0; j < k; ++j) {
                    const uint32_t id = out_ids[static_cast<size_t>(j)];
                    assert(id < N && allow12[id] == 1);
                    // Verify exact L2 distance matches brute force (validates raw_s8 exact rerank).
                    float d2 = 0.0f;
                    const float* bp = data.data() + static_cast<size_t>(id) * D;
                    for (int d = 0; d < D; ++d) {
                        const float diff = qp[d] - bp[d];
                        d2 += diff * diff;
                    }
                    assert(std::fabs(out_dists[static_cast<size_t>(j)] - d2) <= 1e-3f);
                    if (gt_set.count(id)) ++hit;
                }
                recall_sum += static_cast<double>(hit) / static_cast<double>(k);
            }
            const double avg_r = recall_sum / static_cast<double>(nq);
            std::printf("[test_nonheavy_packed_2tag] ef=%d avg_r=%.4f\n", ef, avg_r);
            const double min_req = (ef <= 32) ? 0.95 : 0.99;
            assert(avg_r >= min_req);
        }
    }
}

static void test_zero_rerank_skip_global_and_tight_coloc() {
    // 1. Tight sg_coloc STRIDE=32 (pca_dim=64, M=23 -> adj_raw=96B + 32B = exact 128B [2 CL]),
    //    plus rerank_n < 0 (true zero-rerank) across ALL filtered paths.
    // Generate clustered vectors spanning a 48D subspace inside D=128 (realistic embedding spectrum
    // so pca_dim=64 STRIDE=32 preserves nearly all variance and achieves high recall).
    const size_t N = 8000;
    const int D = 128;
    const int K = 10;
    const int nq = 24;
    const int kSub = 48;
    const int nCent = 32;
    std::mt19937_64 rng(2028);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> basis(static_cast<size_t>(kSub) * D);
    for (auto& x : basis) x = nd(rng) * (1.0f / std::sqrt(static_cast<float>(D)));
    std::vector<float> cents(static_cast<size_t>(nCent) * kSub);
    for (auto& x : cents) x = nd(rng) * 30.0f;
    auto make_clustered = [&](size_t cnt) {
        std::vector<float> out(cnt * static_cast<size_t>(D), 0.0f);
        std::uniform_int_distribution<int> cdist(0, nCent - 1);
        for (size_t i = 0; i < cnt; ++i) {
            const int c = cdist(rng);
            float coeff[kSub];
            for (int r = 0; r < kSub; ++r) coeff[r] = cents[static_cast<size_t>(c) * kSub + r] + nd(rng) * 8.0f;
            float* dst = out.data() + i * static_cast<size_t>(D);
            for (int d = 0; d < D; ++d) {
                float v = 128.0f + nd(rng) * 1.5f;
                for (int r = 0; r < kSub; ++r) v += coeff[r] * basis[static_cast<size_t>(r) * D + d];
                dst[d] = std::round(std::clamp(v, 0.0f, 255.0f));
            }
        }
        return out;
    };
    std::vector<float> data = make_clustered(N);
    std::vector<float> queries = make_clustered(static_cast<size_t>(nq));

    // tag 0: 6000 docs (TagSubGraph, M=23 -> tight 128B coloc with STRIDE=32)
    // tag 1: 2000 docs (small_packed_arena)
    // tag 2: 5500 docs (TagSubGraph, non-heavy)
    // tag 3: 5200 docs (TagSubGraph, overlaps tag 0 -> 2-tag subgraph)
    // tag 4:  300 docs (small_packed_arena -> also exercises FilteredScan for IdList)
    // tag 5: 5050 docs (TagSubGraph, rare intersection with tag 6 -> est_inter <= 2048!)
    // tag 6: 5050 docs (TagSubGraph, rare intersection with tag 5 -> ~100 docs!)
    std::vector<uint64_t> doc_indptr(N + 1u, 0ULL);
    std::vector<uint32_t> doc_tags;
    for (size_t i = 0; i < N; ++i) {
        if ((i % 4) != 0) doc_tags.push_back(0);
        if ((i % 4) == 0) doc_tags.push_back(1);
        if (i < 5500) doc_tags.push_back(2);
        if (i >= 1000 && i < 6200) doc_tags.push_back(3);
        if (i < 300) doc_tags.push_back(4);
        if (i < 5050) doc_tags.push_back(5);
        if (i >= 2950) doc_tags.push_back(6);
        doc_indptr[i + 1] = doc_tags.size();
    }

    auto verify_zero_rerank_and_parity = [&](const Index& idx, const char* label, bool has_global) {
        auto check_tag_case = [&](const std::vector<uint32_t>& tags, const std::vector<uint8_t>& allow,
                                  const char* case_name, bool check_interleaved) {
            SearchConfig sc_rr;
            sc_rr.k = K;
            sc_rr.ef = 64;
            sc_rr.advanced.rerank_n = -1;

            SearchConfig sc_auto;
            sc_auto.k = K;
            sc_auto.ef = 64;
            sc_auto.advanced.rerank_n = 0;

            std::vector<uint64_t> q_indptr(static_cast<size_t>(nq) + 1u, 0ULL);
            std::vector<uint32_t> q_tags;
            for (int q = 0; q < nq; ++q) {
                for (uint32_t t : tags) q_tags.push_back(t);
                q_indptr[static_cast<size_t>(q) + 1u] = q_tags.size();
            }

            std::vector<uint32_t> b_ids(static_cast<size_t>(nq) * K, UINT32_MAX);
            std::vector<float> b_dists(static_cast<size_t>(nq) * K, -1.0f);
            idx.searchBatchTags(queries.data(), static_cast<size_t>(nq), q_indptr.data(),
                                q_tags.empty() ? nullptr : q_tags.data(), sc_rr, b_ids.data(), b_dists.data());

            double r_zero = 0.0;
            double r_auto = 0.0;
            int exact_match_cnt = 0;
            for (int q = 0; q < nq; ++q) {
                const float* qp = queries.data() + static_cast<size_t>(q) * D;
                const uint64_t sp[2] = {0ULL, static_cast<uint64_t>(tags.size())};
                std::vector<uint32_t> s_ids(K, UINT32_MAX), a_ids(K, UINT32_MAX);
                std::vector<float> s_dists(K, -1.0f), a_dists(K, -1.0f);
                idx.searchBatchTags(qp, 1, sp, tags.empty() ? nullptr : tags.data(), sc_rr, s_ids.data(),
                                    s_dists.data());
                idx.searchBatchTags(qp, 1, sp, tags.empty() ? nullptr : tags.data(), sc_auto, a_ids.data(),
                                    a_dists.data());

                auto gt = exact_filtered_topk(data.data(), N, D, Metric::L2, qp, allow, K);
                std::unordered_set<uint32_t> gt_set(gt.begin(), gt.end());
                int hit_z = 0, hit_a = 0;
                for (int j = 0; j < K; ++j) {
                    const uint32_t id = s_ids[static_cast<size_t>(j)];
                    const float dist = s_dists[static_cast<size_t>(j)];
                    assert(id < N && allow[id] == 1);
                    assert(std::isfinite(dist));
                    if (j > 0) assert(dist >= s_dists[static_cast<size_t>(j - 1)] - 1e-6f);
                    if (check_interleaved) {
                        assert(b_ids[static_cast<size_t>(q) * K + j] == id);
                        assert(std::fabs(b_dists[static_cast<size_t>(q) * K + j] - dist) <= 1e-4f);
                    }
                    if (gt_set.count(id)) ++hit_z;
                    if (gt_set.count(a_ids[static_cast<size_t>(j)])) ++hit_a;

                    // Count whether emitted distance equals exact fp32 L2^2 (zero-rerank uses SQ4U L2^2 approx)
                    float d2 = 0.0f;
                    const float* bp = data.data() + static_cast<size_t>(id) * D;
                    for (int d = 0; d < D; ++d) {
                        const float diff = qp[d] - bp[d];
                        d2 += diff * diff;
                    }
                    if (std::fabs(dist - d2) <= 1e-2f) ++exact_match_cnt;
                    // Auto rerank (rerank_n=0) must emit exact distances.
                    float a_d2 = 0.0f;
                    const float* abp = data.data() + static_cast<size_t>(a_ids[static_cast<size_t>(j)]) * D;
                    for (int d = 0; d < D; ++d) {
                        const float diff = qp[d] - abp[d];
                        a_d2 += diff * diff;
                    }
                    assert(std::fabs(a_dists[static_cast<size_t>(j)] - a_d2) <= 1e-2f);
                }
                r_zero += static_cast<double>(hit_z) / K;
                r_auto += static_cast<double>(hit_a) / K;
            }
            const double avg_z = r_zero / nq;
            const double avg_a = r_auto / nq;
            std::printf("[%s/%s] rr=-1 avg_r=%.4f rr=0 avg_r=%.4f exact_dist_hits=%d/%d\n", label, case_name, avg_z,
                        avg_a, exact_match_cnt, nq * K);
            assert(avg_z >= 0.50);
            assert(avg_a >= 0.75);
            // Zero-rerank emits quantized SQ4U distances, not exact L2^2 distances.
            assert(exact_match_cnt < (nq * K) / 4);
        };

        std::vector<uint8_t> allow_all(N, 1), allow0(N, 0), allow1(N, 0), allow03(N, 0), allow12(N, 0), allow56(N, 0);
        for (size_t i = 0; i < N; ++i) {
            allow0[i] = ((i % 4) != 0) ? 1 : 0;
            allow1[i] = ((i % 4) == 0) ? 1 : 0;
            allow03[i] = (((i % 4) != 0) && i >= 1000 && i < 6200) ? 1 : 0;
            allow12[i] = (((i % 4) == 0) && i < 5500) ? 1 : 0;
            allow56[i] = (i >= 2950 && i < 5050) ? 1 : 0;
        }
        check_tag_case({0u}, allow0, "1tag_sg", true);
        check_tag_case({1u}, allow1, "1tag_packed", false);
        check_tag_case({0u, 3u}, allow03, "2tag_sg", true);
        check_tag_case({1u, 2u}, allow12, "2tag_packed", false);
        check_tag_case({5u, 6u}, allow56, "2tag_rare", false);

        // 0-tag query: must return valid exact/approx results without crashing even on skip_global_graph=True.
        {
            SearchConfig sc0;
            sc0.k = K;
            sc0.ef = 64;
            sc0.advanced.rerank_n = 0;
            std::vector<uint64_t> q0_indptr = {0ULL, 0ULL};
            double r0 = 0.0;
            for (int q = 0; q < nq; ++q) {
                const float* qp = queries.data() + static_cast<size_t>(q) * D;
                std::vector<uint32_t> o_ids(K, UINT32_MAX);
                std::vector<float> o_dists(K, -1.0f);
                idx.searchBatchTags(qp, 1, q0_indptr.data(), nullptr, sc0, o_ids.data(), o_dists.data());
                auto gt = exact_filtered_topk(data.data(), N, D, Metric::L2, qp, allow_all, K);
                std::unordered_set<uint32_t> gt_set(gt.begin(), gt.end());
                int hit = 0;
                for (int j = 0; j < K; ++j) {
                    assert(o_ids[static_cast<size_t>(j)] < N);
                    if (gt_set.count(o_ids[static_cast<size_t>(j)])) ++hit;
                }
                r0 += static_cast<double>(hit) / K;
            }
            std::printf("[%s/0tag] avg_r=%.4f\n", label, r0 / nq);
            assert(r0 / nq >= (has_global ? 0.50 : 0.70));
        }

        // FilterView IdList (FilteredScan SQ4U path, n_ids=300 > 64) with rerank_n=-1 vs 0
        {
            std::vector<uint32_t> id_list;
            std::vector<uint8_t> allow_id(N, 0);
            for (uint32_t i = 0; i < 300; ++i) {
                id_list.push_back(i);
                allow_id[i] = 1;
            }
            const FilterView fv = FilterView::fromIds(id_list.data(), id_list.size(), FilterScope::External);
            SearchConfig sc_rr;
            sc_rr.k = K;
            sc_rr.ef = 64;
            sc_rr.advanced.rerank_n = -1;
            int exact_hits = 0;
            double recall = 0.0;
            for (int q = 0; q < nq; ++q) {
                const float* qp = queries.data() + static_cast<size_t>(q) * D;
                auto res = idx.searchFiltered(qp, fv, sc_rr);
                assert(res.size() == static_cast<size_t>(K));
                auto gt = exact_filtered_topk(data.data(), N, D, Metric::L2, qp, allow_id, K);
                std::unordered_set<uint32_t> gt_set(gt.begin(), gt.end());
                for (const auto& r : res) {
                    assert(r.id < N && allow_id[r.id] == 1);
                    if (gt_set.count(r.id)) ++recall;
                    float d2 = 0.0f;
                    const float* bp = data.data() + static_cast<size_t>(r.id) * D;
                    for (int d = 0; d < D; ++d) {
                        const float diff = qp[d] - bp[d];
                        d2 += diff * diff;
                    }
                    if (std::fabs(r.distance - d2) <= 1e-2f) ++exact_hits;
                }
            }
            recall /= static_cast<double>(nq * K);
            std::printf("[%s/filtered_scan_rr-1] avg_r=%.4f exact_dist_hits=%d/%d\n", label, recall, exact_hits,
                        nq * K);
            assert(recall >= 0.50);
            assert(exact_hits < (nq * K) / 4);
        }

        // FilterView Bitmask (TwoHopGraph sel=0.25 and InlineGraph sel=0.80) with rerank_n=-1
        for (double sel : {0.25, 0.80}) {
            std::vector<uint8_t> allow_b(N, 0);
            std::vector<uint64_t> mask((N + 63u) >> 6, 0ULL);
            for (size_t i = 0; i < N; ++i) {
                if ((i % 100) < static_cast<size_t>(sel * 100.0)) {
                    allow_b[i] = 1;
                    mask[i >> 6] |= (1ULL << (i & 63u));
                }
            }
            const FilterView fv = FilterView::fromBitset(mask.data(), N, FilterScope::External);
            SearchConfig sc_rr;
            sc_rr.k = K;
            sc_rr.ef = 64;
            sc_rr.advanced.rerank_n = -1;
            double recall = 0.0;
            int exact_hits = 0;
            for (int q = 0; q < nq; ++q) {
                const float* qp = queries.data() + static_cast<size_t>(q) * D;
                auto res = idx.searchFiltered(qp, fv, sc_rr);
                assert(res.size() == static_cast<size_t>(K));
                auto gt = exact_filtered_topk(data.data(), N, D, Metric::L2, qp, allow_b, K);
                std::unordered_set<uint32_t> gt_set(gt.begin(), gt.end());
                for (const auto& r : res) {
                    assert(r.id < N && allow_b[r.id] == 1);
                    if (gt_set.count(r.id)) ++recall;
                    float d2 = 0.0f;
                    const float* bp = data.data() + static_cast<size_t>(r.id) * D;
                    for (int d = 0; d < D; ++d) {
                        const float diff = qp[d] - bp[d];
                        d2 += diff * diff;
                    }
                    if (std::fabs(r.distance - d2) <= 1e-2f) ++exact_hits;
                }
            }
            recall /= static_cast<double>(nq * K);
            std::printf("[%s/bitset_sel%.2f_rr-1] avg_r=%.4f exact_dist_hits=%d/%d\n", label, sel, recall, exact_hits,
                        nq * K);
            assert(recall >= 0.50);
            assert(exact_hits < (nq * K) / 4);
        }
    };

    // (a)+(c): Global graph + pca_dim=64 (STRIDE=32 tight sg_coloc packing)
    {
        Config cfg;
        cfg.dimension = D;
        cfg.metric = Metric::L2;
        cfg.m = 24;
        cfg.ef_construction = 100;
        cfg.quantization = Quantization::SQ4U;
        cfg.advanced.pca_dim = 64;
        Index idx(cfg);
        idx.build(data.data(), N);
        idx.buildTags(doc_indptr.data(), doc_tags.data(), N, 7);
        verify_zero_rerank_and_parity(idx, "pca64_tight_coloc", true);
    }

    // (b): skip_global_graph=True + pca_dim=64 (STRIDE=32) + 0-tag / 1-tag / 2-tag / FilterView
    {
        Config cfg;
        cfg.dimension = D;
        cfg.metric = Metric::L2;
        cfg.m = 24;
        cfg.ef_construction = 100;
        cfg.quantization = Quantization::SQ4U;
        cfg.advanced.pca_dim = 64;
        cfg.advanced.skip_global_graph = true;
        Index idx(cfg);
        idx.build(data.data(), N);
        idx.buildTags(doc_indptr.data(), doc_tags.data(), N, 7);
        verify_zero_rerank_and_parity(idx, "skip_global_pca64", false);
    }
}

int main() {
    test_selectivity_sweep(Metric::L2, Quantization::SQ4U);
    test_selectivity_sweep(Metric::Cosine, Quantization::SQ4U);
    test_selectivity_sweep(Metric::InnerProduct, Quantization::PerDimSQ8);
    test_selectivity_sweep(Metric::L2, Quantization::FP16);
    test_selectivity_sweep(Metric::L2, Quantization::RaBitQ1);
    test_selectivity_sweep(Metric::L2, Quantization::RaBitQ4);
    test_declarative_ast_and_errors();
    test_binary_filtered();
    test_csr_tag_index();
    test_filtered_batch_mixed_tags_sorted_order();
    test_tag_subgraph_free_adj_and_nonheavy_packed();
    test_zero_rerank_skip_global_and_tight_coloc();
    std::printf("test_filtered_search: ALL PASSED\n");
    return 0;
}
