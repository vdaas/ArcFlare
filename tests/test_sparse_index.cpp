// tests/test_sparse_index.cpp
// Comprehensive tests + benchmark for ArcFlare::SparseIndex.
#include "arcflare/SparseIndex.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace ArcFlare;

static int g_fail = 0;
#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            ++g_fail;                                                                                                  \
            std::fprintf(stderr, "  CHECK failed %s:%d: %s -- ", __FILE__, __LINE__, #cond);                           \
            std::fprintf(stderr, __VA_ARGS__);                                                                         \
            std::fprintf(stderr, "\n");                                                                                \
            return;                                                                                                    \
        }                                                                                                              \
    } while (0)

struct SparseCsr {
    std::vector<uint64_t> off{0};
    std::vector<uint32_t> idx;
    std::vector<float> val;
    uint32_t n() const { return static_cast<uint32_t>(off.size() - 1); }
};

static SparseCsr genZipfSparse(uint32_t n, uint32_t vocab, uint32_t min_nnz, uint32_t max_nnz, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<uint32_t> len_dist(min_nnz, max_nnz);
    std::uniform_real_distribution<float> u01(0.001f, 1.0f);
    std::uniform_real_distribution<float> w_dist(0.05f, 3.0f);

    SparseCsr csr;
    csr.off.reserve(static_cast<size_t>(n) + 1);
    std::vector<uint32_t> row_idx;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t len = len_dist(rng);
        row_idx.clear();
        while (row_idx.size() < len) {
            // Zipf-like skewed term sampling: u^2 * vocab concentrates mass on lower term ids
            const float u = u01(rng);
            const uint32_t tid = std::min(vocab - 1, static_cast<uint32_t>(u * u * static_cast<float>(vocab)));
            if (std::find(row_idx.begin(), row_idx.end(), tid) == row_idx.end()) {
                row_idx.push_back(tid);
            }
        }
        std::sort(row_idx.begin(), row_idx.end());
        for (uint32_t tid : row_idx) {
            csr.idx.push_back(tid);
            csr.val.push_back(w_dist(rng));
        }
        csr.off.push_back(csr.idx.size());
    }
    return csr;
}

static float exactDot(const SparseCsr& db, uint32_t doc, const uint32_t* qi, const float* qv, uint32_t ql) {
    const uint64_t beg = db.off[doc];
    const uint64_t end = db.off[doc + 1];
    uint64_t i = beg;
    uint32_t j = 0;
    float s = 0.0f;
    while (i < end && j < ql) {
        if (db.idx[i] == qi[j]) {
            s += db.val[i] * qv[j];
            ++i;
            ++j;
        } else if (db.idx[i] < qi[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return s;
}

static void test_empty_and_edges() {
    // Empty index
    {
        SparseIndex idx;
        uint64_t off[1] = {0};
        idx.build(off, nullptr, nullptr, 0);
        CHECK(idx.size() == 0, "empty size");
        CHECK(idx.dim() == 0, "empty dim");
        uint32_t ids[4] = {};
        float sc[4] = {};
        uint32_t q_i[1] = {1};
        float q_v[1] = {1.0f};
        CHECK(idx.search(q_i, q_v, 1, 4, {}, ids, sc) == 0, "search on empty index");
    }

    // Empty rows + empty query
    {
        SparseIndex idx;
        uint64_t off[5] = {0, 0, 2, 2, 4};
        uint32_t ind[4] = {10, 5, 100, 100}; // unsorted + duplicate!
        float val[4] = {1.5f, 2.0f, 1.0f, 2.5f};
        idx.build(off, ind, val, 4);
        CHECK(idx.size() == 4, "size 4");
        CHECK(idx.dim() == 101, "dim 101");

        uint32_t ids[4] = {};
        float sc[4] = {};
        // Empty query returns min(k, n) results with 0.0f
        const uint32_t got0 = idx.search(nullptr, nullptr, 0, 4, {}, ids, sc);
        CHECK(got0 == 4, "empty query got=%u", got0);
        for (uint32_t i = 0; i < got0; ++i) CHECK(sc[i] == 0.0f, "empty query score");

        // Unsorted + duplicate query terms
        uint32_t qi[3] = {100, 5, 100};
        float qv[3] = {1.0f, 3.0f, 1.0f}; // term 100 -> 2.0, term 5 -> 3.0
        const uint32_t got1 = idx.search(qi, qv, 3, 2, {}, ids, sc);
        CHECK(got1 == 2, "got1=%u", got1);
        // doc 3 has term 100 (3.5) -> dot = 7.0; doc 1 has term 5 (2.0) -> dot = 6.0
        CHECK(ids[0] == 3 && std::fabs(sc[0] - 7.0f) < 1e-4f, "top1 id=%u sc=%.4f", ids[0], sc[0]);
        CHECK(ids[1] == 1 && std::fabs(sc[1] - 6.0f) < 1e-4f, "top2 id=%u sc=%.4f", ids[1], sc[1]);
    }

    // Large sparse term ids (> flat vocab limit)
    {
        SparseIndex idx;
        uint64_t off[3] = {0, 1, 2};
        uint32_t ind[2] = {5000000u, 9000000u};
        float val[2] = {2.0f, 4.0f};
        idx.build(off, ind, val, 2);
        uint32_t qi[1] = {9000000u};
        float qv[1] = {3.0f};
        uint32_t ids[2] = {};
        float sc[2] = {};
        const uint32_t got = idx.search(qi, qv, 1, 2, {}, ids, sc);
        CHECK(got == 2, "large vocab got");
        CHECK(ids[0] == 1 && std::fabs(sc[0] - 12.0f) < 1e-4f, "large vocab top1");
    }
}

static void test_recall_and_batch_and_io() {
    const uint32_t n = 12000;
    const uint32_t nq = 200;
    const uint32_t vocab = 30000;
    const uint32_t k = 10;

    SparseCsr db = genZipfSparse(n, vocab, 15, 60, 101);
    SparseCsr qs = genZipfSparse(nq, vocab, 8, 25, 202);

    SparseIndexParams p;
    p.block_size = 2048;
    SparseIndex idx(p);
    idx.build(db.off.data(), db.idx.data(), db.val.data(), n, 4);
    CHECK(idx.size() == n, "build size");

    // Exact ground truth
    std::vector<std::vector<uint32_t>> gt_ids(nq);
    std::vector<std::vector<float>> gt_scores(nq);
    for (uint32_t q = 0; q < nq; ++q) {
        const uint64_t qb = qs.off[q];
        const uint32_t ql = static_cast<uint32_t>(qs.off[q + 1] - qb);
        std::vector<std::pair<float, uint32_t>> all(n);
        for (uint32_t d = 0; d < n; ++d) {
            all[d] = {exactDot(db, d, qs.idx.data() + qb, qs.val.data() + qb, ql), d};
        }
        std::partial_sort(all.begin(), all.begin() + k, all.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        gt_ids[q].resize(k);
        gt_scores[q].resize(k);
        for (uint32_t i = 0; i < k; ++i) {
            gt_ids[q][i] = all[i].second;
            gt_scores[q][i] = all[i].first;
        }
    }

    auto eval_recall = [&](const std::vector<uint32_t>& pred_ids) -> double {
        uint64_t hits = 0;
        for (uint32_t q = 0; q < nq; ++q) {
            for (uint32_t i = 0; i < k; ++i) {
                const uint32_t pid = pred_ids[static_cast<size_t>(q) * k + i];
                for (uint32_t j = 0; j < k; ++j) {
                    if (pid == gt_ids[q][j]) {
                        ++hits;
                        break;
                    }
                }
            }
        }
        return static_cast<double>(hits) / static_cast<double>(nq * k);
    };

    // Single-query search (default exact bound)
    SparseSearchParams sp;
    sp.rerank = 64;
    std::vector<uint32_t> single_ids(static_cast<size_t>(nq) * k);
    std::vector<float> single_sc(static_cast<size_t>(nq) * k);
    for (uint32_t q = 0; q < nq; ++q) {
        const uint64_t qb = qs.off[q];
        const uint32_t ql = static_cast<uint32_t>(qs.off[q + 1] - qb);
        idx.search(qs.idx.data() + qb, qs.val.data() + qb, ql, k, sp, single_ids.data() + static_cast<size_t>(q) * k,
                   single_sc.data() + static_cast<size_t>(q) * k);
    }
    const double r_single = eval_recall(single_ids);
    std::printf("[test_sparse_index] single recall@%u = %.4f\n", k, r_single);
    CHECK(r_single >= 0.99, "single recall too low: %.4f", r_single);

    // Batch search with OpenMP
    std::vector<uint32_t> batch_ids(static_cast<size_t>(nq) * k);
    std::vector<float> batch_sc(static_cast<size_t>(nq) * k);
    idx.searchBatch(qs.off.data(), qs.idx.data(), qs.val.data(), nq, k, sp, 4, batch_ids.data(), batch_sc.data());
    CHECK(batch_ids == single_ids, "batch ids mismatch single");

    // Approximate search with query-term pruning + block-max relaxation
    SparseSearchParams sp_fast;
    sp_fast.query_mass_ratio = 0.90f;
    sp_fast.heap_relax = 0.85f;
    sp_fast.rerank = 48;
    std::vector<uint32_t> fast_ids(static_cast<size_t>(nq) * k);
    std::vector<float> fast_sc(static_cast<size_t>(nq) * k);
    idx.searchBatch(qs.off.data(), qs.idx.data(), qs.val.data(), nq, k, sp_fast, 4, fast_ids.data(), fast_sc.data());
    const double r_fast = eval_recall(fast_ids);
    std::printf("[test_sparse_index] pruned+relaxed recall@%u = %.4f\n", k, r_fast);
    CHECK(r_fast >= 0.95, "fast recall < 0.95: %.4f", r_fast);

    // Save & Load roundtrip
    const std::string dir = "/tmp/arcflare_test_sparse_index";
    std::filesystem::remove_all(dir);
    idx.save(dir);
    SparseIndex idx2;
    idx2.load(dir);
    CHECK(idx2.size() == idx.size() && idx2.dim() == idx.dim(), "loaded metadata mismatch");
    std::vector<uint32_t> load_ids(static_cast<size_t>(nq) * k);
    std::vector<float> load_sc(static_cast<size_t>(nq) * k);
    idx2.searchBatch(qs.off.data(), qs.idx.data(), qs.val.data(), nq, k, sp, 4, load_ids.data(), load_sc.data());
    CHECK(load_ids == single_ids, "loaded search mismatch");

    // Corruption check
    {
        std::filesystem::path bin = std::filesystem::path(dir) / "sparseindex.bin";
        std::fstream f(bin, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(0);
        char bad[4] = {'B', 'A', 'D', '!'};
        f.write(bad, 4);
        f.close();
        bool threw = false;
        try {
            SparseIndex bad_idx;
            bad_idx.load(dir);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw, "corrupted file did not throw");
    }
    std::filesystem::remove_all(dir);
}

static void test_reordering_and_u16_bounds() {
    // 1. Small block_size=64 with dominant-term clustering + save/load roundtrip + negative fallback
    {
        const uint32_t n = 512;
        const uint32_t vocab = 64;
        const uint32_t k = 10;
        SparseCsr db = genZipfSparse(n, vocab, 4, 16, 4242);
        SparseCsr qs = genZipfSparse(32, vocab, 3, 10, 5353);

        SparseIndexParams p;
        p.block_size = 64;
        SparseIndex idx(p);
        idx.build(db.off.data(), db.idx.data(), db.val.data(), n, 2);

        SparseSearchParams sp{1.0f, 1.0f, 64};
        std::vector<uint32_t> ids1(32 * k), ids2(32 * k);
        std::vector<float> sc1(32 * k), sc2(32 * k);
        idx.searchBatch(qs.off.data(), qs.idx.data(), qs.val.data(), 32, k, sp, 2, ids1.data(), sc1.data());

        // Verify exact top-1 against brute force for every query
        for (uint32_t q = 0; q < 32; ++q) {
            const uint64_t qb = qs.off[q];
            const uint32_t ql = static_cast<uint32_t>(qs.off[q + 1] - qb);
            float best_sc = -1.0f;
            uint32_t best_id = 0;
            for (uint32_t d = 0; d < n; ++d) {
                const float s = exactDot(db, d, qs.idx.data() + qb, qs.val.data() + qb, ql);
                if (s > best_sc || (s == best_sc && d < best_id)) {
                    best_sc = s;
                    best_id = d;
                }
            }
            CHECK(ids1[q * k] == best_id && std::fabs(sc1[q * k] - best_sc) < 1e-4f,
                  "block64 top1 mismatch q=%u got=(%u,%.4f) exp=(%u,%.4f)", q, ids1[q * k], sc1[q * k], best_id,
                  best_sc);
        }

        const std::string dir = "/tmp/arcflare_test_sparse_reorder";
        std::filesystem::remove_all(dir);
        idx.save(dir);
        SparseIndex idx2;
        idx2.load(dir);
        idx2.searchBatch(qs.off.data(), qs.idx.data(), qs.val.data(), 32, k, sp, 2, ids2.data(), sc2.data());
        CHECK(ids1 == ids2, "reordered save/load mismatch");
        std::filesystem::remove_all(dir);
    }

    // 2. Large query (> 200 terms) fallback & u16 no-overflow stress test (150 terms, huge weights)
    {
        const uint32_t n = 128;
        const uint32_t vocab = 250;
        SparseCsr db = genZipfSparse(n, vocab, 150, 220, 9191);
        std::vector<uint32_t> q_idx(220);
        std::vector<float> q_val(220, 100.0f);
        std::iota(q_idx.begin(), q_idx.end(), 0u);

        SparseIndexParams p;
        p.block_size = 64;
        SparseIndex idx(p);
        idx.build(db.off.data(), db.idx.data(), db.val.data(), n, 2);

        uint32_t ids[5] = {};
        float sc[5] = {};
        // 150-term query (u16 path)
        idx.search(q_idx.data(), q_val.data(), 150, 5, {1.0f, 1.0f, 32}, ids, sc);
        float best_150 = -1.0f;
        uint32_t best_id_150 = 0;
        for (uint32_t d = 0; d < n; ++d) {
            const float s = exactDot(db, d, q_idx.data(), q_val.data(), 150);
            if (s > best_150) {
                best_150 = s;
                best_id_150 = d;
            }
        }
        CHECK(ids[0] == best_id_150 && std::fabs(sc[0] - best_150) < 1e-1f, "u16 150-term top1 mismatch");

        // 220-term query (float fallback path)
        idx.search(q_idx.data(), q_val.data(), 220, 5, {1.0f, 1.0f, 32}, ids, sc);
        float best_220 = -1.0f;
        uint32_t best_id_220 = 0;
        for (uint32_t d = 0; d < n; ++d) {
            const float s = exactDot(db, d, q_idx.data(), q_val.data(), 220);
            if (s > best_220) {
                best_220 = s;
                best_id_220 = d;
            }
        }
        CHECK(ids[0] == best_id_220 && std::fabs(sc[0] - best_220) < 1e-1f, "float fallback 220-term top1 mismatch");
    }
}

static void run_benchmark() {
    const uint32_t n = 50000;
    const uint32_t nq = 1000;
    const uint32_t vocab = 30522;
    const uint32_t k = 10;

    SparseCsr db = genZipfSparse(n, vocab, 20, 80, 777);
    SparseCsr qs = genZipfSparse(nq, vocab, 10, 30, 888);

    SparseIndexParams p;
    p.block_size = 4096;
    SparseIndex idx(p);
    const auto tb0 = std::chrono::steady_clock::now();
    idx.build(db.off.data(), db.idx.data(), db.val.data(), n, 8);
    const auto tb1 = std::chrono::steady_clock::now();
    const double build_s = std::chrono::duration<double>(tb1 - tb0).count();

    // Ground truth on first 200 queries for recall check
    const uint32_t n_eval = 200;
    std::vector<std::vector<uint32_t>> gt_ids(n_eval);
    for (uint32_t q = 0; q < n_eval; ++q) {
        const uint64_t qb = qs.off[q];
        const uint32_t ql = static_cast<uint32_t>(qs.off[q + 1] - qb);
        std::vector<std::pair<float, uint32_t>> all(n);
        for (uint32_t d = 0; d < n; ++d) {
            all[d] = {exactDot(db, d, qs.idx.data() + qb, qs.val.data() + qb, ql), d};
        }
        std::partial_sort(all.begin(), all.begin() + k, all.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        gt_ids[q].resize(k);
        for (uint32_t i = 0; i < k; ++i) gt_ids[q][i] = all[i].second;
    }

    std::vector<uint32_t> out_ids(static_cast<size_t>(nq) * k);
    std::vector<float> out_sc(static_cast<size_t>(nq) * k);

    struct BenchCfg {
        const char* name;
        SparseSearchParams sp;
    };
    const BenchCfg cfgs[] = {
        {"exact-bound (relax=1.0, mass=1.0, rr=64)", {1.0f, 1.0f, 64}},
        {"fast (relax=0.80, mass=0.90, rr=48)", {0.90f, 0.80f, 48}},
    };

    std::printf("[bench_sparse] n=%u nnz=%zu vocab=%u nq=%u build=%.3fs\n", n, db.idx.size(), vocab, nq, build_s);
    for (const auto& cfg : cfgs) {
        // Warmup
        idx.search(qs.idx.data(), qs.val.data(), static_cast<uint32_t>(qs.off[1]), k, cfg.sp, out_ids.data(),
                   out_sc.data());

        // Single-thread QPS
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t q = 0; q < nq; ++q) {
            const uint64_t qb = qs.off[q];
            const uint32_t ql = static_cast<uint32_t>(qs.off[q + 1] - qb);
            idx.search(qs.idx.data() + qb, qs.val.data() + qb, ql, k, cfg.sp,
                       out_ids.data() + static_cast<size_t>(q) * k, out_sc.data() + static_cast<size_t>(q) * k);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double st_qps = static_cast<double>(nq) / std::chrono::duration<double>(t1 - t0).count();

        // Recall
        uint64_t hits = 0;
        for (uint32_t q = 0; q < n_eval; ++q) {
            for (uint32_t i = 0; i < k; ++i) {
                const uint32_t pid = out_ids[static_cast<size_t>(q) * k + i];
                for (uint32_t j = 0; j < k; ++j) {
                    if (pid == gt_ids[q][j]) {
                        ++hits;
                        break;
                    }
                }
            }
        }
        const double recall = static_cast<double>(hits) / static_cast<double>(n_eval * k);

        // 8-thread batch QPS
        const auto t2 = std::chrono::steady_clock::now();
        idx.searchBatch(qs.off.data(), qs.idx.data(), qs.val.data(), nq, k, cfg.sp, 8, out_ids.data(), out_sc.data());
        const auto t3 = std::chrono::steady_clock::now();
        const double mt_qps = static_cast<double>(nq) / std::chrono::duration<double>(t3 - t2).count();

        std::printf("[bench_sparse] %s -> recall@%u=%.4f 1t_qps=%.1f 8t_qps=%.1f\n", cfg.name, k, recall, st_qps,
                    mt_qps);
    }
}

static void test_inv_keep_mass_pruning() {
    // Invalid inv_keep_mass throws std::invalid_argument
    for (float bad : {0.0f, -0.5f, 1.5f, std::numeric_limits<float>::quiet_NaN()}) {
        bool threw = false;
        try {
            SparseIndexParams p;
            p.inv_keep_mass = bad;
            SparseIndex bad_idx(p);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw, "invalid inv_keep_mass=%.3f must throw", bad);
    }

    // Heavy-tailed sparse docs: 4 dominant terms + 18 tiny tail terms
    const uint32_t n = 1000;
    const uint32_t vocab = 80;
    const uint32_t nq = 40;
    const uint32_t k = 10;
    std::mt19937_64 rng(4242);
    std::uniform_int_distribution<uint32_t> term_dist(0, vocab - 1);
    std::uniform_real_distribution<float> big_w(4.0f, 10.0f);
    std::uniform_real_distribution<float> tiny_w(0.01f, 0.05f);

    SparseCsr db;
    db.off.reserve(n + 1);
    std::vector<uint32_t> row_t;
    for (uint32_t i = 0; i < n; ++i) {
        row_t.clear();
        while (row_t.size() < 22) {
            uint32_t t = term_dist(rng);
            if (std::find(row_t.begin(), row_t.end(), t) == row_t.end()) row_t.push_back(t);
        }
        std::sort(row_t.begin(), row_t.end());
        for (size_t j = 0; j < row_t.size(); ++j) {
            db.idx.push_back(row_t[j]);
            db.val.push_back((j < 4) ? big_w(rng) : tiny_w(rng));
        }
        db.off.push_back(db.idx.size());
    }

    SparseCsr qs = genZipfSparse(nq, vocab, 4, 8, 777);

    SparseIndexParams p_full;
    p_full.block_size = 256;
    p_full.inv_keep_mass = 1.0f;
    SparseIndex idx_full(p_full);
    idx_full.build(db.off.data(), db.idx.data(), db.val.data(), n, 2);

    SparseIndexParams p_pruned;
    p_pruned.block_size = 256;
    p_pruned.inv_keep_mass = 0.85f;
    SparseIndex idx_pruned(p_pruned);
    idx_pruned.build(db.off.data(), db.idx.data(), db.val.data(), n, 2);

    // Save/load round-trip on pruned index
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "af_sparse_inv_prune_test";
    std::filesystem::remove_all(tmp_dir);
    idx_pruned.save(tmp_dir.string());
    SparseIndex idx_loaded;
    idx_loaded.load(tmp_dir.string());
    std::filesystem::remove_all(tmp_dir);

    SparseSearchParams sp;
    sp.rerank = 64;
    uint64_t hits = 0;
    std::vector<uint32_t> ids_p(k), ids_l(k);
    std::vector<float> sc_p(k), sc_l(k);

    for (uint32_t q = 0; q < nq; ++q) {
        const uint64_t qb = qs.off[q];
        const uint32_t ql = static_cast<uint32_t>(qs.off[q + 1] - qb);
        const uint32_t got_p =
            idx_pruned.search(qs.idx.data() + qb, qs.val.data() + qb, ql, k, sp, ids_p.data(), sc_p.data());
        const uint32_t got_l =
            idx_loaded.search(qs.idx.data() + qb, qs.val.data() + qb, ql, k, sp, ids_l.data(), sc_l.data());
        CHECK(got_p == k && got_l == k, "got_p=%u got_l=%u", got_p, got_l);
        for (uint32_t i = 0; i < k; ++i) {
            CHECK(ids_p[i] == ids_l[i] && std::fabs(sc_p[i] - sc_l[i]) < 1e-5f, "save/load mismatch");
            // Exact rerank score for non-topped-up results must match brute-force dot product
            if (sc_p[i] > 0.0f) {
                const float bf = exactDot(db, ids_p[i], qs.idx.data() + qb, qs.val.data() + qb, ql);
                CHECK(std::fabs(sc_p[i] - bf) < 1e-3f, "rerank score mismatch sc=%.5f bf=%.5f", sc_p[i], bf);
            }
        }

        std::vector<std::pair<float, uint32_t>> gt;
        gt.reserve(n);
        for (uint32_t d = 0; d < n; ++d)
            gt.emplace_back(exactDot(db, d, qs.idx.data() + qb, qs.val.data() + qb, ql), d);
        std::partial_sort(gt.begin(), gt.begin() + k, gt.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        for (uint32_t i = 0; i < k; ++i) {
            for (uint32_t j = 0; j < k; ++j) {
                if (ids_p[i] == gt[j].second) {
                    ++hits;
                    break;
                }
            }
        }
    }
    const double recall = static_cast<double>(hits) / static_cast<double>(nq * k);
    CHECK(recall >= 0.95, "pruned recall=%.4f < 0.95", recall);
}

static void test_parallel_build_and_tight_blocks_parity() {
    const uint32_t n = 16000;
    const uint32_t nq = 128;
    const uint32_t vocab = 20000;
    const uint32_t k = 10;
    SparseCsr db = genZipfSparse(n, vocab, 12, 48, 31415);
    SparseCsr qs = genZipfSparse(nq, vocab, 6, 20, 27182);

    // Exact ground truth
    std::vector<std::vector<uint32_t>> gt_ids(nq, std::vector<uint32_t>(k));
    for (uint32_t q = 0; q < nq; ++q) {
        const uint64_t qb = qs.off[q];
        const uint32_t ql = static_cast<uint32_t>(qs.off[q + 1] - qb);
        std::vector<std::pair<float, uint32_t>> all(n);
        for (uint32_t d = 0; d < n; ++d) {
            all[d] = {exactDot(db, d, qs.idx.data() + qb, qs.val.data() + qb, ql), d};
        }
        std::partial_sort(all.begin(), all.begin() + k, all.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        for (uint32_t i = 0; i < k; ++i) gt_ids[q][i] = all[i].second;
    }

    // 1. Clean input: 1-thread vs 8-thread parallel build must produce identical results and maxR=1.0000
    for (uint32_t bs : {256u, 512u}) {
        SparseIndexParams p;
        p.block_size = bs;
        SparseIndex idx1(p), idx8(p);
        idx1.build(db.off.data(), db.idx.data(), db.val.data(), n, 1);
        idx8.build(db.off.data(), db.idx.data(), db.val.data(), n, 8);
        CHECK(idx1.size() == n && idx8.size() == n && idx1.dim() == idx8.dim(), "bs=%u meta mismatch", bs);

        SparseSearchParams sp{1.0f, 1.0f, 64};
        std::vector<uint32_t> ids1(static_cast<size_t>(nq) * k), ids8(static_cast<size_t>(nq) * k);
        std::vector<float> sc1(static_cast<size_t>(nq) * k), sc8(static_cast<size_t>(nq) * k);
        idx1.searchBatch(qs.off.data(), qs.idx.data(), qs.val.data(), nq, k, sp, 1, ids1.data(), sc1.data());
        idx8.searchBatch(qs.off.data(), qs.idx.data(), qs.val.data(), nq, k, sp, 4, ids8.data(), sc8.data());
        CHECK(ids1 == ids8, "bs=%u parallel build ids mismatch serial", bs);
        CHECK(sc1 == sc8, "bs=%u parallel build scores mismatch serial", bs);

        uint64_t hits = 0;
        for (uint32_t q = 0; q < nq; ++q) {
            for (uint32_t i = 0; i < k; ++i) {
                const uint32_t pid = ids8[static_cast<size_t>(q) * k + i];
                for (uint32_t j = 0; j < k; ++j) {
                    if (pid == gt_ids[q][j]) {
                        ++hits;
                        break;
                    }
                }
            }
        }
        const double recall = static_cast<double>(hits) / static_cast<double>(nq * k);
        std::printf("[test_sparse_index] parallel bs=%u recall@%u = %.4f\n", bs, k, recall);
        CHECK(recall == 1.0, "bs=%u recall=%.4f != 1.0000", bs, recall);
    }

    // 2. Mixed clean + dirty rows (unsorted, duplicates, zero-weight) under parallel build
    {
        SparseCsr dirty;
        dirty.off.reserve(n + 1);
        for (uint32_t d = 0; d < n; ++d) {
            const uint64_t beg = db.off[d];
            const uint64_t end = db.off[d + 1];
            if ((d % 7) == 0 && end > beg + 1) {
                // Reverse row (unsorted) and split first entry into two duplicate halves
                dirty.idx.push_back(db.idx[beg]);
                dirty.val.push_back(db.val[beg] * 0.4f);
                for (uint64_t p = end; p-- > beg + 1;) {
                    dirty.idx.push_back(db.idx[p]);
                    dirty.val.push_back(db.val[p]);
                }
                dirty.idx.push_back(db.idx[beg]);
                dirty.val.push_back(db.val[beg] * 0.6f);
                dirty.idx.push_back(0u);
                dirty.val.push_back(0.0f);
            } else {
                for (uint64_t p = beg; p < end; ++p) {
                    dirty.idx.push_back(db.idx[p]);
                    dirty.val.push_back(db.val[p]);
                }
            }
            dirty.off.push_back(dirty.idx.size());
        }
        SparseIndexParams p;
        p.block_size = 512;
        SparseIndex idx_d(p);
        idx_d.build(dirty.off.data(), dirty.idx.data(), dirty.val.data(), n, 8);
        SparseSearchParams sp{1.0f, 1.0f, 64};
        std::vector<uint32_t> ids(static_cast<size_t>(nq) * k);
        std::vector<float> sc(static_cast<size_t>(nq) * k);
        idx_d.searchBatch(qs.off.data(), qs.idx.data(), qs.val.data(), nq, k, sp, 4, ids.data(), sc.data());
        uint64_t hits = 0;
        for (uint32_t q = 0; q < nq; ++q) {
            for (uint32_t i = 0; i < k; ++i) {
                const uint32_t pid = ids[static_cast<size_t>(q) * k + i];
                for (uint32_t j = 0; j < k; ++j) {
                    if (pid == gt_ids[q][j]) {
                        ++hits;
                        break;
                    }
                }
            }
        }
        const double recall = static_cast<double>(hits) / static_cast<double>(nq * k);
        CHECK(recall == 1.0, "dirty parallel build recall=%.4f != 1.0000", recall);
    }
}

static void test_strictly_asc_short_blocks_and_fused_build() {
    // 1. Decreasing offsets throw even when offsets[n] == 0 and indices/values are null.
    {
        SparseIndex idx;
        uint64_t bad_off[4] = {0, 5, 2, 0};
        bool threw = false;
        try {
            idx.build(bad_off, nullptr, nullptr, 3, 4);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw, "decreasing offsets with null indices/values must throw");
    }

    // 2. Short blocks (block_size = 8, 12 -> posting block len < 16 & < 32), fused Step 1b+2 & Step 4,
    //    and strictly_asc vs unsorted+duplicate query exact parity.
    const uint32_t n = 4096;
    const uint32_t vocab = 2048;
    const uint32_t nq = 64;
    const uint32_t k = 10;
    const SparseCsr db = genZipfSparse(n, vocab, 4, 20, 0xA11CE5EEDULL);
    const SparseCsr qs = genZipfSparse(nq, vocab, 3, 18, 0xBEEF5EEDULL);

    for (uint32_t bs : {8u, 12u, 64u}) {
        SparseIndexParams p;
        p.block_size = bs;
        SparseIndex idx1(p), idx8(p);
        idx1.build(db.off.data(), db.idx.data(), db.val.data(), n, 1);
        idx8.build(db.off.data(), db.idx.data(), db.val.data(), n, 8);

        SparseSearchParams sp{1.0f, 1.0f, 64};
        std::vector<uint32_t> ids1(static_cast<size_t>(nq) * k), ids8(static_cast<size_t>(nq) * k);
        std::vector<float> sc1(static_cast<size_t>(nq) * k), sc8(static_cast<size_t>(nq) * k);
        idx1.searchBatch(qs.off.data(), qs.idx.data(), qs.val.data(), nq, k, sp, 1, ids1.data(), sc1.data());
        idx8.searchBatch(qs.off.data(), qs.idx.data(), qs.val.data(), nq, k, sp, 4, ids8.data(), sc8.data());
        CHECK(ids1 == ids8, "short-block bs=%u ids mismatch serial vs parallel", bs);
        CHECK(sc1 == sc8, "short-block bs=%u scores mismatch serial vs parallel", bs);

        // Compare strictly ascending query vs shuffled/duplicated equivalent query.
        for (uint32_t q = 0; q < nq; ++q) {
            const uint64_t beg = qs.off[q];
            const uint64_t end = qs.off[q + 1];
            std::vector<uint32_t> qi_dup;
            std::vector<float> qv_dup;
            for (uint64_t pos = end; pos-- > beg;) {
                if (pos == beg) {
                    qi_dup.push_back(qs.idx[pos]);
                    qv_dup.push_back(qs.val[pos] * 0.25f);
                    qi_dup.push_back(qs.idx[pos]);
                    qv_dup.push_back(qs.val[pos] * 0.75f);
                } else {
                    qi_dup.push_back(qs.idx[pos]);
                    qv_dup.push_back(qs.val[pos]);
                }
            }
            std::vector<uint32_t> d_ids(k);
            std::vector<float> d_sc(k);
            idx8.search(qi_dup.data(), qv_dup.data(), static_cast<uint32_t>(qi_dup.size()), k, sp, d_ids.data(),
                        d_sc.data());
            for (uint32_t j = 0; j < k; ++j) {
                CHECK(d_ids[j] == ids8[static_cast<size_t>(q) * k + j],
                      "bs=%u q=%u j=%u strictly_asc vs dup id mismatch", bs, q, j);
                CHECK(std::fabs(d_sc[j] - sc8[static_cast<size_t>(q) * k + j]) <= 1e-5f,
                      "bs=%u q=%u j=%u strictly_asc vs dup score mismatch", bs, q, j);
            }
        }
    }
    std::printf("[test_sparse_index] strictly_asc + short blocks + fused build parity OK\n");
}

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") bench = true;
    }
    test_empty_and_edges();
    test_recall_and_batch_and_io();
    test_reordering_and_u16_bounds();
    test_inv_keep_mass_pruning();
    test_parallel_build_and_tight_blocks_parity();
    test_strictly_asc_short_blocks_and_fused_build();
    if (bench) run_benchmark();
    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: %d checks\n", g_fail);
        return 1;
    }
    std::printf("test_sparse_index: ALL PASSED\n");
    return 0;
}
