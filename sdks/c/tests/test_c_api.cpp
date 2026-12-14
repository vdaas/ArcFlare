// sdks/c/tests/test_c_api.cpp
// Smoke test for the ArcFlare C ABI.
// Exercises the full insert → search → save/load → remove flow.

#ifdef NDEBUG
#error "tests must be built with assert enabled (-UNDEBUG); see sdks/c/CMakeLists.txt"
#endif
#include "arcflare_c.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <filesystem>
#include <random>
#include <vector>
#include <unistd.h>

// ── helpers ───────────────────────────────────────────────────────────────────

static std::vector<float> make_data(int n, int dim, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> data(static_cast<size_t>(n) * dim);
    for (auto& v : data) v = dist(rng);
    return data;
}

#define CHECK(expr)                                                         \
    do {                                                                    \
        int _rc = (expr);                                                   \
        if (_rc != 0) {                                                     \
            fprintf(stderr, "FAIL [%s:%d] %s → %d  err=%s\n",             \
                    __FILE__, __LINE__, #expr, _rc, arcflare_last_error()); \
            return 1;                                                       \
        }                                                                   \
    } while (0)

// The assert macro is compiled away under NDEBUG (Release); verify explicitly.
#define CHECK_TRUE(cond)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL [%s:%d] %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                       \
        }                                                                   \
    } while (0)

#define CHECK_PTR(ptr)                                                      \
    do {                                                                    \
        if (!(ptr)) {                                                       \
            fprintf(stderr, "FAIL [%s:%d] %s is null  err=%s\n",          \
                    __FILE__, __LINE__, #ptr, arcflare_last_error());       \
            return 1;                                                       \
        }                                                                   \
    } while (0)

// ── main ──────────────────────────────────────────────────────────────────────

int main() {
    const int DIM = 32, N = 1000, K = 10;
    auto data = make_data(N, DIM, 42);

    // ── 1. new + build_from_data + build_multi_tier ──────────────────────────
    printf("[1] arcflare_new + build_from_data + build_multi_tier ...\n");
    ArcFlare_Index* idx = arcflare_new(
        DIM,
        /*alpha=*/1.2f,
        /*max_edges=*/32,
        /*angular=*/0,
        /*k_clusters=*/64,
        /*n_entry_points=*/4,
        /*n_cluster_seeds=*/16);
    CHECK_PTR(idx);

    CHECK(arcflare_build_from_data(idx, data.data(), N, /*n_threads=*/1, /*batch_size=*/0));
    CHECK(arcflare_build_multi_tier(idx, /*routing_pq_m=*/0));

    CHECK_TRUE(arcflare_size(idx) == static_cast<size_t>(N));
    CHECK_TRUE(arcflare_dim(idx) == DIM);
    printf("    size=%zu  dim=%d  OK\n", arcflare_size(idx), arcflare_dim(idx));

    // ── 2. search (query = data[0], expect top-1 = ID 0, dist ≈ 0) ──────────
    printf("[2] arcflare_search (exact self-match) ...\n");
    ArcFlare_SearchParams params = arcflare_params_default();
    params.k = K;

    std::vector<ArcFlare_SearchResult> results(K);
    CHECK(arcflare_search(idx, data.data(), &params, results.data(), K));

    if (results[0].id != 0u) {
        fprintf(stderr, "FAIL: top-1 id=%u (expected 0)  dist=%f  err=%s\n",
                results[0].id, results[0].distance, arcflare_last_error());
        arcflare_free(idx);
        return 1;
    }
    // fp16 quantization introduces ~0.1 squared-L2 error for self-match;
    // the exact threshold is 0.5f (much less than nearest-neighbor gap ~5.0f).
    if (results[0].distance >= 0.5f) {
        fprintf(stderr, "FAIL: top-1 dist=%f (expected <0.5, self-match)\n",
                results[0].distance);
        arcflare_free(idx);
        return 1;
    }
    printf("    top-1: id=%u  dist=%e  OK\n", results[0].id, results[0].distance);

    // ── 3. search_batch (queries = data[0..NQ-1], each top-1 must be itself) ─
    printf("[3] arcflare_search_batch ...\n");
    const int NQ = 5;
    std::vector<ArcFlare_SearchResult> batch(static_cast<size_t>(NQ) * K);
    CHECK(arcflare_search_batch(idx, data.data(), NQ, &params,
                                 batch.data(), K, /*n_threads=*/1));
    for (int qi = 0; qi < NQ; ++qi) {
        uint32_t top_id = batch[static_cast<size_t>(qi) * K].id;
        if (top_id != static_cast<uint32_t>(qi)) {
            fprintf(stderr, "FAIL: batch qi=%d top-1 id=%u (expected %d)\n",
                    qi, top_id, qi);
            arcflare_free(idx);
            return 1;
        }
    }
    printf("    batch[0..%d] top-1 IDs matched  OK\n", NQ - 1);

    // ── 3b. context reuse: thread_local SearchContext must not change results ─
    // A fresh std::thread gets a fresh thread_local context, so it is the
    // fresh-context reference. Alternate two indexes of different sizes on the
    // main thread (reused context) and compare ids/distances bit-for-bit.
    printf("[3b] single-query context reuse across queries and indexes ...\n");
    {
        const int N2 = 700;
        auto data2 = make_data(N2, DIM, 7);
        ArcFlare_Index* b = arcflare_new(DIM, 1.2f, 32, 0, 64, 4, 16);
        CHECK_PTR(b);
        CHECK(arcflare_build_from_data(b, data2.data(), N2, 1, 0));
        CHECK(arcflare_build_multi_tier(b, 0));
        ArcFlare_Index* ix[2] = {idx, b};
        const float* src[2] = {data.data(), data2.data()};
        const int NQR = 12;
        std::vector<ArcFlare_SearchResult> ref(static_cast<size_t>(2) * NQR * K), got(ref.size());
        int rc_ref = 0;
        std::thread([&] {
            for (int q = 0; q < NQR; ++q)
                for (int w = 0; w < 2; ++w) {
                    // fresh context each query: new thread per query
                    std::thread([&, q, w] {
                        rc_ref |= arcflare_search(ix[w], src[w] + static_cast<size_t>(q) * DIM, &params,
                                                  &ref[(static_cast<size_t>(q) * 2 + w) * K], K);
                    }).join();
                }
        }).join();
        CHECK(rc_ref);
        for (int q = 0; q < NQR; ++q)
            for (int w = 0; w < 2; ++w)
                CHECK(arcflare_search(ix[w], src[w] + static_cast<size_t>(q) * DIM, &params,
                                      &got[(static_cast<size_t>(q) * 2 + w) * K], K));
        if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(ref[0])) != 0) {
            fprintf(stderr, "FAIL: reused-context results differ from fresh-context reference\n");
            arcflare_free(b);
            arcflare_free(idx);
            return 1;
        }
        arcflare_free(b);
        printf("    %d alternating queries identical  OK\n", NQR * 2);
    }

    // ── 4. save / load ───────────────────────────────────────────────────────
    printf("[4] arcflare_save + arcflare_load ...\n");
    char tmp_template[] = "/tmp/arcflare_c_test_XXXXXX";
    const char* save_dir = mkdtemp(tmp_template);
    if (!save_dir) { fprintf(stderr, "FAIL: mkdtemp failed\n"); arcflare_free(idx); return 1; }
    CHECK(arcflare_save(idx, save_dir));
    arcflare_free(idx);
    idx = nullptr;

    ArcFlare_Index* idx2 = nullptr;
    CHECK(arcflare_load(&idx2, save_dir));
    CHECK_PTR(idx2);
    CHECK_TRUE(arcflare_size(idx2) == static_cast<size_t>(N));
    CHECK_TRUE(arcflare_dim(idx2) == DIM);

    std::vector<ArcFlare_SearchResult> results2(K);
    CHECK(arcflare_search(idx2, data.data(), &params, results2.data(), K));
    if (results2[0].id != 0u) {
        fprintf(stderr, "FAIL: after load top-1 id=%u (expected 0)\n", results2[0].id);
        arcflare_free(idx2);
        return 1;
    }
    printf("    save/load round-trip OK  top-1 id=%u  dist=%e\n",
           results2[0].id, results2[0].distance);

    // ── 5. remove + compact_tombstones ───────────────────────────────────────
    printf("[5] arcflare_remove + arcflare_compact_tombstones ...\n");
    CHECK(arcflare_remove(idx2, 999));
    CHECK(arcflare_compact_tombstones(idx2));

    size_t sz_after = arcflare_size(idx2);
    if (sz_after != static_cast<size_t>(N - 1)) {
        fprintf(stderr, "FAIL: size after remove+compact = %zu (expected %d)\n",
                sz_after, N - 1);
        arcflare_free(idx2);
        return 1;
    }
    printf("    size after remove: %zu  OK\n", sz_after);

    arcflare_free(idx2);

    // cleanup temp dir
    std::filesystem::remove_all(save_dir);

    printf("\nAll C API tests passed!\n");
    return 0;
}
