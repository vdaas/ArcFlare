// sdks/c/tests/test_c_set_api.cpp
// Smoke test for the SetIndex C ABI: build -> search -> save/load -> error paths.
#include "arcflare_c.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define REQUIRE(c)                                                                                                     \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d %s (%s)\n", __FILE__, __LINE__, #c, arcflare_last_error());               \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

int main() {
    std::mt19937 rng(1);
    const uint32_t n = 400;
    std::vector<uint64_t> off{0};
    std::vector<uint32_t> items;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t base = (i % 8) * 50;                              // 8 clusters over disjoint id ranges
        for (int j = 0; j < 20; ++j) items.push_back(base + rng() % 50); // duplicates + unsorted on purpose
        off.push_back(items.size());
    }
    ArcFlare_SetIndex* idx = arcflare_set_new(16, 24, 1.2f, 0, 16, 42);
    REQUIRE(idx != nullptr);
    REQUIRE(arcflare_set_build(idx, off.data(), items.data(), n, 2) == 0);
    REQUIRE(arcflare_set_size(idx) == n);

    uint32_t ids[10];
    float ds[10];
    const uint32_t* q = items.data() + off[3];
    const uint32_t qlen = static_cast<uint32_t>(off[4] - off[3]);
    REQUIRE(arcflare_set_search(idx, q, qlen, 10, 64, 0, 0, ids, ds) == 10);
    REQUIRE(ds[0] == 0.0f); // the query is a stored set
    for (int i = 1; i < 10; ++i) REQUIRE(ds[i - 1] <= ds[i]);

    char tmpl[] = "/tmp/af_c_set_XXXXXX";
    REQUIRE(mkdtemp(tmpl) != nullptr);
    REQUIRE(arcflare_set_save(idx, tmpl) == 0);
    ArcFlare_SetIndex* idx2 = arcflare_set_new(16, 24, 1.2f, 0, 16, 42);
    REQUIRE(idx2 != nullptr);
    REQUIRE(arcflare_set_load(idx2, tmpl) == 0);
    uint32_t ids2[10];
    float ds2[10];
    REQUIRE(arcflare_set_search(idx2, q, qlen, 10, 64, 0, 0, ids2, ds2) == 10);
    for (int i = 0; i < 10; ++i) REQUIRE(ids[i] == ids2[i] && ds[i] == ds2[i]);

    // error paths return -1 / nullptr and set an error string, never crash
    REQUIRE(arcflare_set_search(nullptr, q, qlen, 10, 64, 0, 0, ids, ds) == -1);
    REQUIRE(arcflare_set_new(0, 24, 1.2f, 0, 16, 42) == nullptr);
    REQUIRE(arcflare_set_load(idx2, "/nonexistent/af_set") == -1);
    REQUIRE(arcflare_set_search(idx, q, qlen, -1, 64, 0, 0, ids, ds) == -1);

    // a failed build must leave the previously built index intact
    const uint64_t bad_off[4] = {0, 5, 3, 6};
    const uint32_t bad_items[6] = {1, 2, 3, 4, 5, 6};
    REQUIRE(arcflare_set_build(idx, bad_off, bad_items, 3, 1) == -1);
    REQUIRE(arcflare_set_size(idx) == n);
    uint32_t ids3[10];
    float ds3[10];
    REQUIRE(arcflare_set_search(idx, q, qlen, 10, 64, 0, 0, ids3, ds3) == 10);
    for (int i = 0; i < 10; ++i) REQUIRE(ids[i] == ids3[i] && ds[i] == ds3[i]);
    const uint64_t first_nonzero[3] = {1, 3, 6};
    REQUIRE(arcflare_set_build(idx, first_nonzero, bad_items, 2, 1) == -1);
    REQUIRE(arcflare_set_size(idx) == n);
    // invalid params are rejected at construction (the ctor validates; no half-built handle exists)
    REQUIRE(arcflare_set_new(16, 24, 1.2f, 7, 16, 42) == nullptr);  // sig_bits not a multiple of 64
    REQUIRE(arcflare_set_new(513, 24, 1.2f, 0, 16, 42) == nullptr); // R > 512
    REQUIRE(arcflare_set_new(16, 24, 0.0f, 0, 16, 42) == nullptr);  // alpha <= 0
    REQUIRE(arcflare_set_new(16, 24, -1.0f, 0, 16, 42) == nullptr);
    REQUIRE(arcflare_set_new(16, 24, std::nanf(""), 0, 16, 42) == nullptr);
    REQUIRE(arcflare_set_new(16, 24, 1.2f, 2048, 16, 42) == nullptr); // sig_bits > 1024
    // an unbuilt index of boundary params round-trips
    {
        ArcFlare_SetIndex* e = arcflare_set_new(512, 1, 1.2f, 1024, 0, 42);
        REQUIRE(e != nullptr);
        char ut[] = "/tmp/af_c_set_unbuilt_XXXXXX";
        REQUIRE(mkdtemp(ut) != nullptr);
        REQUIRE(arcflare_set_save(e, ut) == 0);
        REQUIRE(arcflare_set_load(e, ut) == 0);
        REQUIRE(arcflare_set_size(e) == 0);
        arcflare_set_free(e);
    }

    arcflare_set_free(idx);
    arcflare_set_free(idx2);
    std::puts("test_c_set_api OK");
    return 0;
}
