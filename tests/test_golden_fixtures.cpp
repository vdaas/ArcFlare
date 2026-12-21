// tests/test_golden_fixtures.cpp
//
// Golden on-disk fixtures (tests/data/golden_*.{afidx,setidx}, written by tests/gen_golden_fixtures.cpp
// with the code as it was before any format change). They pin the CURRENT file formats:
//   (a) the fixture loads,
//   (b) its search results equal those of a fresh build of the same deterministic data,
//   (c) re-saving and loading again round-trips,
//   (d) a truncation and bit-flip sweep is either refused or leaves the loaded index memory-safe
//       (each case runs in a forked child so a crash or hang is a failure, not a dead test binary).
// The oracle is the fresh build and the fixture bytes, not the code under test's own save() alone.
#include "fork_probe.hpp"
#include "golden_fixture_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <string>

#ifndef AF_TEST_DATA_DIR
#error "AF_TEST_DATA_DIR must point at tests/data"
#endif

using namespace ArcFlare;
namespace fs = std::filesystem;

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

// ---------------------------------------------------------------------------------------------
// Main ArcFlareIndex fixture
// ---------------------------------------------------------------------------------------------
static const std::string kDenseFixture = std::string(AF_TEST_DATA_DIR) + "/golden_index_n160_d64.afidx";

static bool sameResults(const std::vector<SearchResult>& a, const std::vector<SearchResult>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].id != b[i].id || a[i].distance != b[i].distance) return false;
    return true;
}

static void test_dense_fixture_loads_and_matches_fresh_build() {
    ArcFlareIndex loaded = ArcFlareIndex::load(kDenseFixture); // (a) must not throw
    CHECK(loaded.size() == (size_t)golden::kN, "size %zu", loaded.size());
    CHECK(loaded.nodeCount() == (size_t)golden::kN, "nodeCount %zu", loaded.nodeCount());

    ArcFlareIndex fresh = golden::buildDense();
    const auto queries = golden::denseQueries();
    const auto data = golden::denseData();
    int exact_top1 = 0;
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        const auto rl = loaded.search(queries[qi], golden::kK);
        const auto rf = fresh.search(queries[qi], golden::kK);
        CHECK(rl.size() == (size_t)golden::kK, "query %zu returned %zu results", qi, rl.size());
        CHECK(sameResults(rl, rf), "query %zu: loaded fixture and fresh build disagree", qi); // (b)
        for (size_t i = 1; i < rl.size(); ++i)
            CHECK(rl[i - 1].distance <= rl[i].distance, "query %zu: distances not ascending", qi);
        // Guard against a vacuous equality (both sides returning garbage): the nearest result must be a
        // real nearest neighbour for most queries.
        float best = 1e30f;
        uint32_t best_id = 0;
        for (size_t i = 0; i < data.size(); ++i) {
            float s = 0.f;
            for (int j = 0; j < golden::kDim; ++j) {
                const float t = queries[qi][(size_t)j] - data[i][(size_t)j];
                s += t * t;
            }
            if (s < best) {
                best = s;
                best_id = (uint32_t)i;
            }
        }
        exact_top1 += rl[0].id == best_id;
    }
    CHECK(exact_top1 >= golden::kNq * 3 / 4, "top-1 matches brute force for only %d/%d queries", exact_top1,
          golden::kNq);
}

static void test_dense_fixture_resave_roundtrip(const std::string& tmp) {
    const Bytes orig = readFile(kDenseFixture);
    CHECK(!orig.empty(), "fixture unreadable");
    ArcFlareIndex loaded = ArcFlareIndex::load(kDenseFixture);
    const std::string p = tmp + "/resave.afidx";
    loaded.save(p); // (c)
    const Bytes again = readFile(p);
    // Everything the legacy writer produced must be reproduced verbatim; a writer may only append
    // optional trailing data (docs/design-decisions.md#checksum-trailer-cost: the main format version does not change).
    CHECK(again.size() >= orig.size(), "re-saved file (%zu B) is shorter than the legacy fixture (%zu B)", again.size(),
          orig.size());
    CHECK(std::memcmp(again.data(), orig.data(), orig.size()) == 0,
          "re-saved file does not start with the legacy bytes");
    ArcFlareIndex reloaded = ArcFlareIndex::load(p);
    CHECK(reloaded.size() == loaded.size(), "reloaded size");
    const auto queries = golden::denseQueries();
    for (size_t qi = 0; qi < queries.size(); ++qi)
        CHECK(sameResults(loaded.search(queries[qi], golden::kK), reloaded.search(queries[qi], golden::kK)),
              "query %zu differs after re-save/load", qi);
}

// Loads `path` and runs a few searches. Returns 0 if load threw, 1 if everything ran.
static int loadAndSearchDense(const std::string& path) {
    try {
        ArcFlareIndex idx = ArcFlareIndex::load(path);
        const auto queries = golden::denseQueries();
        for (size_t qi = 0; qi < 4; ++qi) {
            const auto r = idx.search(queries[qi], golden::kK);
            for (const auto& x : r)
                if (x.id >= idx.nodeCount()) return 7; // a result outside the graph
        }
        return 1;
    } catch (const std::exception&) {
        return 0;
    }
}

static void test_dense_fixture_corruption_sweep(const std::string& tmp) {
    const Bytes good = readFile(kDenseFixture);
    CHECK(!good.empty(), "fixture unreadable");
    const std::string p = tmp + "/corrupt.afidx";
    CHECK(runIsolated([&] { return loadAndSearchDense(kDenseFixture); }) == Outcome::LoadedClean,
          "pristine fixture must load and search");

    int unsafe = 0, accepted = 0, refused = 0;
    auto probe = [&](const Bytes& b, bool must_refuse, const std::string& what) {
        writeFile(p, b);
        const Outcome o = runIsolated([&] { return loadAndSearchDense(p); });
        if (o == Outcome::Unsafe) {
            if (++unsafe <= 8) std::fprintf(stderr, "  UNSAFE: %s\n", what.c_str());
        } else if (o == Outcome::Refused)
            ++refused;
        else {
            ++accepted;
            if (must_refuse) {
                ++unsafe;
                std::fprintf(stderr, "  ACCEPTED (must refuse): %s\n", what.c_str());
            }
        }
    };

    // Truncation: every strict prefix lacks bytes the loader reads, so each must be refused.
    for (size_t len = 0; len < good.size(); len += (len < 256 ? 1 : 127))
        probe(Bytes(good.begin(), good.begin() + (long)len), true, "truncated to " + std::to_string(len));
    for (size_t cut : {(size_t)1, (size_t)2, (size_t)8, (size_t)9, (size_t)16, (size_t)17})
        probe(Bytes(good.begin(), good.end() - (long)cut), true, "truncated by " + std::to_string(cut));

    // Every bit of the leading header region (magic, prop_size, Property, quantizer header), the
    // last bytes of the file, and a seeded random sample of the bulk payload.
    const size_t head = std::min<size_t>(good.size(), 192);
    for (size_t byte = 0; byte < head; ++byte)
        for (int bit = 0; bit < 8; ++bit) {
            Bytes b = good;
            b[byte] ^= (char)(1 << bit);
            probe(b, false, "bit flip byte=" + std::to_string(byte) + " bit=" + std::to_string(bit));
        }
    std::mt19937_64 rng(4242);
    for (int t = 0; t < 1500; ++t) {
        Bytes b = good;
        const size_t byte = head + rng() % (good.size() - head);
        b[byte] ^= (char)(1 << (rng() % 8));
        probe(b, false, "random bit flip byte=" + std::to_string(byte));
    }
    for (size_t k = 1; k <= 16; ++k) {
        Bytes b = good;
        b[good.size() - k] ^= (char)0xFF;
        probe(b, false, "tail byte inverted -" + std::to_string(k));
    }
    std::fprintf(stderr, "  dense sweep: refused=%d loaded-and-searched-clean=%d unsafe=%d\n", refused, accepted,
                 unsafe);
    CHECK(unsafe == 0, "%d corrupted dense files crashed, hung, or were accepted when they must be refused", unsafe);
}

// ---------------------------------------------------------------------------------------------
// SetIndex SETIDX02 fixture
// ---------------------------------------------------------------------------------------------
static const std::string kSetFixture = std::string(AF_TEST_DATA_DIR) + "/golden_setidx02.setidx";

static std::string installSetFile(const std::string& tmp, const std::string& name, const Bytes& b) {
    const std::string dir = tmp + "/" + name;
    fs::create_directories(dir);
    writeFile(dir + "/setindex.bin", b);
    return dir;
}

struct SetHits {
    std::vector<uint32_t> ids;
    std::vector<float> d;
};
static SetHits setSearch(const SetIndex& idx, const golden::Set& q) {
    SetHits h;
    h.ids.assign(golden::kSetK, 0);
    h.d.assign(golden::kSetK, 0.f);
    const uint32_t got =
        idx.search(q.data(), (uint32_t)q.size(), golden::kSetK, SetSearchParams{}, h.ids.data(), h.d.data());
    h.ids.resize(got);
    h.d.resize(got);
    return h;
}

static void test_set_fixture_loads_and_matches_fresh_build(const std::string& tmp) {
    SetIndex loaded(golden::setParams());
    loaded.load(installSetFile(tmp, "set_good", readFile(kSetFixture))); // (a)
    CHECK(loaded.size() == golden::kSetN, "size %u", (unsigned)loaded.size());
    SetIndex fresh(golden::setParams());
    golden::buildSet(fresh);
    const auto queries = golden::setRows(golden::kSetNq, 20261210);
    const auto rows = golden::setRows(golden::kSetN, 20261209);
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        const SetHits a = setSearch(loaded, queries[qi]), b = setSearch(fresh, queries[qi]);
        CHECK(a.ids.size() == golden::kSetK, "query %zu returned %zu", qi, a.ids.size());
        CHECK(a.ids == b.ids && a.d == b.d, "query %zu: loaded fixture and fresh build disagree", qi); // (b)
        for (size_t i = 1; i < a.d.size(); ++i) CHECK(a.d[i - 1] <= a.d[i], "query %zu: distances not ascending", qi);
        // Independent oracle: the best returned distance equals the true minimum Jaccard distance.
        double best = 1.0;
        for (const auto& r : rows) {
            std::vector<uint32_t> inter;
            std::set_intersection(queries[qi].begin(), queries[qi].end(), r.begin(), r.end(),
                                  std::back_inserter(inter));
            if (queries[qi].empty() || r.empty()) continue;
            best = std::min(best, 1.0 - (double)inter.size() /
                                            ((double)queries[qi].size() + (double)r.size() - (double)inter.size()));
        }
        CHECK(std::abs((double)a.d[0] - best) < 1e-5, "query %zu: best distance %f vs oracle %f", qi, (double)a.d[0],
              best);
    }
}

static void test_set_fixture_resave_roundtrip(const std::string& tmp) {
    SetIndex loaded(golden::setParams());
    loaded.load(installSetFile(tmp, "set_rt_in", readFile(kSetFixture)));
    const std::string out = tmp + "/set_rt_out";
    loaded.save(out); // (c)
    CHECK(readFile(out + "/setindex.bin") == readFile(kSetFixture), "re-saved SETIDX02 bytes differ from the fixture");
    SetIndex reloaded(golden::setParams());
    reloaded.load(out);
    const auto queries = golden::setRows(golden::kSetNq, 20261210);
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        const SetHits a = setSearch(loaded, queries[qi]), b = setSearch(reloaded, queries[qi]);
        CHECK(a.ids == b.ids && a.d == b.d, "query %zu differs after re-save/load", qi);
    }
}

static int loadAndSearchSet(const std::string& dir) {
    try {
        SetIndex s(golden::setParams());
        s.load(dir);
        const auto queries = golden::setRows(4, 20261210);
        for (const auto& q : queries) {
            uint32_t ids[golden::kSetK];
            float d[golden::kSetK];
            s.search(q.data(), (uint32_t)q.size(), golden::kSetK, SetSearchParams{}, ids, d);
        }
        return 1;
    } catch (const std::exception&) {
        return 0;
    }
}

static void test_set_fixture_corruption_sweep(const std::string& tmp) {
    const Bytes good = readFile(kSetFixture);
    CHECK(!good.empty(), "fixture unreadable");
    const std::string dir = tmp + "/set_corrupt";
    fs::create_directories(dir);
    CHECK(runIsolated([&] { return loadAndSearchSet(installSetFile(tmp, "set_pristine", good)); }) ==
              Outcome::LoadedClean,
          "pristine fixture must load and search");
    int bad = 0, n = 0;
    // SETIDX02 carries a whole-file checksum, so every corruption must be refused, not merely survived.
    auto expectRefused = [&](const Bytes& b, const std::string& what) {
        writeFile(dir + "/setindex.bin", b);
        ++n;
        if (runIsolated([&] { return loadAndSearchSet(dir); }) != Outcome::Refused) {
            if (++bad <= 8) std::fprintf(stderr, "  not refused: %s\n", what.c_str());
        }
    };
    for (size_t len = 0; len < good.size(); len += (len < 128 ? 1 : 211))
        expectRefused(Bytes(good.begin(), good.begin() + (long)len), "truncated to " + std::to_string(len));
    for (size_t cut : {(size_t)1, (size_t)4, (size_t)8})
        expectRefused(Bytes(good.begin(), good.end() - (long)cut), "truncated by " + std::to_string(cut));
    {
        Bytes b = good;
        b.push_back(0);
        expectRefused(b, "trailing byte");
    }
    for (size_t byte = 0; byte < 64; ++byte)
        for (int bit = 0; bit < 8; ++bit) {
            Bytes b = good;
            b[byte] ^= (char)(1 << bit);
            expectRefused(b, "header bit byte=" + std::to_string(byte) + " bit=" + std::to_string(bit));
        }
    std::mt19937_64 rng(99);
    for (int t = 0; t < 1500; ++t) {
        Bytes b = good;
        const size_t byte = 64 + rng() % (good.size() - 64);
        b[byte] ^= (char)(1 << (rng() % 8));
        expectRefused(b, "random payload bit byte=" + std::to_string(byte));
    }
    CHECK(bad == 0, "%d/%d corrupted SETIDX02 files were not refused", bad, n);
}

int main() {
    TmpDir tmp;
    struct {
        const char* name;
        void (*fn)();
        void (*fn_tmp)(const std::string&);
    } tests[] = {
        {"dense_fixture_loads_and_matches_fresh_build", test_dense_fixture_loads_and_matches_fresh_build, nullptr},
        {"dense_fixture_resave_roundtrip", nullptr, test_dense_fixture_resave_roundtrip},
        {"dense_fixture_corruption_sweep", nullptr, test_dense_fixture_corruption_sweep},
        {"set_fixture_loads_and_matches_fresh_build", nullptr, test_set_fixture_loads_and_matches_fresh_build},
        {"set_fixture_resave_roundtrip", nullptr, test_set_fixture_resave_roundtrip},
        {"set_fixture_corruption_sweep", nullptr, test_set_fixture_corruption_sweep},
    };
    for (auto& t : tests) {
        const int before = g_fail;
        try {
            if (t.fn)
                t.fn();
            else
                t.fn_tmp(tmp.path);
        } catch (const std::exception& e) {
            ++g_fail;
            std::fprintf(stderr, "  exception: %s\n", e.what());
        }
        std::printf("%-48s %s\n", t.name, g_fail == before ? "ok" : "FAILED");
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "all golden fixture tests passed\n", g_fail);
    return g_fail ? 1 : 0;
}
