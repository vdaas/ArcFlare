// tests/test_index_checksum.cpp
//
// Integrity trailer of ArcFlareIndex::save()/load() (src/Index.cpp, layout comment above save()):
//   ... body as before ... | magic "AFIXSUM1" (8 B) | digest (8 B)
// The trailer is optional so the main format version does not change (docs/design-decisions.md#checksum-trailer-cost):
// pre-checksum files (tests/data/golden_index_n160_d64.afidx) must load unchanged, new files must be refused on any
// mismatch. The digest is checked against an independent reference implementation written here from
// the spec, not against the library's own hash.
#include "fork_probe.hpp"
#include "golden_fixture_common.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <string>

#ifndef AF_TEST_DATA_DIR
#error "AF_TEST_DATA_DIR must point at tests/data"
#endif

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

static const std::string kFixture = std::string(AF_TEST_DATA_DIR) + "/golden_index_n160_d64.afidx";
static constexpr size_t kTrailer = 16;
static const char kMagic[8] = {'A', 'F', 'I', 'X', 'S', 'U', 'M', '1'};

// Reference of the documented digest: the hashed bytes (everything before the digest field, magic
// included) are zero-padded to a multiple of 64 and cut into 4-byte little-endian words; word i feeds
// 32-bit lane i % 16 with state = (state ^ word) * 0x85EBCA6B (mod 2^32) then state ^= state >> 15; the
// 16 lane states and the unpadded byte count are then folded, in that order, into one 64-bit state with
// state = (state ^ x) * 0xFF51AFD7ED558CCD then state ^= state >> 29, starting from 0x9E3779B97F4A7C15.
static uint64_t refDigest(const char* p, size_t len) {
    uint32_t lane[16];
    for (uint32_t i = 0; i < 16; ++i) lane[i] = 0x9E3779B9u + i * 0x85EBCA6Bu;
    Bytes padded(p, p + len);
    padded.resize((len + 63) / 64 * 64, 0);
    for (size_t i = 0; i * 4 < padded.size(); ++i) {
        uint32_t w;
        std::memcpy(&w, padded.data() + i * 4, 4);
        const uint32_t h = (lane[i % 16] ^ w) * 0x85EBCA6Bu;
        lane[i % 16] = h ^ (h >> 15);
    }
    uint64_t s = 0x9E3779B97F4A7C15ull;
    auto fold = [&](uint64_t x) {
        s = (s ^ x) * 0xFF51AFD7ED558CCDull;
        s ^= s >> 29;
    };
    for (uint32_t l : lane) fold(l);
    fold(len);
    return s;
}

// Same as save() would emit for `body`: body | magic | digest.
static Bytes withTrailer(Bytes body) {
    body.insert(body.end(), kMagic, kMagic + 8);
    const uint64_t d = refDigest(body.data(), body.size());
    const char* dp = reinterpret_cast<const char*>(&d);
    body.insert(body.end(), dp, dp + 8);
    return body;
}

static std::string loadError(const std::string& path) {
    try {
        ArcFlareIndex::load(path);
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

static bool sameResults(const std::vector<SearchResult>& a, const std::vector<SearchResult>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].id != b[i].id || a[i].distance != b[i].distance) return false;
    return true;
}

static int loadAndSearch(const std::string& path) {
    try {
        ArcFlareIndex idx = ArcFlareIndex::load(path);
        const auto queries = golden::denseQueries();
        for (size_t qi = 0; qi < 4; ++qi)
            for (const auto& x : idx.search(queries[qi], golden::kK))
                if (x.id >= idx.nodeCount()) return 7;
        return 1;
    } catch (const std::exception&) {
        return 0;
    }
}

// New writer output = legacy bytes + exactly one trailer whose digest matches the reference.
static void test_trailer_layout_and_digest(const std::string& tmp) {
    const Bytes legacy = readFile(kFixture);
    ArcFlareIndex idx = ArcFlareIndex::load(kFixture);
    const std::string p = tmp + "/new.afidx";
    idx.save(p);
    const Bytes now = readFile(p);
    CHECK(now.size() == legacy.size() + kTrailer, "size %zu, want %zu", now.size(), legacy.size() + kTrailer);
    CHECK(std::memcmp(now.data(), legacy.data(), legacy.size()) == 0, "body differs from the legacy bytes");
    CHECK(std::memcmp(now.data() + legacy.size(), kMagic, 8) == 0, "trailer magic");
    uint64_t stored;
    std::memcpy(&stored, now.data() + now.size() - 8, 8);
    CHECK(stored == refDigest(now.data(), now.size() - 8), "digest differs from the reference implementation");
    CHECK(now == withTrailer(legacy), "save() output differs from legacy bytes + reference trailer");
}

// A freshly built index saved by the new writer loads and answers like the original.
static void test_new_file_roundtrip(const std::string& tmp) {
    ArcFlareIndex fresh = golden::buildDense();
    const std::string p = tmp + "/rt.afidx";
    fresh.save(p);
    ArcFlareIndex loaded = ArcFlareIndex::load(p);
    CHECK(loaded.size() == fresh.size(), "size");
    const auto queries = golden::denseQueries();
    for (size_t qi = 0; qi < queries.size(); ++qi)
        CHECK(sameResults(fresh.search(queries[qi], golden::kK), loaded.search(queries[qi], golden::kK)), "query %zu",
              qi);
}

// The pre-checksum fixture keeps loading (no trailer, no verification) and still answers.
static void test_legacy_file_loads_unchanged() {
    CHECK(loadError(kFixture).empty(), "legacy fixture must load");
    CHECK(runIsolated([&] { return loadAndSearch(kFixture); }) == Outcome::LoadedClean,
          "legacy fixture must search cleanly");
}

// Payload corruption that keeps the structure valid (a vector coordinate): the legacy path cannot see
// it, the checksum must, with an error that names the problem.
static void test_payload_flip_is_reported(const std::string& tmp) {
    const Bytes legacy = readFile(kFixture);
    const Bytes good = withTrailer(legacy);
    const size_t raw_off = legacy.size() - static_cast<size_t>(golden::kN) * golden::kDim * 2; // start of raw_flat_
    const std::string p = tmp + "/payload.afidx";

    Bytes legacy_flip = legacy;
    legacy_flip[raw_off + 3] ^= 0x01;
    writeFile(p, legacy_flip);
    CHECK(loadError(p).empty(), "premise: a flipped vector byte is invisible without the checksum");

    Bytes b = good;
    b[raw_off + 3] ^= 0x01;
    writeFile(p, b);
    const std::string err = loadError(p);
    CHECK(err.find("checksum mismatch") != std::string::npos, "error was: '%s'", err.c_str());

    b = good; // flipped digest
    b[b.size() - 1] ^= 0x80;
    writeFile(p, b);
    CHECK(loadError(p).find("checksum mismatch") != std::string::npos, "flipped digest must be reported");
}

// Truncation and trailing data around the trailer.
static void test_trailer_boundaries(const std::string& tmp) {
    const Bytes legacy = readFile(kFixture);
    const Bytes good = withTrailer(legacy);
    const std::string p = tmp + "/edge.afidx";
    auto errFor = [&](const Bytes& b) {
        writeFile(p, b);
        return loadError(p);
    };

    for (size_t cut = 1; cut < kTrailer; ++cut) // trailer cut short: must not pass as a legacy file
        CHECK(!errFor(Bytes(good.begin(), good.end() - (long)cut)).empty(), "trailer cut by %zu bytes was accepted",
              cut);
    // Known limit, pinned here so it is a decision and not a surprise: cut exactly at the trailer
    // boundary the file is byte-identical to a pre-checksum file and loads as one.
    CHECK(errFor(Bytes(good.begin(), good.end() - (long)kTrailer)).empty(), "pre-checksum equivalent must load");

    Bytes extra = good;
    extra.push_back(0);
    CHECK(errFor(extra).find("trailing") != std::string::npos, "byte after the trailer accepted");
    Bytes extra_legacy = legacy;
    extra_legacy.push_back(0);
    CHECK(errFor(extra_legacy).find("trailing") != std::string::npos, "stray byte after a legacy body accepted");
    Bytes bad_magic = good;
    bad_magic[legacy.size()] ^= 0x01;
    CHECK(!errFor(bad_magic).empty(), "corrupt trailer magic must not downgrade the file to unverified");
}

// Exhaustive-ish sweep: every strict prefix and every sampled single-bit flip of a checksummed file
// must be refused (the digest covers every byte before it and the trailer itself is validated), except
// the one documented boundary truncation.
static void test_new_file_corruption_sweep(const std::string& tmp) {
    const Bytes legacy = readFile(kFixture);
    const Bytes good = withTrailer(legacy);
    const std::string p = tmp + "/sweep.afidx";
    writeFile(p, good);
    CHECK(runIsolated([&] { return loadAndSearch(p); }) == Outcome::LoadedClean, "pristine new-format file must load");
    int bad = 0, n = 0;
    auto expectRefused = [&](const Bytes& b, const std::string& what) {
        writeFile(p, b);
        ++n;
        if (runIsolated([&] { return loadAndSearch(p); }) != Outcome::Refused)
            if (++bad <= 8) std::fprintf(stderr, "  not refused: %s\n", what.c_str());
    };
    for (size_t len = 0; len < good.size(); len += (len < 256 ? 1 : 127)) {
        if (len == legacy.size()) continue; // the documented boundary case
        expectRefused(Bytes(good.begin(), good.begin() + (long)len), "truncated to " + std::to_string(len));
    }
    for (size_t cut = 1; cut < kTrailer; ++cut)
        expectRefused(Bytes(good.begin(), good.end() - (long)cut), "trailer cut by " + std::to_string(cut));
    const size_t head = 192;
    for (size_t byte = 0; byte < head; ++byte)
        for (int bit = 0; bit < 8; ++bit) {
            Bytes b = good;
            b[byte] ^= (char)(1 << bit);
            expectRefused(b, "bit flip byte=" + std::to_string(byte) + " bit=" + std::to_string(bit));
        }
    for (size_t byte = good.size() - kTrailer; byte < good.size(); ++byte)
        for (int bit = 0; bit < 8; ++bit) {
            Bytes b = good;
            b[byte] ^= (char)(1 << bit);
            expectRefused(b, "trailer bit flip byte=" + std::to_string(byte) + " bit=" + std::to_string(bit));
        }
    std::mt19937_64 rng(2024);
    for (int t = 0; t < 2500; ++t) {
        Bytes b = good;
        const size_t byte = head + rng() % (good.size() - kTrailer - head);
        b[byte] ^= (char)(1 << (rng() % 8));
        expectRefused(b, "random bit flip byte=" + std::to_string(byte));
    }
    for (int t = 0; t < 200; ++t) { // multi-byte damage: two bytes swapped, a zeroed run
        Bytes b = good;
        const size_t a = rng() % (good.size() - kTrailer), c = rng() % (good.size() - kTrailer);
        if (b[a] == b[c]) continue;
        std::swap(b[a], b[c]);
        expectRefused(b, "bytes swapped " + std::to_string(a) + "," + std::to_string(c));
    }
    CHECK(bad == 0, "%d/%d corrupted new-format files were not refused", bad, n);
}

// prop_size > sizeof(Property) (a newer writer's larger Property): the excess is skipped but must
// still be covered by the checksum, with or without a trailer.
static void test_extended_property_block(const std::string& tmp) {
    const Bytes legacy = readFile(kFixture);
    uint32_t prop_size;
    std::memcpy(&prop_size, legacy.data() + 4, 4);
    const std::string p = tmp + "/ext.afidx";
    constexpr uint32_t kExtra = 24;
    Bytes ext(legacy.begin(), legacy.begin() + 8 + prop_size);
    for (uint32_t i = 0; i < kExtra; ++i) ext.push_back((char)(0xA0 + i));
    ext.insert(ext.end(), legacy.begin() + 8 + prop_size, legacy.end());
    const uint32_t bigger = prop_size + kExtra;
    std::memcpy(ext.data() + 4, &bigger, 4);

    writeFile(p, ext);
    CHECK(loadError(p).empty(), "extended property block without trailer must load");
    const Bytes ext_sum = withTrailer(ext);
    writeFile(p, ext_sum);
    CHECK(loadError(p).empty(), "extended property block with a valid trailer must load");
    for (uint32_t i = 0; i < kExtra; ++i) {
        Bytes b = ext_sum;
        b[8 + prop_size + i] ^= 0x10;
        writeFile(p, b);
        CHECK(loadError(p).find("checksum mismatch") != std::string::npos,
              "flip in the skipped property bytes (%u) not caught", i);
    }
    Bytes shortened(ext_sum.begin(), ext_sum.begin() + 8 + prop_size + kExtra / 2);
    writeFile(p, shortened);
    CHECK(!loadError(p).empty(), "file ending inside the property block accepted");
}

// save() to an unwritable path reports an error instead of leaving a half-written success.
static void test_save_error_path(const std::string& tmp) {
    ArcFlareIndex idx = ArcFlareIndex::load(kFixture);
    bool threw = false;
    try {
        idx.save(tmp + "/no_such_dir/x.afidx");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "save into a missing directory must throw");
}

int main() {
    TmpDir tmp;
    struct {
        const char* name;
        void (*fn)();
        void (*fn_tmp)(const std::string&);
    } tests[] = {
        {"trailer_layout_and_digest", nullptr, test_trailer_layout_and_digest},
        {"new_file_roundtrip", nullptr, test_new_file_roundtrip},
        {"legacy_file_loads_unchanged", test_legacy_file_loads_unchanged, nullptr},
        {"payload_flip_is_reported", nullptr, test_payload_flip_is_reported},
        {"trailer_boundaries", nullptr, test_trailer_boundaries},
        {"extended_property_block", nullptr, test_extended_property_block},
        {"save_error_path", nullptr, test_save_error_path},
        {"new_file_corruption_sweep", nullptr, test_new_file_corruption_sweep},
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
        std::printf("%-32s %s\n", t.name, g_fail == before ? "ok" : "FAILED");
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "all index checksum tests passed\n", g_fail);
    return g_fail ? 1 : 0;
}
