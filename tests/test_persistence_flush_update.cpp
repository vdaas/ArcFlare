// tests/test_persistence_flush_update.cpp
// Round-trip verification for save/load gaps (RaBitQFS, fp32_rerank, QuantizedMedoidRouter,
// TagIndex, UnifiedMetaDisk v2 + v1 backward compat), BinaryIndex checksum, atomic writes,
// flush(), and update()/updateBinary().

#include "arcflare/ArcFlare.hpp"
#include "arcflare/BinaryIndex.hpp"
#include "arcflare/Filter.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace ArcFlare;

namespace {

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        static uint64_t seq = 0;
        path = fs::temp_directory_path() /
               (std::string("af_pfu_") + tag + "_" + std::to_string(::getpid()) + "_" + std::to_string(seq++));
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string str() const { return path.string(); }
};

std::vector<float> makeVectors(size_t n, int dim, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(n * static_cast<size_t>(dim));
    for (auto& x : v) x = dist(rng);
    return v;
}

std::vector<uint8_t> makeBinaryVectors(size_t n, size_t row_bytes, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> v(n * row_bytes);
    for (auto& x : v) x = static_cast<uint8_t>(rng() & 0xFFu);
    return v;
}

void assertSameResults(const std::vector<SearchResult>& a, const std::vector<SearchResult>& b, const char* label) {
    if (a.size() != b.size()) {
        std::cerr << "[" << label << "] size mismatch: " << a.size() << " vs " << b.size() << "\n";
        std::abort();
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].id != b[i].id || std::memcmp(&a[i].distance, &b[i].distance, sizeof(float)) != 0) {
            std::cerr << "[" << label << "] mismatch at rank " << i << ": (" << a[i].id << ", " << a[i].distance
                      << ") vs (" << b[i].id << ", " << b[i].distance << ")\n";
            std::abort();
        }
    }
}

void flipByte(const fs::path& p, size_t offset) {
    std::fstream f(p, std::ios::binary | std::ios::in | std::ios::out);
    assert(f.is_open());
    f.seekg(static_cast<std::streamoff>(offset));
    char b = 0;
    f.read(&b, 1);
    assert(f);
    b ^= 0x5A;
    f.seekp(static_cast<std::streamoff>(offset));
    f.write(&b, 1);
    f.flush();
    assert(f);
}

void expectLoadThrows(const std::string& dir, const char* label) {
    bool threw = false;
    try {
        auto idx = Index::load(dir);
        (void)idx;
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw) {
        std::cerr << "[" << label << "] expected Index::load to throw on corruption!\n";
        std::abort();
    }
}

void assertNoTempFiles(const fs::path& dir) {
    for (const auto& entry : fs::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        assert(name.find(".tmp.") == std::string::npos);
    }
}

void testRaBitQFS() {
    for (int dim : {128, 320}) {
        const size_t N = 500;
        const size_t nq = 20;
        auto data = makeVectors(N, dim, 100 + static_cast<uint64_t>(dim));
        auto queries = makeVectors(nq, dim, 200 + static_cast<uint64_t>(dim));

        Config cfg;
        cfg.dimension = dim;
        cfg.metric = Metric::L2;
        cfg.m = 16;
        cfg.ef_construction = 80;
        cfg.quantization = Quantization::RaBitQFS;
        cfg.advanced.n_threads = 1;

        Index idx(cfg);
        idx.build(data.data(), N);
        assert(idx.rawDense()->hasRaBitQFS());

        SearchConfig sc;
        sc.k = 10;
        sc.ef = 64;
        sc.n_threads = 1;
        auto before = idx.searchBatch(queries.data(), nq, sc);

        TempDir tmp("rabitqfs");
        idx.save(tmp.str());
        assert(fs::exists(tmp.path / "mt_rabitqfs.bin"));
        assertNoTempFiles(tmp.path);

        Index loaded = Index::load(tmp.str());
        assert(loaded.rawDense()->hasRaBitQFS());
        auto after = loaded.searchBatch(queries.data(), nq, sc);
        for (size_t q = 0; q < nq; ++q) assertSameResults(before[q], after[q], "RaBitQFS");

        flipByte(tmp.path / "mt_rabitqfs.bin", 32);
        expectLoadThrows(tmp.str(), "RaBitQFS corrupt");
    }
    std::printf("PASS testRaBitQFS\n");
}

void testFp32Rerank() {
    for (Metric m : {Metric::L2, Metric::Cosine, Metric::InnerProduct}) {
        const int dim = 64;
        const size_t N = 400;
        const size_t nq = 16;
        auto data = makeVectors(N, dim, 300 + static_cast<uint64_t>(m));
        auto queries = makeVectors(nq, dim, 400 + static_cast<uint64_t>(m));

        Config cfg;
        cfg.dimension = dim;
        cfg.metric = m;
        cfg.m = 16;
        cfg.ef_construction = 80;
        cfg.quantization = Quantization::SQ4U;
        cfg.advanced.fp32_rerank = true;
        cfg.advanced.n_threads = 1;

        Index idx(cfg);
        idx.build(data.data(), N);
        assert(idx.rawDense()->hasRawF32());

        SearchConfig sc;
        sc.k = 10;
        sc.ef = 64;
        sc.n_threads = 1;
        auto before = idx.searchBatch(queries.data(), nq, sc);

        TempDir tmp("fp32");
        idx.save(tmp.str());
        assert(fs::exists(tmp.path / "mt_raw_f32.bin"));
        assertNoTempFiles(tmp.path);

        Index loaded = Index::load(tmp.str());
        assert(loaded.rawDense()->hasRawF32());
        assert(loaded.config().advanced.fp32_rerank);
        auto after = loaded.searchBatch(queries.data(), nq, sc);
        for (size_t q = 0; q < nq; ++q) assertSameResults(before[q], after[q], "fp32_rerank");

        flipByte(tmp.path / "mt_raw_f32.bin", 32);
        expectLoadThrows(tmp.str(), "fp32_rerank corrupt");
    }
    std::printf("PASS testFp32Rerank\n");
}

void testMedoidRouter() {
    for (auto [dim, k_clusters] : std::vector<std::pair<int, int>>{{64, 16}, {384, 64}}) {
        const size_t N = 600;
        const size_t nq = 12;
        auto data = makeVectors(N, dim, 500 + static_cast<uint64_t>(dim));
        auto queries = makeVectors(nq, dim, 600 + static_cast<uint64_t>(dim));

        Config cfg;
        cfg.dimension = dim;
        cfg.metric = Metric::L2;
        cfg.m = 16;
        cfg.ef_construction = 80;
        cfg.quantization = Quantization::RaBitQFS;
        cfg.advanced.emeans_clusters = k_clusters;
        cfg.advanced.n_threads = 1;

        Index idx(cfg);
        idx.build(data.data(), N);
        assert(idx.rawDense()->hasMedoidRouter());

        SearchConfig sc;
        sc.k = 10;
        sc.ef = 64;
        sc.n_threads = 1;
        auto before = idx.searchBatch(queries.data(), nq, sc);

        TempDir tmp("medoid");
        idx.save(tmp.str());
        assert(fs::exists(tmp.path / "mt_medoid_router.bin"));
        assertNoTempFiles(tmp.path);

        Index loaded = Index::load(tmp.str());
        assert(loaded.rawDense()->hasMedoidRouter());
        assert(loaded.config().advanced.emeans_clusters == k_clusters);
        auto after = loaded.searchBatch(queries.data(), nq, sc);
        for (size_t q = 0; q < nq; ++q) assertSameResults(before[q], after[q], "MedoidRouter");

        flipByte(tmp.path / "mt_medoid_router.bin", 32);
        expectLoadThrows(tmp.str(), "MedoidRouter corrupt");
    }
    std::printf("PASS testMedoidRouter\n");
}

void testTagIndex() {
    const size_t N = 6000;
    const int dim = 32;
    auto data = makeVectors(N, dim, 700);

    Config cfg;
    cfg.dimension = dim;
    cfg.metric = Metric::L2;
    cfg.m = 16;
    cfg.ef_construction = 60;
    cfg.quantization = Quantization::SQ4U;
    cfg.advanced.n_threads = 2;

    Index idx(cfg);
    idx.build(data.data(), N);

    // Tag 0: 5500 docs (triggers TagSubGraph + sg_coloc >= 5000).
    // Tag 1: 300 docs (triggers small_packed_arena).
    // Tag 2: 30 docs (exact scan).
    std::vector<uint64_t> doc_indptr(N + 1, 0);
    std::vector<uint32_t> doc_tags;
    for (size_t i = 0; i < N; ++i) {
        if (i < 5500) doc_tags.push_back(0);
        if (i % 20 == 0) doc_tags.push_back(1);
        if (i % 200 == 0) doc_tags.push_back(2);
        doc_indptr[i + 1] = doc_tags.size();
    }
    idx.buildTags(doc_indptr.data(), doc_tags.data(), N, 3);

    const size_t nq = 3;
    std::vector<float> qdata(data.begin(), data.begin() + static_cast<ptrdiff_t>(nq * dim));
    std::vector<uint64_t> q_indptr = {0, 1, 2, 3};
    std::vector<uint32_t> q_tags = {0, 1, 2};

    SearchConfig sc;
    sc.k = 5;
    sc.ef = 64;
    sc.n_threads = 1;
    std::vector<uint32_t> ids_before(nq * sc.k, UINT32_MAX), ids_after(nq * sc.k, UINT32_MAX);
    std::vector<float> dists_before(nq * sc.k, 0.0f), dists_after(nq * sc.k, 0.0f);
    idx.searchBatchTags(qdata.data(), nq, q_indptr.data(), q_tags.data(), sc, ids_before.data(), dists_before.data());

    TempDir tmp("tags");
    idx.save(tmp.str());
    assert(fs::exists(tmp.path / "mt_tags.bin"));
    assertNoTempFiles(tmp.path);

    Index loaded = Index::load(tmp.str());
    loaded.searchBatchTags(qdata.data(), nq, q_indptr.data(), q_tags.data(), sc, ids_after.data(), dists_after.data());
    assert(ids_before == ids_after);
    assert(std::memcmp(dists_before.data(), dists_after.data(), dists_before.size() * sizeof(float)) == 0);

    flipByte(tmp.path / "mt_tags.bin", 32);
    expectLoadThrows(tmp.str(), "TagIndex corrupt");
    std::printf("PASS testTagIndex\n");
}

void testUnifiedMetaV2AndV1Compat() {
    const int dim = 64;
    const size_t N = 300;
    auto data = makeVectors(N, dim, 800);

    Config cfg;
    cfg.dimension = dim;
    cfg.metric = Metric::L2;
    cfg.m = 16;
    cfg.ef_construction = 80;
    cfg.quantization = Quantization::SQ4U;
    cfg.advanced.coloc_ram_cap_bytes = 64ULL << 20;
    cfg.advanced.emeans_clusters = 8;
    cfg.advanced.sq4u_layout = sq42u::Sq4uLayout::Mixed42b;
    cfg.advanced.rabitq_fs_bits = 2;
    cfg.advanced.rabitq_fs_dim = 64;
    cfg.advanced.quantized_build = true;
    cfg.advanced.shuffle_order = true;
    cfg.advanced.refine_passes = 1;
    cfg.advanced.refine_alpha = 1.2f;
    cfg.advanced.fp32_rerank = true;
    cfg.advanced.n_threads = 1;

    Index idx(cfg);
    idx.build(data.data(), N);

    TempDir tmp("metav2");
    idx.save(tmp.str());

    Index loaded = Index::load(tmp.str());
    const auto& adv = loaded.config().advanced;
    assert(adv.coloc_ram_cap_bytes == (64ULL << 20));
    assert(adv.emeans_clusters == 8);
    assert(adv.sq4u_layout == sq42u::Sq4uLayout::Mixed42b);
    assert(adv.rabitq_fs_bits == 2);
    assert(adv.rabitq_fs_dim == 64);
    assert(adv.quantized_build == true);
    assert(adv.shuffle_order == true);
    assert(adv.refine_passes == 1);
    assert(std::fabs(adv.refine_alpha - 1.2f) < 1e-6f);
    assert(adv.fp32_rerank == true);
    assert(loaded.rawDense()->hasRawF32());
    assert(loaded.rawDense()->hasMedoidRouter());

    loaded.rebalance();
    assert(loaded.rawDense()->hasRawF32());
    assert(loaded.rawDense()->hasMedoidRouter());
    SearchConfig sc;
    sc.k = 5;
    sc.ef = 64;
    auto hits = loaded.search(data.data(), sc);
    assert(!hits.empty() && hits[0].id == 0);

    // Corrupt v2 extension checksum -> must throw.
    const fs::path meta_path = tmp.path / "arcflare_unified.meta";
    const size_t full_sz = static_cast<size_t>(fs::file_size(meta_path));
    {
        TempDir tmp_bad("metav2_bad");
        idx.save(tmp_bad.str());
        flipByte(tmp_bad.path / "arcflare_unified.meta", full_sz - 12);
        expectLoadThrows(tmp_bad.str(), "UnifiedMetaDisk v2 corrupt");
    }

    // Legacy v1 backward compatibility: truncate to v1 size (96 bytes) and set version=1.
    {
        TempDir tmp_v1("metav1");
        idx.save(tmp_v1.str());
        const fs::path mp = tmp_v1.path / "arcflare_unified.meta";
        std::vector<uint8_t> raw(full_sz);
        {
            std::ifstream in(mp, std::ios::binary);
            in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(full_sz));
            assert(in);
        }
        // UnifiedMetaDisk is 104 bytes before v2 ext (let's compute exact v1 size = full_sz - 48).
        constexpr size_t kV2ExtBytes = 48;
        assert(full_sz > kV2ExtBytes + 8);
        raw.resize(full_sz - kV2ExtBytes);
        uint32_t v1 = 1u;
        std::memcpy(raw.data() + 4, &v1, 4);
        {
            std::ofstream out(mp, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            assert(out);
        }
        Index lv1 = Index::load(tmp_v1.str());
        assert(lv1.size() == N);
    }
    std::printf("PASS testUnifiedMetaV2AndV1Compat\n");
}

void testBinaryChecksumAndCompat() {
    const int bits = 256;
    const size_t row_bytes = bits / 8;
    const size_t N = 300;
    auto data = makeBinaryVectors(N, row_bytes, 900);

    Config cfg;
    cfg.dimension = bits;
    cfg.metric = Metric::Hamming;
    cfg.m = 16;
    cfg.ef_construction = 80;
    cfg.advanced.n_threads = 1;

    Index idx(cfg);
    idx.buildBinary(data.data(), N);

    SearchConfig sc;
    sc.k = 5;
    sc.ef = 64;
    auto before = idx.searchBinary(data.data(), sc);

    TempDir tmp("binchk");
    idx.save(tmp.str());
    assertNoTempFiles(tmp.path);

    Index loaded = Index::load(tmp.str());
    auto after = loaded.searchBinary(data.data(), sc);
    assertSameResults(before, after, "BinaryIndex");

    // Strip optional 16-byte AFBNCSUM trailer -> legacy pre-checksum load must still work.
    {
        TempDir tmp_legacy("binleg");
        idx.save(tmp_legacy.str());
        const fs::path bp = tmp_legacy.path / "binary.afidx";
        const size_t sz = static_cast<size_t>(fs::file_size(bp));
        fs::resize_file(bp, sz - 16);
        Index leg = Index::load(tmp_legacy.str());
        auto leg_res = leg.searchBinary(data.data(), sc);
        assertSameResults(before, leg_res, "BinaryIndex legacy");
    }

    flipByte(tmp.path / "binary.afidx", 24);
    expectLoadThrows(tmp.str(), "BinaryIndex corrupt");
    std::printf("PASS testBinaryChecksumAndCompat\n");
}

void testUpdateAndMetadataPreservation() {
    const int dim = 32;
    const size_t N = 300;
    for (Metric m : {Metric::L2, Metric::Cosine, Metric::InnerProduct}) {
        auto data = makeVectors(N, dim, 1000 + static_cast<uint64_t>(m));
        Config cfg;
        cfg.dimension = dim;
        cfg.metric = m;
        cfg.m = 16;
        cfg.ef_construction = 80;
        cfg.quantization = Quantization::SQ4U;
        cfg.advanced.fp32_rerank = true;
        cfg.advanced.n_threads = 1;

        Index idx(cfg);
        idx.build(data.data(), N);

        const uint32_t target = 7;
        idx.setAttrInt(target, "group", 42);
        idx.setAttrString(target, "kind", "special");

        // Use a valid replacement vector (within ip_max_norm for InnerProduct).
        std::vector<float> new_vec(static_cast<size_t>(dim), 0.0f);
        if (m == Metric::InnerProduct) {
            // For MIPS, place the updated vector along +e0 near ip_max_norm so it maximizes dot(q, x).
            new_vec[0] = idx.ipMaxNorm() * 0.95f;
        } else {
            new_vec[0] = 10.0f;
            new_vec[1] = -5.0f;
        }
        assert(idx.update(target, new_vec.data()) == true);
        assert(idx.update(999999u, new_vec.data()) == false);

        SearchConfig sc;
        sc.k = 5;
        sc.ef = 64;
        auto hits = idx.search(new_vec.data(), sc);
        assert(!hits.empty() && hits[0].id == target);
        if (m == Metric::L2) assert(hits[0].distance < 1e-3f);

        Filter f = Filter::and_(Filter::eq("group", int64_t{42}), Filter::eq("kind", std::string("special")));
        auto fhits = idx.search(new_vec.data(), f, sc);
        assert(!fhits.empty() && fhits[0].id == target);

        TempDir tmp("upd_dense");
        idx.save(tmp.str());
        Index loaded = Index::load(tmp.str());
        auto lhits = loaded.search(new_vec.data(), f, sc);
        assert(!lhits.empty() && lhits[0].id == target);

        assert(idx.remove(target) == true);
        assert(idx.update(target, new_vec.data()) == false);
    }

    // Binary Hamming update
    {
        const int bits = 128;
        const size_t rb = bits / 8;
        const size_t Nb = 200;
        auto data = makeBinaryVectors(Nb, rb, 1100);
        Config cfg;
        cfg.dimension = bits;
        cfg.metric = Metric::Hamming;
        cfg.m = 16;
        cfg.ef_construction = 80;
        cfg.advanced.n_threads = 1;

        Index idx(cfg);
        idx.buildBinary(data.data(), Nb);

        const uint32_t target = 11;
        idx.setAttrInt(target, "tag", 99);
        std::vector<uint8_t> new_b(rb, 0xAA);
        assert(idx.updateBinary(target, new_b.data()) == true);
        assert(idx.updateBinary(999999u, new_b.data()) == false);

        SearchConfig sc;
        sc.k = 5;
        sc.ef = 64;
        Filter f = Filter::eq("tag", int64_t{99});
        auto hits = idx.searchBinary(new_b.data(), f, sc);
        assert(!hits.empty() && hits[0].id == target && hits[0].distance == 0.0f);

        TempDir tmp("upd_bin");
        idx.save(tmp.str());
        Index loaded = Index::load(tmp.str());
        auto lhits = loaded.searchBinary(new_b.data(), f, sc);
        assert(!lhits.empty() && lhits[0].id == target && lhits[0].distance == 0.0f);

        assert(idx.remove(target) == true);
        assert(idx.updateBinary(target, new_b.data()) == false);
    }
    std::printf("PASS testUpdateAndMetadataPreservation\n");
}

void testFlushInMemoryAndDurable() {
    const int dim = 64;
    const size_t N = 250;
    auto data = makeVectors(N, dim, 1200);

    Config cfg;
    cfg.dimension = dim;
    cfg.metric = Metric::L2;
    cfg.m = 16;
    cfg.ef_construction = 80;
    cfg.quantization = Quantization::RaBitQFS;
    cfg.advanced.n_threads = 1;

    Index idx(cfg);
    idx.build(data.data(), N);

    TempDir dir1("flush1"), dir2("flush2");
    idx.save(dir1.str());
    assert(idx.boundDir() == dir1.str());

    std::vector<float> extra(static_cast<size_t>(dim), 3.25f);
    std::vector<float> upd(static_cast<size_t>(dim), -4.5f);
    const uint32_t new_id = idx.insert(extra.data());
    assert(idx.update(5, upd.data()) == true);
    assert(idx.remove(12) == true);

    idx.flush();
    assertNoTempFiles(dir1.path);
    assert(idx.rawDense()->hasRaBitQFS());

    // Reload from dir1 and verify all mutations persisted durably.
    Index reloaded = Index::load(dir1.str());
    SearchConfig sc;
    sc.k = 5;
    sc.ef = 64;
    auto h_extra = reloaded.search(extra.data(), sc);
    auto h_upd = reloaded.search(upd.data(), sc);
    assert(!h_extra.empty() && h_extra[0].id == new_id);
    assert(!h_upd.empty() && h_upd[0].id == 5);
    assert(reloaded.remove(12) == false); // already removed

    // flush(dir2) rebinds boundDir() and writes atomically to dir2.
    reloaded.flush(dir2.str());
    assert(reloaded.boundDir() == dir2.str());
    assertNoTempFiles(dir2.path);
    Index reloaded2 = Index::load(dir2.str());
    auto h_upd2 = reloaded2.search(upd.data(), sc);
    assert(!h_upd2.empty() && h_upd2[0].id == 5);
    std::printf("PASS testFlushInMemoryAndDurable\n");
}

} // namespace

int main() {
    testRaBitQFS();
    testFp32Rerank();
    testMedoidRouter();
    testTagIndex();
    testUnifiedMetaV2AndV1Compat();
    testBinaryChecksumAndCompat();
    testUpdateAndMetadataPreservation();
    testFlushInMemoryAndDurable();
    std::printf("test_persistence_flush_update: ALL PASSED\n");
    return 0;
}
