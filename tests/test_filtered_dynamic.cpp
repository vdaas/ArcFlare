#include "arcflare/ArcFlare.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <vector>

namespace fs = std::filesystem;
using namespace ArcFlare;

static std::vector<float> make_vecs(size_t n, int d, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> v(n * static_cast<size_t>(d));
    for (auto& x : v) x = dist(rng);
    return v;
}

int main() {
    const size_t N = 500;
    const int D = 32;
    auto data = make_vecs(N, D, 123);
    auto q = make_vecs(1, D, 456);

    const fs::path tmp_unfiltered = fs::temp_directory_path() / "af_test_unfiltered_save";
    const fs::path tmp_filtered = fs::temp_directory_path() / "af_test_filtered_save";
    fs::remove_all(tmp_unfiltered);
    fs::remove_all(tmp_filtered);

    // 1. Unfiltered index leaves filter_scratch == nullptr and writes NO mt_filter_meta.bin
    {
        Config cfg;
        cfg.dimension = D;
        cfg.metric = Metric::L2;
        Index idx(cfg);
        idx.build(data.data(), N);

        SearchConfig sc;
        sc.k = 5;
        sc.ef = 32;
        SearchContext ctx;
        uint32_t ids[5]{};
        float dists[5]{};
        idx.searchInto(q.data(), sc, ctx, ids, dists);
        assert(ctx.filter_scratch == nullptr);
        assert(idx.metadataIfPresent() == nullptr);

        idx.save(tmp_unfiltered.string());
        assert(!fs::exists(tmp_unfiltered / "mt_filter_meta.bin"));

        Index loaded = Index::load(tmp_unfiltered.string());
        assert(loaded.metadataIfPresent() == nullptr);
    }

    // 2. Dynamic insert, remove (tombstone precedence over filter), save & load roundtrip
    {
        Config cfg;
        cfg.dimension = D;
        cfg.metric = Metric::L2;
        Index idx(cfg);
        idx.build(data.data(), N);
        for (uint32_t i = 0; i < N; ++i) idx.setAttrInt(i, "tag", static_cast<int64_t>(i % 4));

        // Remove node 0 and verify it is excluded even when filter matches tag == 0
        assert(idx.remove(0));
        std::vector<uint64_t> all_ones((N + 63u) >> 6, ~0ULL);
        SearchConfig sc;
        sc.k = 10;
        sc.ef = 64;
        auto res = idx.searchFiltered(q.data(), FilterView::fromBitset(all_ones.data(), N, FilterScope::External), sc);
        for (const auto& r : res) assert(r.id != 0);

        // Insert a new vector and attach metadata
        auto extra = make_vecs(1, D, 999);
        uint32_t new_id = idx.insert(extra.data());
        idx.setAttrInt(new_id, "tag", 99);
        auto res_new = idx.searchFiltered(extra.data(), Filter::eq("tag", int64_t{99}), sc);
        if (res_new.size() != 1) {
            std::fprintf(stderr, "DEBUG new_id=%u res_new.size()=%zu idx.size()=%zu\n", new_id, res_new.size(),
                         idx.size());
        }
        assert(res_new.size() == 1);
        assert(res_new[0].id == new_id);

        // Save & reload with metadata
        idx.save(tmp_filtered.string());
        assert(fs::exists(tmp_filtered / "mt_filter_meta.bin"));

        Index loaded = Index::load(tmp_filtered.string());
        assert(loaded.metadataIfPresent() != nullptr);
        auto res_loaded = loaded.searchFiltered(extra.data(), Filter::eq("tag", int64_t{99}), sc);
        assert(res_loaded.size() == 1);
        assert(res_loaded[0].id == new_id);

        // 3. Batch streaming insert + remove + filtered & unfiltered search
        const size_t NB = 200;
        auto batch_vecs = make_vecs(NB, D, 2026);
        const size_t size_before = loaded.size();
        const uint32_t base_id = static_cast<uint32_t>(loaded.rawDense()->nodeCount());
        loaded.insertBatch(batch_vecs.data(), NB, 2);
        assert(loaded.size() == size_before + NB);
        for (size_t i = 0; i < NB; ++i) {
            const uint32_t bid = base_id + static_cast<uint32_t>(i);
            loaded.setAttrInt(bid, "tag", 77);
        }
        auto res_batch_unfiltered = loaded.search(batch_vecs.data(), sc);
        assert(!res_batch_unfiltered.empty() && res_batch_unfiltered[0].id == base_id);
        auto res_batch_filtered = loaded.searchFiltered(batch_vecs.data(), Filter::eq("tag", int64_t{77}), sc);
        assert(!res_batch_filtered.empty() && res_batch_filtered[0].id == base_id);
    }

    fs::remove_all(tmp_unfiltered);
    fs::remove_all(tmp_filtered);
    std::printf("test_filtered_dynamic: ALL PASSED\n");
    return 0;
}
