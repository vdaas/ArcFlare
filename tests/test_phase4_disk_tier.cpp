#include "arcflare/SearchContext.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/HnswBuild.hpp"

#include "test_common.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace ArcFlare;

static void test_disk_tier_parity_and_dynamic() {
    const int N = 400, D = 64;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<float>> data(N, std::vector<float>(D));
    for (auto& r : data)
        for (float& x : r) x = nd(rng);

    const std::string dir = "/tmp/af_test_p4_disk_" + std::to_string(getpid());
    fs::remove_all(dir);
    fs::create_directories(dir);

    for (MetricType m : {MetricType::L2, MetricType::Angular, MetricType::InnerProduct}) {
        ArcFlareIndex::Property prop;
        prop.dimension = D;
        prop.metric = m;
        prop.max_edges = 24;
        prop.k_clusters = 16;
        prop.n_entry_points = 4;
        prop.n_search_threads = 2;

        ArcFlareIndex idx = qcbtest::buildMTWithProp(data, D, prop, true, 1);
        if (m != MetricType::InnerProduct) {
            HnswBuildParams hp;
            hp.M = 16;
            hp.ef_construction = 64;
            hp.n_threads = 2;
            buildHnswGraph(idx, hp);
            idx.buildSQ4U();
        }

        SearchParameters sp;
        sp.k = 10;
        sp.ef = 48;
        sp.rerank_n = 32;
        if (m != MetricType::InnerProduct) {
            sp.hnsw_seed = true;
            sp.sq4u = true;
            sp.beam_mode = BeamMode::SQ4U;
        }
        SearchContext ctx;
        std::vector<std::vector<SearchResult>> ref(10);
        for (int qi = 0; qi < 10; ++qi) {
            ref[static_cast<size_t>(qi)] = idx.search(data[static_cast<size_t>(qi * 11)], sp, ctx);
        }

        const std::string disk_path = dir + "/raw_" + std::to_string(static_cast<int>(m)) + ".bin";
        idx.enableMmapRawStore(disk_path);
        assert(idx.hasDiskRawStore());
        assert(idx.rawFlat() == nullptr);

        for (int qi = 0; qi < 10; ++qi) {
            auto got = idx.searchDiskRerank(data[static_cast<size_t>(qi * 11)], sp, ctx);
            assert(got.size() == ref[static_cast<size_t>(qi)].size());
            assert(got[0].id == ref[static_cast<size_t>(qi)][0].id);
            assert(std::fabs(got[0].distance - ref[static_cast<size_t>(qi)][0].distance) <=
                   1e-4f * (1.0f + std::fabs(ref[static_cast<size_t>(qi)][0].distance)));
            int overlap = 0;
            for (const auto& g : got)
                for (const auto& r : ref[static_cast<size_t>(qi)])
                    if (g.id == r.id) {
                        ++overlap;
                        break;
                    }
            assert(overlap >= 8);
        }

        // Dynamic insert + remove + save/load
        std::vector<float> extra(D);
        for (float& x : extra) x = nd(rng);
        uint32_t nid = idx.insert(extra);
        assert(nid == static_cast<uint32_t>(N));
        assert(idx.rawFlat() == nullptr);
        auto r_extra = idx.search(extra, sp, ctx);
        assert(!r_extra.empty() && r_extra[0].id == nid);

        idx.remove(0);
        idx.save(dir + "/idx_" + std::to_string(static_cast<int>(m)));
        ArcFlareIndex loaded = ArcFlareIndex::load(dir + "/idx_" + std::to_string(static_cast<int>(m)));
        assert(loaded.nodeCount() == static_cast<size_t>(N + 1));
    }

    fs::remove_all(dir);
    printf("[test_phase4] DiskRawStore parity + dynamic insert/remove + save/load ok\n");
}

int main() {
    test_disk_tier_parity_and_dynamic();
    return 0;
}
