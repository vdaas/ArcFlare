// tests/test_rpq_reload.cpp
//
// RoutingPQ survives insert()/insertBatch() + save()/saveMultiTier() + load()/loadMultiTier().
//
// The packed neighbor store (SoAGraph::rpq_*) is derived from the CSR + per-node codes/norms. Online inserts grow
// the graph without refreshing it, and save() folds overflow backlinks into the CSR, so the file written by
// saveMultiTier() has fewer rows than the graph and loadRoutingPQ() rejects it. loadMultiTier() must re-derive the
// store from the validated codes instead of silently dropping RoutingPQ (which disables scan-tier, hnsw_seed and the
// coarse beam on the loaded index).
//
//   A: insert() x N, insertBatch() x M, and remove() each round-trip with RoutingPQ active and a store that matches
//      the loaded CSR and codes nibble-for-nibble.
//   B (negative): no mutation -> store loads verbatim; store file absent -> RoutingPQ stays off (legacy behaviour);
//      truncated store file -> rebuilt; inconsistent codes file -> RoutingPQ off, no crash.
//
// Index internals are reached via `#define private public` around `arcflare/Index.hpp` only.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

#include "arcflare/SoAGraph.hpp"
#include "arcflare/SignQuantizer.hpp"
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"
#include "arcflare/BeamSearcher.hpp"
#include "arcflare/SearchContext.hpp"
#define private public
#include "arcflare/Index.hpp"
#undef private
#include "test_common.hpp"

static int g_failures = 0;
#define EXPECT_TRUE(c)                                                                                                 \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::cerr << __FILE__ << ":" << __LINE__ << " FAIL " #c "\n";                                              \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

using ArcFlare::ArcFlareIndex;
using ArcFlare::SearchContext;
using ArcFlare::SearchParameters;
namespace fs = std::filesystem;

namespace {

constexpr int D = 100, N0 = 1200, K = 10;

ArcFlareIndex::Property makeProp() {
    ArcFlareIndex::Property p;
    p.dimension = D;
    p.n_entry_points = 8;
    p.max_edges = 32;
    p.k_clusters = 32;
    p.metric = ArcFlare::MetricType::L2;
    return p;
}

// Counts nodes whose packed block count or neighbor nibbles/norms disagree with the CSR + codes.
size_t storeMismatches(const ArcFlareIndex& idx) {
    const auto& g = *idx.graph_;
    const int M = g.rpqM();
    const size_t N = g.size();
    if (!idx.hasRoutingPQ() || M != idx.routingPQM() || idx.routing_pq_codes_.size() != N * static_cast<size_t>(M) ||
        idx.routing_pq_norm_sq_.size() != N)
        return N + 1;
    const int planes = (M + 1) / 2;
    const size_t blk_bytes = g.rpqBlockBytes();
    size_t bad = 0;
    for (uint32_t i = 0; i < N; ++i) {
        const auto nbrs = g.getNeighbors(i);
        const uint32_t nblk = g.rpqNumBlocks(i);
        if (nblk != (nbrs.size() + 15u) / 16u) {
            ++bad;
            continue;
        }
        const uint8_t* blocks = g.rpqBlocks(i);
        bool ok = true;
        for (size_t n = 0; n < nbrs.size() && ok; ++n) {
            const uint8_t* blk = blocks + (n / 16) * blk_bytes;
            const size_t pos = n % 16;
            const uint32_t u = nbrs[n];
            for (int s = 0; s < M; ++s) {
                const uint8_t byte = blk[static_cast<size_t>(s / 2) * 16 + (s & 1) * 8 + pos / 2];
                const uint8_t code = (pos & 1) ? (byte >> 4) : (byte & 0x0f);
                if (code != idx.routing_pq_codes_[static_cast<size_t>(u) * M + s]) ok = false;
            }
            uint16_t bf;
            std::memcpy(&bf, blk + static_cast<size_t>(planes) * 16 + pos * sizeof(uint16_t), sizeof(bf));
            if (std::fabs(ArcFlare::bf16_to_float(bf) - idx.routing_pq_norm_sq_[u]) >
                0.05f * idx.routing_pq_norm_sq_[u] + 1e-2f)
                ok = false;
        }
        if (!ok) ++bad;
    }
    return bad;
}

struct Saved {
    std::string dir;
};

Saved saveIdx(const ArcFlareIndex& idx, const char* tag) {
    Saved s{(fs::temp_directory_path() / (std::string("arcflare_rpq_reload_") + tag + "_" + std::to_string(getpid())))
                .string()};
    fs::remove_all(s.dir);
    fs::create_directories(s.dir);
    idx.save(s.dir + "/g");
    idx.saveMultiTier(s.dir);
    return s;
}

ArcFlareIndex loadIdx(const Saved& s) {
    auto L = ArcFlareIndex::load(s.dir + "/g");
    L.loadMultiTier(s.dir);
    return L;
}

// Every inserted point must be its own top-1 after reload (exact fp16 rerank), with a non-degenerate beam.
void expectSearchable(const char* tag, const ArcFlareIndex& L, const std::vector<std::vector<float>>& pts,
                      uint32_t first_id) {
    int self_hit = 0, shallow = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        SearchParameters p;
        p.k = K;
        p.ef = 64;
        SearchContext ctx;
        const auto r = L.search(pts[i], p, ctx);
        if (!r.empty() && r[0].id == first_id + static_cast<uint32_t>(i)) ++self_hit;
        if (ctx.stats.visits < 4) ++shallow;
    }
    std::cout << "[" << tag << " self_top1=" << self_hit << "/" << pts.size() << " shallow=" << shallow << "] ";
    EXPECT_TRUE(self_hit == static_cast<int>(pts.size()));
    EXPECT_TRUE(shallow == 0);
}

void runMutation(const char* tag, int mode, const std::vector<std::vector<float>>& base,
                 const std::vector<std::vector<float>>& extra) {
    std::cout << "[A " << tag << "] " << std::flush;
    const int before = g_failures;
    auto idx = qcbtest::buildMTWithProp(base, D, makeProp(), true, 1);
    EXPECT_TRUE(idx.hasRoutingPQ());
    EXPECT_TRUE(storeMismatches(idx) == 0);
    if (mode == 0)
        for (const auto& e : extra) idx.insert(e);
    if (mode == 1) {
        auto f = qcbtest::flatFromVecs(extra);
        idx.insertBatch(f.data(), static_cast<int>(extra.size()), 1);
    }
    if (mode == 2)
        for (uint32_t i = 0; i < 5; ++i) idx.remove(i * 97 + 3);
    const auto s = saveIdx(idx, tag);
    const auto L = loadIdx(s);
    EXPECT_TRUE(L.hasMultiTier());
    EXPECT_TRUE(L.hasRoutingPQ());
    EXPECT_TRUE(L.graph_->size() == idx.graph_->size());
    EXPECT_TRUE(L.graph_->rpqM() == idx.graph_->rpqM());
    EXPECT_TRUE(storeMismatches(L) == 0);
    if (mode != 2) expectSearchable(tag, L, extra, static_cast<uint32_t>(N0));
    fs::remove_all(s.dir);
    std::cout << (g_failures == before ? "ok" : "FAILED") << "\n";
}

void runNegative(const std::vector<std::vector<float>>& base) {
    // B1: no mutation -> store file is valid and loads verbatim.
    {
        std::cout << "[B no-mutation] " << std::flush;
        const int before = g_failures;
        auto idx = qcbtest::buildMTWithProp(base, D, makeProp(), true, 1);
        const auto s = saveIdx(idx, "nomut");
        const auto L = loadIdx(s);
        EXPECT_TRUE(L.hasRoutingPQ());
        EXPECT_TRUE(storeMismatches(L) == 0);
        size_t differing = 0;
        for (uint32_t i = 0; i < idx.graph_->size(); ++i) {
            const size_t nb = idx.graph_->rpqNumBlocks(i);
            if (L.graph_->rpqNumBlocks(i) != nb ||
                std::memcmp(L.graph_->rpqBlocks(i), idx.graph_->rpqBlocks(i), nb * idx.graph_->rpqBlockBytes()) != 0)
                ++differing;
        }
        EXPECT_TRUE(differing == 0);
        fs::remove_all(s.dir);
        std::cout << (g_failures == before ? "ok" : "FAILED") << "\n";
    }
    // B2: store file absent -> legacy behaviour (RoutingPQ off), nothing is rebuilt.
    {
        std::cout << "[B store-absent] " << std::flush;
        const int before = g_failures;
        auto idx = qcbtest::buildMTWithProp(base, D, makeProp(), true, 1);
        const auto s = saveIdx(idx, "absent");
        fs::remove(s.dir + "/mt_routing_pq_store.bin");
        const auto L = loadIdx(s);
        EXPECT_TRUE(!L.hasRoutingPQ());
        fs::remove_all(s.dir);
        std::cout << (g_failures == before ? "ok" : "FAILED") << "\n";
    }
    // B3: truncated store file (still present) -> rejected by loadRoutingPQ, re-derived from the codes.
    {
        std::cout << "[B store-truncated] " << std::flush;
        const int before = g_failures;
        auto idx = qcbtest::buildMTWithProp(base, D, makeProp(), true, 1);
        const auto s = saveIdx(idx, "trunc");
        const std::string p = s.dir + "/mt_routing_pq_store.bin";
        fs::resize_file(p, fs::file_size(p) / 2);
        const auto L = loadIdx(s);
        EXPECT_TRUE(L.hasRoutingPQ());
        EXPECT_TRUE(storeMismatches(L) == 0);
        fs::remove_all(s.dir);
        std::cout << (g_failures == before ? "ok" : "FAILED") << "\n";
    }
    // B4: codes file row count disagrees with the graph -> not trusted, RoutingPQ off (no rebuild, no crash).
    {
        std::cout << "[B codes-inconsistent] " << std::flush;
        const int before = g_failures;
        auto idx = qcbtest::buildMTWithProp(base, D, makeProp(), true, 1);
        const auto s = saveIdx(idx, "badcodes");
        {
            std::fstream f(s.dir + "/mt_routing_pq_codes.bin", std::ios::in | std::ios::out | std::ios::binary);
            const uint64_t wrong = static_cast<uint64_t>(base.size()) - 1;
            f.write(reinterpret_cast<const char*>(&wrong), sizeof(wrong));
        }
        const auto L = loadIdx(s);
        EXPECT_TRUE(!L.hasRoutingPQ());
        fs::remove_all(s.dir);
        std::cout << (g_failures == before ? "ok" : "FAILED") << "\n";
    }
}

} // namespace

int main() {
    const auto base = qcbtest::clusteredVecs(N0, D, 11);
    const auto extra = qcbtest::clusteredVecs(64, D, 99);
    runMutation("insert", 0, base, extra);
    runMutation("insertBatch", 1, base, extra);
    runMutation("remove", 2, base, extra);
    runNegative(base);
    if (g_failures) {
        std::cerr << g_failures << " FAILURES\n";
        return 1;
    }
    std::cout << "ALL RPQ RELOAD TESTS PASSED\n";
    return 0;
}
