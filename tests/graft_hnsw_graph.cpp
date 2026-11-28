// tests/graft_hnsw_graph.cpp
// Experiment: graft an hnswlib level-0 adjacency onto an existing ArcFlare index
// to isolate whether ArcFlare's recall gap vs hnswlib is caused by graph
// navigability (edge quality) rather than the ADC/beam scoring path.
//
// Usage: graft_hnsw_graph <arcflare_idx_dir> <hnswlib_bin> <out_idx_dir>
//
// Flow: load ArcFlare (aqindex + multi-tier) -> ArcFlare::graftHnswGraph()
//       (parse hnswlib 0.8.0 saveIndex level-0 links, map labels, and rebuild
//       edges via replaceGraphEdges) -> save aqindex + saveMultiTier to out dir.
//
// The hnswlib graph parser and label-mapping logic live in
// include/arcflare/HnswGraft.hpp so the same code path is reachable from the
// Python SDK (ArcFlare.graft_hnsw).
#include "arcflare/Index.hpp"
#include "arcflare/HnswGraft.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <sys/stat.h>

static double now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <arcflare_idx_dir> <hnswlib_bin> <out_idx_dir>\n", argv[0]);
        return 1;
    }
    const std::string in_dir      = argv[1];
    const std::string hnsw_bin    = argv[2];
    const std::string out_dir     = argv[3];
    const std::string reorder_str = (argc > 4) ? argv[4] : "none";

    double t0 = now_sec();
    fprintf(stderr, "[Load] aqindex from %s\n", in_dir.c_str());
    auto idx = ArcFlare::ArcFlareIndex::load(in_dir + "/aqindex");
    fprintf(stderr, "  loaded N=%zu in %.2fs\n", idx.size(), now_sec() - t0);

    t0 = now_sec();
    fprintf(stderr, "[Load] loadMultiTier...\n");
    idx.loadMultiTier(in_dir);
    fprintf(stderr, "  loadMultiTier done in %.2fs  routingPQ=%d\n",
            now_sec() - t0, (int)idx.hasRoutingPQ());

    try {
        // .adj = generic row-indexed adjacency dump (e.g. NGT-ONNG export);
        // anything else is parsed as an hnswlib saveIndex file.
        if (hnsw_bin.size() > 4 && hnsw_bin.rfind(".adj") == hnsw_bin.size() - 4)
            ArcFlare::graftAdjacencyFile(idx, hnsw_bin);
        else
            ArcFlare::graftHnswGraph(idx, hnsw_bin);
    } catch (const std::exception& e) {
        fprintf(stderr, "[FATAL] %s\n", e.what());
        return 2;
    }

    if (reorder_str != "none") {
        ArcFlare::ArcFlareIndex::ReorderMode rmode = ArcFlare::ArcFlareIndex::ReorderMode::BFS;
        if (reorder_str == "gorder") rmode = ArcFlare::ArcFlareIndex::ReorderMode::GORDER;
        else if (reorder_str == "rcm") rmode = ArcFlare::ArcFlareIndex::ReorderMode::RCM;
        else if (reorder_str != "bfs") {
            fprintf(stderr, "[FATAL] unknown reorder mode '%s' (expected bfs|gorder|rcm|none)\n",
                    reorder_str.c_str());
            return 1;
        }
        t0 = now_sec();
        fprintf(stderr, "[graft] reorderForLocality mode=%s...\n", reorder_str.c_str());
        idx.reorderForLocality(rmode);
        fprintf(stderr, "  reorder done in %.2fs\n", now_sec() - t0);
    }

    // ---- Save ----
    mkdir(out_dir.c_str(), 0755);
    t0 = now_sec();
    fprintf(stderr, "[Save] aqindex -> %s/aqindex\n", out_dir.c_str());
    idx.save(out_dir + "/aqindex");
    fprintf(stderr, "[Save] saveMultiTier -> %s\n", out_dir.c_str());
    idx.saveMultiTier(out_dir);
    fprintf(stderr, "  save done in %.2fs\n", now_sec() - t0);

    fprintf(stderr, "[Done]\n");
    return 0;
}
