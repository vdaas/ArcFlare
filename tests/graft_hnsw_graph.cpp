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
#include "cli_common.hpp"

#include <cstdio>
#include <string>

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

    try {
        if (auto rmode = parse_reorder_mode(reorder_str)) {
            t0 = now_sec();
            fprintf(stderr, "[graft] reorderForLocality mode=%s...\n", reorder_str.c_str());
            idx.reorderForLocality(*rmode);
            fprintf(stderr, "  reorder done in %.2fs\n", now_sec() - t0);
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "[FATAL] %s\n", e.what());
        return 1;
    }

    // ---- Save ----
    t0 = now_sec();
    fprintf(stderr, "[Save] -> %s\n", out_dir.c_str());
    save_index_dir(idx, out_dir);
    fprintf(stderr, "  save done in %.2fs\n", now_sec() - t0);

    fprintf(stderr, "[Done]\n");
    return 0;
}
