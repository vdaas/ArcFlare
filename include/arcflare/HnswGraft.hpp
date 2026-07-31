// include/arcflare/HnswGraft.hpp
// Header-only: graft an hnswlib level-0 adjacency onto an existing (already
// loaded) ArcFlareIndex to isolate whether ArcFlare's recall gap vs hnswlib is
// caused by graph navigability (edge quality) rather than the ADC/beam scoring
// path.
//
// Flow: parse hnswlib 0.8.0 saveIndex binary (level-0 links only) -> map
//       hnswlib label -> ArcFlare external id -> ArcFlare internal id ->
//       replaceGraphEdges() (rebuilds edge_lens / RoutingPQ / neighbor codes).
//
// The hnswlib graph is keyed by *element internal id*; links reference element
// internal ids, and each element carries a `label` (the original data index).
// ArcFlare stores id_to_external_[internal] == original data index. Since the
// hnswlib index was built with label == data index, the chain is:
//   af_internal -> ext = id_to_external_[af_internal] (== hnsw label)
//               -> hnsw_internal via label_to_hnsw[ext]
//               -> per-neighbor hnsw_internal -> label -> af_internal (inverse).
//
// The caller owns load()/loadMultiTier() and save()/saveMultiTier(); this
// function only mutates the in-memory graph via replaceGraphEdges().
#pragma once

#include "arcflare/Index.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ArcFlare {

namespace detail {

inline double hnsw_graft_now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// Minimal hnswlib 0.8.0 saveIndex reader (level-0 links + labels only).
struct HnswGraph {
    uint64_t cur_element_count = 0;
    uint64_t maxM0 = 0;
    std::vector<uint32_t> labels;                 // [cur]: label of hnsw internal id
    std::vector<std::vector<uint32_t>> level0;    // [cur]: level-0 neighbor internal ids
};

inline HnswGraph read_hnsw(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("read_hnsw: cannot open " + path);

    auto rdQ = [&](void* p) { is.read(reinterpret_cast<char*>(p), 8); };
    auto rdI = [&](void* p) { is.read(reinterpret_cast<char*>(p), 4); };

    uint64_t offsetLevel0, max_elements, cur, size_data_per_element, label_offset, offsetData;
    int32_t  maxlevel;
    uint32_t enterpoint;
    uint64_t maxM, maxM0, M, ef_construction;
    double   mult;
    rdQ(&offsetLevel0); rdQ(&max_elements); rdQ(&cur); rdQ(&size_data_per_element);
    rdQ(&label_offset); rdQ(&offsetData);
    rdI(&maxlevel); rdI(&enterpoint);
    rdQ(&maxM); rdQ(&maxM0); rdQ(&M);
    is.read(reinterpret_cast<char*>(&mult), 8);
    rdQ(&ef_construction);
    if (!is) throw std::runtime_error("read_hnsw: header read failed");

    fprintf(stderr,
        "[hnsw] cur=%llu sdpe=%llu offL0=%llu offData=%llu label_off=%llu "
        "maxM0=%llu M=%llu maxlevel=%d enter=%u\n",
        (unsigned long long)cur, (unsigned long long)size_data_per_element,
        (unsigned long long)offsetLevel0, (unsigned long long)offsetData,
        (unsigned long long)label_offset, (unsigned long long)maxM0,
        (unsigned long long)M, maxlevel, enterpoint);

    // sizeof(linklistsizeint) in hnswlib is sizeof(unsigned int) == 4.
    const size_t LINK_SIZE_FIELD = 4;
    if (offsetData != offsetLevel0 + LINK_SIZE_FIELD + maxM0 * 4)
        fprintf(stderr, "[hnsw][warn] offsetData=%llu != expected %llu\n",
                (unsigned long long)offsetData,
                (unsigned long long)(offsetLevel0 + LINK_SIZE_FIELD + maxM0 * 4));

    // Read the whole level-0 memory block.
    std::vector<char> buf((size_t)cur * size_data_per_element);
    is.read(buf.data(), (std::streamsize)buf.size());
    if (!is) throw std::runtime_error("read_hnsw: data_level0 read failed");

    HnswGraph g;
    g.cur_element_count = cur;
    g.maxM0 = maxM0;
    g.labels.resize(cur);
    g.level0.resize(cur);
    for (uint64_t i = 0; i < cur; ++i) {
        const char* base = buf.data() + (size_t)i * size_data_per_element;
        const char* llp  = base + offsetLevel0;
        uint16_t count = *reinterpret_cast<const uint16_t*>(llp);
        const uint32_t* links = reinterpret_cast<const uint32_t*>(llp + LINK_SIZE_FIELD);
        if (count > maxM0) count = (uint16_t)maxM0;  // defensive
        g.level0[i].assign(links, links + count);
        uint64_t lbl = *reinterpret_cast<const uint64_t*>(base + label_offset);
        g.labels[i] = (uint32_t)lbl;
    }
    return g;
}

}  // namespace detail

// Graft the hnswlib level-0 graph stored at `hnsw_bin_path` onto `idx`
// (in place). Throws std::runtime_error on parse failure or fatal mapping
// inconsistency (missing hnsw counterpart for an ArcFlare node).
inline void graftHnswGraph(ArcFlare::ArcFlareIndex& idx, const std::string& hnsw_bin_path) {
    using detail::hnsw_graft_now_sec;
    using detail::HnswGraph;

    // Full node-id space (includes tombstoned holes); adjacency and
    // id_to_external_ are sized by this, not by the ACTIVE-only size().
    const size_t N = idx.nodeCount();
    fprintf(stderr, "[graft] node space=%zu active=%zu\n", N, idx.size());

    double t0 = hnsw_graft_now_sec();
    fprintf(stderr, "[hnsw] reading %s\n", hnsw_bin_path.c_str());
    HnswGraph g = detail::read_hnsw(hnsw_bin_path);
    fprintf(stderr, "  parsed %llu elements in %.2fs\n",
            (unsigned long long)g.cur_element_count, hnsw_graft_now_sec() - t0);

    // hnsw may contain MORE elements than ArcFlare: ArcFlare's build drops
    // zero-norm hole vectors and duplicates (e.g. NYTimes 289761/290000,
    // GIST 999980/1000000). Map by external label; links to dropped ids skip.
    if (g.cur_element_count != N)
        fprintf(stderr, "[warn] size mismatch: arcflare N=%zu hnsw cur=%llu "
                "(mapping by label; links to unmapped ids dropped)\n",
                N, (unsigned long long)g.cur_element_count);

    // ---- ID mapping ----
    const std::vector<uint32_t>& id2ext = idx.idToExternal();
    const bool has_reorder = !id2ext.empty();
    if (has_reorder && id2ext.size() != N)
        throw std::runtime_error("graftHnswGraph: id_to_external_ size != N");

    // External-id space size: covers both hnsw labels and ArcFlare externals.
    uint64_t E = g.cur_element_count;
    for (uint64_t h = 0; h < g.cur_element_count; ++h)
        if ((uint64_t)g.labels[h] + 1 > E) E = (uint64_t)g.labels[h] + 1;
    if (has_reorder)
        for (uint32_t i = 0; i < (uint32_t)N; ++i)
            if ((uint64_t)id2ext[i] + 1 > E) E = (uint64_t)id2ext[i] + 1;
    else if (N > E) E = N;

    // label -> hnsw internal id
    std::vector<uint32_t> label_to_hnsw(E, UINT32_MAX);
    for (uint64_t h = 0; h < g.cur_element_count; ++h)
        label_to_hnsw[g.labels[h]] = (uint32_t)h;
    // external id -> ArcFlare internal id  (inverse of id_to_external_)
    std::vector<uint32_t> ext_to_af(E, UINT32_MAX);
    if (has_reorder) {
        for (uint32_t i = 0; i < (uint32_t)N; ++i)
            ext_to_af[id2ext[i]] = i;
    } else {
        for (uint32_t i = 0; i < (uint32_t)N; ++i) ext_to_af[i] = i;
    }
    // Sanity: every ArcFlare node must have an hnsw counterpart.
    size_t af_missing = 0;
    for (uint32_t i = 0; i < (uint32_t)N; ++i) {
        uint32_t ext = has_reorder ? id2ext[i] : i;
        if (label_to_hnsw[ext] == UINT32_MAX) ++af_missing;
    }
    if (af_missing)
        throw std::runtime_error("graftHnswGraph: " + std::to_string(af_missing) +
                                 " arcflare nodes have no hnsw counterpart");
    bool identity_labels = true;
    for (uint64_t h = 0; h < g.cur_element_count && identity_labels; ++h)
        if (g.labels[h] != (uint32_t)h) identity_labels = false;
    fprintf(stderr, "[map] has_reorder=%d identity_hnsw_labels=%d\n",
            (int)has_reorder, (int)identity_labels);

    // ---- Build ArcFlare-internal adjacency from hnsw level-0 links ----
    t0 = hnsw_graft_now_sec();
    std::vector<std::vector<uint32_t>> adj(N);
    size_t total_edges = 0, self_dropped = 0, max_deg = 0, zero_deg = 0;
    for (uint32_t i = 0; i < (uint32_t)N; ++i) {
        uint32_t ext = has_reorder ? id2ext[i] : i;
        uint32_t h   = label_to_hnsw[ext];
        const auto& links = g.level0[h];
        adj[i].reserve(links.size());
        for (uint32_t l : links) {
            if ((uint64_t)l >= g.cur_element_count) continue;
            uint32_t nbr_ext = g.labels[l];
            uint32_t nbr_af  = ext_to_af[nbr_ext];
            if (nbr_af == UINT32_MAX) continue;  // link to a node ArcFlare dropped
            if (nbr_af == i) { ++self_dropped; continue; }
            adj[i].push_back(nbr_af);
        }
        total_edges += adj[i].size();
        if (adj[i].size() > max_deg) max_deg = adj[i].size();
        if (adj[i].empty()) ++zero_deg;
    }
    fprintf(stderr,
        "[graft] built adjacency in %.2fs: edges=%zu avg_deg=%.2f max_deg=%zu "
        "zero_deg=%zu self_dropped=%zu\n",
        hnsw_graft_now_sec() - t0, total_edges, (double)total_edges / (double)N,
        max_deg, zero_deg, self_dropped);

    // ---- Replace edges + rebuild derived overlays ----
    t0 = hnsw_graft_now_sec();
    fprintf(stderr, "[graft] replaceGraphEdges...\n");
    idx.replaceGraphEdges(adj);
    fprintf(stderr, "  replaceGraphEdges done in %.2fs\n", hnsw_graft_now_sec() - t0);
}

// Graft a generic adjacency file onto an ArcFlare index. File format
// (little-endian): [uint64 N_ext][for i in 0..N_ext: uint32 deg,
// uint32 neighbor_row[deg]] where node numbering is dataset row order
// (== ArcFlare external ids). Used to import graphs from engines without
// an hnswlib-format dump (e.g. NGT-ONNG).
inline void graftAdjacencyFile(ArcFlare::ArcFlareIndex& idx, const std::string& adj_path) {
    using detail::hnsw_graft_now_sec;

    const size_t N = idx.nodeCount();
    fprintf(stderr, "[graft-adj] node space=%zu active=%zu\n", N, idx.size());

    double t0 = hnsw_graft_now_sec();
    std::ifstream f(adj_path, std::ios::binary);
    if (!f) throw std::runtime_error("graftAdjacencyFile: cannot open " + adj_path);
    uint64_t n_ext = 0;
    f.read(reinterpret_cast<char*>(&n_ext), sizeof(n_ext));
    if (!f || n_ext == 0 || n_ext > (1ull << 33))
        throw std::runtime_error("graftAdjacencyFile: bad header N=" + std::to_string(n_ext));
    std::vector<std::vector<uint32_t>> ext_adj(n_ext);
    for (uint64_t i = 0; i < n_ext; ++i) {
        uint32_t deg = 0;
        f.read(reinterpret_cast<char*>(&deg), sizeof(deg));
        if (!f) throw std::runtime_error("graftAdjacencyFile: truncated at node " + std::to_string(i));
        if (deg > 4096) throw std::runtime_error("graftAdjacencyFile: implausible degree " + std::to_string(deg));
        ext_adj[i].resize(deg);
        if (deg) f.read(reinterpret_cast<char*>(ext_adj[i].data()), (size_t)deg * 4);
    }
    fprintf(stderr, "[graft-adj] parsed %llu rows in %.2fs\n",
            (unsigned long long)n_ext, hnsw_graft_now_sec() - t0);

    if (n_ext != N)
        fprintf(stderr, "[warn] size mismatch: arcflare N=%zu adj rows=%llu "
                "(mapping by row id; links to unmapped ids dropped)\n",
                N, (unsigned long long)n_ext);

    const std::vector<uint32_t>& id2ext = idx.idToExternal();
    const bool has_reorder = !id2ext.empty();
    if (has_reorder && id2ext.size() != N)
        throw std::runtime_error("graftAdjacencyFile: id_to_external_ size != N");

    uint64_t E = n_ext;
    if (has_reorder)
        for (uint32_t i = 0; i < (uint32_t)N; ++i)
            if ((uint64_t)id2ext[i] + 1 > E) E = (uint64_t)id2ext[i] + 1;
    else if (N > E) E = N;

    std::vector<uint32_t> ext_to_af(E, UINT32_MAX);
    if (has_reorder) {
        for (uint32_t i = 0; i < (uint32_t)N; ++i) ext_to_af[id2ext[i]] = i;
    } else {
        for (uint32_t i = 0; i < (uint32_t)N; ++i) ext_to_af[i] = i;
    }

    t0 = hnsw_graft_now_sec();
    std::vector<std::vector<uint32_t>> adj(N);
    size_t total_edges = 0, self_dropped = 0, max_deg = 0, zero_deg = 0, af_missing = 0;
    for (uint32_t i = 0; i < (uint32_t)N; ++i) {
        const uint32_t ext = has_reorder ? id2ext[i] : i;
        if (ext >= n_ext) { ++af_missing; continue; }  // node absent from the export
        const auto& links = ext_adj[ext];
        adj[i].reserve(links.size());
        for (uint32_t nbr_ext : links) {
            if (nbr_ext >= E) continue;
            uint32_t nbr_af = ext_to_af[nbr_ext];
            if (nbr_af == UINT32_MAX) continue;
            if (nbr_af == i) { ++self_dropped; continue; }
            adj[i].push_back(nbr_af);
        }
        total_edges += adj[i].size();
        if (adj[i].size() > max_deg) max_deg = adj[i].size();
        if (adj[i].empty()) ++zero_deg;
    }
    fprintf(stderr,
        "[graft-adj] built adjacency in %.2fs: edges=%zu avg_deg=%.2f max_deg=%zu "
        "zero_deg=%zu self_dropped=%zu af_missing=%zu\n",
        hnsw_graft_now_sec() - t0, total_edges, (double)total_edges / (double)N,
        max_deg, zero_deg, self_dropped, af_missing);
    if (zero_deg > N / 100)
        throw std::runtime_error("graftAdjacencyFile: >1% zero-degree nodes — id mapping suspect");

    t0 = hnsw_graft_now_sec();
    fprintf(stderr, "[graft-adj] replaceGraphEdges...\n");
    idx.replaceGraphEdges(adj);
    fprintf(stderr, "  replaceGraphEdges done in %.2fs\n", hnsw_graft_now_sec() - t0);
}

}  // namespace ArcFlare
