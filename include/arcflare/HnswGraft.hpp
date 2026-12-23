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

#include "arcflare/HnswUpper.hpp"
#include "arcflare/Index.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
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
    std::vector<uint32_t> labels;              // [cur]: label of hnsw internal id
    std::vector<std::vector<uint32_t>> level0; // [cur]: level-0 neighbor internal ids
    // Upper layers (B1). upper[h][l-1] = level-l links of hnsw internal id h (empty vector = level 0 only).
    int32_t maxlevel = 0;
    uint32_t enterpoint = 0;
    std::vector<std::vector<std::vector<uint32_t>>> upper;
    bool upper_ok = false; // block parsed to exactly EOF with consistent sizes
};

inline HnswGraph read_hnsw(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("read_hnsw: cannot open " + path);

    auto rdQ = [&](void* p) { is.read(reinterpret_cast<char*>(p), 8); };
    auto rdI = [&](void* p) { is.read(reinterpret_cast<char*>(p), 4); };

    uint64_t offsetLevel0, max_elements, cur, size_data_per_element, label_offset, offsetData;
    int32_t maxlevel;
    uint32_t enterpoint;
    uint64_t maxM, maxM0, M, ef_construction;
    double mult;
    rdQ(&offsetLevel0);
    rdQ(&max_elements);
    rdQ(&cur);
    rdQ(&size_data_per_element);
    rdQ(&label_offset);
    rdQ(&offsetData);
    rdI(&maxlevel);
    rdI(&enterpoint);
    rdQ(&maxM);
    rdQ(&maxM0);
    rdQ(&M);
    is.read(reinterpret_cast<char*>(&mult), 8);
    rdQ(&ef_construction);
    if (!is) throw std::runtime_error("read_hnsw: header read failed");

    fprintf(stderr,
            "[hnsw] cur=%llu sdpe=%llu offL0=%llu offData=%llu label_off=%llu "
            "maxM0=%llu M=%llu maxlevel=%d enter=%u\n",
            (unsigned long long)cur, (unsigned long long)size_data_per_element, (unsigned long long)offsetLevel0,
            (unsigned long long)offsetData, (unsigned long long)label_offset, (unsigned long long)maxM0,
            (unsigned long long)M, maxlevel, enterpoint);

    // sizeof(linklistsizeint) in hnswlib is sizeof(unsigned int) == 4.
    const size_t LINK_SIZE_FIELD = 4;
    if (size_data_per_element == 0 || cur > max_elements || offsetLevel0 > size_data_per_element ||
        size_data_per_element - offsetLevel0 < LINK_SIZE_FIELD ||
        maxM0 > (size_data_per_element - offsetLevel0 - LINK_SIZE_FIELD) / 4 || label_offset > size_data_per_element ||
        size_data_per_element - label_offset < sizeof(uint64_t)) {
        throw std::runtime_error("read_hnsw: invalid level-0 layout metadata");
    }
    if (offsetData != offsetLevel0 + LINK_SIZE_FIELD + maxM0 * 4)
        fprintf(stderr, "[hnsw][warn] offsetData=%llu != expected %llu\n", (unsigned long long)offsetData,
                (unsigned long long)(offsetLevel0 + LINK_SIZE_FIELD + maxM0 * 4));

    if (cur > std::numeric_limits<size_t>::max() / size_data_per_element)
        throw std::runtime_error("read_hnsw: data_level0 size overflow");
    const size_t level0_bytes = static_cast<size_t>(cur) * static_cast<size_t>(size_data_per_element);
    const std::streamoff cur_pos = is.tellg();
    is.seekg(0, std::ios::end);
    const std::streamoff end_pos = is.tellg();
    if (cur_pos < 0 || end_pos < cur_pos || static_cast<uint64_t>(end_pos - cur_pos) < level0_bytes)
        throw std::runtime_error("read_hnsw: truncated data_level0 block");
    is.seekg(cur_pos);

    // Read the whole level-0 memory block.
    std::vector<char> buf(level0_bytes);
    is.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    if (!is) throw std::runtime_error("read_hnsw: data_level0 read failed");

    HnswGraph g;
    g.cur_element_count = cur;
    g.maxM0 = maxM0;
    g.labels.resize(cur);
    g.level0.resize(cur);
    for (uint64_t i = 0; i < cur; ++i) {
        const char* base = buf.data() + (size_t)i * size_data_per_element;
        const char* llp = base + offsetLevel0;
        uint16_t count = 0;
        std::memcpy(&count, llp, sizeof(count));
        if (count > maxM0) count = (uint16_t)maxM0; // defensive
        g.level0[i].resize(count);
        if (count > 0)
            std::memcpy(g.level0[i].data(), llp + LINK_SIZE_FIELD, static_cast<size_t>(count) * sizeof(uint32_t));
        uint64_t lbl = 0;
        std::memcpy(&lbl, base + label_offset, sizeof(lbl));
        g.labels[i] = (uint32_t)lbl;
    }

    // Upper layers: per element `u32 linkListSize` then linkListSize bytes = levels x size_links_per_element
    // (each: u32 count-in-low-16-bits + maxM x u32 ids). Never throws: failure only clears upper_ok so the
    // level-0 graft is unaffected.
    g.maxlevel = maxlevel;
    g.enterpoint = enterpoint;
    g.upper.assign(cur, {});
    bool ok = maxM > 0 && maxM <= (std::numeric_limits<size_t>::max() - LINK_SIZE_FIELD) / 4;
    const size_t sle = ok ? (static_cast<size_t>(maxM) * 4 + LINK_SIZE_FIELD) : 0;
    std::vector<char> lb;
    for (uint64_t i = 0; i < cur && ok; ++i) {
        uint32_t sz = 0;
        rdI(&sz);
        if (!is || sz % sle != 0) {
            ok = false;
            break;
        }
        if (sz == 0) continue;
        lb.resize(sz);
        is.read(lb.data(), (std::streamsize)sz);
        if (!is) {
            ok = false;
            break;
        }
        const size_t levels = sz / sle;
        g.upper[i].resize(levels);
        for (size_t l = 0; l < levels; ++l) {
            const char* lp = lb.data() + l * sle;
            uint16_t cnt = 0;
            std::memcpy(&cnt, lp, sizeof(cnt));
            if (cnt > maxM) {
                ok = false;
                break;
            }
            g.upper[i][l].resize(cnt);
            if (cnt > 0)
                std::memcpy(g.upper[i][l].data(), lp + LINK_SIZE_FIELD, static_cast<size_t>(cnt) * sizeof(uint32_t));
        }
    }
    g.upper_ok = ok && is.peek() == std::ifstream::traits_type::eof();
    if (!g.upper_ok) {
        g.upper.clear();
        g.maxlevel = 0;
    }
    return g;
}

// hnsw internal id -> ArcFlare internal id (UINT32_MAX = no counterpart) so the upper layers can be
// re-keyed. Links to unmapped nodes are dropped; if the hnsw entry has no counterpart, the highest-level
// mapped node (lowest id on ties) becomes the entry.
inline HnswUpper makeHnswUpper(const HnswGraph& g, const std::vector<uint32_t>& h2af, size_t N) {
    HnswUpper u;
    if (!g.upper_ok || g.upper.size() != g.cur_element_count || h2af.size() != g.cur_element_count) return u;
    u.off.assign(N, HnswUpper::kNone);
    for (uint32_t h = 0; h < g.cur_element_count; ++h) {
        const auto& lv = g.upper[h];
        const uint32_t id = h2af[h];
        if (lv.empty() || id >= N) continue;
        u.off[id] = (uint32_t)u.pool.size();
        u.pool.push_back((uint32_t)lv.size());
        for (const auto& links : lv) {
            const size_t dpos = u.pool.size();
            u.pool.push_back(0);
            uint32_t kept = 0;
            for (uint32_t nb : links) {
                if (nb >= g.cur_element_count || h2af[nb] >= N) continue;
                u.pool.push_back(h2af[nb]);
                ++kept;
            }
            u.pool[dpos] = kept;
        }
    }
    auto level_of = [&](uint32_t id) { return u.off[id] == HnswUpper::kNone ? 0u : u.pool[u.off[id]]; };
    uint32_t entry = (g.enterpoint < g.cur_element_count) ? h2af[g.enterpoint] : HnswUpper::kNone;
    if (entry >= N || level_of(entry) == 0) {
        entry = HnswUpper::kNone;
        uint32_t best = 0;
        for (uint32_t id = 0; id < N; ++id)
            if (level_of(id) > best) {
                best = level_of(id);
                entry = id;
            }
    }
    if (entry == HnswUpper::kNone) {
        u.clear();
        return u;
    }
    u.entry = entry;
    u.maxlevel = (int32_t)level_of(entry);
    return u;
}

inline std::vector<uint32_t> build_ext_to_af(const char* caller, const std::vector<uint32_t>& id2ext, size_t N,
                                             uint64_t& E, uint64_t src_count) {
    const bool has_reorder = !id2ext.empty();
    if (has_reorder && id2ext.size() != N)
        throw std::runtime_error(std::string(caller) + ": id_to_external_ size != N");
    if (has_reorder) {
        for (uint32_t i = 0; i < (uint32_t)N; ++i)
            if ((uint64_t)id2ext[i] + 1 > E) E = (uint64_t)id2ext[i] + 1;
    } else if (N > E) {
        E = N;
    }
    if (E > 2 * std::max<uint64_t>(N, src_count) + 1024)
        throw std::runtime_error(std::string(caller) + ": external id space implausibly sparse");

    std::vector<uint32_t> ext_to_af(E, UINT32_MAX);
    if (has_reorder) {
        for (uint32_t i = 0; i < (uint32_t)N; ++i) ext_to_af[id2ext[i]] = i;
    } else {
        for (uint32_t i = 0; i < (uint32_t)N; ++i) ext_to_af[i] = i;
    }
    return ext_to_af;
}

struct GraftAdjStats {
    size_t total_edges = 0;
    size_t self_dropped = 0;
    size_t max_deg = 0;
    size_t zero_deg = 0;
    size_t af_missing = 0;
};

template <class ForEachLinkFn>
inline std::vector<std::vector<uint32_t>> build_remapped_adj(size_t N, const std::vector<uint32_t>& id2ext,
                                                             const std::vector<uint32_t>& ext_to_af,
                                                             GraftAdjStats& stats, ForEachLinkFn&& for_each_link) {
    const bool has_reorder = !id2ext.empty();
    std::vector<std::vector<uint32_t>> adj(N);
    for (uint32_t i = 0; i < (uint32_t)N; ++i) {
        const uint32_t ext = has_reorder ? id2ext[i] : i;
        for_each_link(i, ext, adj[i], ext_to_af, stats);
        stats.total_edges += adj[i].size();
        if (adj[i].size() > stats.max_deg) stats.max_deg = adj[i].size();
        if (adj[i].empty()) ++stats.zero_deg;
    }
    return adj;
}

} // namespace detail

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
    fprintf(stderr, "  parsed %llu elements in %.2fs\n", (unsigned long long)g.cur_element_count,
            hnsw_graft_now_sec() - t0);

    // hnsw may contain MORE elements than ArcFlare: ArcFlare's build drops
    // zero-norm hole vectors and duplicates (e.g. NYTimes 289761/290000,
    // GIST 999980/1000000). Map by external label; links to dropped ids skip.
    if (g.cur_element_count != N)
        fprintf(stderr,
                "[warn] size mismatch: arcflare N=%zu hnsw cur=%llu "
                "(mapping by label; links to unmapped ids dropped)\n",
                N, (unsigned long long)g.cur_element_count);

    // ---- ID mapping ----
    const std::vector<uint32_t>& id2ext = idx.idToExternal();
    const bool has_reorder = !id2ext.empty();

    // External-id space size: covers both hnsw labels and ArcFlare externals.
    uint64_t E = g.cur_element_count;
    for (uint64_t h = 0; h < g.cur_element_count; ++h)
        if ((uint64_t)g.labels[h] + 1 > E) E = (uint64_t)g.labels[h] + 1;

    std::vector<uint32_t> ext_to_af = detail::build_ext_to_af("graftHnswGraph", id2ext, N, E, g.cur_element_count);

    // label -> hnsw internal id
    std::vector<uint32_t> label_to_hnsw(E, UINT32_MAX);
    for (uint64_t h = 0; h < g.cur_element_count; ++h) label_to_hnsw[g.labels[h]] = (uint32_t)h;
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
    fprintf(stderr, "[map] has_reorder=%d identity_hnsw_labels=%d\n", (int)has_reorder, (int)identity_labels);

    // ---- Build ArcFlare-internal adjacency from hnsw level-0 links ----
    t0 = hnsw_graft_now_sec();
    detail::GraftAdjStats stats;
    std::vector<std::vector<uint32_t>> adj =
        detail::build_remapped_adj(N, id2ext, ext_to_af, stats,
                                   [&](uint32_t i, uint32_t ext, std::vector<uint32_t>& out,
                                       const std::vector<uint32_t>& e2a, detail::GraftAdjStats& st) {
                                       const auto& links = g.level0[label_to_hnsw[ext]];
                                       out.reserve(links.size());
                                       for (uint32_t l : links) {
                                           if ((uint64_t)l >= g.cur_element_count) continue;
                                           uint32_t nbr_af = e2a[g.labels[l]];
                                           if (nbr_af == UINT32_MAX) continue; // link to a node ArcFlare dropped
                                           if (nbr_af == i) {
                                               ++st.self_dropped;
                                               continue;
                                           }
                                           out.push_back(nbr_af);
                                       }
                                   });
    fprintf(stderr,
            "[graft] built adjacency in %.2fs: edges=%zu avg_deg=%.2f max_deg=%zu "
            "zero_deg=%zu self_dropped=%zu\n",
            hnsw_graft_now_sec() - t0, stats.total_edges, (double)stats.total_edges / (double)N, stats.max_deg,
            stats.zero_deg, stats.self_dropped);

    // ---- Replace edges + rebuild derived overlays ----
    t0 = hnsw_graft_now_sec();
    fprintf(stderr, "[graft] replaceGraphEdges...\n");
    idx.replaceGraphEdges(adj);
    fprintf(stderr, "  replaceGraphEdges done in %.2fs\n", hnsw_graft_now_sec() - t0);

    // Keep the hnswlib upper layers (re-keyed to ArcFlare ids) as the optional seeding hierarchy.
    // Must come after replaceGraphEdges(), which drops any previously attached hierarchy.
    if (g.upper_ok) {
        std::vector<uint32_t> h2af(g.cur_element_count, UINT32_MAX);
        for (uint64_t h = 0; h < g.cur_element_count; ++h) h2af[h] = ext_to_af[g.labels[h]];
        HnswUpper up = makeHnswUpper(g, h2af, N);
        if (!up.empty()) {
            fprintf(stderr, "[graft] upper layers: maxlevel=%d entry=%u\n", up.maxlevel, up.entry);
            idx.setHnswUpper(std::move(up));
        } else {
            fprintf(stderr, "[graft][warn] hnsw has no usable upper layers; index keeps legacy seeding only\n");
        }
    } else {
        fprintf(stderr, "[graft][warn] hnsw upper-layer block did not parse; index keeps legacy seeding only\n");
    }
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
    std::error_code fsz_ec;
    const uintmax_t fbytes = std::filesystem::file_size(adj_path, fsz_ec);
    if (!f || n_ext == 0 || n_ext > (1ull << 30) || (!fsz_ec && n_ext > fbytes / sizeof(uint32_t)))
        throw std::runtime_error("graftAdjacencyFile: bad header N=" + std::to_string(n_ext));
    std::vector<std::vector<uint32_t>> ext_adj(n_ext);
    for (uint64_t i = 0; i < n_ext; ++i) {
        uint32_t deg = 0;
        f.read(reinterpret_cast<char*>(&deg), sizeof(deg));
        if (!f) throw std::runtime_error("graftAdjacencyFile: truncated at node " + std::to_string(i));
        if (deg > 4096) throw std::runtime_error("graftAdjacencyFile: implausible degree " + std::to_string(deg));
        ext_adj[i].resize(deg);
        if (deg) {
            f.read(reinterpret_cast<char*>(ext_adj[i].data()), static_cast<std::streamsize>(deg) * 4);
            if (!f) throw std::runtime_error("graftAdjacencyFile: truncated edges at node " + std::to_string(i));
        }
    }
    fprintf(stderr, "[graft-adj] parsed %llu rows in %.2fs\n", (unsigned long long)n_ext, hnsw_graft_now_sec() - t0);

    if (n_ext != N)
        fprintf(stderr,
                "[warn] size mismatch: arcflare N=%zu adj rows=%llu "
                "(mapping by row id; links to unmapped ids dropped)\n",
                N, (unsigned long long)n_ext);

    const std::vector<uint32_t>& id2ext = idx.idToExternal();
    uint64_t E = n_ext;
    std::vector<uint32_t> ext_to_af = detail::build_ext_to_af("graftAdjacencyFile", id2ext, N, E, n_ext);

    t0 = hnsw_graft_now_sec();
    detail::GraftAdjStats stats;
    std::vector<std::vector<uint32_t>> adj =
        detail::build_remapped_adj(N, id2ext, ext_to_af, stats,
                                   [&](uint32_t i, uint32_t ext, std::vector<uint32_t>& out,
                                       const std::vector<uint32_t>& e2a, detail::GraftAdjStats& st) {
                                       if (ext >= n_ext) {
                                           ++st.af_missing;
                                           return;
                                       } // node absent from the export
                                       const auto& links = ext_adj[ext];
                                       out.reserve(links.size());
                                       for (uint32_t nbr_ext : links) {
                                           if (nbr_ext >= E) continue;
                                           uint32_t nbr_af = e2a[nbr_ext];
                                           if (nbr_af == UINT32_MAX) continue;
                                           if (nbr_af == i) {
                                               ++st.self_dropped;
                                               continue;
                                           }
                                           out.push_back(nbr_af);
                                       }
                                   });
    fprintf(stderr,
            "[graft-adj] built adjacency in %.2fs: edges=%zu avg_deg=%.2f max_deg=%zu "
            "zero_deg=%zu self_dropped=%zu af_missing=%zu\n",
            hnsw_graft_now_sec() - t0, stats.total_edges, (double)stats.total_edges / (double)N, stats.max_deg,
            stats.zero_deg, stats.self_dropped, stats.af_missing);
    if (stats.zero_deg > N / 100)
        throw std::runtime_error("graftAdjacencyFile: >1% zero-degree nodes — id mapping suspect");

    t0 = hnsw_graft_now_sec();
    fprintf(stderr, "[graft-adj] replaceGraphEdges...\n");
    idx.replaceGraphEdges(adj);
    fprintf(stderr, "  replaceGraphEdges done in %.2fs\n", hnsw_graft_now_sec() - t0);
}

} // namespace ArcFlare
