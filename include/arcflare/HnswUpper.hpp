// include/arcflare/HnswUpper.hpp
// HNSW upper layers (level >= 1) in ArcFlare internal ids, used by the opt-in B1 search path
// (SearchParameters::hnsw_seed): greedy descent from the hnswlib entry point replaces centroid
// probe + cluster scan as the beam seed. Persisted as the OPTIONAL sidecar mt_hnsw_upper.bin.
//
// Memory: off[id] -> offset into pool (UINT32_MAX = node is level 0 only);
//         pool segment per node: [nlev][deg_1, nbr...][deg_2, nbr...]...   (level l = 1..nlev)
// Disk (little-endian): u32 magic 'HNSU' | u32 version=1 | u64 N | i32 maxlevel | u32 entry |
//         u32 n_upper | n_upper x { u32 id, pool segment }
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <memory>
#include <mutex>
#include <ostream>
#include <utility>
#include <vector>

namespace ArcFlare {

struct HnswUpper {
    static constexpr uint32_t kNone  = UINT32_MAX;
    static constexpr uint32_t kMagic = 0x55534E48u;  // "HNSU"
    static constexpr uint32_t kVersion = 1;

    struct DenseView {
        int32_t  maxlevel  = 0;
        uint32_t entry_uid = kNone;
        std::vector<uint32_t> uid_to_gid;
        std::vector<uint32_t> dense_off;
        std::vector<uint32_t> dense_pool;

        bool empty() const { return maxlevel < 1 || entry_uid == kNone || uid_to_gid.empty(); }
        void clear() {
            maxlevel = 0; entry_uid = kNone;
            uid_to_gid.clear(); dense_off.clear(); dense_pool.clear();
        }
        inline bool nbrs(uint32_t uid, int l, const uint32_t*& p, uint16_t& n) const {
            if (l < 1 || uid >= dense_off.size()) return false;
            const uint32_t o = dense_off[uid];
            if ((int)dense_pool[o] < l) return false;
            uint32_t q = o + 1;
            for (int i = 1; i < l; ++i) q += 1 + dense_pool[q];
            n = static_cast<uint16_t>(dense_pool[q]);
            p = dense_pool.data() + q + 1;
            return true;
        }
    };

    int32_t  maxlevel = 0;
    uint32_t entry    = kNone;
    std::vector<uint32_t> off;
    std::vector<uint32_t> pool;
    mutable std::unique_ptr<std::once_flag> dense_once_{std::make_unique<std::once_flag>()};
    mutable DenseView                       dense_;

    HnswUpper() = default;
    HnswUpper(HnswUpper&&) noexcept = default;
    HnswUpper& operator=(HnswUpper&&) noexcept = default;
    HnswUpper(const HnswUpper& o)
        : maxlevel(o.maxlevel), entry(o.entry), off(o.off), pool(o.pool),
          dense_once_(std::make_unique<std::once_flag>()) {}
    HnswUpper& operator=(const HnswUpper& o) {
        if (this != &o) {
            maxlevel = o.maxlevel; entry = o.entry; off = o.off; pool = o.pool;
            invalidateDense();
        }
        return *this;
    }

    bool empty() const { return maxlevel < 1 || entry == kNone; }
    void invalidateDense() const {
        dense_once_ = std::make_unique<std::once_flag>();
        dense_.clear();
    }
    void clear() { maxlevel = 0; entry = kNone; off.clear(); pool.clear(); invalidateDense(); }

    void ensureDense() const {
        if (!dense_once_) dense_once_ = std::make_unique<std::once_flag>();
        std::call_once(*dense_once_, [this]() {
            dense_.clear();
            if (empty() || entry >= off.size() || off[entry] == kNone) return;
            const size_t N = off.size();
            uint32_t n_up = 0;
            for (uint32_t gid = 0; gid < N; ++gid) {
                if (off[gid] != kNone) ++n_up;
            }
            if (n_up == 0) return;
            std::vector<uint32_t> gid_to_uid(N, kNone);
            dense_.uid_to_gid.resize(n_up);
            dense_.dense_off.assign(n_up, 0);
            dense_.dense_pool.reserve(pool.size());
            // Pack upper nodes by descending level so high-level hubs stay contiguous in L1/L2.
            const int ml = std::max(1, maxlevel);
            std::vector<uint32_t> level_cnt(static_cast<size_t>(ml) + 1, 0);
            for (uint32_t gid = 0; gid < N; ++gid) {
                if (off[gid] != kNone) {
                    const uint32_t nl = std::clamp<uint32_t>(pool[off[gid]], 1u, static_cast<uint32_t>(ml));
                    ++level_cnt[nl];
                }
            }
            std::vector<uint32_t> level_pos(static_cast<size_t>(ml) + 1, 0);
            uint32_t acc_uid = 0;
            for (int l = ml; l >= 1; --l) {
                level_pos[static_cast<size_t>(l)] = acc_uid;
                acc_uid += level_cnt[static_cast<size_t>(l)];
            }
            for (uint32_t gid = 0; gid < N; ++gid) {
                if (off[gid] != kNone) {
                    const uint32_t nl = std::clamp<uint32_t>(pool[off[gid]], 1u, static_cast<uint32_t>(ml));
                    const uint32_t uid = level_pos[static_cast<size_t>(nl)]++;
                    gid_to_uid[gid] = uid;
                    dense_.uid_to_gid[uid] = gid;
                }
            }
            dense_.entry_uid = gid_to_uid[entry];
            if (dense_.entry_uid == kNone) { dense_.clear(); return; }
            dense_.maxlevel = maxlevel;
            for (uint32_t u = 0; u < n_up; ++u) {
                const uint32_t gid = dense_.uid_to_gid[u];
                uint32_t q = off[gid];
                const uint32_t nlev = pool[q++];
                dense_.dense_off[u] = static_cast<uint32_t>(dense_.dense_pool.size());
                dense_.dense_pool.push_back(nlev);
                for (uint32_t l = 0; l < nlev; ++l) {
                    const uint32_t deg = pool[q++];
                    const size_t dpos = dense_.dense_pool.size();
                    dense_.dense_pool.push_back(0);
                    uint32_t kept = 0;
                    for (uint32_t i = 0; i < deg; ++i) {
                        const uint32_t ngid = pool[q + i];
                        if (ngid < N && gid_to_uid[ngid] != kNone) {
                            dense_.dense_pool.push_back(gid_to_uid[ngid]);
                            ++kept;
                        }
                    }
                    dense_.dense_pool[dpos] = kept;
                    q += deg;
                }
            }
        });
    }
    bool hasDense() const { return !dense_.empty(); }
    const DenseView& dense() const { return dense_; }

    // Neighbours of `id` at level l >= 1. False if the node has no such level.
    bool nbrs(uint32_t id, int l, const uint32_t*& p, uint16_t& n) const {
        if (l < 1 || id >= off.size() || off[id] == kNone) return false;
        uint32_t o = off[id];
        if ((int)pool[o] < l) return false;
        uint32_t q = o + 1;
        for (int i = 1; i < l; ++i) q += 1 + pool[q];
        n = (uint16_t)pool[q];
        p = pool.data() + q + 1;
        return true;
    }

    struct DescendResult { uint32_t id; float dist; uint32_t evals; };

    // hnswlib searchKnn upper-layer phase: greedy ef=1 walk, levels maxlevel..1.
    // dist(id)->float, alive(id)->bool. id == kNone iff no live upper node exists.
    template <class Dist, class Alive>
    DescendResult descend(Dist&& dist, Alive&& alive) const {
        uint32_t evals = 0;
        uint32_t cur = entry;
        if (cur == kNone) return {kNone, 0.f, 0};
        if (!alive(cur)) {                     // entry removed: restart from any live upper node
            cur = kNone;
            for (uint32_t id = 0; id < off.size(); ++id)
                if (off[id] != kNone && alive(id)) { cur = id; break; }
            if (cur == kNone) return {kNone, 0.f, 0};
        }
        float d = dist(cur); ++evals;
        for (int l = maxlevel; l >= 1; --l) {
            for (bool changed = true; changed;) {
                changed = false;
                const uint32_t* p; uint16_t n;
                if (!nbrs(cur, l, p, n)) break;
                for (uint16_t i = 0; i < n; ++i) {
                    const uint32_t nb = p[i];
                    if (!alive(nb)) continue;
                    const float dn = dist(nb); ++evals;
                    if (dn < d) { d = dn; cur = nb; changed = true; }
                }
            }
        }
        return {cur, d, evals};
    }

    // Batched + prefetched greedy upper-layer descent: bit-identical tie-breaking to descend()
    // (strict `<` in neighbor-list order) while hiding DRAM latency and using 4-way SIMD distN.
    template <class Dist1, class DistN, class Prefetch, class Alive>
    DescendResult descendBatch(Dist1&& dist1, DistN&& distN, Prefetch&& pf, Alive&& alive) const {
        uint32_t evals = 0;
        uint32_t cur = entry;
        if (cur == kNone) return {kNone, 0.f, 0};
        if (!alive(cur)) {
            cur = kNone;
            for (uint32_t id = 0; id < off.size(); ++id)
                if (off[id] != kNone && alive(id)) { cur = id; break; }
            if (cur == kNone) return {kNone, 0.f, 0};
        }
        float d = dist1(cur); ++evals;
        uint32_t ids[64];
        float dists[64];
        for (int l = maxlevel; l >= 1; --l) {
            for (bool changed = true; changed;) {
                changed = false;
                const uint32_t* p; uint16_t n;
                if (!nbrs(cur, l, p, n)) break;
                for (uint16_t i = 0; i < n; ++i) pf(p[i]);
                uint16_t pos = 0;
                while (pos < n) {
                    int cnt = 0;
                    while (pos < n && cnt < 64) {
                        const uint32_t nb = p[pos++];
                        if (alive(nb)) ids[cnt++] = nb;
                    }
                    if (cnt == 0) break;
                    distN(ids, cnt, dists);
                    evals += static_cast<uint32_t>(cnt);
                    for (int k = 0; k < cnt; ++k) {
                        if (dists[k] < d) { d = dists[k]; cur = ids[k]; changed = true; }
                    }
                }
            }
        }
        return {cur, d, evals};
    }

    // Compact uid-space batched greedy upper descent (no tombstones) with per-level dedup cache.
    // Because d decreases monotonically per level, skipping previously evaluated uids is bit-exact.
    template <class Dist1, class DistN, class Prefetch>
    DescendResult descendDenseBatch(Dist1&& dist1, DistN&& distN, Prefetch&& pf) const {
        uint32_t evals = 0;
        uint32_t cur = dense_.entry_uid;
        if (cur == kNone) return {kNone, 0.f, 0};
        float d = dist1(cur); ++evals;
        uint32_t ids[64];
        float dists[64];
        for (int l = dense_.maxlevel; l >= 1; --l) {
            uint32_t seen[64];
            std::fill_n(seen, 64, kNone);
            seen[(cur * 2654435761u) >> 26] = cur;
            for (bool changed = true; changed;) {
                changed = false;
                const uint32_t* p; uint16_t n;
                if (!dense_.nbrs(cur, l, p, n)) break;
                uint16_t pos = 0;
                while (pos < n) {
                    int cnt = 0;
                    while (pos < n && cnt < 64) {
                        const uint32_t nb = p[pos++];
                        const uint32_t slot = (nb * 2654435761u) >> 26;
                        if (seen[slot] == nb) continue;
                        seen[slot] = nb;
                        pf(nb);
                        ids[cnt++] = nb;
                    }
                    if (cnt == 0) continue;
                    distN(ids, cnt, dists);
                    evals += static_cast<uint32_t>(cnt);
                    for (int k = 0; k < cnt; ++k) {
                        if (dists[k] < d) { d = dists[k]; cur = ids[k]; changed = true; }
                    }
                }
            }
        }
        return {dense_.uid_to_gid[cur], d, evals};
    }

    // Re-key ids (old -> new) into a node space of new_n ids. o2n[old] >= new_n (e.g. UINT32_MAX for a
    // compacted-away tombstone) drops that node and every link to it. If the entry is dropped the
    // highest-level surviving node (lowest id on ties) becomes the entry and maxlevel is recomputed;
    // if nothing survives at level >= 1 the hierarchy is cleared.
    void remap(const std::vector<uint32_t>& o2n, size_t new_n) {
        if (empty()) return;
        const size_t N = new_n;
        auto m = [&](uint32_t x) { return x < o2n.size() ? o2n[x] : kNone; };
        HnswUpper r;
        r.maxlevel = maxlevel;
        r.entry = m(entry);
        r.off.assign(N, kNone);
        r.pool.reserve(pool.size());
        for (uint32_t id = 0; id < off.size(); ++id) {
            if (off[id] == kNone) continue;
            const uint32_t nid = m(id);
            if (nid >= N) continue;
            uint32_t q = off[id];
            const uint32_t nlev = pool[q++];
            r.off[nid] = (uint32_t)r.pool.size();
            r.pool.push_back(nlev);
            for (uint32_t l = 0; l < nlev; ++l) {
                const uint32_t deg = pool[q++];
                const size_t dpos = r.pool.size();
                r.pool.push_back(0);
                uint32_t kept = 0;
                for (uint32_t i = 0; i < deg; ++i) {
                    const uint32_t nb = m(pool[q + i]);
                    if (nb < N) { r.pool.push_back(nb); ++kept; }
                }
                r.pool[dpos] = kept;
                q += deg;
            }
        }
        if (r.entry >= N || r.off[r.entry] == kNone) {
            r.entry = kNone;
            uint32_t best = 0;
            for (uint32_t id = 0; id < N; ++id)
                if (r.off[id] != kNone && r.pool[r.off[id]] > best) { best = r.pool[r.off[id]]; r.entry = id; }
            if (r.entry == kNone) { clear(); return; }
            r.maxlevel = (int32_t)best;
        }
        *this = std::move(r);
    }

    void write(std::ostream& os, uint64_t N) const {
        auto w32 = [&](uint32_t v) { os.write(reinterpret_cast<const char*>(&v), 4); };
        uint32_t n_upper = 0;
        for (uint32_t o : off) if (o != kNone) ++n_upper;
        w32(kMagic); w32(kVersion);
        os.write(reinterpret_cast<const char*>(&N), 8);
        w32((uint32_t)maxlevel); w32(entry); w32(n_upper);
        for (uint32_t id = 0; id < off.size(); ++id) {
            if (off[id] == kNone) continue;
            w32(id);
            uint32_t q = off[id];
            const uint32_t nlev = pool[q++];
            w32(nlev);
            for (uint32_t l = 0; l < nlev; ++l) {
                const uint32_t deg = pool[q++];
                w32(deg);
                os.write(reinterpret_cast<const char*>(pool.data() + q), (std::streamsize)deg * 4);
                q += deg;
            }
        }
    }

    // False (out untouched) on any inconsistency: caller falls back to legacy seeding.
    static bool read(std::istream& is, uint64_t N, HnswUpper& out) {
        auto r32 = [&](uint32_t& v) { is.read(reinterpret_cast<char*>(&v), 4); return (bool)is; };
        uint32_t magic = 0, ver = 0, ml = 0, entry = 0, n_upper = 0;
        uint64_t fileN = 0;
        if (!r32(magic) || !r32(ver) || magic != kMagic || ver != kVersion) return false;
        is.read(reinterpret_cast<char*>(&fileN), 8);
        if (!is || fileN != N) return false;
        if (!r32(ml) || !r32(entry) || !r32(n_upper)) return false;
        if ((int32_t)ml < 1 || (int32_t)ml > 64 || entry >= N || n_upper == 0 || n_upper > N) return false;
        HnswUpper u;
        u.maxlevel = (int32_t)ml; u.entry = entry;
        u.off.assign((size_t)N, kNone);
        for (uint32_t k = 0; k < n_upper; ++k) {
            uint32_t id, nlev;
            if (!r32(id) || !r32(nlev) || id >= N || u.off[id] != kNone || nlev < 1 || nlev > ml) return false;
            u.off[id] = (uint32_t)u.pool.size();
            u.pool.push_back(nlev);
            for (uint32_t l = 0; l < nlev; ++l) {
                uint32_t deg;
                if (!r32(deg) || deg > 4096) return false;
                const size_t at = u.pool.size();
                u.pool.resize(at + 1 + deg);
                u.pool[at] = deg;
                if (deg) is.read(reinterpret_cast<char*>(u.pool.data() + at + 1), (std::streamsize)deg * 4);
                if (!is) return false;
                for (uint32_t i = 0; i < deg; ++i) if (u.pool[at + 1 + i] >= N) return false;
            }
        }
        if (u.off[entry] == kNone) return false;
        out = std::move(u);
        return true;
    }
};

}  // namespace ArcFlare
