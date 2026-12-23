// include/arcflare/HnswUpper.hpp
// HNSW upper layers (level >= 1) in ArcFlare internal ids, used by the opt-in B1 search path
// (SearchParameters::hnsw_seed): greedy descent from the hnswlib entry point replaces centroid
// probe + cluster scan as the beam seed. Persisted as the OPTIONAL sidecar mt_hnsw_upper.bin.
//
// Memory: off[id] -> offset into pool (UINT32_MAX = node is level 0 only);
//         pool segment per node: [nlev][deg_1, nbr...][deg_2, nbr...]...   (level l = 1..nlev)
// Disk (little-endian): u32 magic 'HNSU' | u32 version=1 | u64 N | i32 maxlevel | u32 entry |
//         u32 n_upper | n_upper x { u32 id, pool segment } | [optional trailer, native hierarchies only:
//         u32 'HNSM' | u32 trailer_version=1 | u32 M | u32 ef_construction | u64 seed]
// A file without the trailer (every hnswlib graft, every older build) is read as before; a v1 reader that
// predates the trailer ignores the trailing bytes, so the sidecar version stays 1 in both directions.
//
// Native (mutable) hierarchies, see the "native" block below: built from ArcFlare's own vectors by
// buildNative(), maintained by insertNode()/removeNode(). All mutation happens with the owning
// index's graph mutex held exclusively (ArcFlareIndex insert/insertBatch/remove/buildNativeUpper); searches
// hold it shared, so readers never see a half-written segment. Nodes are never edited in place: a changed
// neighbour list is re-written as a new pool segment and off[] is repointed (copy-on-write), the old
// segment becomes garbage that compactPool() reclaims.
#pragma once

#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/Compiler.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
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
    static constexpr uint32_t kNone = UINT32_MAX;
    static constexpr uint32_t kMagic = 0x55534E48u; // "HNSU"
    static constexpr uint32_t kVersion = 1;
    static constexpr uint32_t kTrailerMagic = 0x4D534E48u; // "HNSM"
    static constexpr uint32_t kTrailerVersion = 1;
    static constexpr int kMaxLevel = 16;

    // Parameters of a natively built hierarchy; persisted so insert() can keep maintaining it after load.
    struct NativeParams {
        uint32_t M = 32;                // max degree per upper layer, level draw mL = 1/ln(M); 2..256
        uint32_t ef_construction = 200; // beam width per layer while linking (raised to >= M)
        uint64_t seed = 42;             // level draw is a pure function of (seed, id)
        bool valid() const { return M >= 2 && M <= 256 && ef_construction >= 1 && ef_construction <= 100000; }
    };

    struct DenseView {
        int32_t maxlevel = 0;
        uint32_t entry_uid = kNone;
        std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> uid_to_gid;
        std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> dense_off;
        std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> dense_pool;

        bool empty() const { return maxlevel < 1 || entry_uid == kNone || uid_to_gid.empty(); }
        void clear() {
            maxlevel = 0;
            entry_uid = kNone;
            decltype(uid_to_gid){}.swap(uid_to_gid);
            decltype(dense_off){}.swap(dense_off);
            decltype(dense_pool){}.swap(dense_pool);
        }
        inline bool nbrs(uint32_t uid, int l, const uint32_t*& p, uint16_t& n) const {
            if (l < 1 || uid >= dense_off.size()) return false;
            const uint32_t o = dense_off[uid];
            const int nlev = static_cast<int>(dense_pool[o]);
            if (nlev < l) return false;
            uint32_t q = o + 1;
            for (int i = nlev; i > l; --i) q += 1 + dense_pool[q];
            n = static_cast<uint16_t>(dense_pool[q]);
            p = dense_pool.data() + q + 1;
            return true;
        }
    };

    int32_t maxlevel = 0;
    uint32_t entry = kNone;
    std::vector<uint32_t> off;
    std::vector<uint32_t> pool;
    bool native = false; // true: built/maintained by ArcFlare (params below are meaningful)
    NativeParams np;
    uint32_t n_nodes = 0; // runtime: upper nodes (level >= 1), maintained by the native routines
    size_t garbage = 0;   // runtime: dead words in pool (replaced segments)
    // runtime scratch (mutations run under the owner's exclusive lock): epoch-stamped visited set of searchLayer, and a
    // lazily built list of the upper ids so entry repair / removal scan O(upper nodes), not O(N).
    std::vector<uint32_t> vis_;
    uint32_t vis_epoch_ = 0;
    std::vector<uint32_t> up_ids_;
    bool up_ids_ok_ = false;
    mutable std::unique_ptr<std::once_flag> dense_once_{std::make_unique<std::once_flag>()};
    mutable DenseView dense_;
    // Incremental upkeep of a built dense view (see syncDense): gid -> uid of the view, the gids whose segment was
    // written since the last sync (recorded only while a view exists), and the dead words that re-written segments left
    // in dense_.dense_pool.
    struct U32Map {
        std::vector<uint64_t> slots_; // (uint64_t(key) << 32) | val; UINT64_MAX = empty
        uint32_t mask_ = 0;
        size_t size_ = 0;

        static uint64_t pack(uint32_t k, uint32_t v) {
            return (static_cast<uint64_t>(k) << 32) | static_cast<uint64_t>(v);
        }
        static uint32_t hash(uint32_t k) {
            uint32_t x = k * 0x9E3779B1u;
            return x ^ (x >> 16);
        }
        void clear() {
            decltype(slots_){}.swap(slots_);
            mask_ = 0;
            size_ = 0;
        }
        void init(size_t expected) {
            const size_t cap = std::bit_ceil(std::max<size_t>(16, expected * 2));
            slots_.assign(cap, UINT64_MAX);
            mask_ = static_cast<uint32_t>(cap - 1);
            size_ = 0;
        }
        void rehash(size_t new_cap) {
            std::vector<uint64_t> old = std::move(slots_);
            slots_.assign(new_cap, UINT64_MAX);
            mask_ = static_cast<uint32_t>(new_cap - 1);
            size_ = 0;
            for (uint64_t kv : old) {
                if (kv != UINT64_MAX) set(static_cast<uint32_t>(kv >> 32), static_cast<uint32_t>(kv));
            }
        }
        uint32_t get(uint32_t k) const {
            if (slots_.empty()) return kNone;
            uint32_t i = hash(k) & mask_;
            for (;;) {
                const uint64_t kv = slots_[i];
                if (kv == UINT64_MAX) return kNone;
                if (static_cast<uint32_t>(kv >> 32) == k) return static_cast<uint32_t>(kv);
                i = (i + 1u) & mask_;
            }
        }
        void set(uint32_t k, uint32_t v) {
            if (slots_.empty()) init(16);
            if ((size_ + 1) * 2 > slots_.size()) rehash(slots_.size() * 2);
            uint32_t i = hash(k) & mask_;
            for (;;) {
                const uint64_t kv = slots_[i];
                if (kv == UINT64_MAX) {
                    slots_[i] = pack(k, v);
                    ++size_;
                    return;
                }
                if (static_cast<uint32_t>(kv >> 32) == k) {
                    slots_[i] = pack(k, v);
                    return;
                }
                i = (i + 1u) & mask_;
            }
        }
    };
    mutable U32Map g2u_;
    mutable std::vector<uint32_t> dirty_;
    mutable size_t dense_garbage_ = 0;

    HnswUpper() = default;
    HnswUpper(HnswUpper&&) noexcept = default;
    HnswUpper& operator=(HnswUpper&&) noexcept = default;
    HnswUpper(const HnswUpper& o)
        : maxlevel(o.maxlevel), entry(o.entry), off(o.off), pool(o.pool), native(o.native), np(o.np),
          n_nodes(o.n_nodes), garbage(o.garbage), dense_once_(std::make_unique<std::once_flag>()) {}
    HnswUpper& operator=(const HnswUpper& o) {
        if (this != &o) {
            maxlevel = o.maxlevel;
            entry = o.entry;
            off = o.off;
            pool = o.pool;
            native = o.native;
            np = o.np;
            n_nodes = o.n_nodes;
            garbage = o.garbage;
            up_ids_ok_ = false;
            invalidateDense();
        }
        return *this;
    }

    bool empty() const { return maxlevel < 1 || entry == kNone; }
    void invalidateDense() const {
        dense_once_ = std::make_unique<std::once_flag>();
        dense_.clear();
    }
    // Drops the hierarchy; `native`/`np` survive so a re-built hierarchy keeps its parameters.
    void clear() {
        maxlevel = 0;
        entry = kNone;
        decltype(off){}.swap(off);
        decltype(pool){}.swap(pool);
        n_nodes = 0;
        garbage = 0;
        decltype(vis_){}.swap(vis_);
        decltype(up_ids_){}.swap(up_ids_);
        up_ids_ok_ = false;
        invalidateDense();
    }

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
            g2u_.init(n_up);
            dense_garbage_ = 0;
            dirty_.clear();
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
                    g2u_.set(gid, uid);
                    dense_.uid_to_gid[uid] = gid;
                }
            }
            dense_.entry_uid = g2u_.get(entry);
            if (dense_.entry_uid == kNone) {
                dense_.clear();
                return;
            }
            dense_.maxlevel = maxlevel;
            for (uint32_t u = 0; u < n_up; ++u) emitDenseSeg(u, dense_.uid_to_gid[u]);
            if (!native) g2u_.clear();
        });
    }
    // Appends upper node `gid`'s lists to the dense pool in uid space (neighbours without a uid are dropped) and points
    // dense_off[uid] at them.
    void emitDenseSeg(uint32_t uid, uint32_t gid) const {
        const size_t N = off.size();
        uint32_t q = off[gid];
        const uint32_t nlev = pool[q++];
        dense_.dense_off[uid] = static_cast<uint32_t>(dense_.dense_pool.size());
        dense_.dense_pool.push_back(nlev);
        StackOrHeapBuf<uint32_t, 64, 64> lv_off(nlev);
        for (uint32_t l = 0; l < nlev; ++l) {
            lv_off[l] = q;
            const uint32_t deg = pool[q];
            q += 1 + deg;
        }
        // Store levels descending (nlev..1) so top-level nbrs() is O(1).
        for (int l = static_cast<int>(nlev) - 1; l >= 0; --l) {
            uint32_t lq = lv_off[l];
            const uint32_t deg = pool[lq++];
            const size_t dpos = dense_.dense_pool.size();
            dense_.dense_pool.push_back(0);
            uint32_t kept = 0;
            for (uint32_t i = 0; i < deg; ++i) {
                const uint32_t ngid = pool[lq + i];
                const uint32_t nuid = (ngid < N) ? g2u_.get(ngid) : kNone;
                if (nuid != kNone) {
                    dense_.dense_pool.push_back(nuid);
                    ++kept;
                }
            }
            dense_.dense_pool[dpos] = kept;
        }
    }
    // Brings a built dense view up to date after insertNode() calls (owner's exclusive lock held): new upper nodes get
    // the next uids and every node whose lists changed gets a fresh segment appended (the old one becomes garbage),
    // instead of rebuilding the whole view (O(upper nodes x degree)) on the next search. The result answers every query
    // exactly like a rebuilt view (same lists in the same order; only the uid numbering differs). False: no view is
    // built, or patching is not worth it (large delta, too much garbage); the caller must invalidateDense() and let
    // ensureDense() rebuild.
    bool syncDense() {
        std::vector<uint32_t> d;
        d.swap(dirty_);
        if (dense_.empty()) return false;
        std::sort(d.begin(), d.end());
        d.erase(std::unique(d.begin(), d.end()), d.end());
        const size_t n_old = dense_.uid_to_gid.size();
        if (d.size() * 8 > n_old + 64) return false;
        for (uint32_t g : d) {
            if (off[g] == kNone) return false;
            if (g2u_.get(g) != kNone) continue;
            g2u_.set(g, static_cast<uint32_t>(dense_.uid_to_gid.size()));
            dense_.uid_to_gid.push_back(g);
            dense_.dense_off.push_back(0);
        }
        for (uint32_t g : d) {
            const uint32_t uid = g2u_.get(g);
            if (uid < n_old) { // the old segment of an existing node is dead from now on
                uint32_t q = dense_.dense_off[uid];
                const uint32_t nlev = dense_.dense_pool[q++];
                for (uint32_t l = 0; l < nlev; ++l) q += 1 + dense_.dense_pool[q];
                dense_garbage_ += q - dense_.dense_off[uid];
            }
            emitDenseSeg(uid, g);
        }
        const uint32_t euid = g2u_.get(entry);
        if (euid == kNone) return false;
        dense_.maxlevel = maxlevel;
        dense_.entry_uid = euid;
        return !(dense_garbage_ > 4096 && dense_garbage_ * 2 > dense_.dense_pool.size());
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

    struct DescendResult {
        uint32_t id;
        float dist;
        uint32_t evals;
    };

    // hnswlib searchKnn upper-layer phase: greedy ef=1 walk, levels maxlevel..1.
    // dist(id)->float, alive(id)->bool. id == kNone iff no live upper node exists.
    template <class Dist, class Alive> DescendResult descend(Dist&& dist, Alive&& alive) const {
        uint32_t evals = 0;
        uint32_t cur = entry;
        if (cur == kNone) return {kNone, 0.f, 0};
        if (!alive(cur)) { // entry removed: restart from any live upper node
            cur = kNone;
            for (uint32_t id = 0; id < off.size(); ++id)
                if (off[id] != kNone && alive(id)) {
                    cur = id;
                    break;
                }
            if (cur == kNone) return {kNone, 0.f, 0};
        }
        float d = dist(cur);
        ++evals;
        for (int l = maxlevel; l >= 1; --l) {
            for (bool changed = true; changed;) {
                changed = false;
                const uint32_t* p;
                uint16_t n;
                if (!nbrs(cur, l, p, n)) break;
                for (uint16_t i = 0; i < n; ++i) {
                    const uint32_t nb = p[i];
                    if (!alive(nb)) continue;
                    const float dn = dist(nb);
                    ++evals;
                    if (dn < d) {
                        d = dn;
                        cur = nb;
                        changed = true;
                    }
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
                if (off[id] != kNone && alive(id)) {
                    cur = id;
                    break;
                }
            if (cur == kNone) return {kNone, 0.f, 0};
        }
        float d = dist1(cur);
        ++evals;
        uint32_t ids[64];
        float dists[64];
        for (int l = maxlevel; l >= 1; --l) {
            for (bool changed = true; changed;) {
                changed = false;
                const uint32_t* p;
                uint16_t n;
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
                        if (dists[k] < d) {
                            d = dists[k];
                            cur = ids[k];
                            changed = true;
                        }
                    }
                }
            }
        }
        return {cur, d, evals};
    }

    struct DescendResultI32 {
        uint32_t id = kNone;
        int32_t score = 0;
        uint32_t evals = 0;
    };

    template <class ScoreT, bool MAXIMIZE, class Score1, class ScoreN, class Prefetch>
    std::pair<uint32_t, std::pair<ScoreT, uint32_t>> descendDenseBatchCore(Score1&& score1, ScoreN&& scoreN,
                                                                           Prefetch&& pf) const {
        uint32_t evals = 0;
        uint32_t cur = dense_.entry_uid;
        if (cur == kNone) [[unlikely]]
            return {kNone, {ScoreT{}, 0}};
        ScoreT best = score1(cur);
        ++evals;
        alignas(64) uint32_t ids[64];
        alignas(64) ScoreT scores[64];
        alignas(64) uint32_t seen[128];
        std::fill_n(seen, 128, kNone);
        seen[(cur * 2654435761u) >> 25] = cur;
        for (int l = dense_.maxlevel; l >= 1; --l) {
            for (bool changed = true; changed;) {
                changed = false;
                const uint32_t* p;
                uint16_t n;
                if (!dense_.nbrs(cur, l, p, n)) break;
                uint16_t pos = 0;
                while (pos < n) {
                    int cnt = 0;
                    while (pos < n && cnt < 64) {
                        const uint32_t nb = p[pos++];
                        const uint32_t slot = (nb * 2654435761u) >> 25;
                        if (seen[slot] == nb) continue;
                        seen[slot] = nb;
                        pf(nb);
                        ids[cnt++] = nb;
                    }
                    if (cnt == 0) [[unlikely]]
                        continue;
                    scoreN(ids, cnt, scores);
                    evals += static_cast<uint32_t>(cnt);
                    const uint32_t prev_cur = cur;
                    for (int k = 0; k < cnt; ++k) {
                        if constexpr (MAXIMIZE) {
                            if (scores[k] > best) {
                                best = scores[k];
                                cur = ids[k];
                            }
                        } else {
                            if (scores[k] < best) {
                                best = scores[k];
                                cur = ids[k];
                            }
                        }
                    }
                    if (cur != prev_cur) changed = true;
                }
            }
        }
        return {dense_.uid_to_gid[cur], {best, evals}};
    }

    // Compact uid-space batched greedy upper descent (no tombstones) with per-level dedup cache.
    // Because d decreases monotonically per level, skipping previously evaluated uids is bit-exact.
    template <class Dist1, class DistN, class Prefetch>
    DescendResult descendDenseBatch(Dist1&& dist1, DistN&& distN, Prefetch&& pf) const {
        auto r = descendDenseBatchCore<float, false>(std::forward<Dist1>(dist1), std::forward<DistN>(distN),
                                                     std::forward<Prefetch>(pf));
        return {r.first, r.second.first, r.second.second};
    }

    template <bool MAXIMIZE, class Score1, class ScoreN, class Prefetch>
    DescendResultI32 descendDenseBatchI32(Score1&& score1, ScoreN&& scoreN, Prefetch&& pf) const {
        auto r = descendDenseBatchCore<int32_t, MAXIMIZE>(std::forward<Score1>(score1), std::forward<ScoreN>(scoreN),
                                                          std::forward<Prefetch>(pf));
        return {r.first, r.second.first, r.second.second};
    }

    // ======================= native (mutable) hierarchy =======================
    // dist(a, b) -> float is the node-to-node distance (a is the node being linked / re-pruned, so the
    // caller may cache a's decoded vector); alive(id) -> bool filters tombstones. Everything below is deterministic:
    // ties break on (distance, id), the level draw is a pure function of (seed, id), and nodes are inserted in
    // ascending id order by buildNative().
    using DistId = std::pair<float, uint32_t>;

    bool isUpper(uint32_t id) const { return id < off.size() && off[id] != kNone; }

    static uint64_t mix64(uint64_t x) { // splitmix64 finalizer
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }
    // Geometric level with mL = 1/ln(M): P(level >= 1) = 1/M. 0 = not an upper node.
    static int drawLevel(uint64_t seed, uint32_t id, uint32_t M) {
        const uint64_t h = mix64(seed ^ (static_cast<uint64_t>(id) * 0xD6E8FEB86659FD93ull));
        const double u = static_cast<double>((h >> 11) + 1) * (1.0 / 9007199254740992.0); // (0, 1]
        const int l = static_cast<int>(-std::log(u) / std::log(static_cast<double>(M)));
        return std::min(l, kMaxLevel);
    }

    size_t segWords(uint32_t o) const {
        size_t q = o + 1;
        for (uint32_t l = 0, n = pool[o]; l < n; ++l) q += 1 + pool[q];
        return q - o;
    }
    uint32_t appendEmptySeg(int L) {
        const uint32_t o = static_cast<uint32_t>(pool.size());
        pool.push_back(static_cast<uint32_t>(L));
        pool.insert(pool.end(), static_cast<size_t>(L), 0u); // L empty lists: deg = 0
        return o;
    }
    std::vector<std::vector<uint32_t>> levelsOf(uint32_t id) const {
        std::vector<std::vector<uint32_t>> lv(pool[off[id]]);
        for (size_t l = 1; l <= lv.size(); ++l) {
            const uint32_t* p = nullptr;
            uint16_t n = 0;
            nbrs(id, static_cast<int>(l), p, n);
            lv[l - 1].assign(p, p + n);
        }
        return lv;
    }
    // Copy-on-write: the node's segment is re-written at the end of pool with level l's list replaced by
    // list[0..n); the old segment becomes garbage.
    void setList(uint32_t id, int l, const uint32_t* list, size_t n) {
        auto lv = levelsOf(id);
        lv[static_cast<size_t>(l) - 1].assign(list, list + n);
        garbage += segWords(off[id]);
        const uint32_t o = static_cast<uint32_t>(pool.size());
        pool.push_back(static_cast<uint32_t>(lv.size()));
        for (const auto& x : lv) {
            pool.push_back(static_cast<uint32_t>(x.size()));
            pool.insert(pool.end(), x.begin(), x.end());
        }
        off[id] = o;
        if (!dense_.empty()) dirty_.push_back(id);
    }
    // Re-packs pool in id order, dropping replaced segments.
    void compactPool() {
        std::vector<uint32_t> np_;
        np_.reserve(pool.size() - std::min(garbage, pool.size()));
        for (uint32_t id = 0; id < off.size(); ++id) {
            if (off[id] == kNone) continue;
            const size_t w = segWords(off[id]), o = off[id];
            off[id] = static_cast<uint32_t>(np_.size());
            np_.insert(np_.end(), pool.begin() + static_cast<std::ptrdiff_t>(o),
                       pool.begin() + static_cast<std::ptrdiff_t>(o + w));
        }
        pool.swap(np_);
        garbage = 0;
    }
    // Ids of the upper nodes (unordered). Built lazily by one O(N) scan, then kept by insertNode/removeNode.
    const std::vector<uint32_t>& upperIds() {
        if (!up_ids_ok_) {
            up_ids_.clear();
            for (uint32_t id = 0; id < off.size(); ++id)
                if (off[id] != kNone) up_ids_.push_back(id);
            up_ids_ok_ = true;
        }
        return up_ids_;
    }

    // Best-first search of layer l from `eps`; result ascending by (dist, id), at most ef entries.
    template <class Dist, class Alive>
    std::vector<DistId> searchLayer(uint32_t q, const std::vector<DistId>& eps, size_t ef, int l, Dist& dist,
                                    Alive& alive) {
        if (vis_.size() < off.size()) vis_.resize(off.size(), 0);
        if (++vis_epoch_ == 0) {
            std::fill(vis_.begin(), vis_.end(), 0u);
            vis_epoch_ = 1;
        }
        auto minc = [](const DistId& a, const DistId& b) { return a > b; };
        std::vector<DistId> cand(eps), top(eps);
        for (const auto& e : eps) vis_[e.second] = vis_epoch_;
        std::make_heap(cand.begin(), cand.end(), minc);
        std::make_heap(top.begin(), top.end());
        while (!cand.empty()) {
            const DistId c = cand.front();
            std::pop_heap(cand.begin(), cand.end(), minc);
            cand.pop_back();
            if (top.size() >= ef && c.first > top.front().first) break;
            const uint32_t* p;
            uint16_t n;
            if (!nbrs(c.second, l, p, n)) continue;
            for (uint16_t i = 0; i < n; ++i) {
                const uint32_t nb = p[i];
                if (nb >= vis_.size() || vis_[nb] == vis_epoch_) continue;
                vis_[nb] = vis_epoch_;
                if (!alive(nb)) continue;
                const DistId e{dist(q, nb), nb};
                if (top.size() < ef || e < top.front()) {
                    cand.push_back(e);
                    std::push_heap(cand.begin(), cand.end(), minc);
                    top.push_back(e);
                    std::push_heap(top.begin(), top.end());
                    if (top.size() > ef) {
                        std::pop_heap(top.begin(), top.end());
                        top.pop_back();
                    }
                }
            }
        }
        std::sort_heap(top.begin(), top.end());
        return top;
    }

    // Diversity (heuristic) selection: keep c unless some already-kept s is closer to c than the owner is.
    template <class Dist>
    static std::vector<uint32_t> selectDiverse(const std::vector<DistId>& cands, size_t M, Dist& dist) {
        std::vector<uint32_t> out;
        for (const auto& c : cands) {
            if (out.size() >= M) break;
            bool good = true;
            for (uint32_t s : out)
                if (dist(c.second, s) < c.first) {
                    good = false;
                    break;
                }
            if (good) out.push_back(c.second);
        }
        return out;
    }

    // Adds `id` to nb's level-l list; a full list is re-selected from (list + id) around nb.
    template <class Dist> void addLink(uint32_t nb, int l, uint32_t id, Dist& dist) {
        const uint32_t* p;
        uint16_t n;
        if (!nbrs(nb, l, p, n)) return;
        if (n < np.M) {
            std::vector<uint32_t> list(p, p + n);
            list.push_back(id);
            setList(nb, l, list.data(), list.size());
            return;
        }
        std::vector<DistId> c;
        c.reserve(static_cast<size_t>(n) + 1);
        for (uint16_t i = 0; i < n; ++i) c.push_back({dist(nb, p[i]), p[i]});
        c.push_back({dist(nb, id), id});
        std::sort(c.begin(), c.end());
        const auto sel = selectDiverse(c, np.M, dist);
        setList(nb, l, sel.data(), sel.size());
    }

    // Links a new upper node `id` (not yet an upper node) with `L` >= 1 levels, top-down (Malkov & Yashunin
    // Alg. 1 restricted to levels >= 1). The first node becomes the entry.
    template <class Dist, class Alive> void insertNode(uint32_t id, int L, Dist& dist, Alive& alive) {
        if (id >= off.size()) off.resize(static_cast<size_t>(id) + 1, kNone);
        const size_t ef = std::max<size_t>(np.ef_construction, np.M);
        if (up_ids_ok_) up_ids_.push_back(id);
        if (!dense_.empty()) dirty_.push_back(id);
        if (entry == kNone) {
            off[id] = appendEmptySeg(L);
            entry = id;
            maxlevel = L;
            ++n_nodes;
            return;
        }
        uint32_t cur = entry;
        float d = dist(id, cur);
        for (int l = maxlevel; l > L; --l) {
            for (bool changed = true; changed;) {
                changed = false;
                const uint32_t* p;
                uint16_t n;
                if (!nbrs(cur, l, p, n)) break;
                for (uint16_t i = 0; i < n; ++i) {
                    if (!alive(p[i])) continue;
                    const float dn = dist(id, p[i]);
                    if (dn < d) {
                        d = dn;
                        cur = p[i];
                        changed = true;
                    }
                }
            }
        }
        std::vector<std::vector<uint32_t>> lv(static_cast<size_t>(L));
        std::vector<DistId> eps{{d, cur}};
        const int top = std::min<int>(L, maxlevel);
        for (int l = top; l >= 1; --l) {
            eps = searchLayer(id, eps, ef, l, dist, alive);
            lv[static_cast<size_t>(l) - 1] = selectDiverse(eps, np.M, dist);
        }
        off[id] = appendEmptySeg(L);
        for (int l = 1; l <= top; ++l)
            setList(id, l, lv[static_cast<size_t>(l) - 1].data(), lv[static_cast<size_t>(l) - 1].size());
        ++n_nodes;
        for (int l = 1; l <= top; ++l)
            for (uint32_t nb : lv[static_cast<size_t>(l) - 1]) addLink(nb, l, id, dist);
        if (L > maxlevel) {
            maxlevel = L;
            entry = id;
        }
        if (garbage > 4096 && garbage * 2 > pool.size()) compactPool();
    }

    // Deterministic hierarchy over ids [0, N): every alive, eligible id whose drawn level is >= 1 is inserted in
    // ascending id order. If no id is drawn (tiny N) the lowest eligible id is promoted to level 1.
    // eligible(id) is the extra promotion filter (e.g. angular zero-norm rows); it is not applied to links.
    template <class Dist, class Alive, class Eligible>
    static HnswUpper buildNative(size_t N, const NativeParams& p, Dist&& dist, Alive&& alive, Eligible&& eligible) {
        HnswUpper u;
        u.native = true;
        u.np = p;
        u.off.assign(N, kNone);
        uint32_t first = kNone;
        for (uint32_t id = 0; id < N; ++id) {
            if (!alive(id) || !eligible(id)) continue;
            if (first == kNone) first = id;
            const int L = drawLevel(p.seed, id, p.M);
            if (L >= 1) u.insertNode(id, L, dist, alive);
        }
        if (u.entry == kNone && first != kNone) u.insertNode(first, 1, dist, alive);
        std::vector<uint32_t>{}.swap(u.vis_);
        u.vis_epoch_ = 0;
        return u;
    }

    // Entry stranded by a removal: the live node of the highest level (lowest id on ties) becomes the entry.
    // O(upper nodes), once per entry removal, never on the query path. Clears the hierarchy if none remains.
    template <class Alive> bool repairEntry(Alive&& alive) {
        uint32_t best = 0, e = kNone;
        for (uint32_t id : upperIds()) {
            if (!alive(id)) continue;
            const uint32_t lv = pool[off[id]];
            if (lv > best || (lv == best && id < e)) {
                best = lv;
                e = id;
            }
        }
        if (e == kNone) {
            clear();
            return false;
        }
        entry = e;
        maxlevel = static_cast<int32_t>(best);
        invalidateDense();
        return true;
    }

    // Physically removes upper node `id` (call after the owner tombstoned it) and re-connects its former
    // in-neighbours: each live node that listed it at level l re-selects its list from (live list + the removed
    // node's own level-l neighbours), like hnswlib/Vespa's mutual reconnect. Cost: one pass over the upper nodes'
    // lists (O(n_upper * M)) plus ~M small selections, so the stall is independent of the number of removals.
    // The entry is repaired if it was the removed node.
    template <class Dist, class Alive> void removeNode(uint32_t id, Dist& dist, Alive& alive) {
        if (!isUpper(id)) return;
        const auto gone = levelsOf(id);
        upperIds(); // before off[id] is cleared, so it still lists id
        up_ids_.erase(std::find(up_ids_.begin(), up_ids_.end(), id));
        garbage += segWords(off[id]);
        off[id] = kNone;
        --n_nodes;
        if (n_nodes == 0) {
            clear();
            return;
        }
        std::vector<uint32_t> ids;
        std::vector<DistId> c;
        for (uint32_t u : up_ids_) {
            const int top = std::min<int>(static_cast<int>(pool[off[u]]), static_cast<int>(gone.size()));
            for (int l = 1; l <= top; ++l) {
                const uint32_t* p = nullptr;
                uint16_t n = 0;
                nbrs(u, l, p, n);
                if (std::find(p, p + n, id) == p + n) continue;
                ids.assign(p, p + n);
                ids.erase(std::remove(ids.begin(), ids.end(), id), ids.end());
                for (uint32_t x : gone[static_cast<size_t>(l) - 1])
                    if (x != u && isUpper(x) && alive(x)) ids.push_back(x);
                std::sort(ids.begin(), ids.end());
                ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
                c.clear();
                for (uint32_t x : ids) c.push_back({dist(u, x), x});
                std::sort(c.begin(), c.end());
                const auto sel = selectDiverse(c, np.M, dist);
                setList(u, l, sel.data(), sel.size());
            }
        }
        if (entry == id) repairEntry(alive);
        if (garbage > 4096 && garbage * 2 > pool.size()) compactPool();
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
        r.native = native;
        r.np = np;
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
            ++r.n_nodes;
            r.pool.push_back(nlev);
            for (uint32_t l = 0; l < nlev; ++l) {
                const uint32_t deg = pool[q++];
                const size_t dpos = r.pool.size();
                r.pool.push_back(0);
                uint32_t kept = 0;
                for (uint32_t i = 0; i < deg; ++i) {
                    const uint32_t nb = m(pool[q + i]);
                    if (nb < N) {
                        r.pool.push_back(nb);
                        ++kept;
                    }
                }
                r.pool[dpos] = kept;
                q += deg;
            }
        }
        if (r.entry >= N || r.off[r.entry] == kNone) {
            r.entry = kNone;
            uint32_t best = 0;
            for (uint32_t id = 0; id < N; ++id)
                if (r.off[id] != kNone && r.pool[r.off[id]] > best) {
                    best = r.pool[r.off[id]];
                    r.entry = id;
                }
            if (r.entry == kNone) {
                clear();
                return;
            }
            r.maxlevel = (int32_t)best;
        }
        *this = std::move(r);
    }

    void write(std::ostream& os, uint64_t N) const {
        auto w32 = [&](uint32_t v) { os.write(reinterpret_cast<const char*>(&v), 4); };
        uint32_t n_upper = 0;
        for (uint32_t o : off)
            if (o != kNone) ++n_upper;
        w32(kMagic);
        w32(kVersion);
        os.write(reinterpret_cast<const char*>(&N), 8);
        w32((uint32_t)maxlevel);
        w32(entry);
        w32(n_upper);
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
        if (native) {
            w32(kTrailerMagic);
            w32(kTrailerVersion);
            w32(np.M);
            w32(np.ef_construction);
            os.write(reinterpret_cast<const char*>(&np.seed), 8);
        }
    }

    // False (out untouched) on any inconsistency: caller falls back to legacy seeding.
    static bool read(std::istream& is, uint64_t N, HnswUpper& out) {
        auto r32 = [&](uint32_t& v) {
            is.read(reinterpret_cast<char*>(&v), 4);
            return (bool)is;
        };
        uint32_t magic = 0, ver = 0, ml = 0, entry = 0, n_upper = 0;
        uint64_t fileN = 0;
        if (!r32(magic) || !r32(ver) || magic != kMagic || ver != kVersion) return false;
        is.read(reinterpret_cast<char*>(&fileN), 8);
        if (!is || fileN != N) return false;
        if (!r32(ml) || !r32(entry) || !r32(n_upper)) return false;
        if ((int32_t)ml < 1 || (int32_t)ml > 64 || entry >= N || n_upper == 0 || n_upper > N) return false;
        HnswUpper u;
        u.maxlevel = (int32_t)ml;
        u.entry = entry;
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
                for (uint32_t i = 0; i < deg; ++i)
                    if (u.pool[at + 1 + i] >= N) return false;
            }
        }
        if (u.off[entry] == kNone) return false;
        u.n_nodes = n_upper;
        if (is.peek() != std::istream::traits_type::eof()) { // optional native trailer; anything else is corrupt
            uint32_t tm = 0, tv = 0;
            if (!r32(tm) || !r32(tv) || tm != kTrailerMagic || tv != kTrailerVersion) return false;
            uint32_t M = 0, efc = 0;
            uint64_t seed = 0;
            if (!r32(M) || !r32(efc)) return false;
            is.read(reinterpret_cast<char*>(&seed), 8);
            if (!is) return false;
            u.np = NativeParams{M, efc, seed};
            if (!u.np.valid() || is.peek() != std::istream::traits_type::eof()) return false;
            u.native = true;
        }
        out = std::move(u);
        return true;
    }
};

} // namespace ArcFlare
