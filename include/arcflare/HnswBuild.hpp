// include/arcflare/HnswBuild.hpp
// Native HNSW construction for ArcFlare: builds the level-0 graph and the upper layers consumed by
// SearchParameters::hnsw_seed (HnswUpper) directly from the index's own fp16 vectors, so no external
// HNSW library is needed (compare HnswGraft.hpp, which imports an hnswlib graph instead).
//
// The algorithm is the standard HNSW insertion procedure (Malkov & Yashunin): geometric level draw
// (mL = 1/ln(M)), greedy descent above the node's level, ef_construction beam search per layer, the
// diversity ("heuristic") neighbor selection, bidirectional linking, and re-pruning of full neighbor
// lists. Level-0 lists hold up to 2*M links, upper-layer lists up to M. Nodes are inserted in parallel;
// every list access takes one striped lock at a time (never two), so the scheme cannot deadlock.
//
// Result: ArcFlareIndex::replaceGraphEdges(level-0 adjacency) + ArcFlareIndex::setHnswUpper(...).
// Call it after buildMultiTier() and before reorderForLocality() (it needs the identity node order).
#pragma once

#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/HnswUpper.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/MetricType.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/VectorRecord.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>
#ifdef _OPENMP
#  include <omp.h>
#endif

namespace ArcFlare {

struct HnswBuildParams {
    int      M               = 32;   // upper-layer degree; level 0 keeps up to 2*M links (>= 2)
    int      ef_construction = 200;  // beam width of the construction-time search (raised to >= M)
    uint64_t seed            = 42;   // level draw seed; the draw is a pure function of (seed, node id)
    int      n_threads       = 0;    // 0 = omp_get_max_threads()
};

namespace detail {

inline uint64_t hnsw_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

class HnswBuilder {
public:
    // data: row-major [N x D] floats (unit-normalized when `angular`). alive[i] == 0 nodes are skipped:
    // they get an empty adjacency and never appear in anyone's list.
    HnswBuilder(const float* data, size_t N, int D, bool angular, const std::vector<char>& alive,
                const HnswBuildParams& p)
        : data_(data), N_(N), D_(D), angular_(angular), alive_(alive),
          M_(std::max(2, p.M)), M0_(2 * std::max(2, p.M)),
          efc_(std::max(p.ef_construction, std::max(2, p.M))), seed_(p.seed),
          n_threads_(p.n_threads), stride0_(static_cast<size_t>(M0_) + 1),
          strideU_(static_cast<size_t>(M_) + 1), locks_(kLocks) {
        if (alive.size() != N) throw std::invalid_argument("HnswBuilder: alive mask size != N");
        if (D <= 0) throw std::invalid_argument("HnswBuilder: dimension must be positive");
    }

    void build() {
        levels_.assign(N_, 0);
        l0_.assign(N_ * stride0_, 0u);
        up_.assign(N_, {});
        std::vector<uint32_t> order;
        order.reserve(N_);
        const double mult = 1.0 / std::log(static_cast<double>(M_));
        for (size_t i = 0; i < N_; ++i) {
            if (!alive_[i]) continue;
            order.push_back(static_cast<uint32_t>(i));
            // U in (0, 1]; level = floor(-ln(U) * mL)
            const uint64_t r = hnsw_splitmix64(seed_ ^ (static_cast<uint64_t>(i) * 0xD6E8FEB86659FD93ull));
            const double u = (static_cast<double>(r >> 11) + 1.0) * (1.0 / 9007199254740992.0);
            const int lev = static_cast<int>(-std::log(u) * mult);
            levels_[i] = static_cast<uint8_t>(std::min(lev, 62));
            if (levels_[i] > 0) up_[i].assign(static_cast<size_t>(levels_[i]) * strideU_, 0u);
        }
        if (order.empty()) return;
        enter_ = order[0];
        maxlevel_ = levels_[order[0]];

        int nt = n_threads_;
#ifdef _OPENMP
        if (nt <= 0) nt = omp_get_max_threads();
#else
        nt = 1;
#endif
        if (nt < 1) nt = 1;
        if (order.size() < 2) return;

#ifdef _OPENMP
        #pragma omp parallel num_threads(nt)
        {
            Scratch sc(N_, static_cast<size_t>(M0_));
            #pragma omp for schedule(dynamic, 16)
            for (long long k = 1; k < static_cast<long long>(order.size()); ++k)
                insert(order[static_cast<size_t>(k)], sc);
        }
#else
        Scratch sc(N_, static_cast<size_t>(M0_));
        for (size_t k = 1; k < order.size(); ++k) insert(order[k], sc);
#endif
    }

    std::vector<std::vector<uint32_t>> level0() const {
        std::vector<std::vector<uint32_t>> adj(N_);
        for (size_t i = 0; i < N_; ++i) {
            if (!alive_[i]) continue;
            const uint32_t* l = &l0_[i * stride0_];
            adj[i].assign(l + 1, l + 1 + l[0]);
        }
        return adj;
    }

    HnswUpper upper() const {
        HnswUpper u;
        if (maxlevel_ < 1) return u;
        u.off.assign(N_, HnswUpper::kNone);
        for (size_t i = 0; i < N_; ++i) {
            const int L = levels_[i];
            if (!alive_[i] || L < 1) continue;
            u.off[i] = static_cast<uint32_t>(u.pool.size());
            u.pool.push_back(static_cast<uint32_t>(L));
            for (int l = 1; l <= L; ++l) {
                const uint32_t* links = &up_[i][static_cast<size_t>(l - 1) * strideU_];
                u.pool.push_back(links[0]);
                u.pool.insert(u.pool.end(), links + 1, links + 1 + links[0]);
            }
        }
        u.entry = enter_;
        u.maxlevel = maxlevel_;
        return u;
    }

    int maxLevel() const { return maxlevel_; }
    uint32_t entry() const { return enter_; }

private:
    using Cand = std::pair<float, uint32_t>;
    using MaxHeap = std::priority_queue<Cand>;
    using MinHeap = std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>>;
    static constexpr size_t kLocks = 1u << 16;

    struct Scratch {
        std::vector<uint32_t> tag;
        uint32_t epoch = 0;
        std::vector<uint32_t> nbrs;
        Scratch(size_t n, size_t m0) : tag(n, 0), nbrs(m0 + 1) {}
        void newEpoch() {
            if (++epoch == 0) { std::fill(tag.begin(), tag.end(), 0u); epoch = 1; }
        }
    };

    const float* vec(uint32_t i) const { return data_ + static_cast<size_t>(i) * D_; }
    float dist(uint32_t a, uint32_t b) const { return dist(vec(a), vec(b)); }
    float dist(const float* a, const float* b) const {
        return angular_ ? 1.0f - ip_f32(a, b, D_) : l2_sq(a, b, D_);
    }
    std::mutex& lockOf(uint32_t id) { return locks_[id & (kLocks - 1)]; }
    uint32_t* links(uint32_t id, int layer) {
        return layer == 0 ? &l0_[static_cast<size_t>(id) * stride0_]
                          : &up_[id][static_cast<size_t>(layer - 1) * strideU_];
    }

    // Copy node's list at `layer` under its lock. Returns the count.
    size_t readLinks(uint32_t id, int layer, uint32_t* out) {
        std::lock_guard<std::mutex> g(lockOf(id));
        const uint32_t* l = links(id, layer);
        const size_t n = l[0];
        std::copy(l + 1, l + 1 + n, out);
        return n;
    }

    // hnswlib getNeighborsByHeuristic2: keep a candidate only if it is closer to the query than to every
    // already-kept neighbor. Lists shorter than M are left untouched.
    void selectNeighbors(MaxHeap& top, size_t M) {
        if (top.size() < M) return;
        std::vector<Cand> asc(top.size());
        for (size_t i = asc.size(); i-- > 0;) { asc[i] = top.top(); top.pop(); }
        std::vector<Cand> kept;
        kept.reserve(M);
        for (const Cand& c : asc) {
            bool good = true;
            for (const Cand& r : kept) {
                if (dist(r.second, c.second) < c.first) { good = false; break; }
            }
            if (good) {
                kept.push_back(c);
                if (kept.size() >= M) break;
            }
        }
        for (const Cand& r : kept) top.push(r);
    }

    MaxHeap searchLayer(uint32_t ep, const float* q, int layer, Scratch& sc) {
        sc.newEpoch();
        MaxHeap top;
        MinHeap cand;
        const float d0 = dist(q, vec(ep));
        top.emplace(d0, ep);
        cand.emplace(d0, ep);
        float lower = d0;
        sc.tag[ep] = sc.epoch;
        while (!cand.empty()) {
            const Cand c = cand.top();
            if (c.first > lower && top.size() >= static_cast<size_t>(efc_)) break;
            cand.pop();
            const size_t n = readLinks(c.second, layer, sc.nbrs.data());
            for (size_t j = 0; j < n; ++j) {
                if (j + 1 < n) __builtin_prefetch(vec(sc.nbrs[j + 1]), 0, 1);
                const uint32_t nb = sc.nbrs[j];
                if (sc.tag[nb] == sc.epoch) continue;
                sc.tag[nb] = sc.epoch;
                const float d = dist(q, vec(nb));
                if (top.size() < static_cast<size_t>(efc_) || lower > d) {
                    cand.emplace(d, nb);
                    top.emplace(d, nb);
                    if (top.size() > static_cast<size_t>(efc_)) top.pop();
                    lower = top.top().first;
                }
            }
        }
        return top;
    }

    // Link `id` to its selected neighbors at `layer` and re-prune neighbor lists that overflow.
    // Returns the nearest selected neighbor (the entry point for the next layer down).
    uint32_t connect(uint32_t id, MaxHeap& top, int layer) {
        selectNeighbors(top, static_cast<size_t>(M_));
        std::vector<uint32_t> sel;
        sel.reserve(top.size());
        while (!top.empty()) { sel.push_back(top.top().second); top.pop(); }  // farthest first, like hnswlib
        const uint32_t nearest = sel.back();
        {
            std::lock_guard<std::mutex> g(lockOf(id));
            uint32_t* l = links(id, layer);
            l[0] = static_cast<uint32_t>(sel.size());
            std::copy(sel.begin(), sel.end(), l + 1);
        }
        const size_t Mcur = layer == 0 ? static_cast<size_t>(M0_) : static_cast<size_t>(M_);
        for (const uint32_t nb : sel) {
            std::lock_guard<std::mutex> g(lockOf(nb));
            uint32_t* l = links(nb, layer);
            const size_t sz = l[0];
            if (sz < Mcur) {
                l[sz + 1] = id;
                l[0] = static_cast<uint32_t>(sz + 1);
                continue;
            }
            MaxHeap cand;
            cand.emplace(dist(id, nb), id);
            for (size_t j = 0; j < sz; ++j) cand.emplace(dist(l[j + 1], nb), l[j + 1]);
            selectNeighbors(cand, Mcur);
            size_t pos = cand.size();
            l[0] = static_cast<uint32_t>(pos);
            while (!cand.empty()) { l[pos--] = cand.top().second; cand.pop(); }
        }
        return nearest;
    }

    void insert(uint32_t id, Scratch& sc) {
        const int level = levels_[id];
        std::unique_lock<std::mutex> global(global_mu_);
        const int maxl = maxlevel_;
        uint32_t cur = enter_;
        if (level <= maxl) global.unlock();   // a taller node keeps the lock until it publishes itself

        const float* q = vec(id);
        float curd = dist(q, vec(cur));
        for (int lev = maxl; lev > level; --lev) {
            for (bool changed = true; changed;) {
                changed = false;
                const size_t n = readLinks(cur, lev, sc.nbrs.data());
                for (size_t j = 0; j < n; ++j) {
                    const float d = dist(q, vec(sc.nbrs[j]));
                    if (d < curd) { curd = d; cur = sc.nbrs[j]; changed = true; break; }
                }
            }
        }
        for (int lev = std::min(level, maxl); lev >= 0; --lev) {
            MaxHeap top = searchLayer(cur, q, lev, sc);
            cur = connect(id, top, lev);
        }
        if (level > maxl) {
            maxlevel_ = level;
            enter_ = id;
        }
    }

    const float* data_;
    size_t N_;
    int D_;
    bool angular_;
    const std::vector<char>& alive_;
    int M_, M0_, efc_;
    uint64_t seed_;
    int n_threads_;
    size_t stride0_, strideU_;
    std::vector<uint8_t> levels_;
    std::vector<uint32_t> l0_;
    std::vector<std::vector<uint32_t>> up_;
    std::vector<std::mutex> locks_;
    std::mutex global_mu_;
    int maxlevel_ = 0;
    uint32_t enter_ = HnswUpper::kNone;
};

}  // namespace detail

// Build an HNSW graph (level 0 + upper layers) over `idx`'s vectors and install it: the level-0 lists
// replace the graph edges (RoutingPQ neighbor blocks / SQ4U colocation are rebuilt) and the upper layers
// become the hnsw_seed hierarchy. Requires buildMultiTier() to have run and no reorder yet applied.
inline void buildHnswGraph(ArcFlareIndex& idx, const HnswBuildParams& params = {}) {
    using Clock = std::chrono::steady_clock;
    const MetricType metric = idx.prop().metric;
    if (metric != MetricType::L2 && metric != MetricType::Angular && metric != MetricType::Cosine)
        throw std::invalid_argument("buildHnswGraph: only L2, Angular and Cosine are supported");
    if (!idx.hasMultiTier())
        throw std::runtime_error("buildHnswGraph: call buildMultiTier() first");
    if (!idx.idToExternal().empty())
        throw std::runtime_error("buildHnswGraph: must run before reorderForLocality()");
    const size_t N = idx.nodeCount();
    const int D = idx.dim();
    const uint16_t* raw = idx.rawFlat();
    if (N == 0 || D <= 0 || !raw)
        throw std::runtime_error("buildHnswGraph: index has no vectors");
    const bool angular = (metric != MetricType::L2);

    const auto t0 = Clock::now();
    std::vector<float, AlignedAlloc<float, 64>> data(N * static_cast<size_t>(D));
    std::vector<char> alive(N, 0);
    size_t n_alive = 0;
    for (size_t i = 0; i < N; ++i) {
        float* dst = data.data() + i * static_cast<size_t>(D);
        const uint16_t* src = raw + i * static_cast<size_t>(D);
        float n2 = 0.f;
        for (int d = 0; d < D; ++d) {
            dst[d] = fp16_to_float(src[d]);
            n2 += dst[d] * dst[d];
        }
        if (!idx.isNodeAlive(static_cast<uint32_t>(i))) continue;
        if (angular) {
            if (n2 < 1e-12f) continue;   // cannot normalize: leave unreachable, like a hole tombstone
            const float inv = 1.0f / std::sqrt(n2);
            for (int d = 0; d < D; ++d) dst[d] *= inv;
        }
        alive[i] = 1;
        ++n_alive;
    }
    std::fprintf(stderr, "[hnsw-build] nodes=%zu live=%zu M=%d ef_construction=%d threads=%d\n", N, n_alive,
                 params.M, params.ef_construction, params.n_threads);

    detail::HnswBuilder b(data.data(), N, D, angular, alive, params);
    b.build();
    const auto t1 = Clock::now();
    auto adj = b.level0();
    HnswUpper up = b.upper();
    std::fprintf(stderr, "[hnsw-build] graph built in %.2fs (maxlevel=%d entry=%u)\n",
                 std::chrono::duration<double>(t1 - t0).count(), b.maxLevel(), b.entry());

    idx.replaceGraphEdges(adj);   // drops any previous hierarchy: attach the new one afterwards
    if (!up.empty()) idx.setHnswUpper(std::move(up));
    std::fprintf(stderr, "[hnsw-build] installed in %.2fs\n",
                 std::chrono::duration<double>(Clock::now() - t1).count());
}

}  // namespace ArcFlare
