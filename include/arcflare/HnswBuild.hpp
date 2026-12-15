// include/arcflare/HnswBuild.hpp
// Native HNSW construction for ArcFlare: builds the level-0 graph and the upper layers consumed by
// SearchParameters::hnsw_seed (HnswUpper) directly from the index's own fp16 vectors, so no external
// HNSW library is needed (compare HnswGraft.hpp, which imports an hnswlib graph instead).
//
// The algorithm is the standard HNSW insertion procedure (Malkov & Yashunin): geometric level draw
// (mL = 1/ln(M)), greedy descent above the node's level, ef_construction beam search per layer, the
// diversity ("heuristic") neighbor selection (with optional alpha relaxation and keep_pruned backfill),
// bidirectional linking, and re-pruning of full neighbor lists. Level-0 lists hold up to 2*M links,
// upper-layer lists up to M.
//
// Concurrency: nodes are inserted in parallel via OpenMP. Concurrent neighbor-list reads use a
// wait-free (on quiescent nodes) C++20 std::atomic_ref seqlock with 64-byte padded per-node rows,
// eliminating reader-side lock writes and false sharing on hub nodes; writers serialize per node via
// striped padded mutexes. Distance evaluations use compact U8_S8 (exact integer L2 in [0, 255]) or
// FP16 4-way SIMD kernels with windowed prefetching.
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
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>
#ifdef _OPENMP
#  include <omp.h>
#endif

namespace ArcFlare {

struct HnswBuildParams {
    int      M               = 32;    // upper-layer degree; level 0 keeps up to 2*M links (>= 2)
    int      ef_construction = 200;   // beam width of the construction-time search (raised to >= M)
    uint64_t seed            = 42;    // level draw seed; the draw is a pure function of (seed, node id)
    int      n_threads       = 0;     // 0 = omp_get_max_threads()
    float    alpha           = 1.0f;  // RNG diversity relaxation (>= 1.0; 1.0 = standard HNSW heuristic)
    bool     keep_pruned     = false; // backfill up to M from discarded candidates in ascending order
};

namespace detail {

class HnswBuilder {
public:
    // data: row-major [N x D] floats (unit-normalized when `angular`). alive[i] == 0 nodes are skipped:
    // they get an empty adjacency and never appear in anyone's list.
    HnswBuilder(const float* data, size_t N, int D, bool angular, const std::vector<char>& alive,
                const HnswBuildParams& p)
        : data_(data), N_(N), D_(D), angular_(angular), alive_(alive),
          M_(std::max(2, p.M)), M0_(2 * std::max(2, p.M)),
          efc_(std::max(p.ef_construction, std::max(2, p.M))), seed_(p.seed),
          n_threads_(p.n_threads), alpha_sq_(p.alpha * p.alpha),
          keep_pruned_(p.keep_pruned),
          stride0_((static_cast<size_t>(M0_) + 2 + 15) & ~size_t{15}),
          strideU_(static_cast<size_t>(M_) + 1),
          writer_locks_(kWriterLocks) {
        if (alive.size() != N) throw std::invalid_argument("HnswBuilder: alive mask size != N");
        if (D <= 0) throw std::invalid_argument("HnswBuilder: dimension must be positive");
        if (!(p.alpha >= 1.0f)) throw std::invalid_argument("HnswBuilder: alpha must be >= 1.0");
    }

    void build() {
        levels_.assign(N_, 0);
        // Each node's level-0 row: [seq, deg, nbr_0..nbr_{M0-1}, pad...], 64B-aligned & 64B-strided.
        l0_.assign(N_ * stride0_, 0u);
        up_.assign(N_, {});
        std::vector<uint32_t> order;
        order.reserve(N_);
        for (size_t i = 0; i < N_; ++i) {
            if (!alive_[i]) continue;
            order.push_back(static_cast<uint32_t>(i));
            const int lev = HnswUpper::drawLevel(seed_, static_cast<uint32_t>(i), static_cast<uint32_t>(M_));
            levels_[i] = static_cast<uint8_t>(lev);
            if (levels_[i] > 0) up_[i].assign(static_cast<size_t>(levels_[i]) * strideU_, 0u);
        }
        if (order.empty()) return;
        prepareCompactVectors();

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
            Scratch sc(N_, static_cast<size_t>(M0_), static_cast<size_t>(efc_));
            #pragma omp for schedule(dynamic, 16)
            for (long long k = 1; k < static_cast<long long>(order.size()); ++k)
                insert(order[static_cast<size_t>(k)], sc);
        }
#else
        Scratch sc(N_, static_cast<size_t>(M0_), static_cast<size_t>(efc_));
        for (size_t k = 1; k < order.size(); ++k) insert(order[k], sc);
#endif
    }

    std::vector<std::vector<uint32_t>> level0() const {
        std::vector<std::vector<uint32_t>> adj(N_);
        for (size_t i = 0; i < N_; ++i) {
            if (!alive_[i]) continue;
            const uint32_t* l = &l0_[i * stride0_ + 1];
            adj[i].assign(l + 1, l + 1 + l[0]);
        }
        return adj;
    }

    HnswUpper upper() const {
        HnswUpper u;
        if (maxlevel_ < 1) return u;
        u.off.assign(N_, HnswUpper::kNone);
        uint32_t n_up = 0;
        for (size_t i = 0; i < N_; ++i) {
            const int L = levels_[i];
            if (!alive_[i] || L < 1) continue;
            u.off[i] = static_cast<uint32_t>(u.pool.size());
            u.pool.push_back(static_cast<uint32_t>(L));
            for (int l = 1; l <= L; ++l) {
                const uint32_t* links_l = &up_[i][static_cast<size_t>(l - 1) * strideU_];
                u.pool.push_back(links_l[0]);
                u.pool.insert(u.pool.end(), links_l + 1, links_l + 1 + links_l[0]);
            }
            ++n_up;
        }
        u.entry = enter_;
        u.maxlevel = maxlevel_;
        u.n_nodes = n_up;
        const HnswUpper::NativeParams np{static_cast<uint32_t>(M_), static_cast<uint32_t>(efc_), seed_};
        if (np.valid()) {
            u.native = true;
            u.np = np;
        }
        return u;
    }

    int maxLevel() const { return maxlevel_; }
    uint32_t entry() const { return enter_; }

private:
    using Cand = std::pair<float, uint32_t>;
    using Heap = std::vector<Cand>;   // max-heap (std::less) unless noted

    static constexpr size_t kWriterLocks = 4096;
    static constexpr size_t kPfAhead = 8;

    struct alignas(64) PaddedMutex {
        std::mutex mu;
    };

    struct QueryRef {
        const float*   f32;
        const uint8_t* u8;
        int32_t        nsq;
        int32_t        sum128;
    };

    // Per-thread scratch: reused heaps (no allocation in steady state), a visited bitset that is reset
    // through the list of touched ids, and small id buffers.
    struct Scratch {
        Heap top, cand, asc, kept, disc, over;
        std::vector<uint64_t> vis;
        std::vector<uint32_t> vis_list, nbrs, unvis, kept_ids, sel;
        Scratch(size_t n, size_t m0, size_t efc) : vis((n + 63) / 64, 0), nbrs(m0 + 1) {
            top.reserve(efc + 2);
            cand.reserve(efc * 4);
            asc.reserve(efc + 2);
            kept.reserve(m0 + 2);
            disc.reserve(efc + 2);
            over.reserve(m0 + 2);
            vis_list.reserve(efc * 64);
            unvis.reserve(m0 + 1);
            kept_ids.reserve(m0 + 2);
            sel.reserve(m0 + 1);
        }
        bool visited(uint32_t i) const { return (vis[i >> 6] >> (i & 63)) & 1u; }
        void mark(uint32_t i) { vis[i >> 6] |= 1ull << (i & 63); vis_list.push_back(i); }
        void clearVisited() {
            for (uint32_t i : vis_list) vis[i >> 6] = 0;   // list covers all set words
            vis_list.clear();
        }
    };

    static void pushMax(Heap& h, Cand c) { h.push_back(c); std::push_heap(h.begin(), h.end()); }
    static Cand popMax(Heap& h) { std::pop_heap(h.begin(), h.end()); const Cand c = h.back(); h.pop_back(); return c; }
    static void pushMin(Heap& h, Cand c) { h.push_back(c); std::push_heap(h.begin(), h.end(), std::greater<Cand>()); }
    static Cand popMin(Heap& h) { std::pop_heap(h.begin(), h.end(), std::greater<Cand>()); const Cand c = h.back(); h.pop_back(); return c; }

    static void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }

    void prepareCompactVectors() {
        use_u8_s8_ = false;
        if (!angular_ && D_ <= 8192) {
            bool all_u8 = true;
            for (size_t i = 0; i < N_ && all_u8; ++i) {
                if (!alive_[i]) continue;
                const float* v = vec(static_cast<uint32_t>(i));
                for (int d = 0; d < D_; ++d) {
                    const float x = v[d];
                    if (!(x >= 0.f && x <= 255.f && std::floor(x) == x)) {
                        all_u8 = false;
                        break;
                    }
                }
            }
            use_u8_s8_ = all_u8;
        }
        if (use_u8_s8_) {
            d_pad_ = (D_ + 63) & ~63;
            x_s8_.assign(N_ * static_cast<size_t>(d_pad_), int8_t{0});
            x_u8_.assign(N_ * static_cast<size_t>(d_pad_), uint8_t{0});
            x_nsq_.assign(N_, 0);
            x_sum128_.assign(N_, 0);
            for (size_t i = 0; i < N_; ++i) {
                if (!alive_[i]) continue;
                const float* src = vec(static_cast<uint32_t>(i));
                int8_t* s8   = x_s8_.data() + i * static_cast<size_t>(d_pad_);
                uint8_t* u8  = x_u8_.data() + i * static_cast<size_t>(d_pad_);
                int32_t nsq = 0, sum = 0;
                for (int d = 0; d < D_; ++d) {
                    const int iv = static_cast<int>(src[d]);
                    u8[d] = static_cast<uint8_t>(iv);
                    s8[d] = static_cast<int8_t>(iv - 128);
                    nsq += iv * iv;
                    sum += iv;
                }
                x_nsq_[i] = nsq;
                x_sum128_[i] = 128 * sum;
            }
            pf_lines_ = std::min(4, (d_pad_ + 63) / 64);
        } else {
            x_fp16_.assign(N_ * static_cast<size_t>(D_), 0);
            for (size_t i = 0; i < N_; ++i) {
                if (!alive_[i]) continue;
                const float* src = vec(static_cast<uint32_t>(i));
                uint16_t* dst = x_fp16_.data() + i * static_cast<size_t>(D_);
                for (int d = 0; d < D_; ++d) dst[d] = float_to_fp16(src[d]);
            }
            pf_lines_ = std::min(4, (D_ * 2 + 63) / 64);
        }
    }

    const float* vec(uint32_t i) const { return data_ + static_cast<size_t>(i) * D_; }

    QueryRef makeQuery(uint32_t id) const {
        return {
            vec(id),
            use_u8_s8_ ? (x_u8_.data() + static_cast<size_t>(id) * d_pad_) : nullptr,
            use_u8_s8_ ? x_nsq_[id] : 0,
            use_u8_s8_ ? x_sum128_[id] : 0
        };
    }

    void prefetchVec(uint32_t i) const {
        const char* p = use_u8_s8_
            ? reinterpret_cast<const char*>(x_s8_.data() + static_cast<size_t>(i) * d_pad_)
            : reinterpret_cast<const char*>(x_fp16_.data() + static_cast<size_t>(i) * D_);
        for (int l = 0; l < pf_lines_; ++l) __builtin_prefetch(p + 64 * l, 0, 1);
    }

    float dist1(const QueryRef& q, uint32_t nb) const {
        if (use_u8_s8_) {
            return l2_sq_u8_s8<false>(
                q.u8, q.nsq, q.sum128,
                x_s8_.data() + static_cast<size_t>(nb) * d_pad_, x_nsq_[nb], d_pad_);
        }
        const uint16_t* xb = x_fp16_.data() + static_cast<size_t>(nb) * D_;
        return angular_ ? (1.0f - ip_f32_fp16(q.f32, xb, D_))
                        : l2_sq_f32_fp16(q.f32, xb, D_);
    }

    void dist4(const QueryRef& q, const uint32_t* nbs, float* out) const {
        if (use_u8_s8_) {
            const int8_t* p0 = x_s8_.data() + static_cast<size_t>(nbs[0]) * d_pad_;
            const int8_t* p1 = x_s8_.data() + static_cast<size_t>(nbs[1]) * d_pad_;
            const int8_t* p2 = x_s8_.data() + static_cast<size_t>(nbs[2]) * d_pad_;
            const int8_t* p3 = x_s8_.data() + static_cast<size_t>(nbs[3]) * d_pad_;
            const int32_t xnsq[4] = {x_nsq_[nbs[0]], x_nsq_[nbs[1]], x_nsq_[nbs[2]], x_nsq_[nbs[3]]};
            l2_sq_u8_s8_4x<false>(q.u8, q.nsq, q.sum128, p0, p1, p2, p3, xnsq, d_pad_, out);
            return;
        }
        const uint16_t* x0 = x_fp16_.data() + static_cast<size_t>(nbs[0]) * D_;
        const uint16_t* x1 = x_fp16_.data() + static_cast<size_t>(nbs[1]) * D_;
        const uint16_t* x2 = x_fp16_.data() + static_cast<size_t>(nbs[2]) * D_;
        const uint16_t* x3 = x_fp16_.data() + static_cast<size_t>(nbs[3]) * D_;
        if (angular_) {
            ip_f32_fp16_4x(q.f32, x0, x1, x2, x3, D_, out);
            out[0] = 1.0f - out[0];
            out[1] = 1.0f - out[1];
            out[2] = 1.0f - out[2];
            out[3] = 1.0f - out[3];
        } else {
            l2_sq_f32_fp16_4x(q.f32, x0, x1, x2, x3, D_, out);
        }
    }

    uint32_t* links(uint32_t id, int layer) {
        return layer == 0 ? &l0_[static_cast<size_t>(id) * stride0_ + 1]
                          : &up_[id][static_cast<size_t>(layer - 1) * strideU_];
    }

    // Lock-free reader (against non-writing nodes) using the node's seqlock counter in l0_[id*stride0_].
    size_t readLinks(uint32_t id, int layer, uint32_t* out) {
        std::atomic_ref<uint32_t> seq_ref(l0_[static_cast<size_t>(id) * stride0_]);
        const size_t cap = (layer == 0) ? static_cast<size_t>(M0_) : static_cast<size_t>(M_);
        for (;;) {
            const uint32_t s1 = seq_ref.load(std::memory_order_acquire);
            if (s1 & 1u) { cpu_relax(); continue; }
            uint32_t* l = links(id, layer);
            const uint32_t n = std::atomic_ref<uint32_t>(l[0]).load(std::memory_order_relaxed);
            const size_t cnt = std::min<size_t>(n, cap);
            for (size_t j = 0; j < cnt; ++j)
                out[j] = std::atomic_ref<uint32_t>(l[1 + j]).load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (seq_ref.load(std::memory_order_relaxed) == s1) return cnt;
        }
    }

    // Must be called while holding writer_locks_[id & (kWriterLocks - 1)].mu.
    void writeLinksSeq(uint32_t id, int layer, const uint32_t* src, size_t cnt) {
        std::atomic_ref<uint32_t> seq_ref(l0_[static_cast<size_t>(id) * stride0_]);
        const uint32_t s = seq_ref.load(std::memory_order_relaxed);
        seq_ref.store(s + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        uint32_t* l = links(id, layer);
        std::atomic_ref<uint32_t>(l[0]).store(static_cast<uint32_t>(cnt), std::memory_order_relaxed);
        for (size_t j = 0; j < cnt; ++j)
            std::atomic_ref<uint32_t>(l[1 + j]).store(src[j], std::memory_order_relaxed);
        seq_ref.store(s + 2u, std::memory_order_release);
    }

    // hnswlib getNeighborsByHeuristic2 with optional alpha relaxation and keep_pruned backfill.
    // Lists shorter than M are left untouched (unless keep_pruned_ is false and < M anyway).
    void selectNeighbors(Heap& top, size_t M, Scratch& sc) const {
        if (top.size() < M) return;
        Heap& asc = sc.asc;
        asc.resize(top.size());
        for (size_t i = asc.size(); i-- > 0;) asc[i] = popMax(top);
        Heap& kept = sc.kept;
        std::vector<uint32_t>& kept_ids = sc.kept_ids;
        Heap& disc = sc.disc;
        kept.clear();
        kept_ids.clear();
        if (keep_pruned_) disc.clear();

        for (const Cand& c : asc) {
            const float thresh = (alpha_sq_ > 1.0f) ? (c.first / alpha_sq_) : c.first;
            const QueryRef qc = makeQuery(c.second);
            bool good = true;
            const size_t ksz = kept_ids.size();
            size_t j = 0;
            for (; j + 4 <= ksz; j += 4) {
                float d4[4];
                dist4(qc, &kept_ids[j], d4);
                if (d4[0] < thresh || d4[1] < thresh || d4[2] < thresh || d4[3] < thresh) {
                    good = false;
                    break;
                }
            }
            for (; good && j < ksz; ++j) {
                if (dist1(qc, kept_ids[j]) < thresh) {
                    good = false;
                    break;
                }
            }
            if (good) {
                kept.push_back(c);
                kept_ids.push_back(c.second);
                if (kept.size() >= M) break;
            } else if (keep_pruned_) {
                disc.push_back(c);
            }
        }
        if (keep_pruned_ && kept.size() < M && !disc.empty()) {
            const size_t need = std::min(M - kept.size(), disc.size());
            for (size_t i = 0; i < need; ++i) kept.push_back(disc[i]);
        }
        for (const Cand& r : kept) pushMax(top, r);
    }

    // Beam search on one layer; result (max-heap) is left in sc.top.
    void searchLayer(uint32_t ep, const QueryRef& q, int layer, Scratch& sc) {
        sc.clearVisited();
        Heap& top = sc.top;
        Heap& cand = sc.cand;
        top.clear();
        cand.clear();
        const float d0 = dist1(q, ep);
        pushMax(top, {d0, ep});
        pushMin(cand, {d0, ep});
        float lower = d0;
        sc.mark(ep);
        while (!cand.empty()) {
            const Cand c = cand.front();
            if (c.first > lower && top.size() >= static_cast<size_t>(efc_)) break;
            popMin(cand);
            const size_t n = readLinks(c.second, layer, sc.nbrs.data());
            std::vector<uint32_t>& unvis = sc.unvis;
            unvis.clear();
            for (size_t j = 0; j < n; ++j) {
                const uint32_t nb = sc.nbrs[j];
                if (!sc.visited(nb)) {
                    sc.mark(nb);
                    unvis.push_back(nb);
                }
            }
            const size_t ucnt = unvis.size();
            const size_t pf0 = std::min(kPfAhead, ucnt);
            for (size_t j = 0; j < pf0; ++j) prefetchVec(unvis[j]);

            auto consider = [&](uint32_t nb, float d) {
                if (top.size() < static_cast<size_t>(efc_) || lower > d) {
                    pushMin(cand, {d, nb});
                    pushMax(top, {d, nb});
                    if (top.size() > static_cast<size_t>(efc_)) popMax(top);
                    lower = top.front().first;
                }
            };
            size_t j = 0;
            for (; j + 4 <= ucnt; j += 4) {
                const size_t pf_hi = std::min(ucnt, j + kPfAhead + 4);
                for (size_t p = j + kPfAhead; p < pf_hi; ++p) prefetchVec(unvis[p]);
                float d4[4];
                dist4(q, &unvis[j], d4);
                consider(unvis[j],     d4[0]);
                consider(unvis[j + 1], d4[1]);
                consider(unvis[j + 2], d4[2]);
                consider(unvis[j + 3], d4[3]);
            }
            for (; j < ucnt; ++j) {
                consider(unvis[j], dist1(q, unvis[j]));
            }
        }
    }

    // Link `id` to its selected neighbors at `layer` and re-prune neighbor lists that overflow.
    // Consumes sc.top. Returns the nearest selected neighbor (entry point for the next layer down).
    uint32_t connect(uint32_t id, int layer, Scratch& sc) {
        selectNeighbors(sc.top, static_cast<size_t>(M_), sc);
        std::vector<uint32_t>& sel = sc.sel;
        sel.clear();
        while (!sc.top.empty()) sel.push_back(popMax(sc.top).second);
        std::reverse(sel.begin(), sel.end());   // nearest first, matching overflow-pruned lists
        const uint32_t nearest = sel[0];
        {
            std::lock_guard<std::mutex> g(writer_locks_[id & (kWriterLocks - 1)].mu);
            writeLinksSeq(id, layer, sel.data(), sel.size());
        }
        const size_t Mcur = layer == 0 ? static_cast<size_t>(M0_) : static_cast<size_t>(M_);
        for (const uint32_t nb : sel) {
            std::lock_guard<std::mutex> g(writer_locks_[nb & (kWriterLocks - 1)].mu);
            uint32_t* l = links(nb, layer);
            const size_t sz = std::min<size_t>(std::atomic_ref<uint32_t>(l[0]).load(std::memory_order_relaxed), Mcur);
            if (sz < Mcur) {
                std::atomic_ref<uint32_t> seq_ref(l0_[static_cast<size_t>(nb) * stride0_]);
                const uint32_t s = seq_ref.load(std::memory_order_relaxed);
                seq_ref.store(s + 1u, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_release);
                std::atomic_ref<uint32_t>(l[sz + 1]).store(id, std::memory_order_relaxed);
                std::atomic_ref<uint32_t>(l[0]).store(static_cast<uint32_t>(sz + 1), std::memory_order_relaxed);
                seq_ref.store(s + 2u, std::memory_order_release);
                continue;
            }
            const QueryRef qnb = makeQuery(nb);
            Heap& cand = sc.over;
            cand.clear();
            pushMax(cand, {dist1(qnb, id), id});
            uint32_t local_nbrs[512];
            std::vector<uint32_t> heap_nbrs;
            uint32_t* nbrs_buf = local_nbrs;
            if (sz > 512) {
                heap_nbrs.resize(sz);
                nbrs_buf = heap_nbrs.data();
            }
            for (size_t j = 0; j < sz; ++j) {
                nbrs_buf[j] = std::atomic_ref<uint32_t>(l[1 + j]).load(std::memory_order_relaxed);
            }
            size_t j = 0;
            for (; j + 4 <= sz; j += 4) {
                float d4[4];
                dist4(qnb, nbrs_buf + j, d4);
                pushMax(cand, {d4[0], nbrs_buf[j]});
                pushMax(cand, {d4[1], nbrs_buf[j + 1]});
                pushMax(cand, {d4[2], nbrs_buf[j + 2]});
                pushMax(cand, {d4[3], nbrs_buf[j + 3]});
            }
            for (; j < sz; ++j) pushMax(cand, {dist1(qnb, nbrs_buf[j]), nbrs_buf[j]});
            selectNeighbors(cand, Mcur, sc);
            size_t pos = cand.size();
            uint32_t tmp_ids[512];
            const bool use_tmp = (pos <= 512);
            if (use_tmp) {
                for (size_t k = pos; k-- > 0;) tmp_ids[k] = popMax(cand).second;
                writeLinksSeq(nb, layer, tmp_ids, pos);
            } else {
                sc.nbrs.resize(pos);
                for (size_t k = pos; k-- > 0;) sc.nbrs[k] = popMax(cand).second;
                writeLinksSeq(nb, layer, sc.nbrs.data(), pos);
                sc.nbrs.resize(static_cast<size_t>(M0_) + 1);
            }
        }
        return nearest;
    }

    void insert(uint32_t id, Scratch& sc) {
        const int level = levels_[id];
        std::unique_lock<std::mutex> global(global_mu_);
        const int maxl = maxlevel_;
        uint32_t cur = enter_;
        if (level <= maxl) global.unlock();   // a taller node keeps the lock until it publishes itself

        const QueryRef q = makeQuery(id);
        float curd = dist1(q, cur);
        for (int lev = maxl; lev > level; --lev) {
            for (bool changed = true; changed;) {
                changed = false;
                const size_t n = readLinks(cur, lev, sc.nbrs.data());
                size_t j = 0;
                for (; j + 4 <= n; j += 4) {
                    float d4[4];
                    dist4(q, &sc.nbrs[j], d4);
                    for (int b = 0; b < 4; ++b) {
                        if (d4[b] < curd) {
                            curd = d4[b];
                            cur = sc.nbrs[j + static_cast<size_t>(b)];
                            changed = true;
                        }
                    }
                }
                for (; j < n; ++j) {
                    const float d = dist1(q, sc.nbrs[j]);
                    if (d < curd) { curd = d; cur = sc.nbrs[j]; changed = true; }
                }
            }
        }
        for (int lev = std::min(level, maxl); lev >= 0; --lev) {
            searchLayer(cur, q, lev, sc);
            cur = connect(id, lev, sc);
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
    float alpha_sq_;
    bool keep_pruned_;
    size_t stride0_, strideU_;
    int pf_lines_ = 1;
    bool use_u8_s8_ = false;
    int d_pad_ = 0;
    std::vector<uint8_t> levels_;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> l0_;
    std::vector<std::vector<uint32_t>> up_;
    std::vector<PaddedMutex> writer_locks_;
    std::vector<uint16_t, AlignedAlloc<uint16_t, 64>> x_fp16_;
    std::vector<int8_t, AlignedAlloc<int8_t, 64>>    x_s8_;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>  x_u8_;
    std::vector<int32_t> x_nsq_, x_sum128_;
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
    std::fprintf(stderr, "[hnsw-build] nodes=%zu live=%zu M=%d ef_construction=%d alpha=%.2f keep_pruned=%d threads=%d\n",
                 N, n_alive, params.M, params.ef_construction, params.alpha,
                 params.keep_pruned ? 1 : 0, params.n_threads);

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
