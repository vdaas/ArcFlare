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
#include "arcflare/Compiler.hpp"
#include "arcflare/HnswUpper.hpp"
#include "arcflare/Index.hpp"
#include "arcflare/MetricType.hpp"
#include "arcflare/QueryNorm.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/VectorRecord.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ArcFlare {

struct HnswBuildParams {
    int M = 32;                   // upper-layer degree; level 0 keeps up to 2*M links (>= 2)
    int ef_construction = 200;    // beam width of the construction-time search (raised to >= M)
    uint64_t seed = 42;           // level draw seed; the draw is a pure function of (seed, node id)
    int n_threads = 0;            // 0 = omp_get_max_threads()
    float alpha = 1.0f;           // RNG diversity relaxation (>= 1.0; 1.0 = standard HNSW heuristic)
    bool keep_pruned = false;     // backfill up to M from discarded candidates in ascending order
    int M0 = 0;                   // level-0 max degree (0 = default 2*M)
    int M_upper = 0;              // upper-layer (l >= 1) max degree & drawLevel base (0 = default M)
    bool quantized_build = false; // temporary PerDim-SQ8 vpdpbusd store during build (freed afterwards)
    bool shuffle_order = false;   // deterministic Fisher-Yates insertion order using HnswUpper::mix64
    int refine_passes = 0;        // extra Vamana-style global refinement passes over level-0 (0 = disabled)
    float refine_alpha = 1.15f;   // RNG alpha relaxation during refinement passes (>= 1.0)
    int refine_efc = 0;           // beam width during refinement passes (0 = reuse ef_construction)
};

namespace detail {

class HnswBuilder {
public:
    // data: row-major [N x D] floats (unit-normalized when `angular`). alive[i] == 0 nodes are skipped:
    // they get an empty adjacency and never appear in anyone's list.
    HnswBuilder(const float* data, size_t N, int D, bool angular, const std::vector<char>& alive,
                const HnswBuildParams& p, std::vector<float, AlignedAlloc<float, 64>>* release_data = nullptr)
        : data_(data), raw_fp16_(nullptr), N_(N), D_(D), angular_(angular), alive_(alive), M_(std::max(2, p.M)),
          M_up_(p.M_upper > 0 ? std::max(2, p.M_upper) : std::max(2, p.M)),
          M0_(p.M0 > 0 ? std::max(2, p.M0) : 2 * std::max(2, p.M)), efc_(std::max(p.ef_construction, std::max(2, p.M))),
          seed_(p.seed), n_threads_(p.n_threads), alpha_sq_(p.alpha * p.alpha), keep_pruned_(p.keep_pruned),
          quantized_build_(p.quantized_build), shuffle_order_(p.shuffle_order), refine_passes_(p.refine_passes),
          refine_alpha_(p.refine_alpha), refine_efc_(p.refine_efc), release_data_(release_data),
          stride0_((static_cast<size_t>(M0_) + 2 + 15) & ~size_t{15}),
          stride0_dist_((static_cast<size_t>(M0_) + 15) & ~size_t{15}), strideU_(static_cast<size_t>(M_up_) + 1),
          prefer_dist4_(D >= 512) {
        if (alive.size() != N) throw std::invalid_argument("HnswBuilder: alive mask size != N");
        if (D <= 0) throw std::invalid_argument("HnswBuilder: dimension must be positive");
        if (!(p.alpha >= 1.0f)) throw std::invalid_argument("HnswBuilder: alpha must be >= 1.0");
        if (p.refine_passes < 0) throw std::invalid_argument("HnswBuilder: refine_passes must be >= 0");
        if (!(p.refine_alpha >= 1.0f)) throw std::invalid_argument("HnswBuilder: refine_alpha must be >= 1.0");
    }

    // Zero-copy FP16 constructor used by buildHnswGraph(): avoids materializing an N x D float32 copy.
    HnswBuilder(const uint16_t* raw_fp16, size_t N, int D, bool angular, const std::vector<char>& alive,
                const HnswBuildParams& p)
        : data_(nullptr), raw_fp16_(raw_fp16), N_(N), D_(D), angular_(angular), alive_(alive), M_(std::max(2, p.M)),
          M_up_(p.M_upper > 0 ? std::max(2, p.M_upper) : std::max(2, p.M)),
          M0_(p.M0 > 0 ? std::max(2, p.M0) : 2 * std::max(2, p.M)), efc_(std::max(p.ef_construction, std::max(2, p.M))),
          seed_(p.seed), n_threads_(p.n_threads), alpha_sq_(p.alpha * p.alpha), keep_pruned_(p.keep_pruned),
          quantized_build_(p.quantized_build), shuffle_order_(p.shuffle_order), refine_passes_(p.refine_passes),
          refine_alpha_(p.refine_alpha), refine_efc_(p.refine_efc), release_data_(nullptr),
          stride0_((static_cast<size_t>(M0_) + 2 + 15) & ~size_t{15}),
          stride0_dist_((static_cast<size_t>(M0_) + 15) & ~size_t{15}), strideU_(static_cast<size_t>(M_up_) + 1),
          prefer_dist4_(D >= 512) {
        if (alive.size() != N) throw std::invalid_argument("HnswBuilder: alive mask size != N");
        if (D <= 0) throw std::invalid_argument("HnswBuilder: dimension must be positive");
        if (!(p.alpha >= 1.0f)) throw std::invalid_argument("HnswBuilder: alpha must be >= 1.0");
        if (p.refine_passes < 0) throw std::invalid_argument("HnswBuilder: refine_passes must be >= 0");
        if (!(p.refine_alpha >= 1.0f)) throw std::invalid_argument("HnswBuilder: refine_alpha must be >= 1.0");
        if (N > 0 && !raw_fp16_) throw std::invalid_argument("HnswBuilder: raw_fp16 must not be null");
    }

    // Zero-copy shifted-int8 constructor used by buildHnswGraph() for uint8-native L2 indexes:
    // borrows raw_s8 [N x d_pad] and raw_nsq [N] directly without duplicating x_s8_.
    HnswBuilder(const int8_t* raw_s8, const int32_t* raw_nsq, int d_pad, size_t N, int D,
                const std::vector<char>& alive, const HnswBuildParams& p)
        : data_(nullptr), raw_fp16_(nullptr), ext_s8_(raw_s8), ext_nsq_(raw_nsq), N_(N), D_(D), angular_(false),
          alive_(alive), M_(std::max(2, p.M)), M_up_(p.M_upper > 0 ? std::max(2, p.M_upper) : std::max(2, p.M)),
          M0_(p.M0 > 0 ? std::max(2, p.M0) : 2 * std::max(2, p.M)), efc_(std::max(p.ef_construction, std::max(2, p.M))),
          seed_(p.seed), n_threads_(p.n_threads), alpha_sq_(p.alpha * p.alpha), keep_pruned_(p.keep_pruned),
          quantized_build_(p.quantized_build), shuffle_order_(p.shuffle_order), refine_passes_(p.refine_passes),
          refine_alpha_(p.refine_alpha), refine_efc_(p.refine_efc), release_data_(nullptr),
          stride0_((static_cast<size_t>(M0_) + 2 + 15) & ~size_t{15}),
          stride0_dist_((static_cast<size_t>(M0_) + 15) & ~size_t{15}), strideU_(static_cast<size_t>(M_up_) + 1),
          prefer_dist4_(D >= 512), d_pad_(d_pad) {
        if (alive.size() != N) throw std::invalid_argument("HnswBuilder: alive mask size != N");
        if (D <= 0) throw std::invalid_argument("HnswBuilder: dimension must be positive");
        if (d_pad < D || (d_pad & 63) != 0) throw std::invalid_argument("HnswBuilder: invalid d_pad");
        if (!(p.alpha >= 1.0f)) throw std::invalid_argument("HnswBuilder: alpha must be >= 1.0");
        if (p.refine_passes < 0) throw std::invalid_argument("HnswBuilder: refine_passes must be >= 0");
        if (!(p.refine_alpha >= 1.0f)) throw std::invalid_argument("HnswBuilder: refine_alpha must be >= 1.0");
        if (N > 0 && (!ext_s8_ || !ext_nsq_)) throw std::invalid_argument("HnswBuilder: raw_s8/nsq must not be null");
    }

    void build() {
        levels_.assign(N_, 0);
        // Each node's level-0 row: [seq, deg, nbr_0..nbr_{M0-1}, pad...], 64B-aligned & 64B-strided.
        l0_.assign(N_ * stride0_, 0u);
        l0_dist_.assign(N_ * stride0_dist_, 0.0f);
        pruned_len_.assign(N_, uint16_t{0});
        up_.assign(N_, {});
        std::vector<uint32_t> order;
        order.reserve(N_);
        for (size_t i = 0; i < N_; ++i) {
            if (!alive_[i]) continue;
            order.push_back(static_cast<uint32_t>(i));
            const int lev = HnswUpper::drawLevel(seed_, static_cast<uint32_t>(i), static_cast<uint32_t>(M_up_));
            levels_[i] = static_cast<uint8_t>(lev);
            if (levels_[i] > 0) up_[i].assign(static_cast<size_t>(levels_[i]) * strideU_, 0u);
        }
        if (order.empty()) return;
        if (shuffle_order_ && order.size() > 1) {
            for (size_t i = order.size() - 1; i > 0; --i) {
                const size_t j = static_cast<size_t>(HnswUpper::mix64(seed_ ^ (static_cast<uint64_t>(i) + 1ull)) %
                                                     static_cast<uint64_t>(i + 1));
                std::swap(order[i], order[j]);
            }
        }
        prepareCompactVectors();

        enter_.store(order[0], std::memory_order_relaxed);
        maxlevel_.store(levels_[order[0]], std::memory_order_relaxed);

        int nt = n_threads_;
#ifdef _OPENMP
        if (nt <= 0) nt = omp_get_max_threads();
#else
        nt = 1;
#endif
        if (nt < 1) nt = 1;
        single_thread_ = (nt == 1);
        if (!single_thread_) {
            writer_locks_ = std::vector<PaddedMutex>(kWriterLocks);
        } else {
            writer_locks_.clear();
        }
        if (order.size() < 2) {
            freePdsq8();
            return;
        }

        const size_t pd_dim = use_pdsq8_ ? static_cast<size_t>(d_pad_) : 0;
        if (single_thread_) {
            Scratch sc(N_, static_cast<size_t>(M0_), static_cast<size_t>(efc_), static_cast<size_t>(D_), pd_dim);
            for (size_t k = 1; k < order.size(); ++k) insert(order[k], sc);
        } else {
            // Seed a connected initial core serially before parallel inserts so workers
            // always descend into a populated layer-0 graph.
            const size_t warmup = std::min<size_t>(order.size(), std::max<size_t>(static_cast<size_t>(M0_), 64u));
            if (warmup > 1) {
                single_thread_ = true;
                Scratch sc(N_, static_cast<size_t>(M0_), static_cast<size_t>(efc_), static_cast<size_t>(D_), pd_dim);
                for (size_t k = 1; k < warmup; ++k) insert(order[k], sc);
                single_thread_ = false;
            }
            if (warmup < order.size()) {
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
                {
                    Scratch sc(N_, static_cast<size_t>(M0_), static_cast<size_t>(efc_), static_cast<size_t>(D_),
                               pd_dim);
#pragma omp for schedule(dynamic, 16)
                    for (long long k = static_cast<long long>(warmup); k < static_cast<long long>(order.size()); ++k)
                        insert(order[static_cast<size_t>(k)], sc);
                }
#else
                Scratch sc(N_, static_cast<size_t>(M0_), static_cast<size_t>(efc_), static_cast<size_t>(D_), pd_dim);
                for (size_t k = warmup; k < order.size(); ++k) insert(order[k], sc);
#endif
            }
        }

        // Optional Vamana-style global refinement passes over level-0.
        if (refine_passes_ > 0 && order.size() >= 2) {
            const float orig_alpha_sq = alpha_sq_;
            const int orig_efc = efc_;
            alpha_sq_ = refine_alpha_ * refine_alpha_;
            efc_ = (refine_efc_ > 0) ? std::max(refine_efc_, M0_) : orig_efc;
            for (int pass = 0; pass < refine_passes_; ++pass) {
                std::fill(pruned_len_.begin(), pruned_len_.end(), uint16_t{0});
                if (single_thread_) {
                    Scratch sc(N_, static_cast<size_t>(M0_), static_cast<size_t>(efc_), static_cast<size_t>(D_),
                               pd_dim);
                    for (size_t k = 0; k < order.size(); ++k) refineNode(order[k], sc);
                } else {
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
                    {
                        Scratch sc(N_, static_cast<size_t>(M0_), static_cast<size_t>(efc_), static_cast<size_t>(D_),
                                   pd_dim);
#pragma omp for schedule(dynamic, 16)
                        for (long long k = 0; k < static_cast<long long>(order.size()); ++k)
                            refineNode(order[static_cast<size_t>(k)], sc);
                    }
#else
                    Scratch sc(N_, static_cast<size_t>(M0_), static_cast<size_t>(efc_), static_cast<size_t>(D_),
                               pd_dim);
                    for (size_t k = 0; k < order.size(); ++k) refineNode(order[k], sc);
#endif
                }
            }
            alpha_sq_ = orig_alpha_sq;
            efc_ = orig_efc;
        }

        // Sort level-0 neighbor lists by ascending edge distance (tie-break by id) so
        // beam expansion visits closest/most-promising neighbors first.
        const bool exact_resort = (M0_ > 512) || use_pdsq8_;
#ifdef _OPENMP
#pragma omp parallel num_threads(nt) if (N_ >= 4096)
#endif
        {
            std::vector<float> q_f32(exact_resort ? static_cast<size_t>(D_) : 0);
            std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> q_u8(
                (exact_resort && use_u8_s8_) ? ((static_cast<size_t>(D_) + 63) & ~63) : 0);
            std::vector<int8_t, AlignedAlloc<int8_t, 64>> q_pd;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (size_t i = 0; i < N_; ++i) {
                if (!alive_[i]) continue;
                uint32_t* l = &l0_[i * stride0_ + 1];
                const size_t deg = std::min<size_t>(l[0], static_cast<size_t>(M0_));
                if (deg <= 1) continue;
                float* ld = &l0_dist_[i * stride0_dist_];
                std::pair<float, uint32_t> tmp_buf[512];
                std::vector<std::pair<float, uint32_t>> tmp_heap;
                auto* pairs = (deg <= 512) ? tmp_buf : (tmp_heap.resize(deg), tmp_heap.data());
                if (exact_resort) {
                    const QueryRef qi = makeQuery(static_cast<uint32_t>(i), q_f32, q_u8, q_pd, /*need_pd=*/false);
                    for (size_t j = 0; j < deg; ++j) pairs[j] = {exactDist1(qi, l[1 + j]), l[1 + j]};
                } else {
                    for (size_t j = 0; j < deg; ++j) pairs[j] = {ld[j], l[1 + j]};
                }
                std::sort(pairs, pairs + deg, [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
                });
                for (size_t j = 0; j < deg; ++j) {
                    ld[j] = pairs[j].first;
                    l[1 + j] = pairs[j].second;
                }
            }
        }
        freePdsq8();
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
        if (maxlevel_.load(std::memory_order_relaxed) < 1) return u;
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
        u.entry = enter_.load(std::memory_order_relaxed);
        u.maxlevel = maxlevel_.load(std::memory_order_relaxed);
        u.n_nodes = n_up;
        const HnswUpper::NativeParams np{static_cast<uint32_t>(M_up_), static_cast<uint32_t>(efc_), seed_};
        if (np.valid()) {
            u.native = true;
            u.np = np;
        }
        return u;
    }

    int maxLevel() const { return maxlevel_.load(std::memory_order_relaxed); }
    uint32_t entry() const { return enter_.load(std::memory_order_relaxed); }

private:
    using Cand = std::pair<float, uint32_t>;
    using Heap = std::vector<Cand>; // max-heap (std::less) unless noted

    static constexpr size_t kWriterLocks = 4096;
    static constexpr size_t kPfAhead = 8;

    struct alignas(64) PaddedMutex {
        std::mutex mu;
    };

    struct QueryRef {
        const float* f32;
        const uint8_t* u8;
        const int8_t* pd_i8;
        int32_t nsq;
        int32_t sum128;
        bool all_le127;
        float pd_bias;
        float pd_scale;
        bool pd_valid;
    };

    // Per-thread scratch: reused heaps (no allocation in steady state), a visited bitset that is reset
    // through the list of touched ids, and small id buffers.
    struct Scratch {
        Heap top, cand, asc, kept, disc, over;
        std::vector<uint64_t> vis;
        std::vector<uint32_t> vis_list, nbrs, unvis, kept_ids, sel;
        std::vector<float> q_f32, sel_q_f32, nb_q_f32;
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> q_u8, sel_q_u8, nb_q_u8;
        std::vector<int8_t, AlignedAlloc<int8_t, 64>> q_pd_i8, sel_q_pd_i8, nb_q_pd_i8;
        std::vector<std::vector<uint32_t>> layer_sel;
        std::vector<std::vector<float>> layer_dists;
        Scratch(size_t n, size_t m0, size_t efc, size_t dim, size_t pd_dim)
            : vis((n + 63) / 64, 0), nbrs(m0 + 1), q_f32(dim), sel_q_f32(dim), nb_q_f32(dim), q_u8((dim + 63) & ~63),
              sel_q_u8((dim + 63) & ~63), nb_q_u8((dim + 63) & ~63), q_pd_i8(pd_dim), sel_q_pd_i8(pd_dim),
              nb_q_pd_i8(pd_dim), layer_sel(16), layer_dists(16) {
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
            for (auto& v : layer_sel) v.reserve(m0 + 1);
            for (auto& v : layer_dists) v.reserve(m0 + 1);
        }
        bool visited(uint32_t i) const { return (vis[i >> 6] >> (i & 63)) & 1u; }
        void mark(uint32_t i) {
            vis[i >> 6] |= 1ull << (i & 63);
            vis_list.push_back(i);
        }
        void clearVisited() {
            for (uint32_t i : vis_list) vis[i >> 6] = 0; // list covers all set words
            vis_list.clear();
        }
    };

    static void pushMax(Heap& h, Cand c) {
        h.push_back(c);
        std::push_heap(h.begin(), h.end());
    }
    static Cand popMax(Heap& h) {
        std::pop_heap(h.begin(), h.end());
        const Cand c = h.back();
        h.pop_back();
        return c;
    }
    static void pushMin(Heap& h, Cand c) {
        h.push_back(c);
        std::push_heap(h.begin(), h.end(), std::greater<Cand>());
    }
    static Cand popMin(Heap& h) {
        std::pop_heap(h.begin(), h.end(), std::greater<Cand>());
        const Cand c = h.back();
        h.pop_back();
        return c;
    }

    void prepareCompactVectors() {
        use_u8_s8_ = false;
        if (ext_s8_) {
            use_u8_s8_ = true;
            s8_ptr_ = ext_s8_;
            nsq_ptr_ = ext_nsq_;
            x_sum128_.assign(N_, 0);
            x_le127_.assign(N_, uint8_t{0});
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N_ >= 4096)
#endif
            for (size_t i = 0; i < N_; ++i) {
                if (!alive_[i]) continue;
                const int8_t* s8 = s8_ptr_ + i * static_cast<size_t>(d_pad_);
                int32_t sum = 0;
                uint8_t or_u8 = 0;
                for (int d = 0; d < D_; ++d) {
                    const uint8_t uv = static_cast<uint8_t>(static_cast<int>(s8[d]) + 128);
                    or_u8 |= uv;
                    sum += uv;
                }
                x_sum128_[i] = 128 * sum;
                x_le127_[i] = (or_u8 <= 127) ? uint8_t{1} : uint8_t{0};
            }
            pf_lines_ = std::min(4, (d_pad_ + 63) / 64);
            return;
        }
        if (!angular_ && D_ <= 8192) {
            std::atomic<bool> all_u8{true};
            auto row_is_u8_ptr = [&](const float* v) -> bool {
                for (int d = 0; d < D_; ++d) {
                    const float x = v[d];
                    if (!(x >= 0.f && x <= 255.f && std::floor(x) == x)) return false;
                }
                return true;
            };
            // Fast-reject on first alive row before spawning OpenMP threads.
            size_t first_alive = 0;
            while (first_alive < N_ && !alive_[first_alive]) ++first_alive;
            if (first_alive < N_) {
                if (data_) {
                    if (!row_is_u8_ptr(vec(static_cast<uint32_t>(first_alive))))
                        all_u8.store(false, std::memory_order_relaxed);
                } else {
                    std::vector<float> tmp(static_cast<size_t>(D_));
                    decode_fp16_row(raw_fp16_ + first_alive * static_cast<size_t>(D_), tmp.data(), D_);
                    if (!row_is_u8_ptr(tmp.data())) all_u8.store(false, std::memory_order_relaxed);
                }
            }
            if (all_u8.load(std::memory_order_relaxed) && first_alive + 1 < N_) {
#ifdef _OPENMP
#pragma omp parallel if (N_ >= 4096)
#endif
                {
                    std::vector<float> tmp(data_ ? 0 : static_cast<size_t>(D_));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (size_t i = first_alive + 1; i < N_; ++i) {
                        if (!all_u8.load(std::memory_order_relaxed) || !alive_[i]) continue;
                        const float* v =
                            data_ ? vec(static_cast<uint32_t>(i))
                                  : (decode_fp16_row(raw_fp16_ + i * static_cast<size_t>(D_), tmp.data(), D_),
                                     tmp.data());
                        if (!row_is_u8_ptr(v)) all_u8.store(false, std::memory_order_relaxed);
                    }
                }
            }
            use_u8_s8_ = all_u8.load(std::memory_order_relaxed);
        }
        if (use_u8_s8_) {
            d_pad_ = (D_ + 63) & ~63;
            x_s8_.assign(N_ * static_cast<size_t>(d_pad_), int8_t{0});
            x_nsq_.assign(N_, 0);
            x_sum128_.assign(N_, 0);
            x_le127_.assign(N_, uint8_t{0});
#ifdef _OPENMP
#pragma omp parallel if (N_ >= 4096)
#endif
            {
                std::vector<float> tmp(data_ ? 0 : static_cast<size_t>(D_));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (size_t i = 0; i < N_; ++i) {
                    if (!alive_[i]) continue;
                    const float* src =
                        data_ ? vec(static_cast<uint32_t>(i))
                              : (decode_fp16_row(raw_fp16_ + i * static_cast<size_t>(D_), tmp.data(), D_), tmp.data());
                    int8_t* s8 = x_s8_.data() + i * static_cast<size_t>(d_pad_);
                    int32_t nsq = 0, sum = 0;
                    uint8_t or_u8 = 0;
                    for (int d = 0; d < D_; ++d) {
                        const int iv = static_cast<int>(src[d]);
                        const uint8_t uv = static_cast<uint8_t>(iv);
                        s8[d] = static_cast<int8_t>(iv - 128);
                        or_u8 |= uv;
                        nsq += iv * iv;
                        sum += iv;
                    }
                    x_nsq_[i] = nsq;
                    x_sum128_[i] = 128 * sum;
                    x_le127_[i] = (or_u8 <= 127) ? uint8_t{1} : uint8_t{0};
                }
            }
            s8_ptr_ = x_s8_.data();
            nsq_ptr_ = x_nsq_.data();
            pf_lines_ = std::min(4, (d_pad_ + 63) / 64);
            if (release_data_) {
                release_data_->clear();
                release_data_->shrink_to_fit();
                data_ = nullptr;
            }
        } else if (raw_fp16_) {
            fp16_ptr_ = raw_fp16_;
            pf_lines_ = std::min(4, (D_ * 2 + 63) / 64);
        } else {
            x_fp16_.assign(N_ * static_cast<size_t>(D_), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N_ >= 4096)
#endif
            for (size_t i = 0; i < N_; ++i) {
                if (!alive_[i]) continue;
                const float* src = vec(static_cast<uint32_t>(i));
                uint16_t* dst = x_fp16_.data() + i * static_cast<size_t>(D_);
                convert_f32_to_fp16(src, dst, D_);
            }
            fp16_ptr_ = x_fp16_.data();
            pf_lines_ = std::min(4, (D_ * 2 + 63) / 64);
        }

        if (quantized_build_ && !use_u8_s8_ && D_ >= 16) {
            preparePdsq8();
        }
    }

    static constexpr int pdsq8QMax() noexcept {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        return 127;
#else
        return 63; // keeps _mm256_maddubs_epi16 / _mm512_maddubs_epi16 free of int16 saturation
#endif
    }

    void preparePdsq8() {
        d_pad_ = (D_ + 63) & ~63;
        pdsq8_lo_.assign(static_cast<size_t>(d_pad_), std::numeric_limits<float>::max());
        std::vector<float> hi(static_cast<size_t>(d_pad_), std::numeric_limits<float>::lowest());

        auto load_norm = [&](size_t i, float* buf) -> const float* {
            if (data_) return vec(static_cast<uint32_t>(i));
            decode_fp16_row(fp16_ptr_ + i * static_cast<size_t>(D_), buf, D_);
            if (angular_) {
                const float n2 = norm_sq_f32(buf, D_);
                if (n2 >= 1e-12f) {
                    const float inv = 1.0f / std::sqrt(n2);
                    for (int d = 0; d < D_; ++d) buf[d] *= inv;
                }
            }
            return buf;
        };

#ifdef _OPENMP
#pragma omp parallel if (N_ >= 4096)
#endif
        {
            std::vector<float> l_lo(static_cast<size_t>(D_), std::numeric_limits<float>::max());
            std::vector<float> l_hi(static_cast<size_t>(D_), std::numeric_limits<float>::lowest());
            std::vector<float> tmp(data_ ? 0 : static_cast<size_t>(D_));
#ifdef _OPENMP
#pragma omp for schedule(static, 4096) nowait
#endif
            for (size_t i = 0; i < N_; ++i) {
                if (!alive_[i]) continue;
                const float* v = load_norm(i, tmp.data());
                for (int d = 0; d < D_; ++d) {
                    const float x = v[d];
                    if (x < l_lo[static_cast<size_t>(d)]) l_lo[static_cast<size_t>(d)] = x;
                    if (x > l_hi[static_cast<size_t>(d)]) l_hi[static_cast<size_t>(d)] = x;
                }
            }
#ifdef _OPENMP
#pragma omp critical
#endif
            {
                for (int d = 0; d < D_; ++d) {
                    const size_t sd = static_cast<size_t>(d);
                    if (l_lo[sd] < pdsq8_lo_[sd]) pdsq8_lo_[sd] = l_lo[sd];
                    if (l_hi[sd] > hi[sd]) hi[sd] = l_hi[sd];
                }
            }
        }

        pdsq8_step_.assign(static_cast<size_t>(d_pad_), 0.0f);
        pdsq8_inv_step_.assign(static_cast<size_t>(d_pad_), 0.0f);
        for (int d = 0; d < D_; ++d) {
            const size_t sd = static_cast<size_t>(d);
            const float span = hi[sd] - pdsq8_lo_[sd];
            if (span > 1e-12f && std::isfinite(span)) {
                const float s = span / 255.0f;
                pdsq8_step_[sd] = s;
                pdsq8_inv_step_[sd] = 1.0f / s;
            } else {
                if (!std::isfinite(pdsq8_lo_[sd])) pdsq8_lo_[sd] = 0.0f;
                pdsq8_step_[sd] = 0.0f;
                pdsq8_inv_step_[sd] = 0.0f;
            }
        }
        for (int d = D_; d < d_pad_; ++d) {
            const size_t sd = static_cast<size_t>(d);
            pdsq8_lo_[sd] = 0.0f;
        }

        x_pdsq8_.assign(N_ * static_cast<size_t>(d_pad_), uint8_t{0});
        if (!angular_) x_f32_nsq_.assign(N_, 0.0f);
#ifdef _OPENMP
#pragma omp parallel if (N_ >= 4096)
#endif
        {
            std::vector<float> tmp(data_ ? 0 : static_cast<size_t>(D_));
#ifdef _OPENMP
#pragma omp for schedule(static, 4096)
#endif
            for (size_t i = 0; i < N_; ++i) {
                if (!alive_[i]) continue;
                const float* v = load_norm(i, tmp.data());
                uint8_t* dst = x_pdsq8_.data() + i * static_cast<size_t>(d_pad_);
                int d = 0;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
                const __m512 v0 = _mm512_setzero_ps();
                const __m512 v255 = _mm512_set1_ps(255.0f);
                for (; d + 16 <= D_; d += 16) {
                    const __m512 x = _mm512_loadu_ps(v + d);
                    __m512 sc = _mm512_mul_ps(_mm512_sub_ps(x, _mm512_loadu_ps(pdsq8_lo_.data() + d)),
                                              _mm512_loadu_ps(pdsq8_inv_step_.data() + d));
                    sc = _mm512_min_ps(v255, _mm512_max_ps(v0, sc));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + d),
                                     _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(sc)));
                }
#elif defined(__AVX2__)
                const __m256 v0 = _mm256_setzero_ps();
                const __m256 v255 = _mm256_set1_ps(255.0f);
                for (; d + 8 <= D_; d += 8) {
                    const __m256 x = _mm256_loadu_ps(v + d);
                    __m256 sc = _mm256_mul_ps(_mm256_sub_ps(x, _mm256_loadu_ps(pdsq8_lo_.data() + d)),
                                              _mm256_loadu_ps(pdsq8_inv_step_.data() + d));
                    sc = _mm256_min_ps(v255, _mm256_max_ps(v0, sc));
                    const __m256i qi = _mm256_cvtps_epi32(sc);
                    const __m128i lo16 = _mm_packus_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + d), _mm_packus_epi16(lo16, lo16));
                }
#endif
                for (; d < D_; ++d) {
                    const size_t sd = static_cast<size_t>(d);
                    const float sc = std::clamp((v[d] - pdsq8_lo_[sd]) * pdsq8_inv_step_[sd], 0.0f, 255.0f);
                    dst[d] = static_cast<uint8_t>(std::lround(sc));
                }
                if (!angular_) x_f32_nsq_[i] = norm_sq_f32(v, D_);
            }
        }
        use_pdsq8_ = true;
        pf_lines_ = std::min(4, (d_pad_ + 63) / 64);
    }

    void freePdsq8() {
        use_pdsq8_ = false;
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>().swap(x_pdsq8_);
        std::vector<float>().swap(x_f32_nsq_);
        std::vector<float>().swap(pdsq8_lo_);
        std::vector<float>().swap(pdsq8_step_);
        std::vector<float>().swap(pdsq8_inv_step_);
    }

    template <bool PF256>
    static inline __attribute__((always_inline)) int32_t pdsq8Dot1xImpl(const uint8_t* __restrict p,
                                                                        const int8_t* __restrict q,
                                                                        int d_pad) noexcept {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i acc = _mm512_setzero_si512();
        for (int d = 0; d < d_pad; d += 64) {
            if constexpr (PF256) {
                if (d + 256 < d_pad) __builtin_prefetch(p + d + 256, 0, 1);
            }
            const __m512i vp = _mm512_load_si512(reinterpret_cast<const void*>(p + d));
            const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q + d));
            acc = _mm512_dpbusd_epi32(acc, vp, vq);
        }
        return _mm512_reduce_add_epi32(acc);
#elif defined(__AVX512BW__)
        const __m512i ones = _mm512_set1_epi16(1);
        __m512i acc = _mm512_setzero_si512();
        for (int d = 0; d < d_pad; d += 64) {
            if constexpr (PF256) {
                if (d + 256 < d_pad) __builtin_prefetch(p + d + 256, 0, 1);
            }
            const __m512i vp = _mm512_load_si512(reinterpret_cast<const void*>(p + d));
            const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q + d));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(vp, vq), ones));
        }
        return _mm512_reduce_add_epi32(acc);
#elif defined(__AVX2__)
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i acc = _mm256_setzero_si256();
        for (int d = 0; d < d_pad; d += 32) {
            if constexpr (PF256) {
                if ((d & 63) == 0 && d + 256 < d_pad) __builtin_prefetch(p + d + 256, 0, 1);
            }
            const __m256i vp = _mm256_load_si256(reinterpret_cast<const __m256i*>(p + d));
            const __m256i vq = _mm256_load_si256(reinterpret_cast<const __m256i*>(q + d));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(vp, vq), ones));
        }
        const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        const __m128i s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
        const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1)));
        return _mm_cvtsi128_si32(s32);
#else
        int32_t acc = 0;
        for (int d = 0; d < d_pad; ++d) {
            if constexpr (PF256) {
                if ((d & 63) == 0 && d + 256 < d_pad) __builtin_prefetch(p + d + 256, 0, 1);
            }
            acc += static_cast<int32_t>(p[d]) * static_cast<int32_t>(q[d]);
        }
        return acc;
#endif
    }

    static inline int32_t pdsq8Dot1x(const uint8_t* p, const int8_t* q, int d_pad) noexcept {
        return (d_pad >= 768) ? pdsq8Dot1xImpl<true>(p, q, d_pad) : pdsq8Dot1xImpl<false>(p, q, d_pad);
    }

    template <bool PF256>
    static inline __attribute__((always_inline)) void pdsq8Dot4xImpl(
        const uint8_t* __restrict p0, const uint8_t* __restrict p1, const uint8_t* __restrict p2,
        const uint8_t* __restrict p3, const int8_t* __restrict q, int d_pad, int32_t out[4]) noexcept {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512();
        __m512i a3 = _mm512_setzero_si512();
        for (int d = 0; d < d_pad; d += 64) {
            if constexpr (PF256) {
                if (d + 256 < d_pad) {
                    __builtin_prefetch(p0 + d + 256, 0, 1);
                    __builtin_prefetch(p1 + d + 256, 0, 1);
                    __builtin_prefetch(p2 + d + 256, 0, 1);
                    __builtin_prefetch(p3 + d + 256, 0, 1);
                }
            }
            const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q + d));
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(p0 + d)), vq);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(p1 + d)), vq);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(p2 + d)), vq);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(p3 + d)), vq);
        }
        out[0] = _mm512_reduce_add_epi32(a0);
        out[1] = _mm512_reduce_add_epi32(a1);
        out[2] = _mm512_reduce_add_epi32(a2);
        out[3] = _mm512_reduce_add_epi32(a3);
#elif defined(__AVX512BW__)
        const __m512i ones = _mm512_set1_epi16(1);
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512();
        __m512i a3 = _mm512_setzero_si512();
        for (int d = 0; d < d_pad; d += 64) {
            if constexpr (PF256) {
                if (d + 256 < d_pad) {
                    __builtin_prefetch(p0 + d + 256, 0, 1);
                    __builtin_prefetch(p1 + d + 256, 0, 1);
                    __builtin_prefetch(p2 + d + 256, 0, 1);
                    __builtin_prefetch(p3 + d + 256, 0, 1);
                }
            }
            const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q + d));
            a0 = _mm512_add_epi32(
                a0, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p0 + d)), vq), ones));
            a1 = _mm512_add_epi32(
                a1, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p1 + d)), vq), ones));
            a2 = _mm512_add_epi32(
                a2, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p2 + d)), vq), ones));
            a3 = _mm512_add_epi32(
                a3, _mm512_madd_epi16(
                        _mm512_maddubs_epi16(_mm512_load_si512(reinterpret_cast<const void*>(p3 + d)), vq), ones));
        }
        out[0] = _mm512_reduce_add_epi32(a0);
        out[1] = _mm512_reduce_add_epi32(a1);
        out[2] = _mm512_reduce_add_epi32(a2);
        out[3] = _mm512_reduce_add_epi32(a3);
#elif defined(__AVX2__)
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        for (int d = 0; d < d_pad; d += 32) {
            if constexpr (PF256) {
                if ((d & 63) == 0 && d + 256 < d_pad) {
                    __builtin_prefetch(p0 + d + 256, 0, 1);
                    __builtin_prefetch(p1 + d + 256, 0, 1);
                    __builtin_prefetch(p2 + d + 256, 0, 1);
                    __builtin_prefetch(p3 + d + 256, 0, 1);
                }
            }
            const __m256i vq = _mm256_load_si256(reinterpret_cast<const __m256i*>(q + d));
            a0 = _mm256_add_epi32(
                a0, _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + d)), vq), ones));
            a1 = _mm256_add_epi32(
                a1, _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + d)), vq), ones));
            a2 = _mm256_add_epi32(
                a2, _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + d)), vq), ones));
            a3 = _mm256_add_epi32(
                a3, _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + d)), vq), ones));
        }
        auto hsum = [](__m256i acc) -> int32_t {
            const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            const __m128i s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
            const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1)));
            return _mm_cvtsi128_si32(s32);
        };
        out[0] = hsum(a0);
        out[1] = hsum(a1);
        out[2] = hsum(a2);
        out[3] = hsum(a3);
#else
        out[0] = pdsq8Dot1xImpl<PF256>(p0, q, d_pad);
        out[1] = pdsq8Dot1xImpl<PF256>(p1, q, d_pad);
        out[2] = pdsq8Dot1xImpl<PF256>(p2, q, d_pad);
        out[3] = pdsq8Dot1xImpl<PF256>(p3, q, d_pad);
#endif
    }

    static inline void pdsq8Dot4x(const uint8_t* p0, const uint8_t* p1, const uint8_t* p2, const uint8_t* p3,
                                  const int8_t* q, int d_pad, int32_t out[4]) noexcept {
        if (d_pad >= 768)
            pdsq8Dot4xImpl<true>(p0, p1, p2, p3, q, d_pad, out);
        else
            pdsq8Dot4xImpl<false>(p0, p1, p2, p3, q, d_pad, out);
    }

    static inline void pdsq8Dot8x(const uint8_t* const* ptrs, const int8_t* q, int d_pad, int32_t out[8]) noexcept {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (d_pad < 768) {
            __m512i a0 = _mm512_setzero_si512();
            __m512i a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512();
            __m512i a3 = _mm512_setzero_si512();
            __m512i a4 = _mm512_setzero_si512();
            __m512i a5 = _mm512_setzero_si512();
            __m512i a6 = _mm512_setzero_si512();
            __m512i a7 = _mm512_setzero_si512();
            for (int d = 0; d < d_pad; d += 64) {
                const __m512i vq = _mm512_load_si512(reinterpret_cast<const void*>(q + d));
                a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(ptrs[0] + d)), vq);
                a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(ptrs[1] + d)), vq);
                a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(ptrs[2] + d)), vq);
                a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(ptrs[3] + d)), vq);
                a4 = _mm512_dpbusd_epi32(a4, _mm512_load_si512(reinterpret_cast<const void*>(ptrs[4] + d)), vq);
                a5 = _mm512_dpbusd_epi32(a5, _mm512_load_si512(reinterpret_cast<const void*>(ptrs[5] + d)), vq);
                a6 = _mm512_dpbusd_epi32(a6, _mm512_load_si512(reinterpret_cast<const void*>(ptrs[6] + d)), vq);
                a7 = _mm512_dpbusd_epi32(a7, _mm512_load_si512(reinterpret_cast<const void*>(ptrs[7] + d)), vq);
            }
            out[0] = _mm512_reduce_add_epi32(a0);
            out[1] = _mm512_reduce_add_epi32(a1);
            out[2] = _mm512_reduce_add_epi32(a2);
            out[3] = _mm512_reduce_add_epi32(a3);
            out[4] = _mm512_reduce_add_epi32(a4);
            out[5] = _mm512_reduce_add_epi32(a5);
            out[6] = _mm512_reduce_add_epi32(a6);
            out[7] = _mm512_reduce_add_epi32(a7);
            return;
        }
#endif
        pdsq8Dot4x(ptrs[0], ptrs[1], ptrs[2], ptrs[3], q, d_pad, out);
        pdsq8Dot4x(ptrs[4], ptrs[5], ptrs[6], ptrs[7], q, d_pad, out + 4);
    }

    const float* vec(uint32_t i) const { return data_ + static_cast<size_t>(i) * D_; }

    QueryRef makeQuery(uint32_t id, std::vector<float>& f32_buf,
                       std::vector<uint8_t, AlignedAlloc<uint8_t, 64>>& u8_buf,
                       std::vector<int8_t, AlignedAlloc<int8_t, 64>>& pd_buf, bool need_pd = true) const {
        if (use_u8_s8_) {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(s8_ptr_ + static_cast<size_t>(id) * d_pad_);
            uint8_t* dst = u8_buf.data();
            int d = 0;
#if defined(__AVX512BW__)
            const __m512i x80 = _mm512_set1_epi8(static_cast<char>(0x80));
            for (; d + 64 <= D_; d += 64) {
                _mm512_storeu_si512(reinterpret_cast<void*>(dst + d),
                                    _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const void*>(src + d)), x80));
            }
#elif defined(__AVX2__)
            const __m256i x80 = _mm256_set1_epi8(static_cast<char>(0x80));
            for (; d + 32 <= D_; d += 32) {
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(dst + d),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + d)), x80));
            }
#endif
            for (; d < D_; ++d) dst[d] = static_cast<uint8_t>(src[d] ^ 0x80u);
            if (D_ < d_pad_) std::memset(dst + D_, 0, static_cast<size_t>(d_pad_ - D_));
            return {nullptr, dst, nullptr, nsq_ptr_[id], x_sum128_[id], x_le127_[id] != 0, 0.0f, 0.0f, false};
        }
        const float* fptr = nullptr;
        if (data_) {
            fptr = vec(id);
        } else {
            decode_fp16_row(fp16_ptr_ + static_cast<size_t>(id) * D_, f32_buf.data(), D_);
            if (angular_) {
                const float n2 = norm_sq_f32(f32_buf.data(), D_);
                if (n2 >= 1e-12f) {
                    const float inv = 1.0f / std::sqrt(n2);
                    for (int d = 0; d < D_; ++d) f32_buf[d] *= inv;
                }
            }
            fptr = f32_buf.data();
        }
        if (use_pdsq8_ && need_pd) {
            float ip_bias = 0.0f;
            float q_max = 0.0f;
            for (int d = 0; d < D_; ++d) {
                const size_t sd = static_cast<size_t>(d);
                ip_bias += fptr[d] * pdsq8_lo_[sd];
                const float aw = std::abs(fptr[d] * pdsq8_step_[sd]);
                if (aw > q_max) q_max = aw;
            }
            if (q_max > 1e-20f) {
                constexpr int kQMax = pdsq8QMax();
                constexpr float fkmax = static_cast<float>(kQMax);
                const float inv_qs = fkmax / q_max;
                int8_t* pd_dst = pd_buf.data();
                for (int d = 0; d < D_; ++d) {
                    const float w = fptr[d] * pdsq8_step_[static_cast<size_t>(d)];
                    const int iv = std::clamp(static_cast<int>(std::lround(w * inv_qs)), -kQMax, kQMax);
                    pd_dst[d] = static_cast<int8_t>(iv);
                }
                if (D_ < d_pad_) std::memset(pd_dst + D_, 0, static_cast<size_t>(d_pad_ - D_));
                const float q_scale = q_max / fkmax;
                if (angular_) {
                    return {fptr, nullptr, pd_dst, 0, 0, false, 1.0f - ip_bias, q_scale, true};
                }
                return {fptr,           nullptr, pd_dst, 0, 0, false, norm_sq_f32(fptr, D_) - 2.0f * ip_bias,
                        2.0f * q_scale, true};
            }
        }
        return {fptr, nullptr, nullptr, 0, 0, false, 0.0f, 0.0f, false};
    }

    void prefetchVec(uint32_t i) const {
        const char* p = use_u8_s8_   ? reinterpret_cast<const char*>(s8_ptr_ + static_cast<size_t>(i) * d_pad_)
                        : use_pdsq8_ ? reinterpret_cast<const char*>(x_pdsq8_.data() + static_cast<size_t>(i) * d_pad_)
                                     : reinterpret_cast<const char*>(fp16_ptr_ + static_cast<size_t>(i) * D_);
        for (int l = 0; l < pf_lines_; ++l) __builtin_prefetch(p + 64 * l, 0, 1);
    }

    float exactDist1(const QueryRef& q, uint32_t nb) const {
        if (use_u8_s8_) {
            return l2_sq_u8_s8<false>(q.u8, q.nsq, q.sum128, s8_ptr_ + static_cast<size_t>(nb) * d_pad_, nsq_ptr_[nb],
                                      d_pad_);
        }
        const uint16_t* xb = fp16_ptr_ + static_cast<size_t>(nb) * D_;
        return angular_ ? std::max(0.0f, 1.0f - ip_f32_fp16(q.f32, xb, D_)) : l2_sq_f32_fp16(q.f32, xb, D_);
    }

    float dist1(const QueryRef& q, uint32_t nb) const {
        if (use_u8_s8_) {
            return l2_sq_u8_s8<false>(q.u8, q.nsq, q.sum128, s8_ptr_ + static_cast<size_t>(nb) * d_pad_, nsq_ptr_[nb],
                                      d_pad_);
        }
        if (use_pdsq8_ && q.pd_valid) {
            const int32_t dot = pdsq8Dot1x(x_pdsq8_.data() + static_cast<size_t>(nb) * d_pad_, q.pd_i8, d_pad_);
            const float base = angular_ ? q.pd_bias : (q.pd_bias + x_f32_nsq_[nb]);
            return std::max(0.0f, base - q.pd_scale * static_cast<float>(dot));
        }
        const uint16_t* xb = fp16_ptr_ + static_cast<size_t>(nb) * D_;
        return angular_ ? std::max(0.0f, 1.0f - ip_f32_fp16(q.f32, xb, D_)) : l2_sq_f32_fp16(q.f32, xb, D_);
    }

    void dist4(const QueryRef& q, const uint32_t* nbs, float* out) const {
        if (use_u8_s8_) {
            const int8_t* p0 = s8_ptr_ + static_cast<size_t>(nbs[0]) * d_pad_;
            const int8_t* p1 = s8_ptr_ + static_cast<size_t>(nbs[1]) * d_pad_;
            const int8_t* p2 = s8_ptr_ + static_cast<size_t>(nbs[2]) * d_pad_;
            const int8_t* p3 = s8_ptr_ + static_cast<size_t>(nbs[3]) * d_pad_;
            const int32_t xnsq[4] = {nsq_ptr_[nbs[0]], nsq_ptr_[nbs[1]], nsq_ptr_[nbs[2]], nsq_ptr_[nbs[3]]};
            l2_sq_u8_s8_4x<false>(q.u8, q.nsq, q.sum128, p0, p1, p2, p3, xnsq, d_pad_, out);
            return;
        }
        if (use_pdsq8_ && q.pd_valid) {
            const uint8_t* base_p = x_pdsq8_.data();
            int32_t dots[4];
            pdsq8Dot4x(base_p + static_cast<size_t>(nbs[0]) * d_pad_, base_p + static_cast<size_t>(nbs[1]) * d_pad_,
                       base_p + static_cast<size_t>(nbs[2]) * d_pad_, base_p + static_cast<size_t>(nbs[3]) * d_pad_,
                       q.pd_i8, d_pad_, dots);
            if (angular_) {
                for (int b = 0; b < 4; ++b)
                    out[b] = std::max(0.0f, q.pd_bias - q.pd_scale * static_cast<float>(dots[b]));
            } else {
                for (int b = 0; b < 4; ++b)
                    out[b] =
                        std::max(0.0f, (q.pd_bias + x_f32_nsq_[nbs[b]]) - q.pd_scale * static_cast<float>(dots[b]));
            }
            return;
        }
        const uint16_t* x0 = fp16_ptr_ + static_cast<size_t>(nbs[0]) * D_;
        const uint16_t* x1 = fp16_ptr_ + static_cast<size_t>(nbs[1]) * D_;
        const uint16_t* x2 = fp16_ptr_ + static_cast<size_t>(nbs[2]) * D_;
        const uint16_t* x3 = fp16_ptr_ + static_cast<size_t>(nbs[3]) * D_;
        if (angular_) {
            ip_f32_fp16_4x(q.f32, x0, x1, x2, x3, D_, out);
            out[0] = std::max(0.0f, 1.0f - out[0]);
            out[1] = std::max(0.0f, 1.0f - out[1]);
            out[2] = std::max(0.0f, 1.0f - out[2]);
            out[3] = std::max(0.0f, 1.0f - out[3]);
        } else {
            l2_sq_f32_fp16_4x(q.f32, x0, x1, x2, x3, D_, out);
        }
    }

    void dist8(const QueryRef& q, const uint32_t* nbs, float* out) const {
        if (use_u8_s8_) {
            const int8_t* ptrs[8] = {
                s8_ptr_ + static_cast<size_t>(nbs[0]) * d_pad_, s8_ptr_ + static_cast<size_t>(nbs[1]) * d_pad_,
                s8_ptr_ + static_cast<size_t>(nbs[2]) * d_pad_, s8_ptr_ + static_cast<size_t>(nbs[3]) * d_pad_,
                s8_ptr_ + static_cast<size_t>(nbs[4]) * d_pad_, s8_ptr_ + static_cast<size_t>(nbs[5]) * d_pad_,
                s8_ptr_ + static_cast<size_t>(nbs[6]) * d_pad_, s8_ptr_ + static_cast<size_t>(nbs[7]) * d_pad_};
            const int32_t xnsq[8] = {nsq_ptr_[nbs[0]], nsq_ptr_[nbs[1]], nsq_ptr_[nbs[2]], nsq_ptr_[nbs[3]],
                                     nsq_ptr_[nbs[4]], nsq_ptr_[nbs[5]], nsq_ptr_[nbs[6]], nsq_ptr_[nbs[7]]};
            l2_sq_u8_s8_8x<false>(q.u8, q.nsq, q.sum128, ptrs, xnsq, d_pad_, out, true, q.all_le127);
            return;
        }
        if (use_pdsq8_ && q.pd_valid) {
            const uint8_t* base_p = x_pdsq8_.data();
            const uint8_t* ptrs[8] = {
                base_p + static_cast<size_t>(nbs[0]) * d_pad_, base_p + static_cast<size_t>(nbs[1]) * d_pad_,
                base_p + static_cast<size_t>(nbs[2]) * d_pad_, base_p + static_cast<size_t>(nbs[3]) * d_pad_,
                base_p + static_cast<size_t>(nbs[4]) * d_pad_, base_p + static_cast<size_t>(nbs[5]) * d_pad_,
                base_p + static_cast<size_t>(nbs[6]) * d_pad_, base_p + static_cast<size_t>(nbs[7]) * d_pad_};
            int32_t dots[8];
            pdsq8Dot8x(ptrs, q.pd_i8, d_pad_, dots);
            if (angular_) {
                for (int b = 0; b < 8; ++b)
                    out[b] = std::max(0.0f, q.pd_bias - q.pd_scale * static_cast<float>(dots[b]));
            } else {
                for (int b = 0; b < 8; ++b)
                    out[b] =
                        std::max(0.0f, (q.pd_bias + x_f32_nsq_[nbs[b]]) - q.pd_scale * static_cast<float>(dots[b]));
            }
            return;
        }
        const uint16_t* x0 = fp16_ptr_ + static_cast<size_t>(nbs[0]) * D_;
        const uint16_t* x1 = fp16_ptr_ + static_cast<size_t>(nbs[1]) * D_;
        const uint16_t* x2 = fp16_ptr_ + static_cast<size_t>(nbs[2]) * D_;
        const uint16_t* x3 = fp16_ptr_ + static_cast<size_t>(nbs[3]) * D_;
        const uint16_t* x4 = fp16_ptr_ + static_cast<size_t>(nbs[4]) * D_;
        const uint16_t* x5 = fp16_ptr_ + static_cast<size_t>(nbs[5]) * D_;
        const uint16_t* x6 = fp16_ptr_ + static_cast<size_t>(nbs[6]) * D_;
        const uint16_t* x7 = fp16_ptr_ + static_cast<size_t>(nbs[7]) * D_;
        if (angular_) {
            ip_f32_fp16_8x(q.f32, x0, x1, x2, x3, x4, x5, x6, x7, D_, out);
            for (int b = 0; b < 8; ++b) out[b] = std::max(0.0f, 1.0f - out[b]);
        } else {
            l2_sq_f32_fp16_8x(q.f32, x0, x1, x2, x3, x4, x5, x6, x7, D_, out);
        }
    }

    void rescoreHeapExact(Heap& h, const QueryRef& q) const {
        if (!use_pdsq8_) return;
        for (Cand& c : h) c.first = exactDist1(q, c.second);
        std::make_heap(h.begin(), h.end());
    }

    uint32_t* links(uint32_t id, int layer) {
        return layer == 0 ? &l0_[static_cast<size_t>(id) * stride0_ + 1]
                          : &up_[id][static_cast<size_t>(layer - 1) * strideU_];
    }

    // Lock-free reader (against non-writing nodes) using the node's seqlock counter in l0_[id*stride0_].
    size_t readLinks(uint32_t id, int layer, uint32_t* out) {
        const size_t cap = (layer == 0) ? static_cast<size_t>(M0_) : static_cast<size_t>(M_up_);
        if (single_thread_) {
            const uint32_t* l = links(id, layer);
            const size_t cnt = std::min<size_t>(l[0], cap);
            std::memcpy(out, l + 1, cnt * sizeof(uint32_t));
            return cnt;
        }
        std::atomic_ref<uint32_t> seq_ref(l0_[static_cast<size_t>(id) * stride0_]);
        for (;;) {
            const uint32_t s1 = seq_ref.load(std::memory_order_acquire);
            if (s1 & 1u) {
                af_cpu_relax();
                continue;
            }
            uint32_t* l = links(id, layer);
            const uint32_t n = std::atomic_ref<uint32_t>(l[0]).load(std::memory_order_relaxed);
            const size_t cnt = std::min<size_t>(n, cap);
            for (size_t j = 0; j < cnt; ++j)
                out[j] = std::atomic_ref<uint32_t>(l[1 + j]).load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (seq_ref.load(std::memory_order_relaxed) == s1) return cnt;
        }
    }

    // Must be called while holding writer_locks_[id & (kWriterLocks - 1)].mu (or in single_thread_ mode).
    void writeLinksSeq(uint32_t id, int layer, const uint32_t* src, size_t cnt) {
        if (single_thread_) {
            uint32_t* l = links(id, layer);
            l[0] = static_cast<uint32_t>(cnt);
            std::memcpy(l + 1, src, cnt * sizeof(uint32_t));
            return;
        }
        std::atomic_ref<uint32_t> seq_ref(l0_[static_cast<size_t>(id) * stride0_]);
        const uint32_t s = seq_ref.load(std::memory_order_relaxed);
        seq_ref.store(s + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        uint32_t* l = links(id, layer);
        std::atomic_ref<uint32_t>(l[0]).store(static_cast<uint32_t>(cnt), std::memory_order_relaxed);
        for (size_t j = 0; j < cnt; ++j) std::atomic_ref<uint32_t>(l[1 + j]).store(src[j], std::memory_order_relaxed);
        seq_ref.store(s + 2u, std::memory_order_release);
    }

    // hnswlib getNeighborsByHeuristic2 with optional alpha relaxation and keep_pruned backfill.
    // Returns the count of RNG-diverse neighbors kept before any keep_pruned backfill (0 if top.size() < M).
    size_t selectNeighbors(Heap& top, size_t M, Scratch& sc) const {
        if (top.size() < M) return 0;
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
            if (kept_ids.empty()) {
                kept.push_back(c);
                kept_ids.push_back(c.second);
                if (kept.size() >= M) break;
                continue;
            }
            const float thresh = (alpha_sq_ > 1.0f && c.first > 0.0f) ? (c.first / alpha_sq_) : c.first;
            const QueryRef qc = makeQuery(c.second, sc.sel_q_f32, sc.sel_q_u8, sc.sel_q_pd_i8);
            bool good = true;
            const size_t ksz = kept_ids.size();
            size_t j = 0;
            if (!prefer_dist4_ && ksz >= 8) {
                for (size_t p = 0; p < std::min(kPfAhead, ksz); ++p) prefetchVec(kept_ids[p]);
                for (; j + 8 <= ksz; j += 8) {
                    const size_t pf_hi = std::min(ksz, j + kPfAhead + 8);
                    for (size_t p = j + kPfAhead; p < pf_hi; ++p) prefetchVec(kept_ids[p]);
                    float d8[8];
                    dist8(qc, &kept_ids[j], d8);
                    if (d8[0] < thresh || d8[1] < thresh || d8[2] < thresh || d8[3] < thresh || d8[4] < thresh ||
                        d8[5] < thresh || d8[6] < thresh || d8[7] < thresh) {
                        good = false;
                        break;
                    }
                }
            }
            for (; good && j + 4 <= ksz; j += 4) {
                if (prefer_dist4_ && j == 0) {
                    for (size_t p = 0; p < std::min(kPfAhead, ksz); ++p) prefetchVec(kept_ids[p]);
                }
                if (prefer_dist4_) {
                    const size_t pf_hi = std::min(ksz, j + kPfAhead + 4);
                    for (size_t p = j + kPfAhead; p < pf_hi; ++p) prefetchVec(kept_ids[p]);
                }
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
        const size_t diverse_cnt = kept.size();
        if (keep_pruned_ && kept.size() < M && !disc.empty()) {
            const size_t need = std::min(M - kept.size(), disc.size());
            for (size_t i = 0; i < need; ++i) kept.push_back(disc[i]);
        }
        for (const Cand& r : kept) pushMax(top, r);
        return diverse_cnt;
    }

    // Exact O(M0) incremental diversity prune when inserting `(id, d_id_nb)` into a full level-0 list
    // `nbrs[0..sz-1]` that is sorted ascending by `(dist, id)` and fully RNG-diverse (`diverse_cnt == sz`).
    // Reuses `q_id` (zero vector decodes, batched dist8/dist4).
    // Returns false if `id` is discarded and the list stays unchanged.
    bool incrementalPruneLevel0(const QueryRef& q_id, uint32_t id, float d_id_nb, const uint32_t* nbrs,
                                const float* dists, size_t sz, size_t Mcur, uint32_t* out_ids, float* out_dists,
                                size_t& out_len, size_t& out_diverse_cnt) const {
        size_t pos = 0;
        while (pos < sz && (dists[pos] < d_id_nb || (dists[pos] == d_id_nb && nbrs[pos] < id))) ++pos;
        if (pos == sz) return false;

        float d_id_nbr[512];
        const size_t pf0 = std::min(kPfAhead, sz);
        for (size_t p = 0; p < pf0; ++p) prefetchVec(nbrs[p]);
        size_t j = 0;
        if (!prefer_dist4_) {
            for (; j + 8 <= sz; j += 8) {
                const size_t pf_hi = std::min(sz, j + kPfAhead + 8);
                for (size_t p = j + kPfAhead; p < pf_hi; ++p) prefetchVec(nbrs[p]);
                dist8(q_id, nbrs + j, d_id_nbr + j);
            }
        }
        for (; j + 4 <= sz; j += 4) {
            const size_t pf_hi = std::min(sz, j + kPfAhead + 4);
            for (size_t p = j + kPfAhead; p < pf_hi; ++p) prefetchVec(nbrs[p]);
            dist4(q_id, nbrs + j, d_id_nbr + j);
        }
        for (; j < sz; ++j) d_id_nbr[j] = dist1(q_id, nbrs[j]);

        const float thresh_id = (alpha_sq_ > 1.0f && d_id_nb > 0.0f) ? (d_id_nb / alpha_sq_) : d_id_nb;
        for (size_t k = 0; k < pos; ++k) {
            if (d_id_nbr[k] < thresh_id) return false;
        }

        uint8_t occ[512];
        size_t occ_cnt = 0;
        size_t last_occ = sz;
        for (size_t k = pos; k < sz; ++k) {
            const float thresh_k = (alpha_sq_ > 1.0f && dists[k] > 0.0f) ? (dists[k] / alpha_sq_) : dists[k];
            if (d_id_nbr[k] < thresh_k) {
                occ[k] = 1;
                ++occ_cnt;
                last_occ = k;
            } else {
                occ[k] = 0;
            }
        }

        size_t w = 0;
        if (occ_cnt == 0) {
            for (size_t k = 0; k < pos; ++k) {
                out_ids[w] = nbrs[k];
                out_dists[w] = dists[k];
                ++w;
            }
            out_ids[w] = id;
            out_dists[w] = d_id_nb;
            ++w;
            for (size_t k = pos; k < Mcur - 1; ++k) {
                out_ids[w] = nbrs[k];
                out_dists[w] = dists[k];
                ++w;
            }
            out_len = w;
            out_diverse_cnt = Mcur;
            return true;
        }
        if (keep_pruned_) {
            // Keep all Mcur + 1 items except the last occluded one (first occ_cnt - 1 occluded items backfill).
            for (size_t k = 0; k < pos; ++k) {
                out_ids[w] = nbrs[k];
                out_dists[w] = dists[k];
                ++w;
            }
            out_ids[w] = id;
            out_dists[w] = d_id_nb;
            ++w;
            for (size_t k = pos; k < sz; ++k) {
                if (k == last_occ) continue;
                out_ids[w] = nbrs[k];
                out_dists[w] = dists[k];
                ++w;
            }
            out_len = w;
            out_diverse_cnt = (Mcur + 1) - occ_cnt;
            return true;
        }
        for (size_t k = 0; k < pos; ++k) {
            out_ids[w] = nbrs[k];
            out_dists[w] = dists[k];
            ++w;
        }
        out_ids[w] = id;
        out_dists[w] = d_id_nb;
        ++w;
        for (size_t k = pos; k < sz; ++k) {
            if (occ[k]) continue;
            out_ids[w] = nbrs[k];
            out_dists[w] = dists[k];
            ++w;
        }
        out_len = w;
        out_diverse_cnt = w;
        return true;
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
            if (!cand.empty() && layer == 0) {
                __builtin_prefetch(&l0_[static_cast<size_t>(cand.front().second) * stride0_], 0, 1);
            }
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
            if (!prefer_dist4_) {
                for (; j + 8 <= ucnt; j += 8) {
                    const size_t pf_hi = std::min(ucnt, j + kPfAhead + 8);
                    for (size_t p = j + kPfAhead; p < pf_hi; ++p) prefetchVec(unvis[p]);
                    float d8[8];
                    dist8(q, &unvis[j], d8);
                    for (int b = 0; b < 8; ++b) consider(unvis[j + b], d8[b]);
                }
            }
            for (; j + 4 <= ucnt; j += 4) {
                const size_t pf_hi = std::min(ucnt, j + kPfAhead + 4);
                for (size_t p = j + kPfAhead; p < pf_hi; ++p) prefetchVec(unvis[p]);
                float d4[4];
                dist4(q, &unvis[j], d4);
                consider(unvis[j], d4[0]);
                consider(unvis[j + 1], d4[1]);
                consider(unvis[j + 2], d4[2]);
                consider(unvis[j + 3], d4[3]);
            }
            for (; j < ucnt; ++j) {
                consider(unvis[j], dist1(q, unvis[j]));
            }
        }
    }

    // Select neighbors for `layer` without publishing edges. Consumes sc.top.
    // Returns the nearest selected neighbor (entry point for the next layer down).
    uint32_t selectLayer(int layer, const QueryRef& q, Scratch& sc, std::vector<uint32_t>& out_sel,
                         std::vector<float>& out_dists, size_t* out_diverse_cnt = nullptr) const {
        if (use_pdsq8_) rescoreHeapExact(sc.top, q);
        const size_t sel_cap = (layer == 0) ? static_cast<size_t>(std::min(M_, M0_)) : static_cast<size_t>(M_up_);
        const size_t diverse_cnt = selectNeighbors(sc.top, sel_cap, sc);
        if (out_diverse_cnt) *out_diverse_cnt = diverse_cnt;
        const size_t sel_n = sc.top.size();
        out_sel.resize(sel_n);
        out_dists.resize(sel_n);
        for (size_t k = sel_n; k-- > 0;) {
            const Cand c = popMax(sc.top);
            out_sel[k] = c.second;
            out_dists[k] = c.first;
        }
        return out_sel[0];
    }

    static bool containsId(const uint32_t* arr, size_t n, uint32_t target) noexcept {
        for (size_t j = 0; j < n; ++j) {
            if (arr[j] == target) return true;
        }
        return false;
    }

    void appendLinkNoDupLocked(uint32_t nb, int layer, uint32_t id, float d_id_nb, uint32_t* l, size_t sz) {
        if (containsId(l + 1, sz, id)) return;
        if (single_thread_) {
            l[sz + 1] = id;
            l[0] = static_cast<uint32_t>(sz + 1);
            if (layer == 0) l0_dist_[static_cast<size_t>(nb) * stride0_dist_ + sz] = d_id_nb;
            return;
        }
        std::atomic_ref<uint32_t> seq_ref(l0_[static_cast<size_t>(nb) * stride0_]);
        const uint32_t s = seq_ref.load(std::memory_order_relaxed);
        seq_ref.store(s + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        std::atomic_ref<uint32_t>(l[sz + 1]).store(id, std::memory_order_relaxed);
        std::atomic_ref<uint32_t>(l[0]).store(static_cast<uint32_t>(sz + 1), std::memory_order_relaxed);
        if (layer == 0) l0_dist_[static_cast<size_t>(nb) * stride0_dist_ + sz] = d_id_nb;
        seq_ref.store(s + 2u, std::memory_order_release);
    }

    // Attach (and if full, prune) reverse edge `nb -> id` at `layer`.
    // Reuses `q_id` in incrementalPruneLevel0; retries CAS outside writer_locks_.
    void addReverseEdge(uint32_t nb, int layer, uint32_t id, float d_id_nb, const QueryRef& q_id, Scratch& sc) {
        const size_t Mcur = (layer == 0) ? static_cast<size_t>(M0_) : static_cast<size_t>(M_up_);
        if (single_thread_) {
            uint32_t* l = links(nb, layer);
            const size_t sz = std::min<size_t>(l[0], Mcur);
            if (sz < Mcur) {
                appendLinkNoDupLocked(nb, layer, id, d_id_nb, l, sz);
                return;
            }
            if (containsId(l + 1, sz, id)) return;
            if (layer == 0 && sz == Mcur && sz <= 512) {
                const float* ld = &l0_dist_[static_cast<size_t>(nb) * stride0_dist_];
                const uint16_t div_prev = pruned_len_[nb];
                if (div_prev == static_cast<uint16_t>(Mcur) &&
                    (d_id_nb > ld[Mcur - 1] || (d_id_nb == ld[Mcur - 1] && id > l[Mcur]))) {
                    return;
                }
                uint32_t tmp_ids[512];
                float tmp_dists[512];
                if (div_prev == static_cast<uint16_t>(Mcur)) {
                    size_t out_len = 0, out_div = 0;
                    if (!incrementalPruneLevel0(q_id, id, d_id_nb, l + 1, ld, sz, Mcur, tmp_ids, tmp_dists, out_len,
                                                out_div)) {
                        return;
                    }
                    writeLinksSeq(nb, 0, tmp_ids, out_len);
                    float* ld_w = &l0_dist_[static_cast<size_t>(nb) * stride0_dist_];
                    for (size_t k = 0; k < out_len; ++k) ld_w[k] = tmp_dists[k];
                    pruned_len_[nb] = static_cast<uint16_t>(out_div);
                    return;
                }
                Heap& cand = sc.over;
                cand.clear();
                pushMax(cand, {d_id_nb, id});
                for (size_t j = 0; j < sz; ++j) pushMax(cand, {ld[j], l[1 + j]});
                const size_t out_div = selectNeighbors(cand, Mcur, sc);
                const size_t pos = cand.size();
                for (size_t k = pos; k-- > 0;) {
                    const Cand c = popMax(cand);
                    tmp_ids[k] = c.second;
                    tmp_dists[k] = c.first;
                }
                writeLinksSeq(nb, 0, tmp_ids, pos);
                float* ld_w = &l0_dist_[static_cast<size_t>(nb) * stride0_dist_];
                for (size_t k = 0; k < pos; ++k) ld_w[k] = tmp_dists[k];
                pruned_len_[nb] = static_cast<uint16_t>(out_div);
                return;
            }
            Heap& cand = sc.over;
            cand.clear();
            pushMax(cand, {d_id_nb, id});
            const QueryRef qnb = makeQuery(nb, sc.nb_q_f32, sc.nb_q_u8, sc.nb_q_pd_i8);
            for (size_t j = 0; j < sz; ++j) pushMax(cand, {exactDist1(qnb, l[1 + j]), l[1 + j]});
            selectNeighbors(cand, Mcur, sc);
            const size_t pos = cand.size();
            if (pos <= 512) {
                uint32_t tmp_ids[512];
                for (size_t k = pos; k-- > 0;) tmp_ids[k] = popMax(cand).second;
                writeLinksSeq(nb, layer, tmp_ids, pos);
            } else {
                sc.nbrs.resize(pos);
                for (size_t k = pos; k-- > 0;) sc.nbrs[k] = popMax(cand).second;
                writeLinksSeq(nb, layer, sc.nbrs.data(), pos);
                sc.nbrs.resize(static_cast<size_t>(M0_) + 1);
            }
            return;
        }

        // Multi-threaded path: snapshot under lock, compute pruning outside lock, retry CAS outside lock.
        constexpr int kMaxCasRetries = 8;
        uint32_t local_nbrs[512];
        float local_dists[512];
        std::vector<uint32_t> heap_nbrs;
        QueryRef qnb{};
        bool have_qnb = false;

        for (int attempt = 0;; ++attempt) {
            uint32_t* nbrs_buf = local_nbrs;
            size_t sz = 0;
            uint32_t seq_snap = 0;
            uint16_t div_snap = 0;
            {
                std::lock_guard<std::mutex> g(writer_locks_[nb & (kWriterLocks - 1)].mu);
                uint32_t* l = links(nb, layer);
                sz = std::min<size_t>(std::atomic_ref<uint32_t>(l[0]).load(std::memory_order_relaxed), Mcur);
                if (sz < Mcur) {
                    appendLinkNoDupLocked(nb, layer, id, d_id_nb, l, sz);
                    return;
                }
                seq_snap =
                    std::atomic_ref<uint32_t>(l0_[static_cast<size_t>(nb) * stride0_]).load(std::memory_order_relaxed);
                if (sz > 512) {
                    heap_nbrs.resize(sz);
                    nbrs_buf = heap_nbrs.data();
                }
                for (size_t j = 0; j < sz; ++j)
                    nbrs_buf[j] = std::atomic_ref<uint32_t>(l[1 + j]).load(std::memory_order_relaxed);
                if (containsId(nbrs_buf, sz, id)) return;
                if (layer == 0 && sz <= 512) {
                    const float* ld = &l0_dist_[static_cast<size_t>(nb) * stride0_dist_];
                    div_snap = pruned_len_[nb];
                    if (div_snap == static_cast<uint16_t>(Mcur) &&
                        (d_id_nb > ld[Mcur - 1] || (d_id_nb == ld[Mcur - 1] && id > nbrs_buf[Mcur - 1]))) {
                        return;
                    }
                    for (size_t j = 0; j < sz; ++j) local_dists[j] = ld[j];
                }
            }

            if (layer == 0 && sz == Mcur && sz <= 512) {
                uint32_t tmp_ids[512];
                float tmp_dists[512];
                size_t out_len = 0, out_div = 0;
                if (div_snap == static_cast<uint16_t>(Mcur)) {
                    if (!incrementalPruneLevel0(q_id, id, d_id_nb, nbrs_buf, local_dists, sz, Mcur, tmp_ids, tmp_dists,
                                                out_len, out_div)) {
                        return;
                    }
                } else {
                    Heap& cand = sc.over;
                    cand.clear();
                    pushMax(cand, {d_id_nb, id});
                    for (size_t j = 0; j < sz; ++j) pushMax(cand, {local_dists[j], nbrs_buf[j]});
                    out_div = selectNeighbors(cand, Mcur, sc);
                    out_len = cand.size();
                    for (size_t k = out_len; k-- > 0;) {
                        const Cand c = popMax(cand);
                        tmp_ids[k] = c.second;
                        tmp_dists[k] = c.first;
                    }
                }
                {
                    std::lock_guard<std::mutex> g(writer_locks_[nb & (kWriterLocks - 1)].mu);
                    const uint32_t cur_seq = std::atomic_ref<uint32_t>(l0_[static_cast<size_t>(nb) * stride0_])
                                                 .load(std::memory_order_relaxed);
                    if (cur_seq == seq_snap) {
                        writeLinksSeq(nb, 0, tmp_ids, out_len);
                        float* ld = &l0_dist_[static_cast<size_t>(nb) * stride0_dist_];
                        for (size_t k = 0; k < out_len; ++k) ld[k] = tmp_dists[k];
                        pruned_len_[nb] = static_cast<uint16_t>(out_div);
                        return;
                    }
                    if (attempt >= kMaxCasRetries) {
                        uint32_t* l = links(nb, 0);
                        const size_t cur_sz =
                            std::min<size_t>(std::atomic_ref<uint32_t>(l[0]).load(std::memory_order_relaxed), Mcur);
                        if (cur_sz < Mcur) {
                            appendLinkNoDupLocked(nb, 0, id, d_id_nb, l, cur_sz);
                            return;
                        }
                        for (size_t jj = 0; jj < cur_sz; ++jj)
                            nbrs_buf[jj] = std::atomic_ref<uint32_t>(l[1 + jj]).load(std::memory_order_relaxed);
                        if (containsId(nbrs_buf, cur_sz, id)) return;
                        const float* ld_cur = &l0_dist_[static_cast<size_t>(nb) * stride0_dist_];
                        const uint16_t div_cur = pruned_len_[nb];
                        if (div_cur == static_cast<uint16_t>(Mcur) &&
                            (d_id_nb > ld_cur[Mcur - 1] || (d_id_nb == ld_cur[Mcur - 1] && id > nbrs_buf[Mcur - 1]))) {
                            return;
                        }
                        if (div_cur == static_cast<uint16_t>(Mcur)) {
                            if (!incrementalPruneLevel0(q_id, id, d_id_nb, nbrs_buf, ld_cur, cur_sz, Mcur, tmp_ids,
                                                        tmp_dists, out_len, out_div)) {
                                return;
                            }
                        } else {
                            Heap& cand = sc.over;
                            cand.clear();
                            pushMax(cand, {d_id_nb, id});
                            for (size_t jj = 0; jj < cur_sz; ++jj) pushMax(cand, {ld_cur[jj], nbrs_buf[jj]});
                            out_div = selectNeighbors(cand, Mcur, sc);
                            out_len = cand.size();
                            for (size_t k = out_len; k-- > 0;) {
                                const Cand c = popMax(cand);
                                tmp_ids[k] = c.second;
                                tmp_dists[k] = c.first;
                            }
                        }
                        writeLinksSeq(nb, 0, tmp_ids, out_len);
                        float* ld_w = &l0_dist_[static_cast<size_t>(nb) * stride0_dist_];
                        for (size_t k = 0; k < out_len; ++k) ld_w[k] = tmp_dists[k];
                        pruned_len_[nb] = static_cast<uint16_t>(out_div);
                        return;
                    }
                }
                continue;
            }

            if (!have_qnb) {
                qnb = makeQuery(nb, sc.nb_q_f32, sc.nb_q_u8, sc.nb_q_pd_i8);
                have_qnb = true;
            }
            Heap& cand = sc.over;
            cand.clear();
            pushMax(cand, {d_id_nb, id});
            size_t j = 0;
            if (!prefer_dist4_) {
                for (; j + 8 <= sz; j += 8) {
                    float d8[8];
                    dist8(qnb, nbrs_buf + j, d8);
                    for (int b = 0; b < 8; ++b) pushMax(cand, {d8[b], nbrs_buf[j + b]});
                }
            }
            for (; j + 4 <= sz; j += 4) {
                float d4[4];
                dist4(qnb, nbrs_buf + j, d4);
                pushMax(cand, {d4[0], nbrs_buf[j]});
                pushMax(cand, {d4[1], nbrs_buf[j + 1]});
                pushMax(cand, {d4[2], nbrs_buf[j + 2]});
                pushMax(cand, {d4[3], nbrs_buf[j + 3]});
            }
            for (; j < sz; ++j) pushMax(cand, {dist1(qnb, nbrs_buf[j]), nbrs_buf[j]});
            if (use_pdsq8_) rescoreHeapExact(cand, qnb);
            selectNeighbors(cand, Mcur, sc);
            size_t pos = cand.size();
            uint32_t tmp_ids[512];
            const bool use_tmp = (pos <= 512);
            if (use_tmp) {
                for (size_t k = pos; k-- > 0;) tmp_ids[k] = popMax(cand).second;
            } else {
                sc.nbrs.resize(pos);
                for (size_t k = pos; k-- > 0;) sc.nbrs[k] = popMax(cand).second;
            }
            {
                std::lock_guard<std::mutex> g(writer_locks_[nb & (kWriterLocks - 1)].mu);
                const uint32_t cur_seq =
                    std::atomic_ref<uint32_t>(l0_[static_cast<size_t>(nb) * stride0_]).load(std::memory_order_relaxed);
                if (cur_seq == seq_snap) {
                    writeLinksSeq(nb, layer, use_tmp ? tmp_ids : sc.nbrs.data(), pos);
                    if (!use_tmp) sc.nbrs.resize(static_cast<size_t>(M0_) + 1);
                    return;
                }
                if (attempt >= kMaxCasRetries) {
                    uint32_t* l = links(nb, layer);
                    const size_t cur_sz =
                        std::min<size_t>(std::atomic_ref<uint32_t>(l[0]).load(std::memory_order_relaxed), Mcur);
                    if (cur_sz < Mcur) {
                        appendLinkNoDupLocked(nb, layer, id, d_id_nb, l, cur_sz);
                        if (!use_tmp) sc.nbrs.resize(static_cast<size_t>(M0_) + 1);
                        return;
                    }
                    if (cur_sz > 512 && heap_nbrs.size() < cur_sz) {
                        heap_nbrs.resize(cur_sz);
                        nbrs_buf = heap_nbrs.data();
                    }
                    for (size_t jj = 0; jj < cur_sz; ++jj)
                        nbrs_buf[jj] = std::atomic_ref<uint32_t>(l[1 + jj]).load(std::memory_order_relaxed);
                    if (containsId(nbrs_buf, cur_sz, id)) {
                        if (!use_tmp) sc.nbrs.resize(static_cast<size_t>(M0_) + 1);
                        return;
                    }
                    cand.clear();
                    pushMax(cand, {exactDist1(qnb, id), id});
                    for (size_t jj = 0; jj < cur_sz; ++jj) pushMax(cand, {exactDist1(qnb, nbrs_buf[jj]), nbrs_buf[jj]});
                    selectNeighbors(cand, Mcur, sc);
                    pos = cand.size();
                    if (pos <= 512) {
                        for (size_t k = pos; k-- > 0;) tmp_ids[k] = popMax(cand).second;
                        writeLinksSeq(nb, layer, tmp_ids, pos);
                    } else {
                        sc.nbrs.resize(pos);
                        for (size_t k = pos; k-- > 0;) sc.nbrs[k] = popMax(cand).second;
                        writeLinksSeq(nb, layer, sc.nbrs.data(), pos);
                    }
                    if (!use_tmp || pos > 512) sc.nbrs.resize(static_cast<size_t>(M0_) + 1);
                    return;
                }
            }
            if (!use_tmp) sc.nbrs.resize(static_cast<size_t>(M0_) + 1);
        }
    }

    // Publish `id`'s selected neighbors at `layer` and attach/re-prune reverse edges.
    void connectLayer(uint32_t id, int layer, const std::vector<uint32_t>& sel, const std::vector<float>& sel_dists,
                      size_t diverse_cnt, const QueryRef& q_id, Scratch& sc) {
        {
            std::unique_lock<std::mutex> g;
            if (!single_thread_) g = std::unique_lock<std::mutex>(writer_locks_[id & (kWriterLocks - 1)].mu);
            writeLinksSeq(id, layer, sel.data(), sel.size());
            if (layer == 0) {
                float* ld = &l0_dist_[static_cast<size_t>(id) * stride0_dist_];
                for (size_t k = 0; k < sel.size(); ++k) ld[k] = sel_dists[k];
                pruned_len_[id] = static_cast<uint16_t>(diverse_cnt);
            }
        }
        for (size_t sel_i = 0; sel_i < sel.size(); ++sel_i) {
            addReverseEdge(sel[sel_i], layer, id, sel_dists[sel_i], q_id, sc);
        }
    }

    uint32_t descendUpper(const QueryRef& q, int maxl, int target_lev, Scratch& sc) {
        uint32_t cur = enter_.load(single_thread_ ? std::memory_order_relaxed : std::memory_order_acquire);
        float curd = dist1(q, cur);
        for (int lev = maxl; lev > target_lev; --lev) {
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
                    if (d < curd) {
                        curd = d;
                        cur = sc.nbrs[j];
                        changed = true;
                    }
                }
            }
        }
        return cur;
    }

    // Vamana-style level-0 refinement for one node: union beam search candidates with existing
    // level-0 neighbors (preserving RNG highway edges), diversity re-prune up to M0, and attach
    // delta-only reverse edges via incrementalPruneLevel0.
    void refineNode(uint32_t id, Scratch& sc) {
        const QueryRef q = makeQuery(id, sc.q_f32, sc.q_u8, sc.q_pd_i8);
        const int maxl = maxlevel_.load(std::memory_order_relaxed);
        const uint32_t ep = (maxl > 0) ? descendUpper(q, maxl, 0, sc) : enter_.load(std::memory_order_relaxed);
        searchLayer(ep, q, 0, sc);

        uint32_t old_stack[512];
        std::vector<uint32_t> old_heap;
        uint32_t* old_buf = old_stack;
        if (M0_ > 512) {
            old_heap.resize(static_cast<size_t>(M0_));
            old_buf = old_heap.data();
        }
        const size_t old_n = readLinks(id, 0, old_buf);

        sc.clearVisited();
        sc.mark(id); // prevent self-loops
        Heap& cand = sc.over;
        cand.clear();
        for (const Cand& c : sc.top) {
            if (c.second == id || sc.visited(c.second)) continue;
            sc.mark(c.second);
            const float d = use_pdsq8_ ? exactDist1(q, c.second) : c.first;
            pushMax(cand, {d, c.second});
        }
        for (size_t j = 0; j < old_n; ++j) {
            const uint32_t nb = old_buf[j];
            if (nb == id || sc.visited(nb)) continue;
            sc.mark(nb);
            pushMax(cand, {exactDist1(q, nb), nb});
        }
        if (cand.empty()) return;

        const size_t diverse_cnt = selectNeighbors(cand, static_cast<size_t>(M0_), sc);
        const size_t sel_n = cand.size();
        auto& new_sel = sc.layer_sel[0];
        auto& new_dists = sc.layer_dists[0];
        new_sel.resize(sel_n);
        new_dists.resize(sel_n);
        for (size_t k = sel_n; k-- > 0;) {
            const Cand c = popMax(cand);
            new_sel[k] = c.second;
            new_dists[k] = c.first;
        }
        {
            std::unique_lock<std::mutex> g;
            if (!single_thread_) g = std::unique_lock<std::mutex>(writer_locks_[id & (kWriterLocks - 1)].mu);
            writeLinksSeq(id, 0, new_sel.data(), sel_n);
            float* ld = &l0_dist_[static_cast<size_t>(id) * stride0_dist_];
            for (size_t k = 0; k < sel_n; ++k) ld[k] = new_dists[k];
            pruned_len_[id] = static_cast<uint16_t>(diverse_cnt);
        }
        // Delta-only reverse links for newly added edges.
        for (size_t k = 0; k < sel_n; ++k) {
            const uint32_t nb = new_sel[k];
            if (!containsId(old_buf, old_n, nb)) {
                addReverseEdge(nb, 0, id, new_dists[k], q, sc);
            }
        }
    }

    void insert(uint32_t id, Scratch& sc) {
        const int level = levels_[id];
        std::unique_lock<std::mutex> global(global_mu_, std::defer_lock);
        int maxl = maxlevel_.load(single_thread_ ? std::memory_order_relaxed : std::memory_order_acquire);
        uint32_t cur = enter_.load(single_thread_ ? std::memory_order_relaxed : std::memory_order_acquire);
        if (!single_thread_ && level > maxl) {
            global.lock();
            maxl = maxlevel_.load(std::memory_order_relaxed);
            cur = enter_.load(std::memory_order_relaxed);
            if (level <= maxl) global.unlock(); // a taller node keeps the lock until it publishes itself
        }

        const QueryRef q = makeQuery(id, sc.q_f32, sc.q_u8, sc.q_pd_i8);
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
                    if (d < curd) {
                        curd = d;
                        cur = sc.nbrs[j];
                        changed = true;
                    }
                }
            }
        }
        const int top_lev = std::min(level, maxl);
        if (top_lev >= 0) {
            const size_t need = static_cast<size_t>(top_lev) + 1;
            if (sc.layer_sel.size() < need) sc.layer_sel.resize(need);
            if (sc.layer_dists.size() < need) sc.layer_dists.resize(need);
            // Select all layers top-down without publishing edges, then publish bottom-up so
            // upper-layer links never expose a node whose layer-0 list is still empty.
            size_t l0_diverse = 0;
            for (int lev = top_lev; lev >= 0; --lev) {
                searchLayer(cur, q, lev, sc);
                cur = selectLayer(lev, q, sc, sc.layer_sel[static_cast<size_t>(lev)],
                                  sc.layer_dists[static_cast<size_t>(lev)], lev == 0 ? &l0_diverse : nullptr);
            }
            for (int lev = 0; lev <= top_lev; ++lev) {
                connectLayer(id, lev, sc.layer_sel[static_cast<size_t>(lev)], sc.layer_dists[static_cast<size_t>(lev)],
                             lev == 0 ? l0_diverse : 0, q, sc);
            }
        }
        if (level > maxl) {
            enter_.store(id, std::memory_order_release);
            maxlevel_.store(level, std::memory_order_release);
        }
    }

    const float* data_;
    const uint16_t* raw_fp16_;
    const uint16_t* fp16_ptr_ = nullptr;
    const int8_t* ext_s8_ = nullptr;
    const int32_t* ext_nsq_ = nullptr;
    const int8_t* s8_ptr_ = nullptr;
    const int32_t* nsq_ptr_ = nullptr;
    size_t N_;
    int D_;
    bool angular_;
    const std::vector<char>& alive_;
    int M_, M_up_, M0_, efc_;
    uint64_t seed_;
    int n_threads_;
    bool single_thread_ = false;
    float alpha_sq_;
    bool keep_pruned_;
    bool quantized_build_;
    bool shuffle_order_;
    int refine_passes_;
    float refine_alpha_;
    int refine_efc_;
    std::vector<float, AlignedAlloc<float, 64>>* release_data_ = nullptr;
    size_t stride0_, stride0_dist_, strideU_;
    bool prefer_dist4_ = false;
    int pf_lines_ = 1;
    bool use_u8_s8_ = false;
    bool use_pdsq8_ = false;
    int d_pad_ = 0;
    std::vector<uint8_t> levels_;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> l0_;
    std::vector<float, AlignedAlloc<float, 64>> l0_dist_;
    std::vector<uint16_t> pruned_len_;
    std::vector<std::vector<uint32_t>> up_;
    std::vector<PaddedMutex> writer_locks_;
    std::vector<uint16_t, AlignedAlloc<uint16_t, 64>> x_fp16_;
    std::vector<int8_t, AlignedAlloc<int8_t, 64>> x_s8_;
    std::vector<int32_t> x_nsq_, x_sum128_;
    std::vector<uint8_t> x_le127_;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> x_pdsq8_;
    std::vector<float> x_f32_nsq_, pdsq8_lo_, pdsq8_step_, pdsq8_inv_step_;
    std::mutex global_mu_;
    std::atomic<int> maxlevel_{0};
    std::atomic<uint32_t> enter_{HnswUpper::kNone};
};

} // namespace detail

// Build an HNSW graph (level 0 + upper layers) over `idx`'s vectors and install it: the level-0 lists
// replace the graph edges (RoutingPQ neighbor blocks / SQ4U colocation are rebuilt) and the upper layers
// become the hnsw_seed hierarchy. Requires buildMultiTier() to have run and no reorder yet applied.
inline void buildHnswGraph(ArcFlareIndex& idx, const HnswBuildParams& params = {}, bool allow_reordered = false) {
    using Clock = std::chrono::steady_clock;
    const MetricType metric = idx.prop().metric;
    if (metric != MetricType::L2 && metric != MetricType::Angular && metric != MetricType::Cosine)
        throw std::invalid_argument("buildHnswGraph: only L2, Angular and Cosine are supported");
    if (!idx.hasMultiTier()) throw std::runtime_error("buildHnswGraph: call buildMultiTier() first");
    if (!allow_reordered && !idx.idToExternal().empty())
        throw std::runtime_error("buildHnswGraph: must run before reorderForLocality()");
    const size_t N = idx.nodeCount();
    const int D = idx.dim();
    const uint16_t* raw = idx.rawFlat();
    const bool angular = (metric != MetricType::L2);
    const bool use_raw_s8 = !raw && !angular && idx.hasRawU8Only() && idx.rawS8Data() != nullptr &&
                            idx.rawU8NsqData() != nullptr && idx.rawU8Dpad() >= D && (idx.rawU8Dpad() & 63) == 0 &&
                            idx.rawNodeCount() >= N;
    if (N == 0 || D <= 0 || (!raw && !use_raw_s8)) throw std::runtime_error("buildHnswGraph: index has no vectors");

    const auto t0 = Clock::now();
    std::vector<char> alive(N, 0);
    size_t n_alive = 0;
#ifdef _OPENMP
    const int dec_nt = (params.n_threads > 0) ? params.n_threads : omp_get_max_threads();
#pragma omp parallel reduction(+ : n_alive) num_threads(dec_nt) if (N >= 4096)
#endif
    {
        std::vector<float> tmp(angular ? static_cast<size_t>(D) : 0);
#ifdef _OPENMP
#pragma omp for schedule(static, 1024)
#endif
        for (size_t i = 0; i < N; ++i) {
            if (!idx.isNodeAlive(static_cast<uint32_t>(i))) continue;
            if (angular) {
                decode_fp16_row(raw + i * static_cast<size_t>(D), tmp.data(), D);
                if (norm_sq_f32(tmp.data(), D) < 1e-12f) continue; // cannot normalize: leave unreachable
            }
            alive[i] = 1;
            ++n_alive;
        }
    }
    const int eff_m0 = (params.M0 > 0) ? std::max(2, params.M0) : 2 * std::max(2, params.M);
    std::fprintf(stderr,
                 "[hnsw-build] nodes=%zu live=%zu M=%d M0=%d ef_construction=%d alpha=%.2f keep_pruned=%d qbuild=%d "
                 "shuffle=%d refine=%d threads=%d%s\n",
                 N, n_alive, params.M, eff_m0, params.ef_construction, params.alpha, params.keep_pruned ? 1 : 0,
                 params.quantized_build ? 1 : 0, params.shuffle_order ? 1 : 0, params.refine_passes, params.n_threads,
                 use_raw_s8 ? " mode=raw_s8" : (params.quantized_build ? " mode=pdsq8" : ""));

    auto finish_build = [&](detail::HnswBuilder& b) {
        b.build();
        const auto t1 = Clock::now();
        auto adj = b.level0();
        HnswUpper up = b.upper();
        std::fprintf(stderr, "[hnsw-build] graph built in %.2fs (maxlevel=%d entry=%u)\n",
                     std::chrono::duration<double>(t1 - t0).count(), b.maxLevel(), b.entry());

        idx.replaceGraphEdges(adj); // drops any previous hierarchy: attach the new one afterwards
        if (!up.empty()) idx.setHnswUpper(std::move(up));
        std::fprintf(stderr, "[hnsw-build] installed in %.2fs\n",
                     std::chrono::duration<double>(Clock::now() - t1).count());
    };
    if (use_raw_s8) {
        detail::HnswBuilder b(idx.rawS8Data(), idx.rawU8NsqData(), idx.rawU8Dpad(), N, D, alive, params);
        finish_build(b);
    } else {
        detail::HnswBuilder b(raw, N, D, angular, alive, params);
        finish_build(b);
    }
}

} // namespace ArcFlare
