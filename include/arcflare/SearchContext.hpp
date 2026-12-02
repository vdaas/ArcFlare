// include/arcflare/SearchContext.h
// Per-query scratch space and thread-safe pool for ArcFlare beam search.
//
// SearchContext holds all temporary buffers needed for a single query: rotated query vectors,
// ADC state, PQ lookup tables, visited-set, beam pool, and result buffers. Buffers are
// allocated on first use and retained for reuse across queries (capacity preserved).
//
// SearchContextPool: mutex-guarded free list; threads call acquire()/release() to borrow contexts.
// SearchContextGuard: RAII wrapper that automatically returns the context on scope exit.
//
// ASYMDIST_SLOTS: the last ASYMDIST_SLOTS ADC states (one per cluster) are cached so that
// switching between recently-visited clusters during beam search avoids recomputing q_int8/q_sum.
#pragma once
#include <vector>
#include <array>
#include <atomic>
#include <mutex>
#include <memory>
#include <string>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#if defined(__AVX512F__) || defined(__AVX2__)
#  include <immintrin.h>
#endif
#include <utility>
#include "arcflare/AsymDistTable.hpp"    // ArcFlare::AsymDistQueryState
#include "arcflare/BeamSearcher.hpp"     // ArcFlare::SearchResult
#include "arcflare/RoutingPQ.hpp"        // ArcFlare::RoutingPQLUT

namespace ArcFlare {

// ef-bounded sorted-array beam frontier (ascending by distance).
// The "checked" bit (MSB of id) marks nodes that have been expanded (popped) —
// avoids a separate visited set just for the frontier.
// cur_ tracks the leftmost unchecked node for O(1) pop of the next candidate.
struct BeamPool {
    struct Node { uint32_t id; float dist; };
    std::vector<Node>  data_;
    std::vector<float> dists_;    // parallel distance array for branchless SIMD find_bsearch
    int size_     = 0;   // current number of candidates
    int cur_      = 0;   // index of next candidate to pop
    int ef_       = 0;   // beam width (max candidates retained)
    int capacity_ = 0;   // allocated capacity (== ef_ + pool_extra)

    // MSB mask: strips the checked bit to recover the true node ID.
    static constexpr uint32_t kMask = 0x7fffffffu;
    static inline uint32_t rawid(uint32_t id)   { return id & kMask; }
    static inline bool      checked(uint32_t id){ return (id >> 31) & 1u; }

    static inline bool simd_bsearch_enabled() {
        static const bool on = []() -> bool {
            const char* s = std::getenv("AF_BEAM_SIMD");
            return !s || std::atoi(s) != 0;
        }();
        return on;
    }

    // Reset for a new query with beam width ef.
    // pool_extra: extra capacity beyond ef — candidates beyond ef are scored but not expanded,
    // and are flushed into results after the beam terminates for recall improvement at near-zero cost.
    void reset(int ef, int pool_extra = 0) {
        ef_ = ef;
        capacity_ = ef + pool_extra;
        size_ = cur_ = 0;
        if ((int)data_.size() < capacity_ + 1) data_.resize(capacity_ + 1);
        if ((int)dists_.size() < capacity_ + 17) dists_.resize(capacity_ + 17, std::numeric_limits<float>::infinity());
    }

    void extend(int new_ef, int pool_extra = 0) {
        ef_ = new_ef;
        capacity_ = new_ef + pool_extra;
        if ((int)data_.size() < capacity_ + 1) data_.resize(capacity_ + 1);
        if ((int)dists_.size() < capacity_ + 17) dists_.resize(capacity_ + 17, std::numeric_limits<float>::infinity());
    }

    // Position of first element > dist (= count of elements <= dist).
    inline int find_bsearch(float dist) const {
        if (!simd_bsearch_enabled()) {
            int lo = 0, hi = size_;
            while (lo < hi) { int mid = (lo + hi) >> 1;
                if (data_[mid].dist > dist) hi = mid; else lo = mid + 1; }
            return lo;
        }
#if defined(__AVX512F__)
        if (size_ <= 64) {
            const __m512 vd = _mm512_set1_ps(dist);
            int cnt = 0;
            for (int i = 0; i < size_; i += 16) {
                const __mmask16 km = (i + 16 <= size_) ? static_cast<__mmask16>(0xFFFFu)
                                                       : static_cast<__mmask16>((1u << (size_ - i)) - 1u);
                const __mmask16 m = _mm512_mask_cmp_ps_mask(km, _mm512_loadu_ps(&dists_[i]), vd, _CMP_LE_OQ);
                cnt += __builtin_popcount(static_cast<unsigned>(m));
            }
            return cnt;
        }
#elif defined(__AVX2__)
        if (size_ <= 64) {
            const __m256 vd = _mm256_set1_ps(dist);
            int cnt = 0;
            for (int i = 0; i < size_; i += 8) {
                unsigned m = static_cast<unsigned>(_mm256_movemask_ps(
                    _mm256_cmp_ps(_mm256_loadu_ps(&dists_[i]), vd, _CMP_LE_OQ)));
                if (i + 8 > size_) m &= (1u << (size_ - i)) - 1u;
                cnt += __builtin_popcount(m);
            }
            return cnt;
        }
#endif
        int lo = 0, hi = size_;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            const bool gt = dists_[mid] > dist;
            hi = gt ? mid : hi;
            lo = gt ? lo : mid + 1;
        }
        return lo;
    }

    // Insert candidate (u, dist). Returns false if dist >= worst candidate and pool is full.
    inline bool insert(uint32_t u, float dist) {
        if (size_ == capacity_ && dist >= data_[size_ - 1].dist) return false;
        int lo = find_bsearch(dist);
        int n  = size_ - lo;
        // Shift data_[lo..lo+n-1] right by one Node (8 bytes). Process backwards to handle overlap.
#if defined(__AVX512F__)
        { int i = lo + n;
          for (; i - lo >= 8; i -= 8)
              _mm512_storeu_si512((__m512i*)(&data_[i - 7]),
                                  _mm512_loadu_si512((__m512i*)(&data_[i - 8])));
          for (; i > lo; --i) data_[i] = data_[i - 1]; }
        { int i = lo + n;
          for (; i - lo >= 16; i -= 16)
              _mm512_storeu_ps(&dists_[i - 15], _mm512_loadu_ps(&dists_[i - 16]));
          for (; i > lo; --i) dists_[i] = dists_[i - 1]; }
#elif defined(__AVX2__)
        { int i = lo + n;
          for (; i - lo >= 4; i -= 4)
              _mm256_storeu_si256((__m256i*)(&data_[i - 3]),
                                  _mm256_loadu_si256((__m256i*)(&data_[i - 4])));
          for (; i > lo; --i) data_[i] = data_[i - 1]; }
        { int i = lo + n;
          for (; i - lo >= 8; i -= 8)
              _mm256_storeu_ps(&dists_[i - 7], _mm256_loadu_ps(&dists_[i - 8]));
          for (; i > lo; --i) dists_[i] = dists_[i - 1]; }
#else
        std::memmove(&data_[lo + 1], &data_[lo], n * sizeof(Node));
        std::memmove(&dists_[lo + 1], &dists_[lo], n * sizeof(float));
#endif
        data_[lo]  = {u, dist};
        dists_[lo] = dist;
        if (size_ < capacity_) ++size_;
        if (lo < cur_) cur_ = lo;
        return true;
    }

    // Batch-insert 8 candidates. Sorts them first (optimal 19-comparator network), then inserts
    // sequentially with a lower-bound hint so each binary search starts where the previous ended.
    // Fast-rejects all 8 with a single worst-check before sorting.
    // data_ is allocated with capacity_+1 slots (see reset()), giving safe shift headroom.
    inline void insert8(const uint32_t* __restrict__ ids, const float* __restrict__ dists) {
        // Fast reject / single-survivor shortcut (SIMD comparison)
        if (size_ == capacity_) {
            const float worst = data_[size_ - 1].dist;
#if defined(__AVX2__)
            const int mask = _mm256_movemask_ps(_mm256_cmp_ps(
                    _mm256_loadu_ps(dists), _mm256_set1_ps(worst), _CMP_LT_OQ));
            if (!mask) return;
            if ((mask & (mask - 1)) == 0) {
                const int idx = __builtin_ctz(mask);
                insert(ids[idx], dists[idx]);
                return;
            }
#else
            int mask = 0;
            for (int i = 0; i < 8; ++i)
                if (dists[i] < worst) mask |= (1 << i);
            if (!mask) return;
            if ((mask & (mask - 1)) == 0) {
                const int idx = __builtin_ctz(mask);
                insert(ids[idx], dists[idx]);
                return;
            }
#endif
        }
        // Build local array and sort with Batcher's odd-even merge network (19 comparators)
        Node c[8];
        for (int i = 0; i < 8; ++i) c[i] = {ids[i], dists[i]};
#define INS8_CMP(a, b) do { if (c[a].dist > c[b].dist) { Node _t = c[a]; c[a] = c[b]; c[b] = _t; } } while(0)
        INS8_CMP(0,1); INS8_CMP(2,3); INS8_CMP(4,5); INS8_CMP(6,7);
        INS8_CMP(0,2); INS8_CMP(1,3); INS8_CMP(4,6); INS8_CMP(5,7);
        INS8_CMP(1,2); INS8_CMP(5,6);
        INS8_CMP(0,4); INS8_CMP(1,5); INS8_CMP(2,6); INS8_CMP(3,7);
        INS8_CMP(2,4); INS8_CMP(3,5);
        INS8_CMP(1,2); INS8_CMP(3,4); INS8_CMP(5,6);
#undef INS8_CMP
        // Insert sorted candidates with lower-bound hint: each subsequent search
        // starts at the previous insertion point (dist[i+1] >= dist[i] → lo[i+1] >= lo[i]).
        int hint = 0;
        const bool bs_simd = simd_bsearch_enabled();
        for (int i = 0; i < 8; ++i) {
            if (size_ == capacity_ && c[i].dist >= data_[size_ - 1].dist) break;
            int lo = hint, hi = size_;
            if (bs_simd) {
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    const bool gt = dists_[mid] > c[i].dist;
                    hi = gt ? mid : hi;
                    lo = gt ? lo : mid + 1;
                }
            } else {
                while (lo < hi) { int mid = (lo + hi) >> 1;
                    if (data_[mid].dist > c[i].dist) hi = mid; else lo = mid + 1; }
            }
            int n = size_ - lo;
#if defined(__AVX512F__)
            { int k = lo + n;
              for (; k - lo >= 8; k -= 8)
                  _mm512_storeu_si512((__m512i*)(&data_[k - 7]),
                                      _mm512_loadu_si512((__m512i*)(&data_[k - 8])));
              for (; k > lo; --k) data_[k] = data_[k - 1]; }
            { int k = lo + n;
              for (; k - lo >= 16; k -= 16)
                  _mm512_storeu_ps(&dists_[k - 15], _mm512_loadu_ps(&dists_[k - 16]));
              for (; k > lo; --k) dists_[k] = dists_[k - 1]; }
#elif defined(__AVX2__)
            { int k = lo + n;
              for (; k - lo >= 4; k -= 4)
                  _mm256_storeu_si256((__m256i*)(&data_[k - 3]),
                                      _mm256_loadu_si256((__m256i*)(&data_[k - 4])));
              for (; k > lo; --k) data_[k] = data_[k - 1]; }
            { int k = lo + n;
              for (; k - lo >= 8; k -= 8)
                  _mm256_storeu_ps(&dists_[k - 7], _mm256_loadu_ps(&dists_[k - 8]));
              for (; k > lo; --k) dists_[k] = dists_[k - 1]; }
#else
            std::memmove(&data_[lo + 1], &data_[lo], n * sizeof(Node));
            std::memmove(&dists_[lo + 1], &dists_[lo], n * sizeof(float));
#endif
            data_[lo]  = c[i];
            dists_[lo] = c[i].dist;
            if (size_ < capacity_) ++size_;
            if (lo < cur_) cur_ = lo;
            hint = lo;
        }
    }

    // Mark the current-best candidate as expanded (set MSB), advance cur_ past checked nodes,
    // and return the raw node ID for neighbor expansion.
    inline uint32_t pop() {
        data_[cur_].id |= (1u << 31);
        int pre = cur_;
        while (cur_ < size_ && checked(data_[cur_].id)) ++cur_;
        return rawid(data_[pre].id);
    }
    // True when an unexpanded candidate remains within the ef_ window.
    inline bool has_next() const { return cur_ < size_ && cur_ < ef_; }
};

// Neighbor candidate from coarse seeding: cluster ID + node ID within that cluster.
struct NbrCand { uint32_t cid; uint32_t id; };
// Scored candidate from seeding: (approximate distance, node ID).
struct SeedScore { float score; uint32_t id; };

// Number of cached ADC states. Beam search typically revisits the same few clusters;
// caching 8 states avoids recomputing q_int8/q_sum on every cluster switch.
constexpr int ASYMDIST_SLOTS = 8;

// Cached per-cluster ADC query state.
struct AsymDistSlotMeta {
    uint32_t cid       = UINT32_MAX; // cluster ID this slot is cached for (UINT32_MAX = empty)
    float    q_norm_sq = 0.f;        // ||q_rot||² for this cluster's coordinate frame
    float    q_norm    = 0.f;        // ||q_rot|| (used in Angular score computation)
    int32_t  q_sum     = 0;          // sum of quantized query components (for tier-1 ADC bias correction)
};
static_assert(offsetof(AsymDistSlotMeta, cid)       == 0,  "AsymDistSlotMeta field order changed");
static_assert(offsetof(AsymDistSlotMeta, q_norm_sq) == 4,  "AsymDistSlotMeta field order changed");
static_assert(offsetof(AsymDistSlotMeta, q_norm)    == 8,  "AsymDistSlotMeta field order changed");
static_assert(offsetof(AsymDistSlotMeta, q_sum)     == 12, "AsymDistSlotMeta field order changed");
static_assert(sizeof(AsymDistSlotMeta) == 16, "AsymDistSlotMeta size changed");

// Runtime beam quantization mode for ANN search.
// Selects which per-node distance quantization is used during beam traversal.
// The chosen mode must be encoded in the index at buildMultiTier() time.
// Auto picks the best available: fp16 > sq8 > sq4 > sq2.
enum class BeamMode : uint8_t {
    Auto = 0,  // pick best available (default)
    FP16 = 1,  // fp16 L2² exact beam   — highest accuracy, 2 bytes/dim
    SQ8  = 2,  // SQ8 asymmetric beam   — 2× less bandwidth, L2 + Angular
    SQ4  = 3,  // SQ4 4-bit nibble beam — 4× less bandwidth, L2 + Angular
    SQ2  = 4,  // SQ2 2-bit beam        — 8× less bandwidth, routing_pq_m ≥ 32
    // QCB (quantized-complete beam): traversal uses ONLY RoutingPQ 4-bit neighbor-block distances.
    // No exact fp16 distance, implicit rerank, or fp16 gate inside the beam; the top
    // result_expansion×k pool entries are fp16-reranked once after termination. Opt-in only
    // (never chosen by Auto); needs a RoutingPQ index (without one a one-time stderr warning is printed and
    // the default beam runs). Accuracy is tuned via routing_pq_m.
    // Exceptions to "no exact distance in the beam": (1) online-inserted overflow backlinks are still pushed
    // with exact fp16 (they have no RoutingPQ entry; zero cost on a static index); (2) rerank_sq8 > 0 is NOT
    // gated off for rpq: it still SQ8-rescores and prefilters the pool to rerank_sq8 entries BEFORE the final
    // fp16 rerank, so leave it 0 with rpq.
    RPQ  = 5,
};

struct SearchParameters {
    int   k                = 10;    // number of nearest neighbors to return
    int   ef               = 0;     // beam width (candidates retained in frontier); 0 = auto
    int   max_visits       = 0;     // hard cap on node expansions; 0 = unlimited
    float gamma_enq        = 0.2f;  // enqueue threshold: only enqueue neighbors within gamma_enq × best_dist
    float gamma_term       = 0.4f;  // termination threshold: stop when frontier worst > gamma_term × best_dist
    float k_prime_factor   = -1.0f; // over-fetch factor for candidate pool; -1 = disabled
    int   rerank_factor    = 0;     // fetch rerank_factor × k candidates for exact reranking; 0 = disabled
    int   rerank_n         = 0;     // explicit candidate count for exact reranking (overrides rerank_factor)
    int   refine_mult      = 0;     // multiplier for PQ refinement pass; 0 = disabled
    int   rerank_sq8       = 0;     // candidate count for SQ8 dot-product reranking pass; 0 = disabled
    int   n_cluster_probe  = 4;     // number of clusters to probe for beam seeding
    int   n_probe          = 0;     // total probe count across 2-level centroid search; 0 = use n_cluster_probe
    int   seeds            = 0;     // total initial seed nodes for beam start; 0 = auto
    int   n_cluster_seeds  = 0;     // number of clusters to draw seeds from; 0 = auto
    int   seeds_per_cluster= 0;     // seeds taken from each cluster; 0 = auto
    bool  seed_cap_topk    = false; // if true, cap seeds to k (avoids over-seeding for small k)
    float term_eps         = -1.0f; // early exit threshold for float reranking distance; -1 = disabled
    float term_eps_fp16    = -1.0f; // early exit threshold for fp16 reranking distance; -1 = disabled
    // B3 Phase 2 (2a): SymphonyQG-style implicit rerank. When true (and use_batch && !fp16 beam
    // && raw_flat_ present), the batch beam computes the EXACT fp16 distance of each visited node
    // at pop time, seeds results with it, and skips the post-beam fp16 gather rerank.
    // DEFAULT ON (validated +5-13% iso-recall QPS on SQ4 beam, no regression). Only active on the
    // SQ4/SQ8 batch beam (implicit_active guard) — a no-op for the fp16 beam. Rollback:
    // AF_IMPLICIT_RERANK=0 (SearchConfig) or set false here ⇒ legacy explicit rerank (bit-identical).
    bool  implicit_rerank  = true;
    // Cap on how many members to score per probed cluster (L2 batch mode).
    // 0 = default (use l2_batch_topk: score all members, pick top-N_CLUSTER_SEEDS).
    // > 0 = score only the first cap_cluster_members of each cluster (fast prefix scan).
    // Use during rebuildGraphSelf to avoid O(N^2) scoring when n_probe = K_clusters.
    int   cap_cluster_members = 0;
    // Extra pool capacity beyond ef for fp16 beam: candidates at positions ef..ef+pool_extra are
    // scored during the beam but never expanded, then flushed into results after the beam terminates.
    // Improves recall at near-zero additional cost when missed top-k sit just beyond the ef boundary.
    int   pool_extra       = 0;
    // Adaptive ef for fp16 beam: if the best-seed fp16 L2² after seeding exceeds this threshold,
    // the beam ef is extended to adaptive_ef_extended before the main loop starts.
    // Enables fast ef for easy queries and thorough ef for hard queries.
    // -1.0 = disabled.
    float adaptive_ef_threshold  = -1.0f;
    int   adaptive_ef_extended   = 0;  // extended ef value; 0 = disabled
    // Angular post-beam expansion: number of top candidates whose neighbors are visited
    // after the beam loop to recover nearby points missed by the beam's approximate routing.
    // 0 = use default (200). Only active for angular metric indices.
    int   angular_expand_n = 0;
    // Adaptive n_probe: trim probe_clusters where centroid dist > dist[0] * (1 + ratio).
    // 0.0 = disabled (probe all n_probe clusters). Reduces probe count for easy queries
    // where the nearest cluster is much closer than the rest.
    float adaptive_probe_ratio    = 0.0f;
    // Weighted seed budget: allocate per-cluster seed budget proportionally to proximity.
    // false (default): each cluster gets exactly N_CLUSTER_SEEDS seeds.
    // true: nearer clusters get more seeds; farther get fewer; total unchanged.
    bool  weighted_seed_budget     = false;
    // Pre-filter seed count before fp16 rescoring (fp16 beam only).
    // Keeps the top (ef * presort_seed_mult) seeds by RoutingPQ score before
    // the expensive fp16 L2² rescore pass, reducing rescore bandwidth.
    // 0 = disabled (rescore all seeds). Typical: 8–16 for large np*ncs sets.
    int   presort_seed_mult        = 0;
    // CRINN convergence limit: maximum non-improving beam iterations before early exit.
    // -1 = use default formula max(1, ef * 2/3) (CRINN arXiv:2508.02091, tuned default).
    // >0 = use this value directly. Smaller values trade recall for QPS.
    // Typical sweep: ef/4 (aggressive, -1% recall), ef/3 (moderate), ef/2 (mild, -0.2% recall).
    int   crinn_no_improve_limit   = -1;
    // Within-beam RoutingPQ pre-filter for fp16 beam (beam_rpq_filter_k, brpqk).
    // Pre-scores all M neighbors with RoutingPQ ADC, keeps only top-K for exact fp16 L2² scoring.
    // 0 = disabled (score all M neighbors, default). K < M reduces fp16 bandwidth by (M-K)/M.
    // Note: all M neighbors are marked visited (prevents revisit). High recall cost at M=128.
    int   beam_rpq_filter_k        = 0;
    // Dynamic RPQ gate for fp16 beam (beam_rpq_gate_margin, rpqgm).
    // Per-neighbor: compute RPQ estimate, skip fp16 if rpq_est > (1+gamma_enq+margin)*d_k.
    // Unlike brpqk, gated neighbors are NOT marked visited (can be re-scored via other paths).
    // Gate activates only after k_out candidates are found (d_k is meaningful).
    // -1.0 = disabled (default). 0.0–1.0 = margin; larger = less aggressive, better recall.
    // Typical: 0.3 (safe, ~5-15% QPS gain); 0.1 (aggressive, possible recall cost).
    float beam_rpq_gate_margin     = -1.0f;
    // Seed RPQ gate for fp16 beam (seed_rpq_gate, srg).
    // Sorts primary seeds by RoutingPQ score ascending before fp16 rescore.
    // Tracks the ef-th best fp16 distance seen; gates remaining primary seeds when
    // rpq_score > (1+srg) × ef-th-best. SOAR secondary seeds are always rescored.
    // -1.0 = disabled (default). 0.0–2.0 = gate margin; smaller = more aggressive.
    // Typical: 0.5 (safe, ~5-10% QPS gain); 0.2 (aggressive, possible recall cost).
    float seed_rpq_gate            = -1.0f;
    // Runtime beam quantization mode (see BeamMode enum above).
    // Default Auto picks fp16 if available, then sq8/sq4/sq2 in order.
    BeamMode beam_mode = BeamMode::Auto;
    // fp16 early-exit factor for angular post-beam expansion (fp16_early_exit_factor, feef).
    // When ≥ 0: expansion neighbors are scored with l2_sq_f32_fp16_thresh using
    // (1+feef) × current_dk as the threshold. Neighbors whose partial sum at D/2
    // already exceeds the threshold are pruned, saving ~50% compute on rejected candidates.
    // Sound: no false pruning (partial_sum(0..D/2) > T → full_sum > T since terms ≥ 0).
    // -1.0 = disabled (default). 0.0 = exact threshold (high precision cost); 0.2–0.5 typical.
    float fp16_early_exit_factor   = -1.0f;
    // FINGER triangle-inequality gate for standard fp16 beam path (finger_gate_factor, fgf).
    // For each neighbor u of frontier x, compute lower bound lb = (sqrt(d_qx)-sqrt(d_xu))²
    // using the stored fp16 edge length d_xu. Skip u if lb > fgf * d_k.
    // Sound: triangle inequality guarantees lb ≤ d(q,u)², so lb > threshold implies d(q,u)² > threshold.
    // Requires buildEdgeLens() to have been called during index construction.
    // -1.0 = disabled (default). 0.8–1.2 typical; larger = less aggressive, better recall.
    float finger_gate_factor       = -1.0f;
    // SQ4 prefetch-ahead horizon (sq4_pfah). Number of nodes to prefetch ahead of the current
    // position in the SQ4 beam inner loop. 0 = use default (32). Larger = more DRAM latency
    // hiding but higher TLB/prefetch-buffer pressure. Sweep 16–48 on the target platform.
    int   sq4_pfah                 = 0;
    // Chunked near-neighbor scan with early bound (nbr_chunk) for the standard fp16 beam path.
    // High-degree graphs (e.g. ONNG graft, avg degree ~86) pay a full random-read fp16 scan of
    // every popped node's neighbors. When >0, neighbors are evaluated in graph-storage order in
    // blocks of nbr_chunk; after each block, if the pool is full and the block produced no
    // improvement (no size growth and no worst-distance decrease), the remaining (farther)
    // neighbors are skipped. Skipped neighbors are left UNVISITED so they remain reachable via
    // future frontier expansions — this preserves recall. Prefetch depth is clamped to the chunk.
    // -1 = disabled (default, scores all M neighbors). Typical sweep: 16/24/32/48.
    int   nbr_chunk                = -1;
    // WS-A / A3 scan_tier: partition-scan search mode (no graph beam).
    // > 0 enables scan_tier; the value is BOTH the dynamic-ε top-N capacity and the
    // number of candidates handed to the fp16 exact rerank pass. n_probe controls how
    // many centroid partitions are scanned. -1 = disabled (use the graph beam path).
    int   scan_reorder             = -1;
    // Round-5C prefetch auto-tuner per-query overrides (Glass Optimize() po/pl analog).
    // 0 = fall through to Index::prefetchTune() (if active) then the built-in constexpr
    // default. `sq4_pfah` above is the pre-existing precedent for this pattern.
    // Precedence at every prefetch site: params.*_pfah > prefetch_tune_.* > constexpr.
    // These are hints only — they NEVER change which vector components are read, so
    // recall / result bits are invariant across all values (see optimizePrefetch()).
    int   beam_pfah   = 0;   // fp16 beam neighbor scoring node-ahead   (constexpr default 36)
    int   seed_pfah   = 0;   // beam/scan seeding fp16 rescore node-ahead (constexpr default 16)
    int   sq8_pfah    = 0;   // SQ8 beam node-ahead                     (constexpr default 20)
    int   sq2_pfah    = 0;   // SQ2 beam node-ahead                     (constexpr default 48)
    int   scan_pf_dist= 0;   // scan_tier partition block-ahead (po)    (constexpr default 12)
    int   beam_pl     = 0;   // fp16 beam cachelines/vec SW-prefetched  (0 = full vector, default)
    // beam_mode=RPQ only (never read otherwise): final fp16 rerank pool = result_expansion × k.
    // 0 = default (10). An explicit rerank_n > 0 takes precedence.
    int   result_expansion = 0;
    // B1 (CONTEXT.md D6): seed the beam from the HNSW upper layers instead of centroid probe + cluster scan.
    // Greedy descent from the hnswlib entry point (SQ4 ADC distances), then a level-0 beam from that one
    // node. Active only for an L2 SQ4 batch beam (beam_mode=SQ4) on an index carrying mt_hnsw_upper.bin;
    // otherwise the legacy seeding runs and one warning is printed. n_probe/seeds/cap_* are ignored when on.
    bool  hnsw_seed        = false;
    // D6/B2 stage 1: hop-end SQ4 record prefetch (next frontier + 2nd-best candidate neighbours, adjacency
    // re-prefetch on a mispredicted frontier). Prefetch only; acts only when hnsw_seed is active. Default off.
    bool  pf2hop           = false;
    // D6/B2 stage 2 (opt-in): rank the beam and the upper-layer descent with the meta-less global-scale SQ4U store
    // (1 cache line/eval on D_eff<=128) instead of per-vector-meta SQ4. Acts only when hnsw_seed is active, the
    // index carries a SQ4U store (buildSQ4U / mt_sq4u.bin), finger_gate_factor < 0 and beam_rpq_filter_k == 0;
    // otherwise the default path runs and one warning is printed. Default off.
    bool  sq4u             = false;
    // Per-dim zero-metadata SQ8 (uint8[d_main], 1 cache line/vec on D<=64) VNNI beam for angular FP16 indices.
    bool  perdim_sq8       = false;
};

// Round-5C: memory-only tuned prefetch depths (NO index-format change; held in a
// `mutable` Index member, set by optimizePrefetch()). `active=false` (default) makes
// every prefetch site fall back to its constexpr default — exact rollback to pre-5C.
struct PrefetchTune {
    bool active       = false;
    int  beam_pfah    = 0;   // 0 = leave the constexpr default at that site
    int  seed_pfah    = 0;
    int  sq8_pfah     = 0;
    int  sq4_pfah     = 0;
    int  sq2_pfah     = 0;
    int  scan_pf_dist = 0;
    int  beam_pl      = 0;   // 0 = full vector
};

// Round-5C prefetch-depth resolver — shared by Index.cpp and ScanTier.cpp so every
// prefetch site is a 1-line constant→variable swap (no structural change to the loop).
// Precedence: per-query override > tuned depth (if active) > built-in constexpr default.
inline int af_resolve_pfah(int param_override, int tune_val, bool tune_active, int def) {
    if (param_override > 0) return param_override;
    if (tune_active && tune_val > 0) return tune_val;
    return def;
}

// Options controlling optimizePrefetch()'s grid search + adoption gate.
struct PrefetchTuneOptions {
    int   repeats        = 3;   // measurements per candidate; median QPS is used
    int   stability_runs = 3;   // full-search repeats to confirm the chosen config is stable
    float min_gain       = 0.03f; // adopt only if median QPS ≥ default × (1+min_gain)
    // po (node-ahead) grid, ascending; tie-break prefers the smallest value.
    // Empty → use the built-in {8,12,16,24,32,36,48}.
    std::vector<int> po_grid;
    // pl (cachelines/vec) grid for beam_pl; 0 means "full". Empty → use {0} (pl disabled).
    std::vector<int> pl_grid;
};

// Result of optimizePrefetch(): the adopted config plus diagnostics for honest reporting.
struct PrefetchTuneResult {
    PrefetchTune chosen;
    bool   stable       = false;  // chosen config identical across stability_runs
    double default_qps  = 0.0;    // median QPS with all-default depths
    double chosen_qps   = 0.0;    // median QPS with the chosen config
    std::vector<std::string> log; // human-readable per-axis decisions
};

// Per-query scratch space. Allocated once per thread, reused across queries (capacity preserved).
// term_eps stop rule on the beam pool's own distances: stop when the frontier distance dx exceeds
// (1+eps)*d_k, coeff = 1+eps. Under beam_mode=rpq the pool holds RoutingPQ estimates, which can be <= 0 in
// IP-LUT mode (quantization noise on near-duplicates); there (1+eps)*d_k inverts and an unguarded rule would
// stop at the first node. So for rpq the rule only applies while d_k > 0. Non-rpq: exactly `dx > coeff*d_k`.
inline bool pool_eps_stop(float dx, float coeff, float d_k, bool rpq) {
    return (!rpq || d_k > 0.0f) && dx > coeff * d_k;
}
#define AF_HAS_POOL_EPS_STOP 1   // feature probe for tests

// Per-query counters of the most recent search() on a SearchContext (overwritten every call; 0 on paths that
// do not reach the beam, e.g. scan_tier). Used by the QCB tests; cheap enough to stay always on.
struct SearchStats {
    uint64_t exact_trav   = 0;   // exact fp16 vectors scored from query start up to the end of the beam
    uint64_t exact_rerank = 0;   // exact fp16 vectors scored by the final rerank / expansion stage
    uint64_t visits       = 0;   // nodes expanded by the beam
    uint64_t pool         = 0;   // candidates in `results` when the final rerank pool was selected
    uint64_t hnsw_seed_evals = 0; // B1: SQ4 distances evaluated by the upper-layer descent (0 = path not taken)
    uint64_t pf2hop_hops     = 0; // B2: hops that issued the pf2hop prefetch (0 = flag off / not active)
    uint64_t sq4u_evals      = 0; // B2 stage 2: SQ4U distances evaluated (descent + beam + fallback; 0 = path not taken)
    uint64_t sq4u_beam_evals = 0; // ... of which in the sq4u BEAM block (0 = the beam block did not run)
    uint64_t sq4u_beam_tomb_evals = 0; // tombstoned ids the sq4u beam evaluated (must be 0; only counted when the graph has tombstones)
    uint32_t hnsw_seed_id    = 0;     // B1: node the upper-layer descent ended on (the one level-0 entry); valid when hnsw_seed_evals > 0
    float    hnsw_seed_dist  = 0.f;   // ... and its distance in the active quantizer (SQ4 or SQ4U): lets tests tell which one ranked it
};

// L1D-resident open-addressing hash table for per-query visited tracking.
// Avoids scattered cache misses into large N-bit bitsets during beam traversal;
// callers fall back to `ctx.vis` bitset on fill (`full()`).
struct VisitedHashTable {
    static constexpr uint32_t kEmpty = UINT32_MAX;
    std::vector<uint32_t> table_;
    uint32_t mask_     = 0;
    int      shift_    = 0;
    size_t   count_    = 0;
    size_t   max_load_ = 0;

    static inline bool enabled() {
        static const bool on = []() -> bool {
            const char* s = std::getenv("AF_VIS_HT");
            return !s || std::atoi(s) != 0;
        }();
        return on;
    }

    inline void reset(size_t cap) {
        if (cap < 64) cap = 64;
        // Ensure power of two
        if ((cap & (cap - 1)) != 0) {
            size_t p = 64;
            while (p < cap) p <<= 1;
            cap = p;
        }
        table_.resize(cap);
        std::memset(table_.data(), 0xFF, cap * sizeof(uint32_t));
        mask_     = static_cast<uint32_t>(cap - 1);
        shift_    = 32 - __builtin_ctz(static_cast<unsigned>(cap));
        count_    = 0;
        max_load_ = (cap * 3) / 4;
    }

    inline bool full() const { return count_ >= max_load_; }

    inline bool can_fit(size_t extra) const {
        return count_ < max_load_ && (count_ + extra) < table_.size();
    }

    inline void spill_to_bitset(size_t vis_words, std::vector<uint64_t>& vis,
                                std::vector<uint32_t>& vis_list) const {
        if (vis.size() != vis_words) {
            vis.assign(vis_words, 0ULL);
        } else {
            for (uint32_t id : vis_list) vis[id >> 6] = 0ULL;
        }
        vis_list.clear();
        if (vis_list.capacity() < 16384) vis_list.reserve(16384);
        for (uint32_t id : table_) {
            if (id != kEmpty) {
                vis[id >> 6] |= 1ULL << (id & 63);
                vis_list.push_back(id);
            }
        }
    }

    // Returns true if already visited; otherwise inserts `id` and returns false.
    // Caller must check `!full()` (or trigger spill) before calling on unbounded loops;
    // since cap >= max_load + max_load/3, a single burst after !full() still terminates.
    inline bool check_and_mark(uint32_t id) {
        uint32_t slot = (id * 2654435761u) >> shift_;
        for (;;) {
            const uint32_t v = table_[slot];
            if (v == id) return true;
            if (v == kEmpty) {
                table_[slot] = id;
                ++count_;
                return false;
            }
            slot = (slot + 1u) & mask_;
        }
    }

    inline bool contains(uint32_t id) const {
        uint32_t slot = (id * 2654435761u) >> shift_;
        for (;;) {
            const uint32_t v = table_[slot];
            if (v == id) return true;
            if (v == kEmpty) return false;
            slot = (slot + 1u) & mask_;
        }
    }
};

struct SearchContext {
    SearchStats stats;
    // Query vector buffers
    std::vector<float>  q_normalized;        // L2-normalized query (Angular metric)
    std::vector<float>  q_padded;            // query zero-padded to rotation dimension
    std::vector<float>  q_rot;               // query after SRHT rotation
    std::vector<float>  q_res;               // query residual w.r.t. assigned centroid
    std::vector<float>  q_res_init;          // initial residual (before iterative refinement)

    // Tier-1 asymmetric distance (ADC) state
    AsymDistQueryState  adc;                 // active ADC state: int8 query + q_sum for tier-1_adc
    std::vector<float>  q_norm_lut;          // rotated query for LUT-mode routing (separate path)
    std::vector<float>  q_padded_lut;        // padded query for LUT routing
    std::vector<float>  q_rot_lut;           // rotated query for LUT routing
    std::vector<float>  routing_pq_ip_scratch; // float IP table scratch [M*K] for RoutingPQ
    std::vector<float>  q_bapq;              // BAPQ-permuted query for RoutingPQ LUT (empty = disabled)
    std::vector<float>  q_saq;               // SAQ per-subspace rotated query for RoutingPQ LUT (empty = disabled)

    // Tier-2 PQ lookup tables
    std::vector<float>  t2_lut;              // tier-2 PQ LUT for the probe cluster
    std::vector<float>  t2_lut_probe;        // tier-2 PQ LUT for the seeding cluster (may differ)
    std::vector<float>  global_lut;          // global PQ LUT (dist-mode, no per-neighbor norm)

    // RoutingPQ batch routing
    RoutingPQLUT        batch_lut;           // uint8 vpshufb LUT for the current query
    std::vector<float>  batch_ip;            // float IP scores output from gpq4_batch_ip [16]

    // Cached ADC states for recently visited clusters (avoids recompute on cluster switch)
    std::vector<int8_t> adc_int8;                               // int8 query per slot [SLOTS × D]
    std::array<AsymDistSlotMeta, ASYMDIST_SLOTS> adc_meta;      // metadata for each cached slot

    // SQ8 routing
    std::vector<int8_t> q_sq8;              // SQ8-quantized query for dot-product routing
    std::vector<int8_t> q_sq4u;             // SQ4U half-step query: [2*sq4u_stride_ permuted][sq4u_dim natural]
    std::vector<float>  q_sq4u_proj;        // projected float query when SQ4U uses PCA+SRHT projection
    std::vector<float>  q_vperm;            // variance-permuted query for progressive early-exit FP16 rerank
    std::vector<SearchResult> final_results; // reusable output scratch for zero-alloc searchBatchFlat
    // Test hook (nullptr in production): when set, every distance the sq4u BEAM computes is appended as (id, dist).
    std::vector<std::pair<uint32_t, float>>* sq4u_trace = nullptr;
    std::vector<uint8_t>                     q_u8;

    // BQ beam routing
    std::vector<uint64_t> q_global_sign;    // packed SRHT full-vector sign bits (D/64 words)
    float                 q_bq_norm = 0.f; // ||q_rot|| for norm-compensated L2 BQ distance
    // sign+mag interleaved encoding of q_rot for signDist (SymphonyQG co-located search).
    // Layout: [sign₀, mag₀, sign₁, mag₁, …] — words*2 uint64_t. Built when neighbor
    // codes are available; empty otherwise (signDist path is skipped).
    std::vector<uint64_t> q_sign_mag;

    // Beam search state
    BeamPool            lp;                  // sorted candidate frontier (ef-bounded)
    std::vector<std::pair<float,uint32_t>> results; // final result buffer [(dist, id)]
    std::vector<float>  block_ip;            // per-block IP scores from batch routing

    // Seeding buffers
    std::vector<NbrCand>    nbr_buf;         // neighbor candidates from coarse seeding
    std::vector<SeedScore>  scored;          // scored candidates before beam start
    std::vector<uint64_t>   scan_acc;        // packed (uint32_t score << 32) | uint32_t id for ScanTier
    int32_t                 scan_eps_q32{0x7FFFFFFF};
    std::vector<int32_t>    scan_cid_bias;   // [K] per-cluster quantized centroid bias for residual RPQ
    std::vector<uint32_t>   probe_clusters;  // cluster IDs to probe
    std::vector<float>      probe_dists;     // centroid distances parallel to probe_clusters
    std::vector<SeedScore>  clus_buf;        // cluster-level scores for seeding
    // Visited-set
    std::vector<uint64_t>   vis;             // bitset visited array (1 bit per node)
    std::vector<uint32_t>   vis_list;        // dirty node IDs — lazy-clear instead of full memset per query
    VisitedHashTable        vis_ht;          // L1D-resident open-addressing visited table (optional fast path)
    std::atomic<uint64_t>   epoch{0};        // monotonically increasing query epoch
};

// Thread-safe pool of SearchContext objects.
// Threads acquire a context before a query and release it after — reusing allocations across queries.
// All contexts are owned by the pool (deleted in the destructor).
class SearchContextPool {
public:
    SearchContextPool() = default;
    SearchContextPool(const SearchContextPool&) = delete;
    SearchContextPool& operator=(const SearchContextPool&) = delete;
    SearchContextPool(SearchContextPool&&) = delete;
    SearchContextPool& operator=(SearchContextPool&&) = delete;
    ~SearchContextPool() { for (auto* c : all_) delete c; }
    SearchContext* acquire() {
        std::lock_guard<std::mutex> g(m_);
        if (free_.empty()) {
            auto owned = std::make_unique<SearchContext>();
            all_.push_back(owned.get());
            return owned.release();
        }
        auto* c = free_.back(); free_.pop_back(); return c;
    }
    void release(SearchContext* c) {
        std::lock_guard<std::mutex> g(m_);
        free_.push_back(c);
    }
private:
    std::mutex m_;
    std::vector<SearchContext*> free_;
    std::vector<SearchContext*> all_;
};

// RAII acquire/release — acquires a context on construction, returns it on destruction.
struct SearchContextGuard {
    SearchContextPool& pool; SearchContext* ctx;
    explicit SearchContextGuard(SearchContextPool& p) : pool(p), ctx(p.acquire()) {}
    ~SearchContextGuard() { pool.release(ctx); }
    SearchContextGuard(const SearchContextGuard&) = delete;
    SearchContextGuard& operator=(const SearchContextGuard&) = delete;
    SearchContextGuard(SearchContextGuard&&) = delete;
    SearchContextGuard& operator=(SearchContextGuard&&) = delete;
    SearchContext& operator*()  { return *ctx; }
    SearchContext* operator->() { return ctx; }
};

} // namespace ArcFlare
