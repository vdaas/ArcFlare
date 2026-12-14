// include/arcflare/SearchContext.hpp
// Per-query scratch space and thread-safe pool for ArcFlare beam search.
//
// SearchContext holds all temporary buffers needed for a single query: rotated query vectors,
// PQ lookup tables, visited-set, beam pool, and result buffers. Buffers are allocated on first use
// and retained for reuse across queries (capacity preserved).
//
// SearchContextPool: mutex-guarded free list; threads call acquire()/release() to borrow contexts.
// SearchContextGuard: RAII wrapper that automatically returns the context on scope exit.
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
    int capacity_ = 0;   // allocated capacity (== ef_)

    // MSB mask: strips the checked bit to recover the true node ID.
    static constexpr uint32_t kMask = 0x7fffffffu;
    static inline uint32_t rawid(uint32_t id)   { return id & kMask; }
    static inline bool      checked(uint32_t id){ return (id >> 31) & 1u; }

    // Reset for a new query with beam width ef.
    void reset(int ef) {
        if (ef < 0) ef = 0;
        ef_ = ef;
        capacity_ = ef;
        size_ = cur_ = 0;
        const size_t need_d = static_cast<size_t>(capacity_) + 1;
        const size_t need_f = static_cast<size_t>(capacity_) + 17;
        if (data_.size() < need_d) data_.resize(need_d);
        if (dists_.size() < need_f) dists_.resize(need_f, std::numeric_limits<float>::infinity());
    }

    // Position of first element > dist (= count of elements <= dist).
    inline int find_bsearch(float dist) const {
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
        for (int i = 0; i < 8; ++i) {
            if (size_ == capacity_ && c[i].dist >= data_[size_ - 1].dist) break;
            int lo = hint, hi = size_;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                const bool gt = dists_[mid] > c[i].dist;
                hi = gt ? mid : hi;
                lo = gt ? lo : mid + 1;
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

// Scored candidate from seeding: (approximate distance, node ID).
struct SeedScore { float score; uint32_t id; };

// Runtime beam quantization mode for ANN search.
// Auto picks SQ4U if sq4u is active/loaded and not forced to FP16, otherwise FP16.
enum class BeamMode : uint8_t {
    Auto = 0,  // pick best available (default)
    FP16 = 1,  // fp16 L2² / perdim_sq8 exact beam
    SQ4U = 2,  // meta-less global-scale 4-bit beam (SQ4U)
};

struct SearchParameters {
    int   k                   = 10;    // number of nearest neighbors to return
    int   ef                  = 0;     // beam width (candidates retained in frontier); 0 = auto
    int   max_visits          = 0;     // hard cap on node expansions; 0 = unlimited
    int   rerank_factor       = 0;     // fetch rerank_factor × k candidates for exact reranking; 0 = disabled
    int   rerank_n            = 0;     // explicit candidate count for exact reranking (overrides rerank_factor)
    int   n_cluster_probe     = 4;     // number of clusters to probe for beam seeding
    int   n_probe             = 0;     // total probe count across 2-level centroid search; 0 = use n_cluster_probe
    int   seeds               = 0;     // total initial seed nodes for beam start; 0 = auto
    int   n_cluster_seeds     = 0;     // number of clusters to draw seeds from; 0 = auto
    float term_eps            = -1.0f; // early exit threshold for beam distance; -1 = disabled
    int   cap_cluster_members = 0;     // cap members scored per probed cluster (0 = score all)
    float adaptive_probe_ratio = 0.0f; // trim probe_clusters where centroid dist > dist[0] * (1 + ratio)
    int   presort_seed_mult   = 0;     // keep top (ef * presort_seed_mult) seeds before fp16 rescore; 0 = off
    BeamMode beam_mode        = BeamMode::Auto;
    int   scan_reorder        = -1;    // >0 enables scan_tier partition-scan with candidate cap scan_reorder
    bool  hnsw_seed           = false; // seed beam from HNSW upper layers instead of centroid probe
    bool  pf2hop              = false; // hop-end prefetch when hnsw_seed is active
    bool  sq4u                = false; // rank beam and upper layers using SQ4U store
    bool  perdim_sq8          = false; // per-dim zero-metadata SQ8 VNNI beam for angular FP16 indices
};

// Per-query scratch space. Allocated once per thread, reused across queries (capacity preserved).
// term_eps stop rule on the beam pool's own distances: stop when the frontier distance dx exceeds
// (1+eps)*d_k, coeff = 1+eps. For inner-product scores d_k can be <= 0, so guard with d_k > 0.
inline bool pool_eps_stop(float dx, float coeff, float d_k, bool nonpos_guard) {
    return (!nonpos_guard || d_k > 0.0f) && dx > coeff * d_k;
}

// Per-query counters of the most recent search() on a SearchContext (overwritten every call; 0 on paths that
// do not reach the beam, e.g. scan_tier).
struct SearchStats {
    uint64_t exact_trav   = 0;   // exact fp16 vectors scored from query start up to the end of the beam
    uint64_t exact_rerank = 0;   // exact fp16 vectors scored by the final rerank / expansion stage
    uint64_t visits       = 0;   // nodes expanded by the beam
    uint64_t pool         = 0;   // candidates in `results` when the final rerank pool was selected
    uint64_t hnsw_seed_evals = 0; // distances evaluated by the upper-layer descent (0 = path not taken)
    uint64_t pf2hop_hops     = 0; // hops that issued the pf2hop prefetch (0 = flag off / not active)
    uint64_t sq4u_evals      = 0; // SQ4U distances evaluated (descent + beam + fallback; 0 = path not taken)
    uint64_t sq4u_beam_evals = 0; // ... of which in the sq4u BEAM block (0 = the beam block did not run)
    uint64_t sq4u_beam_tomb_evals = 0; // tombstoned ids the sq4u beam evaluated
    uint32_t hnsw_seed_id    = 0;     // node the upper-layer descent ended on; valid when hnsw_seed_evals > 0
    float    hnsw_seed_dist  = 0.f;   // ... and its distance in the active quantizer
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

    static constexpr bool enabled() { return true; }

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

    // RoutingPQ lookup/query scratch
    std::vector<float>  routing_pq_ip_scratch; // float IP table scratch [M*K] for RoutingPQ
    std::vector<float>  q_bapq;              // BAPQ-permuted query for RoutingPQ LUT (empty = disabled)
    std::vector<float>  q_saq;               // SAQ per-subspace rotated query for RoutingPQ LUT (empty = disabled)

    // RoutingPQ batch routing
    RoutingPQLUT        batch_lut;           // uint8 vpshufb LUT for the current query
    std::vector<float>  batch_ip;            // float IP scores output from gpq4_batch_ip [16]

    // SQ4U / exact u8 query buffers
    std::vector<int8_t> q_sq4u;             // SQ4U half-step query: [2*sq4u_stride_ permuted][sq4u_dim natural]
    std::vector<float>  q_sq4u_proj;        // projected float query when SQ4U uses PCA+SRHT projection
    std::vector<SearchResult> final_results; // reusable output scratch for zero-alloc searchBatchFlat
    // Test hook (nullptr in production): when set, every distance the sq4u BEAM computes is appended as (id, dist).
    std::vector<std::pair<uint32_t, float>>* sq4u_trace = nullptr;
    std::vector<uint8_t>                     q_u8;

    // Beam search state
    BeamPool            lp;                  // sorted candidate frontier (ef-bounded)
    std::vector<std::pair<float,uint32_t>> results; // final result buffer [(dist, id)]

    // Seeding buffers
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
