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
#include <bit>
#include <vector>
#include <mutex>
#include <memory>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <limits>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#include <utility>
#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/Compiler.hpp"
#include "arcflare/Filter.hpp"
#include "arcflare/BeamSearcher.hpp" // ArcFlare::SearchResult
#include "arcflare/RoutingPQ.hpp"    // ArcFlare::RoutingPQLUT
#include "arcflare/SIMDUtils.hpp"

namespace ArcFlare {

// Pure-SoA 64B-aligned ef-bounded sorted-array beam frontier (ascending by distance).
// The "checked" bit (MSB of id) marks nodes that have been expanded (popped) —
// avoids a separate visited set just for the frontier.
// cur_ tracks the leftmost unchecked node for O(1) pop of the next candidate.
struct BeamPool {
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> ids_;
    std::vector<float, AlignedAlloc<float, 64>> dists_;
    int size_ = 0;     // current number of candidates
    int cur_ = 0;      // index of next candidate to pop
    int ef_ = 0;       // beam width (max candidates retained)
    int capacity_ = 0; // allocated capacity (max(ef_, cap))

    // MSB mask: strips the checked bit to recover the true node ID.
    static constexpr uint32_t kMask = 0x7fffffffu;
    static inline uint32_t rawid(uint32_t id) { return id & kMask; }
    static inline bool checked(uint32_t id) { return (id >> 31) & 1u; }

    // Reset for a new query with beam width ef (and optional larger capacity for rerank_n > ef).
    void reset(int ef) { reset(ef, ef); }
    void reset(int ef, int cap) {
        if (ef < 1) ef = 1;
        ef_ = ef;
        capacity_ = std::max(ef_, cap);
        size_ = cur_ = 0;
        const size_t need_i = static_cast<size_t>(capacity_) + 17;
        const size_t need_f = ((static_cast<size_t>(capacity_) + 15u) & ~size_t(15)) + 16u;
        if (ids_.size() < need_i) ids_.resize(need_i);
        if (dists_.size() < need_f) dists_.resize(need_f, std::numeric_limits<float>::infinity());
#if defined(__AVX512F__) || defined(__AVX2__)
        constexpr float inf = std::numeric_limits<float>::infinity();
        const size_t fill_n = std::min<size_t>(need_f, 128u);
#if defined(__AVX512F__)
        {
            const __m512 vinf = _mm512_set1_ps(inf);
            for (size_t i = 0; i < fill_n; i += 16) {
                _mm512_store_ps(&dists_[i], vinf);
            }
        }
#else
        {
            const __m256 vinf = _mm256_set1_ps(inf);
            for (size_t i = 0; i < fill_n; i += 8) {
                _mm256_store_ps(&dists_[i], vinf);
            }
        }
#endif
#endif
    }

    // Position of first element > dist (= count of elements <= dist).
    inline int find_bsearch(float dist) const {
        AF_ASSUME(size_ >= 0 && size_ <= capacity_);
        const int sz = size_;
        const float* __restrict__ dp = AF_ASSUME_ALIGNED(dists_.data(), 64);
#if defined(__AVX512F__)
        const __m512 vd = _mm512_set1_ps(dist);
        auto cnt16 = [&](int off) __attribute__((always_inline)) -> uint64_t {
            return static_cast<uint64_t>(_mm512_cmp_ps_mask(_mm512_load_ps(dp + off), vd, _CMP_LE_OQ));
        };
        if (sz <= 128) {
            int cnt;
            if (sz <= 16) {
                cnt = std::popcount(static_cast<unsigned>(cnt16(0)));
            } else if (sz <= 32) {
                cnt = std::popcount(static_cast<unsigned>(cnt16(0) | (cnt16(16) << 16)));
            } else if (sz <= 64) {
                cnt = std::popcount(cnt16(0) | (cnt16(16) << 16) | (cnt16(32) << 32) | (cnt16(48) << 48));
            } else if (sz <= 96) {
                cnt = std::popcount(cnt16(0) | (cnt16(16) << 16) | (cnt16(32) << 32) | (cnt16(48) << 48)) +
                      std::popcount(static_cast<unsigned>(cnt16(64) | (cnt16(80) << 16)));
            } else {
                cnt = std::popcount(cnt16(0) | (cnt16(16) << 16) | (cnt16(32) << 32) | (cnt16(48) << 48)) +
                      std::popcount(cnt16(64) | (cnt16(80) << 16) | (cnt16(96) << 32) | (cnt16(112) << 48));
            }
            return std::min(cnt, sz);
        }
        int lo = 0, hi = sz;
        while (hi - lo > 64) {
            const int mid = (lo + hi) >> 1;
            const int m = -static_cast<int>(dp[mid] > dist);
            hi = (mid & m) | (hi & ~m);
            lo = (lo & m) | ((mid + 1) & ~m);
        }
        const int base = std::min(lo, sz - 64);
        const uint64_t m64 =
            static_cast<uint64_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(dp + base), vd, _CMP_LE_OQ)) |
            (static_cast<uint64_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(dp + base + 16), vd, _CMP_LE_OQ)) << 16) |
            (static_cast<uint64_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(dp + base + 32), vd, _CMP_LE_OQ)) << 32) |
            (static_cast<uint64_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(dp + base + 48), vd, _CMP_LE_OQ)) << 48);
        return base + std::popcount(m64);
#elif defined(__AVX2__)
        const __m256 vd = _mm256_set1_ps(dist);
        auto m8 = [&](int off) __attribute__((always_inline)) -> uint32_t {
            return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(dp + off), vd, _CMP_LE_OQ)));
        };
        if (sz <= 32) {
            const uint32_t m32 = m8(0) | ((sz > 8) ? (m8(8) << 8) : 0u) | ((sz > 16) ? (m8(16) << 16) : 0u) |
                                 ((sz > 24) ? (m8(24) << 24) : 0u);
            return std::min(std::popcount(m32), sz);
        }
        if (sz <= 128) {
            int base = 0;
            if (sz > 64 && dist >= dp[64]) base = 64;
            if (base + 32 < sz && dist >= dp[base + 32]) base += 32;
            const uint32_t m32 = m8(base) | (m8(base + 8) << 8) | (m8(base + 16) << 16) | (m8(base + 24) << 24);
            return std::min(base + std::popcount(m32), sz);
        }
        int lo = 0, hi = sz;
        while (hi - lo > 32) {
            const int mid = (lo + hi) >> 1;
            const int m = -static_cast<int>(dp[mid] > dist);
            hi = (mid & m) | (hi & ~m);
            lo = (lo & m) | ((mid + 1) & ~m);
        }
        const int base = std::min(lo, sz - 32);
        auto m8u = [&](int off) __attribute__((always_inline)) -> uint32_t {
            return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(dp + off), vd, _CMP_LE_OQ)));
        };
        const uint32_t m32 = m8u(base) | (m8u(base + 8) << 8) | (m8u(base + 16) << 16) | (m8u(base + 24) << 24);
        return base + std::popcount(m32);
#else
        int lo = 0, hi = sz;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            const int m = -static_cast<int>(dp[mid] > dist);
            hi = (mid & m) | (hi & ~m);
            lo = (lo & m) | ((mid + 1) & ~m);
        }
        return lo;
#endif
    }

    static inline __attribute__((always_inline)) void shift_right1(uint32_t* __restrict__ ids_p,
                                                                   float* __restrict__ dists_p, int lo,
                                                                   int n) noexcept {
        AF_ASSUME(n >= 0 && lo >= 0);
#if defined(__AVX512F__)
        int i = lo + n;
        for (; i - lo >= 16; i -= 16) {
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(&ids_p[i - 15]),
                                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&ids_p[i - 16])));
            _mm512_storeu_ps(&dists_p[i - 15], _mm512_loadu_ps(&dists_p[i - 16]));
        }
        const int rem = i - lo;
        if (rem > 0) {
            const __mmask16 km = static_cast<__mmask16>((1u << rem) - 1u);
            _mm512_mask_storeu_epi32(&ids_p[lo + 1], km, _mm512_maskz_loadu_epi32(km, &ids_p[lo]));
            _mm512_mask_storeu_ps(&dists_p[lo + 1], km, _mm512_maskz_loadu_ps(km, &dists_p[lo]));
        }
#elif defined(__AVX2__)
        if (n >= 8) {
            const __m256i v_head_i = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids_p[lo]));
            const __m256 v_head_f = _mm256_loadu_ps(&dists_p[lo]);
            int i = lo + n;
            while (i - lo > 8) {
                i -= 8;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&ids_p[i + 1]),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids_p[i])));
                _mm256_storeu_ps(&dists_p[i + 1], _mm256_loadu_ps(&dists_p[i]));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&ids_p[lo + 1]), v_head_i);
            _mm256_storeu_ps(&dists_p[lo + 1], v_head_f);
            return;
        }
        if (n >= 4) {
            const __m128i v_head_i = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&ids_p[lo]));
            const __m128 v_head_f = _mm_loadu_ps(&dists_p[lo]);
            if (n > 4) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(&ids_p[lo + n - 3]),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(&ids_p[lo + n - 4])));
                _mm_storeu_ps(&dists_p[lo + n - 3], _mm_loadu_ps(&dists_p[lo + n - 4]));
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(&ids_p[lo + 1]), v_head_i);
            _mm_storeu_ps(&dists_p[lo + 1], v_head_f);
            return;
        }
        for (int i = lo + n; i > lo; --i) {
            ids_p[i] = ids_p[i - 1];
            dists_p[i] = dists_p[i - 1];
        }
#else
        std::memmove(&ids_p[lo + 1], &ids_p[lo], static_cast<size_t>(n) * sizeof(uint32_t));
        std::memmove(&dists_p[lo + 1], &dists_p[lo], static_cast<size_t>(n) * sizeof(float));
#endif
    }

    // Insert candidate (u, dist). Returns false if dist >= worst candidate and pool is full.
    inline bool insert(uint32_t u, float dist) {
        if (size_ == capacity_ && dist >= dists_[size_ - 1]) return false;
        const int lo = find_bsearch(dist);
        const int n = (size_ == capacity_ ? size_ - 1 : size_) - lo;
        shift_right1(ids_.data(), dists_.data(), lo, n);
        ids_[lo] = u;
        dists_[lo] = dist;
        if (size_ < capacity_) ++size_;
        if (lo < cur_) cur_ = lo;
        return true;
    }

    inline void insert8_sorted_unchecked(const uint32_t* __restrict__ ids, const float* __restrict__ dists) {
        struct Cand {
            uint32_t id;
            float dist;
        };
        Cand c[8];
        for (int i = 0; i < 8; ++i) c[i] = {ids[i], dists[i]};
#define INS8_CMP(a, b)                                                                                                 \
    do {                                                                                                               \
        if (c[a].dist > c[b].dist) {                                                                                   \
            Cand _t = c[a];                                                                                            \
            c[a] = c[b];                                                                                               \
            c[b] = _t;                                                                                                 \
        }                                                                                                              \
    } while (0)
        INS8_CMP(0, 1);
        INS8_CMP(2, 3);
        INS8_CMP(4, 5);
        INS8_CMP(6, 7);
        INS8_CMP(0, 2);
        INS8_CMP(1, 3);
        INS8_CMP(4, 6);
        INS8_CMP(5, 7);
        INS8_CMP(1, 2);
        INS8_CMP(5, 6);
        INS8_CMP(0, 4);
        INS8_CMP(1, 5);
        INS8_CMP(2, 6);
        INS8_CMP(3, 7);
        INS8_CMP(2, 4);
        INS8_CMP(3, 5);
        INS8_CMP(1, 2);
        INS8_CMP(3, 4);
        INS8_CMP(5, 6);
#undef INS8_CMP
        uint32_t* __restrict__ ids_p = AF_ASSUME_ALIGNED(ids_.data(), 64);
        float* __restrict__ dists_p = AF_ASSUME_ALIGNED(dists_.data(), 64);
        int sz = size_;
        const int cap = capacity_;
        int cur = cur_;
        int hint = 0;
        for (int i = 0; i < 8; ++i) {
            const float d = c[i].dist;
            if (sz == cap && d >= dists_p[sz - 1]) break;
            int lo = hint, hi = sz;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                const int m = -static_cast<int>(dists_p[mid] > d);
                hi = (mid & m) | (hi & ~m);
                lo = (lo & m) | ((mid + 1) & ~m);
            }
            const int n = (sz == cap ? sz - 1 : sz) - lo;
            shift_right1(ids_p, dists_p, lo, n);
            ids_p[lo] = c[i].id;
            dists_p[lo] = d;
            if (sz < cap) ++sz;
            if (lo < cur) cur = lo;
            hint = lo;
        }
        size_ = sz;
        cur_ = cur;
    }

    // Batch-insert 8 candidates. Fast-rejects or fast-paths <=3 survivors without sorting;
    // otherwise sorts with Batcher's 19-comparator network and inserts with a lower-bound hint.
    inline void insert8(const uint32_t* __restrict__ ids, const float* __restrict__ dists) {
        if (size_ == capacity_) {
            const float w = dists_[size_ - 1];
#if defined(__AVX__)
            int mask = af_cmplt_mask8(_mm256_loadu_ps(dists), _mm256_set1_ps(w));
#else
            int mask = 0;
            for (int i = 0; i < 8; ++i)
                if (dists[i] < w) mask |= (1 << i);
#endif
            if (!mask) return;
            if (std::popcount(static_cast<unsigned>(mask)) <= 3) {
                while (mask) {
                    const int idx = std::countr_zero(static_cast<unsigned>(mask));
                    mask &= mask - 1;
                    insert(ids[idx], dists[idx]);
                }
                return;
            }
        }
        insert8_sorted_unchecked(ids, dists);
    }

    // Mark the current-best candidate as expanded (set MSB), advance cur_ past checked nodes,
    // and return the raw node ID for neighbor expansion.
    inline uint32_t pop() {
        ids_[cur_] |= (1u << 31);
        const int pre = cur_;
        while (cur_ < size_ && checked(ids_[cur_])) ++cur_;
        return rawid(ids_[pre]);
    }
    // True when an unexpanded candidate remains within the ef_ window.
    inline bool has_next() const { return cur_ < size_ && cur_ < ef_; }

    // Return the raw node ID of the next unexpanded candidate at or after `start`, or -1.
    inline int64_t next_unchecked_after(int start) const {
        for (int p = start; p < size_ && p < ef_; ++p) {
            if (!checked(ids_[p])) return static_cast<int64_t>(rawid(ids_[p]));
        }
        return -1;
    }
};

// Pure-SoA 64B-aligned ef-bounded sorted-array beam frontier for exact int32_t distances (e.g. Hamming).
struct IntBeamPool {
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> ids_;
    std::vector<int32_t, AlignedAlloc<int32_t, 64>> dists_;
    int size_ = 0;
    int cur_ = 0;
    int ef_ = 0;
    int capacity_ = 0;

    static constexpr uint32_t kMask = 0x7fffffffu;
    static inline uint32_t rawid(uint32_t id) { return id & kMask; }
    static inline bool checked(uint32_t id) { return (id >> 31) & 1u; }

    void reset(int ef) { reset(ef, ef); }
    void reset(int ef, int cap) {
        if (ef < 1) ef = 1;
        ef_ = ef;
        capacity_ = std::max(ef_, cap);
        size_ = cur_ = 0;
        const size_t need_i = static_cast<size_t>(capacity_) + 17;
        const size_t need_d = ((static_cast<size_t>(capacity_) + 15u) & ~size_t(15)) + 16u;
        if (ids_.size() < need_i) ids_.resize(need_i);
        constexpr int32_t inf = std::numeric_limits<int32_t>::max();
        if (dists_.size() < need_d) dists_.resize(need_d, inf);
        const size_t fill_n = std::min<size_t>(need_d, 128u);
#if defined(__AVX512F__)
        {
            const __m512i vinf = _mm512_set1_epi32(inf);
            for (size_t i = 0; i < fill_n; i += 16) {
                _mm512_store_si512(reinterpret_cast<__m512i*>(&dists_[i]), vinf);
            }
        }
#elif defined(__AVX2__)
        {
            const __m256i vinf = _mm256_set1_epi32(inf);
            for (size_t i = 0; i < fill_n; i += 8) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(&dists_[i]), vinf);
            }
        }
#else
        std::fill_n(dists_.data(), fill_n, inf);
#endif
    }

    inline int find_bsearch(int32_t dist) const {
        AF_ASSUME(size_ >= 0 && size_ <= capacity_);
        const int sz = size_;
        const int32_t* __restrict__ dp = AF_ASSUME_ALIGNED(dists_.data(), 64);
#if defined(__AVX512F__)
        const __m512i vd = _mm512_set1_epi32(dist);
        auto cnt16 = [&](int off) __attribute__((always_inline)) -> uint64_t {
            return static_cast<uint64_t>(_mm512_cmp_epi32_mask(
                _mm512_load_si512(reinterpret_cast<const __m512i*>(dp + off)), vd, _MM_CMPINT_LE));
        };
        if (sz <= 128) {
            int cnt;
            if (sz <= 16) {
                cnt = std::popcount(static_cast<unsigned>(cnt16(0)));
            } else if (sz <= 32) {
                cnt = std::popcount(static_cast<unsigned>(cnt16(0) | (cnt16(16) << 16)));
            } else if (sz <= 64) {
                cnt = std::popcount(cnt16(0) | (cnt16(16) << 16) | (cnt16(32) << 32) | (cnt16(48) << 48));
            } else if (sz <= 96) {
                cnt = std::popcount(cnt16(0) | (cnt16(16) << 16) | (cnt16(32) << 32) | (cnt16(48) << 48)) +
                      std::popcount(static_cast<unsigned>(cnt16(64) | (cnt16(80) << 16)));
            } else {
                cnt = std::popcount(cnt16(0) | (cnt16(16) << 16) | (cnt16(32) << 32) | (cnt16(48) << 48)) +
                      std::popcount(cnt16(64) | (cnt16(80) << 16) | (cnt16(96) << 32) | (cnt16(112) << 48));
            }
            return std::min(cnt, sz);
        }
        int lo = 0, hi = sz;
        while (hi - lo > 32) {
            const int mid = (lo + hi) >> 1;
            const int m = -static_cast<int>(dp[mid] > dist);
            hi = (mid & m) | (hi & ~m);
            lo = (lo & m) | ((mid + 1) & ~m);
        }
        const int base = std::min(lo, sz - 32);
        const uint32_t m32 =
            static_cast<uint32_t>(_mm512_cmp_epi32_mask(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp + base)),
                                                        vd, _MM_CMPINT_LE)) |
            (static_cast<uint32_t>(_mm512_cmp_epi32_mask(
                 _mm512_loadu_si512(reinterpret_cast<const __m512i*>(dp + base + 16)), vd, _MM_CMPINT_LE))
             << 16);
        return base + std::popcount(m32);
#elif defined(__AVX2__)
        const __m256i vd = _mm256_set1_epi32(dist);
        auto cnt8 = [&](int off) __attribute__((always_inline)) -> uint64_t {
            const __m256i gt = _mm256_cmpgt_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(dp + off)), vd);
            return static_cast<uint64_t>(~static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(gt))) & 0xFFu);
        };
        if (sz <= 64) {
            uint64_t mask;
            if (sz <= 8) {
                mask = cnt8(0);
            } else if (sz <= 16) {
                mask = cnt8(0) | (cnt8(8) << 8);
            } else if (sz <= 32) {
                mask = cnt8(0) | (cnt8(8) << 8) | (cnt8(16) << 16) | (cnt8(24) << 24);
            } else {
                mask = cnt8(0) | (cnt8(8) << 8) | (cnt8(16) << 16) | (cnt8(24) << 24) | (cnt8(32) << 32) |
                       (cnt8(40) << 40) | (cnt8(48) << 48) | (cnt8(56) << 56);
            }
            const int cnt = std::popcount(mask);
            return std::min(cnt, sz);
        }
        int lo = 0, hi = sz;
        while (hi - lo > 32) {
            const int mid = (lo + hi) >> 1;
            const int m = -static_cast<int>(dp[mid] > dist);
            hi = (mid & m) | (hi & ~m);
            lo = (lo & m) | ((mid + 1) & ~m);
        }
        const int base = std::min(lo, sz - 32);
        auto m8u = [&](int off) __attribute__((always_inline)) -> uint32_t {
            const __m256i gt = _mm256_cmpgt_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dp + off)), vd);
            return ~static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(gt))) & 0xFFu;
        };
        const uint32_t m32 = m8u(base) | (m8u(base + 8) << 8) | (m8u(base + 16) << 16) | (m8u(base + 24) << 24);
        return base + std::popcount(m32);
#else
        int lo = 0, hi = sz;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            const int m = -static_cast<int>(dp[mid] > dist);
            hi = (mid & m) | (hi & ~m);
            lo = (lo & m) | ((mid + 1) & ~m);
        }
        return lo;
#endif
    }

    static inline __attribute__((always_inline)) void shift_right1(uint32_t* __restrict__ ids_p,
                                                                   int32_t* __restrict__ dists_p, int lo,
                                                                   int n) noexcept {
        AF_ASSUME(n >= 0 && lo >= 0);
#if defined(__AVX512F__)
        int i = lo + n;
        for (; i - lo >= 16; i -= 16) {
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(&ids_p[i - 15]),
                                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&ids_p[i - 16])));
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(&dists_p[i - 15]),
                                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(&dists_p[i - 16])));
        }
        const int rem = i - lo;
        if (rem > 0) {
            const __mmask16 km = static_cast<__mmask16>((1u << rem) - 1u);
            _mm512_mask_storeu_epi32(&ids_p[lo + 1], km, _mm512_maskz_loadu_epi32(km, &ids_p[lo]));
            _mm512_mask_storeu_epi32(&dists_p[lo + 1], km, _mm512_maskz_loadu_epi32(km, &dists_p[lo]));
        }
#elif defined(__AVX2__)
        if (n >= 8) {
            const __m256i v_head_i = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids_p[lo]));
            const __m256i v_head_d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&dists_p[lo]));
            int i = lo + n;
            while (i - lo > 8) {
                i -= 8;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&ids_p[i + 1]),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids_p[i])));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dists_p[i + 1]),
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&dists_p[i])));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&ids_p[lo + 1]), v_head_i);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(&dists_p[lo + 1]), v_head_d);
            return;
        }
        if (n >= 4) {
            const __m128i v_head_i = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&ids_p[lo]));
            const __m128i v_head_d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&dists_p[lo]));
            if (n > 4) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(&ids_p[lo + n - 3]),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(&ids_p[lo + n - 4])));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(&dists_p[lo + n - 3]),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(&dists_p[lo + n - 4])));
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(&ids_p[lo + 1]), v_head_i);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(&dists_p[lo + 1]), v_head_d);
            return;
        }
        for (int i = lo + n; i > lo; --i) {
            ids_p[i] = ids_p[i - 1];
            dists_p[i] = dists_p[i - 1];
        }
#else
        std::memmove(&ids_p[lo + 1], &ids_p[lo], static_cast<size_t>(n) * sizeof(uint32_t));
        std::memmove(&dists_p[lo + 1], &dists_p[lo], static_cast<size_t>(n) * sizeof(int32_t));
#endif
    }

    inline bool insert(uint32_t u, int32_t dist) {
        if (size_ == capacity_ && dist >= dists_[size_ - 1]) return false;
        const int lo = find_bsearch(dist);
        const int n = (size_ == capacity_ ? size_ - 1 : size_) - lo;
        shift_right1(ids_.data(), dists_.data(), lo, n);
        ids_[lo] = u;
        dists_[lo] = dist;
        if (size_ < capacity_) ++size_;
        if (lo < cur_) cur_ = lo;
        return true;
    }

    inline void insert8_sorted_unchecked(const uint32_t* __restrict__ ids, const int32_t* __restrict__ dists) {
        struct Cand {
            uint32_t id;
            int32_t dist;
        };
        Cand c[8];
        for (int i = 0; i < 8; ++i) c[i] = {ids[i], dists[i]};
#define INT_INS8_CMP(a, b)                                                                                             \
    do {                                                                                                               \
        if (c[a].dist > c[b].dist) {                                                                                   \
            Cand _t = c[a];                                                                                            \
            c[a] = c[b];                                                                                               \
            c[b] = _t;                                                                                                 \
        }                                                                                                              \
    } while (0)
        INT_INS8_CMP(0, 1);
        INT_INS8_CMP(2, 3);
        INT_INS8_CMP(4, 5);
        INT_INS8_CMP(6, 7);
        INT_INS8_CMP(0, 2);
        INT_INS8_CMP(1, 3);
        INT_INS8_CMP(4, 6);
        INT_INS8_CMP(5, 7);
        INT_INS8_CMP(1, 2);
        INT_INS8_CMP(5, 6);
        INT_INS8_CMP(0, 4);
        INT_INS8_CMP(1, 5);
        INT_INS8_CMP(2, 6);
        INT_INS8_CMP(3, 7);
        INT_INS8_CMP(2, 4);
        INT_INS8_CMP(3, 5);
        INT_INS8_CMP(1, 2);
        INT_INS8_CMP(3, 4);
        INT_INS8_CMP(5, 6);
#undef INT_INS8_CMP
        uint32_t* __restrict__ ids_p = AF_ASSUME_ALIGNED(ids_.data(), 64);
        int32_t* __restrict__ dists_p = AF_ASSUME_ALIGNED(dists_.data(), 64);
        int sz = size_;
        const int cap = capacity_;
        int cur = cur_;
        int hint = 0;
        for (int i = 0; i < 8; ++i) {
            const int32_t d = c[i].dist;
            if (sz == cap && d >= dists_p[sz - 1]) break;
            int lo = hint, hi = sz;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                const int m = -static_cast<int>(dists_p[mid] > d);
                hi = (mid & m) | (hi & ~m);
                lo = (lo & m) | ((mid + 1) & ~m);
            }
            const int n = (sz == cap ? sz - 1 : sz) - lo;
            shift_right1(ids_p, dists_p, lo, n);
            ids_p[lo] = c[i].id;
            dists_p[lo] = d;
            if (sz < cap) ++sz;
            if (lo < cur) cur = lo;
            hint = lo;
        }
        size_ = sz;
        cur_ = cur;
    }

    inline void insert8(const uint32_t* __restrict__ ids, const int32_t* __restrict__ dists) {
        if (size_ == capacity_) {
            const int32_t w = dists_[size_ - 1];
#if defined(__AVX2__)
            int mask = _mm256_movemask_ps(_mm256_castsi256_ps(
                _mm256_cmpgt_epi32(_mm256_set1_epi32(w), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dists)))));
#else
            int mask = 0;
            for (int i = 0; i < 8; ++i)
                if (dists[i] < w) mask |= (1 << i);
#endif
            if (!mask) return;
            if (std::popcount(static_cast<unsigned>(mask)) <= 3) {
                while (mask) {
                    const int idx = std::countr_zero(static_cast<unsigned>(mask));
                    mask &= mask - 1;
                    insert(ids[idx], dists[idx]);
                }
                return;
            }
        }
        insert8_sorted_unchecked(ids, dists);
    }

    inline uint32_t pop() {
        ids_[cur_] |= (1u << 31);
        const int pre = cur_;
        while (cur_ < size_ && checked(ids_[cur_])) ++cur_;
        return rawid(ids_[pre]);
    }
    inline bool has_next() const { return cur_ < size_ && cur_ < ef_; }

    inline int64_t next_unchecked_after(int start) const {
        for (int p = start; p < size_ && p < ef_; ++p) {
            if (!checked(ids_[p])) return static_cast<int64_t>(rawid(ids_[p]));
        }
        return -1;
    }
};

inline __attribute__((always_inline)) bool sq4u_term_stop(float dx, const BeamPool& lp, int k_out, float term_eps,
                                                          bool int_score, int32_t qq2) noexcept {
    if (lp.size_ < k_out) return false;
    const float d_k = lp.dists_[k_out - 1];
    if (int_score) {
        const float rhs = (term_eps * 0.25f) * static_cast<float>(qq2) + (1.0f + term_eps) * d_k;
        return dx > rhs;
    }
    return (d_k > 0.0f) && (dx > (1.0f + term_eps) * d_k);
}

inline __attribute__((always_inline)) bool pdsq8_term_stop(float dx, const BeamPool& lp, int k_out, float term_eps,
                                                           bool int_score, float bias_over_scale) noexcept {
    if (lp.size_ < k_out) return false;
    const float d_k = lp.dists_[k_out - 1];
    if (int_score) {
        const float rhs = (1.0f + term_eps) * d_k + term_eps * bias_over_scale;
        return dx > rhs;
    }
    return (d_k > 0.0f) && (dx > (1.0f + term_eps) * d_k);
}

inline __attribute__((always_inline)) bool pdsq8_term_stop_i32(int32_t dx, const IntBeamPool& lp, int k_out,
                                                               float term_eps, float bias_over_scale) noexcept {
    if (lp.size_ < k_out) return false;
    const float d_k = static_cast<float>(lp.dists_[k_out - 1]);
    const float rhs = (1.0f + term_eps) * d_k + term_eps * bias_over_scale;
    return static_cast<float>(dx) > rhs;
}

// Scored candidate from seeding: (approximate distance, node ID).
struct SeedScore {
    float score;
    uint32_t id;
};

// Runtime beam quantization mode for ANN search.
// Auto selects SQ4U / PerDimSQ8 / RaBitQ when active, otherwise FP16.
enum class BeamMode : uint8_t {
    Auto = 0,   // pick best available (default)
    FP16 = 1,   // fp16 exact beam (or perdim_sq8 8-bit quantized beam when perdim_sq8=true)
    SQ4U = 2,   // meta-less global-scale 4-bit beam (SQ4U)
    RaBitQ = 3, // inline 1-bit / ExRaBitQ 4-bit beam
};

struct SearchParameters {
    int k = 10;                        // number of nearest neighbors to return
    int ef = 0;                        // beam width (candidates retained in frontier); 0 = auto
    int max_visits = 0;                // when >0: estimates lp_ef if ef==0 and disables fast-path beam bypass; 0 = auto
    int rerank_factor = 0;             // fetch rerank_factor × k candidates for exact reranking; 0 = disabled
    int rerank_n = 0;                  // explicit candidate count for exact reranking (overrides rerank_factor)
    int n_cluster_probe = 4;           // number of clusters to probe for beam seeding
    int n_probe = 0;                   // total probe count across 2-level centroid search; 0 = use n_cluster_probe
    int n_cluster_seeds = 0;           // coarse seed candidates to draw from probed clusters; 0 = auto
    float term_eps = -1.0f;            // early exit threshold for beam distance; -1 = disabled
    float adaptive_stop = 0.0f;        // QAES affine-invariant early-stop sensitivity (>0 enables; 0 = off)
    int cap_cluster_members = 0;       // cap members scored per probed cluster (0 = score all)
    float adaptive_probe_ratio = 0.0f; // trim probe_clusters where centroid dist > dist[0] * (1 + ratio)
    int presort_seed_mult = 0;         // keep top (ef * presort_seed_mult) seeds before fp16 rescore; 0 = off
    BeamMode beam_mode = BeamMode::Auto;
    int scan_reorder = -1;   // >0 enables scan_tier partition-scan with candidate cap scan_reorder
    bool hnsw_seed = false;  // seed beam from HNSW upper layers instead of centroid probe
    bool pf2hop = false;     // hop-end prefetch when hnsw_seed is active
    bool sq4u = false;       // rank beam and upper layers using SQ4U store
    bool perdim_sq8 = false; // per-dim zero-metadata SQ8 VNNI beam for angular FP16 indices
};

// term_eps stop rule on the beam pool's own distances: stop when the frontier distance dx exceeds
// (1+eps)*d_k, coeff = 1+eps. For inner-product scores d_k can be <= 0, so guard with d_k > 0.
inline bool pool_eps_stop(float dx, float coeff, float d_k, bool nonpos_guard) {
    return (!nonpos_guard || d_k > 0.0f) && dx > coeff * d_k;
}

// ---------------------------------------------------------------------------
// QAES: Affine-Invariant Query-Adaptive Early Stopping.
// Normalized frontier excess:
//   gamma(t) = (d_x - d_k) / max(d_k - d_1, (d_worst - d_1) / 4, eps)
// Identically invariant to additive shifts (qq2, pdsq8_bias) and positive scales
// (h^2, pdsq8_scale), and naturally supports negative InnerProduct distances.
// ---------------------------------------------------------------------------
struct QaesState {
    int32_t d_k_prev = std::numeric_limits<int32_t>::max();
    uint32_t id_k_prev = UINT32_MAX;
    float d_k_prev_f = std::numeric_limits<float>::max();
    int stall_credits = 0;
    int hard_guard = 0;
    int32_t tau_q10 = 0; // round(adaptive_stop * 1024); 0 = disabled
    float tau_f = 0.0f;
    int no_improve_limit = 1;

    inline void reset(float adaptive_stop, int limit) noexcept {
        d_k_prev = std::numeric_limits<int32_t>::max();
        id_k_prev = UINT32_MAX;
        d_k_prev_f = std::numeric_limits<float>::max();
        stall_credits = 0;
        hard_guard = 0;
        no_improve_limit = (limit > 0) ? limit : 1;
        if (adaptive_stop > 0.0f) {
            tau_f = adaptive_stop;
            const float clamped = (adaptive_stop > 64.0f) ? 64.0f : adaptive_stop;
            const int32_t q = static_cast<int32_t>(clamped * 1024.0f + 0.5f);
            tau_q10 = (q > 0) ? q : 1;
        } else {
            tau_f = 0.0f;
            tau_q10 = 0;
        }
    }
};

// Branchless integer cross-multiply stall multiplier in [1, 5] (no float ops in IntBeamPool hot loop).
// Uses int64_t differences so full negative-to-positive int32_t ranges (including InnerProduct) never overflow.
inline __attribute__((always_inline)) int qaes_stall_mult_i32(int32_t dx, int32_t d_1, int32_t d_k, int32_t d_worst,
                                                              int32_t tau_q10) noexcept {
    const int64_t num = static_cast<int64_t>(dx) - static_cast<int64_t>(d_k);
    if (num <= 0) return 1;
    const int64_t spread_k = static_cast<int64_t>(d_k) - static_cast<int64_t>(d_1);
    const int64_t spread_w4 = (static_cast<int64_t>(d_worst) - static_cast<int64_t>(d_1)) >> 2;
    int64_t denom = (spread_k > spread_w4) ? spread_k : spread_w4;
    if (denom < 1) denom = 1;
    const int64_t lhs = num << 10; // num * 1024
    const int64_t thr = denom * static_cast<int64_t>(tau_q10);
    return 1 + static_cast<int>(lhs > thr) + static_cast<int>(lhs > (thr << 1)) + static_cast<int>(lhs > (thr * 3)) +
           static_cast<int>(lhs > (thr << 2));
}

inline __attribute__((always_inline)) float qaes_gamma_f32(float dx, float d_1, float d_k, float d_worst,
                                                           float eps = 1e-6f) noexcept {
    const float num = dx - d_k;
    if (!(num > 0.0f)) return 0.0f;
    const float spread_k = d_k - d_1;
    const float spread_w4 = (d_worst - d_1) * 0.25f;
    float denom = (spread_k > spread_w4) ? spread_k : spread_w4;
    if (!(denom > eps)) denom = eps;
    return num / denom;
}

inline __attribute__((always_inline)) int qaes_stall_mult_f32(float dx, float d_1, float d_k, float d_worst,
                                                              float tau) noexcept {
    const float num = dx - d_k;
    if (!(num > 0.0f)) return 1;
    const float spread_k = d_k - d_1;
    const float spread_w4 = (d_worst - d_1) * 0.25f;
    float denom = (spread_k > spread_w4) ? spread_k : spread_w4;
    if (!(denom > 1e-6f)) denom = 1e-6f;
    const float thr = denom * tau;
    return 1 + static_cast<int>(num > thr) + static_cast<int>(num > thr * 2.0f) + static_cast<int>(num > thr * 3.0f) +
           static_cast<int>(num > thr * 4.0f);
}

// Tie-aware id_k tracking + late-bridge hard_guard=1 for IntBeamPool.
inline __attribute__((always_inline)) bool qaes_check_stop_i32(int32_t dx, const IntBeamPool& lp, int k_out, int step_n,
                                                               QaesState& st) noexcept {
    if (k_out <= 0 || lp.size_ < k_out) return false;
    const int32_t d_k_cur = lp.dists_[k_out - 1];
    const uint32_t id_k_cur = IntBeamPool::rawid(lp.ids_[k_out - 1]);
    if (d_k_cur < st.d_k_prev) {
        if (st.stall_credits >= (st.no_improve_limit >> 1)) st.hard_guard = 1;
        st.d_k_prev = d_k_cur;
        st.id_k_prev = id_k_cur;
        st.stall_credits = 0;
        return false;
    }
    if (id_k_cur != st.id_k_prev) {
        st.id_k_prev = id_k_cur;
        st.stall_credits = 0;
        return false;
    }
    int mult = 1;
    if (!st.hard_guard && st.tau_q10 > 0) {
        mult = qaes_stall_mult_i32(dx, lp.dists_[0], d_k_cur, lp.dists_[lp.size_ - 1], st.tau_q10);
    }
    st.stall_credits += step_n * mult;
    return st.stall_credits >= st.no_improve_limit;
}

// Tie-aware id_k tracking + late-bridge hard_guard=1 for BeamPool.
inline __attribute__((always_inline)) bool qaes_check_stop_f32(float dx, const BeamPool& lp, int k_out, int step_n,
                                                               QaesState& st) noexcept {
    if (k_out <= 0 || lp.size_ < k_out) return false;
    const float d_k_cur = lp.dists_[k_out - 1];
    const uint32_t id_k_cur = BeamPool::rawid(lp.ids_[k_out - 1]);
    if (d_k_cur < st.d_k_prev_f - 1e-8f) {
        if (st.stall_credits >= (st.no_improve_limit >> 1)) st.hard_guard = 1;
        st.d_k_prev_f = d_k_cur;
        st.id_k_prev = id_k_cur;
        st.stall_credits = 0;
        return false;
    }
    if (id_k_cur != st.id_k_prev) {
        st.id_k_prev = id_k_cur;
        st.stall_credits = 0;
        return false;
    }
    int mult = 1;
    if (!st.hard_guard && st.tau_f > 0.0f) {
        mult = qaes_stall_mult_f32(dx, lp.dists_[0], d_k_cur, lp.dists_[lp.size_ - 1], st.tau_f);
    }
    st.stall_credits += step_n * mult;
    return st.stall_credits >= st.no_improve_limit;
}

// Per-query counters of the most recent search() on a SearchContext (overwritten every call; 0 on paths that
// do not reach the beam, e.g. scan_tier).
struct SearchStats {
    uint64_t visits = 0;               // nodes expanded by the beam
    uint64_t pool = 0;                 // candidates in `results` when the final rerank pool was selected
    uint64_t hnsw_seed_evals = 0;      // distances evaluated by the upper-layer descent (0 = path not taken)
    uint64_t pf2hop_hops = 0;          // hops that issued the pf2hop prefetch (0 = flag off / not active)
    uint64_t sq4u_evals = 0;           // SQ4U distances evaluated (descent + beam + fallback; 0 = path not taken)
    uint64_t sq4u_beam_evals = 0;      // ... of which in the sq4u BEAM block (0 = the beam block did not run)
    uint64_t sq4u_beam_tomb_evals = 0; // tombstoned ids the sq4u beam evaluated
    uint32_t hnsw_seed_id = 0;         // node the upper-layer descent ended on; valid when hnsw_seed_evals > 0
    float hnsw_seed_dist = 0.f;        // ... and its distance in the active quantizer
};

inline __attribute__((always_inline)) void clear_dirty_vis_bitset(
    size_t vis_words, std::vector<uint64_t, AlignedAlloc<uint64_t, 64>>& vis, std::vector<uint64_t>& vis_dirty) {
    const size_t vis_words_pad = (vis_words + 7u) & ~size_t(7u);
    const size_t dirty_words = ((vis_words + 7) / 8 + 63) / 64;
    if (vis.size() != vis_words_pad) {
        vis.assign(vis_words_pad, 0ULL);
        vis_dirty.assign(dirty_words, 0ULL);
        return;
    }
    if (vis_dirty.size() != dirty_words) vis_dirty.assign(dirty_words, 0ULL);
#if defined(__AVX512F__)
    const __m512i vzero512 = _mm512_setzero_si512();
#elif defined(__AVX2__)
    const __m256i vzero256 = _mm256_setzero_si256();
#endif
    for (size_t di = 0; di < vis_dirty.size(); ++di) {
        uint64_t dm = vis_dirty[di];
        if (!dm) continue;
        vis_dirty[di] = 0ULL;
        while (dm) {
            const int b = std::countr_zero(dm);
            dm &= dm - 1;
            const size_t wbase = (di * 64 + static_cast<size_t>(b)) * 8;
#if defined(__AVX512F__)
            _mm512_store_si512(reinterpret_cast<__m512i*>(&vis[wbase]), vzero512);
#elif defined(__AVX2__)
            _mm256_store_si256(reinterpret_cast<__m256i*>(&vis[wbase]), vzero256);
            _mm256_store_si256(reinterpret_cast<__m256i*>(&vis[wbase + 4]), vzero256);
#else
            std::memset(&vis[wbase], 0, 64);
#endif
        }
    }
}

// L1D-resident open-addressing hash table for per-query visited tracking.
// Avoids scattered cache misses into large N-bit bitsets during beam traversal;
// callers fall back to `ctx.vis` bitset on fill (`can_fit()`).
struct VisitedHashTable {
    static constexpr uint32_t kEmpty = UINT32_MAX;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> table_;
    uint32_t mask_ = 0;
    int shift_ = 0;
    size_t count_ = 0;
    size_t max_load_ = 0;
    uint32_t gen_ = 0;
    uint32_t gen_shifted_ = 0;
    bool epoch_mode_ = false;

    inline void reset(size_t cap, size_t max_n = SIZE_MAX) {
        cap = std::bit_ceil(std::max<size_t>(64, cap));
        const bool want_epoch = (max_n < (1ULL << 24));
        const bool need_clear = (table_.size() != cap) || (want_epoch != epoch_mode_);
        epoch_mode_ = want_epoch;
        if (epoch_mode_) {
            if (need_clear) {
                table_.assign(cap, 0u);
                gen_ = 1u;
            } else if (++gen_ >= 256u) {
                std::memset(table_.data(), 0, cap * sizeof(uint32_t));
                gen_ = 1u;
            }
            gen_shifted_ = gen_ << 24;
        } else {
            table_.resize(cap);
            std::memset(table_.data(), 0xFF, cap * sizeof(uint32_t));
            gen_shifted_ = 0u;
        }
        mask_ = static_cast<uint32_t>(cap - 1);
        shift_ = 32 - std::countr_zero(static_cast<unsigned>(cap));
        count_ = 0;
        max_load_ = (cap * 5) / 8;
    }

    inline bool can_fit(size_t extra) const { return count_ < max_load_ && (count_ + extra) <= mask_; }

    __attribute__((noinline, cold)) inline void spill_to_bitset_dirty(
        size_t vis_words, std::vector<uint64_t, AlignedAlloc<uint64_t, 64>>& vis,
        std::vector<uint64_t>& vis_dirty) const {
        clear_dirty_vis_bitset(vis_words, vis, vis_dirty);
        if (epoch_mode_) {
            const uint32_t g = gen_;
            for (uint32_t v : table_) {
                if ((v >> 24) == g) {
                    const uint32_t id = v & 0x00FFFFFFu;
                    const uint64_t w = id >> 6;
                    vis[w] |= 1ULL << (id & 63);
                    vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                }
            }
        } else {
            for (uint32_t id : table_) {
                if (id != kEmpty) {
                    const uint64_t w = id >> 6;
                    vis[w] |= 1ULL << (id & 63);
                    vis_dirty[w >> 9] |= 1ULL << ((w >> 3) & 63);
                }
            }
        }
    }

    // Branchless epoch-mode fast-path (caller guarantees epoch_mode_ == true).
    inline bool check_and_mark_epoch(uint32_t id) {
        uint32_t slot = (id * 2654435761u) >> shift_;
        uint32_t* __restrict__ tp = AF_ASSUME_ALIGNED(table_.data(), 64);
        const uint32_t key = gen_shifted_ | id;
        for (;;) {
            const uint32_t diff = tp[slot] ^ key;
            if (diff == 0) return true;
            if (diff >= 0x01000000u) {
                tp[slot] = key;
                ++count_;
                return false;
            }
            slot = (slot + 1u) & mask_;
        }
    }

    __attribute__((noinline, cold)) bool check_and_mark_large(uint32_t id) {
        uint32_t slot = (id * 2654435761u) >> shift_;
        uint32_t* __restrict__ tp = AF_ASSUME_ALIGNED(table_.data(), 64);
        for (;;) {
            const uint32_t v = tp[slot];
            if (v == id) return true;
            if (v == kEmpty) {
                tp[slot] = id;
                ++count_;
                return false;
            }
            slot = (slot + 1u) & mask_;
        }
    }

    // Returns true if already visited; otherwise inserts `id` and returns false.
    // Caller must check `can_fit(...)` (or trigger spill) before calling on unbounded loops;
    // since cap >= max_load + max_load/3, a single burst after can_fit() still terminates.
    inline bool check_and_mark(uint32_t id) {
        if (epoch_mode_) [[likely]]
            return check_and_mark_epoch(id);
        return check_and_mark_large(id);
    }

    inline bool contains(uint32_t id) const {
        uint32_t slot = (id * 2654435761u) >> shift_;
        const uint32_t* __restrict__ tp = AF_ASSUME_ALIGNED(table_.data(), 64);
        if (epoch_mode_) {
            const uint32_t target = gen_shifted_ | id;
            for (;;) {
                const uint32_t diff = tp[slot] ^ target;
                if (diff == 0) return true;
                if (diff >= 0x01000000u) return false;
                slot = (slot + 1u) & mask_;
            }
        }
        for (;;) {
            const uint32_t v = tp[slot];
            if (v == id) return true;
            if (v == kEmpty) return false;
            slot = (slot + 1u) & mask_;
        }
    }
};

// Per-query scratch space. Allocated once per thread, reused across queries (capacity preserved).
struct alignas(64) SearchContext {
    // Hot beam search state first
    BeamPool lp;                                           // sorted candidate frontier (ef-bounded)
    IntBeamPool ilp;                                       // integer-score candidate frontier (SQ4U)
    VisitedHashTable vis_ht;                               // L1D-resident open-addressing visited table
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> vis; // bitset visited array (1 bit per node, 64B-padded)
    std::vector<uint64_t> vis_dirty;                       // 2-level dirty cache-line bitset (1 bit per 512 nodes)
    std::vector<int8_t, AlignedAlloc<int8_t, 64>> q_sq4u;  // SQ4U half-step query
    std::vector<std::pair<float, uint32_t>> results;       // final result buffer [(dist, id)]
    std::vector<SearchResult> final_results;               // reusable output scratch
    SearchStats stats;

    // Query vector buffers
    std::vector<float> q_padded;    // query zero-padded to rotation dimension
    std::vector<float> q_rot;       // query after SRHT rotation
    std::vector<float> q_sq4u_proj; // projected float query when SQ4U uses PCA+SRHT projection
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> q_u8;

    // RoutingPQ lookup/query scratch
    std::vector<float> routing_pq_ip_scratch; // float IP table scratch [M*K] for RoutingPQ
    std::vector<float> q_bapq;                // BAPQ-permuted query for RoutingPQ LUT (empty = disabled)
    std::vector<float> q_saq;                 // SAQ per-subspace rotated query for RoutingPQ LUT (empty = disabled)

    // RoutingPQ batch routing
    RoutingPQLUT batch_lut;      // uint8 vpshufb LUT for the current query
    std::vector<float> batch_ip; // float RoutingPQ LUT [M * ROUTING_PQ_K] (IP or L2 dist) for current query

    // Test hook (nullptr in production): when set, every distance the sq4u BEAM computes is appended as (id, dist).
    std::vector<std::pair<uint32_t, float>>* sq4u_trace = nullptr;

    // Seeding buffers
    std::vector<SeedScore> scored;  // scored candidates before beam start
    std::vector<uint64_t> scan_acc; // packed (uint32_t score << 32) | uint32_t id for ScanTier
    int32_t scan_eps_q32{0x7FFFFFFF};
    std::vector<int32_t> scan_cid_bias;   // [K] per-cluster quantized centroid bias for residual RPQ
    std::vector<uint32_t> probe_clusters; // cluster IDs to probe
    std::vector<float> probe_dists;       // centroid distances parallel to probe_clusters
    std::vector<SeedScore> clus_buf;      // cluster-level scores for seeding

    // Cold filtered-search scratch (lazily allocated only on filtered queries; nullptr when unused).
    std::unique_ptr<FilteredSearchScratch> filter_scratch;
    FilteredSearchScratch& ensureFilterScratch() {
        if (!filter_scratch) filter_scratch = std::make_unique<FilteredSearchScratch>();
        return *filter_scratch;
    }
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
    ~SearchContextPool() = default;
    SearchContext* acquire() {
        std::lock_guard<std::mutex> g(m_);
        if (free_.empty()) {
            all_.push_back(std::make_unique<SearchContext>());
            return all_.back().get();
        }
        auto* c = free_.back();
        free_.pop_back();
        return c;
    }
    void release(SearchContext* c) {
        std::lock_guard<std::mutex> g(m_);
        free_.push_back(c);
    }

private:
    std::mutex m_;
    std::vector<SearchContext*> free_;
    std::vector<std::unique_ptr<SearchContext>> all_;
};

// RAII acquire/release — acquires a context on construction, returns it on destruction.
struct SearchContextGuard {
    SearchContextPool& pool;
    SearchContext* ctx;
    explicit SearchContextGuard(SearchContextPool& p) : pool(p), ctx(p.acquire()) {}
    ~SearchContextGuard() { pool.release(ctx); }
    SearchContextGuard(const SearchContextGuard&) = delete;
    SearchContextGuard& operator=(const SearchContextGuard&) = delete;
    SearchContextGuard(SearchContextGuard&&) = delete;
    SearchContextGuard& operator=(SearchContextGuard&&) = delete;
    SearchContext& operator*() { return *ctx; }
    SearchContext* operator->() { return ctx; }
};

} // namespace ArcFlare
