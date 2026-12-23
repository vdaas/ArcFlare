// include/arcflare/Filter.hpp
// Filtered ANN Search core types, SIMD bitset kernels, declarative Boolean AST,
// out-of-line MetadataStore, and reusable FilteredSearchScratch.
// Designed for 0.0% regression and 0 B overhead when filters are unused.
#pragma once

#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/BinaryIO.hpp"
#include "arcflare/unordered_dense.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
#include <emmintrin.h>
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
#include <arm_neon.h>
#endif

namespace ArcFlare {

enum class FilterScope : uint8_t {
    Internal = 0, // IDs/bits are already in post-reorder internal [0, N) space
    External = 1, // IDs/bits are in caller external ID space
};

// Lightweight, non-owning, trivially copyable filter descriptor (<= 32 bytes).
struct FilterView {
    enum class Mode : uint8_t {
        None = 0,
        Bitmask = 1,
        IdList = 2,
        Callback = 3,
    };

    Mode mode = Mode::None;
    FilterScope scope = FilterScope::External;
    bool invert = false;
    const void* ptr = nullptr;
    size_t count = 0; // Bitmask: n_bits; IdList: n_ids; Callback: unused
    bool (*callback)(const void* ctx, uint32_t id) noexcept = nullptr;

    static constexpr FilterView none() noexcept { return {}; }

    static constexpr FilterView fromBitset(const uint64_t* bits, size_t n_bits,
                                           FilterScope scope = FilterScope::External, bool invert = false) noexcept {
        FilterView fv;
        fv.mode = Mode::Bitmask;
        fv.scope = scope;
        fv.invert = invert;
        fv.ptr = bits;
        fv.count = n_bits;
        return fv;
    }

    static constexpr FilterView fromIds(const uint32_t* ids, size_t n_ids,
                                        FilterScope scope = FilterScope::External) noexcept {
        FilterView fv;
        fv.mode = Mode::IdList;
        fv.scope = scope;
        fv.ptr = ids;
        fv.count = n_ids;
        return fv;
    }

    static constexpr FilterView fromCallback(bool (*fn)(const void*, uint32_t) noexcept, const void* ctx,
                                             FilterScope scope = FilterScope::External) noexcept {
        FilterView fv;
        fv.mode = Mode::Callback;
        fv.scope = scope;
        fv.ptr = ctx;
        fv.callback = fn;
        return fv;
    }

    constexpr bool empty() const noexcept { return mode == Mode::None; }
};

static_assert(sizeof(FilterView) <= 32, "FilterView must stay <= 32 bytes");
static_assert(std::is_trivially_copyable_v<FilterView>, "FilterView must be trivially copyable");

// ── Fail-closed SIMD bitset kernels ──────────────────────────────────────────

inline bool testBit(const uint64_t* bits, size_t n_bits, uint32_t id) noexcept {
    if (!bits || static_cast<size_t>(id) >= n_bits) return false;
    return ((bits[id >> 6] >> (id & 63u)) & 1ULL) != 0ULL;
}

// Fast O(1)-capped selectivity estimator: exact popcount for N <= 65536,
// 64-word evenly-strided sampling (< 0.5 us) for large N.
inline double estimateBitsetSelectivity(const uint64_t* __restrict__ bits, size_t n_bits, bool invert) noexcept {
    if (n_bits == 0) return 0.0;
    if (!bits) return invert ? 0.0 : 1.0;
    const size_t n_words = (n_bits + 63u) >> 6;
    if (n_words <= 1024u) {
        size_t pop = 0;
        for (size_t w = 0; w + 1 < n_words; ++w) pop += static_cast<size_t>(std::popcount(bits[w]));
        const size_t tail = n_bits & 63u;
        const uint64_t lmask = (tail == 0) ? ~0ULL : ((1ULL << tail) - 1ULL);
        pop += static_cast<size_t>(std::popcount(bits[n_words - 1] & lmask));
        double sel = static_cast<double>(pop) / static_cast<double>(n_bits);
        return invert ? (1.0 - sel) : sel;
    }
    constexpr size_t kSamples = 64u;
    const size_t full_words = n_words - 1u;
    const size_t stride = std::max<size_t>(1u, full_words / kSamples);
    size_t pop = 0;
    size_t sampled = 0;
    for (size_t w = 0; w < full_words && sampled < kSamples; w += stride, ++sampled) {
        pop += static_cast<size_t>(std::popcount(bits[w]));
    }
    double sel = static_cast<double>(pop) / static_cast<double>(sampled * 64u);
    return invert ? (1.0 - sel) : sel;
}

// Fuses out[w] = (invert_allow ? ~allow[w] : allow[w]) & (tomb ? ~tomb[w] : ~0ULL),
// masks unused trailing bits in the final word to 0, and returns exact popcount |S_live|.
inline size_t fuseAllowAndNotTomb(const uint64_t* __restrict__ allow, const uint64_t* __restrict__ tomb,
                                  uint64_t* __restrict__ out, size_t n_bits, bool invert_allow = false) noexcept {
    if (n_bits == 0 || !out) return 0;
    const size_t n_words = (n_bits + 63u) >> 6;
    const size_t tail_bits = n_bits & 63u;
    const uint64_t last_mask = (tail_bits == 0) ? ~0ULL : ((1ULL << tail_bits) - 1ULL);
    const uint64_t inv_mask = invert_allow ? ~0ULL : 0ULL;
    size_t pop = 0;

    if (!allow && invert_allow) {
        std::memset(out, 0, n_words * sizeof(uint64_t));
        return 0;
    }

    size_t w = 0;
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
    if (n_words >= 8 && allow != nullptr) {
        const __m512i v_inv = _mm512_set1_epi64(static_cast<long long>(inv_mask));
        __m512i v_pop = _mm512_setzero_si512();
        const size_t vec_end = (n_words - 1) & ~size_t(7);
        for (; w < vec_end; w += 8) {
            __m512i va = _mm512_xor_si512(_mm512_loadu_si512(allow + w), v_inv);
            if (tomb) {
                const __m512i vt = _mm512_loadu_si512(tomb + w);
                va = _mm512_andnot_si512(vt, va);
            }
            _mm512_storeu_si512(out + w, va);
            v_pop = _mm512_add_epi64(v_pop, _mm512_popcnt_epi64(va));
        }
        pop += static_cast<size_t>(_mm512_reduce_add_epi64(v_pop));
    }
#elif defined(__AVX2__)
    if (n_words >= 4 && allow != nullptr) {
        const __m256i v_inv = _mm256_set1_epi64x(static_cast<long long>(inv_mask));
        const size_t vec_end = (n_words - 1) & ~size_t(3);
        for (; w < vec_end; w += 4) {
            __m256i va = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(allow + w)), v_inv);
            if (tomb) {
                const __m256i vt = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tomb + w));
                va = _mm256_andnot_si256(vt, va);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + w), va);
            pop += static_cast<size_t>(std::popcount(out[w])) + static_cast<size_t>(std::popcount(out[w + 1])) +
                   static_cast<size_t>(std::popcount(out[w + 2])) + static_cast<size_t>(std::popcount(out[w + 3]));
        }
    }
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    if (n_words >= 2 && allow != nullptr) {
        const __m128i v_inv = _mm_set1_epi64x(static_cast<long long>(inv_mask));
        const size_t vec_end = (n_words - 1) & ~size_t(1);
        for (; w < vec_end; w += 2) {
            __m128i va = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(allow + w)), v_inv);
            if (tomb) {
                const __m128i vt = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tomb + w));
                va = _mm_andnot_si128(vt, va);
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + w), va);
            pop += static_cast<size_t>(std::popcount(out[w])) + static_cast<size_t>(std::popcount(out[w + 1]));
        }
    }
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    if (n_words >= 2 && allow != nullptr) {
        const uint64x2_t v_inv = vdupq_n_u64(inv_mask);
        uint32x4_t v_pop = vdupq_n_u32(0);
        const size_t vec_end = (n_words - 1) & ~size_t(1);
        for (; w < vec_end; w += 2) {
            uint64x2_t va = veorq_u64(vld1q_u64(allow + w), v_inv);
            if (tomb) {
                va = vbicq_u64(va, vld1q_u64(tomb + w));
            }
            vst1q_u64(out + w, va);
            v_pop = vpadalq_u16(v_pop, vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u64(va))));
        }
        pop += static_cast<size_t>(vaddvq_u32(v_pop));
    }
#endif

    for (; w + 1 < n_words; ++w) {
        const uint64_t a = allow ? (allow[w] ^ inv_mask) : ~0ULL;
        const uint64_t t = tomb ? tomb[w] : 0ULL;
        const uint64_t v = a & ~t;
        out[w] = v;
        pop += static_cast<size_t>(std::popcount(v));
    }
    {
        const uint64_t a = allow ? (allow[n_words - 1] ^ inv_mask) : ~0ULL;
        const uint64_t t = tomb ? tomb[n_words - 1] : 0ULL;
        const uint64_t v = (a & ~t) & last_mask;
        out[n_words - 1] = v;
        pop += static_cast<size_t>(std::popcount(v));
    }
    return pop;
}

// Extract set bit indices [0, n_bits) into out_ids_padded16 (caller must allocate >= n_bits + 16).
inline size_t extractSetBits(const uint64_t* __restrict__ bits, size_t n_bits,
                             uint32_t* __restrict__ out_ids_padded16) noexcept {
    if (!bits || !out_ids_padded16 || n_bits == 0) return 0;
    const size_t n_words = (n_bits + 63u) >> 6;
    const size_t tail_bits = n_bits & 63u;
    const uint64_t last_mask = (tail_bits == 0) ? ~0ULL : ((1ULL << tail_bits) - 1ULL);
    size_t count = 0;
    for (size_t w_idx = 0; w_idx < n_words; ++w_idx) {
        uint64_t w = bits[w_idx];
        if (w_idx + 1 == n_words) w &= last_mask;
        if (w == 0) continue;
        const uint32_t base = static_cast<uint32_t>(w_idx << 6);
        while (w != 0) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(w));
            out_ids_padded16[count++] = base + bit;
            w &= (w - 1ULL);
        }
    }
    return count;
}

// Fast sorted uint32_t posting-list intersection into out (caller must ensure capacity >= min(na, nb)).
// Uses exponential galloping for skewed sizes (nb >= na * 16) and AVX2 1-vs-8 merge otherwise.
inline size_t intersectSortedU32(const uint32_t* __restrict__ a, size_t na, const uint32_t* __restrict__ b, size_t nb,
                                 uint32_t* __restrict__ out) noexcept {
    if (na == 0 || nb == 0 || !a || !b || !out) return 0;
    if (na > nb) {
        std::swap(a, b);
        std::swap(na, nb);
    }
    size_t cnt = 0;
    if (nb >= na * 16u) {
        // Exponential galloping + binary search
        size_t pos = 0;
        for (size_t i = 0; i < na; ++i) {
            const uint32_t target = a[i];
            if (pos >= nb) break;
            if (b[pos] >= target) {
                if (b[pos] == target) {
                    out[cnt++] = target;
                    ++pos;
                }
                continue;
            }
            size_t step = 1;
            size_t lo = pos;
            size_t hi = pos + 1;
            while (hi < nb && b[hi] < target) {
                lo = hi;
                step <<= 1;
                hi = pos + step;
            }
            if (hi > nb) hi = nb;
            // Binary search in (lo, hi)
            size_t l = lo + 1u;
            size_t r = hi;
            while (l < r) {
                const size_t mid = l + ((r - l) >> 1);
                if (b[mid] < target)
                    l = mid + 1u;
                else
                    r = mid;
            }
            pos = l;
            if (pos < nb && b[pos] == target) {
                out[cnt++] = target;
                ++pos;
            }
        }
        return cnt;
    }

    size_t i = 0, j = 0;
#if defined(__AVX512F__)
    while (i < na && j + 16u <= nb) {
        const uint32_t av = a[i];
        if (b[j + 15u] < av) {
            j += 16u;
            continue;
        }
        const __m512i va = _mm512_set1_epi32(static_cast<int32_t>(av));
        const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + j));
        const __mmask16 mask = _mm512_cmpeq_epi32_mask(va, vb);
        if (mask != 0) out[cnt++] = av;
        ++i;
    }
#elif defined(__AVX2__)
    while (i < na && j + 8u <= nb) {
        const uint32_t av = a[i];
        if (b[j + 7u] < av) {
            j += 8u;
            continue;
        }
        const __m256i va = _mm256_set1_epi32(static_cast<int32_t>(av));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + j));
        const int mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(va, vb)));
        if (mask != 0) out[cnt++] = av;
        ++i;
    }
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    while (i < na && j + 4u <= nb) {
        const uint32_t av = a[i];
        if (b[j + 3u] < av) {
            j += 4u;
            continue;
        }
        const __m128i va = _mm_set1_epi32(static_cast<int32_t>(av));
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + j));
        const int mask = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(va, vb)));
        if (mask != 0) out[cnt++] = av;
        ++i;
    }
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    while (i < na && j + 4u <= nb) {
        const uint32_t av = a[i];
        if (b[j + 3u] < av) {
            j += 4u;
            continue;
        }
        const uint32x4_t va = vdupq_n_u32(av);
        const uint32x4_t vb = vld1q_u32(b + j);
        if (vmaxvq_u32(vceqq_u32(va, vb)) != 0) out[cnt++] = av;
        ++i;
    }
#endif
    while (i < na && j < nb) {
        const uint32_t av = a[i];
        const uint32_t bv = b[j];
        if (av < bv) {
            ++i;
        } else if (bv < av) {
            ++j;
        } else {
            out[cnt++] = av;
            ++i;
            ++j;
        }
    }
    return cnt;
}

// ── Declarative Boolean Filter AST ───────────────────────────────────────────

using FilterValue = std::variant<int64_t, double, std::string>;

enum class FilterOp : uint8_t {
    None = 0,
    Eq = 1,
    Ne = 2,
    Lt = 3,
    Le = 4,
    Gt = 5,
    Ge = 6,
    In = 7,
    Between = 8,
    And = 9,
    Or = 10,
    Not = 11,
};

struct FilterNode {
    FilterOp op = FilterOp::None;
    std::string field;
    FilterValue val1{};
    FilterValue val2{};
    std::vector<FilterValue> in_values{};
    uint32_t left = UINT32_MAX;
    uint32_t right = UINT32_MAX;
};

// Flat-arena declarative filter expression (no heap pointers/vtables).
class Filter {
public:
    Filter() = default;

    static Filter none() { return Filter{}; }

    static Filter eq(std::string field, FilterValue val) {
        return makeLeaf(FilterOp::Eq, std::move(field), std::move(val));
    }
    static Filter ne(std::string field, FilterValue val) {
        return makeLeaf(FilterOp::Ne, std::move(field), std::move(val));
    }
    static Filter lt(std::string field, FilterValue val) {
        return makeLeaf(FilterOp::Lt, std::move(field), std::move(val));
    }
    static Filter le(std::string field, FilterValue val) {
        return makeLeaf(FilterOp::Le, std::move(field), std::move(val));
    }
    static Filter gt(std::string field, FilterValue val) {
        return makeLeaf(FilterOp::Gt, std::move(field), std::move(val));
    }
    static Filter ge(std::string field, FilterValue val) {
        return makeLeaf(FilterOp::Ge, std::move(field), std::move(val));
    }

    static Filter between(std::string field, FilterValue lo, FilterValue hi) {
        Filter f;
        FilterNode n;
        n.op = FilterOp::Between;
        n.field = std::move(field);
        n.val1 = std::move(lo);
        n.val2 = std::move(hi);
        f.nodes_.push_back(std::move(n));
        f.root_ = 0;
        return f;
    }

    static Filter in(std::string field, std::vector<FilterValue> vals) {
        Filter f;
        FilterNode n;
        n.op = FilterOp::In;
        n.field = std::move(field);
        n.in_values = std::move(vals);
        f.nodes_.push_back(std::move(n));
        f.root_ = 0;
        return f;
    }

    static Filter and_(const Filter& a, const Filter& b) { return combineBinary(FilterOp::And, a, b); }
    static Filter or_(const Filter& a, const Filter& b) { return combineBinary(FilterOp::Or, a, b); }
    static Filter not_(const Filter& a) {
        if (a.empty()) return Filter{};
        Filter out;
        out.nodes_ = a.nodes_;
        FilterNode n;
        n.op = FilterOp::Not;
        n.left = a.root_;
        out.root_ = static_cast<uint32_t>(out.nodes_.size());
        out.nodes_.push_back(std::move(n));
        return out;
    }

    bool empty() const noexcept { return nodes_.empty() || root_ == UINT32_MAX; }
    uint32_t root() const noexcept { return root_; }
    const std::vector<FilterNode>& nodes() const noexcept { return nodes_; }

private:
    std::vector<FilterNode> nodes_;
    uint32_t root_ = UINT32_MAX;

    static Filter makeLeaf(FilterOp op, std::string field, FilterValue val) {
        Filter f;
        FilterNode n;
        n.op = op;
        n.field = std::move(field);
        n.val1 = std::move(val);
        f.nodes_.push_back(std::move(n));
        f.root_ = 0;
        return f;
    }

    static uint32_t appendSubtree(std::vector<FilterNode>& dst, const std::vector<FilterNode>& src, uint32_t idx) {
        const FilterNode& sn = src[idx];
        FilterNode copy = sn;
        if (sn.left != UINT32_MAX) copy.left = appendSubtree(dst, src, sn.left);
        if (sn.right != UINT32_MAX) copy.right = appendSubtree(dst, src, sn.right);
        const uint32_t new_idx = static_cast<uint32_t>(dst.size());
        dst.push_back(std::move(copy));
        return new_idx;
    }

    static Filter combineBinary(FilterOp op, const Filter& a, const Filter& b) {
        if (a.empty()) return b;
        if (b.empty()) return a;
        Filter out;
        const uint32_t l = appendSubtree(out.nodes_, a.nodes_, a.root_);
        const uint32_t r = appendSubtree(out.nodes_, b.nodes_, b.root_);
        FilterNode n;
        n.op = op;
        n.left = l;
        n.right = r;
        out.root_ = static_cast<uint32_t>(out.nodes_.size());
        out.nodes_.push_back(std::move(n));
        return out;
    }
};

inline Filter operator&&(const Filter& a, const Filter& b) {
    return Filter::and_(a, b);
}
inline Filter operator||(const Filter& a, const Filter& b) {
    return Filter::or_(a, b);
}
inline Filter operator!(const Filter& a) {
    return Filter::not_(a);
}

// ── Out-of-Line Sidecar MetadataStore ────────────────────────────────────────

class MetadataStore {
public:
    MetadataStore() = default;

    bool empty() const noexcept {
        std::shared_lock lk(mtx_);
        return int_fields_.empty() && double_fields_.empty() && str_fields_.empty();
    }

    size_t maxNodeSpan() const noexcept {
        std::shared_lock lk(mtx_);
        return max_id_plus_1_;
    }

    void clear() {
        std::unique_lock lk(mtx_);
        int_fields_.clear();
        double_fields_.clear();
        str_fields_.clear();
        max_id_plus_1_ = 0;
        dirty_ = false;
    }

    void setInt(uint32_t internal_id, std::string_view field, int64_t val) {
        std::unique_lock lk(mtx_);
        auto& f = int_fields_[std::string(field)];
        ensureSize(f.present, f.values, internal_id + 1, int64_t{0});
        f.present[internal_id] = 1;
        f.values[internal_id] = val;
        if (static_cast<size_t>(internal_id) + 1u > max_id_plus_1_)
            max_id_plus_1_ = static_cast<size_t>(internal_id) + 1u;
        dirty_ = true;
    }

    void setDouble(uint32_t internal_id, std::string_view field, double val) {
        if (std::isnan(val)) throw std::invalid_argument("MetadataStore::setDouble: NaN is not allowed");
        std::unique_lock lk(mtx_);
        auto& f = double_fields_[std::string(field)];
        ensureSize(f.present, f.values, internal_id + 1, 0.0);
        f.present[internal_id] = 1;
        f.values[internal_id] = val;
        if (static_cast<size_t>(internal_id) + 1u > max_id_plus_1_)
            max_id_plus_1_ = static_cast<size_t>(internal_id) + 1u;
        dirty_ = true;
    }

    void setString(uint32_t internal_id, std::string_view field, std::string val) {
        std::unique_lock lk(mtx_);
        auto& f = str_fields_[std::string(field)];
        ensureSize(f.present, f.values, internal_id + 1, std::string{});
        f.present[internal_id] = 1;
        f.values[internal_id] = std::move(val);
        if (static_cast<size_t>(internal_id) + 1u > max_id_plus_1_)
            max_id_plus_1_ = static_cast<size_t>(internal_id) + 1u;
        dirty_ = true;
    }

    void removeId(uint32_t internal_id) {
        std::unique_lock lk(mtx_);
        for (auto& [k, f] : int_fields_)
            if (internal_id < f.present.size()) f.present[internal_id] = 0;
        for (auto& [k, f] : double_fields_)
            if (internal_id < f.present.size()) f.present[internal_id] = 0;
        for (auto& [k, f] : str_fields_)
            if (internal_id < f.present.size()) f.present[internal_id] = 0;
        dirty_ = true;
    }

    // Remap all per-node metadata rows using old_to_new permutation (e.g. after Gorder/rebuild).
    void remapIds(const std::vector<uint32_t>& old_to_new, uint32_t new_n) {
        std::unique_lock lk(mtx_);
        auto remap_field = [&](auto& f, auto default_val) {
            using ValT = std::decay_t<decltype(default_val)>;
            std::vector<uint8_t> np(new_n, 0);
            std::vector<ValT> nv(new_n, default_val);
            const size_t lim = std::min(f.present.size(), old_to_new.size());
            for (size_t i = 0; i < lim; ++i) {
                if (!f.present[i]) continue;
                const uint32_t ni = old_to_new[i];
                if (ni < new_n) {
                    np[ni] = 1;
                    nv[ni] = std::move(f.values[i]);
                }
            }
            f.present.swap(np);
            f.values.swap(nv);
        };
        for (auto& [k, f] : int_fields_) remap_field(f, int64_t{0});
        for (auto& [k, f] : double_fields_) remap_field(f, 0.0);
        for (auto& [k, f] : str_fields_) remap_field(f, std::string{});
        dirty_ = true;
    }

    void finalize() const {
        std::unique_lock lk(mtx_);
        if (!dirty_) return;
        rebuildInvertedLocked();
        dirty_ = false;
    }

    // Fast-path for single Eq or 2-way And(Eq, Eq) on int/string fields:
    // returns sorted internal/external IDs directly without allocating an N-bit bitset
    // when the result cardinality is <= max_ids. Returns false to fall back to bitset.
    template <class Alloc = std::allocator<uint32_t>>
    bool tryEvaluateToIds(const Filter& expr, size_t max_ids, std::vector<uint32_t, Alloc>& out_ids) const {
        if (expr.empty()) return false;
        const auto& nodes = expr.nodes();
        const FilterNode& root = nodes[expr.root()];
        if (root.op != FilterOp::Eq && root.op != FilterOp::And) return false;

        auto run_locked = [&]() -> bool {
            auto get_eq_postings = [&](const FilterNode& n, const std::vector<uint32_t>*& ptr) -> bool {
                if (n.op != FilterOp::Eq) return false;
                if (auto it = int_fields_.find(n.field); it != int_fields_.end()) {
                    const int64_t v = asIntChecked(n.val1);
                    auto pit = it->second.eq_postings.find(v);
                    if (pit == it->second.eq_postings.end()) {
                        static const std::vector<uint32_t> kEmpty;
                        ptr = &kEmpty;
                        return true;
                    }
                    ptr = &pit->second;
                    return true;
                }
                if (auto it = str_fields_.find(n.field); it != str_fields_.end()) {
                    if (!std::holds_alternative<std::string>(n.val1))
                        throw std::invalid_argument("Filter: expected string operand");
                    const auto& s = std::get<std::string>(n.val1);
                    auto pit = it->second.eq_postings.find(s);
                    if (pit == it->second.eq_postings.end()) {
                        static const std::vector<uint32_t> kEmpty;
                        ptr = &kEmpty;
                        return true;
                    }
                    ptr = &pit->second;
                    return true;
                }
                return false;
            };

            if (root.op == FilterOp::Eq) {
                const std::vector<uint32_t>* p = nullptr;
                if (!get_eq_postings(root, p) || p->size() > max_ids) return false;
                out_ids.assign(p->begin(), p->end());
                return true;
            }

            // FilterOp::And(Eq, Eq)
            const FilterNode& lnode = nodes[root.left];
            const FilterNode& rnode = nodes[root.right];
            const std::vector<uint32_t>* pa = nullptr;
            const std::vector<uint32_t>* pb = nullptr;
            if (!get_eq_postings(lnode, pa) || !get_eq_postings(rnode, pb)) return false;

            const auto* small = (pa->size() <= pb->size()) ? pa : pb;
            const auto* large = (pa->size() <= pb->size()) ? pb : pa;
            if (small->size() > max_ids && large->size() > max_ids * 16) return false;

            out_ids.clear();
            if (small->empty() || large->empty()) return true;

            out_ids.resize(small->size());
            const size_t n_inter =
                intersectSortedU32(small->data(), small->size(), large->data(), large->size(), out_ids.data());
            out_ids.resize(n_inter);
            return out_ids.size() <= max_ids;
        };

        {
            std::shared_lock lk(mtx_);
            if (!dirty_) return run_locked();
        }
        {
            std::unique_lock lk(mtx_);
            if (dirty_) {
                rebuildInvertedLocked();
                dirty_ = false;
            }
            return run_locked();
        }
    }

    // Evaluate Filter AST into dense bitset out_words (size >= (n_nodes + 63)/64).
    // Throws std::invalid_argument on unknown field, NaN, invalid range, or type mismatch.
    void evaluateToBitset(const Filter& expr, size_t n_nodes, uint64_t* out_words) const {
        if (!out_words || n_nodes == 0) return;
        const size_t n_words = (n_nodes + 63u) >> 6;
        if (expr.empty()) {
            std::memset(out_words, 0xFF, n_words * sizeof(uint64_t));
            maskTail(out_words, n_nodes);
            return;
        }
        {
            std::shared_lock lk(mtx_);
            if (!dirty_) {
                evalNodeLocked(expr.nodes(), expr.root(), n_nodes, n_words, out_words);
                maskTail(out_words, n_nodes);
                return;
            }
        }
        {
            std::unique_lock lk(mtx_);
            if (dirty_) {
                rebuildInvertedLocked();
                dirty_ = false;
            }
            evalNodeLocked(expr.nodes(), expr.root(), n_nodes, n_words, out_words);
            maskTail(out_words, n_nodes);
        }
    }

    void save(const std::string& dir) const {
        std::shared_lock lk(mtx_);
        const std::filesystem::path p = std::filesystem::path(dir) / "mt_filter_meta.bin";
        if (int_fields_.empty() && double_fields_.empty() && str_fields_.empty()) {
            io::remove_if_exists(p);
            return;
        }
        std::vector<uint8_t> buf;
        auto append_pod = [&](const auto& v) {
            const uint8_t* ptr = reinterpret_cast<const uint8_t*>(&v);
            buf.insert(buf.end(), ptr, ptr + sizeof(v));
        };
        auto append_str = [&](const std::string& s) {
            const uint32_t len = static_cast<uint32_t>(s.size());
            append_pod(len);
            buf.insert(buf.end(), s.begin(), s.end());
        };
        constexpr uint32_t kMagic = 0x464D4641u; // "AFMF"
        constexpr uint32_t kVer = 1u;
        append_pod(kMagic);
        append_pod(kVer);

        const uint32_t ni = static_cast<uint32_t>(int_fields_.size());
        const uint32_t nd = static_cast<uint32_t>(double_fields_.size());
        const uint32_t ns = static_cast<uint32_t>(str_fields_.size());
        append_pod(ni);
        append_pod(nd);
        append_pod(ns);

        for (const auto& [name, f] : int_fields_) {
            append_str(name);
            const uint32_t n = static_cast<uint32_t>(f.present.size());
            append_pod(n);
            buf.insert(buf.end(), f.present.begin(), f.present.end());
            for (uint32_t i = 0; i < n; ++i)
                if (f.present[i]) append_pod(f.values[i]);
        }
        for (const auto& [name, f] : double_fields_) {
            append_str(name);
            const uint32_t n = static_cast<uint32_t>(f.present.size());
            append_pod(n);
            buf.insert(buf.end(), f.present.begin(), f.present.end());
            for (uint32_t i = 0; i < n; ++i)
                if (f.present[i]) append_pod(f.values[i]);
        }
        for (const auto& [name, f] : str_fields_) {
            append_str(name);
            const uint32_t n = static_cast<uint32_t>(f.present.size());
            append_pod(n);
            buf.insert(buf.end(), f.present.begin(), f.present.end());
            for (uint32_t i = 0; i < n; ++i)
                if (f.present[i]) append_str(f.values[i]);
        }
        const uint64_t csum = fnv1a64(buf.data(), buf.size());
        append_pod(csum);

        io::AtomicFileWriter writer(p, "MetadataStore::save");
        writer.write_all(buf.data(), buf.size());
        writer.commit();
    }

    bool load(const std::string& dir) {
        const std::filesystem::path p = std::filesystem::path(dir) / "mt_filter_meta.bin";
        if (!std::filesystem::exists(p)) return false;

        std::unique_lock lk(mtx_);
        int_fields_.clear();
        double_fields_.clear();
        str_fields_.clear();

        io::BufferedIn in(p);
        if (!in) throw std::runtime_error("MetadataStore::load: failed to open mt_filter_meta.bin");
        in.stream.seekg(0, std::ios::end);
        const std::streampos end = in.stream.tellg();
        if (end < 28) throw std::runtime_error("MetadataStore::load: truncated metadata file");
        const size_t total = static_cast<size_t>(end);
        std::vector<uint8_t> buf(total);
        in.stream.seekg(0, std::ios::beg);
        if (!io::read_span(in.stream, buf.data(), total))
            throw std::runtime_error("MetadataStore::load: failed to read metadata file");

        uint64_t stored_csum = 0;
        std::memcpy(&stored_csum, buf.data() + total - 8, 8);
        if (fnv1a64(buf.data(), total - 8) != stored_csum)
            throw std::runtime_error("MetadataStore::load: checksum mismatch");

        size_t off = 0;
        const size_t payload_end = total - 8;
        auto read_pod = [&](auto& v) {
            if (off + sizeof(v) > payload_end) throw std::runtime_error("MetadataStore::load: unexpected EOF");
            std::memcpy(&v, buf.data() + off, sizeof(v));
            off += sizeof(v);
        };
        auto read_str = [&](std::string& s) {
            uint32_t len = 0;
            read_pod(len);
            if (off + len > payload_end) throw std::runtime_error("MetadataStore::load: string out of bounds");
            s.assign(reinterpret_cast<const char*>(buf.data() + off), len);
            off += len;
        };

        uint32_t magic = 0, ver = 0, ni = 0, nd = 0, ns = 0;
        read_pod(magic);
        read_pod(ver);
        if (magic != 0x464D4641u || ver != 1u) throw std::runtime_error("MetadataStore::load: invalid magic/version");
        read_pod(ni);
        read_pod(nd);
        read_pod(ns);

        for (uint32_t k = 0; k < ni; ++k) {
            std::string name;
            read_str(name);
            uint32_t n = 0;
            read_pod(n);
            if (off + n > payload_end) throw std::runtime_error("MetadataStore::load: truncated int field");
            IntField f;
            f.present.assign(buf.data() + off, buf.data() + off + n);
            off += n;
            f.values.resize(n, 0);
            for (uint32_t i = 0; i < n; ++i)
                if (f.present[i]) read_pod(f.values[i]);
            int_fields_[std::move(name)] = std::move(f);
        }
        for (uint32_t k = 0; k < nd; ++k) {
            std::string name;
            read_str(name);
            uint32_t n = 0;
            read_pod(n);
            if (off + n > payload_end) throw std::runtime_error("MetadataStore::load: truncated double field");
            DoubleField f;
            f.present.assign(buf.data() + off, buf.data() + off + n);
            off += n;
            f.values.resize(n, 0.0);
            for (uint32_t i = 0; i < n; ++i)
                if (f.present[i]) read_pod(f.values[i]);
            double_fields_[std::move(name)] = std::move(f);
        }
        for (uint32_t k = 0; k < ns; ++k) {
            std::string name;
            read_str(name);
            uint32_t n = 0;
            read_pod(n);
            if (off + n > payload_end) throw std::runtime_error("MetadataStore::load: truncated string field");
            StringField f;
            f.present.assign(buf.data() + off, buf.data() + off + n);
            off += n;
            f.values.resize(n);
            for (uint32_t i = 0; i < n; ++i)
                if (f.present[i]) read_str(f.values[i]);
            str_fields_[std::move(name)] = std::move(f);
        }
        for (const auto& [k, f] : int_fields_) max_id_plus_1_ = std::max(max_id_plus_1_, f.present.size());
        for (const auto& [k, f] : double_fields_) max_id_plus_1_ = std::max(max_id_plus_1_, f.present.size());
        for (const auto& [k, f] : str_fields_) max_id_plus_1_ = std::max(max_id_plus_1_, f.present.size());
        dirty_ = true;
        return true;
    }

private:
    struct IntField {
        std::vector<uint8_t> present;
        std::vector<int64_t> values;
        ankerl::unordered_dense::map<int64_t, std::vector<uint32_t>> eq_postings;
        std::vector<std::pair<int64_t, uint32_t>> sorted_vals;
    };
    struct DoubleField {
        std::vector<uint8_t> present;
        std::vector<double> values;
        std::vector<std::pair<double, uint32_t>> sorted_vals;
    };
    struct StringField {
        std::vector<uint8_t> present;
        std::vector<std::string> values;
        ankerl::unordered_dense::map<std::string, std::vector<uint32_t>> eq_postings;
    };

    mutable std::shared_mutex mtx_;
    mutable ankerl::unordered_dense::map<std::string, IntField> int_fields_;
    mutable ankerl::unordered_dense::map<std::string, DoubleField> double_fields_;
    mutable ankerl::unordered_dense::map<std::string, StringField> str_fields_;
    mutable size_t max_id_plus_1_ = 0;
    mutable bool dirty_ = false;

    template <class T> static void ensureSize(std::vector<uint8_t>& p, std::vector<T>& v, size_t need, const T& def) {
        if (p.size() < need) {
            p.resize(need, 0);
            v.resize(need, def);
        }
    }

    static void maskTail(uint64_t* words, size_t n_bits) noexcept {
        const size_t tail = n_bits & 63u;
        if (tail != 0) words[((n_bits + 63u) >> 6) - 1] &= ((1ULL << tail) - 1ULL);
    }

    static uint64_t fnv1a64(const uint8_t* data, size_t len) noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < len; ++i) {
            h ^= data[i];
            h *= 1099511628211ULL;
        }
        return h;
    }

    void rebuildInvertedLocked() const {
        for (auto& [name, f] : int_fields_) {
            f.eq_postings.clear();
            f.sorted_vals.clear();
            for (uint32_t i = 0; i < static_cast<uint32_t>(f.present.size()); ++i) {
                if (!f.present[i]) continue;
                f.eq_postings[f.values[i]].push_back(i);
                f.sorted_vals.emplace_back(f.values[i], i);
            }
            std::sort(f.sorted_vals.begin(), f.sorted_vals.end());
        }
        for (auto& [name, f] : double_fields_) {
            f.sorted_vals.clear();
            for (uint32_t i = 0; i < static_cast<uint32_t>(f.present.size()); ++i) {
                if (!f.present[i]) continue;
                f.sorted_vals.emplace_back(f.values[i], i);
            }
            std::sort(f.sorted_vals.begin(), f.sorted_vals.end());
        }
        for (auto& [name, f] : str_fields_) {
            f.eq_postings.clear();
            for (uint32_t i = 0; i < static_cast<uint32_t>(f.present.size()); ++i) {
                if (!f.present[i]) continue;
                f.eq_postings[f.values[i]].push_back(i);
            }
        }
    }

    static void setBitWord(uint64_t* words, size_t n_nodes, uint32_t id) noexcept {
        if (static_cast<size_t>(id) < n_nodes) words[id >> 6] |= (1ULL << (id & 63u));
    }

    static double asDoubleChecked(const FilterValue& v) {
        if (std::holds_alternative<double>(v)) {
            const double d = std::get<double>(v);
            if (std::isnan(d)) throw std::invalid_argument("Filter: NaN operand is invalid");
            return d;
        }
        if (std::holds_alternative<int64_t>(v)) return static_cast<double>(std::get<int64_t>(v));
        throw std::invalid_argument("Filter: expected numeric operand");
    }

    static int64_t asIntChecked(const FilterValue& v) {
        if (std::holds_alternative<int64_t>(v)) return std::get<int64_t>(v);
        if (std::holds_alternative<double>(v)) {
            const double d = std::get<double>(v);
            if (std::isnan(d)) throw std::invalid_argument("Filter: NaN operand is invalid");
            return static_cast<int64_t>(d);
        }
        throw std::invalid_argument("Filter: expected integer operand");
    }

    void evalNodeLocked(const std::vector<FilterNode>& nodes, uint32_t idx, size_t n_nodes, size_t n_words,
                        uint64_t* out) const {
        const FilterNode& node = nodes[idx];
        switch (node.op) {
        case FilterOp::None:
            std::memset(out, 0xFF, n_words * sizeof(uint64_t));
            return;
        case FilterOp::And: {
            evalNodeLocked(nodes, node.left, n_nodes, n_words, out);
            std::vector<uint64_t> rhs(n_words, 0ULL);
            evalNodeLocked(nodes, node.right, n_nodes, n_words, rhs.data());
            for (size_t w = 0; w < n_words; ++w) out[w] &= rhs[w];
            return;
        }
        case FilterOp::Or: {
            evalNodeLocked(nodes, node.left, n_nodes, n_words, out);
            std::vector<uint64_t> rhs(n_words, 0ULL);
            evalNodeLocked(nodes, node.right, n_nodes, n_words, rhs.data());
            for (size_t w = 0; w < n_words; ++w) out[w] |= rhs[w];
            return;
        }
        case FilterOp::Not: {
            evalNodeLocked(nodes, node.left, n_nodes, n_words, out);
            for (size_t w = 0; w < n_words; ++w) out[w] = ~out[w];
            return;
        }
        default:
            break;
        }

        std::memset(out, 0, n_words * sizeof(uint64_t));
        if (auto it = int_fields_.find(node.field); it != int_fields_.end()) {
            const auto& f = it->second;
            evalIntLeaf(node, f, n_nodes, n_words, out);
            return;
        }
        if (auto it = double_fields_.find(node.field); it != double_fields_.end()) {
            const auto& f = it->second;
            evalDoubleLeaf(node, f, n_nodes, n_words, out);
            return;
        }
        if (auto it = str_fields_.find(node.field); it != str_fields_.end()) {
            const auto& f = it->second;
            evalStringLeaf(node, f, n_nodes, n_words, out);
            return;
        }
        throw std::invalid_argument("Filter: unknown field '" + node.field + "'");
    }

    static void evalIntLeaf(const FilterNode& node, const IntField& f, size_t n_nodes, size_t n_words, uint64_t* out) {
        if (node.op == FilterOp::Eq) {
            const int64_t v = asIntChecked(node.val1);
            if (auto it = f.eq_postings.find(v); it != f.eq_postings.end()) {
                for (uint32_t id : it->second) setBitWord(out, n_nodes, id);
            }
            return;
        }
        if (node.op == FilterOp::Ne) {
            const int64_t v = asIntChecked(node.val1);
            for (const auto& [val, id] : f.sorted_vals) {
                if (val != v) setBitWord(out, n_nodes, id);
            }
            return;
        }
        if (node.op == FilterOp::In) {
            for (const auto& fv : node.in_values) {
                const int64_t v = asIntChecked(fv);
                if (auto it = f.eq_postings.find(v); it != f.eq_postings.end()) {
                    for (uint32_t id : it->second) setBitWord(out, n_nodes, id);
                }
            }
            return;
        }
        auto scan_range = [&](int64_t lo, bool inc_lo, int64_t hi, bool inc_hi) {
            if (lo > hi) throw std::invalid_argument("Filter: invalid range (low > high)");
            auto beg = inc_lo ? std::lower_bound(f.sorted_vals.begin(), f.sorted_vals.end(),
                                                 std::pair<int64_t, uint32_t>{lo, 0u})
                              : std::upper_bound(f.sorted_vals.begin(), f.sorted_vals.end(),
                                                 std::pair<int64_t, uint32_t>{lo, UINT32_MAX});
            auto end = inc_hi ? std::upper_bound(f.sorted_vals.begin(), f.sorted_vals.end(),
                                                 std::pair<int64_t, uint32_t>{hi, UINT32_MAX})
                              : std::lower_bound(f.sorted_vals.begin(), f.sorted_vals.end(),
                                                 std::pair<int64_t, uint32_t>{hi, 0u});
            for (auto it = beg; it < end; ++it) setBitWord(out, n_nodes, it->second);
        };
        if (node.op == FilterOp::Between) {
            scan_range(asIntChecked(node.val1), true, asIntChecked(node.val2), true);
        } else if (node.op == FilterOp::Lt) {
            scan_range(std::numeric_limits<int64_t>::min(), true, asIntChecked(node.val1), false);
        } else if (node.op == FilterOp::Le) {
            scan_range(std::numeric_limits<int64_t>::min(), true, asIntChecked(node.val1), true);
        } else if (node.op == FilterOp::Gt) {
            scan_range(asIntChecked(node.val1), false, std::numeric_limits<int64_t>::max(), true);
        } else if (node.op == FilterOp::Ge) {
            scan_range(asIntChecked(node.val1), true, std::numeric_limits<int64_t>::max(), true);
        }
        (void)n_words;
    }

    static void evalDoubleLeaf(const FilterNode& node, const DoubleField& f, size_t n_nodes, size_t n_words,
                               uint64_t* out) {
        if (node.op == FilterOp::Eq) {
            const double v = asDoubleChecked(node.val1);
            auto beg = std::lower_bound(f.sorted_vals.begin(), f.sorted_vals.end(), std::pair<double, uint32_t>{v, 0u});
            auto end = std::upper_bound(f.sorted_vals.begin(), f.sorted_vals.end(),
                                        std::pair<double, uint32_t>{v, UINT32_MAX});
            for (auto it = beg; it < end; ++it) setBitWord(out, n_nodes, it->second);
            return;
        }
        if (node.op == FilterOp::Ne) {
            const double v = asDoubleChecked(node.val1);
            for (const auto& [val, id] : f.sorted_vals) {
                if (val != v) setBitWord(out, n_nodes, id);
            }
            return;
        }
        if (node.op == FilterOp::In) {
            for (const auto& fv : node.in_values) {
                const double v = asDoubleChecked(fv);
                auto beg =
                    std::lower_bound(f.sorted_vals.begin(), f.sorted_vals.end(), std::pair<double, uint32_t>{v, 0u});
                auto end = std::upper_bound(f.sorted_vals.begin(), f.sorted_vals.end(),
                                            std::pair<double, uint32_t>{v, UINT32_MAX});
                for (auto it = beg; it < end; ++it) setBitWord(out, n_nodes, it->second);
            }
            return;
        }
        auto scan_range = [&](double lo, bool inc_lo, double hi, bool inc_hi) {
            if (lo > hi) throw std::invalid_argument("Filter: invalid range (low > high)");
            auto beg = inc_lo ? std::lower_bound(f.sorted_vals.begin(), f.sorted_vals.end(),
                                                 std::pair<double, uint32_t>{lo, 0u})
                              : std::upper_bound(f.sorted_vals.begin(), f.sorted_vals.end(),
                                                 std::pair<double, uint32_t>{lo, UINT32_MAX});
            auto end = inc_hi ? std::upper_bound(f.sorted_vals.begin(), f.sorted_vals.end(),
                                                 std::pair<double, uint32_t>{hi, UINT32_MAX})
                              : std::lower_bound(f.sorted_vals.begin(), f.sorted_vals.end(),
                                                 std::pair<double, uint32_t>{hi, 0u});
            for (auto it = beg; it < end; ++it) setBitWord(out, n_nodes, it->second);
        };
        if (node.op == FilterOp::Between) {
            scan_range(asDoubleChecked(node.val1), true, asDoubleChecked(node.val2), true);
        } else if (node.op == FilterOp::Lt) {
            scan_range(-std::numeric_limits<double>::infinity(), true, asDoubleChecked(node.val1), false);
        } else if (node.op == FilterOp::Le) {
            scan_range(-std::numeric_limits<double>::infinity(), true, asDoubleChecked(node.val1), true);
        } else if (node.op == FilterOp::Gt) {
            scan_range(asDoubleChecked(node.val1), false, std::numeric_limits<double>::infinity(), true);
        } else if (node.op == FilterOp::Ge) {
            scan_range(asDoubleChecked(node.val1), true, std::numeric_limits<double>::infinity(), true);
        }
        (void)n_words;
    }

    static void evalStringLeaf(const FilterNode& node, const StringField& f, size_t n_nodes, size_t n_words,
                               uint64_t* out) {
        auto as_str = [](const FilterValue& v) -> const std::string& {
            if (!std::holds_alternative<std::string>(v)) throw std::invalid_argument("Filter: expected string operand");
            return std::get<std::string>(v);
        };
        if (node.op == FilterOp::Eq) {
            const auto& s = as_str(node.val1);
            if (auto it = f.eq_postings.find(s); it != f.eq_postings.end()) {
                for (uint32_t id : it->second) setBitWord(out, n_nodes, id);
            }
            return;
        }
        if (node.op == FilterOp::Ne) {
            const auto& s = as_str(node.val1);
            for (uint32_t i = 0; i < static_cast<uint32_t>(f.present.size()); ++i) {
                if (f.present[i] && f.values[i] != s) setBitWord(out, n_nodes, i);
            }
            return;
        }
        if (node.op == FilterOp::In) {
            for (const auto& fv : node.in_values) {
                const auto& s = as_str(fv);
                if (auto it = f.eq_postings.find(s); it != f.eq_postings.end()) {
                    for (uint32_t id : it->second) setBitWord(out, n_nodes, id);
                }
            }
            return;
        }
        throw std::invalid_argument("Filter: unsupported operator for string field '" + node.field + "'");
        (void)n_words;
    }
};

// ── Reusable Cold Scratchpad for Filtered Search ─────────────────────────────

// L1-resident generation-stamped open-addressing set for 1-hop bridge deduplication (16 KB).
struct alignas(64) BridgeVisited {
    static constexpr size_t kCap = 2048u;
    static constexpr size_t kMask = kCap - 1u;
    uint64_t table[kCap]{};
    uint32_t gen = 1u;

    void reset() noexcept {
        ++gen;
        if (gen == 0u) {
            std::memset(table, 0, sizeof(table));
            gen = 1u;
        }
    }

    // Returns true if already seen in this generation; otherwise inserts and returns false.
    inline bool checkAndMark(uint32_t id) noexcept {
        const uint64_t tag = (static_cast<uint64_t>(gen) << 32) | static_cast<uint64_t>(id);
        uint32_t slot = (id * 2654435761u) & static_cast<uint32_t>(kMask);
        for (uint32_t probe = 0; probe < 16u; ++probe) {
            const uint64_t v = table[slot];
            if (v == tag) return true;
            if (static_cast<uint32_t>(v >> 32) != gen) {
                table[slot] = tag;
                return false;
            }
            slot = (slot + 1u) & static_cast<uint32_t>(kMask);
        }
        table[slot] = tag;
        return false;
    }
};

struct FilteredSearchScratch {
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> allow_words;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> ext_words;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> eval_words;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> decoded_ids; // +16 padded
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> batch_ids;
    std::vector<float, AlignedAlloc<float, 64>> batch_dists;
    std::vector<std::pair<float, uint32_t>, AlignedAlloc<std::pair<float, uint32_t>, 64>> cand;
    std::vector<std::pair<float, uint32_t>, AlignedAlloc<std::pair<float, uint32_t>, 64>> nav_res;
    std::vector<std::pair<float, uint32_t>, AlignedAlloc<std::pair<float, uint32_t>, 64>> match_res;
    BridgeVisited bridge_vis;

    void prepareBridgeSeen() noexcept { bridge_vis.reset(); }
};

template <class RRVec, class IdAtFn, class Fp164xFn, class Fp161xFn, class FallbackFn>
[[gnu::always_inline]] inline void rerankExactFp16AndWriteOut(
    RRVec& rr, size_t rr_n, int k_out, const float* __restrict__ query, int use_dim, int D,
    const uint16_t* __restrict__ raw_base, bool has_raw, bool use_ip, const std::vector<uint32_t>& id_to_external,
    uint32_t* __restrict__ out_ids, float* __restrict__ out_dists, IdAtFn&& id_at, Fp164xFn&& fp16_4x,
    Fp161xFn&& fp16_1x, FallbackFn&& fallback_dist) {
    rr.resize(rr_n);
    if (has_raw) {
        const size_t d_sz = static_cast<size_t>(D);
        size_t i = 0;
        for (; i + 4u <= rr_n; i += 4u) {
            if (i + 7u < rr_n) {
                __builtin_prefetch(raw_base + static_cast<size_t>(id_at(i + 4u)) * d_sz, 0, 1);
                __builtin_prefetch(raw_base + static_cast<size_t>(id_at(i + 5u)) * d_sz, 0, 1);
                __builtin_prefetch(raw_base + static_cast<size_t>(id_at(i + 6u)) * d_sz, 0, 1);
                __builtin_prefetch(raw_base + static_cast<size_t>(id_at(i + 7u)) * d_sz, 0, 1);
            }
            const uint32_t id0 = id_at(i);
            const uint32_t id1 = id_at(i + 1u);
            const uint32_t id2 = id_at(i + 2u);
            const uint32_t id3 = id_at(i + 3u);
            const uint16_t* r0 = raw_base + static_cast<size_t>(id0) * d_sz;
            const uint16_t* r1 = raw_base + static_cast<size_t>(id1) * d_sz;
            const uint16_t* r2 = raw_base + static_cast<size_t>(id2) * d_sz;
            const uint16_t* r3 = raw_base + static_cast<size_t>(id3) * d_sz;
            float d4[4];
            fp16_4x(query, r0, r1, r2, r3, use_dim, d4);
            if (use_ip) {
                d4[0] = 1.0f - d4[0];
                d4[1] = 1.0f - d4[1];
                d4[2] = 1.0f - d4[2];
                d4[3] = 1.0f - d4[3];
            }
            rr[i] = {d4[0], id0};
            rr[i + 1u] = {d4[1], id1};
            rr[i + 2u] = {d4[2], id2};
            rr[i + 3u] = {d4[3], id3};
        }
        for (; i < rr_n; ++i) {
            const uint32_t id = id_at(i);
            const float raw_d = fp16_1x(query, raw_base + static_cast<size_t>(id) * d_sz, use_dim);
            const float d = use_ip ? (1.0f - raw_d) : raw_d;
            rr[i] = {d, id};
        }
    } else {
        for (size_t i = 0; i < rr_n; ++i) {
            const uint32_t id = id_at(i);
            rr[i] = {fallback_dist(id), id};
        }
    }
    const int got = std::min<int>(k_out, static_cast<int>(rr_n));
    if (got > 0) {
        std::partial_sort(rr.begin(), rr.begin() + got, rr.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    const bool has_ext = !id_to_external.empty();
    const size_t ext_n = id_to_external.size();
    for (int i = 0; i < got; ++i) {
        const uint32_t iid = rr[static_cast<size_t>(i)].second;
        out_ids[i] = (has_ext && iid < ext_n) ? id_to_external[iid] : iid;
        if (out_dists) out_dists[i] = rr[static_cast<size_t>(i)].first;
    }
    for (int i = got; i < k_out; ++i) {
        out_ids[i] = UINT32_MAX;
        if (out_dists) out_dists[i] = std::numeric_limits<float>::max();
    }
}

} // namespace ArcFlare
