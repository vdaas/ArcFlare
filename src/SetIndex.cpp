// SetIndex kernels (exact Jaccard intersection, MinHash signatures) + index.
#include "arcflare/SetIndex.hpp"

#include <algorithm>
#include <stdexcept>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ArcFlare {

// ---- exact intersection ----------------------------------------------------------------
// When |small| * kGallopRatio < |large| the merge wastes work on the long side; gallop instead.
static constexpr uint32_t kGallopRatio = 32;

uint32_t setIntersectScalar(const uint32_t* a, uint32_t la, const uint32_t* b, uint32_t lb) {
    uint32_t i = 0, j = 0, c = 0;
    while (i < la && j < lb) {
        const uint32_t x = a[i], y = b[j];
        c += (x == y);
        i += (x <= y);
        j += (y <= x);
    }
    return c;
}

// s: short side, l: long side (ls <= ll). Exponential search of each s[i] in l[pos..].
static uint32_t intersectGallop(const uint32_t* s, uint32_t ls, const uint32_t* l, uint32_t ll) {
    uint32_t pos = 0, c = 0;
    for (uint32_t i = 0; i < ls && pos < ll; ++i) {
        const uint32_t x = s[i];
        uint32_t lo = pos, hi = pos, step = 1;
        while (hi < ll && l[hi] < x) {
            lo = hi + 1;
            hi += step;
            step <<= 1;
        }
        const uint32_t end = hi < ll ? hi + 1 : ll;  // l[hi] >= x when hi < ll
        pos = (uint32_t)(std::lower_bound(l + lo, l + end, x) - l);
        if (pos < ll) c += (l[pos] == x);
    }
    return c;
}

#if defined(__AVX2__)
// 8x8 all-pairs block merge: va is compared with the 8 rotations of vb; each lane of va has at
// most one equal lane in vb (sets are strictly ascending), so popcount(mask) = matches.
// Block advance compares the last elements as unsigned (scalar compare, not a SIMD signed one).
static uint32_t intersectAvx2(const uint32_t* a, uint32_t la, const uint32_t* b, uint32_t lb) {
    const __m256i rot1 = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0);
    uint32_t i = 0, j = 0, c = 0;
    while (i + 8 <= la && j + 8 <= lb) {
        const __m256i va = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i*)(b + j));
        __m256i m = _mm256_cmpeq_epi32(va, vb);
        for (int r = 1; r < 8; ++r) {
            vb = _mm256_permutevar8x32_epi32(vb, rot1);
            m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
        }
        c += (uint32_t)__builtin_popcount((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(m)));
        const uint32_t amax = a[i + 7], bmax = b[j + 7];
        i += (amax <= bmax) ? 8 : 0;
        j += (bmax <= amax) ? 8 : 0;
    }
    return c + setIntersectScalar(a + i, la - i, b + j, lb - j);
}
#endif

uint32_t setIntersect(const uint32_t* a, uint32_t la, const uint32_t* b, uint32_t lb) {
    if (la > lb) { std::swap(a, b); std::swap(la, lb); }
    if (la == 0) return 0;
    if ((uint64_t)la * kGallopRatio < lb) return intersectGallop(a, la, b, lb);
#if defined(__AVX2__)
    return intersectAvx2(a, la, b, lb);
#else
    return setIntersectScalar(a, la, b, lb);
#endif
}

float setJaccardDist(const uint32_t* a, uint32_t la, const uint32_t* b, uint32_t lb) {
    if (la == 0 || lb == 0) return 1.0f;
    const uint32_t inter = setIntersect(a, la, b, lb);
    return 1.0f - (float)inter / (float)(la + lb - inter);
}

const char* setKernelName() {
#if defined(__AVX2__)
    return "avx2";
#else
    return "scalar";
#endif
}

// ---- 1-bit MinHash ---------------------------------------------------------------------
static inline uint32_t fmix32(uint32_t h) {
    h ^= h >> 16; h *= 0x85ebca6bu;
    h ^= h >> 13; h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}
static inline uint32_t hashSeed(uint64_t seed, uint32_t k) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ull * (k + 1);  // splitmix64
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (uint32_t)((z ^ (z >> 31)) >> 16);
}

void minhashSigScalar(const uint32_t* items, uint32_t len, uint32_t bits, uint64_t seed, uint64_t* out) {
    for (uint32_t w = 0; w < bits / 64; ++w) out[w] = 0;
    for (uint32_t k = 0; k < bits; ++k) {
        const uint32_t sk = hashSeed(seed, k);
        uint32_t mn = 0xFFFFFFFFu;
        for (uint32_t i = 0; i < len; ++i) mn = std::min(mn, fmix32(items[i] ^ sk));
        out[k / 64] |= (uint64_t)(mn & 1u) << (k % 64);
    }
}

void minhashSig(const uint32_t* items, uint32_t len, uint32_t bits, uint64_t seed, uint64_t* out) {
#if defined(__AVX2__)
    // 32 hash functions (4 ymm) per pass over the items; accumulators stay in registers.
    alignas(32) uint32_t sk[32];
    for (uint32_t w = 0; w < bits / 64; ++w) out[w] = 0;
    for (uint32_t k0 = 0; k0 < bits; k0 += 32) {
        for (uint32_t t = 0; t < 32; ++t) sk[t] = hashSeed(seed, k0 + t);
        const __m256i s0 = _mm256_load_si256((const __m256i*)sk), s1 = _mm256_load_si256((const __m256i*)(sk + 8)),
                      s2 = _mm256_load_si256((const __m256i*)(sk + 16)), s3 = _mm256_load_si256((const __m256i*)(sk + 24));
        __m256i m0 = _mm256_set1_epi32(-1), m1 = m0, m2 = m0, m3 = m0;
        const __m256i c1 = _mm256_set1_epi32((int)0x85ebca6bu), c2 = _mm256_set1_epi32((int)0xc2b2ae35u);
        auto fm = [&](__m256i h) {
            h = _mm256_xor_si256(h, _mm256_srli_epi32(h, 16)); h = _mm256_mullo_epi32(h, c1);
            h = _mm256_xor_si256(h, _mm256_srli_epi32(h, 13)); h = _mm256_mullo_epi32(h, c2);
            return _mm256_xor_si256(h, _mm256_srli_epi32(h, 16));
        };
        for (uint32_t i = 0; i < len; ++i) {
            const __m256i x = _mm256_set1_epi32((int)items[i]);
            m0 = _mm256_min_epu32(m0, fm(_mm256_xor_si256(x, s0)));
            m1 = _mm256_min_epu32(m1, fm(_mm256_xor_si256(x, s1)));
            m2 = _mm256_min_epu32(m2, fm(_mm256_xor_si256(x, s2)));
            m3 = _mm256_min_epu32(m3, fm(_mm256_xor_si256(x, s3)));
        }
        // lane lsb -> sign bit -> movemask: lane t of vector g lands at bit (8g + t) of this 32-bit group
        const uint64_t g0 = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_slli_epi32(m0, 31)));
        const uint64_t g1 = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_slli_epi32(m1, 31)));
        const uint64_t g2 = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_slli_epi32(m2, 31)));
        const uint64_t g3 = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_slli_epi32(m3, 31)));
        out[k0 / 64] |= (g0 | g1 << 8 | g2 << 16 | g3 << 24) << (k0 % 64);
    }
#else
    minhashSigScalar(items, len, bits, seed, out);
#endif
}

uint32_t sigHamming(const uint64_t* a, const uint64_t* b, uint32_t words) {
    uint32_t h = 0;
    for (uint32_t w = 0; w < words; ++w) h += (uint32_t)__builtin_popcountll(a[w] ^ b[w]);
    return h;
}

// ---- index (stub until C2) -------------------------------------------------------------
[[noreturn]] static void nyi() { throw std::logic_error("SetIndex: not implemented"); }

struct SetIndex::Impl {};
SetIndex::SetIndex(const SetIndexParams&) : impl_(new Impl) {}
SetIndex::~SetIndex() = default;
SetIndex::SetIndex(SetIndex&&) noexcept = default;
SetIndex& SetIndex::operator=(SetIndex&&) noexcept = default;
void SetIndex::build(const uint64_t*, const uint32_t*, uint32_t, int) { nyi(); }
uint32_t SetIndex::search(const uint32_t*, uint32_t, uint32_t, const SetSearchParams&,
                          uint32_t*, float*) const { nyi(); }
void SetIndex::save(const std::string&) const { nyi(); }
void SetIndex::load(const std::string&) { nyi(); }
uint32_t SetIndex::size() const { nyi(); }

}  // namespace ArcFlare
