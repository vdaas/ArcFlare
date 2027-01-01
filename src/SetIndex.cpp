// SetIndex kernels (exact Jaccard intersection, MinHash signatures) + index.
#include "arcflare/SetIndex.hpp"

#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/AlphaRNGPruner.hpp"
#include "arcflare/BinaryIO.hpp"
#include "arcflare/SIMDUtils.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__SSE4_1__) && !defined(ARCFLARE_DISABLE_SIMD)
#include <smmintrin.h>
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
#include <emmintrin.h>
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
#include <arm_neon.h>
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
        const uint32_t end = hi < ll ? hi + 1 : ll; // l[hi] >= x when hi < ll
        pos = (uint32_t)(std::lower_bound(l + lo, l + end, x) - l);
        if (pos < ll) c += (l[pos] == x);
    }
    return c;
}

#if defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD) && !defined(__AVX2__)
// 4x4 all-pairs SSE2 block merge.
static uint32_t intersectSse2(const uint32_t* a, uint32_t la, const uint32_t* b, uint32_t lb) {
    if (la == 0 || lb == 0 || a[la - 1] < b[0] || b[lb - 1] < a[0]) return 0;
    if (la <= 2 && lb >= 4) {
        const uint32_t amin = a[0], amax = a[la - 1];
        uint32_t j = 0, c = 0;
        while (j + 4 <= lb) {
            if (b[j] > amax) return c;
            if (b[j + 3] >= amin) {
                const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + j));
                for (uint32_t i = 0; i < la; ++i) {
                    const __m128i m = _mm_cmpeq_epi32(_mm_set1_epi32(static_cast<int>(a[i])), vb);
                    c += (_mm_movemask_ps(_mm_castsi128_ps(m)) != 0);
                }
            }
            j += 4;
        }
        if (j < lb && b[j] <= amax) c += setIntersectScalar(a, la, b + j, lb - j);
        return c;
    }
    uint32_t i = 0, j = 0, c = 0;
    while (i + 4 <= la && j + 4 <= lb) {
        const uint32_t amax = a[i + 3], bmax = b[j + 3];
        if (amax < b[j]) {
            i += 4;
            continue;
        }
        if (bmax < a[i]) {
            j += 4;
            continue;
        }
        const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + j));
        __m128i m = _mm_cmpeq_epi32(va, vb);
        vb = _mm_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
        m = _mm_or_si128(m, _mm_cmpeq_epi32(va, vb));
        vb = _mm_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
        m = _mm_or_si128(m, _mm_cmpeq_epi32(va, vb));
        vb = _mm_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
        m = _mm_or_si128(m, _mm_cmpeq_epi32(va, vb));
        c += static_cast<uint32_t>(std::popcount(static_cast<unsigned>(_mm_movemask_ps(_mm_castsi128_ps(m)))));
        i += (amax <= bmax) ? 4 : 0;
        j += (bmax <= amax) ? 4 : 0;
    }
    return c + setIntersectScalar(a + i, la - i, b + j, lb - j);
}
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
// 4x4 all-pairs ARM64 NEON block merge.
static uint32_t intersectNeon(const uint32_t* a, uint32_t la, const uint32_t* b, uint32_t lb) {
    if (la == 0 || lb == 0 || a[la - 1] < b[0] || b[lb - 1] < a[0]) return 0;
    if (la <= 2 && lb >= 4) {
        const uint32_t amin = a[0], amax = a[la - 1];
        uint32_t j = 0, c = 0;
        while (j + 4 <= lb) {
            if (b[j] > amax) return c;
            if (b[j + 3] >= amin) {
                const uint32x4_t vb = vld1q_u32(b + j);
                for (uint32_t i = 0; i < la; ++i) {
                    c += (vmaxvq_u32(vceqq_u32(vdupq_n_u32(a[i]), vb)) != 0);
                }
            }
            j += 4;
        }
        if (j < lb && b[j] <= amax) c += setIntersectScalar(a, la, b + j, lb - j);
        return c;
    }
    uint32_t i = 0, j = 0, c = 0;
    while (i + 4 <= la && j + 4 <= lb) {
        const uint32_t amax = a[i + 3], bmax = b[j + 3];
        if (amax < b[j]) {
            i += 4;
            continue;
        }
        if (bmax < a[i]) {
            j += 4;
            continue;
        }
        const uint32x4_t va = vld1q_u32(a + i);
        uint32x4_t vb = vld1q_u32(b + j);
        uint32x4_t m = vceqq_u32(va, vb);
        vb = vextq_u32(vb, vb, 1);
        m = vorrq_u32(m, vceqq_u32(va, vb));
        vb = vextq_u32(vb, vb, 1);
        m = vorrq_u32(m, vceqq_u32(va, vb));
        vb = vextq_u32(vb, vb, 1);
        m = vorrq_u32(m, vceqq_u32(va, vb));
        c += vaddvq_u32(vshrq_n_u32(m, 31));
        i += (amax <= bmax) ? 4 : 0;
        j += (bmax <= amax) ? 4 : 0;
    }
    return c + setIntersectScalar(a + i, la - i, b + j, lb - j);
}
#endif

#if defined(__AVX2__)
// 8x8 all-pairs block merge: va is compared with the 8 rotations of vb; each lane of va has at
// most one equal lane in vb (sets are strictly ascending), so popcount(mask) = matches.
// Block advance compares the last elements as unsigned (scalar compare, not a SIMD signed one).
static uint32_t intersectAvx2(const uint32_t* a, uint32_t la, const uint32_t* b, uint32_t lb) {
    if (la == 0 || lb == 0 || a[la - 1] < b[0] || b[lb - 1] < a[0]) return 0;
    if (la <= 4 && lb >= 8) {
        const uint32_t amin = a[0], amax = a[la - 1];
        uint32_t j = 0, c = 0;
        while (j + 8 <= lb) {
            if (b[j] > amax) return c;
            if (b[j + 7] >= amin) {
                const __m256i vb = _mm256_loadu_si256((const __m256i*)(b + j));
                for (uint32_t i = 0; i < la; ++i) {
                    const __m256i m = _mm256_cmpeq_epi32(_mm256_set1_epi32(static_cast<int>(a[i])), vb);
                    c += (_mm256_movemask_ps(_mm256_castsi256_ps(m)) != 0);
                }
            }
            j += 8;
        }
        if (j < lb && b[j] <= amax) c += setIntersectScalar(a, la, b + j, lb - j);
        return c;
    }
    uint32_t i = 0, j = 0, c = 0;
    while (i + 8 <= la && j + 8 <= lb) {
        const uint32_t amax = a[i + 7], bmax = b[j + 7];
        if (amax < b[j]) {
            i += 8;
            continue;
        }
        if (bmax < a[i]) {
            j += 8;
            continue;
        }
        const __m256i va = _mm256_loadu_si256((const __m256i*)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i*)(b + j));
        __m256i m = _mm256_cmpeq_epi32(va, vb);
        vb = _mm256_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
        m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
        vb = _mm256_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
        m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
        vb = _mm256_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
        m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
        vb = _mm256_permute2x128_si256(vb, vb, 0x01);
        m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
        vb = _mm256_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
        m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
        vb = _mm256_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
        m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
        vb = _mm256_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
        m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
        c += (uint32_t)std::popcount((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(m)));
        i += (amax <= bmax) ? 8 : 0;
        j += (bmax <= amax) ? 8 : 0;
    }
    while (i + 4 <= la && j + 4 <= lb) {
        const __m128i va = _mm_loadu_si128((const __m128i*)(a + i));
        __m128i vb = _mm_loadu_si128((const __m128i*)(b + j));
        __m128i m = _mm_cmpeq_epi32(va, vb);
        vb = _mm_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
        m = _mm_or_si128(m, _mm_cmpeq_epi32(va, vb));
        vb = _mm_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
        m = _mm_or_si128(m, _mm_cmpeq_epi32(va, vb));
        vb = _mm_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
        m = _mm_or_si128(m, _mm_cmpeq_epi32(va, vb));
        c += (uint32_t)std::popcount((unsigned)_mm_movemask_ps(_mm_castsi128_ps(m)));
        const uint32_t amax = a[i + 3], bmax = b[j + 3];
        i += (amax <= bmax) ? 4 : 0;
        j += (bmax <= amax) ? 4 : 0;
    }
    return c + setIntersectScalar(a + i, la - i, b + j, lb - j);
}
#endif

#if defined(__AVX512F__)
// Small-set + 16x16 all-pairs AVX-512 merge; tail falls through to AVX2/SSE/scalar.
// Caller guarantees la <= lb and la > 0.
static uint32_t intersectAvx512(const uint32_t* a, uint32_t la, const uint32_t* b, uint32_t lb) {
    if (la == 0 || lb == 0 || a[la - 1] < b[0] || b[lb - 1] < a[0]) return 0;
    if (lb <= 16) {
        const __mmask16 mb = static_cast<__mmask16>(lb == 16 ? 0xFFFFu : ((1u << lb) - 1u));
        const __m512i vb = _mm512_maskz_loadu_epi32(mb, b);
        uint32_t c = 0;
        for (uint32_t i = 0; i < la; ++i) {
            c += (_mm512_mask_cmpeq_epi32_mask(mb, _mm512_set1_epi32(static_cast<int>(a[i])), vb) != 0);
        }
        return c;
    }
    if (la <= 8) {
        const uint32_t amin = a[0], amax = a[la - 1];
        __m512i va[8];
        for (uint32_t i = 0; i < la; ++i) va[i] = _mm512_set1_epi32(static_cast<int>(a[i]));
        uint32_t j = 0, c = 0;
        while (j + 16 <= lb) {
            if (b[j] > amax) return c;
            if (b[j + 15] >= amin) {
                const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + j));
                for (uint32_t i = 0; i < la; ++i) {
                    c += (_mm512_cmpeq_epi32_mask(va[i], vb) != 0);
                }
            }
            j += 16;
        }
        const uint32_t rem = lb - j;
        if (rem > 0 && b[j] <= amax) {
            const __mmask16 mb = static_cast<__mmask16>((1u << rem) - 1u);
            const __m512i vb = _mm512_maskz_loadu_epi32(mb, b + j);
            for (uint32_t i = 0; i < la; ++i) {
                c += (_mm512_mask_cmpeq_epi32_mask(mb, va[i], vb) != 0);
            }
        }
        return c;
    }
    uint32_t i = 0, j = 0, c = 0;
    while (i + 16 <= la && j + 16 <= lb) {
        const uint32_t amax = a[i + 15], bmax = b[j + 15];
        if (amax < b[j]) {
            i += 16;
            continue;
        }
        if (bmax < a[i]) {
            j += 16;
            continue;
        }
        const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
        __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + j));
        __mmask16 m0 = 0, m1 = 0;
        for (int lane = 0; lane < 4; ++lane) {
            __m512i vt = vb;
            m0 |= _mm512_cmpeq_epi32_mask(va, vt);
            vt = _mm512_shuffle_epi32(vt, _MM_PERM_ADCB);
            m1 |= _mm512_cmpeq_epi32_mask(va, vt);
            vt = _mm512_shuffle_epi32(vt, _MM_PERM_ADCB);
            m0 |= _mm512_cmpeq_epi32_mask(va, vt);
            vt = _mm512_shuffle_epi32(vt, _MM_PERM_ADCB);
            m1 |= _mm512_cmpeq_epi32_mask(va, vt);
            if (lane < 3) vb = _mm512_alignr_epi32(vb, vb, 4);
        }
        c += static_cast<uint32_t>(std::popcount(static_cast<unsigned>(m0 | m1)));
        i += (amax <= bmax) ? 16 : 0;
        j += (bmax <= amax) ? 16 : 0;
    }
#if defined(__AVX2__)
    return c + intersectAvx2(a + i, la - i, b + j, lb - j);
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    return c + intersectSse2(a + i, la - i, b + j, lb - j);
#else
    return c + setIntersectScalar(a + i, la - i, b + j, lb - j);
#endif
}
#endif

inline __attribute__((always_inline)) uint32_t setIntersectInline(const uint32_t* a, uint32_t la, const uint32_t* b,
                                                                  uint32_t lb) {
    if (la > lb) {
        std::swap(a, b);
        std::swap(la, lb);
    }
    if (la == 0) return 0;
    if (a[la - 1] < b[0] || b[lb - 1] < a[0]) return 0;
    if ((uint64_t)la * kGallopRatio < lb) return intersectGallop(a, la, b, lb);
#if defined(__AVX512F__)
    return intersectAvx512(a, la, b, lb);
#elif defined(__AVX2__)
    return intersectAvx2(a, la, b, lb);
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
    return intersectSse2(a, la, b, lb);
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    return intersectNeon(a, la, b, lb);
#else
    return setIntersectScalar(a, la, b, lb);
#endif
}

uint32_t setIntersect(const uint32_t* a, uint32_t la, const uint32_t* b, uint32_t lb) {
    return setIntersectInline(a, la, b, lb);
}

float setJaccardDist(const uint32_t* a, uint32_t la, const uint32_t* b, uint32_t lb) {
    if (la == 0 || lb == 0) return 1.0f;
    const uint32_t inter = setIntersectInline(a, la, b, lb);
    return 1.0f - (float)inter / (float)(la + lb - inter);
}

const char* setKernelName() {
#if defined(__AVX512F__)
    return "avx512";
#elif defined(__AVX2__)
    return "avx2";
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(ARCFLARE_DISABLE_SIMD)
    return "neon";
#else
    return "scalar";
#endif
}

// ---- 1-bit MinHash ---------------------------------------------------------------------
static inline uint32_t fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}
static inline uint32_t hashSeed(uint64_t seed, uint32_t k) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ull * (k + 1); // splitmix64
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
#if defined(__AVX512F__) || defined(__AVX2__)
    static thread_local uint64_t tl_seed = 0;
    static thread_local uint32_t tl_bits = 0;
    static thread_local std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> tl_sk;
    if (tl_seed != seed || tl_bits != bits || tl_sk.size() < bits) {
        tl_sk.resize(bits);
        for (uint32_t k = 0; k < bits; ++k) tl_sk[k] = hashSeed(seed, k);
        tl_seed = seed;
        tl_bits = bits;
    }
    const uint32_t* sk_all = tl_sk.data();
#endif
#if defined(__AVX512F__)
    for (uint32_t w = 0; w < bits / 64; ++w) out[w] = 0;
    const __m512i c1 = _mm512_set1_epi32(static_cast<int>(0x85ebca6bu));
    const __m512i c2 = _mm512_set1_epi32(static_cast<int>(0xc2b2ae35u));
    auto fm = [&](__m512i h) __attribute__((always_inline)) {
        h = _mm512_xor_si512(h, _mm512_srli_epi32(h, 16));
        h = _mm512_mullo_epi32(h, c1);
        h = _mm512_xor_si512(h, _mm512_srli_epi32(h, 13));
        h = _mm512_mullo_epi32(h, c2);
        return _mm512_xor_si512(h, _mm512_srli_epi32(h, 16));
    };
    const __m512i one = _mm512_set1_epi32(1);
    uint32_t k0 = 0;
    for (; k0 + 128 <= bits; k0 += 128) {
        const uint32_t* sk = sk_all + k0;
        const __m512i s0 = _mm512_load_si512(reinterpret_cast<const void*>(sk));
        const __m512i s1 = _mm512_load_si512(reinterpret_cast<const void*>(sk + 16));
        const __m512i s2 = _mm512_load_si512(reinterpret_cast<const void*>(sk + 32));
        const __m512i s3 = _mm512_load_si512(reinterpret_cast<const void*>(sk + 48));
        const __m512i s4 = _mm512_load_si512(reinterpret_cast<const void*>(sk + 64));
        const __m512i s5 = _mm512_load_si512(reinterpret_cast<const void*>(sk + 80));
        const __m512i s6 = _mm512_load_si512(reinterpret_cast<const void*>(sk + 96));
        const __m512i s7 = _mm512_load_si512(reinterpret_cast<const void*>(sk + 112));
        __m512i m0 = _mm512_set1_epi32(-1), m1 = m0, m2 = m0, m3 = m0;
        __m512i m4 = m0, m5 = m0, m6 = m0, m7 = m0;
        for (uint32_t i = 0; i < len; ++i) {
            const __m512i x = _mm512_set1_epi32(static_cast<int>(items[i]));
            m0 = _mm512_min_epu32(m0, fm(_mm512_xor_si512(x, s0)));
            m1 = _mm512_min_epu32(m1, fm(_mm512_xor_si512(x, s1)));
            m2 = _mm512_min_epu32(m2, fm(_mm512_xor_si512(x, s2)));
            m3 = _mm512_min_epu32(m3, fm(_mm512_xor_si512(x, s3)));
            m4 = _mm512_min_epu32(m4, fm(_mm512_xor_si512(x, s4)));
            m5 = _mm512_min_epu32(m5, fm(_mm512_xor_si512(x, s5)));
            m6 = _mm512_min_epu32(m6, fm(_mm512_xor_si512(x, s6)));
            m7 = _mm512_min_epu32(m7, fm(_mm512_xor_si512(x, s7)));
        }
        out[k0 / 64] = static_cast<uint64_t>(_mm512_test_epi32_mask(m0, one)) |
                       (static_cast<uint64_t>(_mm512_test_epi32_mask(m1, one)) << 16) |
                       (static_cast<uint64_t>(_mm512_test_epi32_mask(m2, one)) << 32) |
                       (static_cast<uint64_t>(_mm512_test_epi32_mask(m3, one)) << 48);
        out[k0 / 64 + 1] = static_cast<uint64_t>(_mm512_test_epi32_mask(m4, one)) |
                           (static_cast<uint64_t>(_mm512_test_epi32_mask(m5, one)) << 16) |
                           (static_cast<uint64_t>(_mm512_test_epi32_mask(m6, one)) << 32) |
                           (static_cast<uint64_t>(_mm512_test_epi32_mask(m7, one)) << 48);
    }
    for (; k0 + 64 <= bits; k0 += 64) {
        const uint32_t* sk = sk_all + k0;
        const __m512i s0 = _mm512_load_si512(reinterpret_cast<const void*>(sk));
        const __m512i s1 = _mm512_load_si512(reinterpret_cast<const void*>(sk + 16));
        const __m512i s2 = _mm512_load_si512(reinterpret_cast<const void*>(sk + 32));
        const __m512i s3 = _mm512_load_si512(reinterpret_cast<const void*>(sk + 48));
        __m512i m0 = _mm512_set1_epi32(-1), m1 = m0, m2 = m0, m3 = m0;
        for (uint32_t i = 0; i < len; ++i) {
            const __m512i x = _mm512_set1_epi32(static_cast<int>(items[i]));
            m0 = _mm512_min_epu32(m0, fm(_mm512_xor_si512(x, s0)));
            m1 = _mm512_min_epu32(m1, fm(_mm512_xor_si512(x, s1)));
            m2 = _mm512_min_epu32(m2, fm(_mm512_xor_si512(x, s2)));
            m3 = _mm512_min_epu32(m3, fm(_mm512_xor_si512(x, s3)));
        }
        const uint64_t g0 = static_cast<uint64_t>(_mm512_test_epi32_mask(m0, one));
        const uint64_t g1 = static_cast<uint64_t>(_mm512_test_epi32_mask(m1, one));
        const uint64_t g2 = static_cast<uint64_t>(_mm512_test_epi32_mask(m2, one));
        const uint64_t g3 = static_cast<uint64_t>(_mm512_test_epi32_mask(m3, one));
        out[k0 / 64] = g0 | (g1 << 16) | (g2 << 32) | (g3 << 48);
    }
#elif defined(__AVX2__)
    // 32 hash functions (4 ymm) per pass over the items; accumulators stay in registers.
    for (uint32_t w = 0; w < bits / 64; ++w) out[w] = 0;
    for (uint32_t k0 = 0; k0 < bits; k0 += 32) {
        const uint32_t* sk = sk_all + k0;
        const __m256i s0 = _mm256_load_si256((const __m256i*)sk), s1 = _mm256_load_si256((const __m256i*)(sk + 8)),
                      s2 = _mm256_load_si256((const __m256i*)(sk + 16)),
                      s3 = _mm256_load_si256((const __m256i*)(sk + 24));
        __m256i m0 = _mm256_set1_epi32(-1), m1 = m0, m2 = m0, m3 = m0;
        const __m256i c1 = _mm256_set1_epi32((int)0x85ebca6bu), c2 = _mm256_set1_epi32((int)0xc2b2ae35u);
        auto fm = [&](__m256i h) {
            h = _mm256_xor_si256(h, _mm256_srli_epi32(h, 16));
            h = _mm256_mullo_epi32(h, c1);
            h = _mm256_xor_si256(h, _mm256_srli_epi32(h, 13));
            h = _mm256_mullo_epi32(h, c2);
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
    uint32_t w = 0;
#if defined(__AVX512VPOPCNTDQ__)
    __m512i acc = _mm512_setzero_si512();
    for (; w + 8 <= words; w += 8) {
        const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + w));
        const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + w));
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(va, vb)));
    }
    h += static_cast<uint32_t>(_mm512_reduce_add_epi64(acc));
#endif
    for (; w + 4 <= words; w += 4) {
        h += static_cast<uint32_t>(std::popcount(a[w] ^ b[w])) +
             static_cast<uint32_t>(std::popcount(a[w + 1] ^ b[w + 1])) +
             static_cast<uint32_t>(std::popcount(a[w + 2] ^ b[w + 2])) +
             static_cast<uint32_t>(std::popcount(a[w + 3] ^ b[w + 3]));
    }
    for (; w < words; ++w) h += static_cast<uint32_t>(std::popcount(a[w] ^ b[w]));
    return h;
}

// ---- index -----------------------------------------------------------------------------
namespace {

constexpr uint32_t kNone = 0xFFFFFFFFu;
constexpr uint32_t kCand = 32; // NN-descent new/old sample cap per node (fwd and rev each)

inline int resolveThreads(int n) {
#ifdef _OPENMP
    return n > 0 ? n : omp_get_max_threads();
#else
    (void)n;
    return 1;
#endif
}

inline uint32_t popcnt512(const uint64_t* __restrict a, const uint64_t* __restrict b) {
#if defined(__AVX512VPOPCNTDQ__) && defined(__AVX512F__)
    const __m512i va = _mm512_loadu_si512(a);
    const __m512i vb = _mm512_loadu_si512(b);
    return static_cast<uint32_t>(_mm512_reduce_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(va, vb))));
#else
    return static_cast<uint32_t>(std::popcount(a[0] & b[0]) + std::popcount(a[1] & b[1]) + std::popcount(a[2] & b[2]) +
                                 std::popcount(a[3] & b[3]) + std::popcount(a[4] & b[4]) + std::popcount(a[5] & b[5]) +
                                 std::popcount(a[6] & b[6]) + std::popcount(a[7] & b[7]));
#endif
}

inline void popcnt512_4x(const uint64_t* __restrict q_head, const uint64_t* __restrict h0,
                         const uint64_t* __restrict h1, const uint64_t* __restrict h2, const uint64_t* __restrict h3,
                         uint32_t out[4]) {
#if defined(__AVX512VPOPCNTDQ__) && defined(__AVX512F__)
    const __m512i vq = _mm512_loadu_si512(q_head);
    auto p256 = [&](const uint64_t* h) __attribute__((always_inline)) -> __m256i {
        const __m512i pc = _mm512_popcnt_epi64(_mm512_and_si512(vq, _mm512_loadu_si512(h)));
        return _mm256_add_epi64(_mm512_castsi512_si256(pc), _mm512_extracti64x4_epi64(pc, 1));
    };
    const __m256i c0 = p256(h0), c1 = p256(h1), c2 = p256(h2), c3 = p256(h3);
    const __m256i p01 = _mm256_add_epi64(_mm256_unpacklo_epi64(c0, c1), _mm256_unpackhi_epi64(c0, c1));
    const __m256i p23 = _mm256_add_epi64(_mm256_unpacklo_epi64(c2, c3), _mm256_unpackhi_epi64(c2, c3));
    const __m128i s01 = _mm_add_epi64(_mm256_castsi256_si128(p01), _mm256_extracti128_si256(p01, 1));
    const __m128i s23 = _mm_add_epi64(_mm256_castsi256_si128(p23), _mm256_extracti128_si256(p23, 1));
    out[0] = static_cast<uint32_t>(_mm_cvtsi128_si64(s01));
    out[1] = static_cast<uint32_t>(_mm_cvtsi128_si64(_mm_srli_si128(s01, 8)));
    out[2] = static_cast<uint32_t>(_mm_cvtsi128_si64(s23));
    out[3] = static_cast<uint32_t>(_mm_cvtsi128_si64(_mm_srli_si128(s23, 8)));
#elif defined(__AVX2__)
    const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_head));
    const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q_head + 4));
    const __m256i m0F = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2,
                                         2, 3, 2, 3, 3, 4);
    auto pop64_bytes = [&](__m256i v) __attribute__((always_inline)) -> __m256i {
        const __m256i lo = _mm256_and_si256(v, m0F);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
        return _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
    };
    auto p256 = [&](const uint64_t* h) __attribute__((always_inline)) -> __m256i {
        const __m256i a0 = _mm256_and_si256(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h)));
        const __m256i a1 = _mm256_and_si256(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h + 4)));
        return _mm256_sad_epu8(_mm256_add_epi8(pop64_bytes(a0), pop64_bytes(a1)), zero);
    };
    const __m256i c0 = p256(h0), c1 = p256(h1), c2 = p256(h2), c3 = p256(h3);
    const __m256i p01 = _mm256_add_epi64(_mm256_unpacklo_epi64(c0, c1), _mm256_unpackhi_epi64(c0, c1));
    const __m256i p23 = _mm256_add_epi64(_mm256_unpacklo_epi64(c2, c3), _mm256_unpackhi_epi64(c2, c3));
    const __m128i s01 = _mm_add_epi64(_mm256_castsi256_si128(p01), _mm256_extracti128_si256(p01, 1));
    const __m128i s23 = _mm_add_epi64(_mm256_castsi256_si128(p23), _mm256_extracti128_si256(p23, 1));
    out[0] = static_cast<uint32_t>(_mm_cvtsi128_si64(s01));
    out[1] = static_cast<uint32_t>(_mm_cvtsi128_si64(_mm_srli_si128(s01, 8)));
    out[2] = static_cast<uint32_t>(_mm_cvtsi128_si64(s23));
    out[3] = static_cast<uint32_t>(_mm_cvtsi128_si64(_mm_srli_si128(s23, 8)));
#else
    out[0] = popcnt512(q_head, h0);
    out[1] = popcnt512(q_head, h1);
    out[2] = popcnt512(q_head, h2);
    out[3] = popcnt512(q_head, h3);
#endif
}

inline uint32_t intersectSortedU16U32(const uint16_t* a, uint32_t la, const uint32_t* b, uint32_t lb) {
    if (la == 0 || lb == 0) return 0;
    if (static_cast<uint32_t>(a[la - 1]) < b[0] || b[lb - 1] < static_cast<uint32_t>(a[0])) return 0;
    uint32_t c = 0, i = 0, j = 0;
    if (la * 8 < lb) {
        while (i < la && j < lb) {
            const uint32_t t = a[i];
            if (b[j] < t) {
                uint32_t step = 1;
                while (j + step < lb && b[j + step] < t) step <<= 1;
                const uint32_t lo = j + (step >> 1), hi = std::min(lb, j + step);
                j = static_cast<uint32_t>(std::lower_bound(b + lo, b + hi, t) - b);
            }
            if (j < lb && b[j] == t) {
                ++c;
                ++j;
            }
            ++i;
        }
    } else if (lb * 8 < la) {
        while (i < la && j < lb) {
            const uint32_t t = b[j];
            if (t <= 65535u) {
                const uint16_t t16 = static_cast<uint16_t>(t);
                if (a[i] < t16) {
                    uint32_t step = 1;
                    while (i + step < la && a[i + step] < t16) step <<= 1;
                    const uint32_t lo = i + (step >> 1), hi = std::min(la, i + step);
                    i = static_cast<uint32_t>(std::lower_bound(a + lo, a + hi, t16) - a);
                }
                if (i < la && a[i] == t16) {
                    ++c;
                    ++i;
                }
            }
            ++j;
        }
    } else {
#if defined(__AVX512F__)
        while (i + 16 <= la && j + 16 <= lb) {
            const uint32_t amax = a[i + 15], bmax = b[j + 15];
            if (amax < b[j]) {
                i += 16;
                continue;
            }
            if (bmax < a[i]) {
                j += 16;
                continue;
            }
            const __m512i va = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)));
            __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + j));
            __mmask16 m0 = 0, m1 = 0;
            for (int lane = 0; lane < 4; ++lane) {
                __m512i vt = vb;
                m0 |= _mm512_cmpeq_epi32_mask(va, vt);
                vt = _mm512_shuffle_epi32(vt, _MM_PERM_ADCB);
                m1 |= _mm512_cmpeq_epi32_mask(va, vt);
                vt = _mm512_shuffle_epi32(vt, _MM_PERM_ADCB);
                m0 |= _mm512_cmpeq_epi32_mask(va, vt);
                vt = _mm512_shuffle_epi32(vt, _MM_PERM_ADCB);
                m1 |= _mm512_cmpeq_epi32_mask(va, vt);
                if (lane < 3) vb = _mm512_alignr_epi32(vb, vb, 4);
            }
            c += static_cast<uint32_t>(std::popcount(static_cast<unsigned>(m0 | m1)));
            i += (amax <= bmax) ? 16 : 0;
            j += (bmax <= amax) ? 16 : 0;
        }
#endif
#if defined(__AVX2__)
        while (i + 8 <= la && j + 8 <= lb) {
            const uint32_t amax = a[i + 7], bmax = b[j + 7];
            if (amax < b[j]) {
                i += 8;
                continue;
            }
            if (bmax < a[i]) {
                j += 8;
                continue;
            }
            const __m256i va = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
            __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + j));
            __m256i m = _mm256_cmpeq_epi32(va, vb);
            vb = _mm256_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
            m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
            vb = _mm256_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
            m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
            vb = _mm256_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
            m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
            vb = _mm256_permute2x128_si256(vb, vb, 0x01);
            m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
            vb = _mm256_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
            m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
            vb = _mm256_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
            m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
            vb = _mm256_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
            m = _mm256_or_si256(m, _mm256_cmpeq_epi32(va, vb));
            c +=
                static_cast<uint32_t>(std::popcount(static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(m)))));
            i += (amax <= bmax) ? 8 : 0;
            j += (bmax <= amax) ? 8 : 0;
        }
#endif
#if (defined(__SSE4_1__) && !defined(ARCFLARE_DISABLE_SIMD)) || defined(__AVX2__)
        while (i + 4 <= la && j + 4 <= lb) {
            const uint32_t amax = a[i + 3], bmax = b[j + 3];
            if (amax < b[j]) {
                i += 4;
                continue;
            }
            if (bmax < a[i]) {
                j += 4;
                continue;
            }
            const __m128i va = _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + i)));
            __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + j));
            __m128i m = _mm_cmpeq_epi32(va, vb);
            vb = _mm_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
            m = _mm_or_si128(m, _mm_cmpeq_epi32(va, vb));
            vb = _mm_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
            m = _mm_or_si128(m, _mm_cmpeq_epi32(va, vb));
            vb = _mm_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
            m = _mm_or_si128(m, _mm_cmpeq_epi32(va, vb));
            c += static_cast<uint32_t>(std::popcount(static_cast<unsigned>(_mm_movemask_ps(_mm_castsi128_ps(m)))));
            i += (amax <= bmax) ? 4 : 0;
            j += (bmax <= amax) ? 4 : 0;
        }
#elif defined(__SSE2__) && !defined(ARCFLARE_DISABLE_SIMD)
        const __m128i zero = _mm_setzero_si128();
        while (i + 4 <= la && j + 4 <= lb) {
            const uint32_t amax = a[i + 3], bmax = b[j + 3];
            if (amax < b[j]) {
                i += 4;
                continue;
            }
            if (bmax < a[i]) {
                j += 4;
                continue;
            }
            const __m128i va = _mm_unpacklo_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + i)), zero);
            __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + j));
            __m128i m = _mm_cmpeq_epi32(va, vb);
            vb = _mm_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
            m = _mm_or_si128(m, _mm_cmpeq_epi32(va, vb));
            vb = _mm_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
            m = _mm_or_si128(m, _mm_cmpeq_epi32(va, vb));
            vb = _mm_shuffle_epi32(vb, _MM_SHUFFLE(0, 3, 2, 1));
            m = _mm_or_si128(m, _mm_cmpeq_epi32(va, vb));
            c += static_cast<uint32_t>(std::popcount(static_cast<unsigned>(_mm_movemask_ps(_mm_castsi128_ps(m)))));
            i += (amax <= bmax) ? 4 : 0;
            j += (bmax <= amax) ? 4 : 0;
        }
#endif
        while (i < la && j < lb) {
            const uint32_t va = a[i], vb = b[j];
            c += (va == vb);
            i += (va <= vb);
            j += (vb <= va);
        }
    }
    return c;
}

struct alignas(64) SpinLock {
    std::atomic<uint8_t> f{0};
    void lock() {
        for (;;) {
            if (!f.exchange(1, std::memory_order_acquire)) return;
            while (f.load(std::memory_order_relaxed)) af_cpu_relax();
        }
    }
    void unlock() { f.store(0, std::memory_order_release); }
};

struct SetData {
    SetIndexParams p;
    uint32_t n = 0;
    uint32_t medoid = 0;
    std::vector<uint32_t> landmarks;
    uint32_t W = 0;                                          // sig words per node (0 = no signatures)
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> sig;   // n*W (transient until buildRuntimeView)
    std::vector<uint64_t> off;                               // n+1
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> items; // CSR, rows strictly ascending
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> adj;   // n*R, kNone padded

    const uint32_t* row(uint32_t i) const { return items.data() + off[i]; }
    uint32_t len(uint32_t i) const { return (uint32_t)(off[i + 1] - off[i]); }
    float dist(uint32_t a, uint32_t b) const { return setJaccardDist(row(a), len(a), row(b), len(b)); }

    // Runtime BFS-ordered view with co-located neighbor Bloom/length metadata (not serialized).
    uint32_t medoid_r = 0;
    uint32_t max_item_r = 0;
    std::vector<uint32_t> landmarks_r;
    std::vector<uint32_t> perm_new_to_orig;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> off_r;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> len_r;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> items_r;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> adj_r;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> sig_r;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> nsig_r;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> bloom_r;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> nbr_bloom;
    std::vector<uint16_t, AlignedAlloc<uint16_t, 64>> nbr_len;
    bool use_head512 = false;
    bool use_tail16 = false;
    struct NodeMeta {
        uint64_t tail_off;
        uint32_t len;
        uint32_t tail_len;
    };
    std::vector<int16_t> item_to_head;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> head512;
    std::vector<NodeMeta, AlignedAlloc<NodeMeta, 64>> meta_r;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> lm_head512;
    std::vector<NodeMeta, AlignedAlloc<NodeMeta, 64>> lm_meta;
    struct NodeRange {
        uint32_t min_item;
        uint32_t max_item;
    };
    std::vector<NodeRange, AlignedAlloc<NodeRange, 64>> range_r;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> tail_off;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> tail_len;
    std::vector<uint16_t, AlignedAlloc<uint16_t, 64>> tail_u16;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> tail_u32;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> inv_off;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> inv_ids;
    const uint32_t* rowR(uint32_t i) const { return items_r.data() + off_r[i]; }
};

} // namespace

struct SetIndex::Impl : SetData {};

namespace {

// Per-thread search scratch. `epoch` only grows, so stale `vis` entries (even from another
// index) are always < the current epoch.
struct Scratch {
    std::vector<uint16_t, AlignedAlloc<uint16_t, 64>> vis;
    uint16_t epoch = 0;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> q;
    struct C {
        float d;
        uint32_t id_done;
        uint32_t id() const noexcept { return id_done & 0x7FFFFFFFu; }
        bool done() const noexcept { return (id_done >> 31) != 0; }
        void set_done() noexcept { id_done |= 0x80000000u; }
    };
    std::vector<C> pool;
    std::vector<std::pair<float, uint32_t>> lm;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> qsig;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> qbits;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> q_tail;
    std::vector<std::pair<float, uint32_t>> extra;
    // Insert into the ascending bounded pool; returns the insert position or SIZE_MAX if rejected.
    size_t add(size_t ef, uint32_t id, float d) {
        const size_t n = pool.size();
        if (n >= ef && d >= pool.back().d) return SIZE_MAX;
        size_t lo = 0, hi = n;
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (pool[mid].d > d)
                hi = mid;
            else
                lo = mid + 1;
        }
        const size_t new_n = (n < ef) ? (n + 1) : ef;
        pool.resize(new_n);
        if (lo + 1 < new_n) std::memmove(pool.data() + lo + 1, pool.data() + lo, (new_n - lo - 1) * sizeof(C));
        pool[lo] = {d, id};
        return lo;
    }
};
thread_local Scratch tls;

void ingest(SetData& I, const uint64_t* offsets, const uint32_t* items, uint32_t n, int nt) {
#ifndef _OPENMP
    (void)nt;
#endif
    I.n = n;
    std::vector<uint32_t> tmp(items, items + offsets[n]);
    std::vector<uint32_t> lens(n);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(static)
#endif
    for (int64_t i = 0; i < (int64_t)n; ++i) {
        uint32_t* b = tmp.data() + offsets[i];
        uint32_t* e = tmp.data() + offsets[i + 1];
        if (!std::is_sorted(b, e, std::less_equal<uint32_t>())) { // not strictly ascending
            std::sort(b, e);
            e = std::unique(b, e);
        }
        lens[i] = (uint32_t)(e - b);
    }
    I.off.resize((size_t)n + 1);
    I.off[0] = 0;
    for (uint32_t i = 0; i < n; ++i) I.off[i + 1] = I.off[i] + lens[i];
    I.items.resize(I.off[n]);
    for (uint32_t i = 0; i < n; ++i)
        std::copy(tmp.data() + offsets[i], tmp.data() + offsets[i] + lens[i], I.items.data() + I.off[i]);
}

uint32_t pickMedoid(const SetData& I) {
    if (I.n <= 2) return 0;
    std::mt19937_64 rng(I.p.seed ^ 0xA5A5ull);
    const uint32_t nc = std::min<uint32_t>(128, I.n), ns = std::min<uint32_t>(256, I.n);
    std::vector<uint32_t> smp(ns);
    for (auto& x : smp) x = (uint32_t)(rng() % I.n);
    uint32_t best = 0;
    double bm = 1e30;
    for (uint32_t c = 0; c < nc; ++c) {
        const uint32_t v = (uint32_t)(rng() % I.n);
        double m = 0;
        for (uint32_t u : smp) m += I.dist(v, u);
        if (m < bm) {
            bm = m;
            best = v;
        }
    }
    return best;
}

// Farthest-first landmarks (max-min exact distance), starting from the medoid. A kNN graph of
// clustered data is not connected, so a single entry point cannot reach every region.
// Deterministic for any `nt`: mind[v] depends only on v, and the argmax ties break to the smallest
// id both inside a thread and in the cross-thread reduction (same pick as the serial scan).
void pickLandmarks(SetData& I, int nt) {
#ifndef _OPENMP
    (void)nt;
#endif
    I.landmarks.clear();
    const uint32_t E = std::min(I.p.n_landmark, I.n);
    if (E == 0) return;
    std::vector<float> mind(I.n, 2.0f);
    uint32_t cur = I.medoid;
    for (uint32_t e = 0; e < E; ++e) {
        I.landmarks.push_back(cur);
        uint32_t nxt = cur;
        float far = -1.f;
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
        {
            uint32_t lv = UINT32_MAX;
            float lf = -1.f;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (int64_t i = 0; i < (int64_t)I.n; ++i) {
                const uint32_t v = (uint32_t)i;
                mind[v] = std::min(mind[v], I.dist(cur, v));
                if (mind[v] > lf || (mind[v] == lf && v < lv)) {
                    lf = mind[v];
                    lv = v;
                }
            }
#ifdef _OPENMP
#pragma omp critical(af_setidx_landmark)
#endif
            if (lf > far || (lf == far && lv < nxt)) {
                far = lf;
                nxt = lv;
            }
        }
        if (far <= 0.f) break; // everything covered (duplicates only)
        cur = nxt;
    }
}

// NN-descent on exact Jaccard. Returns per-node ascending (dist, id) lists of width K.
void nnDescent(const SetData& I, uint32_t K, int nt, std::vector<uint32_t>& nid, std::vector<float>& nd) {
#ifndef _OPENMP
    (void)nt;
#endif
    const uint32_t n = I.n;
    nid.assign((size_t)n * K, 0);
    nd.assign((size_t)n * K, 0.f);
    std::vector<uint8_t> flag((size_t)n * K, 1);
    std::vector<std::atomic<float>> worst(n);
    constexpr uint32_t kLockMask = 4095u;
    std::vector<SpinLock> lk(kLockMask + 1u);

    auto splitmix64 = [](uint64_t& st) __attribute__((always_inline)) -> uint64_t {
        st += 0x9e3779b97f4a7c15ULL;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };

#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
        std::vector<std::pair<float, uint32_t>> c;
        c.reserve(K);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 256)
#endif
        for (int64_t v = 0; v < (int64_t)n; ++v) {
            uint64_t rng_st = I.p.seed * 1000003ull + static_cast<uint64_t>(v) + 1ULL;
            c.clear();
            while (c.size() < K) {
                const uint32_t u = static_cast<uint32_t>(splitmix64(rng_st) % n);
                if (u == static_cast<uint32_t>(v)) continue;
                bool dup = false;
                for (auto& e : c) dup |= (e.second == u);
                if (!dup) c.push_back({I.dist(static_cast<uint32_t>(v), u), u});
            }
            std::sort(c.begin(), c.end());
            for (uint32_t j = 0; j < K; ++j) {
                nd[(size_t)v * K + j] = c[j].first;
                nid[(size_t)v * K + j] = c[j].second;
            }
            worst[v].store(c[K - 1].first, std::memory_order_relaxed);
        }
    }

    auto tryInsert = [&](uint32_t a, uint32_t b, float d) -> int {
        if (d >= worst[a].load(std::memory_order_relaxed)) return 0;
        lk[a & kLockMask].lock();
        uint32_t* ids = &nid[(size_t)a * K];
        float* ds = &nd[(size_t)a * K];
        uint8_t* fl = &flag[(size_t)a * K];
        int ok = 0;
        if (d < ds[K - 1]) {
            bool dup = false;
            for (uint32_t j = 0; j < K; ++j) dup |= (ids[j] == b);
            if (!dup) {
                uint32_t pos = K - 1;
                while (pos > 0 && ds[pos - 1] > d) {
                    ds[pos] = ds[pos - 1];
                    ids[pos] = ids[pos - 1];
                    fl[pos] = fl[pos - 1];
                    --pos;
                }
                ds[pos] = d;
                ids[pos] = b;
                fl[pos] = 1;
                worst[a].store(ds[K - 1], std::memory_order_relaxed);
                ok = 1;
            }
        }
        lk[a & kLockMask].unlock();
        return ok;
    };

    std::vector<std::vector<uint32_t>> nf(n), of(n), nr(n), orr(n);
    for (uint32_t it = 0; it < I.p.nnd_iters; ++it) {
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
        {
            std::vector<uint32_t> fi;
            fi.reserve(K);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int64_t vv = 0; vv < (int64_t)n; ++vv) {
                const uint32_t v = static_cast<uint32_t>(vv);
                nf[v].clear();
                of[v].clear();
                nr[v].clear();
                orr[v].clear();
                uint64_t vrng_st = I.p.seed + 77ull * (it + 1) + static_cast<uint64_t>(v) * 1315423911ull + 1ULL;
                fi.clear();
                for (uint32_t j = 0; j < K; ++j) {
                    if (flag[(size_t)v * K + j])
                        fi.push_back(j);
                    else if (of[v].size() < kCand)
                        of[v].push_back(nid[(size_t)v * K + j]);
                }
                if (fi.size() > kCand) {
                    for (uint32_t t = 0; t < kCand; ++t)
                        std::swap(fi[t], fi[t + splitmix64(vrng_st) % (fi.size() - t)]);
                    fi.resize(kCand);
                }
                for (uint32_t j : fi) {
                    nf[v].push_back(nid[(size_t)v * K + j]);
                    flag[(size_t)v * K + j] = 0;
                }
            }
        }
        uint64_t rng_st = I.p.seed + 77ull * (it + 1) + 1ULL;
        // reverse lists with reservoir cap
        std::vector<uint32_t> seenN(n, 0), seenO(n, 0);
        for (uint32_t v = 0; v < n; ++v) {
            for (uint32_t u : nf[v]) {
                if (nr[u].size() < kCand)
                    nr[u].push_back(v);
                else {
                    const uint64_t j = splitmix64(rng_st) % (++seenN[u] + kCand);
                    if (j < kCand) nr[u][j] = v;
                }
            }
            for (uint32_t u : of[v]) {
                if (orr[u].size() < kCand)
                    orr[u].push_back(v);
                else {
                    const uint64_t j = splitmix64(rng_st) % (++seenO[u] + kCand);
                    if (j < kCand) orr[u][j] = v;
                }
            }
        }
        std::atomic<uint64_t> updates{0};
        auto dist_if_needed = [&](uint32_t x, uint32_t y) -> float {
            const uint32_t lx = I.len(x), ly = I.len(y);
            const uint32_t mx = std::max(lx, ly);
            if (mx > 0) {
                const float lb = 1.0f - static_cast<float>(std::min(lx, ly)) / static_cast<float>(mx);
                if (lb >= worst[x].load(std::memory_order_relaxed) && lb >= worst[y].load(std::memory_order_relaxed)) {
                    return 2.0f;
                }
            }
            return I.dist(x, y);
        };
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
        {
            std::vector<uint32_t> N, O;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
            for (int64_t v = 0; v < (int64_t)n; ++v) {
                N.assign(nf[v].begin(), nf[v].end());
                N.insert(N.end(), nr[v].begin(), nr[v].end());
                O.assign(of[v].begin(), of[v].end());
                O.insert(O.end(), orr[v].begin(), orr[v].end());
                uint64_t c = 0;
                for (size_t i = 0; i < N.size(); ++i) {
                    const uint32_t a = N[i];
                    for (size_t j = i + 1; j < N.size(); ++j) {
                        const uint32_t b = N[j];
                        if (a == b) continue;
                        const float d = dist_if_needed(a, b);
                        if (d <= 1.0f) c += tryInsert(a, b, d) + tryInsert(b, a, d);
                    }
                    for (uint32_t o : O) {
                        if (a == o) continue;
                        const float d = dist_if_needed(a, o);
                        if (d <= 1.0f) c += tryInsert(a, o, d) + tryInsert(o, a, d);
                    }
                }
                updates.fetch_add(c, std::memory_order_relaxed);
            }
        }
        if ((double)updates.load() < (double)I.p.nnd_delta * n * K) break;
    }
}

// Node signatures and the per-node inline copy of each neighbor's signature (zero for padding).
void buildSigs(SetData& I, int nt) {
#ifndef _OPENMP
    (void)nt;
#endif
    I.W = I.p.sig_bits / 64;
    const uint32_t n = I.n, W = I.W;
    I.sig.assign((size_t)n * W, 0);
#ifdef _OPENMP
#pragma omp parallel for if (nt > 1 && n >= 2048) num_threads(nt) schedule(static)
#endif
    for (int64_t v = 0; v < (int64_t)n; ++v)
        minhashSig(I.row((uint32_t)v), I.len((uint32_t)v), I.p.sig_bits, I.p.seed, &I.sig[(size_t)v * W]);
}

void buildGraph(SetData& I, int nt) {
    const uint32_t n = I.n, R = I.p.R;
    I.adj.assign((size_t)n * R, kNone);
    if (n < 2) return;
    const uint32_t K = std::min<uint32_t>(I.p.nn_k, n - 1);
    std::vector<uint32_t> nid;
    std::vector<float> nd;
    nnDescent(I, K, nt, nid, nd);

    using Cd = std::pair<uint32_t, float>;
    std::vector<std::vector<Cd>> rev(n);
    for (uint32_t v = 0; v < n; ++v)
        for (uint32_t j = 0; j < K; ++j) rev[nid[(size_t)v * K + j]].push_back({v, nd[(size_t)v * K + j]});

    AlphaRNGPruner pruner(I.p.alpha, 0.0f);
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
    {
        std::vector<Cd> c;
        c.reserve(2 * K);
#pragma omp for schedule(dynamic, 64)
#else
    {
        std::vector<Cd> c;
        c.reserve(2 * K);
#endif
        for (int64_t v = 0; v < (int64_t)n; ++v) {
            c.clear();
            for (uint32_t j = 0; j < K; ++j) c.push_back({nid[(size_t)v * K + j], nd[(size_t)v * K + j]});
            c.insert(c.end(), rev[v].begin(), rev[v].end());
            std::sort(c.begin(), c.end(), [](const Cd& a, const Cd& b) {
                return a.second != b.second ? a.second < b.second : a.first < b.first;
            });
            c.erase(std::unique(c.begin(), c.end(), [](const Cd& a, const Cd& b) { return a.first == b.first; }),
                    c.end());
            if (c.size() > 3 * (size_t)K) c.resize(3 * (size_t)K);
            auto kept = pruner.prune(c, 0.0f, [&](uint32_t a, uint32_t b) { return I.dist(a, b); }, R);
            if (kept.size() > R) kept.resize(R);
            std::copy(kept.begin(), kept.end(), I.adj.data() + (size_t)v * R);
        }
    }
}

void buildRuntimeView(SetData& I, int nt) {
#ifndef _OPENMP
    (void)nt;
#endif
    const uint32_t n = I.n, R = I.p.R, W = I.W;
    if (n == 0) {
        I.medoid_r = 0;
        I.max_item_r = 0;
        I.landmarks_r.clear();
        I.perm_new_to_orig.clear();
        I.off_r.assign(1, 0);
        I.len_r.clear();
        I.items_r.clear();
        I.adj_r.clear();
        I.sig_r.clear();
        I.nsig_r.clear();
        I.bloom_r.clear();
        I.nbr_bloom.clear();
        I.nbr_len.clear();
        I.use_head512 = false;
        I.use_tail16 = false;
        I.item_to_head.clear();
        I.head512.clear();
        I.meta_r.clear();
        I.lm_head512.clear();
        I.lm_meta.clear();
        I.range_r.clear();
        I.tail_off.clear();
        I.tail_len.clear();
        I.tail_u16.clear();
        I.tail_u32.clear();
        I.inv_off.clear();
        I.inv_ids.clear();
        return;
    }
    std::vector<uint32_t> o2n(n, kNone);
    I.perm_new_to_orig.resize(n);
    uint32_t next = 0;
    auto push_bfs = [&](uint32_t orig) {
        if (o2n[orig] != kNone) return;
        o2n[orig] = next;
        I.perm_new_to_orig[next++] = orig;
    };
    push_bfs(I.medoid);
    for (size_t h = 0; h < next; ++h) {
        const uint32_t uo = I.perm_new_to_orig[h];
        const uint32_t* a = I.adj.data() + (size_t)uo * R;
        for (uint32_t j = 0; j < R && a[j] != kNone; ++j) push_bfs(a[j]);
    }
    for (uint32_t s = 0; s < n; ++s) {
        if (o2n[s] != kNone) continue;
        size_t h = next;
        push_bfs(s);
        for (; h < next; ++h) {
            const uint32_t uo = I.perm_new_to_orig[h];
            const uint32_t* a = I.adj.data() + (size_t)uo * R;
            for (uint32_t j = 0; j < R && a[j] != kNone; ++j) push_bfs(a[j]);
        }
    }

    I.medoid_r = o2n[I.medoid];
    I.landmarks_r.resize(I.landmarks.size());
    for (size_t i = 0; i < I.landmarks.size(); ++i) I.landmarks_r[i] = o2n[I.landmarks[i]];

    I.off_r.assign((size_t)n + 1, 0);
    I.len_r.resize(n);
    I.bloom_r.assign(n, 0ULL);
    for (uint32_t ni = 0; ni < n; ++ni) {
        const uint32_t orig = I.perm_new_to_orig[ni];
        const uint32_t l = I.len(orig);
        I.len_r[ni] = l;
        I.off_r[ni + 1] = I.off_r[ni] + l;
    }
    I.items_r.assign(I.off_r[n], 0);
    I.range_r.resize(n);
    uint32_t max_it = 0;
#ifdef _OPENMP
#pragma omp parallel for if (nt > 1 && n >= 2048) num_threads(nt) schedule(static) reduction(max : max_it)
#endif
    for (int64_t ni = 0; ni < (int64_t)n; ++ni) {
        const uint32_t u = (uint32_t)ni;
        const uint32_t orig = I.perm_new_to_orig[u];
        const uint32_t l = I.len_r[u];
        const uint32_t* src = I.row(orig);
        uint32_t* dst = I.items_r.data() + I.off_r[u];
        I.range_r[u] = (l > 0) ? SetData::NodeRange{src[0], src[l - 1]} : SetData::NodeRange{UINT32_MAX, 0u};
        uint64_t bm = 0;
        for (uint32_t k = 0; k < l; ++k) {
            const uint32_t x = src[k];
            dst[k] = x;
            bm |= (1ULL << (fmix32(x) & 63));
            if (x > max_it) max_it = x;
        }
        I.bloom_r[u] = bm;
    }
    I.max_item_r = max_it;

    I.adj_r.assign((size_t)n * R, kNone);
    // +8 zero-pad so 8-wide 512-bit neighbor Bloom & uint16 length loads stay strictly in bounds even when R % 8 != 0.
    I.nbr_bloom.assign((size_t)n * R + 8, 0ULL);
    I.nbr_len.assign((size_t)n * R + 8, uint16_t(0));
#ifdef _OPENMP
#pragma omp parallel for if (nt > 1 && n >= 2048) num_threads(nt) schedule(static)
#endif
    for (int64_t ni = 0; ni < (int64_t)n; ++ni) {
        const uint32_t u = (uint32_t)ni;
        const uint32_t orig = I.perm_new_to_orig[u];
        const uint32_t* src_a = I.adj.data() + (size_t)orig * R;
        uint32_t* dst_a = I.adj_r.data() + (size_t)u * R;
        uint64_t* dst_bm = I.nbr_bloom.data() + (size_t)u * R;
        uint16_t* dst_ln = I.nbr_len.data() + (size_t)u * R;
        for (uint32_t j = 0; j < R; ++j) {
            if (src_a[j] == kNone) break;
            const uint32_t vn = o2n[src_a[j]];
            dst_a[j] = vn;
            dst_bm[j] = I.bloom_r[vn];
            const uint32_t lv = I.len_r[vn];
            dst_ln[j] = (uint16_t)(lv >= 65535u ? 65535u : lv);
        }
    }

    if (W) {
        I.sig_r.assign((size_t)n * W, 0ULL);
        I.nsig_r.assign((size_t)n * R * W, 0ULL);
#ifdef _OPENMP
#pragma omp parallel for if (nt > 1 && n >= 2048) num_threads(nt) schedule(static)
#endif
        for (int64_t ni = 0; ni < (int64_t)n; ++ni) {
            const uint32_t u = (uint32_t)ni;
            std::memcpy(&I.sig_r[(size_t)u * W], &I.sig[(size_t)I.perm_new_to_orig[u] * W], (size_t)W * 8);
        }
        std::vector<uint64_t, AlignedAlloc<uint64_t, 64>>().swap(I.sig);
#ifdef _OPENMP
#pragma omp parallel for if (nt > 1 && n >= 2048) num_threads(nt) schedule(static)
#endif
        for (int64_t ni = 0; ni < (int64_t)n; ++ni) {
            const uint32_t u = (uint32_t)ni;
            const uint32_t* a = I.adj_r.data() + (size_t)u * R;
            for (uint32_t j = 0; j < R && a[j] != kNone; ++j)
                std::memcpy(&I.nsig_r[((size_t)u * R + j) * W], &I.sig_r[(size_t)a[j] * W], (size_t)W * 8);
        }
    } else {
        I.sig_r.clear();
        I.nsig_r.clear();
    }

    I.use_head512 = false;
    I.use_tail16 = false;
    I.item_to_head.clear();
    I.head512.clear();
    I.meta_r.clear();
    I.lm_head512.clear();
    I.lm_meta.clear();
    I.tail_off.clear();
    I.tail_len.clear();
    I.tail_u16.clear();
    I.tail_u32.clear();
    I.inv_off.clear();
    I.inv_ids.clear();
    if (W == 0 && n >= 256 && I.max_item_r <= 262144u) {
        const uint32_t U = I.max_item_r + 1u;
        std::vector<uint32_t> freq(U, 0u);
        for (uint32_t x : I.items_r) ++freq[x];
        I.inv_off.assign(static_cast<size_t>(U) + 1u, 0u);
        for (uint32_t x = 0; x < U; ++x) I.inv_off[x + 1u] = I.inv_off[x] + freq[x];
        I.inv_ids.resize(I.inv_off[U]);
        {
            std::vector<uint32_t> cur_off(I.inv_off.begin(), I.inv_off.begin() + U);
            for (uint32_t u = 0; u < n; ++u) {
                const uint32_t l = I.len_r[u];
                const uint32_t* rv = I.rowR(u);
                for (uint32_t k = 0; k < l; ++k) I.inv_ids[cur_off[rv[k]]++] = u;
            }
        }
        std::vector<std::pair<uint32_t, uint32_t>> top;
        top.reserve(U);
        for (uint32_t x = 0; x < U; ++x) {
            if (freq[x] > 0) top.push_back({freq[x], x});
        }
        const uint32_t k_head = std::min<uint32_t>(512u, static_cast<uint32_t>(top.size()));
        if (k_head > 0) {
            std::partial_sort(top.begin(), top.begin() + k_head, top.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            I.item_to_head.assign(U, int16_t(-1));
            for (uint32_t h = 0; h < k_head; ++h) I.item_to_head[top[h].second] = static_cast<int16_t>(h);
            I.head512.assign(static_cast<size_t>(n) * 8u, 0ULL);
            I.tail_len.assign(n, 0u);
            I.tail_off.assign(static_cast<size_t>(n) + 1u, 0ULL);
            const int16_t* i2h = I.item_to_head.data();
#ifdef _OPENMP
#pragma omp parallel for if (nt > 1 && n >= 2048) num_threads(nt) schedule(static)
#endif
            for (int64_t ni = 0; ni < (int64_t)n; ++ni) {
                const uint32_t u = static_cast<uint32_t>(ni);
                const uint32_t l = I.len_r[u];
                const uint32_t* rv = I.rowR(u);
                uint64_t* hm = I.head512.data() + static_cast<size_t>(u) * 8u;
                uint32_t tl = 0;
                for (uint32_t k = 0; k < l; ++k) {
                    const int16_t b = i2h[rv[k]];
                    if (b >= 0)
                        hm[static_cast<uint32_t>(b) >> 6] |= (1ULL << (b & 63));
                    else
                        ++tl;
                }
                I.tail_len[u] = tl;
            }
            for (uint32_t u = 0; u < n; ++u) I.tail_off[u + 1] = I.tail_off[u] + I.tail_len[u];
            I.use_tail16 = (I.max_item_r <= 65535u);
            auto pack_tail = [&](auto& dst_vec) {
                dst_vec.resize(I.tail_off[n]);
#ifdef _OPENMP
#pragma omp parallel for if (nt > 1 && n >= 2048) num_threads(nt) schedule(static)
#endif
                for (int64_t ni = 0; ni < (int64_t)n; ++ni) {
                    const uint32_t u = static_cast<uint32_t>(ni);
                    const uint32_t l = I.len_r[u];
                    const uint32_t* rv = I.rowR(u);
                    auto* dst = dst_vec.data() + I.tail_off[u];
                    using OutT = std::decay_t<decltype(*dst)>;
                    uint32_t p = 0;
                    for (uint32_t k = 0; k < l; ++k) {
                        const uint32_t x = rv[k];
                        if (i2h[x] < 0) dst[p++] = static_cast<OutT>(x);
                    }
                }
            };
            if (I.use_tail16)
                pack_tail(I.tail_u16);
            else
                pack_tail(I.tail_u32);
            I.meta_r.resize(n);
            for (uint32_t u = 0; u < n; ++u) I.meta_r[u] = {I.tail_off[u], I.len_r[u], I.tail_len[u]};
            const size_t n_lm = I.landmarks_r.size();
            I.lm_head512.resize(n_lm * 8u);
            I.lm_meta.resize(n_lm);
            for (size_t li = 0; li < n_lm; ++li) {
                const uint32_t lid = I.landmarks_r[li];
                std::memcpy(&I.lm_head512[li * 8u], &I.head512[static_cast<size_t>(lid) * 8u], 64);
                I.lm_meta[li] = I.meta_r[lid];
            }
            I.use_head512 = true;
            decltype(I.tail_off)().swap(I.tail_off);
            decltype(I.tail_len)().swap(I.tail_len);
            decltype(I.bloom_r)().swap(I.bloom_r);
        }
    }
}

void validateParams(const SetIndexParams& p) {
    if (p.R == 0 || p.R > 512) throw std::invalid_argument("SetIndex: need 0 < R <= 512");
    if (p.nn_k == 0) throw std::invalid_argument("SetIndex: need nn_k > 0");
    if (!std::isfinite(p.alpha) || !(p.alpha > 0.0f))
        throw std::invalid_argument("SetIndex: alpha must be finite and > 0");
    if (p.sig_bits != 0 && (p.sig_bits % 64 != 0 || p.sig_bits > 1024))
        throw std::invalid_argument("SetIndex: sig_bits must be 0 or a multiple of 64 (<= 1024)");
    if (!std::isfinite(p.nnd_delta) || p.nnd_delta < 0.0f)
        throw std::invalid_argument("SetIndex: nnd_delta must be finite and >= 0");
}

template <typename ElemT>
__attribute__((always_inline)) inline uint32_t qbitsCountMatches(const uint64_t* __restrict qb,
                                                                 const ElemT* __restrict rv, uint32_t len,
                                                                 uint32_t qmin, uint32_t qmax) {
    if (static_cast<uint32_t>(rv[len - 1]) < qmin || qmax < static_cast<uint32_t>(rv[0])) return 0u;
    uint32_t c = 0, i = 0;
    for (; i + 4 <= len; i += 4) {
        const uint32_t x0 = rv[i], x1 = rv[i + 1], x2 = rv[i + 2], x3 = rv[i + 3];
        c += static_cast<uint32_t>((qb[x0 >> 6] >> (x0 & 63)) & 1ULL);
        c += static_cast<uint32_t>((qb[x1 >> 6] >> (x1 & 63)) & 1ULL);
        c += static_cast<uint32_t>((qb[x2 >> 6] >> (x2 & 63)) & 1ULL);
        c += static_cast<uint32_t>((qb[x3 >> 6] >> (x3 & 63)) & 1ULL);
    }
    for (; i < len; ++i) {
        const uint32_t x = rv[i];
        c += static_cast<uint32_t>((qb[x >> 6] >> (x & 63)) & 1ULL);
    }
    return c;
}

__attribute__((always_inline)) inline float jaccardFromInter(uint32_t c, uint32_t ql, uint32_t lv) {
    return (c == 0u) ? 1.0f : (1.0f - static_cast<float>(c) / static_cast<float>(ql + lv - c));
}

} // namespace

SetIndex::SetIndex(const SetIndexParams& p) : impl_(new Impl) {
    validateParams(p);
    impl_->p = p;
}
SetIndex::~SetIndex() = default;
SetIndex::SetIndex(SetIndex&&) noexcept = default;
SetIndex& SetIndex::operator=(SetIndex&&) noexcept = default;

uint32_t SetIndex::size() const {
    return impl_->n;
}

void SetIndex::build(const uint64_t* offsets, const uint32_t* items, uint32_t n, int n_threads) {
    const SetIndexParams& P = impl_->p; // validated by the ctor / load()
    if (n >= kNone) throw std::invalid_argument("SetIndex: too many rows (ids must be < 2^32 - 1)");
    if (!offsets) throw std::invalid_argument("SetIndex: offsets is null");
    if (offsets[0] != 0) throw std::invalid_argument("SetIndex: offsets[0] must be 0");
    for (uint32_t i = 0; i < n; ++i) {
        if (offsets[i + 1] < offsets[i]) throw std::invalid_argument("SetIndex: offsets must be non-decreasing");
        // ingest()'s lens[] and SetData::len() are uint32
        if (offsets[i + 1] - offsets[i] > UINT32_MAX)
            throw std::invalid_argument("SetIndex: row too long (> UINT32_MAX elements)");
    }
    if (offsets[n] != 0 && !items) throw std::invalid_argument("SetIndex: items is null but offsets[n] > 0");
    const int nt = resolveThreads(n_threads);
    // Build into a local and swap on success: a throwing build leaves the existing index intact.
    Impl L;
    L.p = P;
    ingest(L, offsets, items, n, nt);
    buildGraph(L, nt);
    L.medoid = pickMedoid(L);
    pickLandmarks(L, nt);
    if (L.p.sig_bits) buildSigs(L, nt);
    buildRuntimeView(L, nt);
    *impl_ = std::move(L);
}

uint32_t SetIndex::search(const uint32_t* q, uint32_t qlen, uint32_t k, const SetSearchParams& sp, uint32_t* out_ids,
                          float* out_dist) const {
    const Impl& I = *impl_;
    if (k == 0 || I.n == 0) return 0;
    const uint32_t kk = std::min(k, I.n), R = I.p.R, W = I.W;
    Scratch& S = tls;
    // normalize the query: strictly ascending, unique (zero-copy when already strictly ascending)
    bool strictly_asc = true;
    for (uint32_t i = 1; i < qlen; ++i) {
        if (q[i - 1] >= q[i]) {
            strictly_asc = false;
            break;
        }
    }
    const uint32_t* qp = q;
    uint32_t ql = qlen;
    if (!strictly_asc) {
        S.q.assign(q, q + qlen);
        std::sort(S.q.begin(), S.q.end());
        S.q.erase(std::unique(S.q.begin(), S.q.end()), S.q.end());
        qp = S.q.data();
        ql = static_cast<uint32_t>(S.q.size());
    }

    if (S.vis.size() < I.n) S.vis.assign(I.n, uint16_t(0));
    if (++S.epoch == 0) {
        std::fill(S.vis.begin(), S.vis.end(), uint16_t(0));
        S.epoch = 1;
    }
    const uint16_t ep = S.epoch;
    const size_t ef = std::max(sp.ef, kk);
    auto& pool = S.pool;
    pool.clear();
    pool.reserve(ef + 1);

    const bool use_h512 = (!W && I.use_head512 && ql > 0);
    alignas(64) uint64_t q_head[8] = {};
    const uint32_t* q_tail_ptr = qp;
    uint32_t q_tail_len = ql;
    if (use_h512) {
        S.q_tail.clear();
        const uint32_t i2h_n = static_cast<uint32_t>(I.item_to_head.size());
        for (uint32_t i = 0; i < ql; ++i) {
            const uint32_t x = qp[i];
            if (x < i2h_n) {
                const int16_t b = I.item_to_head[x];
                if (b >= 0) {
                    q_head[static_cast<uint32_t>(b) >> 6] |= (1ULL << (b & 63));
                    continue;
                }
            }
            S.q_tail.push_back(x);
        }
        q_tail_ptr = S.q_tail.data();
        q_tail_len = static_cast<uint32_t>(S.q_tail.size());
    }
    const uint32_t q_head_pop = use_h512 ? popcnt512(q_head, q_head) : 0u;

    // Per-query L1 bitset for small-universe exact intersection (<= 32 KB; cleared per-word on exit).
    const bool use_qbits = (I.max_item_r < 262144u && q_tail_len > 0);
    struct QBitsGuard {
        decltype(S.qbits)* bits = nullptr;
        const uint32_t* qp = nullptr;
        uint32_t n = 0;
        ~QBitsGuard() {
            if (bits) {
                for (uint32_t i = 0; i < n; ++i) (*bits)[qp[i] >> 6] = 0ULL;
            }
        }
    } qb_guard;
    if (use_qbits) {
        const size_t need_words = (static_cast<size_t>(I.max_item_r) >> 6) + 1;
        if (S.qbits.size() < need_words) S.qbits.assign(need_words, 0ULL);
        uint32_t active_q = 0;
        for (uint32_t i = 0; i < q_tail_len; ++i) {
            if (q_tail_ptr[i] > I.max_item_r) break; // items > max_item_r never match any indexed set
            S.qbits[q_tail_ptr[i] >> 6] |= (1ULL << (q_tail_ptr[i] & 63));
            ++active_q;
        }
        qb_guard.bits = &S.qbits;
        qb_guard.qp = q_tail_ptr;
        qb_guard.n = active_q;
    }

    auto use_qbits_for = [&](uint32_t vlen, uint32_t ql_ref) __attribute__((always_inline)) {
        return use_qbits && static_cast<uint64_t>(vlen) <= static_cast<uint64_t>(ql_ref) * 8u;
    };

    auto tailIntersectMeta = [&](uint64_t v_toff, uint32_t v_tlen) __attribute__((always_inline)) -> uint32_t {
        if (q_tail_len == 0 || v_tlen == 0) return 0u;
        if (I.use_tail16) {
            const uint16_t* rv = I.tail_u16.data() + v_toff;
            if (use_qbits_for(v_tlen, q_tail_len))
                return qbitsCountMatches(S.qbits.data(), rv, v_tlen, q_tail_ptr[0], q_tail_ptr[q_tail_len - 1]);
            return intersectSortedU16U32(rv, v_tlen, q_tail_ptr, q_tail_len);
        }
        const uint32_t* rv = I.tail_u32.data() + v_toff;
        if (use_qbits_for(v_tlen, q_tail_len))
            return qbitsCountMatches(S.qbits.data(), rv, v_tlen, q_tail_ptr[0], q_tail_ptr[q_tail_len - 1]);
        return setIntersectInline(q_tail_ptr, q_tail_len, rv, v_tlen);
    };

    auto exactTo = [&](uint32_t id) __attribute__((always_inline)) -> float {
        if (use_h512) {
            const auto& m = I.meta_r[id];
            if (ql == 0 || m.len == 0) return 1.0f;
            uint32_t c = popcnt512(q_head, &I.head512[static_cast<size_t>(id) * 8u]);
            c += tailIntersectMeta(m.tail_off, m.tail_len);
            return jaccardFromInter(c, ql, m.len);
        }
        const uint32_t lv = I.len_r[id];
        if (ql == 0 || lv == 0) return 1.0f;
        const uint32_t* rv = I.rowR(id);
        if (use_qbits_for(lv, ql)) {
            const uint32_t c = qbitsCountMatches(S.qbits.data(), rv, lv, qp[0], qp[ql - 1]);
            return jaccardFromInter(c, ql, lv);
        }
        return setJaccardDist(qp, ql, rv, lv);
    };

    uint64_t q_bloom = 0;
    if (W == 0) {
        for (uint32_t i = 0; i < ql; ++i) q_bloom |= (1ULL << (fmix32(qp[i]) & 63));
    }

    // Beam score: exact 1-J when there are no signatures, else Hamming distance of the signatures
    // (monotone in the estimated distance; the exact set is touched only in the final rerank).
    if (W) {
        S.qsig.resize(W);
        minhashSig(qp, ql, I.p.sig_bits, I.p.seed, S.qsig.data());
    }
    auto seedTo = [&](uint32_t id) -> float {
        return W ? (float)sigHamming(S.qsig.data(), &I.sig_r[(size_t)id * W], W) : exactTo(id);
    };

    auto refresh_bounds_for = [&](size_t cap, float& need_ratio, uint32_t& min_len,
                                  uint32_t& max_len) __attribute__((always_inline)) {
        if (pool.size() >= cap && pool.back().d < 1.0f) {
            const double smin = std::max(0.0, 1.0 - static_cast<double>(pool.back().d) - 1e-6);
            if (smin > 0.0) {
                need_ratio = static_cast<float>(smin / (1.0 + smin));
                min_len = static_cast<uint32_t>(std::floor(static_cast<double>(ql) * smin));
                if (smin > 1e-6) max_len = static_cast<uint32_t>(std::ceil(static_cast<double>(ql) / smin));
                return;
            }
        }
        need_ratio = 0.0f;
        min_len = 0u;
        max_len = UINT32_MAX;
    };

    if (!W && !I.inv_off.empty() && ql > 0) {
        const uint32_t sc_thr = std::clamp<uint32_t>(static_cast<uint32_t>(ef) * 8u, 256u, 2048u);
        const uint32_t inv_u = static_cast<uint32_t>(I.inv_off.size() - 1);
        uint32_t sum_df = 0;
        uint32_t x1 = UINT32_MAX, df1 = UINT32_MAX;
        uint32_t x2 = UINT32_MAX, df2 = UINT32_MAX;
        for (uint32_t i = 0; i < ql; ++i) {
            const uint32_t x = qp[i];
            if (x >= inv_u) break;
            const uint32_t df = I.inv_off[x + 1u] - I.inv_off[x];
            if (df == 0u) continue;
            if (sum_df <= sc_thr) sum_df += df;
            if (df < df1) {
                df2 = df1;
                x2 = x1;
                df1 = df;
                x1 = x;
            } else if (df < df2) {
                df2 = df;
                x2 = x;
            }
        }
        if (sum_df > 0u && sum_df <= sc_thr) {
            float sc_need_ratio = 0.0f;
            uint32_t sc_min_len = 0u, sc_max_len = UINT32_MAX;
            if (use_h512) {
                uint32_t sc_cand[32];
                uint32_t sc_n = 0;
                auto flush_sc = [&]() {
                    if (sc_n == 0) return;
                    struct Surv {
                        uint32_t v, c, len;
                        uint64_t toff;
                        uint32_t tlen;
                    };
                    Surv surv[32];
                    uint32_t ns = 0;
                    uint32_t c_buf[32];
                    if (q_head_pop == 0u) {
                        for (uint32_t j = 0; j < sc_n; ++j) c_buf[j] = 0u;
                    } else {
                        const uint32_t pf0 = std::min<uint32_t>(8u, sc_n);
                        for (uint32_t p = 0; p < pf0; ++p)
                            __builtin_prefetch(&I.head512[static_cast<size_t>(sc_cand[p]) * 8u], 0, 1);
                        uint32_t j = 0;
                        for (; j + 4 <= sc_n; j += 4) {
                            const uint32_t pf_lim = std::min<uint32_t>(j + 12u, sc_n);
                            for (uint32_t p = j + 8u; p < pf_lim; ++p)
                                __builtin_prefetch(&I.head512[static_cast<size_t>(sc_cand[p]) * 8u], 0, 1);
                            popcnt512_4x(q_head, &I.head512[static_cast<size_t>(sc_cand[j]) * 8u],
                                         &I.head512[static_cast<size_t>(sc_cand[j + 1]) * 8u],
                                         &I.head512[static_cast<size_t>(sc_cand[j + 2]) * 8u],
                                         &I.head512[static_cast<size_t>(sc_cand[j + 3]) * 8u], c_buf + j);
                        }
                        for (; j < sc_n; ++j)
                            c_buf[j] = popcnt512(q_head, &I.head512[static_cast<size_t>(sc_cand[j]) * 8u]);
                    }
                    const uint8_t* tail_base = I.use_tail16 ? reinterpret_cast<const uint8_t*>(I.tail_u16.data())
                                                            : reinterpret_cast<const uint8_t*>(I.tail_u32.data());
                    const size_t tail_elem = I.use_tail16 ? sizeof(uint16_t) : sizeof(uint32_t);
                    for (uint32_t j = 0; j < sc_n; ++j) {
                        const uint32_t v = sc_cand[j];
                        const auto m = I.meta_r[v];
                        if (m.len == 0u || m.len < sc_min_len || m.len > sc_max_len) continue;
                        const uint32_t c = c_buf[j];
                        const uint32_t need =
                            (sc_need_ratio > 0.0f)
                                ? static_cast<uint32_t>(sc_need_ratio * static_cast<float>(ql + m.len))
                                : 0u;
                        if (need > 0u && c + std::min(q_tail_len, m.tail_len) < need) continue;
                        if (m.tail_len > 0 && q_tail_len > 0)
                            __builtin_prefetch(tail_base + m.tail_off * tail_elem, 0, 1);
                        surv[ns++] = {v, c, m.len, m.tail_off, m.tail_len};
                    }
                    for (uint32_t s = 0; s < ns; ++s) {
                        const auto& sv = surv[s];
                        if (sv.len < sc_min_len || sv.len > sc_max_len) continue;
                        const uint32_t need =
                            (sc_need_ratio > 0.0f)
                                ? static_cast<uint32_t>(sc_need_ratio * static_cast<float>(ql + sv.len))
                                : 0u;
                        if (need > 0u && sv.c + std::min(q_tail_len, sv.tlen) < need) continue;
                        const uint32_t c = sv.c + tailIntersectMeta(sv.toff, sv.tlen);
                        const float dv = jaccardFromInter(c, ql, sv.len);
                        if (S.add(kk, sv.v, dv) != SIZE_MAX)
                            refresh_bounds_for(kk, sc_need_ratio, sc_min_len, sc_max_len);
                    }
                    sc_n = 0;
                };
                for (uint32_t i = 0; i < ql; ++i) {
                    const uint32_t x = qp[i];
                    if (x >= inv_u) break;
                    const uint32_t beg = I.inv_off[x];
                    const uint32_t end = I.inv_off[x + 1u];
                    for (uint32_t t = beg; t < end; ++t) {
                        if (t + 8u < end) {
                            const uint32_t vp = I.inv_ids[t + 8u];
                            __builtin_prefetch(&S.vis[vp], 0, 1);
                            __builtin_prefetch(&I.meta_r[vp], 0, 1);
                        }
                        const uint32_t v = I.inv_ids[t];
                        if (S.vis[v] == ep) continue;
                        S.vis[v] = ep;
                        const auto m = I.meta_r[v];
                        if (m.len == 0u || m.len < sc_min_len || m.len > sc_max_len) continue;
                        const uint32_t vh = (m.len >= m.tail_len) ? (m.len - m.tail_len) : 0u;
                        const uint32_t need =
                            (sc_need_ratio > 0.0f)
                                ? static_cast<uint32_t>(sc_need_ratio * static_cast<float>(ql + m.len))
                                : 0u;
                        if (need > 0u && std::min(q_head_pop, vh) + std::min(q_tail_len, m.tail_len) < need) continue;
                        sc_cand[sc_n++] = v;
                        if (sc_n == 32u) flush_sc();
                    }
                }
                flush_sc();
            } else {
                for (uint32_t i = 0; i < ql; ++i) {
                    const uint32_t x = qp[i];
                    if (x >= inv_u) break;
                    const uint32_t beg = I.inv_off[x];
                    const uint32_t end = I.inv_off[x + 1u];
                    for (uint32_t t = beg; t < end; ++t) {
                        if (t + 8u < end) {
                            const uint32_t vp = I.inv_ids[t + 8u];
                            __builtin_prefetch(&S.vis[vp], 0, 1);
                            __builtin_prefetch(&I.len_r[vp], 0, 1);
                        }
                        const uint32_t v = I.inv_ids[t];
                        if (S.vis[v] == ep) continue;
                        S.vis[v] = ep;
                        const uint32_t lv = I.len_r[v];
                        if (lv == 0u || lv < sc_min_len || lv > sc_max_len) continue;
                        const float dv = exactTo(v);
                        if (S.add(kk, v, dv) != SIZE_MAX) refresh_bounds_for(kk, sc_need_ratio, sc_min_len, sc_max_len);
                    }
                }
            }
            if (pool.size() < kk) {
                for (uint32_t id = 0; id < I.n && pool.size() < kk; ++id)
                    if (S.vis[id] != ep) pool.push_back({1.0f, id | 0x80000000u});
            }
            for (uint32_t i = 0; i < kk; ++i) {
                out_ids[i] = I.perm_new_to_orig[pool[i].id()];
                out_dist[i] = pool[i].d;
            }
            return kk;
        }
        if (ef >= 48) {
            const uint32_t df1_cap = (ef >= 96) ? std::min<uint32_t>(static_cast<uint32_t>(ef), 128u) : 48u;
            const uint32_t df12_cap = (ef >= 96) ? std::min<uint32_t>(static_cast<uint32_t>(ef), 192u) : 64u;
            if (x1 != UINT32_MAX && df1 <= df1_cap) {
                const uint32_t beg = I.inv_off[x1];
                for (uint32_t t = 0; t < df1; ++t) {
                    if (t + 8u < df1) {
                        const uint32_t vp = I.inv_ids[beg + t + 8u];
                        __builtin_prefetch(&S.vis[vp], 0, 1);
                        __builtin_prefetch(I.rowR(vp), 0, 1);
                    }
                    const uint32_t v = I.inv_ids[beg + t];
                    if (S.vis[v] == ep) continue;
                    S.vis[v] = ep;
                    S.add(ef, v, exactTo(v));
                }
            }
            if (x2 != UINT32_MAX && df1 + df2 <= df12_cap) {
                const uint32_t beg = I.inv_off[x2];
                for (uint32_t t = 0; t < df2; ++t) {
                    if (t + 8u < df2) {
                        const uint32_t vp = I.inv_ids[beg + t + 8u];
                        __builtin_prefetch(&S.vis[vp], 0, 1);
                        __builtin_prefetch(I.rowR(vp), 0, 1);
                    }
                    const uint32_t v = I.inv_ids[beg + t];
                    if (S.vis[v] == ep) continue;
                    S.vis[v] = ep;
                    S.add(ef, v, exactTo(v));
                }
            }
        }
    }
    if (S.vis[I.medoid_r] != ep) {
        S.vis[I.medoid_r] = ep;
        S.add(ef, I.medoid_r, seedTo(I.medoid_r));
    }
    {
        const uint32_t ne = sp.n_entry ? sp.n_entry : 4;
        auto& lm = S.lm;
        lm.clear();
        const size_t n_lm = I.landmarks_r.size();
        const size_t take = std::min<size_t>(ne, n_lm);
        if (use_h512 && !I.lm_head512.empty() && take > 0) {
            float lm_need_ratio = 0.0f;
            uint32_t lm_min_len = 0u, lm_max_len = UINT32_MAX;
            auto push_lm = [&](size_t li, uint32_t c) __attribute__((always_inline)) {
                const uint32_t id = I.landmarks_r[li];
                const auto m = I.lm_meta[li];
                float d = 1.0f;
                if (ql > 0 && m.len > 0) {
                    if (m.len < lm_min_len || m.len > lm_max_len) return;
                    const uint32_t need = (lm_need_ratio > 0.0f)
                                              ? static_cast<uint32_t>(lm_need_ratio * static_cast<float>(ql + m.len))
                                              : 0u;
                    if (need > 0u && c + std::min(q_tail_len, m.tail_len) < need) return;
                    c += tailIntersectMeta(m.tail_off, m.tail_len);
                    d = jaccardFromInter(c, ql, m.len);
                }
                if (lm.size() < take) {
                    lm.push_back({d, id});
                    if (lm.size() == take) {
                        std::sort(lm.begin(), lm.end());
                        if (lm.back().first < 1.0f) {
                            const double smin = std::max(0.0, 1.0 - static_cast<double>(lm.back().first) - 1e-6);
                            if (smin > 0.0) {
                                lm_need_ratio = static_cast<float>(smin / (1.0 + smin));
                                lm_min_len = static_cast<uint32_t>(std::floor(static_cast<double>(ql) * smin));
                                if (smin > 1e-6)
                                    lm_max_len = static_cast<uint32_t>(std::ceil(static_cast<double>(ql) / smin));
                            }
                        }
                    }
                } else if (d < lm.back().first || (d == lm.back().first && id < lm.back().second)) {
                    lm.back() = {d, id};
                    for (size_t pos = take - 1; pos > 0 && lm[pos] < lm[pos - 1]; --pos)
                        std::swap(lm[pos], lm[pos - 1]);
                    if (lm.back().first < 1.0f) {
                        const double smin = std::max(0.0, 1.0 - static_cast<double>(lm.back().first) - 1e-6);
                        if (smin > 0.0) {
                            lm_need_ratio = static_cast<float>(smin / (1.0 + smin));
                            lm_min_len = static_cast<uint32_t>(std::floor(static_cast<double>(ql) * smin));
                            if (smin > 1e-6)
                                lm_max_len = static_cast<uint32_t>(std::ceil(static_cast<double>(ql) / smin));
                        }
                    }
                }
            };
            if (q_head_pop == 0u) {
                for (size_t li = 0; li < n_lm; ++li) push_lm(li, 0u);
            } else {
                size_t li = 0;
                uint32_t c4[4];
                for (; li + 4 <= n_lm; li += 4) {
                    if (li + 8u <= n_lm) {
                        __builtin_prefetch(&I.lm_head512[(li + 4u) * 8u], 0, 1);
                        __builtin_prefetch(&I.lm_head512[(li + 6u) * 8u], 0, 1);
                    }
                    popcnt512_4x(q_head, &I.lm_head512[li * 8u], &I.lm_head512[(li + 1) * 8u],
                                 &I.lm_head512[(li + 2) * 8u], &I.lm_head512[(li + 3) * 8u], c4);
                    push_lm(li, c4[0]);
                    push_lm(li + 1, c4[1]);
                    push_lm(li + 2, c4[2]);
                    push_lm(li + 3, c4[3]);
                }
                for (; li < n_lm; ++li) push_lm(li, popcnt512(q_head, &I.lm_head512[li * 8u]));
            }
            for (size_t i = 0; i < lm.size(); ++i)
                if (S.vis[lm[i].second] != ep) {
                    S.vis[lm[i].second] = ep;
                    S.add(ef, lm[i].second, lm[i].first);
                }
        } else {
            for (uint32_t id : I.landmarks_r) lm.push_back({seedTo(id), id});
            std::partial_sort(lm.begin(), lm.begin() + take, lm.end());
            for (size_t i = 0; i < take; ++i)
                if (S.vis[lm[i].second] != ep) {
                    S.vis[lm[i].second] = ep;
                    S.add(ef, lm[i].second, lm[i].first);
                }
        }
    }

    const bool use_bloom = (std::popcount(q_bloom) < 56);
    uint32_t nb[512];
    size_t cur = 0;
    while (true) {
        while (cur < pool.size() && pool[cur].done()) ++cur;
        if (cur >= pool.size()) break;
        pool[cur].set_done();
        const uint32_t u = pool[cur].id();
        // Prefetch next unchecked frontier's adjacency list while expanding u.
        for (size_t np = cur + 1; np < pool.size(); ++np) {
            if (!pool[np].done()) {
                __builtin_prefetch(I.adj_r.data() + (size_t)pool[np].id() * R, 0, 1);
                break;
            }
        }
        const uint32_t* a = I.adj_r.data() + (size_t)u * R;
        size_t minpos = cur;
        if (W) {
            // neighbor signatures of u are one contiguous block: no set data is touched here
            const uint64_t* ns = &I.nsig_r[(size_t)u * R * W];
            for (uint32_t j = 0; j < R && a[j] != kNone; ++j) {
                const uint32_t v = a[j];
                if (S.vis[v] == ep) continue;
                S.vis[v] = ep;
                const float h = (float)sigHamming(S.qsig.data(), ns + (size_t)j * W, W);
                const size_t pos = S.add(ef, v, h);
                if (pos != SIZE_MAX && pos < minpos) minpos = pos;
            }
        } else {
            const uint64_t* nbm = I.nbr_bloom.data() + (size_t)u * R;
            const uint16_t* nln = I.nbr_len.data() + (size_t)u * R;
            const bool pool_full = (pool.size() >= ef);
            uint32_t min_len = 0, max_len = UINT32_MAX;
            float need_ratio = 0.0f;
            auto refresh_bounds = [&]() __attribute__((always_inline)) {
                refresh_bounds_for(ef, need_ratio, min_len, max_len);
            };
            if (pool_full) refresh_bounds();
            uint32_t cnt = 0;
            if (pool_full) {
#if defined(__AVX512F__)
                const __m512i vqb = _mm512_set1_epi64(static_cast<long long>(q_bloom));
#if defined(__AVX512BW__) && defined(__AVX512VL__)
                const bool filter_len = (min_len > 0u || max_len < 65535u);
                const uint16_t min16 = static_cast<uint16_t>(std::min<uint32_t>(min_len, 65535u));
                const uint16_t max16 = static_cast<uint16_t>(std::min<uint32_t>(max_len, 65535u));
                const __m128i vmin16 = _mm_set1_epi16(static_cast<short>(min16));
                const __m128i vmax16 = _mm_set1_epi16(static_cast<short>(max16));
                const __m128i vsent16 = _mm_set1_epi16(static_cast<short>(0xFFFF));
#endif
                for (uint32_t j = 0; j < R && a[j] != kNone; j += 8) {
                    const uint32_t lim = std::min<uint32_t>(8, R - j);
                    const uint32_t valid_mask = (lim < 8) ? ((1u << lim) - 1u) : 0xFFu;
                    uint32_t m = valid_mask;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
                    if (filter_len) {
                        const __m128i vnl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nln + j));
                        const __mmask8 sent_m = _mm_cmpeq_epu16_mask(vnl, vsent16);
                        __mmask8 ok_m = _mm_cmple_epu16_mask(vnl, vmax16);
                        if (min_len <= 65535u) {
                            ok_m &= _mm_cmpge_epu16_mask(vnl, vmin16);
                        } else {
                            ok_m = 0;
                        }
                        m &= static_cast<uint32_t>(ok_m | sent_m);
                        if (!m) continue;
                    }
#endif
                    if (use_bloom) {
                        const __mmask8 hit =
                            _mm512_test_epi64_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(nbm + j)), vqb);
                        m &= static_cast<uint32_t>(hit);
                        if (!m) continue;
                    }
                    while (m) {
                        const uint32_t b = static_cast<uint32_t>(std::countr_zero(m));
                        m &= m - 1;
                        const uint32_t v = a[j + b];
                        if (v == kNone) break;
#if !(defined(__AVX512BW__) && defined(__AVX512VL__))
                        const uint16_t nl = nln[j + b];
                        if (nl < 65535u && (nl < min_len || nl > max_len)) continue;
#endif
                        if (S.vis[v] == ep) continue;
                        S.vis[v] = ep;
                        nb[cnt++] = v;
                    }
                }
#elif defined(__AVX2__)
                const bool filter_len = (min_len > 0u || max_len < 65535u);
                const uint16_t min16 = static_cast<uint16_t>(std::min<uint32_t>(min_len, 65535u));
                const uint16_t max16 = static_cast<uint16_t>(std::min<uint32_t>(max_len, 65535u));
                const __m128i vsign16 = _mm_set1_epi16(static_cast<short>(0x8000));
                const __m128i vmin_b = _mm_xor_si128(_mm_set1_epi16(static_cast<short>(min16)), vsign16);
                const __m128i vmax_b = _mm_xor_si128(_mm_set1_epi16(static_cast<short>(max16)), vsign16);
                const __m128i vsent16 = _mm_set1_epi16(static_cast<short>(0xFFFF));
                const __m256i vqb = _mm256_set1_epi64x(static_cast<long long>(q_bloom));
                const __m256i vzero = _mm256_setzero_si256();
                for (uint32_t j = 0; j < R && a[j] != kNone; j += 8) {
                    const uint32_t lim = std::min<uint32_t>(8, R - j);
                    const uint32_t valid_mask = (lim < 8) ? ((1u << lim) - 1u) : 0xFFu;
                    uint32_t m = valid_mask;
                    if (filter_len) {
                        const __m128i vnl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(nln + j));
                        const __m128i vnl_b = _mm_xor_si128(vnl, vsign16);
                        const __m128i sent = _mm_cmpeq_epi16(vnl, vsent16);
                        const __m128i too_hi = _mm_cmpgt_epi16(vnl_b, vmax_b);
                        const __m128i too_lo =
                            (min_len <= 65535u) ? _mm_cmpgt_epi16(vmin_b, vnl_b) : _mm_set1_epi16(-1);
                        const __m128i ok16 =
                            _mm_or_si128(sent, _mm_andnot_si128(_mm_or_si128(too_hi, too_lo), _mm_set1_epi16(-1)));
                        const uint32_t len_m =
                            static_cast<uint32_t>(_mm_movemask_epi8(_mm_packs_epi16(ok16, ok16))) & 0xFFu;
                        m &= len_m;
                        if (!m) continue;
                    }
                    if (use_bloom) {
                        const __m256i b0 = _mm256_cmpeq_epi64(
                            _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(nbm + j)), vqb),
                            vzero);
                        const __m256i b1 = _mm256_cmpeq_epi64(
                            _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(nbm + j + 4)), vqb),
                            vzero);
                        const uint32_t z0 = static_cast<uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(b0)));
                        const uint32_t z1 = static_cast<uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(b1)));
                        const uint32_t hit = (~(z0 | (z1 << 4))) & 0xFFu;
                        m &= hit;
                        if (!m) continue;
                    }
                    while (m) {
                        const uint32_t b = static_cast<uint32_t>(std::countr_zero(m));
                        m &= m - 1;
                        const uint32_t v = a[j + b];
                        if (v == kNone) break;
                        if (S.vis[v] == ep) continue;
                        S.vis[v] = ep;
                        nb[cnt++] = v;
                    }
                }
#else
                for (uint32_t j = 0; j < R && a[j] != kNone; ++j) {
                    const uint16_t nl = nln[j];
                    if (nl < 65535u && (nl < min_len || nl > max_len)) continue;
                    const uint32_t v = a[j];
                    if (use_bloom && (q_bloom & nbm[j]) == 0ULL) continue;
                    if (S.vis[v] == ep) continue;
                    S.vis[v] = ep;
                    nb[cnt++] = v;
                }
#endif
            } else {
                for (uint32_t j = 0; j < R && a[j] != kNone; ++j) {
                    const uint32_t v = a[j];
                    if (S.vis[v] == ep) continue;
                    S.vis[v] = ep;
                    nb[cnt++] = v; // R <= 512 is enforced in build()/load()
                }
            }
            constexpr uint32_t PFAH = 8;
            if (use_h512) {
                const uint32_t pf_h = std::min<uint32_t>(PFAH, cnt);
                for (uint32_t p = 0; p < pf_h; ++p) {
                    __builtin_prefetch(&I.head512[static_cast<size_t>(nb[p]) * 8u], 0, 1);
                    __builtin_prefetch(&I.meta_r[nb[p]], 0, 1);
                }
                auto handle_h512_cand = [&](uint32_t v, uint32_t c) __attribute__((always_inline)) {
                    const auto m = I.meta_r[v];
                    if (m.len == 0u) return;
                    const uint32_t need =
                        (need_ratio > 0.0f) ? static_cast<uint32_t>(need_ratio * static_cast<float>(ql + m.len)) : 0u;
                    if (need > 0u && c + std::min(q_tail_len, m.tail_len) < need) return;
                    c += tailIntersectMeta(m.tail_off, m.tail_len);
                    const float d = jaccardFromInter(c, ql, m.len);
                    const size_t pos = S.add(ef, v, d);
                    if (pos != SIZE_MAX) {
                        if (pos < minpos) minpos = pos;
                        if (pool.size() >= ef) refresh_bounds();
                    }
                };
                uint32_t j = 0;
                uint32_t c4[4];
                for (; j + 4 <= cnt; j += 4) {
                    const uint32_t pf_lim = std::min(j + 12u, cnt);
                    for (uint32_t p = j + 8u; p < pf_lim; ++p) {
                        __builtin_prefetch(&I.head512[static_cast<size_t>(nb[p]) * 8u], 0, 1);
                        __builtin_prefetch(&I.meta_r[nb[p]], 0, 1);
                    }
                    const uint32_t v0 = nb[j], v1 = nb[j + 1], v2 = nb[j + 2], v3 = nb[j + 3];
                    popcnt512_4x(q_head, &I.head512[static_cast<size_t>(v0) * 8u],
                                 &I.head512[static_cast<size_t>(v1) * 8u], &I.head512[static_cast<size_t>(v2) * 8u],
                                 &I.head512[static_cast<size_t>(v3) * 8u], c4);
                    const uint32_t vs[4] = {v0, v1, v2, v3};
                    for (int bi = 1; bi < 4; ++bi) {
                        const auto& mb = I.meta_r[vs[bi]];
                        if (mb.tail_len > 0 && q_tail_len > 0) {
                            const void* tp = I.use_tail16 ? static_cast<const void*>(I.tail_u16.data() + mb.tail_off)
                                                          : static_cast<const void*>(I.tail_u32.data() + mb.tail_off);
                            __builtin_prefetch(tp, 0, 1);
                        }
                    }
                    handle_h512_cand(v0, c4[0]);
                    handle_h512_cand(v1, c4[1]);
                    handle_h512_cand(v2, c4[2]);
                    handle_h512_cand(v3, c4[3]);
                }
                for (; j < cnt; ++j) {
                    const uint32_t v = nb[j];
                    handle_h512_cand(v, popcnt512(q_head, &I.head512[static_cast<size_t>(v) * 8u]));
                }
            } else {
                const uint32_t pf_init = std::min(PFAH, cnt);
                for (uint32_t p = 0; p < pf_init; ++p) __builtin_prefetch(I.rowR(nb[p]), 0, 1);
                const uint32_t qmin = ql > 0 ? qp[0] : 0u;
                const uint32_t qmax = ql > 0 ? qp[ql - 1] : 0u;
                for (uint32_t j = 0; j < cnt; ++j) {
                    if (j + PFAH < cnt) __builtin_prefetch(I.rowR(nb[j + PFAH]), 0, 1);
                    const uint32_t v = nb[j];
                    const auto nr = I.range_r[v];
                    const float d = (ql > 0 && nr.max_item >= qmin && nr.min_item <= qmax) ? exactTo(v) : 1.0f;
                    const size_t pos = S.add(ef, v, d);
                    if (pos != SIZE_MAX && pos < minpos) minpos = pos;
                }
            }
        }
        cur = minpos;
    }

    if (W) { // exact rerank of the best `rr` pool entries
        const size_t rr = sp.rerank ? std::min<size_t>(std::max<size_t>(sp.rerank, kk), pool.size()) : pool.size();
        pool.resize(rr);
        for (auto& c : pool) c.d = exactTo(c.id());
        std::stable_sort(pool.begin(), pool.end(), [](const Scratch::C& x, const Scratch::C& y) { return x.d < y.d; });
    }
    // Contract: min(k, n) results. A disconnected graph (or a small rerank) can leave the pool
    // short; top up with an exact scan of the unvisited nodes.
    if (pool.size() < kk) {
        auto& extra = S.extra;
        extra.clear();
        for (uint32_t id = 0; id < I.n; ++id)
            if (S.vis[id] != ep) extra.push_back({exactTo(id), id});
        std::sort(extra.begin(), extra.end());
        for (size_t i = 0; pool.size() < kk && i < extra.size(); ++i)
            pool.push_back({extra[i].first, extra[i].second | 0x80000000u});
        std::stable_sort(pool.begin(), pool.end(), [](const Scratch::C& x, const Scratch::C& y) { return x.d < y.d; });
    }
    for (uint32_t i = 0; i < kk; ++i) {
        out_ids[i] = I.perm_new_to_orig[pool[i].id()];
        out_dist[i] = pool[i].d;
    }
    return kk;
}

void SetIndex::searchBatch(const uint64_t* q_off, const uint32_t* q_items, uint32_t nq, uint32_t k,
                           const SetSearchParams& sp, int n_threads, uint32_t* out_ids, float* out_dist) const {
    if (nq == 0 || k == 0) return;
    if (!q_off) throw std::invalid_argument("SetIndex::searchBatch: q_off is null");
    if (q_off[0] != 0) throw std::invalid_argument("SetIndex::searchBatch: q_off[0] must be 0");
    for (uint32_t i = 0; i < nq; ++i) {
        if (q_off[i + 1] < q_off[i]) throw std::invalid_argument("SetIndex::searchBatch: q_off must be non-decreasing");
        if (q_off[i + 1] - q_off[i] > UINT32_MAX)
            throw std::invalid_argument("SetIndex::searchBatch: query length exceeds UINT32_MAX");
    }
    if (q_off[nq] != 0 && !q_items)
        throw std::invalid_argument("SetIndex::searchBatch: q_items is null with non-zero q_off[nq]");
    const int nt = resolveThreads(n_threads);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(dynamic, 4)
#else
    (void)nt;
#endif
    for (int64_t qi = 0; qi < (int64_t)nq; ++qi) {
        const uint64_t s = q_off[qi];
        const uint64_t e = q_off[qi + 1];
        const uint32_t qlen = (e > s) ? (uint32_t)(e - s) : 0u;
        uint32_t* dst_id = out_ids + (size_t)qi * k;
        float* dst_d = out_dist + (size_t)qi * k;
        const uint32_t got = search(q_items + s, qlen, k, sp, dst_id, dst_d);
        for (uint32_t i = got; i < k; ++i) {
            dst_id[i] = UINT32_MAX;
            dst_d[i] = 1.0f;
        }
    }
}

namespace {
// 64 bytes, every byte is a field (no padding to hide corruption). tests/test_set_index.cpp patches
// fields by offset: magic@0 R@8 nn_k@12 sig_bits@16 alpha@20 checksum@24 seed@32 nnz@40 n@48
// medoid@52 n_landmark@56 n_lm_stored@60.
struct Hdr {
    char magic[8] = {'S', 'E', 'T', 'I', 'D', 'X', '0', '2'};
    uint32_t R, nn_k, sig_bits;
    float alpha;
    uint64_t checksum; // over this header with `checksum` = 0, then off, items, adj, landmarks
    uint64_t seed, nnz;
    uint32_t n, medoid;
    uint32_t n_landmark, n_lm_stored;
};
static_assert(sizeof(Hdr) == 64, "on-disk header layout (tests/test_set_index.cpp patches fields by offset)");

// 64-bit integrity hash over 8-byte words: state = ((state ^ w) * odd) then xorshift. Both steps are
// bijections of the state, so a change in any single word always changes the result, and the
// xorshift keeps high-bit flips from cancelling. Not cryptographic: it detects corruption, not forgery.
struct Hash64 {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    void mix(uint64_t w) {
        h = (h ^ w) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 29;
    }
    void update(const void* p, size_t len) {
        const unsigned char* c = (const unsigned char*)p;
        size_t i = 0;
        for (; i + 8 <= len; i += 8) {
            uint64_t w;
            std::memcpy(&w, c + i, 8);
            mix(w);
        }
        if (i < len) {
            uint64_t w = 0;
            std::memcpy(&w, c + i, len - i);
            mix(w);
        }
        mix(len); // section boundary
    }
};
} // namespace

// Writes to a per-call unique temp file in the target directory (concurrent savers, e.g.
// ann-benchmarks --parallelism sharing a cache dir, must never share a temp name), fsyncs it, then
// renames over setindex.bin: readers see either the old or the new complete file.
void SetIndex::save(const std::string& dir) const {
    const Impl& I = *impl_;
    namespace fs = std::filesystem;
    const fs::path final_path = fs::path(dir) / "setindex.bin";
    io::AtomicFileWriter writer(final_path, "SetIndex::save");
    Hdr h;
    h.R = I.p.R;
    h.nn_k = I.p.nn_k;
    h.sig_bits = I.p.sig_bits;
    h.checksum = 0;
    h.alpha = I.p.alpha;
    h.seed = I.p.seed;
    h.nnz = I.n ? I.off[I.n] : 0;
    h.n = I.n;
    h.medoid = I.medoid;
    h.n_landmark = I.p.n_landmark;
    h.n_lm_stored = (uint32_t)I.landmarks.size();
    static const uint64_t kZeroOff = 0; // never built: off = {0}, as load() expects (n+1) words
    const uint64_t* offp = I.off.empty() ? &kZeroOff : I.off.data();
    const size_t offw = I.off.empty() ? 1 : I.off.size();
    {
        Hash64 hs;
        hs.update(&h, sizeof h);
        hs.update(offp, offw * 8);
        hs.update(I.items.data(), (size_t)h.nnz * 4);
        hs.update(I.adj.data(), I.adj.size() * 4);
        hs.update(I.landmarks.data(), I.landmarks.size() * 4);
        h.checksum = hs.h;
    }
    writer.write_all(&h, sizeof h);
    writer.write_all(offp, offw * 8);
    writer.write_all(I.items.data(), (size_t)h.nnz * 4);
    writer.write_all(I.adj.data(), I.adj.size() * 4);
    writer.write_all(I.landmarks.data(), I.landmarks.size() * 4);
    writer.commit();
}

// Parses and validates everything into a local SetData; the index is replaced only on success.
void SetIndex::load(const std::string& dir) {
    namespace fs = std::filesystem;
    const fs::path path = fs::path(dir) / "setindex.bin";
    // Open first and size the same open file: stat-then-open would race a concurrent save()'s
    // rename and pair one file's size with another's contents.
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("SetIndex::load: cannot open setindex.bin in " + dir);
    const std::streamoff end = f.tellg();
    if (end < 0) throw std::runtime_error("SetIndex::load: cannot size setindex.bin in " + dir);
    const uint64_t fsize = (uint64_t)end;
    f.seekg(0);
    if (fsize < sizeof(Hdr)) throw std::runtime_error("SetIndex::load: file shorter than the header");
    Hdr h;
    f.read((char*)&h, sizeof h);
    if (!f || std::memcmp(h.magic, "SETIDX02", 8) != 0) throw std::runtime_error("SetIndex::load: bad magic/version");
    // Only what the size check and the allocations below need is trusted before the checksum is
    // verified; the size check bounds every allocation by the real file size.
    if (h.R == 0 || h.R > 512) throw std::runtime_error("SetIndex::load: bad R");
    if (h.n >= kNone) throw std::runtime_error("SetIndex::load: bad n");
    auto add_checked = [](uint64_t& acc, uint64_t term) -> bool {
        if (acc > std::numeric_limits<uint64_t>::max() - term) return false;
        acc += term;
        return true;
    };
    auto mul_checked = [](uint64_t a, uint64_t b, uint64_t& out) -> bool {
        if (a > 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
        out = a * b;
        return true;
    };
    uint64_t expect = sizeof(Hdr);
    uint64_t t1 = 0, t2 = 0, t3 = 0, t4 = 0, nr = 0;
    const bool ok_size =
        mul_checked(static_cast<uint64_t>(h.n) + 1u, 8u, t1) && mul_checked(static_cast<uint64_t>(h.nnz), 4u, t2) &&
        mul_checked(static_cast<uint64_t>(h.n), static_cast<uint64_t>(h.R), nr) && mul_checked(nr, 4u, t3) &&
        mul_checked(static_cast<uint64_t>(h.n_lm_stored), 4u, t4) && add_checked(expect, t1) &&
        add_checked(expect, t2) && add_checked(expect, t3) && add_checked(expect, t4);
    if (!ok_size || expect != fsize) throw std::runtime_error("SetIndex::load: file size does not match the header");

    Impl L;
    L.p = impl_->p;
    L.p.R = h.R;
    L.p.nn_k = h.nn_k;
    L.p.sig_bits = h.sig_bits;
    L.p.alpha = h.alpha;
    L.p.seed = h.seed;
    L.p.n_landmark = h.n_landmark;
    L.n = h.n;
    L.medoid = h.medoid;
    L.landmarks.assign(h.n_lm_stored, 0);
    L.off.assign((size_t)h.n + 1, 0);
    L.items.assign(h.nnz, 0);
    L.adj.assign((size_t)h.n * h.R, kNone);
    f.read((char*)L.off.data(), (std::streamsize)(L.off.size() * 8));
    f.read((char*)L.items.data(), (std::streamsize)(h.nnz * 4));
    f.read((char*)L.adj.data(), (std::streamsize)(L.adj.size() * 4));
    f.read((char*)L.landmarks.data(), (std::streamsize)(L.landmarks.size() * 4));
    if (!f) throw std::runtime_error("SetIndex::load: truncated file");
    {
        Hdr z = h;
        z.checksum = 0;
        Hash64 hs;
        hs.update(&z, sizeof z);
        hs.update(L.off.data(), L.off.size() * 8);
        hs.update(L.items.data(), (size_t)h.nnz * 4);
        hs.update(L.adj.data(), L.adj.size() * 4);
        hs.update(L.landmarks.data(), L.landmarks.size() * 4);
        if (hs.h != h.checksum) throw std::runtime_error("SetIndex::load: checksum mismatch (corrupt file)");
    }
    try {
        validateParams(L.p);
    } catch (const std::invalid_argument& e) {
        throw std::runtime_error(std::string("SetIndex::load: ") + e.what());
    }
    if (h.n_lm_stored > h.n || h.n_lm_stored > h.n_landmark)
        throw std::runtime_error("SetIndex::load: bad landmark count");
    if (h.medoid >= (h.n ? h.n : 1u)) throw std::runtime_error("SetIndex::load: medoid out of range");
    if (L.off[0] != 0 || L.off[h.n] != h.nnz) throw std::runtime_error("SetIndex::load: inconsistent offsets");
    for (uint32_t i = 0; i < h.n; ++i) {
        if (L.off[i + 1] < L.off[i]) throw std::runtime_error("SetIndex::load: offsets not monotone");
        if (L.off[i + 1] > h.nnz) throw std::runtime_error("SetIndex::load: offset beyond nnz");
        const uint32_t* r = L.items.data() + L.off[i];
        if (!std::is_sorted(r, r + (L.off[i + 1] - L.off[i]), std::less_equal<uint32_t>()))
            throw std::runtime_error("SetIndex::load: row not strictly ascending");
    }
    for (uint32_t a : L.adj)
        if (a != kNone && a >= h.n) throw std::runtime_error("SetIndex::load: adjacency id out of range");
    for (uint32_t lm : L.landmarks)
        if (lm >= h.n) throw std::runtime_error("SetIndex::load: landmark out of range");
    if (L.p.sig_bits) buildSigs(L, resolveThreads(0)); // deterministic from items + seed
    buildRuntimeView(L, resolveThreads(0));
    *impl_ = std::move(L);
}

} // namespace ArcFlare
