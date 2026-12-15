// include/arcflare/SignDistance.hpp
// Sign-bit distance for ArcFlare beam search routing — word-interleaved layout.
//
// Formula: δ(p, q) = popcount(XOR(sign_p, sign_q) AND OR(mag_p, mag_q)) / D
//   XOR(sign_p, sign_q): bit positions where sign bits differ.
//   OR(mag_p, mag_q):    bit positions where at least one vector has a significant component.
//   AND:                 dimensions that disagree in sign AND are numerically significant.
//   / D:                 normalize to [0, 1].
//
// This weighted Hamming distance approximates the angular distance between two SRHT-rotated
// and 2-plane-encoded vectors. Magnitude weighting (OR of mag planes) reduces the influence
// of near-zero dimensions on the distance estimate.
//
// Memory layout: interleaved sign/magnitude words per logical word i:
//   [sign₀, mag₀, sign₁, mag₁, …, sign_{words-1}, mag_{words-1}]
// D=128 → words=2 → 4×uint64_t = 32 bytes = fits one cache line.
// Interleaved layout keeps sign and magnitude of the same word in the same cache line,
// enabling the deinterleave step (unpacklo/unpackhi) to operate on hot data.
//
// Three SIMD paths selected at compile time:
//   __AVX512F__ + VPOPCNTDQ — 512-bit popcnt, 8 logical words per iteration
//   __AVX512F__ or __AVX2__ — 256-bit deinterleave + scalar __builtin_popcountll, 4 words/iter
//   generic                 — scalar loop, word-by-word
#pragma once

#include <cassert>
#include <cstdint>

#if defined(__AVX512F__) || defined(__AVX2__)
#  include <immintrin.h>
#endif

namespace ArcFlare {

// ---------------------------------------------------------------------------
// AVX-512 path — requires AVX512F + AVX512VPOPCNTDQ
// Processes 8 logical words (16 uint64_t from the interleaved array) per iteration.
// ---------------------------------------------------------------------------
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)

inline float signDist(const uint64_t* __restrict__ p,
                      const uint64_t* __restrict__ q,
                      int words,
                      int D) noexcept {
  assert(D > 0 && "signDist: D must be positive");
  __m512i acc = _mm512_setzero_si512();
  int i = 0;
  for (; i + 8 <= words; i += 8) {
    // Load 16 uint64_t each = 8 interleaved (sign,mag) word pairs from p and q.
    __m512i vp0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p + i * 2));
    __m512i vp1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(p + i * 2 + 8));
    __m512i vq0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q + i * 2));
    __m512i vq1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q + i * 2 + 8));
    // Deinterleave: unpacklo gathers even (sign) words, unpackhi gathers odd (mag) words.
    __m512i sign_p = _mm512_unpacklo_epi64(vp0, vp1);
    __m512i mag_p  = _mm512_unpackhi_epi64(vp0, vp1);
    __m512i sign_q = _mm512_unpacklo_epi64(vq0, vq1);
    __m512i mag_q  = _mm512_unpackhi_epi64(vq0, vq1);
    // Apply formula: XOR(sign_p, sign_q) AND OR(mag_p, mag_q)
    __m512i xr  = _mm512_xor_si512(sign_p, sign_q);
    __m512i ors = _mm512_or_si512(mag_p,   mag_q);
    __m512i msk = _mm512_and_si512(xr, ors);
    acc         = _mm512_add_epi64(acc, _mm512_popcnt_epi64(msk));
  }
  uint64_t total = static_cast<uint64_t>(_mm512_reduce_add_epi64(acc));
  for (; i < words; ++i) {
    uint64_t pA = p[i*2], pB = p[i*2+1], qA = q[i*2], qB = q[i*2+1];
    total += static_cast<uint64_t>(__builtin_popcountll((pA ^ qA) & (pB | qB)));
  }
  return static_cast<float>(total) / static_cast<float>(D);
}

// ---------------------------------------------------------------------------
// AVX2 path — deinterleave 4 logical words per iteration, scalar popcount on result.
// ---------------------------------------------------------------------------
#elif defined(__AVX512F__) || defined(__AVX2__)

inline float signDist(const uint64_t* __restrict__ p,
                      const uint64_t* __restrict__ q,
                      int words,
                      int D) noexcept {
  assert(D > 0 && "signDist: D must be positive");
  uint64_t total = 0;
  int i = 0;
  for (; i + 4 <= words; i += 4) {
    // Load 8 uint64_t each = 4 interleaved (sign,mag) pairs from p and q.
    __m256i vp_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i * 2));
    __m256i vp_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i * 2 + 4));
    __m256i vq_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i * 2));
    __m256i vq_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i * 2 + 4));
    // Deinterleave via unpacklo/unpackhi to separate sign and magnitude planes.
    __m256i sign_p = _mm256_unpacklo_epi64(vp_lo, vp_hi);
    __m256i mag_p  = _mm256_unpackhi_epi64(vp_lo, vp_hi);
    __m256i sign_q = _mm256_unpacklo_epi64(vq_lo, vq_hi);
    __m256i mag_q  = _mm256_unpackhi_epi64(vq_lo, vq_hi);
    // Formula: XOR(sign_p, sign_q) AND OR(mag_p, mag_q)
    __m256i xr  = _mm256_xor_si256(sign_p, sign_q);
    __m256i ors = _mm256_or_si256(mag_p,   mag_q);
    __m256i msk = _mm256_and_si256(xr, ors);
    alignas(32) uint64_t tmp[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), msk);
    total += __builtin_popcountll(tmp[0]) + __builtin_popcountll(tmp[1])
           + __builtin_popcountll(tmp[2]) + __builtin_popcountll(tmp[3]);
  }
  for (; i < words; ++i) {
    uint64_t pA = p[i*2], pB = p[i*2+1], qA = q[i*2], qB = q[i*2+1];
    total += static_cast<uint64_t>(__builtin_popcountll((pA ^ qA) & (pB | qB)));
  }
  return static_cast<float>(total) / static_cast<float>(D);
}

// ---------------------------------------------------------------------------
// Generic (scalar) path
// ---------------------------------------------------------------------------
#else

inline float signDist(const uint64_t* __restrict__ p,
                      const uint64_t* __restrict__ q,
                      int words,
                      int D) noexcept {
  assert(D > 0 && "signDist: D must be positive");
  uint64_t total = 0;
  for (int i = 0; i < words; ++i) {
    uint64_t pA = p[i * 2], pB = p[i * 2 + 1];
    uint64_t qA = q[i * 2], qB = q[i * 2 + 1];
    total += static_cast<uint64_t>(__builtin_popcountll((pA ^ qA) & (pB | qB)));
  }
  return static_cast<float>(total) / static_cast<float>(D);
}

#endif  // AF_AVX512 / AF_AVX2 / generic

}  // namespace ArcFlare
