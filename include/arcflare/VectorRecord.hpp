// include/arcflare/VectorRecord.hpp
// Reduced-precision float16 / bfloat16 conversion helpers for compact storage
// (e.g. RoutingPQ fused per-neighbor norms and fp16 raw_flat_ vectors).
#pragma once
#include <cstddef>
#include <cstdint>
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif
#include <bit>     // std::bit_cast (C++20/23): zero-overhead type-punning

namespace ArcFlare {

// ---------- fp16 utilities ----------

// Convert float32 → IEEE 754 float16, bit-identical to F16C _cvtss_sh(RNE):
// round-to-nearest-even, subnormal outputs, |x| >= 65520 → ±inf (not clamped to 65504),
// NaN → quiet NaN keeping the top 10 payload bits.
// Portable scalar implementation; float_to_fp16 below uses the hardware instruction when
// available. Kept always compiled so tests can check it on F16C machines too.
inline uint16_t float_to_fp16_scalar(float f) {
    const uint32_t u    = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t a    = u & 0x7FFFFFFFu;

    if (a > 0x7F800000u) return (uint16_t)(sign | 0x7E00u | ((a >> 13) & 0x3FFu));  // NaN
    if (a >= 0x477FF000u) return (uint16_t)(sign | 0x7C00u);                        // >= 65520, inf
    if (a < 0x38800000u) {                                                          // < 2^-14: subnormal/zero
        const uint32_t e = a >> 23;
        const uint32_t shift = 126u - e;   // value/2^-24 = mant24 >> shift
        if (shift > 24u) return (uint16_t)sign;   // < 2^-25 (also fp32 denormals/zero): rounds to 0
        const uint32_t mant = (a & 0x7FFFFFu) | 0x800000u;
        uint32_t q = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (q & 1u))) ++q;   // q == 0x400 is the min normal: correct
        return (uint16_t)(sign | q);
    }
    // Normal: rebias exponent (127 → 15), then RNE on the 13 dropped bits. A mantissa carry
    // propagates into the exponent field by plain integer addition.
    uint32_t r = a - 0x38000000u;
    r += 0xFFFu + ((r >> 13) & 1u);
    return (uint16_t)(sign | (r >> 13));
}

inline uint16_t float_to_fp16(float f) {
#if defined(__F16C__)
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    return float_to_fp16_scalar(f);
#endif
}

// ---------- bf16 utilities ----------
// bf16 = the top 16 bits of fp32: same 8-bit exponent, so the full fp32 dynamic range
// is preserved (no overflow for SIFT reconstructed norms ~2e5, which exceed fp16 max
// 65504). Used for the fused per-neighbor norm in the gpq4 block. Round-to-nearest-even.
inline uint16_t float_to_bf16(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    // NaN: force a quiet NaN that survives truncation.
    if (((u >> 23) & 0xFF) == 0xFF && (u & 0x7FFFFF)) return (uint16_t)((u >> 16) | 0x40);
    uint32_t rounding_bias = 0x7FFF + ((u >> 16) & 1);
    return (uint16_t)((u + rounding_bias) >> 16);
}

inline float bf16_to_float(uint16_t b) {
    return std::bit_cast<float>((uint32_t)b << 16);
}

// Convert IEEE 754 float16 → float32, including denormal normalization (exp16=0, mant≠0).
inline float fp16_to_float_scalar(uint16_t h) {
    uint32_t sign  = (h >> 15) & 0x1;
    uint32_t exp16 = (h >> 10) & 0x1F;
    uint32_t mant  = h & 0x3FF;

    uint32_t exp32, mant32;
    if (exp16 == 0) {
        if (mant == 0) { exp32 = 0; mant32 = 0; }
        else {
            // value = mant * 2^-24. mant<<14 puts the 10-bit mantissa one bit above the
            // fp32 field, so a mantissa with bit 9 set already has its leading 1 at bit 23
            // and represents 2^-15 (not 2^-14): start at exponent 127-15.
            exp32 = 127 - 15;
            mant32 = mant << (23 - 10 + 1);
            while (!(mant32 & 0x800000)) { mant32 <<= 1; exp32--; }
            mant32 &= ~0x800000;
        }
    } else if (exp16 == 31) {
        exp32 = 0xFF;
        mant32 = mant ? (mant << 13) : 0;
    } else {
        exp32 = exp16 + 127 - 15;
        mant32 = mant << 13;
    }
    uint32_t u2 = (sign << 31) | (exp32 << 23) | mant32;
    return std::bit_cast<float>(u2);
}

inline float fp16_to_float(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return fp16_to_float_scalar(h);
#endif
}

// Bulk float32 → IEEE 754 float16 conversion (RNE, bit-identical to float_to_fp16).
inline void convert_f32_to_fp16(const float* __restrict__ src,
                                uint16_t* __restrict__ dst,
                                size_t n) noexcept {
    size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_loadu_ps(src + i);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
#endif
#if defined(__AVX2__) && defined(__F16C__)
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i),
                         _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
#elif defined(__F16C__)
    for (; i + 4 <= n; i += 4) {
        const __m128 v = _mm_loadu_ps(src + i);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + i),
                         _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    }
#endif
    for (; i < n; ++i) dst[i] = float_to_fp16(src[i]);
}

} // namespace ArcFlare
