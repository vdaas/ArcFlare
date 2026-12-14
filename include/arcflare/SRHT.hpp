// include/arcflare/SRHT.hpp
// Structured Randomized Hadamard Transform (SRHT).
//
// Computes y = (1/√D) · H · D_rand · x, where:
//   D_rand = random ±1 diagonal matrix (diag_): independently sign-flips each input dimension,
//            breaking the Hadamard matrix's structured symmetry so the rotation is data-oblivious.
//   H      = Walsh-Hadamard Transform (WHT): orthogonal, O(D log D), computed in-place.
//
// Purpose: maps input vectors to an approximately isotropic distribution so that sign
// quantization errors are uniform across all dimensions. Without this rotation, non-negative
// vectors (e.g. SIFT histograms after L2 normalization) would map most sign bits to zero,
// making the sign encoding useless.
//
// D=128 specialization (apply_avx512_d128 / apply_avx2_d128):
//   All 7 WHT butterfly stages are unrolled into register-only SIMD passes — no intermediate
//   writes between stages. Each stage uses vector permutes (shuffle_f32x4 / permute_ps) and
//   blend masks to implement the (a,b)→(a+b, a-b) butterfly over 8-wide (AVX2) or 16-wide
//   (AVX-512) lanes. The final stage fuses the stride-1 butterfly with the 1/√D scale.
//
// Invariant: D must be a power of 2 and ≥ 2.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <utility>
#include <vector>
#include <random>
#include <cassert>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__AVX__)
#  include <immintrin.h>
#endif

namespace ArcFlare {

class SRHT {
public:
    // Construct from a pre-generated ±1 diagonal vector (e.g. loaded from a saved index).
    // diag.size() must be a power of 2 and ≥ 2.
    explicit SRHT(std::vector<float> diag)
        : D_((int)diag.size()), diag_(std::move(diag))
    {
        assert((D_ & (D_ - 1)) == 0 && D_ >= 2);
        inv_sqrt_D_ = 1.f / std::sqrt((float)D_);
    }

    // Construct with a randomly generated ±1 diagonal seeded by `seed`.
    // Each entry is independently ±1 (Rademacher distribution).
    // The same seed must be used at both index-build time and query time.
    SRHT(int D, uint64_t seed)
        : D_(D)
    {
        assert((D & (D - 1)) == 0 && D >= 2);
        diag_.resize(D);
        std::mt19937_64 rng(seed);
        for (int i = 0; i < D; ++i)
            diag_[i] = (rng() & 1) ? 1.f : -1.f;
        inv_sqrt_D_ = 1.f / std::sqrt((float)D);
    }

    // Apply the full SRHT: y = (1/√D) · H · D_rand · x.
    // Dispatches to D=32/64/128 SIMD path (AVX-512 or AVX2) when available, else generic.
    void apply(const float* __restrict__ x, float* __restrict__ y) const {
#if defined(__AVX512F__)
#if defined(__AVX2__)
        if (D_ == 32)   { apply_avx2_d32(x, y);    return; }
        if (D_ == 64)   { apply_avx2_d64(x, y);    return; }
#endif
        if (D_ == 128)  { apply_avx512_d128(x, y); return; }
        if (D_ == 256)  { apply_avx512_d256(x, y); return; }
        if (D_ == 512)  { apply_avx512_d512(x, y); return; }
        if (D_ == 1024) { apply_avx512_d1024(x, y); return; }
#elif defined(__AVX2__)
        if (D_ == 32)   { apply_avx2_d32(x, y);   return; }
        if (D_ == 64)   { apply_avx2_d64(x, y);   return; }
        if (D_ == 128)  { apply_avx2_d128(x, y);  return; }
        if (D_ == 1024) { apply_avx2_d1024(x, y); return; }
#endif
        static thread_local std::vector<float> tmp;
        // WHT requires power-of-2 size; zero-pad to next power-of-2 if needed.
        int wht_n = D_;
        if ((wht_n & (wht_n - 1)) != 0) {
            wht_n = 1;
            while (wht_n < D_) wht_n <<= 1;
        }
        tmp.assign(static_cast<size_t>(wht_n), 0.f);
        for (int i = 0; i < D_; ++i) tmp[i] = diag_[i] * x[i];
        wht(tmp.data(), wht_n);
        for (int i = 0; i < D_; ++i) y[i] = tmp[i] * inv_sqrt_D_;
    }

    // Apply WHT + scale without the D_rand diagonal: y = (1/√D) · H · x.
    // Used when the diagonal has already been applied (e.g. query preprocessing variants).
    void apply_hadamard_only(const float* __restrict__ x, float* __restrict__ y) const {
        std::vector<float> tmp(x, x + D_);
        wht(tmp.data(), D_);
        for (int i = 0; i < D_; ++i) y[i] = tmp[i] * inv_sqrt_D_;
    }

    int dim() const { return D_; }
    const std::vector<float>& diag() const { return diag_; }

    void serialize(std::vector<float>& out) const { out = diag_; }
    void deserialize(const std::vector<float>& in) {
        assert((int)in.size() == D_);
        diag_ = in;
        inv_sqrt_D_ = 1.f / std::sqrt((float)D_);
    }

private:
    int D_;
    float inv_sqrt_D_;
    std::vector<float> diag_;

    // Walsh-Hadamard Transform, in-place, unnormalized.
    // Butterfly decomposition: for each stride len (from n/2 down to 1), computes
    // all non-overlapping (a,b) → (a+b, a-b) pairs. Total n·log₂(n) additions.
    // The 1/√D normalization is applied by the caller after the full transform.
    static void wht(float* x, int n) {
        for (int len = n >> 1; len >= 1; len >>= 1) {
            for (int i = 0; i < n; i += len << 1) {
                for (int j = 0; j < len; ++j) {
                    float a = x[i + j];
                    float b = x[i + j + len];
                    x[i + j]       = a + b;
                    x[i + j + len] = a - b;
                }
            }
        }
    }

#if defined(__AVX512F__)
    // In-ZMM 16-element (4-stage, stride 8->1) butterfly + 1/sqrt(D) scale.
    static inline __attribute__((always_inline)) __m512 wht16_avx512(__m512 v, __m512 scale_v) {
        __m512 p = _mm512_shuffle_f32x4(v, v, 0x4E);
        v = _mm512_mask_blend_ps(0xFF00, _mm512_add_ps(v, p), _mm512_sub_ps(p, v));
        p = _mm512_shuffle_f32x4(v, v, 0xB1);
        v = _mm512_mask_blend_ps(0xF0F0, _mm512_add_ps(v, p), _mm512_sub_ps(p, v));
        __m512 ga = _mm512_permute_ps(v, 0x44);
        __m512 gb = _mm512_permute_ps(v, 0xEE);
        v = _mm512_mask_blend_ps(0xCCCC, _mm512_add_ps(ga, gb), _mm512_sub_ps(ga, gb));
        ga = _mm512_permute_ps(v, 0xA0);
        gb = _mm512_permute_ps(v, 0xF5);
        return _mm512_mask_blend_ps(0xAAAA,
            _mm512_mul_ps(_mm512_add_ps(ga, gb), scale_v),
            _mm512_mul_ps(_mm512_sub_ps(ga, gb), scale_v));
    }

    // D=128 SRHT via AVX-512F. Executes all 7 WHT butterfly stages in-register
    // using 512-bit ZMM registers (16 floats each), with no intermediate memory stores.
    //
    // Stage 1 (stride=64): fused D_rand multiply + first butterfly.
    //   a = diag[i]*x[i], b = diag[i+64]*x[i+64]; y[i]=a+b, y[i+64]=a-b.
    //   16-wide loads cover all 128 elements in 4 iterations over i in [0,64).
    //
    // Stages 2-3 (stride=32, 16): nested add/sub butterfly within y[0..127].
    //
    // Stage 4 (stride=8): _mm512_shuffle_f32x4(0x4E) swaps 256-bit halves [A|B|C|D]→[C|D|A|B],
    //   making y[i] and y[i+8] adjacent in the two halves. Blend 0xFF00 writes sums
    //   into the lower 8 lanes and differences (perm-v) into the upper 8.
    //
    // Stage 5 (stride=4): shuffle_f32x4(0xB1) swaps adjacent 128-bit chunks [A|B|C|D]→[B|A|D|C].
    //   Same blend pattern 0xFF00.
    //
    // Stage 6 (stride=2): permute_ps(0x44)=[a,b,a,b] and permute_ps(0xEE)=[c,d,c,d] per lane.
    //   Blend 0xCCCC interleaves sums (even positions) and differences (odd positions).
    //
    // Stage 7 (stride=1) + scale: permute_ps(0xA0)=[a,a,c,c] and permute_ps(0xF5)=[b,b,d,d],
    //   blend 0xAAAA (odd positions from diff), multiply both sum and diff by inv_sqrt_D_.
    void apply_avx512_d128(const float* __restrict__ x, float* __restrict__ y) const {
        const float* __restrict__ diag = diag_.data();

        // Stage 1: D_rand multiply + stride=64 butterfly
        for (int i = 0; i < 64; i += 16) {
            __m512 da = _mm512_loadu_ps(diag + i);
            __m512 db = _mm512_loadu_ps(diag + i + 64);
            __m512 xa = _mm512_loadu_ps(x + i);
            __m512 xb = _mm512_loadu_ps(x + i + 64);
            __m512 a  = _mm512_mul_ps(da, xa);
            __m512 b  = _mm512_mul_ps(db, xb);
            _mm512_storeu_ps(y + i,      _mm512_add_ps(a, b));
            _mm512_storeu_ps(y + i + 64, _mm512_sub_ps(a, b));
        }

        // Stage 2: stride=32 butterfly (two 64-element halves, each 16-wide)
        for (int blk = 0; blk < 128; blk += 64) {
            for (int i = 0; i < 32; i += 16) {
                __m512 a = _mm512_loadu_ps(y + blk + i);
                __m512 b = _mm512_loadu_ps(y + blk + i + 32);
                _mm512_storeu_ps(y + blk + i,      _mm512_add_ps(a, b));
                _mm512_storeu_ps(y + blk + i + 32, _mm512_sub_ps(a, b));
            }
        }

        // Stage 3: stride=16 butterfly (four 32-element blocks, each a single ZMM pair)
        for (int blk = 0; blk < 128; blk += 32) {
            __m512 a = _mm512_loadu_ps(y + blk);
            __m512 b = _mm512_loadu_ps(y + blk + 16);
            _mm512_storeu_ps(y + blk,      _mm512_add_ps(a, b));
            _mm512_storeu_ps(y + blk + 16, _mm512_sub_ps(a, b));
        }

        const __m512 scale_v = _mm512_set1_ps(inv_sqrt_D_);
        for (int blk = 0; blk < 128; blk += 16)
            _mm512_storeu_ps(y + blk, wht16_avx512(_mm512_loadu_ps(y + blk), scale_v));
    }

    // D=256 SRHT via AVX-512F. 256 floats in 16 ZMM registers (zmm0..zmm15).
    // 8 WHT stages: stages 1-4 inter-register add/sub butterflies,
    // stages 5-8 in-register using permutes/blends (same as D=128 stages 4-7).
    //
    // Stage 1 (stride=128): butterfly between r[0..7] and r[8..15].
    // Stage 2 (stride=64):  butterfly within pairs-of-4 (a[0..3]↔a[4..7], a[8..11]↔a[12..15]).
    // Stage 3 (stride=32):  butterfly within pairs-of-2.
    // Stage 4 (stride=16):  butterfly between adjacent register pairs.
    // Stages 5-8: in-register, identical to D=128 stages 4-7.
    void apply_avx512_d256(const float* __restrict__ x, float* __restrict__ y) const {
        const float* __restrict__ diag = diag_.data();

        // Load and apply D_rand: 16 ZMM registers × 16 floats = 256 floats
        __m512 r0  = _mm512_mul_ps(_mm512_loadu_ps(diag),      _mm512_loadu_ps(x));
        __m512 r1  = _mm512_mul_ps(_mm512_loadu_ps(diag+16),   _mm512_loadu_ps(x+16));
        __m512 r2  = _mm512_mul_ps(_mm512_loadu_ps(diag+32),   _mm512_loadu_ps(x+32));
        __m512 r3  = _mm512_mul_ps(_mm512_loadu_ps(diag+48),   _mm512_loadu_ps(x+48));
        __m512 r4  = _mm512_mul_ps(_mm512_loadu_ps(diag+64),   _mm512_loadu_ps(x+64));
        __m512 r5  = _mm512_mul_ps(_mm512_loadu_ps(diag+80),   _mm512_loadu_ps(x+80));
        __m512 r6  = _mm512_mul_ps(_mm512_loadu_ps(diag+96),   _mm512_loadu_ps(x+96));
        __m512 r7  = _mm512_mul_ps(_mm512_loadu_ps(diag+112),  _mm512_loadu_ps(x+112));
        __m512 r8  = _mm512_mul_ps(_mm512_loadu_ps(diag+128),  _mm512_loadu_ps(x+128));
        __m512 r9  = _mm512_mul_ps(_mm512_loadu_ps(diag+144),  _mm512_loadu_ps(x+144));
        __m512 r10 = _mm512_mul_ps(_mm512_loadu_ps(diag+160),  _mm512_loadu_ps(x+160));
        __m512 r11 = _mm512_mul_ps(_mm512_loadu_ps(diag+176),  _mm512_loadu_ps(x+176));
        __m512 r12 = _mm512_mul_ps(_mm512_loadu_ps(diag+192),  _mm512_loadu_ps(x+192));
        __m512 r13 = _mm512_mul_ps(_mm512_loadu_ps(diag+208),  _mm512_loadu_ps(x+208));
        __m512 r14 = _mm512_mul_ps(_mm512_loadu_ps(diag+224),  _mm512_loadu_ps(x+224));
        __m512 r15 = _mm512_mul_ps(_mm512_loadu_ps(diag+240),  _mm512_loadu_ps(x+240));

        // Stage 1 (stride=128): butterfly between lower and upper 8-register halves
        __m512 a0  = _mm512_add_ps(r0,  r8);   __m512 a8  = _mm512_sub_ps(r0,  r8);
        __m512 a1  = _mm512_add_ps(r1,  r9);   __m512 a9  = _mm512_sub_ps(r1,  r9);
        __m512 a2  = _mm512_add_ps(r2,  r10);  __m512 a10 = _mm512_sub_ps(r2,  r10);
        __m512 a3  = _mm512_add_ps(r3,  r11);  __m512 a11 = _mm512_sub_ps(r3,  r11);
        __m512 a4  = _mm512_add_ps(r4,  r12);  __m512 a12 = _mm512_sub_ps(r4,  r12);
        __m512 a5  = _mm512_add_ps(r5,  r13);  __m512 a13 = _mm512_sub_ps(r5,  r13);
        __m512 a6  = _mm512_add_ps(r6,  r14);  __m512 a14 = _mm512_sub_ps(r6,  r14);
        __m512 a7  = _mm512_add_ps(r7,  r15);  __m512 a15 = _mm512_sub_ps(r7,  r15);

        // Stage 2 (stride=64): butterfly between groups of 4
        __m512 b0  = _mm512_add_ps(a0,  a4);   __m512 b4  = _mm512_sub_ps(a0,  a4);
        __m512 b1  = _mm512_add_ps(a1,  a5);   __m512 b5  = _mm512_sub_ps(a1,  a5);
        __m512 b2  = _mm512_add_ps(a2,  a6);   __m512 b6  = _mm512_sub_ps(a2,  a6);
        __m512 b3  = _mm512_add_ps(a3,  a7);   __m512 b7  = _mm512_sub_ps(a3,  a7);
        __m512 b8  = _mm512_add_ps(a8,  a12);  __m512 b12 = _mm512_sub_ps(a8,  a12);
        __m512 b9  = _mm512_add_ps(a9,  a13);  __m512 b13 = _mm512_sub_ps(a9,  a13);
        __m512 b10 = _mm512_add_ps(a10, a14);  __m512 b14 = _mm512_sub_ps(a10, a14);
        __m512 b11 = _mm512_add_ps(a11, a15);  __m512 b15 = _mm512_sub_ps(a11, a15);

        // Stage 3 (stride=32): butterfly between groups of 2
        __m512 c0  = _mm512_add_ps(b0,  b2);   __m512 c2  = _mm512_sub_ps(b0,  b2);
        __m512 c1  = _mm512_add_ps(b1,  b3);   __m512 c3  = _mm512_sub_ps(b1,  b3);
        __m512 c4  = _mm512_add_ps(b4,  b6);   __m512 c6  = _mm512_sub_ps(b4,  b6);
        __m512 c5  = _mm512_add_ps(b5,  b7);   __m512 c7  = _mm512_sub_ps(b5,  b7);
        __m512 c8  = _mm512_add_ps(b8,  b10);  __m512 c10 = _mm512_sub_ps(b8,  b10);
        __m512 c9  = _mm512_add_ps(b9,  b11);  __m512 c11 = _mm512_sub_ps(b9,  b11);
        __m512 c12 = _mm512_add_ps(b12, b14);  __m512 c14 = _mm512_sub_ps(b12, b14);
        __m512 c13 = _mm512_add_ps(b13, b15);  __m512 c15 = _mm512_sub_ps(b13, b15);

        // Stage 4 (stride=16): butterfly between adjacent register pairs
        __m512 d0  = _mm512_add_ps(c0,  c1);   __m512 d1  = _mm512_sub_ps(c0,  c1);
        __m512 d2  = _mm512_add_ps(c2,  c3);   __m512 d3  = _mm512_sub_ps(c2,  c3);
        __m512 d4  = _mm512_add_ps(c4,  c5);   __m512 d5  = _mm512_sub_ps(c4,  c5);
        __m512 d6  = _mm512_add_ps(c6,  c7);   __m512 d7  = _mm512_sub_ps(c6,  c7);
        __m512 d8  = _mm512_add_ps(c8,  c9);   __m512 d9  = _mm512_sub_ps(c8,  c9);
        __m512 d10 = _mm512_add_ps(c10, c11);  __m512 d11 = _mm512_sub_ps(c10, c11);
        __m512 d12 = _mm512_add_ps(c12, c13);  __m512 d13 = _mm512_sub_ps(c12, c13);
        __m512 d14 = _mm512_add_ps(c14, c15);  __m512 d15 = _mm512_sub_ps(c14, c15);

        const __m512 sc256 = _mm512_set1_ps(inv_sqrt_D_);
        d0 =wht16_avx512(d0,  sc256); d1 =wht16_avx512(d1,  sc256);
        d2 =wht16_avx512(d2,  sc256); d3 =wht16_avx512(d3,  sc256);
        d4 =wht16_avx512(d4,  sc256); d5 =wht16_avx512(d5,  sc256);
        d6 =wht16_avx512(d6,  sc256); d7 =wht16_avx512(d7,  sc256);
        d8 =wht16_avx512(d8,  sc256); d9 =wht16_avx512(d9,  sc256);
        d10=wht16_avx512(d10, sc256); d11=wht16_avx512(d11, sc256);
        d12=wht16_avx512(d12, sc256); d13=wht16_avx512(d13, sc256);
        d14=wht16_avx512(d14, sc256); d15=wht16_avx512(d15, sc256);

        _mm512_storeu_ps(y,      d0);  _mm512_storeu_ps(y+16,  d1);
        _mm512_storeu_ps(y+32,   d2);  _mm512_storeu_ps(y+48,  d3);
        _mm512_storeu_ps(y+64,   d4);  _mm512_storeu_ps(y+80,  d5);
        _mm512_storeu_ps(y+96,   d6);  _mm512_storeu_ps(y+112, d7);
        _mm512_storeu_ps(y+128,  d8);  _mm512_storeu_ps(y+144, d9);
        _mm512_storeu_ps(y+160,  d10); _mm512_storeu_ps(y+176, d11);
        _mm512_storeu_ps(y+192,  d12); _mm512_storeu_ps(y+208, d13);
        _mm512_storeu_ps(y+224,  d14); _mm512_storeu_ps(y+240, d15);
    }

    // In-register 512-element WHT (9 stages) + scale, shared by D=512 and D=1024.
    static void wht512_avx512(__m512 r[32], __m512 sc) {
        // Stage (stride=256): r[0..15] ↔ r[16..31]
        for (int i = 0; i < 16; ++i) {
            __m512 s = _mm512_add_ps(r[i], r[i+16]);
            __m512 d = _mm512_sub_ps(r[i], r[i+16]);
            r[i] = s; r[i+16] = d;
        }
        for (int base = 0; base < 32; base += 16)
            for (int i = 0; i < 8; ++i) {
                __m512 s = _mm512_add_ps(r[base+i], r[base+i+8]);
                __m512 d = _mm512_sub_ps(r[base+i], r[base+i+8]);
                r[base+i] = s; r[base+i+8] = d;
            }
        for (int base = 0; base < 32; base += 8)
            for (int i = 0; i < 4; ++i) {
                __m512 s = _mm512_add_ps(r[base+i], r[base+i+4]);
                __m512 d = _mm512_sub_ps(r[base+i], r[base+i+4]);
                r[base+i] = s; r[base+i+4] = d;
            }
        for (int base = 0; base < 32; base += 4)
            for (int i = 0; i < 2; ++i) {
                __m512 s = _mm512_add_ps(r[base+i], r[base+i+2]);
                __m512 d = _mm512_sub_ps(r[base+i], r[base+i+2]);
                r[base+i] = s; r[base+i+2] = d;
            }
        for (int i = 0; i < 32; i += 2) {
            __m512 s = _mm512_add_ps(r[i], r[i+1]);
            __m512 d = _mm512_sub_ps(r[i], r[i+1]);
            r[i] = s; r[i+1] = d;
        }
        for (int i = 0; i < 32; ++i) r[i] = wht16_avx512(r[i], sc);
    }

    // D=512 SRHT via AVX-512F. 512 floats fill all 32 ZMM registers (zmm0..zmm31).
    void apply_avx512_d512(const float* __restrict__ x, float* __restrict__ y) const {
        const float* __restrict__ diag = diag_.data();
        __m512 r[32];
        for (int i = 0; i < 32; ++i)
            r[i] = _mm512_mul_ps(_mm512_loadu_ps(diag + i*16), _mm512_loadu_ps(x + i*16));
        wht512_avx512(r, _mm512_set1_ps(inv_sqrt_D_));
        for (int i = 0; i < 32; ++i)
            _mm512_storeu_ps(y + i*16, r[i]);
    }

    // D=1024 SRHT via AVX-512F: stride=512 fused diag pass, then two register-resident 512-blocks.
    void apply_avx512_d1024(const float* __restrict__ x, float* __restrict__ y) const {
        const float* __restrict__ diag = diag_.data();
        for (int i = 0; i < 512; i += 16) {
            __m512 a = _mm512_mul_ps(_mm512_loadu_ps(diag + i),       _mm512_loadu_ps(x + i));
            __m512 b = _mm512_mul_ps(_mm512_loadu_ps(diag + i + 512), _mm512_loadu_ps(x + i + 512));
            _mm512_storeu_ps(y + i,       _mm512_add_ps(a, b));
            _mm512_storeu_ps(y + i + 512, _mm512_sub_ps(a, b));
        }
        const __m512 sc = _mm512_set1_ps(inv_sqrt_D_);
        for (int half = 0; half < 1024; half += 512) {
            float* p = y + half;
            __m512 r[32];
            for (int i = 0; i < 32; ++i)
                r[i] = _mm512_loadu_ps(p + i * 16);
            wht512_avx512(r, sc);
            for (int i = 0; i < 32; ++i)
                _mm512_storeu_ps(p + i * 16, r[i]);
        }
    }
#endif // __AVX512F__

#if defined(__AVX2__)
    // In-YMM 8-element (3-stage, stride 4->1) butterfly + 1/sqrt(D) scale.
    static inline __attribute__((always_inline)) __m256 wht8_avx2(__m256 v, __m256 scale_v) {
        __m256 p = _mm256_permute2f128_ps(v, v, 1);
        v = _mm256_blend_ps(_mm256_add_ps(v, p), _mm256_sub_ps(p, v), 0xF0);
        __m256 ga = _mm256_permute_ps(v, 0x44);
        __m256 gb = _mm256_permute_ps(v, 0xEE);
        v = _mm256_blend_ps(_mm256_add_ps(ga, gb), _mm256_sub_ps(ga, gb), 0xCC);
        ga = _mm256_permute_ps(v, 0xA0);
        gb = _mm256_permute_ps(v, 0xF5);
        return _mm256_blend_ps(
            _mm256_mul_ps(_mm256_add_ps(ga, gb), scale_v),
            _mm256_mul_ps(_mm256_sub_ps(ga, gb), scale_v), 0xAA);
    }
    // D=128 SRHT via AVX2. Same 7-stage WHT structure as apply_avx512_d128 but with
    // 256-bit YMM registers (8 floats). Stages 1-4 use sequential load/store pairs
    // across multiple block iterations; stages 5-7 use in-register permutes and blends.
    //
    // Stage 5 (stride=4): permute2f128(v, v, 1) swaps 128-bit halves, blend 0xF0 selects
    //   sums into lower 4 and differences into upper 4 lanes.
    // Stage 6 (stride=2): permute_ps(0x44/0xEE) + blend 0xCC (same as AVX-512 stage 6).
    // Stage 7 (stride=1) + scale: permute_ps(0xA0/0xF5) + blend 0xAA + multiply.
    void apply_avx2_d128(const float* __restrict__ x, float* __restrict__ y) const {
        const float* __restrict__ diag = diag_.data();

        // Stage 1: D_rand multiply + stride=64 butterfly
        for (int i = 0; i < 64; i += 8) {
            __m256 da = _mm256_loadu_ps(diag + i);
            __m256 db = _mm256_loadu_ps(diag + i + 64);
            __m256 xa = _mm256_loadu_ps(x + i);
            __m256 xb = _mm256_loadu_ps(x + i + 64);
            __m256 a  = _mm256_mul_ps(da, xa);
            __m256 b  = _mm256_mul_ps(db, xb);
            _mm256_storeu_ps(y + i,      _mm256_add_ps(a, b));
            _mm256_storeu_ps(y + i + 64, _mm256_sub_ps(a, b));
        }

        // Stage 2: stride=32
        for (int blk = 0; blk < 128; blk += 64) {
            for (int i = 0; i < 32; i += 8) {
                __m256 a = _mm256_loadu_ps(y + blk + i);
                __m256 b = _mm256_loadu_ps(y + blk + i + 32);
                _mm256_storeu_ps(y + blk + i,      _mm256_add_ps(a, b));
                _mm256_storeu_ps(y + blk + i + 32, _mm256_sub_ps(a, b));
            }
        }

        // Stage 3: stride=16
        for (int blk = 0; blk < 128; blk += 32) {
            for (int i = 0; i < 16; i += 8) {
                __m256 a = _mm256_loadu_ps(y + blk + i);
                __m256 b = _mm256_loadu_ps(y + blk + i + 16);
                _mm256_storeu_ps(y + blk + i,      _mm256_add_ps(a, b));
                _mm256_storeu_ps(y + blk + i + 16, _mm256_sub_ps(a, b));
            }
        }

        // Stage 4: stride=8
        for (int blk = 0; blk < 128; blk += 16) {
            __m256 a = _mm256_loadu_ps(y + blk);
            __m256 b = _mm256_loadu_ps(y + blk + 8);
            _mm256_storeu_ps(y + blk,     _mm256_add_ps(a, b));
            _mm256_storeu_ps(y + blk + 8, _mm256_sub_ps(a, b));
        }

        const __m256 scale_v = _mm256_set1_ps(inv_sqrt_D_);
        for (int i = 0; i < 128; i += 8)
            _mm256_storeu_ps(y + i, wht8_avx2(_mm256_loadu_ps(y + i), scale_v));
    }

    // D=32 SRHT via AVX2. All 32 floats fit in 4 YMM registers (ymm0..ymm3).
    // 5 WHT butterfly stages, fully in-register with no intermediate stores.
    //
    // Stage 1 (stride=16): cross-register butterfly between (r0,r2) and (r1,r3).
    //   a0=r0+r2, a1=r1+r3 (sum halves), a2=r0-r2, a3=r1-r3 (diff halves).
    //
    // Stage 2 (stride=8): cross-register butterfly between adjacent pairs.
    //   b0=a0+a1, b1=a0-a1, b2=a2+a3, b3=a2-a3.
    //
    // Stages 3-5 (stride=4,2,1): same as D=128 stages 5-7, applied per-register.
    //   Stage 3: permute2f128(v,v,1) swaps 128-bit halves, blend 0xF0.
    //   Stage 4: permute_ps(0x44/0xEE) + blend 0xCC.
    //   Stage 5 + scale: permute_ps(0xA0/0xF5) + blend 0xAA + multiply.
    void apply_avx2_d32(const float* __restrict__ x, float* __restrict__ y) const {
        const float* __restrict__ diag = diag_.data();

        // Load and apply D_rand diagonal: r[i] = diag[i*8..(i+1)*8-1] * x[i*8..(i+1)*8-1]
        __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(diag),      _mm256_loadu_ps(x));
        __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(diag + 8),  _mm256_loadu_ps(x + 8));
        __m256 r2 = _mm256_mul_ps(_mm256_loadu_ps(diag + 16), _mm256_loadu_ps(x + 16));
        __m256 r3 = _mm256_mul_ps(_mm256_loadu_ps(diag + 24), _mm256_loadu_ps(x + 24));

        // Stage 1 (stride=16): butterfly between upper/lower 16-element halves
        __m256 a0 = _mm256_add_ps(r0, r2);
        __m256 a1 = _mm256_add_ps(r1, r3);
        __m256 a2 = _mm256_sub_ps(r0, r2);
        __m256 a3 = _mm256_sub_ps(r1, r3);

        // Stage 2 (stride=8): butterfly between adjacent 8-element registers
        __m256 b0 = _mm256_add_ps(a0, a1);
        __m256 b1 = _mm256_sub_ps(a0, a1);
        __m256 b2 = _mm256_add_ps(a2, a3);
        __m256 b3 = _mm256_sub_ps(a2, a3);

        const __m256 sc = _mm256_set1_ps(inv_sqrt_D_);
        b0 = wht8_avx2(b0, sc); b1 = wht8_avx2(b1, sc);
        b2 = wht8_avx2(b2, sc); b3 = wht8_avx2(b3, sc);

        _mm256_storeu_ps(y,      b0);
        _mm256_storeu_ps(y + 8,  b1);
        _mm256_storeu_ps(y + 16, b2);
        _mm256_storeu_ps(y + 24, b3);
    }

    // D=64 SRHT via AVX2. All 64 floats fit in 8 YMM registers (ymm0..ymm7).
    // 6 WHT butterfly stages, fully in-register with no intermediate stores.
    //
    // Stage 1 (stride=32): cross-register butterfly between (r0,r4)..(r3,r7).
    //   a[i] = r[i] + r[i+4], a[i+4] = r[i] - r[i+4], for i in 0..3.
    //
    // Stage 2 (stride=16): cross-register butterfly between (a0,a2),(a1,a3),(a4,a6),(a5,a7).
    //   b[0]=a0+a2, b[1]=a1+a3, b[2]=a0-a2, b[3]=a1-a3,
    //   b[4]=a4+a6, b[5]=a5+a7, b[6]=a4-a6, b[7]=a5-a7.
    //
    // Stage 3 (stride=8): cross-register butterfly between adjacent pairs.
    //   c[0]=b0+b1, c[1]=b0-b1, c[2]=b2+b3, c[3]=b2-b3,
    //   c[4]=b4+b5, c[5]=b4-b5, c[6]=b6+b7, c[7]=b6-b7.
    //
    // Stages 4-6 (stride=4,2,1): same as D=32 stages 3-5, applied per-register.
    void apply_avx2_d64(const float* __restrict__ x, float* __restrict__ y) const {
        const float* __restrict__ diag = diag_.data();

        // Load and apply D_rand diagonal
        __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(diag),      _mm256_loadu_ps(x));
        __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(diag + 8),  _mm256_loadu_ps(x + 8));
        __m256 r2 = _mm256_mul_ps(_mm256_loadu_ps(diag + 16), _mm256_loadu_ps(x + 16));
        __m256 r3 = _mm256_mul_ps(_mm256_loadu_ps(diag + 24), _mm256_loadu_ps(x + 24));
        __m256 r4 = _mm256_mul_ps(_mm256_loadu_ps(diag + 32), _mm256_loadu_ps(x + 32));
        __m256 r5 = _mm256_mul_ps(_mm256_loadu_ps(diag + 40), _mm256_loadu_ps(x + 40));
        __m256 r6 = _mm256_mul_ps(_mm256_loadu_ps(diag + 48), _mm256_loadu_ps(x + 48));
        __m256 r7 = _mm256_mul_ps(_mm256_loadu_ps(diag + 56), _mm256_loadu_ps(x + 56));

        // Stage 1 (stride=32): butterfly between upper/lower 32-element halves
        __m256 a0 = _mm256_add_ps(r0, r4); __m256 a4 = _mm256_sub_ps(r0, r4);
        __m256 a1 = _mm256_add_ps(r1, r5); __m256 a5 = _mm256_sub_ps(r1, r5);
        __m256 a2 = _mm256_add_ps(r2, r6); __m256 a6 = _mm256_sub_ps(r2, r6);
        __m256 a3 = _mm256_add_ps(r3, r7); __m256 a7 = _mm256_sub_ps(r3, r7);

        // Stage 2 (stride=16): butterfly between 16-element groups
        __m256 b0 = _mm256_add_ps(a0, a2); __m256 b2 = _mm256_sub_ps(a0, a2);
        __m256 b1 = _mm256_add_ps(a1, a3); __m256 b3 = _mm256_sub_ps(a1, a3);
        __m256 b4 = _mm256_add_ps(a4, a6); __m256 b6 = _mm256_sub_ps(a4, a6);
        __m256 b5 = _mm256_add_ps(a5, a7); __m256 b7 = _mm256_sub_ps(a5, a7);

        // Stage 3 (stride=8): butterfly between adjacent 8-element registers
        __m256 c0 = _mm256_add_ps(b0, b1); __m256 c1 = _mm256_sub_ps(b0, b1);
        __m256 c2 = _mm256_add_ps(b2, b3); __m256 c3 = _mm256_sub_ps(b2, b3);
        __m256 c4 = _mm256_add_ps(b4, b5); __m256 c5 = _mm256_sub_ps(b4, b5);
        __m256 c6 = _mm256_add_ps(b6, b7); __m256 c7 = _mm256_sub_ps(b6, b7);

        const __m256 sc = _mm256_set1_ps(inv_sqrt_D_);
        c0=wht8_avx2(c0, sc); c1=wht8_avx2(c1, sc); c2=wht8_avx2(c2, sc); c3=wht8_avx2(c3, sc);
        c4=wht8_avx2(c4, sc); c5=wht8_avx2(c5, sc); c6=wht8_avx2(c6, sc); c7=wht8_avx2(c7, sc);

        _mm256_storeu_ps(y,      c0);
        _mm256_storeu_ps(y + 8,  c1);
        _mm256_storeu_ps(y + 16, c2);
        _mm256_storeu_ps(y + 24, c3);
        _mm256_storeu_ps(y + 32, c4);
        _mm256_storeu_ps(y + 40, c5);
        _mm256_storeu_ps(y + 48, c6);
        _mm256_storeu_ps(y + 56, c7);
    }

    // D=1024 SRHT via AVX2: fused diag + stages 1..7 on y, then in-register stages 8..10.
    void apply_avx2_d1024(const float* __restrict__ x, float* __restrict__ y) const {
        const float* __restrict__ diag = diag_.data();
        for (int i = 0; i < 512; i += 8) {
            __m256 a = _mm256_mul_ps(_mm256_loadu_ps(diag + i),       _mm256_loadu_ps(x + i));
            __m256 b = _mm256_mul_ps(_mm256_loadu_ps(diag + i + 512), _mm256_loadu_ps(x + i + 512));
            _mm256_storeu_ps(y + i,       _mm256_add_ps(a, b));
            _mm256_storeu_ps(y + i + 512, _mm256_sub_ps(a, b));
        }
        for (int len = 256; len >= 8; len >>= 1) {
            for (int blk = 0; blk < 1024; blk += len << 1) {
                for (int i = 0; i < len; i += 8) {
                    __m256 a = _mm256_loadu_ps(y + blk + i);
                    __m256 b = _mm256_loadu_ps(y + blk + i + len);
                    _mm256_storeu_ps(y + blk + i,       _mm256_add_ps(a, b));
                    _mm256_storeu_ps(y + blk + i + len, _mm256_sub_ps(a, b));
                }
            }
        }
        const __m256 sc = _mm256_set1_ps(inv_sqrt_D_);
        for (int i = 0; i < 1024; i += 8)
            _mm256_storeu_ps(y + i, wht8_avx2(_mm256_loadu_ps(y + i), sc));
    }
#endif // __AVX2__
};

} // namespace ArcFlare
