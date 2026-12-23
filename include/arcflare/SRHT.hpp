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
#include <array>
#include <bit>
#include <cstring>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__AVX__)
#include <immintrin.h>
#endif

namespace ArcFlare {

class SRHT {
public:
    // Construct from a pre-generated ±1 diagonal vector (e.g. loaded from a saved index).
    // diag.size() must be a power of 2 (>= 1) or a Paley12 dimension (D >= 384).
    // Paley12 Kronecker FWHT for D = 12 * 2^k with D >= 384 (384, 768, 1536, 3072, ...).
    // Keeps D=96/192 on power-of-2 padding so SQ4U stride stays in {16, 32, 64, 128} fast templates.
    static constexpr bool isPaley12Dim(int D) noexcept {
        if (D < 384 || (D % 12) != 0) return false;
        const int b = D / 12;
        return b >= 32 && (b & (b - 1)) == 0;
    }
    static constexpr bool isValidDim(int D) noexcept { return D >= 1 && ((D & (D - 1)) == 0 || isPaley12Dim(D)); }
    static constexpr int effectiveDim(int D) noexcept {
        if (D <= 0) return 0;
        if (isPaley12Dim(D)) return D;
        return static_cast<int>(std::bit_ceil(static_cast<unsigned>(D)));
    }

    explicit SRHT(std::vector<float> diag)
        : D_((int)diag.size()), is_paley12_(isPaley12Dim(D_)), diag_(std::move(diag)) {
        assert(isValidDim(D_));
        inv_sqrt_D_ = 1.f / std::sqrt((float)D_);
        diag_scaled_.resize(D_);
        for (int i = 0; i < D_; ++i) diag_scaled_[i] = diag_[i] * inv_sqrt_D_;
    }

    // Construct with a randomly generated ±1 diagonal seeded by `seed`.
    // Each entry is independently ±1 (Rademacher distribution).
    // The same seed must be used at both index-build time and query time.
    SRHT(int D, uint64_t seed) : D_(D), is_paley12_(isPaley12Dim(D)) {
        assert(isValidDim(D));
        diag_.resize(D);
        diag_scaled_.resize(D);
        inv_sqrt_D_ = 1.f / std::sqrt((float)D);
        std::mt19937_64 rng(seed);
        for (int i = 0; i < D; ++i) {
            diag_[i] = (rng() & 1) ? 1.f : -1.f;
            diag_scaled_[i] = diag_[i] * inv_sqrt_D_;
        }
    }

    // Apply the full SRHT: y = (1/√D) · H · D_rand · x.
    // Dispatches to D=32/64/128 SIMD path (AVX-512 or AVX2) when available, else generic.
    void apply(const float* __restrict__ x, float* __restrict__ y) const {
        if (is_paley12_) {
            apply_paley12(x, y, true);
            return;
        }
#if defined(__AVX512F__)
        if (D_ == 32) {
            apply_avx2_d32(x, y);
            return;
        }
        if (D_ == 64) {
            apply_avx2_d64(x, y);
            return;
        }
        if (D_ == 128) {
            apply_avx512_d128(x, y);
            return;
        }
        if (D_ == 256) {
            apply_avx512_d256(x, y);
            return;
        }
        if (D_ == 512) {
            apply_avx512_d512(x, y);
            return;
        }
        if (D_ == 1024) {
            apply_avx512_d1024(x, y);
            return;
        }
#elif defined(__AVX2__)
        if (D_ == 32) {
            apply_avx2_d32(x, y);
            return;
        }
        if (D_ == 64) {
            apply_avx2_d64(x, y);
            return;
        }
        if (D_ == 128) {
            apply_avx2_pow2<128>(x, y);
            return;
        }
        if (D_ == 256) {
            apply_avx2_pow2<256>(x, y);
            return;
        }
        if (D_ == 512) {
            apply_avx2_pow2<512>(x, y);
            return;
        }
        if (D_ == 1024) {
            apply_avx2_pow2<1024>(x, y);
            return;
        }
#endif
        // Generic power-of-2 SIMD path (D >= 2048, or non-AVX fallback): fuse diag_scaled_ into stage 1.
        if ((D_ & (D_ - 1)) == 0 && D_ >= 32) {
            const int half = D_ >> 1;
            const float* __restrict__ ds = diag_scaled_.data();
            int i = 0;
#if defined(__AVX512F__)
            for (; i + 16 <= half; i += 16) {
                const __m512 a = _mm512_mul_ps(_mm512_loadu_ps(ds + i), _mm512_loadu_ps(x + i));
                const __m512 b = _mm512_mul_ps(_mm512_loadu_ps(ds + i + half), _mm512_loadu_ps(x + i + half));
                _mm512_storeu_ps(y + i, _mm512_add_ps(a, b));
                _mm512_storeu_ps(y + i + half, _mm512_sub_ps(a, b));
            }
#elif defined(__AVX2__)
            for (; i + 8 <= half; i += 8) {
                const __m256 a = _mm256_mul_ps(_mm256_loadu_ps(ds + i), _mm256_loadu_ps(x + i));
                const __m256 b = _mm256_mul_ps(_mm256_loadu_ps(ds + i + half), _mm256_loadu_ps(x + i + half));
                _mm256_storeu_ps(y + i, _mm256_add_ps(a, b));
                _mm256_storeu_ps(y + i + half, _mm256_sub_ps(a, b));
            }
#endif
            for (; i < half; ++i) {
                const float a = ds[i] * x[i];
                const float b = ds[i + half] * x[i + half];
                y[i] = a + b;
                y[i + half] = a - b;
            }
            wht_stages_from(y, D_, half >> 1, 1.0f);
            return;
        }
        int i = 0;
#if defined(__AVX512F__)
        for (; i + 16 <= D_; i += 16)
            _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(diag_.data() + i), _mm512_loadu_ps(x + i)));
#elif defined(__AVX2__)
        for (; i + 8 <= D_; i += 8)
            _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(diag_.data() + i), _mm256_loadu_ps(x + i)));
#endif
        for (; i < D_; ++i) y[i] = diag_[i] * x[i];
        wht_scaled(y, D_, inv_sqrt_D_);
    }

    // Apply WHT + scale without the D_rand diagonal: y = (1/√D) · H · x.
    // Used when the diagonal has already been applied (e.g. query preprocessing variants).
    void apply_hadamard_only(const float* __restrict__ x, float* __restrict__ y) const {
        if (is_paley12_) {
            apply_paley12(x, y, false);
            return;
        }
        if (x != y) std::memcpy(y, x, static_cast<size_t>(D_) * sizeof(float));
        wht_scaled(y, D_, inv_sqrt_D_);
    }

    int dim() const { return D_; }
    const std::vector<float>& diag() const { return diag_; }

    void serialize(std::vector<float>& out) const { out = diag_; }
    void deserialize(const std::vector<float>& in) {
        assert((int)in.size() == D_);
        diag_ = in;
        inv_sqrt_D_ = 1.f / std::sqrt((float)D_);
        diag_scaled_.resize(D_);
        for (int i = 0; i < D_; ++i) diag_scaled_[i] = diag_[i] * inv_sqrt_D_;
    }

private:
    void apply_paley12(const float* __restrict__ x, float* __restrict__ y, bool with_diag) const {
        static constexpr std::array<std::array<float, 12>, 12> kH12 = []() constexpr {
            std::array<std::array<float, 12>, 12> h{};
            for (int i = 0; i < 12; ++i) {
                h[0][i] = 1.0f;
                h[i][0] = 1.0f;
            }
            const auto is_qr = [](int d) constexpr -> bool { return d == 1 || d == 3 || d == 4 || d == 5 || d == 9; };
            for (int r = 1; r < 12; ++r) {
                for (int c = 1; c < 12; ++c) {
                    if (r == c) {
                        h[r][c] = -1.0f;
                    } else {
                        const int diff = ((r - c) % 11 + 11) % 11;
                        h[r][c] = is_qr(diff) ? 1.0f : -1.0f;
                    }
                }
            }
            return h;
        }();
        const int B = D_ / 12;
        alignas(64) float stack_buf[4096];
        std::vector<float> heap_buf;
        float* buf = stack_buf;
        if (D_ > 4096) {
            heap_buf.resize(static_cast<size_t>(D_));
            buf = heap_buf.data();
        }
        const float* __restrict__ ds = diag_scaled_.data();
        int i = 0;
        if (with_diag) {
#if defined(__AVX512F__)
            for (; i + 16 <= D_; i += 16)
                _mm512_storeu_ps(buf + i, _mm512_mul_ps(_mm512_loadu_ps(ds + i), _mm512_loadu_ps(x + i)));
#elif defined(__AVX2__)
            for (; i + 8 <= D_; i += 8)
                _mm256_storeu_ps(buf + i, _mm256_mul_ps(_mm256_loadu_ps(ds + i), _mm256_loadu_ps(x + i)));
#endif
            for (; i < D_; ++i) buf[i] = ds[i] * x[i];
        } else {
#if defined(__AVX512F__)
            const __m512 vs = _mm512_set1_ps(inv_sqrt_D_);
            for (; i + 16 <= D_; i += 16) _mm512_storeu_ps(buf + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vs));
#elif defined(__AVX2__)
            const __m256 vs = _mm256_set1_ps(inv_sqrt_D_);
            for (; i + 8 <= D_; i += 8) _mm256_storeu_ps(buf + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
#endif
            for (; i < D_; ++i) buf[i] = x[i] * inv_sqrt_D_;
        }
        for (int blk = 0; blk < 12; ++blk) {
            float* p = buf + static_cast<size_t>(blk) * static_cast<size_t>(B);
#if defined(__AVX512F__)
            if (B == 32) {
                __m512 r0 = _mm512_loadu_ps(p);
                __m512 r1 = _mm512_loadu_ps(p + 16);
                wht32_avx512_noscale(r0, r1);
                _mm512_storeu_ps(p, r0);
                _mm512_storeu_ps(p + 16, r1);
                continue;
            }
            if (B == 64) {
                __m512 r[4];
                for (int t = 0; t < 4; ++t) r[t] = _mm512_loadu_ps(p + t * 16);
                wht64_avx512_noscale(r);
                for (int t = 0; t < 4; ++t) _mm512_storeu_ps(p + t * 16, r[t]);
                continue;
            }
            if (B == 256) {
                __m512 r[16];
                for (int t = 0; t < 16; ++t) r[t] = _mm512_loadu_ps(p + t * 16);
                wht256_avx512(r);
                for (int t = 0; t < 16; ++t) _mm512_storeu_ps(p + t * 16, r[t]);
                continue;
            }
            if (B == 512) {
                __m512 r[32];
                for (int t = 0; t < 32; ++t) r[t] = _mm512_loadu_ps(p + t * 16);
                wht512_avx512(r);
                for (int t = 0; t < 32; ++t) _mm512_storeu_ps(p + t * 16, r[t]);
                continue;
            }
#elif defined(__AVX2__)
            if (B == 32) {
                __m256 r0 = _mm256_loadu_ps(p);
                __m256 r1 = _mm256_loadu_ps(p + 8);
                __m256 r2 = _mm256_loadu_ps(p + 16);
                __m256 r3 = _mm256_loadu_ps(p + 24);
                wht32_avx2_noscale(r0, r1, r2, r3);
                _mm256_storeu_ps(p, r0);
                _mm256_storeu_ps(p + 8, r1);
                _mm256_storeu_ps(p + 16, r2);
                _mm256_storeu_ps(p + 24, r3);
                continue;
            }
            if (B == 64) {
                __m256 r[8];
                for (int t = 0; t < 8; ++t) r[t] = _mm256_loadu_ps(p + t * 8);
                wht64_avx2_noscale(r);
                for (int t = 0; t < 8; ++t) _mm256_storeu_ps(p + t * 8, r[t]);
                continue;
            }
#endif
            wht_stages_from(p, B, B >> 1, 1.0f);
        }
        int j = 0;
#if defined(__AVX512F__)
        for (; j + 16 <= B; j += 16) {
            __m512 col[12];
            for (int r = 0; r < 12; ++r) col[r] = _mm512_loadu_ps(buf + static_cast<size_t>(r) * B + j);
            for (int r = 0; r < 12; ++r) {
                __m512 acc = _mm512_mul_ps(_mm512_set1_ps(kH12[r][0]), col[0]);
                for (int c = 1; c < 12; ++c)
                    acc = (kH12[r][c] > 0.f) ? _mm512_add_ps(acc, col[c]) : _mm512_sub_ps(acc, col[c]);
                _mm512_storeu_ps(y + static_cast<size_t>(r) * B + j, acc);
            }
        }
#elif defined(__AVX2__)
        for (; j + 8 <= B; j += 8) {
            __m256 col[12];
            for (int r = 0; r < 12; ++r) col[r] = _mm256_loadu_ps(buf + static_cast<size_t>(r) * B + j);
            for (int r = 0; r < 12; ++r) {
                __m256 acc = _mm256_mul_ps(_mm256_set1_ps(kH12[r][0]), col[0]);
                for (int c = 1; c < 12; ++c)
                    acc = (kH12[r][c] > 0.f) ? _mm256_add_ps(acc, col[c]) : _mm256_sub_ps(acc, col[c]);
                _mm256_storeu_ps(y + static_cast<size_t>(r) * B + j, acc);
            }
        }
#endif
        for (; j < B; ++j) {
            float col[12];
            for (int r = 0; r < 12; ++r) col[r] = buf[static_cast<size_t>(r) * B + j];
            for (int r = 0; r < 12; ++r) {
                float acc = 0.0f;
                for (int c = 0; c < 12; ++c) acc += kH12[r][c] * col[c];
                y[static_cast<size_t>(r) * B + j] = acc;
            }
        }
    }

    int D_;
    bool is_paley12_ = false;
    float inv_sqrt_D_;
    std::vector<float> diag_;
    std::vector<float> diag_scaled_;

    // Walsh-Hadamard Transform, in-place, unnormalized.
    // Butterfly decomposition: for each stride len (from n/2 down to 1), computes
    // all non-overlapping (a,b) → (a+b, a-b) pairs. Total n·log₂(n) additions.
    // The 1/√D normalization is applied by the caller after the full transform.
    static void wht_scaled(float* x, int n, float scale) { wht_stages_from(x, n, n >> 1, scale); }

    static void wht_stages_from(float* x, int n, int start_len, float scale) {
#if defined(__AVX512F__)
        if (n >= 512) {
            for (int len = start_len; len >= 512; len >>= 1) {
                for (int i = 0; i < n; i += len << 1) {
                    for (int j = 0; j < len; j += 16) {
                        const __m512 a = _mm512_loadu_ps(x + i + j);
                        const __m512 b = _mm512_loadu_ps(x + i + j + len);
                        _mm512_storeu_ps(x + i + j, _mm512_add_ps(a, b));
                        _mm512_storeu_ps(x + i + j + len, _mm512_sub_ps(a, b));
                    }
                }
            }
            const __m512 sc = _mm512_set1_ps(scale);
            const bool do_scale = (scale != 1.0f);
            for (int base = 0; base < n; base += 512) {
                float* p = x + base;
                __m512 r[32];
                for (int k = 0; k < 32; ++k) r[k] = _mm512_loadu_ps(p + k * 16);
                wht512_avx512(r);
                if (do_scale) {
                    for (int k = 0; k < 32; ++k) _mm512_storeu_ps(p + k * 16, _mm512_mul_ps(r[k], sc));
                } else {
                    for (int k = 0; k < 32; ++k) _mm512_storeu_ps(p + k * 16, r[k]);
                }
            }
            return;
        }
        if (n >= 16) {
            for (int len = start_len; len >= 16; len >>= 1) {
                for (int i = 0; i < n; i += len << 1) {
                    for (int j = 0; j < len; j += 16) {
                        const __m512 a = _mm512_loadu_ps(x + i + j);
                        const __m512 b = _mm512_loadu_ps(x + i + j + len);
                        _mm512_storeu_ps(x + i + j, _mm512_add_ps(a, b));
                        _mm512_storeu_ps(x + i + j + len, _mm512_sub_ps(a, b));
                    }
                }
            }
            const __m512 sc = _mm512_set1_ps(scale);
            for (int i = 0; i < n; i += 16) _mm512_storeu_ps(x + i, wht16_avx512(_mm512_loadu_ps(x + i), sc));
            return;
        }
#elif defined(__AVX2__)
        if (n >= 64) {
            for (int len = start_len; len >= 64; len >>= 1) {
                for (int i = 0; i < n; i += len << 1) {
                    for (int j = 0; j < len; j += 8) {
                        const __m256 a = _mm256_loadu_ps(x + i + j);
                        const __m256 b = _mm256_loadu_ps(x + i + j + len);
                        _mm256_storeu_ps(x + i + j, _mm256_add_ps(a, b));
                        _mm256_storeu_ps(x + i + j + len, _mm256_sub_ps(a, b));
                    }
                }
            }
            const __m256 sc = _mm256_set1_ps(scale);
            const bool do_scale = (scale != 1.0f);
            for (int base = 0; base < n; base += 64) {
                float* p = x + base;
                __m256 r[8];
                for (int k = 0; k < 8; ++k) r[k] = _mm256_loadu_ps(p + k * 8);
                wht64_avx2_noscale(r);
                if (do_scale) {
                    for (int k = 0; k < 8; ++k) _mm256_storeu_ps(p + k * 8, _mm256_mul_ps(r[k], sc));
                } else {
                    for (int k = 0; k < 8; ++k) _mm256_storeu_ps(p + k * 8, r[k]);
                }
            }
            return;
        }
        if (n >= 8) {
            for (int len = start_len; len >= 8; len >>= 1) {
                for (int i = 0; i < n; i += len << 1) {
                    for (int j = 0; j < len; j += 8) {
                        const __m256 a = _mm256_loadu_ps(x + i + j);
                        const __m256 b = _mm256_loadu_ps(x + i + j + len);
                        _mm256_storeu_ps(x + i + j, _mm256_add_ps(a, b));
                        _mm256_storeu_ps(x + i + j + len, _mm256_sub_ps(a, b));
                    }
                }
            }
            const __m256 sc = _mm256_set1_ps(scale);
            for (int i = 0; i < n; i += 8) _mm256_storeu_ps(x + i, wht8_avx2(_mm256_loadu_ps(x + i), sc));
            return;
        }
#endif
        for (int len = start_len; len >= 1; len >>= 1) {
            for (int i = 0; i < n; i += len << 1) {
                for (int j = 0; j < len; ++j) {
                    float a = x[i + j];
                    float b = x[i + j + len];
                    x[i + j] = a + b;
                    x[i + j + len] = a - b;
                }
            }
        }
        if (scale != 1.0f) {
            for (int i = 0; i < n; ++i) x[i] *= scale;
        }
    }

#if defined(__AVX512F__)
    // In-ZMM 16-element (4-stage, stride 8->1) butterfly + 1/sqrt(D) scale.
    static inline __attribute__((always_inline)) __m512 wht16_avx512_noscale(__m512 v) {
        __m512 p = _mm512_shuffle_f32x4(v, v, 0x4E);
        v = _mm512_mask_blend_ps(0xFF00, _mm512_add_ps(v, p), _mm512_sub_ps(p, v));
        p = _mm512_shuffle_f32x4(v, v, 0xB1);
        v = _mm512_mask_blend_ps(0xF0F0, _mm512_add_ps(v, p), _mm512_sub_ps(p, v));
        __m512 ga = _mm512_permute_ps(v, 0x44);
        __m512 gb = _mm512_permute_ps(v, 0xEE);
        v = _mm512_mask_blend_ps(0xCCCC, _mm512_add_ps(ga, gb), _mm512_sub_ps(ga, gb));
        ga = _mm512_permute_ps(v, 0xA0);
        gb = _mm512_permute_ps(v, 0xF5);
        return _mm512_mask_blend_ps(0xAAAA, _mm512_add_ps(ga, gb), _mm512_sub_ps(ga, gb));
    }

    static inline __attribute__((always_inline)) __m512 wht16_avx512(__m512 v, __m512 scale_v) {
        return _mm512_mul_ps(wht16_avx512_noscale(v), scale_v);
    }

    // In-ZMM 32-element (5-stage) WHT butterfly, unnormalized.
    static inline __attribute__((always_inline)) void wht32_avx512_noscale(__m512& r0, __m512& r1) {
        const __m512 a0 = _mm512_add_ps(r0, r1);
        const __m512 a1 = _mm512_sub_ps(r0, r1);
        r0 = wht16_avx512_noscale(a0);
        r1 = wht16_avx512_noscale(a1);
    }

    // In-ZMM 64-element (6-stage) WHT butterfly, unnormalized.
    static inline __attribute__((always_inline)) void wht64_avx512_noscale(__m512 r[4]) {
        const __m512 a0 = _mm512_add_ps(r[0], r[2]);
        const __m512 a1 = _mm512_add_ps(r[1], r[3]);
        const __m512 a2 = _mm512_sub_ps(r[0], r[2]);
        const __m512 a3 = _mm512_sub_ps(r[1], r[3]);
        r[0] = wht16_avx512_noscale(_mm512_add_ps(a0, a1));
        r[1] = wht16_avx512_noscale(_mm512_sub_ps(a0, a1));
        r[2] = wht16_avx512_noscale(_mm512_add_ps(a2, a3));
        r[3] = wht16_avx512_noscale(_mm512_sub_ps(a2, a3));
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
        const float* __restrict__ diag = diag_scaled_.data();
        __m512 r[8];
        for (int i = 0; i < 4; ++i) {
            const __m512 a = _mm512_mul_ps(_mm512_loadu_ps(diag + i * 16), _mm512_loadu_ps(x + i * 16));
            const __m512 b = _mm512_mul_ps(_mm512_loadu_ps(diag + i * 16 + 64), _mm512_loadu_ps(x + i * 16 + 64));
            r[i] = _mm512_add_ps(a, b);
            r[i + 4] = _mm512_sub_ps(a, b);
        }
        for (int half = 0; half < 8; half += 4) {
            for (int i = 0; i < 2; ++i) {
                const __m512 a = r[half + i], b = r[half + i + 2];
                r[half + i] = _mm512_add_ps(a, b);
                r[half + i + 2] = _mm512_sub_ps(a, b);
            }
        }
        for (int blk = 0; blk < 8; blk += 2) {
            const __m512 a = r[blk], b = r[blk + 1];
            _mm512_storeu_ps(y + blk * 16, wht16_avx512_noscale(_mm512_add_ps(a, b)));
            _mm512_storeu_ps(y + blk * 16 + 16, wht16_avx512_noscale(_mm512_sub_ps(a, b)));
        }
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
        const float* __restrict__ diag = diag_scaled_.data();
        __m512 r[16];
        for (int i = 0; i < 16; ++i) {
            r[i] = _mm512_mul_ps(_mm512_loadu_ps(diag + i * 16), _mm512_loadu_ps(x + i * 16));
        }
        wht256_avx512(r);
        for (int i = 0; i < 16; ++i) {
            _mm512_storeu_ps(y + i * 16, r[i]);
        }
    }

    // In-register 256-element WHT (8 stages, 16 ZMMs -> zero register spill).
    static inline __attribute__((always_inline)) void wht256_avx512(__m512 r[16]) {
        for (int i = 0; i < 8; ++i) {
            const __m512 a = r[i], b = r[i + 8];
            r[i] = _mm512_add_ps(a, b);
            r[i + 8] = _mm512_sub_ps(a, b);
        }
        for (int base = 0; base < 16; base += 8) {
            for (int i = 0; i < 4; ++i) {
                const __m512 a = r[base + i], b = r[base + i + 4];
                r[base + i] = _mm512_add_ps(a, b);
                r[base + i + 4] = _mm512_sub_ps(a, b);
            }
        }
        for (int base = 0; base < 16; base += 4) {
            for (int i = 0; i < 2; ++i) {
                const __m512 a = r[base + i], b = r[base + i + 2];
                r[base + i] = _mm512_add_ps(a, b);
                r[base + i + 2] = _mm512_sub_ps(a, b);
            }
        }
        for (int i = 0; i < 16; i += 2) {
            const __m512 a = r[i], b = r[i + 1];
            r[i] = _mm512_add_ps(a, b);
            r[i + 1] = _mm512_sub_ps(a, b);
        }
        for (int i = 0; i < 16; ++i) r[i] = wht16_avx512_noscale(r[i]);
    }

    // In-register 512-element WHT (9 stages) for D=512.
    static void wht512_avx512(__m512 r[32]) {
        for (int i = 0; i < 16; ++i) {
            __m512 s = _mm512_add_ps(r[i], r[i + 16]);
            __m512 d = _mm512_sub_ps(r[i], r[i + 16]);
            r[i] = s;
            r[i + 16] = d;
        }
        wht256_avx512(r);
        wht256_avx512(r + 16);
    }

    // D=512 SRHT via AVX-512F. 512 floats fill all 32 ZMM registers (zmm0..zmm31).
    void apply_avx512_d512(const float* __restrict__ x, float* __restrict__ y) const {
        const float* __restrict__ diag = diag_scaled_.data();
        __m512 r[32];
        for (int i = 0; i < 32; ++i) r[i] = _mm512_mul_ps(_mm512_loadu_ps(diag + i * 16), _mm512_loadu_ps(x + i * 16));
        wht512_avx512(r);
        for (int i = 0; i < 32; ++i) _mm512_storeu_ps(y + i * 16, r[i]);
    }

    // D=1024 SRHT via AVX-512F: stride=512 fused diag pass, then two register-resident 512-blocks.
    void apply_avx512_d1024(const float* __restrict__ x, float* __restrict__ y) const {
        const float* __restrict__ diag = diag_scaled_.data();
        for (int i = 0; i < 512; i += 16) {
            __m512 a = _mm512_mul_ps(_mm512_loadu_ps(diag + i), _mm512_loadu_ps(x + i));
            __m512 b = _mm512_mul_ps(_mm512_loadu_ps(diag + i + 512), _mm512_loadu_ps(x + i + 512));
            _mm512_storeu_ps(y + i, _mm512_add_ps(a, b));
            _mm512_storeu_ps(y + i + 512, _mm512_sub_ps(a, b));
        }
        for (int half = 0; half < 1024; half += 512) {
            float* p = y + half;
            __m512 r[32];
            for (int i = 0; i < 32; ++i) r[i] = _mm512_loadu_ps(p + i * 16);
            wht512_avx512(r);
            for (int i = 0; i < 32; ++i) _mm512_storeu_ps(p + i * 16, r[i]);
        }
    }
#endif // __AVX512F__

#if defined(__AVX2__)
    // In-YMM 8-element (3-stage, stride 4->1) butterfly.
    static inline __attribute__((always_inline)) __m256 wht8_avx2_noscale(__m256 v) {
        const __m256 p = _mm256_permute2f128_ps(v, v, 1);
        v = _mm256_blend_ps(_mm256_add_ps(v, p), _mm256_sub_ps(p, v), 0xF0);
        const __m256 sign2 = _mm256_setr_ps(0.f, 0.f, -0.f, -0.f, 0.f, 0.f, -0.f, -0.f);
        v = _mm256_add_ps(_mm256_xor_ps(v, sign2), _mm256_permute_ps(v, 0x4E));
        const __m256 sign1 = _mm256_setr_ps(0.f, -0.f, 0.f, -0.f, 0.f, -0.f, 0.f, -0.f);
        return _mm256_add_ps(_mm256_xor_ps(v, sign1), _mm256_permute_ps(v, 0xB1));
    }
    static inline __attribute__((always_inline)) __m256 wht8_avx2(__m256 v, __m256 scale_v) {
        return _mm256_mul_ps(wht8_avx2_noscale(v), scale_v);
    }
    static inline __attribute__((always_inline)) void wht32_avx2_noscale(__m256& r0, __m256& r1, __m256& r2,
                                                                         __m256& r3) {
        const __m256 a0 = _mm256_add_ps(r0, r2);
        const __m256 a1 = _mm256_add_ps(r1, r3);
        const __m256 a2 = _mm256_sub_ps(r0, r2);
        const __m256 a3 = _mm256_sub_ps(r1, r3);
        r0 = wht8_avx2_noscale(_mm256_add_ps(a0, a1));
        r1 = wht8_avx2_noscale(_mm256_sub_ps(a0, a1));
        r2 = wht8_avx2_noscale(_mm256_add_ps(a2, a3));
        r3 = wht8_avx2_noscale(_mm256_sub_ps(a2, a3));
    }
    static inline __attribute__((always_inline)) void wht64_avx2_noscale(__m256 r[8]) {
        for (int k = 0; k < 4; ++k) {
            const __m256 a = r[k], b = r[k + 4];
            r[k] = _mm256_add_ps(a, b);
            r[k + 4] = _mm256_sub_ps(a, b);
        }
        for (int b2 = 0; b2 < 8; b2 += 4) {
            for (int k = 0; k < 2; ++k) {
                const __m256 a = r[b2 + k], b = r[b2 + k + 2];
                r[b2 + k] = _mm256_add_ps(a, b);
                r[b2 + k + 2] = _mm256_sub_ps(a, b);
            }
        }
        for (int k = 0; k < 8; k += 2) {
            const __m256 a = r[k], b = r[k + 1];
            r[k] = _mm256_add_ps(a, b);
            r[k + 1] = _mm256_sub_ps(a, b);
        }
        for (int k = 0; k < 8; ++k) r[k] = wht8_avx2_noscale(r[k]);
    }

    template <int N_POW2> void apply_avx2_pow2(const float* __restrict__ x, float* __restrict__ y) const {
        const float* __restrict__ diag = diag_scaled_.data();
        constexpr int half = N_POW2 / 2;
        for (int i = 0; i < half; i += 8) {
            __m256 a = _mm256_mul_ps(_mm256_loadu_ps(diag + i), _mm256_loadu_ps(x + i));
            __m256 b = _mm256_mul_ps(_mm256_loadu_ps(diag + i + half), _mm256_loadu_ps(x + i + half));
            _mm256_storeu_ps(y + i, _mm256_add_ps(a, b));
            _mm256_storeu_ps(y + i + half, _mm256_sub_ps(a, b));
        }
        for (int stride = half / 2; stride >= 64; stride >>= 1) {
            const int step = stride * 2;
            for (int blk = 0; blk < N_POW2; blk += step) {
                for (int i = 0; i < stride; i += 8) {
                    __m256 a = _mm256_loadu_ps(y + blk + i);
                    __m256 b = _mm256_loadu_ps(y + blk + i + stride);
                    _mm256_storeu_ps(y + blk + i, _mm256_add_ps(a, b));
                    _mm256_storeu_ps(y + blk + i + stride, _mm256_sub_ps(a, b));
                }
            }
        }
        for (int base = 0; base < N_POW2; base += 64) {
            __m256 r[8];
            for (int k = 0; k < 8; ++k) r[k] = _mm256_loadu_ps(y + base + k * 8);
            wht64_avx2_noscale(r);
            for (int k = 0; k < 8; ++k) _mm256_storeu_ps(y + base + k * 8, r[k]);
        }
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
        const float* __restrict__ diag = diag_scaled_.data();

        // Load and apply D_rand diagonal: r[i] = diag[i*8..(i+1)*8-1] * x[i*8..(i+1)*8-1]
        __m256 r0 = _mm256_mul_ps(_mm256_loadu_ps(diag), _mm256_loadu_ps(x));
        __m256 r1 = _mm256_mul_ps(_mm256_loadu_ps(diag + 8), _mm256_loadu_ps(x + 8));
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

        b0 = wht8_avx2_noscale(b0);
        b1 = wht8_avx2_noscale(b1);
        b2 = wht8_avx2_noscale(b2);
        b3 = wht8_avx2_noscale(b3);

        _mm256_storeu_ps(y, b0);
        _mm256_storeu_ps(y + 8, b1);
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
        const float* __restrict__ diag = diag_scaled_.data();
        __m256 r[8];
        for (int i = 0; i < 8; ++i) {
            r[i] = _mm256_mul_ps(_mm256_loadu_ps(diag + i * 8), _mm256_loadu_ps(x + i * 8));
        }
        wht64_avx2_noscale(r);
        for (int i = 0; i < 8; ++i) {
            _mm256_storeu_ps(y + i * 8, r[i]);
        }
    }

#endif // __AVX2__
};

} // namespace ArcFlare
