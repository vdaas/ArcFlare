// include/arcflare/RaBitQ.hpp
// BlockOrthogonalTransform (64-dim WHT blocks, d_pad = 64*k) and transposed FastScan
// co-located RaBitQFS (4b/2b/1b + FP16/FP32 block headers).
#pragma once

#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/PCAProjector.hpp"
#include "arcflare/SearchContext.hpp"
#include "arcflare/SIMDUtils.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace ArcFlare::rabitq {

inline const char* kernel_isa() noexcept {
#if defined(__AVX512F__)
    return "avx512";
#elif defined(__AVX2__)
    return "avx2";
#else
    return "scalar";
#endif
}

inline void wht64_block_scalar(float* x) noexcept {
    for (int len = 1; len < 64; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 64; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
}

#if defined(__AVX2__)
inline void wht64_block_avx2(float* x) noexcept {
    __m256 v0 = _mm256_loadu_ps(x);
    __m256 v1 = _mm256_loadu_ps(x + 8);
    __m256 v2 = _mm256_loadu_ps(x + 16);
    __m256 v3 = _mm256_loadu_ps(x + 24);
    __m256 v4 = _mm256_loadu_ps(x + 32);
    __m256 v5 = _mm256_loadu_ps(x + 40);
    __m256 v6 = _mm256_loadu_ps(x + 48);
    __m256 v7 = _mm256_loadu_ps(x + 56);
    auto bfly = [](__m256& a, __m256& b) __attribute__((always_inline)) {
        const __m256 s = _mm256_add_ps(a, b);
        const __m256 d = _mm256_sub_ps(a, b);
        a = s;
        b = d;
    };
    // Stage len=32
    bfly(v0, v4);
    bfly(v1, v5);
    bfly(v2, v6);
    bfly(v3, v7);
    // Stage len=16
    bfly(v0, v2);
    bfly(v1, v3);
    bfly(v4, v6);
    bfly(v5, v7);
    // Stage len=8
    bfly(v0, v1);
    bfly(v2, v3);
    bfly(v4, v5);
    bfly(v6, v7);
    // Stage len=4 (swap 128-bit halves)
    auto stage4 = [](__m256 v) __attribute__((always_inline)) -> __m256 {
        const __m256 sw = _mm256_permute2f128_ps(v, v, 0x01);
        return _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xF0);
    };
    v0 = stage4(v0);
    v1 = stage4(v1);
    v2 = stage4(v2);
    v3 = stage4(v3);
    v4 = stage4(v4);
    v5 = stage4(v5);
    v6 = stage4(v6);
    v7 = stage4(v7);
    // Stage len=2
    auto stage2 = [](__m256 v) __attribute__((always_inline)) -> __m256 {
        const __m256 sw = _mm256_permute_ps(v, 0x4E);
        return _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xCC);
    };
    v0 = stage2(v0);
    v1 = stage2(v1);
    v2 = stage2(v2);
    v3 = stage2(v3);
    v4 = stage2(v4);
    v5 = stage2(v5);
    v6 = stage2(v6);
    v7 = stage2(v7);
    // Stage len=1
    auto stage1 = [](__m256 v) __attribute__((always_inline)) -> __m256 {
        const __m256 sw = _mm256_permute_ps(v, 0xB1);
        return _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xAA);
    };
    v0 = stage1(v0);
    v1 = stage1(v1);
    v2 = stage1(v2);
    v3 = stage1(v3);
    v4 = stage1(v4);
    v5 = stage1(v5);
    v6 = stage1(v6);
    v7 = stage1(v7);
    _mm256_storeu_ps(x, v0);
    _mm256_storeu_ps(x + 8, v1);
    _mm256_storeu_ps(x + 16, v2);
    _mm256_storeu_ps(x + 24, v3);
    _mm256_storeu_ps(x + 32, v4);
    _mm256_storeu_ps(x + 40, v5);
    _mm256_storeu_ps(x + 48, v6);
    _mm256_storeu_ps(x + 56, v7);
}
#endif

#if defined(__AVX512F__)
inline void wht64_block_avx512(float* x) noexcept {
    __m512 v0 = _mm512_loadu_ps(x);
    __m512 v1 = _mm512_loadu_ps(x + 16);
    __m512 v2 = _mm512_loadu_ps(x + 32);
    __m512 v3 = _mm512_loadu_ps(x + 48);
    // Stage len=32 (between (v0,v2) and (v1,v3))
    {
        const __m512 t0 = _mm512_add_ps(v0, v2), t2 = _mm512_sub_ps(v0, v2);
        const __m512 t1 = _mm512_add_ps(v1, v3), t3 = _mm512_sub_ps(v1, v3);
        v0 = t0;
        v1 = t1;
        v2 = t2;
        v3 = t3;
    }
    // Stage len=16 (between (v0,v1) and (v2,v3))
    {
        const __m512 t0 = _mm512_add_ps(v0, v1), t1 = _mm512_sub_ps(v0, v1);
        const __m512 t2 = _mm512_add_ps(v2, v3), t3 = _mm512_sub_ps(v2, v3);
        v0 = t0;
        v1 = t1;
        v2 = t2;
        v3 = t3;
    }
    // Stage len=8 (swap 256-bit halves via vshuff32x4)
    auto stage8 = [](__m512 v) __attribute__((always_inline)) -> __m512 {
        const __m512 sw = _mm512_shuffle_f32x4(v, v, 0x4E);
        return _mm512_mask_blend_ps(0xFF00u, _mm512_add_ps(v, sw), _mm512_sub_ps(sw, v));
    };
    v0 = stage8(v0);
    v1 = stage8(v1);
    v2 = stage8(v2);
    v3 = stage8(v3);
    // Stage len=4 (swap 128-bit halves within each 256-bit lane via vshuff32x4)
    auto stage4 = [](__m512 v) __attribute__((always_inline)) -> __m512 {
        const __m512 sw = _mm512_shuffle_f32x4(v, v, 0xB1);
        return _mm512_mask_blend_ps(0xF0F0u, _mm512_add_ps(v, sw), _mm512_sub_ps(sw, v));
    };
    v0 = stage4(v0);
    v1 = stage4(v1);
    v2 = stage4(v2);
    v3 = stage4(v3);
    // Stage len=2
    auto stage2 = [](__m512 v) __attribute__((always_inline)) -> __m512 {
        const __m512 sw = _mm512_permute_ps(v, 0x4E);
        return _mm512_mask_blend_ps(0xCCCCu, _mm512_add_ps(v, sw), _mm512_sub_ps(sw, v));
    };
    v0 = stage2(v0);
    v1 = stage2(v1);
    v2 = stage2(v2);
    v3 = stage2(v3);
    // Stage len=1
    auto stage1 = [](__m512 v) __attribute__((always_inline)) -> __m512 {
        const __m512 sw = _mm512_permute_ps(v, 0xB1);
        return _mm512_mask_blend_ps(0xAAAAu, _mm512_add_ps(v, sw), _mm512_sub_ps(sw, v));
    };
    v0 = stage1(v0);
    v1 = stage1(v1);
    v2 = stage1(v2);
    v3 = stage1(v3);
    _mm512_storeu_ps(x, v0);
    _mm512_storeu_ps(x + 16, v1);
    _mm512_storeu_ps(x + 32, v2);
    _mm512_storeu_ps(x + 48, v3);
}
#endif

inline void wht64_block(float* x) noexcept {
#if defined(__AVX512F__)
    wht64_block_avx512(x);
#elif defined(__AVX2__)
    wht64_block_avx2(x);
#else
    wht64_block_scalar(x);
#endif
}

// Deterministic orthogonal transform for d_pad = 64 * k (zero power-of-2 waste):
// two rounds of Rademacher sign-flips + WHT64 with deterministic cross-block transpose permutation.
struct BlockOrthogonalTransform {
    int dim_in = 0;
    int d_pad = 0;
    int n_blocks = 0;
    std::vector<float, AlignedAlloc<float, 64>> s1_scaled; // [d_pad], +- 1/8
    std::vector<float, AlignedAlloc<float, 64>> s2_scaled; // [d_pad], +- 1/8
    std::vector<float, AlignedAlloc<float, 64>> s3_scaled; // [d_pad], +- 1/8 (used when n_blocks > 64)

    void init(int dim, uint64_t seed = 0x5241424954513031ULL) {
        dim_in = dim;
        d_pad = (dim + 63) & ~63;
        if (d_pad == 0) d_pad = 64;
        n_blocks = d_pad / 64;
        s1_scaled.resize(static_cast<size_t>(d_pad));
        s2_scaled.resize(static_cast<size_t>(d_pad));
        std::mt19937_64 rng(seed);
        constexpr float inv8 = 0.125f;
        for (int i = 0; i < d_pad; ++i) {
            s1_scaled[static_cast<size_t>(i)] = (rng() & 1u) ? inv8 : -inv8;
            s2_scaled[static_cast<size_t>(i)] = (rng() & 1u) ? inv8 : -inv8;
        }
        if (n_blocks > 64) {
            s3_scaled.resize(static_cast<size_t>(d_pad));
            for (int i = 0; i < d_pad; ++i) {
                s3_scaled[static_cast<size_t>(i)] = (rng() & 1u) ? inv8 : -inv8;
            }
        } else {
            s3_scaled.clear();
        }
    }

    // Transform in[0..min(in_len, d_pad)-1] (zero-padded to d_pad) into out[0..d_pad-1].
    // out may NOT alias scratch buffers internally; in == out is safe.
    void apply(const float* in, int in_len, float* out) const {
        if (d_pad <= 0) return;
        const int copy_n = std::min(in_len, d_pad);
        static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_buf;
        if (static_cast<int>(tl_buf.size()) < d_pad) tl_buf.resize(static_cast<size_t>(d_pad));
        float* buf = tl_buf.data();

        const float* s1 = s1_scaled.data();
        const float* s2 = s2_scaled.data();
        int i = 0;
#if defined(__AVX512F__)
        for (; i + 16 <= copy_n; i += 16) {
            _mm512_storeu_ps(buf + i, _mm512_mul_ps(_mm512_loadu_ps(in + i), _mm512_loadu_ps(s1 + i)));
        }
#elif defined(__AVX2__)
        for (; i + 8 <= copy_n; i += 8) {
            _mm256_storeu_ps(buf + i, _mm256_mul_ps(_mm256_loadu_ps(in + i), _mm256_loadu_ps(s1 + i)));
        }
#endif
        for (; i < copy_n; ++i) buf[i] = in[i] * s1[i];
        for (; i < d_pad; ++i) buf[i] = 0.0f;

        for (int b = 0; b < n_blocks; ++b) {
            wht64_block(buf + b * 64);
        }
        if (n_blocks == 1) {
            std::memcpy(out, buf, static_cast<size_t>(d_pad) * sizeof(float));
            return;
        }
        // Transpose bijection [n_blocks x 64] -> [64 x n_blocks] combined with s2 sign scaling.
        for (int b = 0; b < n_blocks; ++b) {
            const float* src = buf + b * 64;
            for (int r = 0; r < 64; ++r) {
                const int dst_idx = r * n_blocks + b;
                out[dst_idx] = src[r] * s2[dst_idx];
            }
        }
        for (int b = 0; b < n_blocks; ++b) {
            wht64_block(out + b * 64);
        }
        if (n_blocks > 64) {
            // Additional coprime-stride scatter for ultra-high D (>4096) so every block mixes globally.
            const float* s3 = s3_scaled.data();
            const int step = 131; // odd, coprime if not dividing d_pad; adjust below if needed
            int use_step = step;
            while (std::gcd(use_step, d_pad) != 1) use_step += 2;
            for (int idx = 0; idx < d_pad; ++idx) {
                const int dst_idx = static_cast<int>((static_cast<int64_t>(idx) * use_step) % d_pad);
                buf[dst_idx] = out[idx] * s3[dst_idx];
            }
            for (int b = 0; b < n_blocks; ++b) {
                wht64_block(buf + b * 64);
            }
            std::memcpy(out, buf, static_cast<size_t>(d_pad) * sizeof(float));
        }
    }
};

inline constexpr float kFsFp16OverflowThresh = 32768.0f;

inline constexpr std::array<uint8_t, 32> kFsLanePerm = {
    0, 4, 8,  12, 16, 20, 24, 28, // a0 (lanes  0..7)
    1, 5, 9,  13, 17, 21, 25, 29, // a1 (lanes  8..15)
    2, 6, 10, 14, 18, 22, 26, 30, // a2 (lanes 16..23)
    3, 7, 11, 15, 19, 23, 27, 31  // a3 (lanes 24..31)
};
inline constexpr std::array<uint8_t, 32> kFsSlotToLane = {0, 8,  16, 24, 1, 9,  17, 25, 2, 10, 18, 26, 3, 11, 19, 27,
                                                          4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31};

struct alignas(64) FastScanBlock32HeaderFP16 {
    uint32_t nbr_ids[32]; // 128 B (lane-ordered via kFsLanePerm; invalid = UINT32_MAX)
    uint16_t f_add[32];   //  64 B (IEEE 754 fp16; invalid = +inf 0x7C00)
    uint16_t f_res[32];   //  64 B (IEEE 754 fp16; invalid = 0.0f)
};
static_assert(sizeof(FastScanBlock32HeaderFP16) == 256);

struct alignas(64) FastScanBlock32HeaderFP32 {
    uint32_t nbr_ids[32]; // 128 B (lane-ordered via kFsLanePerm; invalid = UINT32_MAX)
    float f_add[32];      // 128 B (invalid = +inf)
    float f_res[32];      // 128 B (invalid = 0.0f)
};
static_assert(sizeof(FastScanBlock32HeaderFP32) == 384);

struct FsConfig {
    int dim_in = 0;
    int d_fs = 0;
    int bits = 2;
    int n_groups = 0;
    bool use_pca = false;
    size_t node_code_bytes = 0; // packed nibble bytes per node: (n_groups + 1) / 2
    size_t block_code_bytes = 0;
    size_t header_bytes_fp16 = sizeof(FastScanBlock32HeaderFP16);
    size_t header_bytes_fp32 = sizeof(FastScanBlock32HeaderFP32);

    size_t blockBytes(bool fp32_hdr) const noexcept {
        return (fp32_hdr ? header_bytes_fp32 : header_bytes_fp16) + block_code_bytes;
    }
    size_t bytesPerNbr(bool fp32_hdr = false) const noexcept { return blockBytes(fp32_hdr) / 32u; }
};

inline int fs_n_groups(int d_fs, int bits) noexcept {
    const int grp_dims = (bits == 4) ? 1 : ((bits == 2) ? 2 : 4);
    return (d_fs + grp_dims - 1) / grp_dims;
}

inline FsConfig select_fs_config(int D, size_t n_blocks_est = 0, size_t ram_cap_bytes = 0, int bits_override = 0,
                                 int d_fs_override = 0) noexcept {
    FsConfig cfg;
    cfg.dim_in = D;
    if (D <= 128) {
        cfg.d_fs = (D <= 64) ? 64 : 128;
        cfg.bits = 4;
        cfg.use_pca = false;
    } else if (D <= 256) {
        cfg.d_fs = (D + 63) & ~63;
        cfg.bits = 2;
        cfg.use_pca = false;
    } else {
        cfg.d_fs = 256;
        cfg.bits = 2;
        cfg.use_pca = true;
    }
    if (d_fs_override > 0) {
        cfg.d_fs = (d_fs_override + 63) & ~63;
        if (cfg.d_fs < 64) cfg.d_fs = 64;
        cfg.use_pca = (D > cfg.d_fs);
    }
    if (bits_override == 1 || bits_override == 2 || bits_override == 4) {
        cfg.bits = bits_override;
    }
    cfg.n_groups = fs_n_groups(cfg.d_fs, cfg.bits);
    cfg.node_code_bytes = static_cast<size_t>((cfg.n_groups + 1) / 2);
    cfg.block_code_bytes = (static_cast<size_t>(cfg.n_groups) * 16u + 63u) & ~size_t(63u);

    // RAM-cap tight fallback: drop 2-bit -> 1-bit (72 B/nbr -> 40 B/nbr for d_fs=256).
    if (bits_override == 0 && ram_cap_bytes > 0 && cfg.bits == 2 && n_blocks_est > 0) {
        const size_t est_bytes = n_blocks_est * cfg.blockBytes(false);
        if (est_bytes > ram_cap_bytes) {
            cfg.bits = 1;
            cfg.n_groups = fs_n_groups(cfg.d_fs, cfg.bits);
            cfg.node_code_bytes = static_cast<size_t>((cfg.n_groups + 1) / 2);
            cfg.block_code_bytes = (static_cast<size_t>(cfg.n_groups) * 16u + 63u) & ~size_t(63u);
        }
    }
    return cfg;
}

// Fused PCA-d_fs + BlockOrthogonalTransform(d_fs) projection with tiled INT8-VNNI layout.
// Tile shape: [n_rt = d_fs/16][n_ct = c_pad/4][16 rows][4 cols] (64B/tile, 1 cache line).
struct FusedProjFS {
    int dim_in = 0;
    int d_fs = 0;
    int c_pad = 0;
    bool initialized = false;
    bool used_pca = false;
    std::vector<float, AlignedAlloc<float, 64>> mean;
    std::vector<float, AlignedAlloc<float, 64>> proj_f32;       // [d_fs * dim_in]
    std::vector<int8_t, AlignedAlloc<int8_t, 64>> proj_i8_tile; // [d_fs/16][c_pad/4][16][4]
    std::vector<float, AlignedAlloc<float, 64>> row_scale;      // [d_fs]
    std::vector<int32_t, AlignedAlloc<int32_t, 64>> sum_w_128;  // [d_fs] = 128 * sum_c w[r,c]

    void init_pca_orth(const float* train_data, size_t n_train, int D, int dfs, uint64_t seed = 0x5241424954514653ULL) {
        dim_in = D;
        d_fs = dfs;
        c_pad = (D + 3) & ~3;
        mean.assign(static_cast<size_t>(D), 0.0f);
        proj_f32.assign(static_cast<size_t>(d_fs) * static_cast<size_t>(D), 0.0f);

        BlockOrthogonalTransform orth;
        orth.init(d_fs, seed);

        std::vector<float> basis(static_cast<size_t>(d_fs) * static_cast<size_t>(D), 0.0f);
        if (train_data && n_train > static_cast<size_t>(D) && D > 0) {
            PCAProjector pca(D, d_fs, seed);
            pca.fit(train_data, n_train);
            const auto& comps = pca.components();
            std::copy_n(comps.data(), basis.size(), basis.data());
            // Recompute mean in double for exact centering.
            std::vector<double> md(static_cast<size_t>(D), 0.0);
            for (size_t i = 0; i < n_train; ++i) {
                const float* row = train_data + i * static_cast<size_t>(D);
                for (int d = 0; d < D; ++d) md[static_cast<size_t>(d)] += static_cast<double>(row[d]);
            }
            const double inv_n = 1.0 / static_cast<double>(n_train);
            for (int d = 0; d < D; ++d)
                mean[static_cast<size_t>(d)] = static_cast<float>(md[static_cast<size_t>(d)] * inv_n);
            used_pca = true;
        } else {
            // Small-N fallback (avoids PCAProjector::fit assert(N > D)): deterministic
            // orthonormal rows from truncated BlockOrthogonalTransform(d_pad_in).
            BlockOrthogonalTransform orth_in;
            orth_in.init(D, seed);
            std::vector<float> e_in(static_cast<size_t>(D), 0.0f);
            std::vector<float> e_out(static_cast<size_t>(orth_in.d_pad), 0.0f);
            for (int d = 0; d < D; ++d) {
                e_in[static_cast<size_t>(d)] = 1.0f;
                orth_in.apply(e_in.data(), D, e_out.data());
                e_in[static_cast<size_t>(d)] = 0.0f;
                for (int r = 0; r < d_fs; ++r) {
                    basis[static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
                        e_out[static_cast<size_t>(r)];
                }
            }
            if (train_data && n_train > 0) {
                std::vector<double> md(static_cast<size_t>(D), 0.0);
                for (size_t i = 0; i < n_train; ++i) {
                    const float* row = train_data + i * static_cast<size_t>(D);
                    for (int d = 0; d < D; ++d) md[static_cast<size_t>(d)] += static_cast<double>(row[d]);
                }
                const double inv_n = 1.0 / static_cast<double>(n_train);
                for (int d = 0; d < D; ++d)
                    mean[static_cast<size_t>(d)] = static_cast<float>(md[static_cast<size_t>(d)] * inv_n);
            }
            used_pca = false;
        }

        // Fuse M = Orth(d_fs) * basis column-by-column.
        std::vector<float> col_in(static_cast<size_t>(d_fs));
        std::vector<float> col_out(static_cast<size_t>(d_fs));
        for (int d = 0; d < D; ++d) {
            for (int r = 0; r < d_fs; ++r) {
                col_in[static_cast<size_t>(r)] =
                    basis[static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(d)];
            }
            orth.apply(col_in.data(), d_fs, col_out.data());
            for (int r = 0; r < d_fs; ++r) {
                proj_f32[static_cast<size_t>(r) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
                    col_out[static_cast<size_t>(r)];
            }
        }

        // Build tiled INT8-VNNI matrix: [d_fs/16][c_pad/4][16][4].
        const int n_rt = d_fs / 16;
        const int n_ct = c_pad / 4;
        proj_i8_tile.assign(static_cast<size_t>(n_rt) * static_cast<size_t>(n_ct) * 64u, int8_t{0});
        row_scale.assign(static_cast<size_t>(d_fs), 0.0f);
        sum_w_128.assign(static_cast<size_t>(d_fs), 0);

        for (int r = 0; r < d_fs; ++r) {
            const float* mr = proj_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(D);
            float amax = 0.0f;
            for (int d = 0; d < D; ++d) amax = std::max(amax, std::fabs(mr[d]));
            const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            row_scale[static_cast<size_t>(r)] = sc;
            const int rt = r >> 4;
            const int ri = r & 15;
            int32_t sw = 0;
            for (int d = 0; d < D; ++d) {
                const int w = std::clamp(static_cast<int>(std::lround(mr[d] * inv_sc)), -127, 127);
                sw += w;
                const int ct = d >> 2;
                const int ci = d & 3;
                const size_t off =
                    (static_cast<size_t>(rt) * static_cast<size_t>(n_ct) + static_cast<size_t>(ct)) * 64u +
                    static_cast<size_t>(ri) * 4u + static_cast<size_t>(ci);
                proj_i8_tile[off] = static_cast<int8_t>(w);
            }
            sum_w_128[static_cast<size_t>(r)] = sw * 128;
        }
        initialized = true;
    }

    void project_f32(const float* __restrict__ in, int len, float* __restrict__ out,
                     float& out_full_norm_sq) const noexcept {
        static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_xc;
        if (static_cast<int>(tl_xc.size()) < dim_in) tl_xc.resize(static_cast<size_t>(dim_in));
        float* xc = tl_xc.data();
        const int copy_n = std::min(len, dim_in);
        double nsq = 0.0;
        for (int d = 0; d < copy_n; ++d) {
            const float v = in[d] - mean[static_cast<size_t>(d)];
            xc[d] = v;
            nsq += static_cast<double>(v) * v;
        }
        for (int d = copy_n; d < dim_in; ++d) {
            const float v = -mean[static_cast<size_t>(d)];
            xc[d] = v;
            nsq += static_cast<double>(v) * v;
        }
        out_full_norm_sq = static_cast<float>(nsq);
        for (int r = 0; r < d_fs; ++r) {
            out[r] = ip_f32(proj_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(dim_in), xc, dim_in);
        }
    }

    inline float quantize_input_i8_impl(const float* __restrict__ in, int len, float* __restrict__ xc,
                                        int8_t* __restrict__ q_s8, uint8_t* __restrict__ q_u8, float& out_q_scale,
                                        float& out_full_norm_sq, float& out_amax, float& out_sum_abs) const noexcept {
        const int copy_n = std::min(len, dim_in);
        double nsq = 0.0;
        float amax = 0.0f;
        float sum_abs = 0.0f;
        int d = 0;
#if defined(__AVX512F__)
        {
            const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
            __m512d vnsq0 = _mm512_setzero_pd();
            __m512d vnsq1 = _mm512_setzero_pd();
            __m512 vamax = _mm512_setzero_ps();
            __m512 vsum = _mm512_setzero_ps();
            for (; d + 16 <= copy_n; d += 16) {
                const __m512 v = _mm512_sub_ps(_mm512_loadu_ps(in + d), _mm512_loadu_ps(mean.data() + d));
                _mm512_storeu_ps(xc + d, v);
                const __m512d d0 = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
                const __m512d d1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1));
                vnsq0 = _mm512_fmadd_pd(d0, d0, vnsq0);
                vnsq1 = _mm512_fmadd_pd(d1, d1, vnsq1);
                const __m512 va = _mm512_and_ps(v, vabs_mask);
                vamax = _mm512_max_ps(vamax, va);
                vsum = _mm512_add_ps(vsum, va);
            }
            nsq = _mm512_reduce_add_pd(_mm512_add_pd(vnsq0, vnsq1));
            amax = _mm512_reduce_max_ps(vamax);
            sum_abs = _mm512_reduce_add_ps(vsum);
        }
#elif defined(__AVX2__)
        {
            const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
            __m256d vnsq0 = _mm256_setzero_pd();
            __m256d vnsq1 = _mm256_setzero_pd();
            __m256 vamax = _mm256_setzero_ps();
            __m256 vsum = _mm256_setzero_ps();
            for (; d + 8 <= copy_n; d += 8) {
                const __m256 v = _mm256_sub_ps(_mm256_loadu_ps(in + d), _mm256_loadu_ps(mean.data() + d));
                _mm256_storeu_ps(xc + d, v);
                const __m256d d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
                const __m256d d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
#if defined(__FMA__)
                vnsq0 = _mm256_fmadd_pd(d0, d0, vnsq0);
                vnsq1 = _mm256_fmadd_pd(d1, d1, vnsq1);
#else
                vnsq0 = _mm256_add_pd(vnsq0, _mm256_mul_pd(d0, d0));
                vnsq1 = _mm256_add_pd(vnsq1, _mm256_mul_pd(d1, d1));
#endif
                const __m256 va = _mm256_and_ps(v, vabs_mask);
                vamax = _mm256_max_ps(vamax, va);
                vsum = _mm256_add_ps(vsum, va);
            }
            const __m256d vnsq = _mm256_add_pd(vnsq0, vnsq1);
            alignas(32) double nsq_arr[4];
            _mm256_store_pd(nsq_arr, vnsq);
            nsq = nsq_arr[0] + nsq_arr[1] + nsq_arr[2] + nsq_arr[3];
            alignas(32) float amax_arr[8], sum_arr[8];
            _mm256_store_ps(amax_arr, vamax);
            _mm256_store_ps(sum_arr, vsum);
            for (int i = 0; i < 8; ++i) {
                amax = std::max(amax, amax_arr[i]);
                sum_abs += sum_arr[i];
            }
        }
#endif
        for (; d < copy_n; ++d) {
            const float v = in[d] - mean[static_cast<size_t>(d)];
            xc[d] = v;
            nsq += static_cast<double>(v) * v;
            const float av = std::fabs(v);
            amax = std::max(amax, av);
            sum_abs += av;
        }
        for (int j = copy_n; j < dim_in; ++j) {
            const float v = -mean[static_cast<size_t>(j)];
            xc[j] = v;
            nsq += static_cast<double>(v) * v;
            const float av = std::fabs(v);
            amax = std::max(amax, av);
            sum_abs += av;
        }
        for (int j = dim_in; j < c_pad; ++j) xc[j] = 0.0f;
        out_full_norm_sq = static_cast<float>(nsq);
        out_amax = amax;
        out_sum_abs = sum_abs;
        const float qs = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        const float inv_qs = (qs > 0.0f) ? (1.0f / qs) : 0.0f;
        out_q_scale = qs;
        quantize_xc_to_i8(xc, inv_qs, q_s8, q_u8);
        return inv_qs;
    }

    inline void quantize_xc_to_i8(const float* __restrict__ xc, float inv_qs, int8_t* __restrict__ q_s8,
                                  uint8_t* __restrict__ q_u8) const noexcept {
        int d = 0;
#if defined(__AVX512F__)
        {
            const __m512 vinv = _mm512_set1_ps(inv_qs);
            const __m512i vneg = _mm512_set1_epi32(-127);
            const __m512i vpos = _mm512_set1_epi32(127);
            const __m128i v128 = _mm_set1_epi8(static_cast<char>(-128));
            for (; d + 16 <= dim_in; d += 16) {
                __m512i vi = _mm512_cvt_roundps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xc + d), vinv),
                                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                vi = _mm512_max_epi32(vneg, _mm512_min_epi32(vpos, vi));
                const __m128i s8 = _mm512_cvtepi32_epi8(vi);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(q_s8 + d), s8);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(q_u8 + d), _mm_add_epi8(s8, v128));
            }
        }
#elif defined(__AVX2__)
        {
            const __m256 vinv = _mm256_set1_ps(inv_qs);
            const __m256i vneg = _mm256_set1_epi32(-127);
            const __m256i vpos = _mm256_set1_epi32(127);
            const __m128i v128 = _mm_set1_epi8(static_cast<char>(-128));
            for (; d + 8 <= dim_in; d += 8) {
                __m256i vi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xc + d), vinv));
                vi = _mm256_max_epi32(vneg, _mm256_min_epi32(vpos, vi));
                const __m128i lo = _mm256_castsi256_si128(vi);
                const __m128i hi = _mm256_extracti128_si256(vi, 1);
                const __m128i p16 = _mm_packs_epi32(lo, hi);
                const __m128i s8 = _mm_packs_epi16(p16, p16);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(q_s8 + d), s8);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(q_u8 + d), _mm_add_epi8(s8, v128));
            }
        }
#endif
        for (; d < dim_in; ++d) {
            const int v = std::clamp(static_cast<int>(std::lround(xc[d] * inv_qs)), -127, 127);
            q_s8[d] = static_cast<int8_t>(v);
            q_u8[d] = static_cast<uint8_t>(v + 128);
        }
        for (int j = dim_in; j < c_pad; ++j) {
            q_s8[j] = 0;
            q_u8[j] = 128;
        }
    }

    inline void quantize_input_i8(const float* __restrict__ in, int len, int8_t* __restrict__ q_s8,
                                  uint8_t* __restrict__ q_u8, float& out_q_scale,
                                  float& out_full_norm_sq) const noexcept {
        static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_xc;
        if (static_cast<int>(tl_xc.size()) < c_pad) tl_xc.resize(static_cast<size_t>(c_pad));
        float amax = 0.0f;
        float sum_abs = 0.0f;
        (void)quantize_input_i8_impl(in, len, tl_xc.data(), q_s8, q_u8, out_q_scale, out_full_norm_sq, amax, sum_abs);
    }

    // Extract up to 32 outlier dims when amax * dim_in > 32 * sum_abs.
    // Returns: 0 = not an outlier query (use normal INT8), 1..32 = outliers clipped (add exact FP32 residual),
    //          -1 = >32 outliers (caller falls back to project_f32).
    inline int split_outliers_and_requantize(float* __restrict__ xc, float amax, float sum_abs,
                                             int8_t* __restrict__ q_s8, uint8_t* __restrict__ q_u8, float& qs,
                                             int out_idx[32], float out_val[32]) const noexcept {
        if (!(amax > 1e-12f && amax * static_cast<float>(dim_in) > 32.0f * sum_abs)) return 0;
        const float thr = 32.0f * (sum_abs / static_cast<float>(dim_in));
        int n_out = 0;
        float amax_clip = 0.0f;
        for (int d = 0; d < dim_in; ++d) {
            const float av = std::fabs(xc[d]);
            if (av > thr) {
                if (n_out >= 32) return -1;
                out_idx[n_out] = d;
                out_val[n_out] = xc[d];
                ++n_out;
                xc[d] = 0.0f;
            } else {
                amax_clip = std::max(amax_clip, av);
            }
        }
        if (n_out == 0) return 0;
        qs = (amax_clip > 1e-12f) ? (amax_clip / 127.0f) : 0.0f;
        const float inv_qs = (qs > 0.0f) ? (1.0f / qs) : 0.0f;
        quantize_xc_to_i8(xc, inv_qs, q_s8, q_u8);
        return n_out;
    }

    inline void add_outlier_residual(const int out_idx[32], const float out_val[32], int n_out,
                                     float* __restrict__ out) const noexcept {
        for (int r = 0; r < d_fs; ++r) {
            const float* pr = proj_f32.data() + static_cast<size_t>(r) * static_cast<size_t>(dim_in);
            float res = 0.0f;
            for (int k = 0; k < n_out; ++k) res += pr[out_idx[k]] * out_val[k];
            out[r] += res;
        }
    }

    void project_i8_scalar(const float* __restrict__ in, int len, float* __restrict__ out,
                           float& out_full_norm_sq) const noexcept {
        static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_xc;
        static thread_local std::vector<int8_t, AlignedAlloc<int8_t, 64>> tl_qs8;
        static thread_local std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> tl_qu8;
        if (static_cast<int>(tl_xc.size()) < c_pad) tl_xc.resize(static_cast<size_t>(c_pad));
        if (static_cast<int>(tl_qs8.size()) < c_pad) tl_qs8.resize(static_cast<size_t>(c_pad));
        if (static_cast<int>(tl_qu8.size()) < c_pad) tl_qu8.resize(static_cast<size_t>(c_pad));
        float qs = 0.0f, amax = 0.0f, sum_abs = 0.0f;
        (void)quantize_input_i8_impl(in, len, tl_xc.data(), tl_qs8.data(), tl_qu8.data(), qs, out_full_norm_sq, amax,
                                     sum_abs);
        int out_idx[32];
        float out_val[32];
        const int n_out = split_outliers_and_requantize(tl_xc.data(), amax, sum_abs, tl_qs8.data(), tl_qu8.data(), qs,
                                                        out_idx, out_val);
        if (n_out < 0) [[unlikely]] {
            project_f32(in, len, out, out_full_norm_sq);
            return;
        }
        const int n_rt = d_fs / 16;
        const int n_ct = c_pad / 4;
        for (int rt = 0; rt < n_rt; ++rt) {
            int32_t acc[16] = {};
            const int8_t* tbase = proj_i8_tile.data() + static_cast<size_t>(rt) * static_cast<size_t>(n_ct) * 64u;
            for (int ct = 0; ct < n_ct; ++ct) {
                const int8_t* tp = tbase + static_cast<size_t>(ct) * 64u;
                const int32_t q0 = tl_qs8[ct * 4];
                const int32_t q1 = tl_qs8[ct * 4 + 1];
                const int32_t q2 = tl_qs8[ct * 4 + 2];
                const int32_t q3 = tl_qs8[ct * 4 + 3];
                for (int ri = 0; ri < 16; ++ri) {
                    const int8_t* wp = tp + ri * 4;
                    acc[ri] += q0 * wp[0] + q1 * wp[1] + q2 * wp[2] + q3 * wp[3];
                }
            }
            for (int ri = 0; ri < 16; ++ri) {
                const size_t r = static_cast<size_t>(rt * 16 + ri);
                out[r] = static_cast<float>(acc[ri]) * (qs * row_scale[r]);
            }
        }
        if (n_out > 0) [[unlikely]] {
            add_outlier_residual(out_idx, out_val, n_out, out);
        }
    }

#if defined(__AVX2__)
    void project_i8_avx2(const float* __restrict__ in, int len, float* __restrict__ out,
                         float& out_full_norm_sq) const noexcept {
        static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_xc;
        static thread_local std::vector<int8_t, AlignedAlloc<int8_t, 64>> tl_qs8;
        static thread_local std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> tl_qu8;
        if (static_cast<int>(tl_xc.size()) < c_pad) tl_xc.resize(static_cast<size_t>(c_pad));
        if (static_cast<int>(tl_qs8.size()) < c_pad) tl_qs8.resize(static_cast<size_t>(c_pad));
        if (static_cast<int>(tl_qu8.size()) < c_pad) tl_qu8.resize(static_cast<size_t>(c_pad));
        float qs = 0.0f, amax = 0.0f, sum_abs = 0.0f;
        (void)quantize_input_i8_impl(in, len, tl_xc.data(), tl_qs8.data(), tl_qu8.data(), qs, out_full_norm_sq, amax,
                                     sum_abs);
        int out_idx[32];
        float out_val[32];
        const int n_out = split_outliers_and_requantize(tl_xc.data(), amax, sum_abs, tl_qs8.data(), tl_qu8.data(), qs,
                                                        out_idx, out_val);
        if (n_out < 0) [[unlikely]] {
            project_f32(in, len, out, out_full_norm_sq);
            return;
        }
        const int n_rt = d_fs / 16;
        const int n_ct = c_pad / 4;
        for (int rt = 0; rt < n_rt; ++rt) {
            __m256i a0 = _mm256_setzero_si256(); // rows 0..3 (2 int32 per row)
            __m256i a1 = _mm256_setzero_si256(); // rows 4..7
            __m256i a2 = _mm256_setzero_si256(); // rows 8..11
            __m256i a3 = _mm256_setzero_si256(); // rows 12..15
            const int8_t* tbase = proj_i8_tile.data() + static_cast<size_t>(rt) * static_cast<size_t>(n_ct) * 64u;
            for (int ct = 0; ct < n_ct; ++ct) {
                int32_t q4 = 0;
                std::memcpy(&q4, tl_qs8.data() + ct * 4, 4);
                const __m256i vq16 = _mm256_cvtepi8_epi16(_mm_set1_epi32(q4));
                const int8_t* tp = tbase + static_cast<size_t>(ct) * 64u;
                a0 = _mm256_add_epi32(
                    a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tp))),
                                          vq16));
                a1 = _mm256_add_epi32(
                    a1, _mm256_madd_epi16(
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tp + 16))), vq16));
                a2 = _mm256_add_epi32(
                    a2, _mm256_madd_epi16(
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tp + 32))), vq16));
                a3 = _mm256_add_epi32(
                    a3, _mm256_madd_epi16(
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tp + 48))), vq16));
            }
            // Horizontally sum adjacent pairs of int32s inside each row.
            const __m256i s01 = _mm256_hadd_epi32(a0, a1); // [r0,r1,r4,r5 | r2,r3,r6,r7]
            const __m256i s23 = _mm256_hadd_epi32(a2, a3); // [r8,r9,r12,r13 | r10,r11,r14,r15]
            alignas(32) int32_t b0[8], b1[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(b0), s01);
            _mm256_store_si256(reinterpret_cast<__m256i*>(b1), s23);
            const int32_t r16[16] = {b0[0], b0[1], b0[4], b0[5], b0[2], b0[3], b0[6], b0[7],
                                     b1[0], b1[1], b1[4], b1[5], b1[2], b1[3], b1[6], b1[7]};
            for (int ri = 0; ri < 16; ++ri) {
                const size_t r = static_cast<size_t>(rt * 16 + ri);
                out[r] = static_cast<float>(r16[ri]) * (qs * row_scale[r]);
            }
        }
        if (n_out > 0) [[unlikely]] {
            add_outlier_residual(out_idx, out_val, n_out, out);
        }
    }
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    void project_i8_avx512(const float* __restrict__ in, int len, float* __restrict__ out,
                           float& out_full_norm_sq) const noexcept {
        static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_xc;
        static thread_local std::vector<int8_t, AlignedAlloc<int8_t, 64>> tl_qs8;
        static thread_local std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> tl_qu8;
        if (static_cast<int>(tl_xc.size()) < c_pad) tl_xc.resize(static_cast<size_t>(c_pad));
        if (static_cast<int>(tl_qs8.size()) < c_pad) tl_qs8.resize(static_cast<size_t>(c_pad));
        if (static_cast<int>(tl_qu8.size()) < c_pad) tl_qu8.resize(static_cast<size_t>(c_pad));
        float qs = 0.0f, amax = 0.0f, sum_abs = 0.0f;
        (void)quantize_input_i8_impl(in, len, tl_xc.data(), tl_qs8.data(), tl_qu8.data(), qs, out_full_norm_sq, amax,
                                     sum_abs);
        int out_idx[32];
        float out_val[32];
        const int n_out = split_outliers_and_requantize(tl_xc.data(), amax, sum_abs, tl_qs8.data(), tl_qu8.data(), qs,
                                                        out_idx, out_val);
        if (n_out < 0) [[unlikely]] {
            project_f32(in, len, out, out_full_norm_sq);
            return;
        }
        const int n_rt = d_fs / 16;
        const int n_ct = c_pad / 4;
        const size_t rt_stride = static_cast<size_t>(n_ct) * 64u;
        const __m512 vqs = _mm512_set1_ps(qs);
        int rt = 0;
        for (; rt + 4 <= n_rt; rt += 4) {
            __m512i a0 = _mm512_setzero_si512();
            __m512i a1 = _mm512_setzero_si512();
            __m512i a2 = _mm512_setzero_si512();
            __m512i a3 = _mm512_setzero_si512();
            const int8_t* t0 = proj_i8_tile.data() + static_cast<size_t>(rt) * rt_stride;
            const int8_t* t1 = t0 + rt_stride;
            const int8_t* t2 = t1 + rt_stride;
            const int8_t* t3 = t2 + rt_stride;
            for (int ct = 0; ct < n_ct; ++ct) {
                int32_t q4 = 0;
                std::memcpy(&q4, tl_qu8.data() + ct * 4, 4);
                const __m512i vq = _mm512_set1_epi32(q4);
                const size_t off = static_cast<size_t>(ct) * 64u;
                a0 = _mm512_dpbusd_epi32(a0, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(t0 + off)));
                a1 = _mm512_dpbusd_epi32(a1, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(t1 + off)));
                a2 = _mm512_dpbusd_epi32(a2, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(t2 + off)));
                a3 = _mm512_dpbusd_epi32(a3, vq, _mm512_loadu_si512(reinterpret_cast<const void*>(t3 + off)));
            }
            const __m512i accs[4] = {a0, a1, a2, a3};
            for (int j = 0; j < 4; ++j) {
                const int rr = (rt + j) * 16;
                const __m512i corr =
                    _mm512_sub_epi32(accs[j], _mm512_loadu_si512(reinterpret_cast<const void*>(sum_w_128.data() + rr)));
                const __m512 vsc = _mm512_mul_ps(vqs, _mm512_loadu_ps(row_scale.data() + rr));
                _mm512_storeu_ps(out + rr, _mm512_mul_ps(_mm512_cvtepi32_ps(corr), vsc));
            }
        }
        for (; rt < n_rt; ++rt) {
            __m512i acc = _mm512_setzero_si512();
            const int8_t* tbase = proj_i8_tile.data() + static_cast<size_t>(rt) * rt_stride;
            for (int ct = 0; ct < n_ct; ++ct) {
                int32_t q4 = 0;
                std::memcpy(&q4, tl_qu8.data() + ct * 4, 4);
                const __m512i vq = _mm512_set1_epi32(q4);
                const __m512i vw =
                    _mm512_loadu_si512(reinterpret_cast<const void*>(tbase + static_cast<size_t>(ct) * 64u));
                acc = _mm512_dpbusd_epi32(acc, vq, vw);
            }
            const int rr = rt * 16;
            const __m512i corr =
                _mm512_sub_epi32(acc, _mm512_loadu_si512(reinterpret_cast<const void*>(sum_w_128.data() + rr)));
            const __m512 vsc = _mm512_mul_ps(vqs, _mm512_loadu_ps(row_scale.data() + rr));
            _mm512_storeu_ps(out + rr, _mm512_mul_ps(_mm512_cvtepi32_ps(corr), vsc));
        }
        if (n_out > 0) [[unlikely]] {
            add_outlier_residual(out_idx, out_val, n_out, out);
        }
    }
#endif

    void project_i8(const float* __restrict__ in, int len, float* __restrict__ out,
                    float& out_full_norm_sq) const noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
        project_i8_avx512(in, len, out, out_full_norm_sq);
#elif defined(__AVX2__)
        project_i8_avx2(in, len, out, out_full_norm_sq);
#else
        project_i8_scalar(in, len, out, out_full_norm_sq);
#endif
    }
};

// Query preparation for RaBitQFS:
// Uses symmetric centered levels o_d = 2*c_d - (2^b - 1) and per-group g_min -> lut_bias,
// yielding a tighter quantization span and eliminating csum / f_qbias completely.
struct QueryPrepFS {
    float q_norm_sq = 0.0f;
    float q_scale = 0.0f;
    float lut_bias = 0.0f;
    float q_scale_m2 = 0.0f;  // -2.0f * q_scale
    float lut_bias_m2 = 0.0f; // -2.0f * lut_bias
    int d_fs = 0;
    int bits = 2;
    int n_groups = 0;
    std::vector<float, AlignedAlloc<float, 64>> q_centered;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> lut; // [n_groups * 16]
};

inline void prepare_query_fs_scalar(const float* q_rot, const float* centroid, int d_fs, int bits, QueryPrepFS& qp,
                                    float q_norm_sq_override = -1.0f) {
    qp.d_fs = d_fs;
    qp.bits = bits;
    qp.n_groups = fs_n_groups(d_fs, bits);
    qp.q_centered.resize(static_cast<size_t>(d_fs));
    const int n_groups = qp.n_groups;
    qp.lut.resize(static_cast<size_t>(n_groups) * 16u);
    if (d_fs <= 0 || n_groups <= 0) {
        qp.q_norm_sq = (q_norm_sq_override >= 0.0f) ? q_norm_sq_override : 0.0f;
        qp.q_scale = 0.0f;
        qp.lut_bias = 0.0f;
        qp.q_scale_m2 = 0.0f;
        qp.lut_bias_m2 = 0.0f;
        return;
    }

    const int grp_dims = (bits == 4) ? 1 : ((bits == 2) ? 2 : 4);
    const float mult_M = (bits == 4) ? 15.0f : ((bits == 2) ? 3.0f : 1.0f);
    const float span_mult = 2.0f * mult_M;

    double nsq = 0.0;
    double abs_sum = 0.0;
    for (int d = 0; d < d_fs; ++d) {
        const float v = q_rot[d] - (centroid ? centroid[d] : 0.0f);
        qp.q_centered[static_cast<size_t>(d)] = v;
        nsq += static_cast<double>(v) * v;
        abs_sum += static_cast<double>(std::fabs(v));
    }
    qp.q_norm_sq = (q_norm_sq_override >= 0.0f) ? q_norm_sq_override : static_cast<float>(nsq);

    float max_gsum = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const int base = g * grp_dims;
        float gs = 0.0f;
        for (int k = 0; k < grp_dims && base + k < d_fs; ++k) {
            gs += std::fabs(qp.q_centered[static_cast<size_t>(base + k)]);
        }
        if (gs > max_gsum) max_gsum = gs;
    }

    const float max_span = span_mult * max_gsum;
    const double bias_sum = -static_cast<double>(mult_M) * abs_sum;
    if (max_span <= 1e-12f) {
        std::memset(qp.lut.data(), 0, static_cast<size_t>(n_groups) * 16u);
        qp.q_scale = 0.0f;
        qp.lut_bias = static_cast<float>(bias_sum);
        qp.q_scale_m2 = 0.0f;
        qp.lut_bias_m2 = -2.0f * qp.lut_bias;
        return;
    }
    qp.q_scale = max_span / 255.0f;
    qp.lut_bias = static_cast<float>(bias_sum);
    qp.q_scale_m2 = -2.0f * qp.q_scale;
    qp.lut_bias_m2 = -2.0f * qp.lut_bias;
    const float inv_s = 255.0f / max_span;

    for (int g = 0; g < n_groups; ++g) {
        uint8_t* gl = qp.lut.data() + static_cast<size_t>(g) * 16u;
        if (bits == 4) {
            const float qv = (g < d_fs) ? qp.q_centered[static_cast<size_t>(g)] : 0.0f;
            const float neg_lo = 15.0f * std::fabs(qv);
            for (int c = 0; c < 16; ++c) {
                const float diff = qv * static_cast<float>(2 * c - 15) + neg_lo;
                const int qi = static_cast<int>(std::lround(diff * inv_s));
                gl[c] = static_cast<uint8_t>(std::clamp(qi, 0, 255));
            }
        } else if (bits == 2) {
            const int base = g * 2;
            const float q0 = (base < d_fs) ? qp.q_centered[static_cast<size_t>(base)] : 0.0f;
            const float q1 = (base + 1 < d_fs) ? qp.q_centered[static_cast<size_t>(base + 1)] : 0.0f;
            const float neg_lo = 3.0f * (std::fabs(q0) + std::fabs(q1));
            for (int nib = 0; nib < 16; ++nib) {
                const float o0 = static_cast<float>(2 * (nib & 3) - 3);
                const float o1 = static_cast<float>(2 * ((nib >> 2) & 3) - 3);
                const float diff = (q0 * o0 + q1 * o1) + neg_lo;
                const int qi = static_cast<int>(std::lround(diff * inv_s));
                gl[nib] = static_cast<uint8_t>(std::clamp(qi, 0, 255));
            }
        } else {
            const int base = g * 4;
            const float q0 = (base < d_fs) ? qp.q_centered[static_cast<size_t>(base)] : 0.0f;
            const float q1 = (base + 1 < d_fs) ? qp.q_centered[static_cast<size_t>(base + 1)] : 0.0f;
            const float q2 = (base + 2 < d_fs) ? qp.q_centered[static_cast<size_t>(base + 2)] : 0.0f;
            const float q3 = (base + 3 < d_fs) ? qp.q_centered[static_cast<size_t>(base + 3)] : 0.0f;
            const float neg_lo = (std::fabs(q0) + std::fabs(q1)) + (std::fabs(q2) + std::fabs(q3));
            for (int nib = 0; nib < 16; ++nib) {
                const float val = q0 * ((nib & 1) ? 1.0f : -1.0f) + q1 * ((nib & 2) ? 1.0f : -1.0f) +
                                  q2 * ((nib & 4) ? 1.0f : -1.0f) + q3 * ((nib & 8) ? 1.0f : -1.0f);
                const int qi = static_cast<int>(std::lround((val + neg_lo) * inv_s));
                gl[nib] = static_cast<uint8_t>(std::clamp(qi, 0, 255));
            }
        }
    }
}

#if defined(__AVX2__)
inline void prepare_query_fs_avx2(const float* q_rot, const float* centroid, int d_fs, int bits, QueryPrepFS& qp,
                                  float q_norm_sq_override = -1.0f) {
    qp.d_fs = d_fs;
    qp.bits = bits;
    qp.n_groups = fs_n_groups(d_fs, bits);
    qp.q_centered.resize(static_cast<size_t>(d_fs));
    const int n_groups = qp.n_groups;
    qp.lut.resize(static_cast<size_t>(n_groups) * 16u);
    if (d_fs <= 0 || n_groups <= 0) {
        qp.q_norm_sq = (q_norm_sq_override >= 0.0f) ? q_norm_sq_override : 0.0f;
        qp.q_scale = 0.0f;
        qp.lut_bias = 0.0f;
        qp.q_scale_m2 = 0.0f;
        qp.lut_bias_m2 = 0.0f;
        return;
    }

    const int grp_dims = (bits == 4) ? 1 : ((bits == 2) ? 2 : 4);
    const float mult_M = (bits == 4) ? 15.0f : ((bits == 2) ? 3.0f : 1.0f);
    const float span_mult = 2.0f * mult_M;

    double nsq = 0.0;
    double abs_sum = 0.0;
    float max_gsum = 0.0f;
    int d = 0;
    if (d_fs >= 8) {
        const __m256 vabsmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        __m256 vmax = _mm256_setzero_ps();
        __m256d vnsq = _mm256_setzero_pd();
        __m256d vabssum = _mm256_setzero_pd();
        for (; d + 8 <= d_fs; d += 8) {
            __m256 v = _mm256_loadu_ps(q_rot + d);
            if (centroid) v = _mm256_sub_ps(v, _mm256_loadu_ps(centroid + d));
            _mm256_storeu_ps(qp.q_centered.data() + d, v);
            const __m256 va = _mm256_and_ps(v, vabsmask);
            const __m256d vd0 = _mm256_cvtps_pd(_mm256_castps256_ps128(va));
            const __m256d vd1 = _mm256_cvtps_pd(_mm256_extractf128_ps(va, 1));
            vnsq = _mm256_add_pd(vnsq, _mm256_add_pd(_mm256_mul_pd(vd0, vd0), _mm256_mul_pd(vd1, vd1)));
            vabssum = _mm256_add_pd(vabssum, _mm256_add_pd(vd0, vd1));
            if (bits == 4) {
                vmax = _mm256_max_ps(vmax, va);
            } else if (bits == 2) {
                const __m256 p2 = _mm256_add_ps(va, _mm256_permute_ps(va, 0xB1));
                vmax = _mm256_max_ps(vmax, p2);
            } else {
                const __m256 p2 = _mm256_add_ps(va, _mm256_permute_ps(va, 0xB1));
                const __m256 p4 = _mm256_add_ps(p2, _mm256_permute_ps(p2, 0x4E));
                vmax = _mm256_max_ps(vmax, p4);
            }
        }
        max_gsum = std::max(max_gsum, hmax_ps_avx2(vmax));
        alignas(32) double d4[4];
        _mm256_store_pd(d4, vnsq);
        nsq += d4[0] + d4[1] + d4[2] + d4[3];
        _mm256_store_pd(d4, vabssum);
        abs_sum += d4[0] + d4[1] + d4[2] + d4[3];
    }
    const int tail_g0 = d / grp_dims;
    for (; d < d_fs; ++d) {
        const float v = q_rot[d] - (centroid ? centroid[d] : 0.0f);
        qp.q_centered[static_cast<size_t>(d)] = v;
        nsq += static_cast<double>(v) * v;
        abs_sum += static_cast<double>(std::fabs(v));
    }
    for (int g = tail_g0; g < n_groups; ++g) {
        const int base = g * grp_dims;
        float gs = 0.0f;
        for (int k = 0; k < grp_dims && base + k < d_fs; ++k) {
            gs += std::fabs(qp.q_centered[static_cast<size_t>(base + k)]);
        }
        if (gs > max_gsum) max_gsum = gs;
    }

    qp.q_norm_sq = (q_norm_sq_override >= 0.0f) ? q_norm_sq_override : static_cast<float>(nsq);
    const float max_span = span_mult * max_gsum;
    const double bias_sum = -static_cast<double>(mult_M) * abs_sum;
    if (max_span <= 1e-12f) {
        std::memset(qp.lut.data(), 0, static_cast<size_t>(n_groups) * 16u);
        qp.q_scale = 0.0f;
        qp.lut_bias = static_cast<float>(bias_sum);
        qp.q_scale_m2 = 0.0f;
        qp.lut_bias_m2 = -2.0f * qp.lut_bias;
        return;
    }
    qp.q_scale = max_span / 255.0f;
    qp.lut_bias = static_cast<float>(bias_sum);
    qp.q_scale_m2 = -2.0f * qp.q_scale;
    qp.lut_bias_m2 = -2.0f * qp.lut_bias;
    const float inv_s = 255.0f / max_span;

    const __m256 vinvs = _mm256_set1_ps(inv_s);
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i v255 = _mm256_set1_epi32(255);
    const float* __restrict__ qc = qp.q_centered.data();
    uint8_t* __restrict__ lut = qp.lut.data();

    auto pack_store16 = [&](uint8_t* gl, __m256 dlo, __m256 dhi) __attribute__((always_inline)) {
        const __m256i qlo =
            _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(af_fmadd256(dlo, vinvs, vhalf)), vzero), v255);
        const __m256i qhi =
            _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(af_fmadd256(dhi, vinvs, vhalf)), vzero), v255);
        const __m128i p16_lo = _mm_packus_epi32(_mm256_castsi256_si128(qlo), _mm256_extracti128_si256(qlo, 1));
        const __m128i p16_hi = _mm_packus_epi32(_mm256_castsi256_si128(qhi), _mm256_extracti128_si256(qhi, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(gl), _mm_packus_epi16(p16_lo, p16_hi));
    };

    if (bits == 4) {
        const __m256 vo_lo = _mm256_setr_ps(-15.f, -13.f, -11.f, -9.f, -7.f, -5.f, -3.f, -1.f);
        for (int g = 0; g < n_groups; ++g) {
            const float qv = (g < d_fs) ? qc[g] : 0.0f;
            const __m256 vqv = _mm256_set1_ps(qv);
            const __m256 vneglo = _mm256_set1_ps(15.0f * std::fabs(qv));
            const __m256 dlo = af_fmadd256(vqv, vo_lo, vneglo);
            const __m256 dhi = _mm256_add_ps(dlo, _mm256_set1_ps(16.0f * qv));
            pack_store16(lut + static_cast<size_t>(g) * 16u, dlo, dhi);
        }
    } else if (bits == 2) {
        const __m256 vo0 = _mm256_setr_ps(-3.f, -1.f, 1.f, 3.f, -3.f, -1.f, 1.f, 3.f);
        const __m256 vo1_lo = _mm256_setr_ps(-3.f, -3.f, -3.f, -3.f, -1.f, -1.f, -1.f, -1.f);
        for (int g = 0; g < n_groups; ++g) {
            const int base = g * 2;
            const float q0 = (base < d_fs) ? qc[base] : 0.0f;
            const float q1 = (base + 1 < d_fs) ? qc[base + 1] : 0.0f;
            const __m256 vq1 = _mm256_set1_ps(q1);
            const __m256 vneglo = _mm256_set1_ps(3.0f * (std::fabs(q0) + std::fabs(q1)));
            const __m256 dlo = af_fmadd256(_mm256_set1_ps(q0), vo0, af_fmadd256(vq1, vo1_lo, vneglo));
            const __m256 dhi = _mm256_add_ps(dlo, _mm256_set1_ps(4.0f * q1));
            pack_store16(lut + static_cast<size_t>(g) * 16u, dlo, dhi);
        }
    } else {
        const __m256 vo0 = _mm256_setr_ps(-1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f);
        const __m256 vo1 = _mm256_setr_ps(-1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, 1.f);
        const __m256 vo2 = _mm256_setr_ps(-1.f, -1.f, -1.f, -1.f, 1.f, 1.f, 1.f, 1.f);
        for (int g = 0; g < n_groups; ++g) {
            const int base = g * 4;
            const float q0 = (base < d_fs) ? qc[base] : 0.0f;
            const float q1 = (base + 1 < d_fs) ? qc[base + 1] : 0.0f;
            const float q2 = (base + 2 < d_fs) ? qc[base + 2] : 0.0f;
            const float q3 = (base + 3 < d_fs) ? qc[base + 3] : 0.0f;
            const float neg_lo = (std::fabs(q0) + std::fabs(q1)) + (std::fabs(q2) + std::fabs(q3));
            const __m256 vbase = _mm256_set1_ps(neg_lo - q3);
            const __m256 dlo =
                af_fmadd256(_mm256_set1_ps(q0), vo0,
                            af_fmadd256(_mm256_set1_ps(q1), vo1, af_fmadd256(_mm256_set1_ps(q2), vo2, vbase)));
            const __m256 dhi = _mm256_add_ps(dlo, _mm256_set1_ps(2.0f * q3));
            pack_store16(lut + static_cast<size_t>(g) * 16u, dlo, dhi);
        }
    }
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
inline void prepare_query_fs_avx512(const float* q_rot, const float* centroid, int d_fs, int bits, QueryPrepFS& qp,
                                    float q_norm_sq_override = -1.0f) {
    qp.d_fs = d_fs;
    qp.bits = bits;
    qp.n_groups = fs_n_groups(d_fs, bits);
    qp.q_centered.resize(static_cast<size_t>(d_fs));
    const int n_groups = qp.n_groups;
    qp.lut.resize(static_cast<size_t>(n_groups) * 16u);
    if (d_fs <= 0 || n_groups <= 0) {
        qp.q_norm_sq = (q_norm_sq_override >= 0.0f) ? q_norm_sq_override : 0.0f;
        qp.q_scale = 0.0f;
        qp.lut_bias = 0.0f;
        qp.q_scale_m2 = 0.0f;
        qp.lut_bias_m2 = 0.0f;
        return;
    }

    const int grp_dims = (bits == 4) ? 1 : ((bits == 2) ? 2 : 4);
    const float mult_M = (bits == 4) ? 15.0f : ((bits == 2) ? 3.0f : 1.0f);
    const float span_mult = 2.0f * mult_M;

    double nsq = 0.0;
    double abs_sum = 0.0;
    float max_gsum = 0.0f;
    int d = 0;
    if (d_fs >= 16) {
        const __m512i vabsmask = _mm512_set1_epi32(0x7FFFFFFF);
        __m512 vmax = _mm512_setzero_ps();
        __m512d vnsq = _mm512_setzero_pd();
        __m512d vabssum = _mm512_setzero_pd();
        for (; d + 16 <= d_fs; d += 16) {
            __m512 v = _mm512_loadu_ps(q_rot + d);
            if (centroid) v = _mm512_sub_ps(v, _mm512_loadu_ps(centroid + d));
            _mm512_storeu_ps(qp.q_centered.data() + d, v);
            const __m512 va = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), vabsmask));
            const __m512d vd0 = _mm512_cvtps_pd(_mm512_castps512_ps256(va));
            const __m512d vd1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(va, 1));
            vnsq = _mm512_fmadd_pd(vd0, vd0, _mm512_fmadd_pd(vd1, vd1, vnsq));
            vabssum = _mm512_add_pd(vabssum, _mm512_add_pd(vd0, vd1));
            if (bits == 4) {
                vmax = _mm512_max_ps(vmax, va);
            } else if (bits == 2) {
                const __m512 p2 = _mm512_add_ps(va, _mm512_permute_ps(va, 0xB1));
                vmax = _mm512_max_ps(vmax, p2);
            } else {
                const __m512 p2 = _mm512_add_ps(va, _mm512_permute_ps(va, 0xB1));
                const __m512 p4 = _mm512_add_ps(p2, _mm512_permute_ps(p2, 0x4E));
                vmax = _mm512_max_ps(vmax, p4);
            }
        }
        max_gsum = std::max(max_gsum, _mm512_reduce_max_ps(vmax));
        nsq += _mm512_reduce_add_pd(vnsq);
        abs_sum += _mm512_reduce_add_pd(vabssum);
    }
    const int tail_g0 = d / grp_dims;
    for (; d < d_fs; ++d) {
        const float v = q_rot[d] - (centroid ? centroid[d] : 0.0f);
        qp.q_centered[static_cast<size_t>(d)] = v;
        nsq += static_cast<double>(v) * v;
        abs_sum += static_cast<double>(std::fabs(v));
    }
    for (int g = tail_g0; g < n_groups; ++g) {
        const int base = g * grp_dims;
        float gs = 0.0f;
        for (int k = 0; k < grp_dims && base + k < d_fs; ++k) {
            gs += std::fabs(qp.q_centered[static_cast<size_t>(base + k)]);
        }
        if (gs > max_gsum) max_gsum = gs;
    }

    qp.q_norm_sq = (q_norm_sq_override >= 0.0f) ? q_norm_sq_override : static_cast<float>(nsq);
    const float max_span = span_mult * max_gsum;
    const double bias_sum = -static_cast<double>(mult_M) * abs_sum;
    if (max_span <= 1e-12f) {
        std::memset(qp.lut.data(), 0, static_cast<size_t>(n_groups) * 16u);
        qp.q_scale = 0.0f;
        qp.lut_bias = static_cast<float>(bias_sum);
        qp.q_scale_m2 = 0.0f;
        qp.lut_bias_m2 = -2.0f * qp.lut_bias;
        return;
    }
    qp.q_scale = max_span / 255.0f;
    qp.lut_bias = static_cast<float>(bias_sum);
    qp.q_scale_m2 = -2.0f * qp.q_scale;
    qp.lut_bias_m2 = -2.0f * qp.lut_bias;
    const float inv_s = 255.0f / max_span;

    const __m512 vinvs = _mm512_set1_ps(inv_s);
    const __m512 vhalf = _mm512_set1_ps(0.5f);
    const __m512i vzero5 = _mm512_setzero_si512();
    const __m512i v255_5 = _mm512_set1_epi32(255);
    const float* __restrict__ qc = qp.q_centered.data();
    uint8_t* __restrict__ lut = qp.lut.data();

    if (bits == 4) {
        const __m512 vo = _mm512_setr_ps(-15.f, -13.f, -11.f, -9.f, -7.f, -5.f, -3.f, -1.f, 1.f, 3.f, 5.f, 7.f, 9.f,
                                         11.f, 13.f, 15.f);
        for (int g = 0; g < n_groups; ++g) {
            const float qv = (g < d_fs) ? qc[g] : 0.0f;
            const __m512 diff = _mm512_fmadd_ps(_mm512_set1_ps(qv), vo, _mm512_set1_ps(15.0f * std::fabs(qv)));
            const __m512i qi = _mm512_cvttps_epi32(_mm512_fmadd_ps(diff, vinvs, vhalf));
            const __m512i cl = _mm512_min_epi32(_mm512_max_epi32(qi, vzero5), v255_5);
            _mm512_mask_cvtepi32_storeu_epi8(lut + static_cast<size_t>(g) * 16u, 0xFFFFu, cl);
        }
    } else if (bits == 2) {
        const __m512 vo0 =
            _mm512_setr_ps(-3.f, -1.f, 1.f, 3.f, -3.f, -1.f, 1.f, 3.f, -3.f, -1.f, 1.f, 3.f, -3.f, -1.f, 1.f, 3.f);
        const __m512 vo1 =
            _mm512_setr_ps(-3.f, -3.f, -3.f, -3.f, -1.f, -1.f, -1.f, -1.f, 1.f, 1.f, 1.f, 1.f, 3.f, 3.f, 3.f, 3.f);
        for (int g = 0; g < n_groups; ++g) {
            const int base = g * 2;
            const float q0 = (base < d_fs) ? qc[base] : 0.0f;
            const float q1 = (base + 1 < d_fs) ? qc[base + 1] : 0.0f;
            const __m512 vneglo = _mm512_set1_ps(3.0f * (std::fabs(q0) + std::fabs(q1)));
            const __m512 diff =
                _mm512_fmadd_ps(_mm512_set1_ps(q0), vo0, _mm512_fmadd_ps(_mm512_set1_ps(q1), vo1, vneglo));
            const __m512i qi = _mm512_cvttps_epi32(_mm512_fmadd_ps(diff, vinvs, vhalf));
            const __m512i cl = _mm512_min_epi32(_mm512_max_epi32(qi, vzero5), v255_5);
            _mm512_mask_cvtepi32_storeu_epi8(lut + static_cast<size_t>(g) * 16u, 0xFFFFu, cl);
        }
    } else {
        const __m512 vo0 =
            _mm512_setr_ps(-1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f);
        const __m512 vo1 =
            _mm512_setr_ps(-1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, 1.f);
        const __m512 vo2 =
            _mm512_setr_ps(-1.f, -1.f, -1.f, -1.f, 1.f, 1.f, 1.f, 1.f, -1.f, -1.f, -1.f, -1.f, 1.f, 1.f, 1.f, 1.f);
        const __m512 vo3 =
            _mm512_setr_ps(-1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f);
        for (int g = 0; g < n_groups; ++g) {
            const int base = g * 4;
            const float q0 = (base < d_fs) ? qc[base] : 0.0f;
            const float q1 = (base + 1 < d_fs) ? qc[base + 1] : 0.0f;
            const float q2 = (base + 2 < d_fs) ? qc[base + 2] : 0.0f;
            const float q3 = (base + 3 < d_fs) ? qc[base + 3] : 0.0f;
            const __m512 vneglo = _mm512_set1_ps((std::fabs(q0) + std::fabs(q1)) + (std::fabs(q2) + std::fabs(q3)));
            const __m512 diff =
                _mm512_fmadd_ps(_mm512_set1_ps(q0), vo0,
                                _mm512_fmadd_ps(_mm512_set1_ps(q1), vo1,
                                                _mm512_fmadd_ps(_mm512_set1_ps(q2), vo2,
                                                                _mm512_fmadd_ps(_mm512_set1_ps(q3), vo3, vneglo))));
            const __m512i qi = _mm512_cvttps_epi32(_mm512_fmadd_ps(diff, vinvs, vhalf));
            const __m512i cl = _mm512_min_epi32(_mm512_max_epi32(qi, vzero5), v255_5);
            _mm512_mask_cvtepi32_storeu_epi8(lut + static_cast<size_t>(g) * 16u, 0xFFFFu, cl);
        }
    }
}
#endif

inline void prepare_query_fs(const float* q_rot, const float* centroid, int d_fs, int bits, QueryPrepFS& qp,
                             float q_norm_sq_override = -1.0f) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    prepare_query_fs_avx512(q_rot, centroid, d_fs, bits, qp, q_norm_sq_override);
#elif defined(__AVX2__)
    prepare_query_fs_avx2(q_rot, centroid, d_fs, bits, qp, q_norm_sq_override);
#else
    prepare_query_fs_scalar(q_rot, centroid, d_fs, bits, qp, q_norm_sq_override);
#endif
}

// Encodes one rotated vector into packed nibble groups [n_groups nibbles -> (n_groups+1)/2 bytes]
// with exact full-D residual-norm compensation in out_f_add = ||x_c||^2 + res_norm_sq.
inline void encode_fs_vector(const float* x_rot, const float* centroid, int d_fs, int bits, float res_norm_sq,
                             uint8_t* out_nibbles_packed, float& out_f_add, float& out_f_res) {
    const int n_groups = fs_n_groups(d_fs, bits);
    const size_t nbytes = static_cast<size_t>((n_groups + 1) / 2);
    std::memset(out_nibbles_packed, 0, nbytes);
    auto set_nib = [&](int g, uint8_t nib) noexcept {
        out_nibbles_packed[static_cast<size_t>(g >> 1)] |= static_cast<uint8_t>((nib & 0x0Fu) << ((g & 1) * 4));
    };

    static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_xc;
    if (static_cast<int>(tl_xc.size()) < d_fs) tl_xc.resize(static_cast<size_t>(d_fs));
    float* xc = tl_xc.data();
    double nsq = 0.0;
    for (int d = 0; d < d_fs; ++d) {
        const float v = x_rot[d] - (centroid ? centroid[d] : 0.0f);
        xc[d] = v;
        nsq += static_cast<double>(v) * v;
    }
    const double res_sq = (res_norm_sq > 0.0f) ? static_cast<double>(res_norm_sq) : 0.0;
    out_f_add = static_cast<float>(nsq + res_sq);
    const double norm_x = std::sqrt(nsq);
    if (norm_x < 1e-12) {
        out_f_res = 0.0f;
        return;
    }

    if (bits == 1) {
        double ip_xo = 0.0;
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d_fs));
        for (int g = 0; g < n_groups; ++g) {
            uint8_t nib = 0;
            const int base = g * 4;
            for (int k = 0; k < 4 && base + k < d_fs; ++k) {
                const float xv = xc[base + k];
                if (xv >= 0.0f) {
                    nib |= static_cast<uint8_t>(1u << k);
                    ip_xo += static_cast<double>(xv) * inv_sqrt_d;
                } else {
                    ip_xo -= static_cast<double>(xv) * inv_sqrt_d;
                }
            }
            set_nib(g, nib);
        }
        const double cos_xo = std::max(ip_xo / norm_x, 1e-6);
        out_f_res = static_cast<float>(norm_x / (cos_xo * std::sqrt(static_cast<double>(d_fs))));
    } else if (bits == 2) {
        const double inv_norm = 1.0 / norm_x;
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d_fs));
        constexpr double kMults[5] = {1.5, 2.0, 2.5, 3.0, 3.5};
        float inv_steps[5];
        for (int m = 0; m < 5; ++m) inv_steps[m] = static_cast<float>(inv_norm / (kMults[m] * inv_sqrt_d));
        double best_cos = -1.0, best_norm_o = 1.0;
        int best_m = 0;
        for (int m = 0; m < 5; ++m) {
            double ip = 0.0, ono = 0.0;
            for (int d = 0; d < d_fs; ++d) {
                const int c = std::clamp(static_cast<int>(std::floor(xc[d] * inv_steps[m] + 2.0f)), 0, 3);
                const double o = static_cast<double>(2 * c - 3);
                ip += static_cast<double>(xc[d]) * o;
                ono += o * o;
            }
            const double norm_o = std::sqrt(std::max(ono, 1e-12));
            const double cos_v = (ip / norm_o) * inv_norm;
            if (cos_v > best_cos) {
                best_cos = cos_v;
                best_norm_o = norm_o;
                best_m = m;
            }
        }
        const float bis = inv_steps[best_m];
        for (int g = 0; g < n_groups; ++g) {
            const int base = g * 2;
            const int c0 = (base < d_fs) ? std::clamp(static_cast<int>(std::floor(xc[base] * bis + 2.0f)), 0, 3) : 0;
            const int c1 =
                (base + 1 < d_fs) ? std::clamp(static_cast<int>(std::floor(xc[base + 1] * bis + 2.0f)), 0, 3) : 0;
            set_nib(g, static_cast<uint8_t>(c0 | (c1 << 2)));
        }
        const double cos_xo = std::max(best_cos, 1e-6);
        out_f_res = static_cast<float>(norm_x / (cos_xo * best_norm_o));
    } else {
        // 4-bit symmetric levels c in [0..15] -> o = 2*c - 15 in {-15, -13, ..., +15}.
        const double inv_norm = 1.0 / norm_x;
        const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d_fs));
        constexpr double kMults[5] = {2.5, 3.0, 3.5, 4.0, 4.5};
        float inv_steps[5];
        for (int m = 0; m < 5; ++m) inv_steps[m] = static_cast<float>(inv_norm * 7.5 / (kMults[m] * inv_sqrt_d));
        double best_cos = -1.0, best_norm_o = 1.0;
        int best_m = 0;
        for (int m = 0; m < 5; ++m) {
            double ip = 0.0, ono = 0.0;
            for (int d = 0; d < d_fs; ++d) {
                const int c = std::clamp(static_cast<int>(std::floor(xc[d] * inv_steps[m] + 8.0f)), 0, 15);
                const double o = static_cast<double>(2 * c - 15);
                ip += static_cast<double>(xc[d]) * o;
                ono += o * o;
            }
            const double norm_o = std::sqrt(std::max(ono, 1e-12));
            const double cos_v = (ip / norm_o) * inv_norm;
            if (cos_v > best_cos) {
                best_cos = cos_v;
                best_norm_o = norm_o;
                best_m = m;
            }
        }
        const float bis = inv_steps[best_m];
        for (int g = 0; g < d_fs; ++g) {
            const int c = std::clamp(static_cast<int>(std::floor(xc[g] * bis + 8.0f)), 0, 15);
            set_nib(g, static_cast<uint8_t>(c));
        }
        const double cos_xo = std::max(best_cos, 1e-6);
        out_f_res = static_cast<float>(norm_x / (cos_xo * best_norm_o));
    }
}

// FastScan 32-lane scoring kernel in native hardware lane order (kFsLanePerm).
// Returns uint32_t surv_mask where bit l is 1 iff est32[l] < worst (for pre-visited filtering).
// Invalid lanes have f_add = +inf and f_res = 0.0f so est32[l] = +inf and bit l == 0.
inline uint32_t fastscan_32_fs_scalar(const uint8_t* __restrict__ block_ptr, bool fp32_hdr, int n_groups,
                                      const QueryPrepFS& qp, float worst, float est32[32]) noexcept {
    const size_t hdr_bytes = fp32_hdr ? sizeof(FastScanBlock32HeaderFP32) : sizeof(FastScanBlock32HeaderFP16);
    const uint8_t* __restrict__ code = block_ptr + hdr_bytes;
    int32_t slot_sums[32] = {};
    const uint8_t* __restrict__ lut = qp.lut.data();
    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* gl = lut + static_cast<size_t>(g) * 16u;
        const uint8_t* gb = code + static_cast<size_t>(g) * 16u;
        for (int i = 0; i < 16; ++i) {
            slot_sums[2 * i] += gl[gb[i] & 0x0Fu];
            slot_sums[2 * i + 1] += gl[(gb[i] >> 4) & 0x0Fu];
        }
    }
    uint32_t surv = 0u;
    const float qn2 = qp.q_norm_sq;
    const float qsm2 = qp.q_scale_m2;
    const float biasm2 = qp.lut_bias_m2;
    if (fp32_hdr) {
        const auto* hdr = reinterpret_cast<const FastScanBlock32HeaderFP32*>(block_ptr);
        for (int l = 0; l < 32; ++l) {
            const float dot_s = qsm2 * static_cast<float>(slot_sums[kFsLanePerm[l]]) + biasm2;
            const float est = (hdr->f_add[l] + qn2) + hdr->f_res[l] * dot_s;
            est32[l] = est;
            if (est < worst) surv |= (uint32_t{1} << l);
        }
    } else {
        const auto* hdr = reinterpret_cast<const FastScanBlock32HeaderFP16*>(block_ptr);
        for (int l = 0; l < 32; ++l) {
            const float fa = fp16_to_float(hdr->f_add[l]);
            const float fr = fp16_to_float(hdr->f_res[l]);
            const float dot_s = qsm2 * static_cast<float>(slot_sums[kFsLanePerm[l]]) + biasm2;
            const float est = (fa + qn2) + fr * dot_s;
            est32[l] = est;
            if (est < worst) surv |= (uint32_t{1} << l);
        }
    }
    return surv;
}

#if defined(__AVX2__)
inline uint32_t fastscan_32_fs_avx2(const uint8_t* __restrict__ block_ptr, bool fp32_hdr, int n_groups,
                                    const QueryPrepFS& qp, float worst, float est32[32]) noexcept {
    const size_t hdr_bytes = fp32_hdr ? sizeof(FastScanBlock32HeaderFP32) : sizeof(FastScanBlock32HeaderFP16);
    const uint8_t* __restrict__ blk_data = block_ptr + hdr_bytes;
    const uint8_t* __restrict__ lut = qp.lut.data();
    const __m256i m0F2 = _mm256_set1_epi8(0x0F);
    const __m256i m00FF2 = _mm256_set1_epi16(0x00FF);
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    auto fold2 = [](__m256i u) __attribute__((always_inline)) -> __m256i {
        return _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(u)),
                                _mm256_cvtepu16_epi32(_mm256_extracti128_si256(u, 1)));
    };
    int g = 0;
    for (; g + 2 <= n_groups;) {
        const int ge = std::min(n_groups & ~1, g + 512);
        __m256i u_le = _mm256_setzero_si256();
        __m256i u_he = _mm256_setzero_si256();
        __m256i u_lo = _mm256_setzero_si256();
        __m256i u_ho = _mm256_setzero_si256();
        for (; g < ge; g += 2) {
            const __m256i lut256 =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut + static_cast<size_t>(g) * 16u));
            const __m256i v =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk_data + static_cast<size_t>(g) * 16u));
            const __m256i r_lo = _mm256_shuffle_epi8(lut256, _mm256_and_si256(v, m0F2));
            const __m256i r_hi = _mm256_shuffle_epi8(lut256, _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F2));
            u_le = _mm256_add_epi16(u_le, _mm256_and_si256(r_lo, m00FF2));
            u_lo = _mm256_add_epi16(u_lo, _mm256_srli_epi16(r_lo, 8));
            u_he = _mm256_add_epi16(u_he, _mm256_and_si256(r_hi, m00FF2));
            u_ho = _mm256_add_epi16(u_ho, _mm256_srli_epi16(r_hi, 8));
        }
        a0 = _mm256_add_epi32(a0, fold2(u_le));
        a1 = _mm256_add_epi32(a1, fold2(u_he));
        a2 = _mm256_add_epi32(a2, fold2(u_lo));
        a3 = _mm256_add_epi32(a3, fold2(u_ho));
    }
    if (g < n_groups) {
        const __m128i m0F = _mm_set1_epi8(0x0F);
        const __m128i m00FF = _mm_set1_epi16(0x00FF);
        const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + static_cast<size_t>(g) * 16u));
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_data + static_cast<size_t>(g) * 16u));
        const __m128i r_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(v, m0F));
        const __m128i r_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(v, 4), m0F));
        a0 = _mm256_add_epi32(a0, _mm256_cvtepu16_epi32(_mm_and_si128(r_lo, m00FF)));
        a1 = _mm256_add_epi32(a1, _mm256_cvtepu16_epi32(_mm_and_si128(r_hi, m00FF)));
        a2 = _mm256_add_epi32(a2, _mm256_cvtepu16_epi32(_mm_srli_epi16(r_lo, 8)));
        a3 = _mm256_add_epi32(a3, _mm256_cvtepu16_epi32(_mm_srli_epi16(r_hi, 8)));
    }
    const __m256 vqsm2 = _mm256_set1_ps(qp.q_scale_m2);
    const __m256 vbiasm2 = _mm256_set1_ps(qp.lut_bias_m2);
    const __m256 vqn2 = _mm256_set1_ps(qp.q_norm_sq);
    const __m256 vworst = _mm256_set1_ps(worst);
    __m256 d0, d1, d2, d3;
    auto eval8 = [&](__m256i ai, __m256 fa, __m256 fr) __attribute__((always_inline)) -> __m256 {
        const __m256 dot_s = af_fmadd256(_mm256_cvtepi32_ps(ai), vqsm2, vbiasm2);
        return af_fmadd256(fr, dot_s, _mm256_add_ps(fa, vqn2));
    };
    if (fp32_hdr) {
        const auto* hdr = reinterpret_cast<const FastScanBlock32HeaderFP32*>(block_ptr);
        d0 = eval8(a0, _mm256_loadu_ps(hdr->f_add), _mm256_loadu_ps(hdr->f_res));
        d1 = eval8(a1, _mm256_loadu_ps(hdr->f_add + 8), _mm256_loadu_ps(hdr->f_res + 8));
        d2 = eval8(a2, _mm256_loadu_ps(hdr->f_add + 16), _mm256_loadu_ps(hdr->f_res + 16));
        d3 = eval8(a3, _mm256_loadu_ps(hdr->f_add + 24), _mm256_loadu_ps(hdr->f_res + 24));
    } else {
        const auto* hdr = reinterpret_cast<const FastScanBlock32HeaderFP16*>(block_ptr);
#if defined(__F16C__)
        d0 = eval8(a0, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_add))),
                   _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_res))));
        d1 = eval8(a1, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_add + 8))),
                   _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_res + 8))));
        d2 = eval8(a2, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_add + 16))),
                   _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_res + 16))));
        d3 = eval8(a3, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_add + 24))),
                   _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr->f_res + 24))));
#else
        alignas(32) float fa_buf[32], fr_buf[32];
        for (int l = 0; l < 32; ++l) {
            fa_buf[l] = fp16_to_float(hdr->f_add[l]);
            fr_buf[l] = fp16_to_float(hdr->f_res[l]);
        }
        d0 = eval8(a0, _mm256_load_ps(fa_buf), _mm256_load_ps(fr_buf));
        d1 = eval8(a1, _mm256_load_ps(fa_buf + 8), _mm256_load_ps(fr_buf + 8));
        d2 = eval8(a2, _mm256_load_ps(fa_buf + 16), _mm256_load_ps(fr_buf + 16));
        d3 = eval8(a3, _mm256_load_ps(fa_buf + 24), _mm256_load_ps(fr_buf + 24));
#endif
    }
    _mm256_storeu_ps(est32, d0);
    _mm256_storeu_ps(est32 + 8, d1);
    _mm256_storeu_ps(est32 + 16, d2);
    _mm256_storeu_ps(est32 + 24, d3);
    const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(d0, vworst, _CMP_LT_OQ)));
    const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(d1, vworst, _CMP_LT_OQ)));
    const uint32_t m2 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(d2, vworst, _CMP_LT_OQ)));
    const uint32_t m3 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(d3, vworst, _CMP_LT_OQ)));
    return m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
}
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)
inline uint32_t fastscan_32_fs_avx512(const uint8_t* __restrict__ block_ptr, bool fp32_hdr, int n_groups,
                                      const QueryPrepFS& qp, float worst, float est32[32]) noexcept {
    const size_t hdr_bytes = fp32_hdr ? sizeof(FastScanBlock32HeaderFP32) : sizeof(FastScanBlock32HeaderFP16);
    const uint8_t* __restrict__ blk_data = block_ptr + hdr_bytes;
    const uint8_t* __restrict__ lut = qp.lut.data();
    const __m512i m0F5 = _mm512_set1_epi8(0x0F);
    const __m512i m00FF5 = _mm512_set1_epi16(0x00FF);
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    auto fold4 = [](__m512i u) __attribute__((always_inline)) -> __m256i {
        const __m512i s = _mm512_add_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(u)),
                                           _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(u, 1)));
        return _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1));
    };
    int g = 0;
    for (; g + 4 <= n_groups;) {
        const int ge = std::min(n_groups & ~3, g + 1024);
        __m512i u_le = _mm512_setzero_si512();
        __m512i u_he = _mm512_setzero_si512();
        __m512i u_lo = _mm512_setzero_si512();
        __m512i u_ho = _mm512_setzero_si512();
        for (; g < ge; g += 4) {
            const __m512i lut512 =
                _mm512_loadu_si512(reinterpret_cast<const void*>(lut + static_cast<size_t>(g) * 16u));
            const __m512i v512 =
                _mm512_loadu_si512(reinterpret_cast<const void*>(blk_data + static_cast<size_t>(g) * 16u));
            const __m512i r_lo = _mm512_shuffle_epi8(lut512, _mm512_and_si512(v512, m0F5));
            const __m512i r_hi = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(v512, 4), m0F5));
            u_le = _mm512_add_epi16(u_le, _mm512_and_si512(r_lo, m00FF5));
            u_lo = _mm512_add_epi16(u_lo, _mm512_srli_epi16(r_lo, 8));
            u_he = _mm512_add_epi16(u_he, _mm512_and_si512(r_hi, m00FF5));
            u_ho = _mm512_add_epi16(u_ho, _mm512_srli_epi16(r_hi, 8));
        }
        a0 = _mm256_add_epi32(a0, fold4(u_le));
        a1 = _mm256_add_epi32(a1, fold4(u_he));
        a2 = _mm256_add_epi32(a2, fold4(u_lo));
        a3 = _mm256_add_epi32(a3, fold4(u_ho));
    }
    if (g < n_groups) {
        const __m128i m0F = _mm_set1_epi8(0x0F);
        const __m128i m00FF = _mm_set1_epi16(0x00FF);
        for (; g < n_groups; ++g) {
            const __m128i lut128 =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut + static_cast<size_t>(g) * 16u));
            const __m128i v =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_data + static_cast<size_t>(g) * 16u));
            const __m128i r_lo = _mm_shuffle_epi8(lut128, _mm_and_si128(v, m0F));
            const __m128i r_hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(v, 4), m0F));
            a0 = _mm256_add_epi32(a0, _mm256_cvtepu16_epi32(_mm_and_si128(r_lo, m00FF)));
            a1 = _mm256_add_epi32(a1, _mm256_cvtepu16_epi32(_mm_and_si128(r_hi, m00FF)));
            a2 = _mm256_add_epi32(a2, _mm256_cvtepu16_epi32(_mm_srli_epi16(r_lo, 8)));
            a3 = _mm256_add_epi32(a3, _mm256_cvtepu16_epi32(_mm_srli_epi16(r_hi, 8)));
        }
    }
    const __m512i a01 = _mm512_inserti64x4(_mm512_castsi256_si512(a0), a1, 1);
    const __m512i a23 = _mm512_inserti64x4(_mm512_castsi256_si512(a2), a3, 1);
    const __m512 vqsm2 = _mm512_set1_ps(qp.q_scale_m2);
    const __m512 vbiasm2 = _mm512_set1_ps(qp.lut_bias_m2);
    const __m512 vqn2 = _mm512_set1_ps(qp.q_norm_sq);
    const __m512 vworst = _mm512_set1_ps(worst);
    __m512 fa0, fa1, fr0, fr1;
    if (fp32_hdr) {
        const auto* hdr = reinterpret_cast<const FastScanBlock32HeaderFP32*>(block_ptr);
        fa0 = _mm512_loadu_ps(hdr->f_add);
        fa1 = _mm512_loadu_ps(hdr->f_add + 16);
        fr0 = _mm512_loadu_ps(hdr->f_res);
        fr1 = _mm512_loadu_ps(hdr->f_res + 16);
    } else {
        const auto* hdr = reinterpret_cast<const FastScanBlock32HeaderFP16*>(block_ptr);
        fa0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hdr->f_add)));
        fa1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hdr->f_add + 16)));
        fr0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hdr->f_res)));
        fr1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(hdr->f_res + 16)));
    }
    const __m512 d0 =
        _mm512_fmadd_ps(fr0, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a01), vqsm2, vbiasm2), _mm512_add_ps(fa0, vqn2));
    const __m512 d1 =
        _mm512_fmadd_ps(fr1, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a23), vqsm2, vbiasm2), _mm512_add_ps(fa1, vqn2));
    _mm512_storeu_ps(est32, d0);
    _mm512_storeu_ps(est32 + 16, d1);
    const uint32_t m0 = static_cast<uint32_t>(_mm512_cmp_ps_mask(d0, vworst, _CMP_LT_OQ));
    const uint32_t m1 = static_cast<uint32_t>(_mm512_cmp_ps_mask(d1, vworst, _CMP_LT_OQ));
    return m0 | (m1 << 16);
}
#endif

inline uint32_t fastscan_32_fs(const uint8_t* __restrict__ block_ptr, bool fp32_hdr, int n_groups,
                               const QueryPrepFS& qp, float worst, float est32[32]) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    return fastscan_32_fs_avx512(block_ptr, fp32_hdr, n_groups, qp, worst, est32);
#elif defined(__AVX2__)
    return fastscan_32_fs_avx2(block_ptr, fp32_hdr, n_groups, qp, worst, est32);
#else
    return fastscan_32_fs_scalar(block_ptr, fp32_hdr, n_groups, qp, worst, est32);
#endif
}

// Single contiguous 64B-aligned co-located FastScan arena with blk_offsets[N+1].
// Zero silent truncation at degree 32: handles M0=48/64/96+ seamlessly.
struct FastScanColocArena {
    size_t N = 0;
    int d_fs = 0;
    int bits = 2;
    int n_groups = 0;
    bool use_fp32_header = false;
    size_t hdr_bytes = sizeof(FastScanBlock32HeaderFP16);
    size_t code_bytes = 0;
    size_t blk_bytes = 0;
    size_t total_blocks = 0;
    std::vector<size_t> blk_offsets;                         // [N + 1]
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> blocks_; // contiguous 64B-aligned slab

    bool empty() const noexcept { return total_blocks == 0 || blocks_.empty(); }
    size_t memoryBytes() const noexcept { return blocks_.size() + blk_offsets.size() * sizeof(size_t); }

    const uint8_t* blockPtr(size_t blk_idx) const noexcept { return blocks_.data() + blk_idx * blk_bytes; }
    uint8_t* blockPtr(size_t blk_idx) noexcept { return blocks_.data() + blk_idx * blk_bytes; }

    const uint32_t* nbrIds(size_t blk_idx) const noexcept {
        return reinterpret_cast<const uint32_t*>(blockPtr(blk_idx));
    }

    inline void prefetchBlock(size_t blk_idx, int l1_lines = 8) const noexcept {
        if (blk_bytes == 0) return;
        const uint8_t* p = blockPtr(blk_idx);
        const uintptr_t mis = reinterpret_cast<uintptr_t>(p) & 63u;
        const int ncl = static_cast<int>((mis + blk_bytes + 63u) / 64u);
        const int n_l1 = std::min(std::max(0, l1_lines), ncl);
        const uint8_t* base = p - mis;
        for (int cl = 0; cl < n_l1; ++cl) af_pf_t0(base + static_cast<size_t>(cl) * 64u);
        for (int cl = n_l1; cl < ncl; ++cl) af_pf_t1(base + static_cast<size_t>(cl) * 64u);
    }

    inline uint32_t scoreBlock32(size_t blk_idx, const QueryPrepFS& qp, float worst, float est32[32]) const noexcept {
        return fastscan_32_fs(blockPtr(blk_idx), use_fp32_header, n_groups, qp, worst, est32);
    }

    void initLayout(const FsConfig& cfg, bool fp32_hdr, const std::vector<size_t>& degs) {
        N = degs.size();
        d_fs = cfg.d_fs;
        bits = cfg.bits;
        n_groups = cfg.n_groups;
        use_fp32_header = fp32_hdr;
        hdr_bytes = fp32_hdr ? sizeof(FastScanBlock32HeaderFP32) : sizeof(FastScanBlock32HeaderFP16);
        code_bytes = cfg.block_code_bytes;
        blk_bytes = hdr_bytes + code_bytes;
        blk_offsets.assign(N + 1u, 0u);
        for (size_t i = 0; i < N; ++i) {
            const size_t n_b = (degs[i] + 31u) / 32u;
            blk_offsets[i + 1u] = blk_offsets[i] + n_b;
        }
        total_blocks = blk_offsets[N];
        blocks_.assign(total_blocks * blk_bytes, uint8_t{0});
    }

    // Packs up to 32 neighbors starting at `ids[0..cnt-1]` into block `blk_idx`.
    // Header fields are written in kFsLanePerm order; invalid lanes get nbr_ids=UINT32_MAX, f_add=+inf, f_res=0.
    void packBlock32(size_t blk_idx, const uint32_t* ids, int cnt, const uint8_t* node_codes, size_t node_code_bytes,
                     const float* node_f_add, const float* node_f_res, size_t max_nodes,
                     const uint8_t* is_tomb = nullptr) noexcept {
        uint8_t* blk = blockPtr(blk_idx);
        uint8_t* code_dst = blk + hdr_bytes;
        std::memset(code_dst, 0, code_bytes);

        constexpr float inf = std::numeric_limits<float>::infinity();
        constexpr uint16_t inf16 = 0x7C00u;
        if (use_fp32_header) {
            auto* hdr = reinterpret_cast<FastScanBlock32HeaderFP32*>(blk);
            for (int l = 0; l < 32; ++l) {
                hdr->nbr_ids[l] = UINT32_MAX;
                hdr->f_add[l] = inf;
                hdr->f_res[l] = 0.0f;
            }
        } else {
            auto* hdr = reinterpret_cast<FastScanBlock32HeaderFP16*>(blk);
            for (int l = 0; l < 32; ++l) {
                hdr->nbr_ids[l] = UINT32_MAX;
                hdr->f_add[l] = inf16;
                hdr->f_res[l] = 0u;
            }
        }

        const int lim = std::min(32, cnt);
        for (int s = 0; s < lim; ++s) {
            const uint32_t u = ids[s];
            if (u >= max_nodes || (is_tomb && is_tomb[u])) continue;
            const int lane = kFsSlotToLane[static_cast<size_t>(s)];
            if (use_fp32_header) {
                auto* hdr = reinterpret_cast<FastScanBlock32HeaderFP32*>(blk);
                hdr->nbr_ids[lane] = u;
                hdr->f_add[lane] = node_f_add[u];
                hdr->f_res[lane] = node_f_res[u];
            } else {
                auto* hdr = reinterpret_cast<FastScanBlock32HeaderFP16*>(blk);
                hdr->nbr_ids[lane] = u;
                hdr->f_add[lane] = float_to_fp16(node_f_add[u]);
                hdr->f_res[lane] = float_to_fp16(node_f_res[u]);
            }
            const uint8_t* nc = node_codes + static_cast<size_t>(u) * node_code_bytes;
            const size_t byte_idx = static_cast<size_t>(s >> 1);
            const int shift = (s & 1) * 4;
            for (int g = 0; g < n_groups; ++g) {
                const uint8_t nib = static_cast<uint8_t>((nc[static_cast<size_t>(g >> 1)] >> ((g & 1) * 4)) & 0x0Fu);
                code_dst[static_cast<size_t>(g) * 16u + byte_idx] |= static_cast<uint8_t>(nib << shift);
            }
        }
    }
};

// Compact L2-resident FastScan code table for HNSW upper-layer nodes.
struct UpperFsCodes {
    int d_fs = 0;
    int bits = 2;
    int n_groups = 0;
    size_t code_bytes = 0;
    std::vector<uint32_t> node_to_slot; // [N] -> slot index or UINT32_MAX
    std::vector<float, AlignedAlloc<float, 64>> f_add;
    std::vector<float, AlignedAlloc<float, 64>> f_res;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> codes; // [n_upper * code_bytes]

    bool empty() const noexcept { return codes.empty() || node_to_slot.empty(); }
    bool hasNode(uint32_t id) const noexcept { return id < node_to_slot.size() && node_to_slot[id] != UINT32_MAX; }

    float scoreNode(uint32_t id, const QueryPrepFS& qp) const noexcept {
        if (!hasNode(id)) return std::numeric_limits<float>::infinity();
        const size_t slot = static_cast<size_t>(node_to_slot[id]);
        const uint8_t* nc = codes.data() + slot * code_bytes;
        const uint8_t* lut = qp.lut.data();
        int32_t lut_sum = 0;
        for (int g = 0; g < n_groups; ++g) {
            const uint8_t nib = static_cast<uint8_t>((nc[static_cast<size_t>(g >> 1)] >> ((g & 1) * 4)) & 0x0Fu);
            lut_sum += lut[static_cast<size_t>(g) * 16u + nib];
        }
        return (f_add[slot] + qp.q_norm_sq) +
               f_res[slot] * (qp.q_scale_m2 * static_cast<float>(lut_sum) + qp.lut_bias_m2);
    }

    void prefetchNode(uint32_t id) const noexcept {
        if (hasNode(id)) {
            const size_t slot = static_cast<size_t>(node_to_slot[id]);
            __builtin_prefetch(codes.data() + slot * code_bytes, 0, 1);
        }
    }
};

struct RaBitQFSStore {
    FsConfig cfg{};
    bool has_fs = false;
    bool use_int8_proj = true;
    float max_abs_meta = 0.0f;
    BlockOrthogonalTransform orth;
    FusedProjFS proj;
    std::vector<float, AlignedAlloc<float, 64>> centroid;
    FastScanColocArena arena;
    UpperFsCodes upper_fs_codes;

    bool ready() const noexcept { return has_fs && !arena.empty(); }
    size_t memoryBytes() const noexcept {
        return arena.memoryBytes() + upper_fs_codes.codes.size() +
               upper_fs_codes.node_to_slot.size() * sizeof(uint32_t) +
               (upper_fs_codes.f_add.size() + upper_fs_codes.f_res.size()) * sizeof(float) +
               proj.proj_f32.size() * sizeof(float) + proj.proj_i8_tile.size();
    }

    void projectQuery(const float* q_in, int qdim, float* out_rot, float& out_full_norm_sq) const noexcept {
        if (cfg.use_pca) {
            if (use_int8_proj) {
                proj.project_i8(q_in, qdim, out_rot, out_full_norm_sq);
            } else {
                proj.project_f32(q_in, qdim, out_rot, out_full_norm_sq);
            }
        } else {
            orth.apply(q_in, qdim, out_rot);
            out_full_norm_sq = -1.0f; // compute exact norm inside prepare_query_fs
        }
    }

    // Builds RaBitQFSStore from arbitrary float row reader & graph neighbor accessor.
    // GetRowFn: void(uint32_t id, float* dst)
    // GetDegFn: size_t(uint32_t id)
    // GetNbrsFn: void(uint32_t id, const uint32_t*& data, size_t& len)
    // IsUpperFn: bool(uint32_t id)
    template <class GetRowFn, class GetDegFn, class GetNbrsFn, class IsUpperFn>
    void build(size_t N, int D, GetRowFn&& get_row, GetDegFn&& get_deg, GetNbrsFn&& get_nbrs, IsUpperFn&& is_upper,
               size_t ram_cap_bytes = 0, int bits_override = 0, int d_fs_override = 0, bool use_i8_proj = true,
               uint64_t seed = 0x5241424954514653ULL) {
        has_fs = false;
        use_int8_proj = use_i8_proj;
        max_abs_meta = 0.0f;
        arena = {};
        upper_fs_codes = {};
        centroid.clear();
        if (N == 0 || D <= 0) return;

        std::vector<size_t> degs(N, 0u);
        size_t est_blocks = 0;
        for (size_t i = 0; i < N; ++i) {
            degs[i] = get_deg(static_cast<uint32_t>(i));
            est_blocks += (degs[i] + 31u) / 32u;
        }
        cfg = select_fs_config(D, est_blocks, ram_cap_bytes, bits_override, d_fs_override);
        const int d_fs = cfg.d_fs;

        const size_t samp_n = std::min<size_t>(N, 4096u);
        const size_t samp_step = std::max<size_t>(1u, N / samp_n);
        std::vector<float> tmp_raw(static_cast<size_t>(D));
        std::vector<float> tmp_rot(static_cast<size_t>(d_fs));

        if (cfg.use_pca) {
            const size_t pca_samp_n = std::min<size_t>(N, 16384u);
            const size_t pca_step = std::max<size_t>(1u, N / pca_samp_n);
            std::vector<float> train;
            train.reserve(pca_samp_n * static_cast<size_t>(D));
            for (size_t i = 0; i < N && train.size() < pca_samp_n * static_cast<size_t>(D); i += pca_step) {
                get_row(static_cast<uint32_t>(i), tmp_raw.data());
                train.insert(train.end(), tmp_raw.begin(), tmp_raw.end());
            }
            const size_t n_train = train.size() / static_cast<size_t>(D);
            proj.init_pca_orth(train.data(), n_train, D, d_fs, seed);
            centroid.assign(static_cast<size_t>(d_fs), 0.0f);
        } else {
            orth.init(d_fs, seed);
            centroid.assign(static_cast<size_t>(d_fs), 0.0f);
            std::vector<double> md(static_cast<size_t>(d_fs), 0.0);
            size_t cnt = 0;
            for (size_t i = 0; i < N && cnt < samp_n; i += samp_step) {
                get_row(static_cast<uint32_t>(i), tmp_raw.data());
                orth.apply(tmp_raw.data(), D, tmp_rot.data());
                for (int d = 0; d < d_fs; ++d) md[static_cast<size_t>(d)] += static_cast<double>(tmp_rot[d]);
                ++cnt;
            }
            if (cnt > 0) {
                const double inv_c = 1.0 / static_cast<double>(cnt);
                for (int d = 0; d < d_fs; ++d) centroid[static_cast<size_t>(d)] = static_cast<float>(md[d] * inv_c);
            }
        }

        const size_t ncb = cfg.node_code_bytes;
        std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> node_codes(N * ncb, uint8_t{0});
        std::vector<float> node_f_add(N, 0.0f);
        std::vector<float> node_f_res(N, 0.0f);
        bool need_fp32 = false;
        float max_meta = 0.0f;

        for (size_t i = 0; i < N; ++i) {
            get_row(static_cast<uint32_t>(i), tmp_raw.data());
            float res_norm_sq = 0.0f;
            if (cfg.use_pca) {
                float full_nsq = 0.0f;
                proj.project_f32(tmp_raw.data(), D, tmp_rot.data(), full_nsq);
                double par_nsq = 0.0;
                for (int d = 0; d < d_fs; ++d) par_nsq += static_cast<double>(tmp_rot[d]) * tmp_rot[d];
                res_norm_sq = static_cast<float>(std::max(0.0, static_cast<double>(full_nsq) - par_nsq));
            } else {
                orth.apply(tmp_raw.data(), D, tmp_rot.data());
            }
            float fa = 0.0f, fr = 0.0f;
            encode_fs_vector(tmp_rot.data(), centroid.data(), d_fs, cfg.bits, res_norm_sq, node_codes.data() + i * ncb,
                             fa, fr);
            node_f_add[i] = fa;
            node_f_res[i] = fr;
            if (!std::isfinite(fa) || !std::isfinite(fr)) {
                need_fp32 = true;
            } else {
                const float am = std::max(std::fabs(fa), std::fabs(fr));
                if (am > max_meta) max_meta = am;
                if (am >= kFsFp16OverflowThresh) need_fp32 = true;
            }
        }
        max_abs_meta = max_meta;

        arena.initLayout(cfg, need_fp32, degs);
        for (size_t i = 0; i < N; ++i) {
            const uint32_t* nb = nullptr;
            size_t nb_n = 0;
            get_nbrs(static_cast<uint32_t>(i), nb, nb_n);
            const size_t b0 = arena.blk_offsets[i];
            const size_t b1 = arena.blk_offsets[i + 1u];
            for (size_t b = b0; b < b1; ++b) {
                const size_t off = (b - b0) * 32u;
                const int cnt = static_cast<int>(std::min<size_t>(32u, nb_n - off));
                arena.packBlock32(b, nb + off, cnt, node_codes.data(), ncb, node_f_add.data(), node_f_res.data(), N);
            }
        }

        // Build compact L2-resident upper_fs_codes_ table.
        upper_fs_codes.d_fs = d_fs;
        upper_fs_codes.bits = cfg.bits;
        upper_fs_codes.n_groups = cfg.n_groups;
        upper_fs_codes.code_bytes = ncb;
        upper_fs_codes.node_to_slot.assign(N, UINT32_MAX);
        uint32_t n_up = 0;
        for (size_t i = 0; i < N; ++i) {
            if (is_upper(static_cast<uint32_t>(i))) upper_fs_codes.node_to_slot[i] = n_up++;
        }
        if (n_up > 0) {
            upper_fs_codes.f_add.resize(n_up);
            upper_fs_codes.f_res.resize(n_up);
            upper_fs_codes.codes.resize(static_cast<size_t>(n_up) * ncb);
            for (size_t i = 0; i < N; ++i) {
                const uint32_t slot = upper_fs_codes.node_to_slot[i];
                if (slot == UINT32_MAX) continue;
                upper_fs_codes.f_add[slot] = node_f_add[i];
                upper_fs_codes.f_res[slot] = node_f_res[i];
                std::memcpy(upper_fs_codes.codes.data() + static_cast<size_t>(slot) * ncb, node_codes.data() + i * ncb,
                            ncb);
            }
        }
        has_fs = true;
    }
};

// ============================================================================
// RaBitQFS Search Helpers:
// - Reuses caller's BeamPool (ctx.lp) and visited structures (vis_ht / vis).
// - Pre-visited filtering: fastscan_32_fs returns (surv_mask, est32); visited
//   lookup runs ONLY for surviving lanes where est32[l] < worst.
// - Supports medoid_router hook, upper_fs_codes hook, pf2hop prefetching,
//   no_improve_cnt patience, G=4 batch interleaving, and FP16 early-exit rerank.
// ============================================================================

struct FsSearchStats {
    uint64_t visits = 0;
    uint64_t blocks_scored = 0;
    uint64_t surv_candidates = 0;
    uint64_t pool_size = 0;
    uint64_t rerank_early_exits = 0;
};

struct FsSearchOptions {
    int k = 10;
    int ef = 64;
    int rerank_n = 0; // <0 skips rerank; 0 defaults to ef; >0 explicit
    int max_visits = 0;
    float term_eps = -1.0f;   // >= 0 enables early stop
    int no_improve_limit = 0; // >0 enables patience stop after N expansions without d_k improvement
    bool pf2hop = true;
    bool is_angular = false;
    bool is_inner_product = false;
};

template <class MarkVisFn, class SeedFn, class RerankFn>
inline void search_rabitq_fs_single(const RaBitQFSStore& fs, const float* q_norm, int qdim, const FsSearchOptions& opt,
                                    BeamPool& lp, MarkVisFn&& mark_vis, SeedFn&& seed_candidates,
                                    RerankFn&& rerank_topk, FsSearchStats& stats) {
    stats = {};
    if (!fs.ready() || opt.k <= 0) return;

    const int ef_req = (opt.ef > 0) ? opt.ef : opt.k * 2;
    const int lp_ef = std::max(opt.k, ef_req);
    const bool ef_lt_k = (opt.ef > 0 && opt.ef < opt.k);
    const int max_expansions = ef_lt_k ? opt.ef : std::numeric_limits<int>::max();
    const int eff_max_visits = (opt.max_visits > 0) ? std::min(opt.max_visits, max_expansions) : max_expansions;
    const bool skip_rerank = (opt.rerank_n < 0);
    const int rerank_n = skip_rerank ? opt.k : std::max(opt.k, opt.rerank_n > 0 ? opt.rerank_n : lp_ef);
    const int cap = std::max(lp_ef, rerank_n);
    lp.reset(lp_ef, cap);

    static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_qrot;
    static thread_local QueryPrepFS tl_qp;
    if (static_cast<int>(tl_qrot.size()) < fs.cfg.d_fs) tl_qrot.resize(static_cast<size_t>(fs.cfg.d_fs));
    float full_nsq = -1.0f;
    fs.projectQuery(q_norm, qdim, tl_qrot.data(), full_nsq);
    prepare_query_fs(tl_qrot.data(), fs.centroid.data(), fs.cfg.d_fs, fs.cfg.bits, tl_qp, full_nsq);

    // Caller seeds via medoid_router / upper_fs_codes / entry_points.
    seed_candidates(tl_qp, lp);

    const bool has_term_eps = (opt.term_eps >= 0.0f);
    const float term_coeff = 1.0f + opt.term_eps;
    const int no_improve_lim =
        (opt.no_improve_limit > 0) ? opt.no_improve_limit : (has_term_eps ? std::max(ef_req / 2, 16) : 0);
    float best_dk = (lp.size_ >= opt.k) ? lp.dists_[opt.k - 1] : std::numeric_limits<float>::infinity();
    int no_improve_cnt = 0;

    const auto& arena = fs.arena;
    const size_t N = arena.N;
    const int k_mp = (ef_req >= 64) ? 4 : ((ef_req >= 32) ? 2 : 1);
    alignas(64) float est32[32];
    uint32_t x_mp[4];
    size_t b0_mp[4];
    size_t b1_mp[4];

    while (lp.has_next()) {
        int n_mp = 0;
        int popped_visits = 0;
        bool stop = false;
        while (n_mp < k_mp && lp.has_next()) {
            const float next_d = lp.dists_[lp.cur_];
            if (has_term_eps && lp.size_ >= opt.k &&
                pool_eps_stop(next_d, term_coeff, lp.dists_[opt.k - 1], opt.is_inner_product)) {
                if (n_mp == 0) stop = true;
                break;
            }
            if (eff_max_visits < std::numeric_limits<int>::max() &&
                stats.visits >= static_cast<uint64_t>(eff_max_visits)) {
                if (n_mp == 0) stop = true;
                break;
            }
            const uint32_t x = lp.pop();
            ++stats.visits;
            ++popped_visits;
            if (x >= N) continue;
            const size_t b0 = arena.blk_offsets[x];
            const size_t b1 = arena.blk_offsets[x + 1u];
            if (b0 >= b1) continue;
            x_mp[n_mp] = x;
            b0_mp[n_mp] = b0;
            b1_mp[n_mp] = b1;
            ++n_mp;
            arena.prefetchBlock(b0, 8);
        }
        if (n_mp == 0) {
            if (stop) break;
            continue;
        }
        // pf2hop: prefetch the next unpopped frontier node's first FastScan block while scoring the batch.
        if (opt.pf2hop && !stop && lp.has_next()) {
            const uint32_t nx = BeamPool::rawid(lp.ids_[lp.cur_]);
            if (nx < N) {
                const size_t nb0 = arena.blk_offsets[nx];
                if (nb0 < arena.blk_offsets[nx + 1u]) arena.prefetchBlock(nb0, 8);
            }
        }
        for (int mp = 0; mp < n_mp; ++mp) {
            (void)x_mp[mp];
            const size_t b0 = b0_mp[mp];
            const size_t b1 = b1_mp[mp];
            for (size_t b = b0; b < b1; ++b) {
                if (opt.pf2hop && b + 1u < b1) arena.prefetchBlock(b + 1u, 8);
                float worst = (lp.size_ == lp.capacity_ && lp.size_ > 0) ? lp.dists_[lp.size_ - 1]
                                                                         : std::numeric_limits<float>::infinity();
                // Pre-visited term_eps cutoff: match SQ4U rerank-pool guard so term_eps never starves rerank.
                const int req_n = std::max(opt.k, rerank_n);
                if (has_term_eps && lp.size_ >= req_n) {
                    const float dk = lp.dists_[opt.k - 1];
                    if (dk > 0.0f && lp.dists_[req_n - 1] <= term_coeff * dk) {
                        worst = std::min(worst, term_coeff * dk);
                    }
                }
                uint32_t surv = arena.scoreBlock32(b, tl_qp, worst, est32);
                ++stats.blocks_scored;
                if (!surv) continue;
                const uint32_t* nids = arena.nbrIds(b);
                while (surv) {
                    const int l = std::countr_zero(surv);
                    surv &= surv - 1u;
                    const uint32_t u = nids[l];
                    if (u >= N || mark_vis(u)) continue;
                    ++stats.surv_candidates;
                    lp.insert(u, est32[l]);
                }
            }
        }

        if (stop) break;
        if (no_improve_lim > 0 && lp.size_ >= opt.k) {
            const float cur_dk = lp.dists_[opt.k - 1];
            if (cur_dk < best_dk) {
                best_dk = cur_dk;
                no_improve_cnt = 0;
            } else {
                no_improve_cnt += popped_visits;
                if (no_improve_cnt >= no_improve_lim) break;
            }
        }
    }

    stats.pool_size = static_cast<uint64_t>(lp.size_);
    rerank_topk(lp, rerank_n, skip_rerank, stats);
}

// G=4 query-interleaved FastScan batch search helper.
// Steps 4 queries in lockstep across hops so block prefetches overlap with scoring.
template <class MarkVisQFn, class SeedQFn, class RerankQFn>
inline void search_rabitq_fs_batch4(const RaBitQFSStore& fs, const float* q4[4], int qdim, const FsSearchOptions& opt,
                                    BeamPool* lp4[4], MarkVisQFn&& mark_vis_q, SeedQFn&& seed_q, RerankQFn&& rerank_q,
                                    FsSearchStats stats4[4]) {
    constexpr int G = 4;
    if (!fs.ready() || opt.k <= 0) return;

    const int ef_req = (opt.ef > 0) ? opt.ef : opt.k * 2;
    const int lp_ef = std::max(opt.k, ef_req);
    const bool ef_lt_k = (opt.ef > 0 && opt.ef < opt.k);
    const int max_expansions = ef_lt_k ? opt.ef : std::numeric_limits<int>::max();
    const int eff_max_visits = (opt.max_visits > 0) ? std::min(opt.max_visits, max_expansions) : max_expansions;
    const bool skip_rerank = (opt.rerank_n < 0);
    const int rerank_n = skip_rerank ? opt.k : std::max(opt.k, opt.rerank_n > 0 ? opt.rerank_n : lp_ef);
    const int cap = std::max(lp_ef, rerank_n);
    const bool has_term_eps = (opt.term_eps >= 0.0f);
    const float term_coeff = 1.0f + opt.term_eps;
    const int no_improve_lim =
        (opt.no_improve_limit > 0) ? opt.no_improve_limit : (has_term_eps ? std::max(ef_req / 2, 16) : 0);

    static thread_local std::vector<float, AlignedAlloc<float, 64>> tl_qrot[G];
    static thread_local QueryPrepFS tl_qp[G];

    bool active[G];
    float best_dk[G];
    int no_improve_cnt[G];
    size_t cur_b[G];
    size_t end_b[G];

    const auto& arena = fs.arena;
    const size_t N = arena.N;
    const int k_mp = (ef_req >= 64) ? 4 : ((ef_req >= 32) ? 2 : 1);
    size_t b0_mp[G][4];
    size_t b1_mp[G][4];
    int n_mp[G];
    int mp_i[G];
    int popped_visits[G];
    bool has_batch[G];
    bool pending_stop[G];

    int n_active = 0;
    for (int g = 0; g < G; ++g) {
        stats4[g] = {};
        if (!q4[g] || !lp4[g]) {
            active[g] = false;
            best_dk[g] = std::numeric_limits<float>::infinity();
            no_improve_cnt[g] = 0;
            cur_b[g] = end_b[g] = 0;
            n_mp[g] = mp_i[g] = popped_visits[g] = 0;
            has_batch[g] = pending_stop[g] = false;
            continue;
        }
        lp4[g]->reset(lp_ef, cap);
        if (static_cast<int>(tl_qrot[g].size()) < fs.cfg.d_fs) tl_qrot[g].resize(static_cast<size_t>(fs.cfg.d_fs));
        float full_nsq = -1.0f;
        fs.projectQuery(q4[g], qdim, tl_qrot[g].data(), full_nsq);
        prepare_query_fs(tl_qrot[g].data(), fs.centroid.data(), fs.cfg.d_fs, fs.cfg.bits, tl_qp[g], full_nsq);
        seed_q(g, tl_qp[g], *lp4[g]);
        active[g] = true;
        ++n_active;
        best_dk[g] = (lp4[g]->size_ >= opt.k) ? lp4[g]->dists_[opt.k - 1] : std::numeric_limits<float>::infinity();
        no_improve_cnt[g] = 0;
        cur_b[g] = end_b[g] = 0;
        n_mp[g] = mp_i[g] = popped_visits[g] = 0;
        has_batch[g] = pending_stop[g] = false;
    }

    alignas(64) float est32[32];
    while (n_active > 0) {
        // Phase 1: advance queries through their k_mp batch, or pop a new batch matching search_rabitq_fs_single.
        for (int g = 0; g < G; ++g) {
            if (!active[g] || cur_b[g] < end_b[g]) continue;
            if (mp_i[g] < n_mp[g]) {
                const int idx = mp_i[g]++;
                cur_b[g] = b0_mp[g][idx];
                end_b[g] = b1_mp[g][idx];
                continue;
            }
            BeamPool& lp = *lp4[g];
            if (has_batch[g]) {
                has_batch[g] = false;
                if (pending_stop[g]) {
                    active[g] = false;
                    --n_active;
                    continue;
                }
                if (no_improve_lim > 0 && lp.size_ >= opt.k) {
                    const float cur_dk = lp.dists_[opt.k - 1];
                    if (cur_dk < best_dk[g]) {
                        best_dk[g] = cur_dk;
                        no_improve_cnt[g] = 0;
                    } else {
                        no_improve_cnt[g] += popped_visits[g];
                        if (no_improve_cnt[g] >= no_improve_lim) {
                            active[g] = false;
                            --n_active;
                            continue;
                        }
                    }
                }
            }
            if (!lp.has_next()) {
                active[g] = false;
                --n_active;
                continue;
            }
            int nm = 0;
            int pv = 0;
            bool stop = false;
            while (nm < k_mp && lp.has_next()) {
                const float next_d = lp.dists_[lp.cur_];
                if (has_term_eps && lp.size_ >= opt.k &&
                    pool_eps_stop(next_d, term_coeff, lp.dists_[opt.k - 1], opt.is_inner_product)) {
                    if (nm == 0) stop = true;
                    break;
                }
                if (eff_max_visits < std::numeric_limits<int>::max() &&
                    stats4[g].visits >= static_cast<uint64_t>(eff_max_visits)) {
                    if (nm == 0) stop = true;
                    break;
                }
                const uint32_t x = lp.pop();
                ++stats4[g].visits;
                ++pv;
                if (x >= N) continue;
                const size_t b0 = arena.blk_offsets[x];
                const size_t b1 = arena.blk_offsets[x + 1u];
                if (b0 >= b1) continue;
                b0_mp[g][nm] = b0;
                b1_mp[g][nm] = b1;
                ++nm;
                arena.prefetchBlock(b0, 8);
            }
            if (nm == 0) {
                if (stop) {
                    active[g] = false;
                    --n_active;
                }
                continue;
            }
            if (opt.pf2hop && !stop && lp.has_next()) {
                const uint32_t nx = BeamPool::rawid(lp.ids_[lp.cur_]);
                if (nx < N) {
                    const size_t nb0 = arena.blk_offsets[nx];
                    if (nb0 < arena.blk_offsets[nx + 1u]) arena.prefetchBlock(nb0, 8);
                }
            }
            n_mp[g] = nm;
            mp_i[g] = 1;
            popped_visits[g] = pv;
            has_batch[g] = true;
            pending_stop[g] = stop;
            cur_b[g] = b0_mp[g][0];
            end_b[g] = b1_mp[g][0];
        }
        // Phase 2: score one block per active query in interleaved order.
        for (int g = 0; g < G; ++g) {
            if (!active[g] || cur_b[g] >= end_b[g]) continue;
            const size_t b = cur_b[g]++;
            if (opt.pf2hop && cur_b[g] < end_b[g]) arena.prefetchBlock(cur_b[g], 8);
            BeamPool& lp = *lp4[g];
            float worst = (lp.size_ == lp.capacity_ && lp.size_ > 0) ? lp.dists_[lp.size_ - 1]
                                                                     : std::numeric_limits<float>::infinity();
            const int req_n = std::max(opt.k, rerank_n);
            if (has_term_eps && lp.size_ >= req_n) {
                const float dk = lp.dists_[opt.k - 1];
                if (dk > 0.0f && lp.dists_[req_n - 1] <= term_coeff * dk) {
                    worst = std::min(worst, term_coeff * dk);
                }
            }
            uint32_t surv = arena.scoreBlock32(b, tl_qp[g], worst, est32);
            ++stats4[g].blocks_scored;
            if (surv) {
                const uint32_t* nids = arena.nbrIds(b);
                while (surv) {
                    const int l = std::countr_zero(surv);
                    surv &= surv - 1u;
                    const uint32_t u = nids[l];
                    if (u >= N || mark_vis_q(g, u)) continue;
                    ++stats4[g].surv_candidates;
                    lp.insert(u, est32[l]);
                }
            }
        }
    }

    for (int g = 0; g < G; ++g) {
        if (!q4[g] || !lp4[g]) continue;
        stats4[g].pool_size = static_cast<uint64_t>(lp4[g]->size_);
        rerank_q(g, *lp4[g], rerank_n, skip_rerank, stats4[g]);
    }
}

// FP16 early-exit rerank helper using 8x eval_fp16_metric_8x for initial batching
// and l2_sq_f32_fp16_early_exit for remaining candidates (L2 exact threshold, Angular
// +0.008f margin matching IndexRerank.cpp, IP excluded from early exit).
// Uses stack buffers for n_rr <= 1024 and k <= 256 (zero heap alloc on common path).
// Returns top-k (internal_id, dist) sorted ascending (squared chord distance for Angular).
inline void rerank_fs_fp16_early_exit(const float* q_work, const uint16_t* raw_flat, size_t D, bool is_angular,
                                      bool is_inner_product, const BeamPool& lp, int k, int rerank_n,
                                      std::vector<SearchResult>& out, uint64_t& early_exits) {
    out.clear();
    const int n_rr = std::min(rerank_n, lp.size_);
    if (n_rr <= 0 || k <= 0) return;

    const int D_i = static_cast<int>(D);
    const int k_cap = std::min(k, n_rr);
    auto max_cmp = [](const SearchResult& a, const SearchResult& b) { return a.distance < b.distance; };

    uint32_t stack_ids[1024];
    float stack_ests[1024];
    std::vector<uint32_t> heap_ids;
    std::vector<float> heap_ests;
    uint32_t* ids = stack_ids;
    float* ests = stack_ests;
    if (n_rr > 1024) {
        heap_ids.resize(static_cast<size_t>(n_rr));
        heap_ests.resize(static_cast<size_t>(n_rr));
        ids = heap_ids.data();
        ests = heap_ests.data();
    }
    for (int r = 0; r < n_rr; ++r) {
        ids[r] = BeamPool::rawid(lp.ids_[r]);
        ests[r] = lp.dists_[r];
    }

    SearchResult stack_heap[256];
    std::vector<SearchResult> dyn_heap;
    SearchResult* heap_ptr = stack_heap;
    if (k_cap > 256) {
        dyn_heap.resize(static_cast<size_t>(k_cap));
        heap_ptr = dyn_heap.data();
    }
    int heap_n = 0;
    float kth = std::numeric_limits<float>::infinity();

    auto push_topk = [&](uint32_t rid, float d, float est) __attribute__((always_inline)) {
        if (heap_n < k) {
            heap_ptr[heap_n++] = SearchResult{rid, d, est};
            if (heap_n == k) {
                std::make_heap(heap_ptr, heap_ptr + k, max_cmp);
                kth = heap_ptr[0].distance;
            }
        } else if (d < kth) {
            std::pop_heap(heap_ptr, heap_ptr + k, max_cmp);
            heap_ptr[k - 1] = SearchResult{rid, d, est};
            std::push_heap(heap_ptr, heap_ptr + k, max_cmp);
            kth = heap_ptr[0].distance;
        }
    };

    const size_t row_bytes = D * sizeof(uint16_t);
    auto pf_row = [&](uint32_t pid) __attribute__((always_inline)) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(raw_flat + static_cast<size_t>(pid) * D);
        const uintptr_t mis = reinterpret_cast<uintptr_t>(p) & 63u;
        const int ncl = std::min(16, static_cast<int>((mis + row_bytes + 63u) / 64u));
        const uint8_t* base = p - mis;
        const int n_l1 = std::min(8, ncl);
        for (int cl = 0; cl < n_l1; ++cl) af_pf_t0(base + static_cast<size_t>(cl) * 64u);
        for (int cl = n_l1; cl < ncl; ++cl) af_pf_t1(base + static_cast<size_t>(cl) * 64u);
    };

    // l2_sq_f32_fp16_early_exit only checks at i + 256 < D, so D <= 256 runs faster via 8x batching.
    const bool use_ee = (!is_inner_product && D > 256);
    const int k_init = use_ee ? std::min(n_rr, (k + 7) & ~7) : n_rr;

    const int init_pf = std::min(n_rr, 16);
    for (int p = 0; p < init_pf; ++p) pf_row(ids[p]);

    int r = 0;
    for (; r + 8 <= k_init; r += 8) {
        for (int p = r + 16; p < r + 24 && p < n_rr; ++p) pf_row(ids[p]);
        float d8[8];
        eval_fp16_metric_8x(
            q_work, raw_flat + static_cast<size_t>(ids[r]) * D, raw_flat + static_cast<size_t>(ids[r + 1]) * D,
            raw_flat + static_cast<size_t>(ids[r + 2]) * D, raw_flat + static_cast<size_t>(ids[r + 3]) * D,
            raw_flat + static_cast<size_t>(ids[r + 4]) * D, raw_flat + static_cast<size_t>(ids[r + 5]) * D,
            raw_flat + static_cast<size_t>(ids[r + 6]) * D, raw_flat + static_cast<size_t>(ids[r + 7]) * D, D_i,
            is_angular, is_inner_product, d8);
        for (int b = 0; b < 8; ++b) push_topk(ids[r + b], d8[b], ests[r + b]);
    }
    for (; r + 4 <= k_init; r += 4) {
        float d4[4];
        eval_fp16_metric_4x(q_work, raw_flat + static_cast<size_t>(ids[r]) * D,
                            raw_flat + static_cast<size_t>(ids[r + 1]) * D,
                            raw_flat + static_cast<size_t>(ids[r + 2]) * D,
                            raw_flat + static_cast<size_t>(ids[r + 3]) * D, D_i, is_angular, is_inner_product, d4);
        for (int b = 0; b < 4; ++b) push_topk(ids[r + b], d4[b], ests[r + b]);
    }
    for (; r < k_init; ++r) {
        const uint16_t* row = raw_flat + static_cast<size_t>(ids[r]) * D;
        const float d = eval_fp16_metric(q_work, row, D_i, is_angular, is_inner_product);
        push_topk(ids[r], d, ests[r]);
    }

    if (use_ee && heap_n >= k && r < n_rr) {
        for (int pf = 0; pf < 6 && r + pf < n_rr; ++pf) pf_row(ids[r + pf]);
        for (; r < n_rr; ++r) {
            if (r + 6 < n_rr) pf_row(ids[r + 6]);
            const uint32_t rid = ids[r];
            const uint16_t* row = raw_flat + static_cast<size_t>(rid) * D;
            // Angular uses +0.008f safety margin matching IndexRerank.cpp:199 to absorb FP16 norm rounding.
            const float ee_thr = is_angular ? (kth + 0.008f) : kth;
            const float d_ee = l2_sq_f32_fp16_early_exit(q_work, row, D_i, ee_thr);
            if (d_ee == std::numeric_limits<float>::max()) {
                ++early_exits;
                continue;
            }
            const float d = is_angular ? eval_fp16_metric(q_work, row, D_i, true, false) : d_ee;
            push_topk(rid, d, ests[r]);
        }
    }

    std::sort(heap_ptr, heap_ptr + heap_n, max_cmp);
    out.assign(heap_ptr, heap_ptr + heap_n);
}

} // namespace ArcFlare::rabitq
