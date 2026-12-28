// include/arcflare/KMeansCentering.hpp
// Coarse quantizer for ArcFlare multi-tier indexing.
//
// Trains a flat K-means on SRHT-rotated vectors, then provides:
//   nearest_public()  — single nearest centroid (used for beam entry-point seeding)
//   nearest_2level()  — top-n_probe centroids via a 2-level hierarchical search
//   buildCoarseQuantizer() — lazily builds the 2-level structure
//
// 2-level search: clusters sqrt(K) super-centroids over the K centroids (8 iterations).
// At query time: probe P closest super-centroids, then linear-scan all their member centroids.
// This reduces worst-case cost from O(K) to O(sqrt(K)) when K is large.
//
// fp16 centroid cache (nearest_fp16): centroids stored as fp16 for 2× memory reduction;
// F16C hardware converts to float during the distance scan.
#pragma once
#include <cstdint>
#include <cmath>
#include <vector>
#include <random>
#include <limits>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <mutex>
#include <numeric>
#include <utility>
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__AVX__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/AlignedAlloc.hpp"

namespace ArcFlare {

// Default cluster count heuristic: one cluster per ~1000 vectors, clamped to [256, 4,000,000].
inline uint32_t select_k(uint64_t N) {
    uint64_t k = N / 1000;
    if (k < 256) k = 256;
    if (k > 4000000) k = 4000000;
    return (uint32_t)k;
}

class KMeansCentering {
public:
    KMeansCentering(uint32_t K, int D, uint64_t seed) : K_(K), D_(D), seed_(seed) {
        centroids_.resize((size_t)K * D, 0.f);
    }

    static inline __attribute__((always_inline)) void accum_vec(float* __restrict c, const float* __restrict v,
                                                                int D) noexcept {
#if defined(__AVX512F__)
        int d = 0;
        for (; d + 16 <= D; d += 16)
            _mm512_storeu_ps(c + d, _mm512_add_ps(_mm512_loadu_ps(c + d), _mm512_loadu_ps(v + d)));
        for (; d + 8 <= D; d += 8)
            _mm256_storeu_ps(c + d, _mm256_add_ps(_mm256_loadu_ps(c + d), _mm256_loadu_ps(v + d)));
        for (; d + 4 <= D; d += 4) _mm_storeu_ps(c + d, _mm_add_ps(_mm_loadu_ps(c + d), _mm_loadu_ps(v + d)));
        for (; d < D; ++d) c[d] += v[d];
#elif defined(__AVX2__)
        int d = 0;
        for (; d + 8 <= D; d += 8)
            _mm256_storeu_ps(c + d, _mm256_add_ps(_mm256_loadu_ps(c + d), _mm256_loadu_ps(v + d)));
        for (; d + 4 <= D; d += 4) _mm_storeu_ps(c + d, _mm_add_ps(_mm_loadu_ps(c + d), _mm_loadu_ps(v + d)));
        for (; d < D; ++d) c[d] += v[d];
#else
        for (int d = 0; d < D; ++d) c[d] += v[d];
#endif
    }

    static inline __attribute__((always_inline)) void scale_vec(float* __restrict c, float s, int D) noexcept {
#if defined(__AVX512F__)
        const __m512 vs = _mm512_set1_ps(s);
        int d = 0;
        for (; d + 16 <= D; d += 16) _mm512_storeu_ps(c + d, _mm512_mul_ps(_mm512_loadu_ps(c + d), vs));
        const __m256 vs8 = _mm256_set1_ps(s);
        for (; d + 8 <= D; d += 8) _mm256_storeu_ps(c + d, _mm256_mul_ps(_mm256_loadu_ps(c + d), vs8));
        const __m128 vs4 = _mm_set1_ps(s);
        for (; d + 4 <= D; d += 4) _mm_storeu_ps(c + d, _mm_mul_ps(_mm_loadu_ps(c + d), vs4));
        for (; d < D; ++d) c[d] *= s;
#elif defined(__AVX2__)
        const __m256 vs8 = _mm256_set1_ps(s);
        int d = 0;
        for (; d + 8 <= D; d += 8) _mm256_storeu_ps(c + d, _mm256_mul_ps(_mm256_loadu_ps(c + d), vs8));
        const __m128 vs4 = _mm_set1_ps(s);
        for (; d + 4 <= D; d += 4) _mm_storeu_ps(c + d, _mm_mul_ps(_mm_loadu_ps(c + d), vs4));
        for (; d < D; ++d) c[d] *= s;
#else
        for (int d = 0; d < D; ++d) c[d] *= s;
#endif
    }

    // Lloyd's algorithm: random init (uniform sample), then iterate assign/update until
    // convergence or max_iter. Sub-samples max_train_pts points when N is large to keep
    // training time bounded; Fisher–Yates shuffle for unbiased selection.
    void train(const float* data, size_t N, size_t max_train_pts = 262144, int max_iter = 25, bool spherical = false,
               float balance_alpha = 0.0f) {
        if (!data || N == 0 || max_train_pts == 0 || K_ == 0 || D_ <= 0) {
            std::fill(centroids_.begin(), centroids_.end(), 0.f);
            return;
        }
        size_t n = std::min(N, max_train_pts);
        std::vector<size_t> idx(N);
        std::iota(idx.begin(), idx.end(), 0);
        if (n < N) {
            std::mt19937_64 rng(seed_);
            for (size_t i = 0; i < n; ++i) {
                size_t j = i + (rng() % (N - i));
                std::swap(idx[i], idx[j]);
            }
            idx.resize(n);
        }

        std::mt19937_64 rng2(seed_ ^ 0xDEADBEEF);
        std::uniform_int_distribution<size_t> unif(0, n - 1);
        for (uint32_t k = 0; k < K_; ++k) {
            size_t src = idx[unif(rng2)];
            memcpy(centroids_.data() + k * D_, data + src * D_, D_ * sizeof(float));
        }

        std::vector<uint32_t> assignments(n, 0);
        std::vector<float> new_centroids((size_t)K_ * D_);
        std::vector<uint32_t> counts(K_);
        const size_t K_pad = ((static_cast<size_t>(K_) + kPanelK - 1) / kPanelK) * kPanelK;
        std::vector<float, AlignedAlloc<float, 64>> c_eff_pad(K_pad, std::numeric_limits<float>::max());
        std::vector<float, AlignedAlloc<float, 64>> C_packed(static_cast<size_t>(D_) * K_pad, 0.0f);
        float* c_eff = c_eff_pad.data();
        std::vector<float> bal_pen((balance_alpha > 0.0f) ? K_ : 0, 0.0f);
#ifdef _OPENMP
        std::vector<std::vector<float>> tl_cents;
        std::vector<std::vector<uint32_t>> tl_cnts;
#endif

        for (int iter = 0; iter < max_iter; ++iter) {
            const float* pen_ptr = nullptr;
            if (balance_alpha > 0.0f && iter >= 1) {
                const float avg_cnt = static_cast<float>(n) / static_cast<float>(K_);
                for (uint32_t k = 0; k < K_; ++k)
                    bal_pen[k] = balance_alpha * (static_cast<float>(counts[k]) / avg_cnt - 1.0f);
                pen_ptr = bal_pen.data();
            }

            packCentroids(pen_ptr, c_eff, C_packed.data());

            int any_changed = 0;
            assignBlocked(data, idx.data(), n, c_eff, C_packed.data(), assignments.data(),
                          (iter > 0) ? &any_changed : nullptr);
            if (!any_changed && iter > 0) break;

            std::fill(new_centroids.begin(), new_centroids.end(), 0.f);
            std::fill(counts.begin(), counts.end(), 0u);
            auto accum_vec = [&](float* __restrict c, const float* __restrict v)
                                 __attribute__((always_inline)) { KMeansCentering::accum_vec(c, v, D_); };
#ifdef _OPENMP
            const int nt_m = std::min(omp_get_max_threads(), 16);
            if (n >= 4096 && static_cast<size_t>(nt_m) * K_ * D_ <= (16ULL << 20)) {
                if (tl_cents.size() != static_cast<size_t>(nt_m)) {
                    tl_cents.resize(static_cast<size_t>(nt_m));
                    tl_cnts.resize(static_cast<size_t>(nt_m));
                    for (int t = 0; t < nt_m; ++t) {
                        tl_cents[static_cast<size_t>(t)].resize(static_cast<size_t>(K_) * D_);
                        tl_cnts[static_cast<size_t>(t)].resize(K_);
                    }
                }
#pragma omp parallel num_threads(nt_m)
                {
                    const int tid = omp_get_thread_num();
                    auto& lc = tl_cents[static_cast<size_t>(tid)];
                    auto& lk = tl_cnts[static_cast<size_t>(tid)];
                    std::fill(lc.begin(), lc.end(), 0.f);
                    std::fill(lk.begin(), lk.end(), 0u);
#pragma omp for schedule(static) nowait
                    for (size_t i = 0; i < n; ++i) {
                        const uint32_t k = assignments[i];
                        accum_vec(lc.data() + static_cast<size_t>(k) * D_, data + idx[i] * D_);
                        ++lk[k];
                    }
                }
#pragma omp parallel for schedule(static) if (K_ >= 64)
                for (uint32_t k = 0; k < K_; ++k) {
                    uint32_t tot_cnt = 0;
                    float* dst = new_centroids.data() + static_cast<size_t>(k) * D_;
                    for (int t = 0; t < nt_m; ++t) {
                        const uint32_t tc = tl_cnts[static_cast<size_t>(t)][k];
                        if (tc > 0) {
                            tot_cnt += tc;
                            accum_vec(dst, tl_cents[static_cast<size_t>(t)].data() + static_cast<size_t>(k) * D_);
                        }
                    }
                    counts[k] = tot_cnt;
                }
            } else
#endif
            {
                for (size_t i = 0; i < n; ++i) {
                    const uint32_t k = assignments[i];
                    accum_vec(new_centroids.data() + static_cast<size_t>(k) * D_, data + idx[i] * D_);
                    ++counts[k];
                }
            }
            auto scale_vec = [&](float* __restrict c, float s)
                                 __attribute__((always_inline)) { KMeansCentering::scale_vec(c, s, D_); };
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (K_ >= 128)
#endif
            for (uint32_t k = 0; k < K_; ++k) {
                float* c = new_centroids.data() + k * D_;
                if (counts[k] == 0) {
                    const size_t src =
                        idx[(static_cast<size_t>(iter) * 1315423911u + static_cast<size_t>(k) * 2654435761u) % n];
                    memcpy(c, data + src * D_, static_cast<size_t>(D_) * sizeof(float));
                } else {
                    scale_vec(c, 1.f / counts[k]);
                }
                if (spherical) {
                    const float n2 = norm_sq_f32(c, static_cast<size_t>(D_));
                    if (n2 > 1e-12f) {
                        scale_vec(c, 1.f / std::sqrt(n2));
                    }
                }
            }
            centroids_.swap(new_centroids);
        }
    }

    // Assign each of the N vectors to its nearest centroid and write the cluster ID into ids[].
    void assign(const float* data, size_t N, uint32_t* ids) const {
        if (N == 0 || K_ == 0 || D_ <= 0) return;
        if (N >= 256 && K_ >= 16) {
            const size_t K_pad = ((static_cast<size_t>(K_) + kPanelK - 1) / kPanelK) * kPanelK;
            std::vector<float, AlignedAlloc<float, 64>> c_eff_pad(K_pad, std::numeric_limits<float>::max());
            std::vector<float, AlignedAlloc<float, 64>> C_packed(static_cast<size_t>(D_) * K_pad, 0.0f);
            packCentroids(nullptr, c_eff_pad.data(), C_packed.data());
            assignBlocked(data, nullptr, N, c_eff_pad.data(), C_packed.data(), ids, nullptr);
            return;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 1024)
#endif
        for (size_t i = 0; i < N; ++i) ids[i] = nearest(data + i * D_);
    }

    // Compute out = x - centroid[id].
    // AVX-512F: 2x-unrolled 32 floats/iter (vs 8 for AVX2) when D%16==0.
    // AVX2 fallback for D%8==0; scalar otherwise.
    void get_residual(const float* x, uint32_t id, float* out) const {
        const float* c = centroids_.data() + id * D_;
#if defined(__AVX512F__)
        if (D_ % 16 == 0) {
            int d = 0;
            for (; d + 32 <= D_; d += 32) {
                _mm512_storeu_ps(out + d, _mm512_sub_ps(_mm512_loadu_ps(x + d), _mm512_loadu_ps(c + d)));
                _mm512_storeu_ps(out + d + 16, _mm512_sub_ps(_mm512_loadu_ps(x + d + 16), _mm512_loadu_ps(c + d + 16)));
            }
            if (d < D_) _mm512_storeu_ps(out + d, _mm512_sub_ps(_mm512_loadu_ps(x + d), _mm512_loadu_ps(c + d)));
            return;
        }
#endif
#if defined(__AVX2__)
        if (D_ % 8 == 0) {
            for (int d = 0; d < D_; d += 8)
                _mm256_storeu_ps(out + d, _mm256_sub_ps(_mm256_loadu_ps(x + d), _mm256_loadu_ps(c + d)));
            return;
        }
#endif
        for (int d = 0; d < D_; ++d) out[d] = x[d] - c[d];
    }

    const float* centroid(uint32_t id) const { return centroids_.data() + id * D_; }

    // Return the nearest centroid index. Public-facing wrapper used for beam seeding.
    uint32_t nearest_public(const float* x) const { return nearest(x); }

    template <bool IS_IP> uint32_t nearest_fp16_impl(const float* x) const {
        std::call_once(once_fp16_, [this] { build_fp16_cache(); });
        float best_dist = std::numeric_limits<float>::max();
        uint32_t best = 0;
        const uint16_t* cp = centroids_fp16_.data();
        constexpr int PFAH = 24;
        uint32_t k = 0;
        for (; k + 4 <= K_; k += 4) {
            for (int pf = 0; pf < 4; ++pf) {
                uint32_t nxt = k + 4 + (uint32_t)pf + PFAH;
                if (nxt < K_) __builtin_prefetch(cp + (size_t)nxt * D_, 0, 1);
            }
            float d4[4];
            if constexpr (IS_IP) {
                ip_f32_fp16_4x(x, cp + (size_t)k * D_, cp + (size_t)(k + 1) * D_, cp + (size_t)(k + 2) * D_,
                               cp + (size_t)(k + 3) * D_, D_, d4);
            } else {
                l2_sq_f32_fp16_4x(x, cp + (size_t)k * D_, cp + (size_t)(k + 1) * D_, cp + (size_t)(k + 2) * D_,
                                  cp + (size_t)(k + 3) * D_, D_, d4);
            }
            for (int b = 0; b < 4; ++b) {
                const float d = IS_IP ? -d4[b] : d4[b];
                if (d < best_dist) {
                    best_dist = d;
                    best = k + (uint32_t)b;
                }
            }
        }
        for (; k < K_; ++k) {
            if (k + PFAH < K_) __builtin_prefetch(cp + (size_t)(k + PFAH) * D_, 0, 1);
            const float d =
                IS_IP ? -ip_f32_fp16(x, cp + (size_t)k * D_, D_) : l2_sq_f32_fp16(x, cp + (size_t)k * D_, D_);
            if (d < best_dist) {
                best_dist = d;
                best = k;
            }
        }
        return best;
    }

    uint32_t nearest_fp16(const float* x) const { return nearest_fp16_impl<false>(x); }
    uint32_t nearest_ip_fp16(const float* x) const { return nearest_fp16_impl<true>(x); }

    static void quantize_query_u8_to(const float* __restrict x, int D, int Ds, float& q_step, float& q_min,
                                     uint8_t* __restrict u_q) {
        float qmin = x[0], qmax = x[0];
        int d = 0;
#if defined(__AVX512F__)
        if (D >= 16) {
            __m512 vmin = _mm512_loadu_ps(x);
            __m512 vmax = vmin;
            for (d = 16; d + 16 <= D; d += 16) {
                const __m512 v = _mm512_loadu_ps(x + d);
                vmin = _mm512_min_ps(vmin, v);
                vmax = _mm512_max_ps(vmax, v);
            }
            qmin = _mm512_reduce_min_ps(vmin);
            qmax = _mm512_reduce_max_ps(vmax);
        }
#elif defined(__AVX2__)
        if (D >= 8) {
            __m256 vmin = _mm256_loadu_ps(x);
            __m256 vmax = vmin;
            for (d = 8; d + 8 <= D; d += 8) {
                const __m256 v = _mm256_loadu_ps(x + d);
                vmin = _mm256_min_ps(vmin, v);
                vmax = _mm256_max_ps(vmax, v);
            }
            __m128 mn = _mm_min_ps(_mm256_castps256_ps128(vmin), _mm256_extractf128_ps(vmin, 1));
            mn = _mm_min_ps(mn, _mm_movehl_ps(mn, mn));
            mn = _mm_min_ss(mn, _mm_shuffle_ps(mn, mn, 1));
            __m128 mx = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            mx = _mm_max_ps(mx, _mm_movehl_ps(mx, mx));
            mx = _mm_max_ss(mx, _mm_shuffle_ps(mx, mx, 1));
            qmin = _mm_cvtss_f32(mn);
            qmax = _mm_cvtss_f32(mx);
        }
#endif
        for (; d < D; ++d) {
            if (x[d] < qmin) qmin = x[d];
            if (x[d] > qmax) qmax = x[d];
        }
        q_min = qmin;
        q_step = (qmax - qmin > 1e-12f) ? ((qmax - qmin) / 127.0f) : 1.0f;
        const float q_inv = 1.0f / q_step;
        d = 0;
#if defined(__AVX512F__)
        {
            const __m512 vqmin = _mm512_set1_ps(qmin);
            const __m512 vqinv = _mm512_set1_ps(q_inv);
            const __m512 vhalf = _mm512_set1_ps(0.5f);
            const __m512i vzero = _mm512_setzero_si512();
            const __m512i v127 = _mm512_set1_epi32(127);
            for (; d + 16 <= D; d += 16) {
                const __m512 vf = _mm512_fmadd_ps(_mm512_sub_ps(_mm512_loadu_ps(x + d), vqmin), vqinv, vhalf);
                const __m512i vi = _mm512_min_epi32(v127, _mm512_max_epi32(vzero, _mm512_cvttps_epi32(vf)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(u_q + d), _mm512_cvtepi32_epi8(vi));
            }
        }
#elif defined(__AVX2__)
        {
            const __m256 vqmin = _mm256_set1_ps(qmin);
            const __m256 vqinv = _mm256_set1_ps(q_inv);
            const __m256 vhalf = _mm256_set1_ps(0.5f);
            const __m256i vzero = _mm256_setzero_si256();
            const __m256i v127 = _mm256_set1_epi32(127);
            for (; d + 16 <= D; d += 16) {
                const __m256 f0 =
                    _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + d), vqmin), vqinv), vhalf);
                const __m256 f1 =
                    _mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + d + 8), vqmin), vqinv), vhalf);
                const __m256i i0 = _mm256_min_epi32(v127, _mm256_max_epi32(vzero, _mm256_cvttps_epi32(f0)));
                const __m256i i1 = _mm256_min_epi32(v127, _mm256_max_epi32(vzero, _mm256_cvttps_epi32(f1)));
                const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
                const __m256i p8 = _mm256_packus_epi16(p16, p16);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(u_q + d),
                                 _mm256_castsi256_si128(_mm256_permute4x64_epi64(p8, 0xD8)));
            }
        }
#endif
        for (; d < D; ++d) {
            int v = static_cast<int>((x[d] - qmin) * q_inv + 0.5f);
            u_q[d] = static_cast<uint8_t>(v < 0 ? 0 : (v > 127 ? 127 : v));
        }
        for (int p = D; p < Ds; ++p) u_q[p] = 0;
    }

    static uint8_t* quantize_query_u8(const float* __restrict x, int D, int Ds, float& q_step, float& q_min) {
        static thread_local std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> tl_uq;
        if ((int)tl_uq.size() < Ds) tl_uq.resize(static_cast<size_t>(Ds), 0);
        quantize_query_u8_to(x, D, Ds, q_step, q_min, tl_uq.data());
        return tl_uq.data();
    }

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#define AF_KMC_DPBUSD_512(acc, qu, s8, ones512) _mm512_dpbusd_epi32((acc), (qu), (s8))
#elif defined(__AVX512BW__)
#define AF_KMC_DPBUSD_512(acc, qu, s8, ones512)                                                                        \
    _mm512_add_epi32((acc), _mm512_madd_epi16(_mm512_maddubs_epi16((qu), (s8)), (ones512)))
#endif

    // 4-way AVX-512VNNI / AVX-512BW / AVX2 SQ8 block scorer: computes L2^2 or -IP across `cnt` contiguous int8 rows.
    void score_sq8_block(const uint8_t* __restrict u_q, float q_step, float q_min, bool is_ip,
                         const int8_t* __restrict cbase, const float* __restrict csc, const float* __restrict cisum,
                         const float* __restrict cnorm, uint32_t cnt, float* __restrict out_d) const {
        const int Ds = D_sq8_;
        uint32_t k = 0;
#if defined(__AVX512BW__)
        const __m512i ones512 = _mm512_set1_epi16(1);
        (void)ones512;
        const __m256i ones = _mm256_set1_epi16(1);
        const __m128 vqstep = _mm_set1_ps(q_step);
        const __m128 vqmin = _mm_set1_ps(q_min);
        const __m128 vm2 = _mm_set1_ps(-2.0f);
        auto fold512 = [](__m512i v) __attribute__((always_inline)) -> __m256i {
            return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
        };
        auto store4 = [&](uint32_t kk, __m128 f0) __attribute__((always_inline)) {
#if defined(__FMA__)
            __m128 ip0 = _mm_fmadd_ps(_mm_mul_ps(vqstep, _mm_loadu_ps(csc + kk)), f0,
                                      _mm_mul_ps(vqmin, _mm_loadu_ps(cisum + kk)));
            __m128 d0 = is_ip ? _mm_sub_ps(_mm_setzero_ps(), ip0) : _mm_fmadd_ps(vm2, ip0, _mm_loadu_ps(cnorm + kk));
#else
            __m128 ip0 = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(vqstep, _mm_loadu_ps(csc + kk)), f0),
                                    _mm_mul_ps(vqmin, _mm_loadu_ps(cisum + kk)));
            __m128 d0 =
                is_ip ? _mm_sub_ps(_mm_setzero_ps(), ip0) : _mm_add_ps(_mm_mul_ps(vm2, ip0), _mm_loadu_ps(cnorm + kk));
#endif
            _mm_storeu_ps(out_d + kk, d0);
        };
        for (; k + 8 <= cnt; k += 8) {
            if (k + 24 < cnt) {
                for (int pf = 0; pf < 8; ++pf) __builtin_prefetch(cbase + static_cast<size_t>(k + 16 + pf) * Ds, 0, 1);
            }
            const int8_t* p0 = cbase + static_cast<size_t>(k) * Ds;
            const int8_t* p1 = cbase + static_cast<size_t>(k + 1) * Ds;
            const int8_t* p2 = cbase + static_cast<size_t>(k + 2) * Ds;
            const int8_t* p3 = cbase + static_cast<size_t>(k + 3) * Ds;
            const int8_t* p4 = cbase + static_cast<size_t>(k + 4) * Ds;
            const int8_t* p5 = cbase + static_cast<size_t>(k + 5) * Ds;
            const int8_t* p6 = cbase + static_cast<size_t>(k + 6) * Ds;
            const int8_t* p7 = cbase + static_cast<size_t>(k + 7) * Ds;
            __m512i z0 = _mm512_setzero_si512(), z1 = _mm512_setzero_si512();
            __m512i z2 = _mm512_setzero_si512(), z3 = _mm512_setzero_si512();
            __m512i z4 = _mm512_setzero_si512(), z5 = _mm512_setzero_si512();
            __m512i z6 = _mm512_setzero_si512(), z7 = _mm512_setzero_si512();
            int d = 0;
            for (; d + 64 <= Ds; d += 64) {
                const __m512i qu = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q + d));
                z0 = AF_KMC_DPBUSD_512(z0, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p0 + d)), ones512);
                z1 = AF_KMC_DPBUSD_512(z1, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p1 + d)), ones512);
                z2 = AF_KMC_DPBUSD_512(z2, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p2 + d)), ones512);
                z3 = AF_KMC_DPBUSD_512(z3, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p3 + d)), ones512);
                z4 = AF_KMC_DPBUSD_512(z4, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p4 + d)), ones512);
                z5 = AF_KMC_DPBUSD_512(z5, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p5 + d)), ones512);
                z6 = AF_KMC_DPBUSD_512(z6, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p6 + d)), ones512);
                z7 = AF_KMC_DPBUSD_512(z7, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p7 + d)), ones512);
            }
            __m256i a0 = fold512(z0), a1 = fold512(z1), a2 = fold512(z2), a3 = fold512(z3);
            __m256i a4 = fold512(z4), a5 = fold512(z5), a6 = fold512(z6), a7 = fold512(z7);
            if (d + 32 <= Ds) {
                const __m256i qu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q + d));
                a0 = _mm256_add_epi32(
                    a0,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + d))), ones));
                a1 = _mm256_add_epi32(
                    a1,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + d))), ones));
                a2 = _mm256_add_epi32(
                    a2,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + d))), ones));
                a3 = _mm256_add_epi32(
                    a3,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + d))), ones));
                a4 = _mm256_add_epi32(
                    a4,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p4 + d))), ones));
                a5 = _mm256_add_epi32(
                    a5,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p5 + d))), ones));
                a6 = _mm256_add_epi32(
                    a6,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p6 + d))), ones));
                a7 = _mm256_add_epi32(
                    a7,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p7 + d))), ones));
            }
            const __m128 f0 = _mm_cvtepi32_ps(hsum4_i32_avx2_vec(a0, a1, a2, a3));
            const __m128 f1 = _mm_cvtepi32_ps(hsum4_i32_avx2_vec(a4, a5, a6, a7));
            store4(k, f0);
            store4(k + 4, f1);
        }
        for (; k + 4 <= cnt; k += 4) {
            if (k + 16 < cnt) {
                for (int pf = 0; pf < 4; ++pf) __builtin_prefetch(cbase + static_cast<size_t>(k + 12 + pf) * Ds, 0, 1);
            }
            const int8_t* p0 = cbase + static_cast<size_t>(k) * Ds;
            const int8_t* p1 = cbase + static_cast<size_t>(k + 1) * Ds;
            const int8_t* p2 = cbase + static_cast<size_t>(k + 2) * Ds;
            const int8_t* p3 = cbase + static_cast<size_t>(k + 3) * Ds;
            __m512i z0 = _mm512_setzero_si512(), z1 = _mm512_setzero_si512();
            __m512i z2 = _mm512_setzero_si512(), z3 = _mm512_setzero_si512();
            int d = 0;
            for (; d + 64 <= Ds; d += 64) {
                const __m512i qu = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q + d));
                z0 = AF_KMC_DPBUSD_512(z0, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p0 + d)), ones512);
                z1 = AF_KMC_DPBUSD_512(z1, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p1 + d)), ones512);
                z2 = AF_KMC_DPBUSD_512(z2, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p2 + d)), ones512);
                z3 = AF_KMC_DPBUSD_512(z3, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p3 + d)), ones512);
            }
            __m256i a0 = fold512(z0), a1 = fold512(z1), a2 = fold512(z2), a3 = fold512(z3);
            if (d + 32 <= Ds) {
                const __m256i qu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q + d));
                a0 = _mm256_add_epi32(
                    a0,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + d))), ones));
                a1 = _mm256_add_epi32(
                    a1,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + d))), ones));
                a2 = _mm256_add_epi32(
                    a2,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + d))), ones));
                a3 = _mm256_add_epi32(
                    a3,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + d))), ones));
            }
            store4(k, _mm_cvtepi32_ps(hsum4_i32_avx2_vec(a0, a1, a2, a3)));
        }
#elif defined(__AVX2__)
        const __m256i ones = _mm256_set1_epi16(1);
        const __m128 vqstep = _mm_set1_ps(q_step);
        const __m128 vqmin = _mm_set1_ps(q_min);
        const __m128 vm2 = _mm_set1_ps(-2.0f);
        auto store4 = [&](uint32_t kk, __m128 f0) __attribute__((always_inline)) {
#if defined(__FMA__)
            __m128 ip0 = _mm_fmadd_ps(_mm_mul_ps(vqstep, _mm_loadu_ps(csc + kk)), f0,
                                      _mm_mul_ps(vqmin, _mm_loadu_ps(cisum + kk)));
            __m128 d0 = is_ip ? _mm_sub_ps(_mm_setzero_ps(), ip0) : _mm_fmadd_ps(vm2, ip0, _mm_loadu_ps(cnorm + kk));
#else
            __m128 ip0 = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(vqstep, _mm_loadu_ps(csc + kk)), f0),
                                    _mm_mul_ps(vqmin, _mm_loadu_ps(cisum + kk)));
            __m128 d0 =
                is_ip ? _mm_sub_ps(_mm_setzero_ps(), ip0) : _mm_add_ps(_mm_mul_ps(vm2, ip0), _mm_loadu_ps(cnorm + kk));
#endif
            _mm_storeu_ps(out_d + kk, d0);
        };
        for (; k + 8 <= cnt; k += 8) {
            if (k + 16 < cnt) {
                for (int pf = 0; pf < 8; ++pf) __builtin_prefetch(cbase + static_cast<size_t>(k + 8 + pf) * Ds, 0, 1);
            }
            const int8_t* p0 = cbase + static_cast<size_t>(k) * Ds;
            const int8_t* p1 = cbase + static_cast<size_t>(k + 1) * Ds;
            const int8_t* p2 = cbase + static_cast<size_t>(k + 2) * Ds;
            const int8_t* p3 = cbase + static_cast<size_t>(k + 3) * Ds;
            const int8_t* p4 = cbase + static_cast<size_t>(k + 4) * Ds;
            const int8_t* p5 = cbase + static_cast<size_t>(k + 5) * Ds;
            const int8_t* p6 = cbase + static_cast<size_t>(k + 6) * Ds;
            const int8_t* p7 = cbase + static_cast<size_t>(k + 7) * Ds;
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
            __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
            for (int d = 0; d < Ds; d += 32) {
                const __m256i qu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q + d));
                a0 = _mm256_add_epi32(
                    a0,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + d))), ones));
                a1 = _mm256_add_epi32(
                    a1,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + d))), ones));
                a2 = _mm256_add_epi32(
                    a2,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + d))), ones));
                a3 = _mm256_add_epi32(
                    a3,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + d))), ones));
                a4 = _mm256_add_epi32(
                    a4,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p4 + d))), ones));
                a5 = _mm256_add_epi32(
                    a5,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p5 + d))), ones));
                a6 = _mm256_add_epi32(
                    a6,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p6 + d))), ones));
                a7 = _mm256_add_epi32(
                    a7,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p7 + d))), ones));
            }
            store4(k, _mm_cvtepi32_ps(hsum4_i32_avx2_vec(a0, a1, a2, a3)));
            store4(k + 4, _mm_cvtepi32_ps(hsum4_i32_avx2_vec(a4, a5, a6, a7)));
        }
        for (; k + 4 <= cnt; k += 4) {
            const int8_t* p0 = cbase + static_cast<size_t>(k) * Ds;
            const int8_t* p1 = cbase + static_cast<size_t>(k + 1) * Ds;
            const int8_t* p2 = cbase + static_cast<size_t>(k + 2) * Ds;
            const int8_t* p3 = cbase + static_cast<size_t>(k + 3) * Ds;
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            for (int d = 0; d < Ds; d += 32) {
                const __m256i qu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q + d));
                a0 = _mm256_add_epi32(
                    a0,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + d))), ones));
                a1 = _mm256_add_epi32(
                    a1,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + d))), ones));
                a2 = _mm256_add_epi32(
                    a2,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + d))), ones));
                a3 = _mm256_add_epi32(
                    a3,
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + d))), ones));
            }
            store4(k, _mm_cvtepi32_ps(hsum4_i32_avx2_vec(a0, a1, a2, a3)));
        }
#endif
        for (; k < cnt; ++k) {
            const int8_t* ck = cbase + static_cast<size_t>(k) * Ds;
            int32_t dot = 0;
            for (int d = 0; d < D_; ++d) dot += static_cast<int32_t>(u_q[d]) * static_cast<int32_t>(ck[d]);
            float ip = q_step * csc[k] * static_cast<float>(dot) + q_min * cisum[k];
            out_d[k] = is_ip ? -ip : (cnorm[k] - 2.0f * ip);
        }
    }

    // Flat 4-way AVX2 SQ8 coarse scoring across all K_ centroids (no heap inside loop).
    void score_all_sq8(const float* x, bool is_ip, std::vector<std::pair<float, uint32_t>>& scores) const {
        std::call_once(once_sq8_, [this] { build_sq8_cache(); });
        float q_step = 1.0f, q_min = 0.0f;
        const uint8_t* u_q = quantize_query_u8(x, D_, D_sq8_, q_step, q_min);
        static thread_local std::vector<float> tl_d;
        tl_d.resize(K_);
        score_sq8_block(u_q, q_step, q_min, is_ip, centroids_sq8_.data(), centroids_sq8_scale_.data(),
                        centroids_sq8_isum_.data(), centroids_sq8_normsq_.data(), K_, tl_d.data());
        scores.resize(K_);
        auto* sp = scores.data();
        for (uint32_t k = 0; k < K_; ++k) sp[k] = {tl_d[k], k};
    }

    // Pure SQ8 coarse top-n routing without fp16 rescore.
    int nearest_n_sq8(const float* x, int n, uint32_t* out, bool is_ip = false) const {
        if (n <= 0) return 0;
        const int K = static_cast<int>(K_);
        if (K < 256) {
            return is_ip ? nearest_n_ip_fp16(x, n, out, nullptr) : nearest_n_fp16(x, n, out, nullptr);
        }
        std::call_once(once_sq8_, [this] { build_sq8_cache(); });
        n = std::min(n, K);
        static thread_local std::vector<float> tl_d;
        tl_d.resize(K_);
        float q_step = 1.0f, q_min = 0.0f;
        const uint8_t* u_q = quantize_query_u8(x, D_, D_sq8_, q_step, q_min);
        score_sq8_block(u_q, q_step, q_min, is_ip, centroids_sq8_.data(), centroids_sq8_scale_.data(),
                        centroids_sq8_isum_.data(), centroids_sq8_normsq_.data(), K_, tl_d.data());
        select_top_n_fast(tl_d.data(), K, n, out, 32);
        return n;
    }

    static inline uint64_t pack_score_key(float d, uint32_t id) noexcept {
        if (d == 0.f) d = 0.f;
        const uint32_t u = std::bit_cast<uint32_t>(d);
        const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(u >> 31)) | 0x80000000u;
        return (static_cast<uint64_t>(u ^ mask) << 32) | static_cast<uint64_t>(id);
    }

    static inline void select_top_n_fast(const float* __restrict td, int K, int n, uint32_t* __restrict out,
                                         int sort_k) {
        static thread_local std::vector<uint64_t> tl_keys;
        tl_keys.clear();
        if (K >= 512 && K <= 65535 && n < K / 2) {
            float dmin = td[0], dmax = td[0];
            int k = 0;
#if defined(__AVX512F__)
            __m512 vmin5 = _mm512_set1_ps(td[0]), vmax5 = vmin5;
            for (; k + 16 <= K; k += 16) {
                const __m512 v = _mm512_loadu_ps(td + k);
                vmin5 = _mm512_min_ps(vmin5, v);
                vmax5 = _mm512_max_ps(vmax5, v);
            }
            dmin = _mm512_reduce_min_ps(vmin5);
            dmax = _mm512_reduce_max_ps(vmax5);
#elif defined(__AVX2__)
            __m256 vmin8 = _mm256_set1_ps(td[0]), vmax8 = vmin8;
            for (; k + 8 <= K; k += 8) {
                const __m256 v = _mm256_loadu_ps(td + k);
                vmin8 = _mm256_min_ps(vmin8, v);
                vmax8 = _mm256_max_ps(vmax8, v);
            }
            alignas(32) float mn8[8], mx8[8];
            _mm256_store_ps(mn8, vmin8);
            _mm256_store_ps(mx8, vmax8);
            for (int j = 0; j < 8; ++j) {
                if (mn8[j] < dmin) dmin = mn8[j];
                if (mx8[j] > dmax) dmax = mx8[j];
            }
#endif
            for (; k < K; ++k) {
                if (td[k] < dmin) dmin = td[k];
                if (td[k] > dmax) dmax = td[k];
            }
            const float range = dmax - dmin;
            if (range > 1e-12f) {
                const float inv_w = 127.0f / range;
                uint16_t b0[128] = {}, b1[128] = {}, b2[128] = {}, b3[128] = {};
                int hk = 0;
#if defined(__AVX512F__)
                const __m512 vdmin5 = _mm512_set1_ps(dmin);
                const __m512 vinvw5 = _mm512_set1_ps(inv_w);
                const __m512i vzero5 = _mm512_setzero_si512();
                const __m512i v127_5 = _mm512_set1_epi32(127);
                for (; hk + 16 <= K; hk += 16) {
                    const __m512 x = _mm512_loadu_ps(td + hk);
                    const __m512i bi = _mm512_min_epi32(
                        v127_5,
                        _mm512_max_epi32(vzero5, _mm512_cvttps_epi32(_mm512_mul_ps(_mm512_sub_ps(x, vdmin5), vinvw5))));
                    alignas(64) int idx16[16];
                    _mm512_store_si512(reinterpret_cast<void*>(idx16), bi);
                    for (int t = 0; t < 16; t += 4) {
                        ++b0[idx16[t]];
                        ++b1[idx16[t + 1]];
                        ++b2[idx16[t + 2]];
                        ++b3[idx16[t + 3]];
                    }
                }
#endif
#if defined(__AVX2__)
                const __m256 vdmin = _mm256_set1_ps(dmin);
                const __m256 vinvw = _mm256_set1_ps(inv_w);
                const __m256i vzero = _mm256_setzero_si256();
                const __m256i v127 = _mm256_set1_epi32(127);
                for (; hk + 8 <= K; hk += 8) {
                    const __m256 x = _mm256_loadu_ps(td + hk);
                    const __m256i bi = _mm256_min_epi32(
                        v127,
                        _mm256_max_epi32(vzero, _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(x, vdmin), vinvw))));
                    alignas(32) int idx8[8];
                    _mm256_store_si256(reinterpret_cast<__m256i*>(idx8), bi);
                    ++b0[idx8[0]];
                    ++b1[idx8[1]];
                    ++b2[idx8[2]];
                    ++b3[idx8[3]];
                    ++b0[idx8[4]];
                    ++b1[idx8[5]];
                    ++b2[idx8[6]];
                    ++b3[idx8[7]];
                }
#endif
                for (; hk < K; ++hk) {
                    int b = static_cast<int>((td[static_cast<size_t>(hk)] - dmin) * inv_w);
                    if (b < 0)
                        b = 0;
                    else if (b > 127)
                        b = 127;
                    ++b0[b];
                }
                int cum = 0, b_cut = 0;
                while (b_cut < 127) {
                    cum += static_cast<int>(b0[b_cut]) + static_cast<int>(b1[b_cut]) + static_cast<int>(b2[b_cut]) +
                           static_cast<int>(b3[b_cut]);
                    if (cum >= n) break;
                    ++b_cut;
                }
                const float thresh = dmin + static_cast<float>(b_cut + 1) * (range / 127.0f) + 1e-5f * range;
                if (static_cast<int>(tl_keys.capacity()) < cum + 32) tl_keys.reserve(static_cast<size_t>(cum + 32));
                uint32_t ek = 0;
#if defined(__AVX512F__)
                const __m512 vth5 = _mm512_set1_ps(thresh);
                for (; ek + 16 <= static_cast<uint32_t>(K); ek += 16) {
                    uint32_t m = static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(td + ek), vth5, _CMP_LE_OQ));
                    while (m) {
                        const uint32_t idx = static_cast<uint32_t>(__builtin_ctz(m));
                        m &= m - 1;
                        tl_keys.push_back(pack_score_key(td[ek + idx], ek + idx));
                    }
                }
#elif defined(__AVX2__)
                const __m256 vth8 = _mm256_set1_ps(thresh);
                for (; ek + 8 <= static_cast<uint32_t>(K); ek += 8) {
                    int m = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(td + ek), vth8, _CMP_LE_OQ));
                    while (m) {
                        const uint32_t idx = static_cast<uint32_t>(__builtin_ctz(m));
                        m &= m - 1;
                        tl_keys.push_back(pack_score_key(td[ek + idx], ek + idx));
                    }
                }
#endif
                for (; ek < static_cast<uint32_t>(K); ++ek) {
                    if (td[ek] <= thresh) tl_keys.push_back(pack_score_key(td[ek], ek));
                }
            }
        }
        if (static_cast<int>(tl_keys.size()) < n) {
            tl_keys.resize(static_cast<size_t>(K));
            auto* sp = tl_keys.data();
            for (uint32_t k = 0; k < static_cast<uint32_t>(K); ++k) sp[k] = pack_score_key(td[k], k);
        }
        if (n < static_cast<int>(tl_keys.size())) std::nth_element(tl_keys.begin(), tl_keys.begin() + n, tl_keys.end());
        const int s_k = std::min(n, sort_k);
        if (s_k > 1) std::partial_sort(tl_keys.begin(), tl_keys.begin() + s_k, tl_keys.begin() + n);
        for (int i = 0; i < n; ++i) out[i] = static_cast<uint32_t>(tl_keys[static_cast<size_t>(i)]);
    }

    // 4-query shared-centroid SQ8 block scorer: loads each centroid row once for 4 queries.
    void score_sq8_block_4q(const uint8_t* const u_q[4], const float q_step[4], const float q_min[4], bool is_ip,
                            const int8_t* __restrict cbase, const float* __restrict csc, const float* __restrict cisum,
                            const float* __restrict cnorm, uint32_t cnt, float* const out_d[4]) const {
        const int Ds = D_sq8_;
        uint32_t k = 0;
#if defined(__AVX512BW__) || defined(__AVX2__)
        const __m128 vqstep4 = _mm_loadu_ps(q_step);
        const __m128 vqmin4 = _mm_loadu_ps(q_min);
        const __m128 vm2 = _mm_set1_ps(-2.0f);
        auto store_row = [&](uint32_t kk, __m128i dot4) __attribute__((always_inline)) {
            const __m128 f4 = _mm_cvtepi32_ps(dot4);
            const __m128 ip4 =
                af_fmadd128(_mm_mul_ps(vqstep4, _mm_set1_ps(csc[kk])), f4, _mm_mul_ps(vqmin4, _mm_set1_ps(cisum[kk])));
            const __m128 d4 = is_ip ? _mm_sub_ps(_mm_setzero_ps(), ip4) : af_fmadd128(vm2, ip4, _mm_set1_ps(cnorm[kk]));
            alignas(16) float tmp[4];
            _mm_store_ps(tmp, d4);
            out_d[0][kk] = tmp[0];
            out_d[1][kk] = tmp[1];
            out_d[2][kk] = tmp[2];
            out_d[3][kk] = tmp[3];
        };
#endif
#if defined(__AVX512BW__)
        const __m512i ones512 = _mm512_set1_epi16(1);
        (void)ones512;
        for (; k + 4 <= cnt; k += 4) {
            if (k + 16 < cnt) {
                __builtin_prefetch(cbase + static_cast<size_t>(k + 12) * Ds, 0, 1);
                __builtin_prefetch(cbase + static_cast<size_t>(k + 13) * Ds, 0, 1);
                __builtin_prefetch(cbase + static_cast<size_t>(k + 14) * Ds, 0, 1);
                __builtin_prefetch(cbase + static_cast<size_t>(k + 15) * Ds, 0, 1);
            }
            const int8_t* p0 = cbase + static_cast<size_t>(k) * Ds;
            const int8_t* p1 = cbase + static_cast<size_t>(k + 1) * Ds;
            const int8_t* p2 = cbase + static_cast<size_t>(k + 2) * Ds;
            const int8_t* p3 = cbase + static_cast<size_t>(k + 3) * Ds;
            __m512i z00 = _mm512_setzero_si512(), z01 = _mm512_setzero_si512(), z02 = _mm512_setzero_si512(),
                    z03 = _mm512_setzero_si512();
            __m512i z10 = _mm512_setzero_si512(), z11 = _mm512_setzero_si512(), z12 = _mm512_setzero_si512(),
                    z13 = _mm512_setzero_si512();
            __m512i z20 = _mm512_setzero_si512(), z21 = _mm512_setzero_si512(), z22 = _mm512_setzero_si512(),
                    z23 = _mm512_setzero_si512();
            __m512i z30 = _mm512_setzero_si512(), z31 = _mm512_setzero_si512(), z32 = _mm512_setzero_si512(),
                    z33 = _mm512_setzero_si512();
            int d = 0;
            for (; d + 64 <= Ds; d += 64) {
                const __m512i c0 = _mm512_loadu_si512(reinterpret_cast<const void*>(p0 + d));
                const __m512i c1 = _mm512_loadu_si512(reinterpret_cast<const void*>(p1 + d));
                const __m512i c2 = _mm512_loadu_si512(reinterpret_cast<const void*>(p2 + d));
                const __m512i c3 = _mm512_loadu_si512(reinterpret_cast<const void*>(p3 + d));
                const __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[0] + d));
                z00 = AF_KMC_DPBUSD_512(z00, q0, c0, ones512);
                z10 = AF_KMC_DPBUSD_512(z10, q0, c1, ones512);
                z20 = AF_KMC_DPBUSD_512(z20, q0, c2, ones512);
                z30 = AF_KMC_DPBUSD_512(z30, q0, c3, ones512);
                const __m512i q1 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[1] + d));
                z01 = AF_KMC_DPBUSD_512(z01, q1, c0, ones512);
                z11 = AF_KMC_DPBUSD_512(z11, q1, c1, ones512);
                z21 = AF_KMC_DPBUSD_512(z21, q1, c2, ones512);
                z31 = AF_KMC_DPBUSD_512(z31, q1, c3, ones512);
                const __m512i q2 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[2] + d));
                z02 = AF_KMC_DPBUSD_512(z02, q2, c0, ones512);
                z12 = AF_KMC_DPBUSD_512(z12, q2, c1, ones512);
                z22 = AF_KMC_DPBUSD_512(z22, q2, c2, ones512);
                z32 = AF_KMC_DPBUSD_512(z32, q2, c3, ones512);
                const __m512i q3 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[3] + d));
                z03 = AF_KMC_DPBUSD_512(z03, q3, c0, ones512);
                z13 = AF_KMC_DPBUSD_512(z13, q3, c1, ones512);
                z23 = AF_KMC_DPBUSD_512(z23, q3, c2, ones512);
                z33 = AF_KMC_DPBUSD_512(z33, q3, c3, ones512);
            }
            if (d + 32 <= Ds) {
                constexpr __mmask64 km32 = 0x00000000FFFFFFFFULL;
                const __m512i c0 = _mm512_maskz_loadu_epi8(km32, p0 + d);
                const __m512i c1 = _mm512_maskz_loadu_epi8(km32, p1 + d);
                const __m512i c2 = _mm512_maskz_loadu_epi8(km32, p2 + d);
                const __m512i c3 = _mm512_maskz_loadu_epi8(km32, p3 + d);
                const __m512i q0 = _mm512_maskz_loadu_epi8(km32, u_q[0] + d);
                z00 = AF_KMC_DPBUSD_512(z00, q0, c0, ones512);
                z10 = AF_KMC_DPBUSD_512(z10, q0, c1, ones512);
                z20 = AF_KMC_DPBUSD_512(z20, q0, c2, ones512);
                z30 = AF_KMC_DPBUSD_512(z30, q0, c3, ones512);
                const __m512i q1 = _mm512_maskz_loadu_epi8(km32, u_q[1] + d);
                z01 = AF_KMC_DPBUSD_512(z01, q1, c0, ones512);
                z11 = AF_KMC_DPBUSD_512(z11, q1, c1, ones512);
                z21 = AF_KMC_DPBUSD_512(z21, q1, c2, ones512);
                z31 = AF_KMC_DPBUSD_512(z31, q1, c3, ones512);
                const __m512i q2 = _mm512_maskz_loadu_epi8(km32, u_q[2] + d);
                z02 = AF_KMC_DPBUSD_512(z02, q2, c0, ones512);
                z12 = AF_KMC_DPBUSD_512(z12, q2, c1, ones512);
                z22 = AF_KMC_DPBUSD_512(z22, q2, c2, ones512);
                z32 = AF_KMC_DPBUSD_512(z32, q2, c3, ones512);
                const __m512i q3 = _mm512_maskz_loadu_epi8(km32, u_q[3] + d);
                z03 = AF_KMC_DPBUSD_512(z03, q3, c0, ones512);
                z13 = AF_KMC_DPBUSD_512(z13, q3, c1, ones512);
                z23 = AF_KMC_DPBUSD_512(z23, q3, c2, ones512);
                z33 = AF_KMC_DPBUSD_512(z33, q3, c3, ones512);
            }
            store_row(k, hsum4_i32_avx512_vec(z00, z01, z02, z03));
            store_row(k + 1, hsum4_i32_avx512_vec(z10, z11, z12, z13));
            store_row(k + 2, hsum4_i32_avx512_vec(z20, z21, z22, z23));
            store_row(k + 3, hsum4_i32_avx512_vec(z30, z31, z32, z33));
        }
        const __m256i ones = _mm256_set1_epi16(1);
        auto fold512 = [](__m512i v) __attribute__((always_inline)) -> __m256i {
            return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
        };
        for (; k + 2 <= cnt; k += 2) {
            if (k + 12 < cnt) {
                __builtin_prefetch(cbase + static_cast<size_t>(k + 10) * Ds, 0, 1);
                __builtin_prefetch(cbase + static_cast<size_t>(k + 11) * Ds, 0, 1);
            }
            const int8_t* p0 = cbase + static_cast<size_t>(k) * Ds;
            const int8_t* p1 = cbase + static_cast<size_t>(k + 1) * Ds;
            __m512i z00 = _mm512_setzero_si512(), z01 = _mm512_setzero_si512(), z02 = _mm512_setzero_si512(),
                    z03 = _mm512_setzero_si512();
            __m512i z10 = _mm512_setzero_si512(), z11 = _mm512_setzero_si512(), z12 = _mm512_setzero_si512(),
                    z13 = _mm512_setzero_si512();
            int d = 0;
            for (; d + 64 <= Ds; d += 64) {
                const __m512i c0 = _mm512_loadu_si512(reinterpret_cast<const void*>(p0 + d));
                const __m512i c1 = _mm512_loadu_si512(reinterpret_cast<const void*>(p1 + d));
                const __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[0] + d));
                z00 = AF_KMC_DPBUSD_512(z00, q0, c0, ones512);
                z10 = AF_KMC_DPBUSD_512(z10, q0, c1, ones512);
                const __m512i q1 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[1] + d));
                z01 = AF_KMC_DPBUSD_512(z01, q1, c0, ones512);
                z11 = AF_KMC_DPBUSD_512(z11, q1, c1, ones512);
                const __m512i q2 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[2] + d));
                z02 = AF_KMC_DPBUSD_512(z02, q2, c0, ones512);
                z12 = AF_KMC_DPBUSD_512(z12, q2, c1, ones512);
                const __m512i q3 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[3] + d));
                z03 = AF_KMC_DPBUSD_512(z03, q3, c0, ones512);
                z13 = AF_KMC_DPBUSD_512(z13, q3, c1, ones512);
            }
            __m256i a00 = fold512(z00), a01 = fold512(z01), a02 = fold512(z02), a03 = fold512(z03);
            __m256i a10 = fold512(z10), a11 = fold512(z11), a12 = fold512(z12), a13 = fold512(z13);
            if (d + 32 <= Ds) {
                const __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + d));
                const __m256i c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + d));
                auto tail32 = [&](const uint8_t* uq, __m256i& x0, __m256i& x1) {
                    const __m256i qu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uq + d));
                    x0 = _mm256_add_epi32(x0, _mm256_madd_epi16(_mm256_maddubs_epi16(qu, c0), ones));
                    x1 = _mm256_add_epi32(x1, _mm256_madd_epi16(_mm256_maddubs_epi16(qu, c1), ones));
                };
                tail32(u_q[0], a00, a10);
                tail32(u_q[1], a01, a11);
                tail32(u_q[2], a02, a12);
                tail32(u_q[3], a03, a13);
            }
            store_row(k, hsum4_i32_avx2_vec(a00, a01, a02, a03));
            store_row(k + 1, hsum4_i32_avx2_vec(a10, a11, a12, a13));
        }
#elif defined(__AVX2__)
        const __m256i ones = _mm256_set1_epi16(1);
        for (; k + 2 <= cnt; k += 2) {
            if (k + 12 < cnt) {
                __builtin_prefetch(cbase + static_cast<size_t>(k + 10) * Ds, 0, 1);
                __builtin_prefetch(cbase + static_cast<size_t>(k + 11) * Ds, 0, 1);
            }
            const int8_t* p0 = cbase + static_cast<size_t>(k) * Ds;
            const int8_t* p1 = cbase + static_cast<size_t>(k + 1) * Ds;
            __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256(), a02 = _mm256_setzero_si256(),
                    a03 = _mm256_setzero_si256();
            __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256(), a12 = _mm256_setzero_si256(),
                    a13 = _mm256_setzero_si256();
            for (int d = 0; d < Ds; d += 32) {
                const __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + d));
                const __m256i c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + d));
                const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q[0] + d));
                a00 = _mm256_add_epi32(a00, _mm256_madd_epi16(_mm256_maddubs_epi16(q0, c0), ones));
                a10 = _mm256_add_epi32(a10, _mm256_madd_epi16(_mm256_maddubs_epi16(q0, c1), ones));
                const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q[1] + d));
                a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, c0), ones));
                a11 = _mm256_add_epi32(a11, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, c1), ones));
                const __m256i q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q[2] + d));
                a02 = _mm256_add_epi32(a02, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, c0), ones));
                a12 = _mm256_add_epi32(a12, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, c1), ones));
                const __m256i q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q[3] + d));
                a03 = _mm256_add_epi32(a03, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, c0), ones));
                a13 = _mm256_add_epi32(a13, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, c1), ones));
            }
            store_row(k, hsum4_i32_avx2_vec(a00, a01, a02, a03));
            store_row(k + 1, hsum4_i32_avx2_vec(a10, a11, a12, a13));
        }
#endif
        for (; k < cnt; ++k) {
            const int8_t* ck = cbase + static_cast<size_t>(k) * Ds;
            for (int q = 0; q < 4; ++q) {
                const uint8_t* uqq = u_q[q];
                int32_t dot = 0;
                for (int d = 0; d < D_; ++d) dot += static_cast<int32_t>(uqq[d]) * static_cast<int32_t>(ck[d]);
                float ip = q_step[q] * csc[k] * static_cast<float>(dot) + q_min[q] * cisum[k];
                out_d[q][k] = is_ip ? -ip : (cnorm[k] - 2.0f * ip);
            }
        }
    }

    // 4-query batched SQ8 coarse routing (bit-identical to 4x nearest_n_sq8).
    int nearest_n_sq8_4q(const float* const x[4], int n, uint32_t* const out[4], bool is_ip = false) const {
        if (n <= 0) return 0;
        const int K = static_cast<int>(K_);
        if (K < 256) {
            int ret = 0;
            for (int q = 0; q < 4; ++q) ret = nearest_n_sq8(x[q], n, out[q], is_ip);
            return ret;
        }
        std::call_once(once_sq8_, [this] { build_sq8_cache(); });
        n = std::min(n, K);
        static thread_local std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> tl_uq4;
        static thread_local std::vector<float> tl_d4;
        if ((int)tl_uq4.size() < 4 * D_sq8_) tl_uq4.resize(static_cast<size_t>(4) * D_sq8_, 0);
        if (tl_d4.size() < static_cast<size_t>(4) * K_) tl_d4.resize(static_cast<size_t>(4) * K_);
        float q_step[4], q_min[4];
        const uint8_t* uq_ptrs[4];
        float* d_ptrs[4];
        for (int q = 0; q < 4; ++q) {
            uint8_t* dst_u = tl_uq4.data() + static_cast<size_t>(q) * D_sq8_;
            quantize_query_u8_to(x[q], D_, D_sq8_, q_step[q], q_min[q], dst_u);
            uq_ptrs[q] = dst_u;
            d_ptrs[q] = tl_d4.data() + static_cast<size_t>(q) * K_;
        }
        score_sq8_block_4q(uq_ptrs, q_step, q_min, is_ip, centroids_sq8_.data(), centroids_sq8_scale_.data(),
                           centroids_sq8_isum_.data(), centroids_sq8_normsq_.data(), K_, d_ptrs);

        for (int q = 0; q < 4; ++q) select_top_n_fast(d_ptrs[q], K, n, out[q], 4);
        return n;
    }

    // 8-query shared-centroid SQ8 block scorer: loads each centroid row once for 8 queries.
    void score_sq8_block_8q(const uint8_t* const u_q[8], const float q_step[8], const float q_min[8], bool is_ip,
                            const int8_t* __restrict cbase, const float* __restrict csc, const float* __restrict cisum,
                            const float* __restrict cnorm, uint32_t cnt, float* const out_d[8]) const {
        const int Ds = D_sq8_;
        uint32_t k = 0;
#if defined(__AVX512BW__)
        const __m512i ones512 = _mm512_set1_epi16(1);
        (void)ones512;
        auto store_row4 = [&](uint32_t kk, int off_q, __m128i dot4) __attribute__((always_inline)) {
            const __m128 vqs = _mm_loadu_ps(q_step + off_q);
            const __m128 vqm = _mm_loadu_ps(q_min + off_q);
            const __m128 vm2 = _mm_set1_ps(-2.0f);
            const __m128 f4 = _mm_cvtepi32_ps(dot4);
#if defined(__FMA__)
            const __m128 ip4 =
                _mm_fmadd_ps(_mm_mul_ps(vqs, _mm_set1_ps(csc[kk])), f4, _mm_mul_ps(vqm, _mm_set1_ps(cisum[kk])));
            const __m128 d4 =
                is_ip ? _mm_sub_ps(_mm_setzero_ps(), ip4) : _mm_fmadd_ps(vm2, ip4, _mm_set1_ps(cnorm[kk]));
#else
            const __m128 ip4 = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(vqs, _mm_set1_ps(csc[kk])), f4),
                                          _mm_mul_ps(vqm, _mm_set1_ps(cisum[kk])));
            const __m128 d4 =
                is_ip ? _mm_sub_ps(_mm_setzero_ps(), ip4) : _mm_add_ps(_mm_mul_ps(vm2, ip4), _mm_set1_ps(cnorm[kk]));
#endif
            alignas(16) float tmp[4];
            _mm_store_ps(tmp, d4);
            out_d[off_q + 0][kk] = tmp[0];
            out_d[off_q + 1][kk] = tmp[1];
            out_d[off_q + 2][kk] = tmp[2];
            out_d[off_q + 3][kk] = tmp[3];
        };
        for (; k + 2 <= cnt; k += 2) {
            if (k + 12 < cnt) {
                __builtin_prefetch(cbase + static_cast<size_t>(k + 10) * Ds, 0, 1);
                __builtin_prefetch(cbase + static_cast<size_t>(k + 11) * Ds, 0, 1);
            }
            const int8_t* p0 = cbase + static_cast<size_t>(k) * Ds;
            const int8_t* p1 = cbase + static_cast<size_t>(k + 1) * Ds;
            __m512i z00 = _mm512_setzero_si512(), z01 = _mm512_setzero_si512(), z02 = _mm512_setzero_si512(),
                    z03 = _mm512_setzero_si512(), z04 = _mm512_setzero_si512(), z05 = _mm512_setzero_si512(),
                    z06 = _mm512_setzero_si512(), z07 = _mm512_setzero_si512();
            __m512i z10 = _mm512_setzero_si512(), z11 = _mm512_setzero_si512(), z12 = _mm512_setzero_si512(),
                    z13 = _mm512_setzero_si512(), z14 = _mm512_setzero_si512(), z15 = _mm512_setzero_si512(),
                    z16 = _mm512_setzero_si512(), z17 = _mm512_setzero_si512();
            int d = 0;
            for (; d + 64 <= Ds; d += 64) {
                const __m512i c0 = _mm512_loadu_si512(reinterpret_cast<const void*>(p0 + d));
                const __m512i c1 = _mm512_loadu_si512(reinterpret_cast<const void*>(p1 + d));
                const __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[0] + d));
                z00 = AF_KMC_DPBUSD_512(z00, q0, c0, ones512);
                z10 = AF_KMC_DPBUSD_512(z10, q0, c1, ones512);
                const __m512i q1 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[1] + d));
                z01 = AF_KMC_DPBUSD_512(z01, q1, c0, ones512);
                z11 = AF_KMC_DPBUSD_512(z11, q1, c1, ones512);
                const __m512i q2 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[2] + d));
                z02 = AF_KMC_DPBUSD_512(z02, q2, c0, ones512);
                z12 = AF_KMC_DPBUSD_512(z12, q2, c1, ones512);
                const __m512i q3 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[3] + d));
                z03 = AF_KMC_DPBUSD_512(z03, q3, c0, ones512);
                z13 = AF_KMC_DPBUSD_512(z13, q3, c1, ones512);
                const __m512i q4 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[4] + d));
                z04 = AF_KMC_DPBUSD_512(z04, q4, c0, ones512);
                z14 = AF_KMC_DPBUSD_512(z14, q4, c1, ones512);
                const __m512i q5 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[5] + d));
                z05 = AF_KMC_DPBUSD_512(z05, q5, c0, ones512);
                z15 = AF_KMC_DPBUSD_512(z15, q5, c1, ones512);
                const __m512i q6 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[6] + d));
                z06 = AF_KMC_DPBUSD_512(z06, q6, c0, ones512);
                z16 = AF_KMC_DPBUSD_512(z16, q6, c1, ones512);
                const __m512i q7 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[7] + d));
                z07 = AF_KMC_DPBUSD_512(z07, q7, c0, ones512);
                z17 = AF_KMC_DPBUSD_512(z17, q7, c1, ones512);
            }
            if (d + 32 <= Ds) {
                constexpr __mmask64 km32 = 0x00000000FFFFFFFFULL;
                const __m512i c0 = _mm512_maskz_loadu_epi8(km32, p0 + d);
                const __m512i c1 = _mm512_maskz_loadu_epi8(km32, p1 + d);
                const __m512i q0 = _mm512_maskz_loadu_epi8(km32, u_q[0] + d);
                z00 = AF_KMC_DPBUSD_512(z00, q0, c0, ones512);
                z10 = AF_KMC_DPBUSD_512(z10, q0, c1, ones512);
                const __m512i q1 = _mm512_maskz_loadu_epi8(km32, u_q[1] + d);
                z01 = AF_KMC_DPBUSD_512(z01, q1, c0, ones512);
                z11 = AF_KMC_DPBUSD_512(z11, q1, c1, ones512);
                const __m512i q2 = _mm512_maskz_loadu_epi8(km32, u_q[2] + d);
                z02 = AF_KMC_DPBUSD_512(z02, q2, c0, ones512);
                z12 = AF_KMC_DPBUSD_512(z12, q2, c1, ones512);
                const __m512i q3 = _mm512_maskz_loadu_epi8(km32, u_q[3] + d);
                z03 = AF_KMC_DPBUSD_512(z03, q3, c0, ones512);
                z13 = AF_KMC_DPBUSD_512(z13, q3, c1, ones512);
                const __m512i q4 = _mm512_maskz_loadu_epi8(km32, u_q[4] + d);
                z04 = AF_KMC_DPBUSD_512(z04, q4, c0, ones512);
                z14 = AF_KMC_DPBUSD_512(z14, q4, c1, ones512);
                const __m512i q5 = _mm512_maskz_loadu_epi8(km32, u_q[5] + d);
                z05 = AF_KMC_DPBUSD_512(z05, q5, c0, ones512);
                z15 = AF_KMC_DPBUSD_512(z15, q5, c1, ones512);
                const __m512i q6 = _mm512_maskz_loadu_epi8(km32, u_q[6] + d);
                z06 = AF_KMC_DPBUSD_512(z06, q6, c0, ones512);
                z16 = AF_KMC_DPBUSD_512(z16, q6, c1, ones512);
                const __m512i q7 = _mm512_maskz_loadu_epi8(km32, u_q[7] + d);
                z07 = AF_KMC_DPBUSD_512(z07, q7, c0, ones512);
                z17 = AF_KMC_DPBUSD_512(z17, q7, c1, ones512);
            }
            store_row4(k, 0, hsum4_i32_avx512_vec(z00, z01, z02, z03));
            store_row4(k, 4, hsum4_i32_avx512_vec(z04, z05, z06, z07));
            store_row4(k + 1, 0, hsum4_i32_avx512_vec(z10, z11, z12, z13));
            store_row4(k + 1, 4, hsum4_i32_avx512_vec(z14, z15, z16, z17));
        }
#elif defined(__AVX2__)
        const __m256i ones = _mm256_set1_epi16(1);
        const __m256 vqs = _mm256_loadu_ps(q_step);
        const __m256 vqm = _mm256_loadu_ps(q_min);
        const __m256 vm2 = _mm256_set1_ps(-2.0f);
        for (; k < cnt; ++k) {
            if (k + 8 < cnt) __builtin_prefetch(cbase + static_cast<size_t>(k + 8) * Ds, 0, 1);
            const int8_t* p0 = cbase + static_cast<size_t>(k) * Ds;
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
                    a3 = _mm256_setzero_si256(), a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(),
                    a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
            for (int d = 0; d < Ds; d += 32) {
                const __m256i c0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + d));
                a0 = _mm256_add_epi32(
                    a0, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q[0] + d)), c0),
                            ones));
                a1 = _mm256_add_epi32(
                    a1, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q[1] + d)), c0),
                            ones));
                a2 = _mm256_add_epi32(
                    a2, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q[2] + d)), c0),
                            ones));
                a3 = _mm256_add_epi32(
                    a3, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q[3] + d)), c0),
                            ones));
                a4 = _mm256_add_epi32(
                    a4, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q[4] + d)), c0),
                            ones));
                a5 = _mm256_add_epi32(
                    a5, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q[5] + d)), c0),
                            ones));
                a6 = _mm256_add_epi32(
                    a6, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q[6] + d)), c0),
                            ones));
                a7 = _mm256_add_epi32(
                    a7, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q[7] + d)), c0),
                            ones));
            }
            const __m128i s_lo = hsum4_i32_avx2_vec(a0, a1, a2, a3);
            const __m128i s_hi = hsum4_i32_avx2_vec(a4, a5, a6, a7);
            const __m256 f8 = _mm256_cvtepi32_ps(_mm256_set_m128i(s_hi, s_lo));
            const __m256 ip8 = af_fmadd256(_mm256_mul_ps(vqs, _mm256_set1_ps(csc[k])), f8,
                                           _mm256_mul_ps(vqm, _mm256_set1_ps(cisum[k])));
            const __m256 d8 =
                is_ip ? _mm256_sub_ps(_mm256_setzero_ps(), ip8) : af_fmadd256(vm2, ip8, _mm256_set1_ps(cnorm[k]));
            alignas(32) float tmp[8];
            _mm256_store_ps(tmp, d8);
            for (int q = 0; q < 8; ++q) out_d[q][k] = tmp[q];
        }
#endif
        if (k < cnt) {
            const uint32_t rem = cnt - k;
            float* out0[4] = {out_d[0] + k, out_d[1] + k, out_d[2] + k, out_d[3] + k};
            float* out1[4] = {out_d[4] + k, out_d[5] + k, out_d[6] + k, out_d[7] + k};
            const int8_t* cr = cbase + static_cast<size_t>(k) * Ds;
            score_sq8_block_4q(u_q, q_step, q_min, is_ip, cr, csc + k, cisum + k, cnorm + k, rem, out0);
            score_sq8_block_4q(u_q + 4, q_step + 4, q_min + 4, is_ip, cr, csc + k, cisum + k, cnorm + k, rem, out1);
        }
    }

    // 8-query batched SQ8 coarse routing (bit-identical to 8x nearest_n_sq8).
    int nearest_n_sq8_8q(const float* const x[8], int n, uint32_t* const out[8], bool is_ip = false,
                         uint64_t* score_ns = nullptr, uint64_t* select_ns = nullptr) const {
        if (n <= 0) return 0;
        const int K = static_cast<int>(K_);
        if (K < 256) {
            int ret = 0;
            for (int q = 0; q < 8; ++q) ret = nearest_n_sq8(x[q], n, out[q], is_ip);
            return ret;
        }
        std::call_once(once_sq8_, [this] { build_sq8_cache(); });
        n = std::min(n, K);
        const auto tp0 = score_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        static thread_local std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> tl_uq8;
        static thread_local std::vector<float> tl_d8;
        const size_t K_pad = static_cast<size_t>(K_) + 16;
        if ((int)tl_uq8.size() < 8 * D_sq8_) tl_uq8.resize(static_cast<size_t>(8) * D_sq8_, 0);
        if (tl_d8.size() < static_cast<size_t>(8) * K_pad) tl_d8.resize(static_cast<size_t>(8) * K_pad);
        float q_step[8], q_min[8];
        const uint8_t* uq_ptrs[8];
        float* d_ptrs[8];
        for (int q = 0; q < 8; ++q) {
            uint8_t* dst_u = tl_uq8.data() + static_cast<size_t>(q) * D_sq8_;
            quantize_query_u8_to(x[q], D_, D_sq8_, q_step[q], q_min[q], dst_u);
            uq_ptrs[q] = dst_u;
            d_ptrs[q] = tl_d8.data() + static_cast<size_t>(q) * K_pad;
        }
        score_sq8_block_8q(uq_ptrs, q_step, q_min, is_ip, centroids_sq8_.data(), centroids_sq8_scale_.data(),
                           centroids_sq8_isum_.data(), centroids_sq8_normsq_.data(), K_, d_ptrs);
        if (score_ns) {
            *score_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tp0).count());
        }

        const auto tp1 = select_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (int q = 0; q < 8; ++q) select_top_n_fast(d_ptrs[q], K, n, out[q], 4);
        if (select_ns) {
            *select_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tp1).count());
        }
        return n;
    }

    static inline void push_topk(std::vector<std::pair<float, uint32_t>>& heap, int n, float d, uint32_t idx) {
        if ((int)heap.size() < n) {
            heap.push_back({d, idx});
            if ((int)heap.size() == n) std::make_heap(heap.begin(), heap.end());
        } else if (d < heap[0].first) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = {d, idx};
            std::push_heap(heap.begin(), heap.end());
        }
    }

    // Fast SQ8 int8 coarse scan selecting top cand_n candidates, then exact fp16 rescore.
    int nearest_n_sq8_rerank(const float* x, int n, uint32_t* out, float* out_dists = nullptr,
                             bool is_ip = false) const {
        if (n <= 0) return 0;
        const int K = static_cast<int>(K_);
        if (K < 256) {
            return is_ip ? nearest_n_ip_fp16(x, n, out, out_dists) : nearest_n_fp16(x, n, out, out_dists);
        }
        std::call_once(once_fp16_, [this] { build_fp16_cache(); });
        n = std::min(n, K);
        const int cand_n = std::min(K, n + std::max(32, n / 4));

        using Entry = std::pair<float, uint32_t>;
        static thread_local std::vector<Entry> tl_cand;
        score_all_sq8(x, is_ip, tl_cand);
        if (cand_n < K) std::nth_element(tl_cand.begin(), tl_cand.begin() + cand_n, tl_cand.end());

        // Exact fp16 rescore of the cand_n candidates into final top-n heap.
        static thread_local std::vector<Entry> tl_top;
        tl_top.clear();
        if ((int)tl_top.capacity() < n) tl_top.reserve(static_cast<size_t>(n));
        const uint16_t* cp = centroids_fp16_.data();
        int ci = 0;
        for (; ci + 8 <= cand_n; ci += 8) {
            float d8[8];
            if (is_ip) {
                ip_f32_fp16_8x(x, cp + (size_t)tl_cand[ci].second * D_, cp + (size_t)tl_cand[ci + 1].second * D_,
                               cp + (size_t)tl_cand[ci + 2].second * D_, cp + (size_t)tl_cand[ci + 3].second * D_,
                               cp + (size_t)tl_cand[ci + 4].second * D_, cp + (size_t)tl_cand[ci + 5].second * D_,
                               cp + (size_t)tl_cand[ci + 6].second * D_, cp + (size_t)tl_cand[ci + 7].second * D_, D_,
                               d8);
                for (int b = 0; b < 8; ++b) push_topk(tl_top, n, -d8[b], tl_cand[ci + b].second);
            } else {
                l2_sq_f32_fp16_8x(x, cp + (size_t)tl_cand[ci].second * D_, cp + (size_t)tl_cand[ci + 1].second * D_,
                                  cp + (size_t)tl_cand[ci + 2].second * D_, cp + (size_t)tl_cand[ci + 3].second * D_,
                                  cp + (size_t)tl_cand[ci + 4].second * D_, cp + (size_t)tl_cand[ci + 5].second * D_,
                                  cp + (size_t)tl_cand[ci + 6].second * D_, cp + (size_t)tl_cand[ci + 7].second * D_,
                                  D_, d8);
                for (int b = 0; b < 8; ++b) push_topk(tl_top, n, d8[b], tl_cand[ci + b].second);
            }
        }
        for (; ci < cand_n; ++ci) {
            uint32_t id = tl_cand[ci].second;
            float d = is_ip ? -ip_f32_fp16(x, cp + (size_t)id * D_, D_) : l2_sq_f32_fp16(x, cp + (size_t)id * D_, D_);
            push_topk(tl_top, n, d, id);
        }
        std::sort_heap(tl_top.begin(), tl_top.end());
        const int cnt = static_cast<int>(tl_top.size());
        for (int i = 0; i < cnt; ++i) {
            out[i] = tl_top[i].second;
            if (out_dists) out_dists[i] = tl_top[i].first;
        }
        return cnt;
    }

    // MIPS (InnerProduct): top-n centroids minimizing -ip(x, centroid) via fp16 cache.
    int nearest_n_ip_fp16(const float* x, int n, uint32_t* out, float* out_dists = nullptr) const {
        std::call_once(once_fp16_, [this] { build_fp16_cache(); });
        if (n <= 0) return 0;
        const int K = static_cast<int>(K_);
        n = std::min(n, K);
        using Entry = std::pair<float, uint32_t>;
        static thread_local std::vector<Entry> tl_heap;
        tl_heap.clear();
        if ((int)tl_heap.capacity() < n) tl_heap.reserve(static_cast<size_t>(n));
        const uint16_t* cp = centroids_fp16_.data();
        constexpr int PFAH = 24;
        uint32_t k = 0;
        for (; k + 8 <= K_; k += 8) {
            for (int pf = 0; pf < 8; ++pf) {
                uint32_t nxt = k + 8 + (uint32_t)pf + PFAH;
                if (nxt < K_) __builtin_prefetch(cp + (size_t)nxt * D_, 0, 1);
            }
            float d8[8];
            ip_f32_fp16_8x(x, cp + (size_t)k * D_, cp + (size_t)(k + 1) * D_, cp + (size_t)(k + 2) * D_,
                           cp + (size_t)(k + 3) * D_, cp + (size_t)(k + 4) * D_, cp + (size_t)(k + 5) * D_,
                           cp + (size_t)(k + 6) * D_, cp + (size_t)(k + 7) * D_, D_, d8);
            for (int b = 0; b < 8; ++b) push_topk(tl_heap, n, -d8[b], k + (uint32_t)b);
        }
        for (; k + 4 <= K_; k += 4) {
            float d4[4];
            ip_f32_fp16_4x(x, cp + (size_t)k * D_, cp + (size_t)(k + 1) * D_, cp + (size_t)(k + 2) * D_,
                           cp + (size_t)(k + 3) * D_, D_, d4);
            for (int b = 0; b < 4; ++b) push_topk(tl_heap, n, -d4[b], k + (uint32_t)b);
        }
        for (; k < K_; ++k) push_topk(tl_heap, n, -ip_f32_fp16(x, cp + (size_t)k * D_, D_), k);
        std::sort_heap(tl_heap.begin(), tl_heap.end());
        const int cnt = static_cast<int>(tl_heap.size());
        for (int i = 0; i < cnt; ++i) {
            out[i] = tl_heap[i].second;
            if (out_dists) out_dists[i] = tl_heap[i].first;
        }
        return cnt;
    }

    // Return the top-n nearest centroids using fp16 cache, sorted ascending by distance.
    // 8-way batch: l2_sq_f32_fp16_8x amortises query loads across 8 centroids per call.
    // out must hold at least n entries. If out_dists != nullptr it receives the corresponding
    // distances (same length as out). Returns actual count written (min(n, K_)).
    int nearest_n_fp16(const float* x, int n, uint32_t* out, float* out_dists = nullptr) const {
        std::call_once(once_fp16_, [this] { build_fp16_cache(); });
        if (n <= 0) return 0;
        const int K = static_cast<int>(K_);
        n = std::min(n, K);
        using Entry = std::pair<float, uint32_t>;
        static thread_local std::vector<Entry> tl_heap;
        tl_heap.clear();
        if ((int)tl_heap.capacity() < n) tl_heap.reserve(static_cast<size_t>(n));
        const uint16_t* cp = centroids_fp16_.data();
        constexpr int PFAH = 24;

        std::call_once(once_2level_, [this] { build_2level(); });
        if (S_ > 0) {
            const uint16_t* mf = members_fp16_.data(); // fine centroids in CSR (super) order
            const uint16_t* scp = super_centroids_fp16_.data();
            const uint32_t S = S_;
            struct SD {
                float dq;
                uint32_t s;
            };
            SD sd[256]; // S_ = round(sqrt(K)) ∈ [8,256]
            uint32_t s = 0;
            for (; s + 8 <= S; s += 8) {
                float d8[8];
                l2_sq_f32_fp16_8x(x, scp + (size_t)s * D_, scp + (size_t)(s + 1) * D_, scp + (size_t)(s + 2) * D_,
                                  scp + (size_t)(s + 3) * D_, scp + (size_t)(s + 4) * D_, scp + (size_t)(s + 5) * D_,
                                  scp + (size_t)(s + 6) * D_, scp + (size_t)(s + 7) * D_, D_, d8);
                for (uint32_t b = 0; b < 8; ++b) {
                    sd[s + b].dq = std::sqrt(d8[b]);
                    sd[s + b].s = s + b;
                }
            }
            for (; s + 4 <= S; s += 4) {
                float d4[4];
                l2_sq_f32_fp16_4x(x, scp + (size_t)s * D_, scp + (size_t)(s + 1) * D_, scp + (size_t)(s + 2) * D_,
                                  scp + (size_t)(s + 3) * D_, D_, d4);
                for (uint32_t b = 0; b < 4; ++b) {
                    sd[s + b].dq = std::sqrt(d4[b]);
                    sd[s + b].s = s + b;
                }
            }
            for (; s < S; ++s) {
                sd[s].dq = std::sqrt(l2_sq_f32_fp16(x, scp + (size_t)s * D_, D_));
                sd[s].s = s;
            }
            std::sort(sd, sd + S, [](const SD& a, const SD& b) { return a.dq < b.dq; });
            constexpr float EPS = 2e-3f; // guards fp16 rounding of dq (same as nearest_full_bounded)
            for (uint32_t i = 0; i < S; ++i) {
                const uint32_t ss = sd[i].s;
                const float dq = sd[i].dq;
                if ((int)tl_heap.size() == n) {
                    const float thr = std::sqrt(tl_heap[0].first);            // current n-th best distance
                    if (dq * (1.f - EPS) - super_radius_max_ > thr) break;    // global early break
                    if (dq * (1.f - EPS) - super_radius_[ss] > thr) continue; // per-super skip
                }
                const uint32_t lo = super_off_[ss], hi = super_off_[ss + 1];
                uint32_t m = lo;
                for (; m + 8 <= hi; m += 8) {
                    float d8[8];
                    l2_sq_f32_fp16_8x(x, mf + (size_t)m * D_, mf + (size_t)(m + 1) * D_, mf + (size_t)(m + 2) * D_,
                                      mf + (size_t)(m + 3) * D_, mf + (size_t)(m + 4) * D_, mf + (size_t)(m + 5) * D_,
                                      mf + (size_t)(m + 6) * D_, mf + (size_t)(m + 7) * D_, D_, d8);
                    for (uint32_t b = 0; b < 8; ++b) push_topk(tl_heap, n, d8[b], super_members_[m + b]);
                }
                for (; m + 4 <= hi; m += 4) {
                    float d4[4];
                    l2_sq_f32_fp16_4x(x, mf + (size_t)m * D_, mf + (size_t)(m + 1) * D_, mf + (size_t)(m + 2) * D_,
                                      mf + (size_t)(m + 3) * D_, D_, d4);
                    for (uint32_t b = 0; b < 4; ++b) push_topk(tl_heap, n, d4[b], super_members_[m + b]);
                }
                for (; m < hi; ++m)
                    push_topk(tl_heap, n, l2_sq_f32_fp16(x, mf + (size_t)m * D_, D_), super_members_[m]);
            }
        } else {
            uint32_t k = 0;
            for (; k + 8 <= K_; k += 8) {
                for (int pf = 0; pf < 8; ++pf) {
                    uint32_t nxt = k + 8 + (uint32_t)pf + PFAH;
                    if (nxt < K_) __builtin_prefetch(cp + (size_t)nxt * D_, 0, 1);
                }
                float d8[8];
                l2_sq_f32_fp16_8x(x, cp + (size_t)k * D_, cp + (size_t)(k + 1) * D_, cp + (size_t)(k + 2) * D_,
                                  cp + (size_t)(k + 3) * D_, cp + (size_t)(k + 4) * D_, cp + (size_t)(k + 5) * D_,
                                  cp + (size_t)(k + 6) * D_, cp + (size_t)(k + 7) * D_, D_, d8);
                for (int b = 0; b < 8; ++b) push_topk(tl_heap, n, d8[b], k + (uint32_t)b);
            }
            for (; k + 4 <= K_; k += 4) {
                float d4[4];
                l2_sq_f32_fp16_4x(x, cp + (size_t)k * D_, cp + (size_t)(k + 1) * D_, cp + (size_t)(k + 2) * D_,
                                  cp + (size_t)(k + 3) * D_, D_, d4);
                for (int b = 0; b < 4; ++b) push_topk(tl_heap, n, d4[b], k + (uint32_t)b);
            }
            for (; k < K_; ++k) push_topk(tl_heap, n, l2_sq_f32_fp16(x, cp + (size_t)k * D_, D_), k);
        }

        std::sort_heap(tl_heap.begin(), tl_heap.end());
        const int cnt = static_cast<int>(tl_heap.size());
        for (int i = 0; i < cnt; ++i) {
            out[i] = tl_heap[i].second;
            if (out_dists) out_dists[i] = tl_heap[i].first;
        }
        return cnt;
    }

    // Exact nearest centroid over the FULL set, accelerated by triangle-inequality pruning
    // against the 2-level super structure. Returns the identical centroid a full fp16 linear
    // scan (nearest_fp16) would return: the bound only skips supers proven — with an fp16
    // safety margin — to contain no member closer than the current best.
    //
    // Bound: for member m of super s, ||q - c_m|| >= ||q - S_s|| - ||S_s - c_m|| >= dq_s - R_s,
    // where R_s = max member radius. Scanning supers in ascending dq_s, a super is skipped when
    // dq_s - R_s exceeds the current best distance (plus margin). Because R_s (fp32) is an exact
    // upper bound and R_{s*} <= dq_{s*} - (dq_{s*}-R_{s*}) keeps the true-nearest super's slack
    // below best_d, the argmin super is never pruned. Used for the full-coverage routing case
    // (P == S_), which is the common K<=1024 high-QPS 1T operating point.
    uint32_t nearest_full_bounded(const float* x) const {
        const uint16_t* mf = members_fp16_.data(); // fine centroids in CSR (super) order
        const uint16_t* scp = super_centroids_fp16_.data();
        const uint32_t S = S_;
        // 1) query-super distances (fp16), as sqrt for the triangle bound; sort ascending.
        struct SD {
            float dq;
            uint32_t s;
        };
        SD sd[256];
        for (uint32_t s = 0; s < S; ++s) {
            float dsq = l2_sq_f32_fp16(x, scp + (size_t)s * D_, D_);
            sd[s].dq = std::sqrt(dsq);
            sd[s].s = s;
        }
        std::sort(sd, sd + S, [](const SD& a, const SD& b) { return a.dq < b.dq; });
        // 2) scan supers in ascending query-super distance, pruning by the radius bound.
        // eps guards against fp16 rounding of dq (the exact bound proof needs dq*(1-eps) - R_s).
        constexpr float EPS = 2e-3f;
        float best_sq = std::numeric_limits<float>::max();
        uint32_t best = 0;
        for (uint32_t i = 0; i < S; ++i) {
            const uint32_t s = sd[i].s;
            const float dq = sd[i].dq;
            if (best_sq < std::numeric_limits<float>::max()) {
                const float best_d = std::sqrt(best_sq);
                // global early break: all remaining supers (dq' >= dq) are pruned by R_max.
                if (dq * (1.f - EPS) - super_radius_max_ > best_d) break;
                // per-super skip.
                if (dq * (1.f - EPS) - super_radius_[s] > best_d) continue;
            }
            const uint32_t lo = super_off_[s], hi = super_off_[s + 1];
            // Members of super s occupy the contiguous block mf[lo*D .. hi*D); position p maps
            // back to fine-centroid id super_members_[p]. Sequential access keeps HW prefetch hot.
            uint32_t m = lo;
            for (; m + 8 <= hi; m += 8) {
                alignas(32) float d8[8];
                l2_sq_f32_fp16_8x(x, mf + static_cast<size_t>(m) * D_, mf + static_cast<size_t>(m + 1) * D_,
                                  mf + static_cast<size_t>(m + 2) * D_, mf + static_cast<size_t>(m + 3) * D_,
                                  mf + static_cast<size_t>(m + 4) * D_, mf + static_cast<size_t>(m + 5) * D_,
                                  mf + static_cast<size_t>(m + 6) * D_, mf + static_cast<size_t>(m + 7) * D_, D_, d8);
#if defined(__AVX2__)
                const __m256 vd = _mm256_load_ps(d8);
                if (_mm256_movemask_ps(_mm256_cmp_ps(vd, _mm256_set1_ps(best_sq), _CMP_LT_OQ)) != 0) {
                    for (int j = 0; j < 8; ++j) {
                        if (d8[j] < best_sq) {
                            best_sq = d8[j];
                            best = super_members_[m + j];
                        }
                    }
                }
#else
                for (int j = 0; j < 8; ++j) {
                    if (d8[j] < best_sq) {
                        best_sq = d8[j];
                        best = super_members_[m + j];
                    }
                }
#endif
            }
            for (; m + 4 <= hi; m += 4) {
                float d4[4];
                l2_sq_f32_fp16_4x(x, mf + (size_t)m * D_, mf + (size_t)(m + 1) * D_, mf + (size_t)(m + 2) * D_,
                                  mf + (size_t)(m + 3) * D_, D_, d4);
                if (d4[0] < best_sq) {
                    best_sq = d4[0];
                    best = super_members_[m];
                }
                if (d4[1] < best_sq) {
                    best_sq = d4[1];
                    best = super_members_[m + 1];
                }
                if (d4[2] < best_sq) {
                    best_sq = d4[2];
                    best = super_members_[m + 2];
                }
                if (d4[3] < best_sq) {
                    best_sq = d4[3];
                    best = super_members_[m + 3];
                }
            }
            for (; m < hi; ++m) {
                float d = l2_sq_f32_fp16(x, mf + (size_t)m * D_, D_);
                if (d < best_sq) {
                    best_sq = d;
                    best = super_members_[m];
                }
            }
        }
        return best;
    }

    // Return the nearest centroid via 2-level hierarchical search.
    // Finds the P closest super-centroids, then linear-scans all their member fine-centroids.
    // Falls back to nearest_fp16() when K < 64 (no super-structure built).
    // probe: number of super-centroids to expand (clamped to [1, 32]).
    uint32_t nearest_2level(const float* x, int probe = 4) const {
        std::call_once(once_2level_, [this] { build_2level(); });
        if (S_ == 0) return nearest_fp16(x);
        constexpr int MAXP = 32;
        int P = probe < 1 ? 1 : (probe > MAXP ? MAXP : probe);
        if (P > (int)S_) P = (int)S_;
        // Full coverage (P == S_): every super expanded => every fine centroid scanned. Replace
        // the unconditional fp32 gather with an exact bound-pruned fp16 scan (same result, fewer
        // bytes touched). This is the routing case for all K<=1024 indices (S_ <= 32 = MAXP).
        if (P >= (int)S_) return nearest_full_bounded(x);
        float bestd[MAXP];
        uint32_t besti[MAXP];
        for (int i = 0; i < P; ++i) {
            bestd[i] = std::numeric_limits<float>::max();
            besti[i] = 0;
        }
        for (uint32_t s = 0; s < S_; ++s) {
            float d = l2_sq(x, super_centroids_.data() + (size_t)s * D_, D_);
            if (d < bestd[P - 1]) {
                int j = P - 1;
                while (j > 0 && bestd[j - 1] > d) {
                    bestd[j] = bestd[j - 1];
                    besti[j] = besti[j - 1];
                    --j;
                }
                bestd[j] = d;
                besti[j] = s;
            }
        }
        float best_dist = std::numeric_limits<float>::max();
        uint32_t best = 0;
        // MEMBER_PFAH=4: each centroid is D*4 bytes; prefetch covers random-access DRAM cost.
        constexpr int MEMBER_PFAH = 4;
        for (int i = 0; i < P; ++i) {
            uint32_t s = besti[i];
            const uint32_t lo = super_off_[s], hi = super_off_[s + 1];
            for (uint32_t m = lo; m < hi; ++m) {
                if (m + MEMBER_PFAH < hi) {
                    uint32_t c_pf = super_members_[m + MEMBER_PFAH];
                    __builtin_prefetch(centroids_.data() + (size_t)c_pf * D_, 0, 1);
                }
                uint32_t c = super_members_[m];
                float d = l2_sq(x, centroids_.data() + (size_t)c * D_, D_);
                if (d < best_dist) {
                    best_dist = d;
                    best = c;
                }
            }
        }
        return best;
    }

    // Pre-build the 2-level super-centroid structure. Called explicitly after training
    // to pay the build cost offline rather than on the first query.
    void buildCoarseQuantizer() const {
        std::call_once(once_2level_, [this] { build_2level(); });
    }

    uint32_t num_clusters() const { return K_; }
    int dim() const { return D_; }

    const std::vector<float>& centroids_data() const { return centroids_; }
    void set_centroids(std::vector<float>&& c) { centroids_ = std::move(c); }

    static void quantize_sq8_rows(const float* src, uint32_t count, int D, int Ds,
                                  std::vector<int8_t, AlignedAlloc<int8_t, 64>>& codes, std::vector<float>& scales,
                                  std::vector<float>& isums, std::vector<float>& norms) {
        codes.assign(static_cast<size_t>(count) * Ds, 0);
        scales.assign(count, 1.0f);
        isums.assign(count, 0.0f);
        norms.assign(count, 0.0f);
        for (uint32_t k = 0; k < count; ++k) {
            const float* c = src + static_cast<size_t>(k) * D;
            float mabs = 0.0f;
            const float n2 = norm_sq_f32(c, static_cast<size_t>(D));
            int d = 0;
#if defined(__AVX512F__)
            if (D >= 16) {
                const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
                __m512 vmax = _mm512_setzero_ps();
                for (; d + 16 <= D; d += 16) {
                    vmax = _mm512_max_ps(vmax, _mm512_and_ps(_mm512_loadu_ps(c + d), vabs_mask));
                }
                mabs = _mm512_reduce_max_ps(vmax);
            }
#elif defined(__AVX2__)
            if (D >= 8) {
                const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
                __m256 vmax = _mm256_setzero_ps();
                for (; d + 8 <= D; d += 8) {
                    vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(c + d), vabs_mask));
                }
                __m128 mx = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
                mx = _mm_max_ps(mx, _mm_movehl_ps(mx, mx));
                mx = _mm_max_ss(mx, _mm_shuffle_ps(mx, mx, 1));
                mabs = _mm_cvtss_f32(mx);
            }
#endif
            for (; d < D; ++d) {
                const float a = std::fabs(c[d]);
                if (a > mabs) mabs = a;
            }
            const float sc = (mabs > 1e-12f) ? (mabs / 127.0f) : 1.0f;
            const float inv = 1.0f / sc;
            int32_t isum = 0;
            int8_t* dst = codes.data() + static_cast<size_t>(k) * Ds;
            d = 0;
#if defined(__AVX512F__)
            if (D >= 16) {
                const __m512 vinv = _mm512_set1_ps(inv);
                const __m512i vmin = _mm512_set1_epi32(-127);
                const __m512i vmax = _mm512_set1_epi32(127);
                __m512i vsum = _mm512_setzero_si512();
                for (; d + 16 <= D; d += 16) {
                    const __m512 vf = _mm512_mul_ps(_mm512_loadu_ps(c + d), vinv);
                    // Round-to-nearest matches lround within +-1 for half-way ties; clamp [-127, 127].
                    const __m512i vi = _mm512_min_epi32(vmax, _mm512_max_epi32(vmin, _mm512_cvtps_epi32(vf)));
                    vsum = _mm512_add_epi32(vsum, vi);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + d), _mm512_cvtepi32_epi8(vi));
                }
                isum += _mm512_reduce_add_epi32(vsum);
            }
#elif defined(__AVX2__)
            if (D >= 8) {
                const __m256 vinv = _mm256_set1_ps(inv);
                const __m256i vmin = _mm256_set1_epi32(-127);
                const __m256i vmax = _mm256_set1_epi32(127);
                __m256i vsum = _mm256_setzero_si256();
                for (; d + 8 <= D; d += 8) {
                    const __m256 vf = _mm256_mul_ps(_mm256_loadu_ps(c + d), vinv);
                    const __m256i vi = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(vf)));
                    vsum = _mm256_add_epi32(vsum, vi);
                    const __m128i lo = _mm256_castsi256_si128(vi);
                    const __m128i hi = _mm256_extracti128_si256(vi, 1);
                    const __m128i p16 = _mm_packs_epi32(lo, hi);
                    const __m128i p8 = _mm_packs_epi16(p16, p16);
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + d), p8);
                }
                const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(vsum), _mm256_extracti128_si256(vsum, 1));
                const __m128i s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
                const __m128i s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
                isum += _mm_cvtsi128_si32(s32);
            }
#endif
            for (; d < D; ++d) {
                long q = std::lround(c[d] * inv);
                int8_t qi = static_cast<int8_t>(q < -127 ? -127 : (q > 127 ? 127 : q));
                dst[d] = qi;
                isum += qi;
            }
            scales[k] = sc;
            isums[k] = sc * static_cast<float>(isum);
            norms[k] = n2;
        }
    }

    static float l2sq(const float* __restrict__ a, const float* __restrict__ b, int D) { return l2_sq(a, b, D); }

private:
#if defined(__AVX512F__)
    static constexpr uint32_t kPanelK = 32;
#else
    static constexpr uint32_t kPanelK = 16;
#endif

    void packCentroids(const float* pen_ptr, float* c_eff_pad, float* C_packed) const {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (K_ >= 256)
#endif
        for (uint32_t k = 0; k < K_; ++k) {
            const float* ck = centroids_.data() + static_cast<size_t>(k) * D_;
            const float n2 = norm_sq_f32(ck, static_cast<size_t>(D_));
            c_eff_pad[k] = n2 + (pen_ptr ? pen_ptr[k] : 0.0f);
            const size_t blk = k / kPanelK;
            const size_t rem = k % kPanelK;
            float* dst_panel = C_packed + blk * static_cast<size_t>(D_) * kPanelK + rem;
            for (int d = 0; d < D_; ++d) {
                dst_panel[static_cast<size_t>(d) * kPanelK] = ck[d];
            }
        }
    }

    void assignBlocked(const float* data, const size_t* idx_or_null, size_t n, const float* c_eff, const float* cp_ptr,
                       uint32_t* out_ids, int* any_changed_or_null) const {
        int any_changed = 0;
#if defined(__AVX512F__)
        constexpr size_t kTileRows = 64;
#else
        constexpr size_t kTileRows = 60;
#endif
        const size_t n_tiles = (n + kTileRows - 1) / kTileRows;
#ifdef _OPENMP
#pragma omp parallel reduction(| : any_changed)
#endif
        {
            std::vector<float> tile_x(kTileRows * static_cast<size_t>(D_));
            const float* c_ptr = centroids_.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (size_t ti = 0; ti < n_tiles; ++ti) {
                const size_t i0 = ti * kTileRows;
                const size_t rows = std::min(kTileRows, n - i0);
                if (idx_or_null) {
                    for (size_t r = 0; r < rows; ++r) {
                        std::memcpy(tile_x.data() + r * static_cast<size_t>(D_),
                                    data + idx_or_null[i0 + r] * static_cast<size_t>(D_),
                                    static_cast<size_t>(D_) * sizeof(float));
                    }
                } else {
                    std::memcpy(tile_x.data(), data + i0 * static_cast<size_t>(D_),
                                rows * static_cast<size_t>(D_) * sizeof(float));
                }
                float tile_bv[kTileRows];
                uint32_t tile_bk[kTileRows];
                for (size_t r = 0; r < rows; ++r) {
                    tile_bv[r] = std::numeric_limits<float>::max();
                    tile_bk[r] = 0;
                }
                size_t rows_vec = 0;
#if defined(__AVX512F__)
                const size_t rows8 = rows & ~size_t(7);
                const size_t rows4 = rows & ~size_t(3);
                rows_vec = rows4;
                const __m512 vm2 = _mm512_set1_ps(-2.0f);
                for (uint32_t k = 0; k < K_; k += 32) {
                    const float* panel = cp_ptr + (static_cast<size_t>(k) / 32) * static_cast<size_t>(D_) * 32;
                    const __m512 vce0 = _mm512_load_ps(c_eff + k);
                    const __m512 vce1 = _mm512_load_ps(c_eff + k + 16);
                    auto reduce32 = [&](__m512 s0, __m512 s1, size_t row) __attribute__((always_inline)) {
                        const float mn = _mm512_reduce_min_ps(_mm512_min_ps(s0, s1));
                        if (mn < tile_bv[row]) {
                            const __m512 vmn = _mm512_set1_ps(mn);
                            const __mmask16 m0 = _mm512_cmp_ps_mask(s0, vmn, _CMP_EQ_OQ);
                            if (m0) {
                                tile_bv[row] = mn;
                                tile_bk[row] = k + static_cast<uint32_t>(__builtin_ctz(m0));
                            } else {
                                const __mmask16 m1 = _mm512_cmp_ps_mask(s1, vmn, _CMP_EQ_OQ);
                                if (m1) {
                                    tile_bv[row] = mn;
                                    tile_bk[row] = k + 16u + static_cast<uint32_t>(__builtin_ctz(m1));
                                }
                            }
                        }
                    };
                    for (size_t r = 0; r < rows8; r += 8) {
                        const float* x0 = tile_x.data() + (r + 0) * static_cast<size_t>(D_);
                        const float* x1 = tile_x.data() + (r + 1) * static_cast<size_t>(D_);
                        const float* x2 = tile_x.data() + (r + 2) * static_cast<size_t>(D_);
                        const float* x3 = tile_x.data() + (r + 3) * static_cast<size_t>(D_);
                        const float* x4 = tile_x.data() + (r + 4) * static_cast<size_t>(D_);
                        const float* x5 = tile_x.data() + (r + 5) * static_cast<size_t>(D_);
                        const float* x6 = tile_x.data() + (r + 6) * static_cast<size_t>(D_);
                        const float* x7 = tile_x.data() + (r + 7) * static_cast<size_t>(D_);
                        __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
                        __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
                        __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
                        __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
                        __m512 a40 = _mm512_setzero_ps(), a41 = _mm512_setzero_ps();
                        __m512 a50 = _mm512_setzero_ps(), a51 = _mm512_setzero_ps();
                        __m512 a60 = _mm512_setzero_ps(), a61 = _mm512_setzero_ps();
                        __m512 a70 = _mm512_setzero_ps(), a71 = _mm512_setzero_ps();
                        const float* pk = panel;
                        for (int d = 0; d < D_; ++d, pk += 32) {
                            const __m512 vc0 = _mm512_load_ps(pk);
                            const __m512 vc1 = _mm512_load_ps(pk + 16);
                            const __m512 vx0 = _mm512_set1_ps(x0[d]);
                            a00 = _mm512_fmadd_ps(vx0, vc0, a00);
                            a01 = _mm512_fmadd_ps(vx0, vc1, a01);
                            const __m512 vx1 = _mm512_set1_ps(x1[d]);
                            a10 = _mm512_fmadd_ps(vx1, vc0, a10);
                            a11 = _mm512_fmadd_ps(vx1, vc1, a11);
                            const __m512 vx2 = _mm512_set1_ps(x2[d]);
                            a20 = _mm512_fmadd_ps(vx2, vc0, a20);
                            a21 = _mm512_fmadd_ps(vx2, vc1, a21);
                            const __m512 vx3 = _mm512_set1_ps(x3[d]);
                            a30 = _mm512_fmadd_ps(vx3, vc0, a30);
                            a31 = _mm512_fmadd_ps(vx3, vc1, a31);
                            const __m512 vx4 = _mm512_set1_ps(x4[d]);
                            a40 = _mm512_fmadd_ps(vx4, vc0, a40);
                            a41 = _mm512_fmadd_ps(vx4, vc1, a41);
                            const __m512 vx5 = _mm512_set1_ps(x5[d]);
                            a50 = _mm512_fmadd_ps(vx5, vc0, a50);
                            a51 = _mm512_fmadd_ps(vx5, vc1, a51);
                            const __m512 vx6 = _mm512_set1_ps(x6[d]);
                            a60 = _mm512_fmadd_ps(vx6, vc0, a60);
                            a61 = _mm512_fmadd_ps(vx6, vc1, a61);
                            const __m512 vx7 = _mm512_set1_ps(x7[d]);
                            a70 = _mm512_fmadd_ps(vx7, vc0, a70);
                            a71 = _mm512_fmadd_ps(vx7, vc1, a71);
                        }
                        a00 = _mm512_fmadd_ps(vm2, a00, vce0);
                        a01 = _mm512_fmadd_ps(vm2, a01, vce1);
                        a10 = _mm512_fmadd_ps(vm2, a10, vce0);
                        a11 = _mm512_fmadd_ps(vm2, a11, vce1);
                        a20 = _mm512_fmadd_ps(vm2, a20, vce0);
                        a21 = _mm512_fmadd_ps(vm2, a21, vce1);
                        a30 = _mm512_fmadd_ps(vm2, a30, vce0);
                        a31 = _mm512_fmadd_ps(vm2, a31, vce1);
                        a40 = _mm512_fmadd_ps(vm2, a40, vce0);
                        a41 = _mm512_fmadd_ps(vm2, a41, vce1);
                        a50 = _mm512_fmadd_ps(vm2, a50, vce0);
                        a51 = _mm512_fmadd_ps(vm2, a51, vce1);
                        a60 = _mm512_fmadd_ps(vm2, a60, vce0);
                        a61 = _mm512_fmadd_ps(vm2, a61, vce1);
                        a70 = _mm512_fmadd_ps(vm2, a70, vce0);
                        a71 = _mm512_fmadd_ps(vm2, a71, vce1);
                        reduce32(a00, a01, r + 0);
                        reduce32(a10, a11, r + 1);
                        reduce32(a20, a21, r + 2);
                        reduce32(a30, a31, r + 3);
                        reduce32(a40, a41, r + 4);
                        reduce32(a50, a51, r + 5);
                        reduce32(a60, a61, r + 6);
                        reduce32(a70, a71, r + 7);
                    }
                    for (size_t r = rows8; r < rows4; r += 4) {
                        const float* x0 = tile_x.data() + (r + 0) * static_cast<size_t>(D_);
                        const float* x1 = tile_x.data() + (r + 1) * static_cast<size_t>(D_);
                        const float* x2 = tile_x.data() + (r + 2) * static_cast<size_t>(D_);
                        const float* x3 = tile_x.data() + (r + 3) * static_cast<size_t>(D_);
                        __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
                        __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
                        __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
                        __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
                        const float* pk = panel;
                        for (int d = 0; d < D_; ++d, pk += 32) {
                            const __m512 vc0 = _mm512_load_ps(pk);
                            const __m512 vc1 = _mm512_load_ps(pk + 16);
                            const __m512 vx0 = _mm512_set1_ps(x0[d]);
                            a00 = _mm512_fmadd_ps(vx0, vc0, a00);
                            a01 = _mm512_fmadd_ps(vx0, vc1, a01);
                            const __m512 vx1 = _mm512_set1_ps(x1[d]);
                            a10 = _mm512_fmadd_ps(vx1, vc0, a10);
                            a11 = _mm512_fmadd_ps(vx1, vc1, a11);
                            const __m512 vx2 = _mm512_set1_ps(x2[d]);
                            a20 = _mm512_fmadd_ps(vx2, vc0, a20);
                            a21 = _mm512_fmadd_ps(vx2, vc1, a21);
                            const __m512 vx3 = _mm512_set1_ps(x3[d]);
                            a30 = _mm512_fmadd_ps(vx3, vc0, a30);
                            a31 = _mm512_fmadd_ps(vx3, vc1, a31);
                        }
                        a00 = _mm512_fmadd_ps(vm2, a00, vce0);
                        a01 = _mm512_fmadd_ps(vm2, a01, vce1);
                        a10 = _mm512_fmadd_ps(vm2, a10, vce0);
                        a11 = _mm512_fmadd_ps(vm2, a11, vce1);
                        a20 = _mm512_fmadd_ps(vm2, a20, vce0);
                        a21 = _mm512_fmadd_ps(vm2, a21, vce1);
                        a30 = _mm512_fmadd_ps(vm2, a30, vce0);
                        a31 = _mm512_fmadd_ps(vm2, a31, vce1);
                        reduce32(a00, a01, r + 0);
                        reduce32(a10, a11, r + 1);
                        reduce32(a20, a21, r + 2);
                        reduce32(a30, a31, r + 3);
                    }
                }
#elif defined(__AVX2__)
                const size_t rows6 = (rows / 6) * 6;
                rows_vec = rows6;
                for (uint32_t k = 0; k < K_; k += 16) {
                    const float* panel = cp_ptr + (static_cast<size_t>(k) / 16) * static_cast<size_t>(D_) * 16;
                    for (size_t r = 0; r < rows6; r += 6) {
                        const float* x0 = tile_x.data() + (r + 0) * static_cast<size_t>(D_);
                        const float* x1 = tile_x.data() + (r + 1) * static_cast<size_t>(D_);
                        const float* x2 = tile_x.data() + (r + 2) * static_cast<size_t>(D_);
                        const float* x3 = tile_x.data() + (r + 3) * static_cast<size_t>(D_);
                        const float* x4 = tile_x.data() + (r + 4) * static_cast<size_t>(D_);
                        const float* x5 = tile_x.data() + (r + 5) * static_cast<size_t>(D_);
                        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                        __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                        __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
                        __m256 a40 = _mm256_setzero_ps(), a41 = _mm256_setzero_ps();
                        __m256 a50 = _mm256_setzero_ps(), a51 = _mm256_setzero_ps();
                        const float* pk = panel;
                        for (int d = 0; d < D_; ++d, pk += 16) {
                            const __m256 vc0 = _mm256_load_ps(pk);
                            const __m256 vc1 = _mm256_load_ps(pk + 8);
                            const __m256 vx0 = _mm256_set1_ps(x0[d]);
                            a00 = af_fmadd256(vx0, vc0, a00);
                            a01 = af_fmadd256(vx0, vc1, a01);
                            const __m256 vx1 = _mm256_set1_ps(x1[d]);
                            a10 = af_fmadd256(vx1, vc0, a10);
                            a11 = af_fmadd256(vx1, vc1, a11);
                            const __m256 vx2 = _mm256_set1_ps(x2[d]);
                            a20 = af_fmadd256(vx2, vc0, a20);
                            a21 = af_fmadd256(vx2, vc1, a21);
                            const __m256 vx3 = _mm256_set1_ps(x3[d]);
                            a30 = af_fmadd256(vx3, vc0, a30);
                            a31 = af_fmadd256(vx3, vc1, a31);
                            const __m256 vx4 = _mm256_set1_ps(x4[d]);
                            a40 = af_fmadd256(vx4, vc0, a40);
                            a41 = af_fmadd256(vx4, vc1, a41);
                            const __m256 vx5 = _mm256_set1_ps(x5[d]);
                            a50 = af_fmadd256(vx5, vc0, a50);
                            a51 = af_fmadd256(vx5, vc1, a51);
                        }
                        const __m256 vm2 = _mm256_set1_ps(-2.0f);
                        const __m256 vce0 = _mm256_load_ps(c_eff + k);
                        const __m256 vce1 = _mm256_load_ps(c_eff + k + 8);
                        a00 = af_fmadd256(vm2, a00, vce0);
                        a01 = af_fmadd256(vm2, a01, vce1);
                        a10 = af_fmadd256(vm2, a10, vce0);
                        a11 = af_fmadd256(vm2, a11, vce1);
                        a20 = af_fmadd256(vm2, a20, vce0);
                        a21 = af_fmadd256(vm2, a21, vce1);
                        a30 = af_fmadd256(vm2, a30, vce0);
                        a31 = af_fmadd256(vm2, a31, vce1);
                        a40 = af_fmadd256(vm2, a40, vce0);
                        a41 = af_fmadd256(vm2, a41, vce1);
                        a50 = af_fmadd256(vm2, a50, vce0);
                        a51 = af_fmadd256(vm2, a51, vce1);
                        auto reduce16_avx2 = [&](__m256 s0, __m256 s1, size_t row) __attribute__((always_inline)) {
                            const float mn = hmin_ps_avx2(_mm256_min_ps(s0, s1));
                            if (mn < tile_bv[row]) {
                                const __m256 vmn = _mm256_set1_ps(mn);
                                const uint32_t m0 =
                                    static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(s0, vmn, _CMP_EQ_OQ)));
                                const uint32_t m1 =
                                    static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(s1, vmn, _CMP_EQ_OQ)));
                                const uint32_t mask = m0 | (m1 << 8);
                                if (mask) {
                                    tile_bv[row] = mn;
                                    tile_bk[row] = k + static_cast<uint32_t>(__builtin_ctz(mask));
                                }
                            }
                        };
                        reduce16_avx2(a00, a01, r + 0);
                        reduce16_avx2(a10, a11, r + 1);
                        reduce16_avx2(a20, a21, r + 2);
                        reduce16_avx2(a30, a31, r + 3);
                        reduce16_avx2(a40, a41, r + 4);
                        reduce16_avx2(a50, a51, r + 5);
                    }
                }
#else
                (void)cp_ptr;
                const size_t rows4 = rows & ~size_t(3);
                rows_vec = rows4;
                for (size_t r = 0; r < rows4; r += 4) {
                    const float* x0 = tile_x.data() + (r + 0) * static_cast<size_t>(D_);
                    const float* x1 = tile_x.data() + (r + 1) * static_cast<size_t>(D_);
                    const float* x2 = tile_x.data() + (r + 2) * static_cast<size_t>(D_);
                    const float* x3 = tile_x.data() + (r + 3) * static_cast<size_t>(D_);
                    for (uint32_t k = 0; k < K_; ++k) {
                        const float* ck = c_ptr + static_cast<size_t>(k) * D_;
                        float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        for (int dd = 0; dd < D_; ++dd) {
                            const float g = ck[dd];
                            d0 += x0[dd] * g;
                            d1 += x1[dd] * g;
                            d2 += x2[dd] * g;
                            d3 += x3[dd] * g;
                        }
                        const float ce = c_eff[k];
                        const float v0 = ce - 2.f * d0;
                        if (v0 < tile_bv[r + 0]) {
                            tile_bv[r + 0] = v0;
                            tile_bk[r + 0] = k;
                        }
                        const float v1 = ce - 2.f * d1;
                        if (v1 < tile_bv[r + 1]) {
                            tile_bv[r + 1] = v1;
                            tile_bk[r + 1] = k;
                        }
                        const float v2 = ce - 2.f * d2;
                        if (v2 < tile_bv[r + 2]) {
                            tile_bv[r + 2] = v2;
                            tile_bk[r + 2] = k;
                        }
                        const float v3 = ce - 2.f * d3;
                        if (v3 < tile_bv[r + 3]) {
                            tile_bv[r + 3] = v3;
                            tile_bk[r + 3] = k;
                        }
                    }
                }
#endif
                if (any_changed_or_null) {
                    for (size_t r = 0; r < rows_vec; ++r) {
                        const uint32_t kk = std::min(tile_bk[r], K_ - 1);
                        if (kk != out_ids[i0 + r]) {
                            out_ids[i0 + r] = kk;
                            any_changed = 1;
                        }
                    }
                    for (size_t r = rows_vec; r < rows; ++r) {
                        const float* xr = tile_x.data() + r * static_cast<size_t>(D_);
                        float best_v = std::numeric_limits<float>::max();
                        uint32_t best_k = 0;
                        for (uint32_t k = 0; k < K_; ++k) {
                            const float d = c_eff[k] - 2.0f * ip_f32(xr, c_ptr + static_cast<size_t>(k) * D_, D_);
                            if (d < best_v) {
                                best_v = d;
                                best_k = k;
                            }
                        }
                        if (best_k != out_ids[i0 + r]) {
                            out_ids[i0 + r] = best_k;
                            any_changed = 1;
                        }
                    }
                } else {
                    for (size_t r = 0; r < rows_vec; ++r) {
                        out_ids[i0 + r] = std::min(tile_bk[r], K_ - 1);
                    }
                    for (size_t r = rows_vec; r < rows; ++r) {
                        const float* xr = tile_x.data() + r * static_cast<size_t>(D_);
                        float best_v = std::numeric_limits<float>::max();
                        uint32_t best_k = 0;
                        for (uint32_t k = 0; k < K_; ++k) {
                            const float d = c_eff[k] - 2.0f * ip_f32(xr, c_ptr + static_cast<size_t>(k) * D_, D_);
                            if (d < best_v) {
                                best_v = d;
                                best_k = k;
                            }
                        }
                        out_ids[i0 + r] = best_k;
                    }
                }
            }
        }
        if (any_changed_or_null) *any_changed_or_null = any_changed;
    }

    uint32_t K_;
    int D_;
    uint64_t seed_;
    std::vector<float> centroids_;
    mutable std::vector<uint16_t> centroids_fp16_;

    mutable uint32_t S_ = 0;
    mutable std::vector<float> super_centroids_;
    mutable std::vector<uint32_t> super_off_;
    mutable std::vector<uint32_t> super_members_;
    // Bound-pruning metadata (built alongside the 2-level structure):
    //   super_centroids_fp16_ : fp16 pack of super_centroids_ for fast query-super distance.
    //   super_radius_[s]      : max ||S_s - c_m|| over members m of super s (fp32, exact).
    //   super_radius_max_     : max_s super_radius_[s] (for the global early-break).
    mutable std::vector<uint16_t> super_centroids_fp16_;
    mutable std::vector<float> super_radius_;
    mutable float super_radius_max_ = 0.f;
    // fp16 fine centroids re-packed in super-member (CSR) order, so each super's members form a
    // contiguous block: members_fp16_[super_off_[s]*D .. super_off_[s+1]*D). Scanned sequentially
    // in nearest_full_bounded so the hardware prefetcher stays effective even when pruning is weak
    // (e.g. angular data) — the bounded scan is then never slower than a flat scan. Position p in
    // this array maps back to the fine-centroid id via super_members_[p].
    mutable std::vector<uint16_t> members_fp16_;
    mutable std::once_flag once_2level_;
    mutable std::once_flag once_fp16_;
    mutable std::once_flag once_sq8_;
    mutable int D_sq8_ = 0;
    mutable std::vector<int8_t, AlignedAlloc<int8_t, 64>> centroids_sq8_;
    mutable std::vector<float> centroids_sq8_scale_;
    mutable std::vector<float> centroids_sq8_isum_;
    mutable std::vector<float> centroids_sq8_normsq_;

    void build_sq8_cache() const {
        const int Ds = (D_ + 63) & ~63;
        D_sq8_ = Ds;
        quantize_sq8_rows(centroids_.data(), K_, D_, Ds, centroids_sq8_, centroids_sq8_scale_, centroids_sq8_isum_,
                          centroids_sq8_normsq_);
    }

    // Build the fp16 centroid cache for nearest_fp16(). Called lazily on first fp16 lookup.
    // AVX-512F: _mm512_cvtps_ph converts 16 float32→float16 per instruction (~16x speedup).
    // F16C: _mm256_cvtps_ph converts 8 float32→float16 per instruction (~8x speedup).
    void build_fp16_cache() const {
        const size_t total = (size_t)K_ * D_;
        std::vector<uint16_t> tmp(total);
#if defined(__AVX512F__)
        size_t i = 0;
        for (; i + 16 <= total; i += 16) {
            __m256i ph =
                _mm512_cvtps_ph(_mm512_loadu_ps(centroids_.data() + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_storeu_si256((__m256i*)(tmp.data() + i), ph);
        }
        for (; i < total; ++i) tmp[i] = float_to_fp16(centroids_[i]);
#elif defined(__F16C__)
        size_t i = 0;
        for (; i + 8 <= total; i += 8) {
            __m128i ph =
                _mm256_cvtps_ph(_mm256_loadu_ps(centroids_.data() + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128((__m128i*)(tmp.data() + i), ph);
        }
        for (; i < total; ++i) tmp[i] = float_to_fp16(centroids_[i]);
#else
        for (size_t i = 0; i < total; ++i) tmp[i] = float_to_fp16(centroids_[i]);
#endif
        centroids_fp16_.swap(tmp);
    }

    // Build sqrt(K) super-centroids over the K fine centroids with 8-iteration Lloyd's.
    // CSR layout: super_off_[s]..super_off_[s+1] indexes super_members_[].
    // Skipped when K < 64 (linear scan is fast enough).
    void build_2level() const {
        if (K_ < 64) {
            S_ = 0;
            return;
        }
        uint32_t S = (uint32_t)std::lround(std::sqrt((double)K_));
        if (S < 8) S = 8;
        if (S > 256) S = 256;
        std::vector<float> sc((size_t)S * D_);
        for (uint32_t s = 0; s < S; ++s) {
            uint32_t src = (uint32_t)((uint64_t)s * K_ / S);
            std::memcpy(sc.data() + (size_t)s * D_, centroids_.data() + (size_t)src * D_, (size_t)D_ * sizeof(float));
        }
        std::vector<uint32_t> assign(K_, 0);
        std::vector<float> newc((size_t)S * D_);
        std::vector<uint32_t> cnt(S);
        for (int iter = 0; iter < 8; ++iter) {
            int changed = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : changed) if (K_ >= 256)
#endif
            for (uint32_t c = 0; c < K_; ++c) {
                const float* cv = centroids_.data() + (size_t)c * D_;
                float bd = std::numeric_limits<float>::max();
                uint32_t bs = 0;
                for (uint32_t s = 0; s < S; ++s) {
                    float d = l2_sq(cv, sc.data() + (size_t)s * D_, D_);
                    if (d < bd) {
                        bd = d;
                        bs = s;
                    }
                }
                if (assign[c] != bs) {
                    assign[c] = bs;
                    changed = 1;
                }
            }
            if (!changed && iter > 0) break;
            std::fill(newc.begin(), newc.end(), 0.f);
            std::fill(cnt.begin(), cnt.end(), 0u);
            for (uint32_t c = 0; c < K_; ++c) {
                accum_vec(newc.data() + (size_t)assign[c] * D_, centroids_.data() + (size_t)c * D_, D_);
                ++cnt[assign[c]];
            }
            for (uint32_t s = 0; s < S; ++s) {
                if (cnt[s] == 0) {
                    std::memcpy(newc.data() + (size_t)s * D_, centroids_.data() + (size_t)(s % K_) * D_,
                                (size_t)D_ * sizeof(float));
                    continue;
                }
                scale_vec(newc.data() + (size_t)s * D_, 1.f / cnt[s], D_);
            }
            sc.swap(newc);
        }
        std::vector<uint32_t> off(S + 1, 0);
        for (uint32_t c = 0; c < K_; ++c) ++off[assign[c] + 1];
        for (uint32_t s = 0; s < S; ++s) off[s + 1] += off[s];
        std::vector<uint32_t> mem(K_);
        std::vector<uint32_t> cur(off.begin(), off.end() - 1);
        for (uint32_t c = 0; c < K_; ++c) mem[cur[assign[c]]++] = c;
        super_centroids_.swap(sc);
        super_off_.swap(off);
        super_members_.swap(mem);

        // Bound-pruning metadata: per-super radius = max fp32 distance from the super centroid
        // to any of its member fine-centroids (exact upper bound), plus an fp16 pack of the
        // super centroids for fast query-super distance evaluation.
        super_radius_.assign(S, 0.f);
        float rmax = 0.f;
        for (uint32_t s = 0; s < S; ++s) {
            const float* sv = super_centroids_.data() + (size_t)s * D_;
            float r2 = 0.f;
            for (uint32_t m = super_off_[s]; m < super_off_[s + 1]; ++m) {
                float d = l2_sq(sv, centroids_.data() + (size_t)super_members_[m] * D_, D_);
                if (d > r2) r2 = d;
            }
            float r = std::sqrt(r2);
            super_radius_[s] = r;
            if (r > rmax) rmax = r;
        }
        super_radius_max_ = rmax;
        {
            const size_t tot = (size_t)S * D_;
            std::vector<uint16_t> sf(tot);
            convert_f32_to_fp16(super_centroids_.data(), sf.data(), static_cast<int>(tot));
            super_centroids_fp16_.swap(sf);
        }
        // fp16 fine centroids re-packed in CSR (super-member) order for contiguous L2 scans.
        // Gather the exact fp16 bytes from centroids_fp16_ (not a fresh float->fp16 conversion) so
        // members_fp16_[p] is bit-identical to what nearest_fp16 scans — the bounded scan then
        // returns the identical centroid a flat fp16 scan would (verified mism=0).
        std::call_once(once_fp16_, [this] { build_fp16_cache(); });
        {
            std::vector<uint16_t> mf((size_t)K_ * D_);
            for (uint32_t p = 0; p < K_; ++p)
                std::memcpy(mf.data() + (size_t)p * D_, centroids_fp16_.data() + (size_t)super_members_[p] * D_,
                            (size_t)D_ * sizeof(uint16_t));
            members_fp16_.swap(mf);
        }
        S_ = S;
    }

    // Linear scan over all K float32 centroids. Prefetches 24 centroids ahead to hide memory latency.
    uint32_t nearest(const float* x) const {
        float best_dist = std::numeric_limits<float>::max();
        uint32_t best = 0;
        const float* cp = centroids_.data();
        constexpr int PREFETCH_DIST = 24;
        for (uint32_t k = 0; k < K_; ++k) {
            if (k + PREFETCH_DIST < K_) {
                const float* pp = cp + (k + PREFETCH_DIST) * D_;
                __builtin_prefetch(pp, 0, 1);
                __builtin_prefetch(pp + 16, 0, 1);
            }
            float d = l2sq(x, cp + k * D_, D_);
            if (d < best_dist) {
                best_dist = d;
                best = k;
            }
        }
        return best;
    }
};

// ---------------------------------------------------------------------------
// QuantizedMedoidRouter
//
// Cache-adaptive flat 1-level / 2-level quantized medoid entry router modeled
// on deglib::EntrySelector. Trains K=128..512 e-means centroids (n_iter=3),
// snaps each centroid to its closest real live graph vertex (medoid), packs
// centroids as 64B-aligned uint8 sq8 codes, and scans via AVX-512 VNNI
// vpdpbusd (or AVX2 vpmaddubsw / scalar fallback) to return top-R L0 entry
// vertex IDs directly — bypassing pointer-chasing HNSW upper layers.
// ---------------------------------------------------------------------------
class QuantizedMedoidRouter {
public:
    enum class Metric : uint8_t { L2 = 0, Angular = 1, InnerProduct = 2 };

    struct BuildParams {
        uint32_t k_clusters = 256; // clamped to [1, min(N, 512)]
        int n_iter = 3;            // e-means Lloyd iterations
        size_t max_train = 16384;  // subsample cap for training
        uint64_t seed = 42;
        uint32_t super_probe = 0; // 0 = auto (max(4, S/4)) for 2-level
        int force_levels = 0;     // 0 = auto (cache-adaptive), 1 = flat, 2 = 2-level
        Metric metric = Metric::L2;
    };

    void buildFromFloat(const float* data, size_t N, int D, const BuildParams& p,
                        const std::vector<char>* alive = nullptr) {
        clear();
        if (!data || N == 0 || D <= 0) return;
        buildImpl(
            [&](size_t id, float* dst) {
                std::memcpy(dst, data + id * static_cast<size_t>(D), static_cast<size_t>(D) * sizeof(float));
            },
            N, D, p, alive);
    }

    void buildFromFp16(const uint16_t* raw_fp16, size_t N, int D, const BuildParams& p,
                       const std::vector<char>* alive = nullptr) {
        clear();
        if (!raw_fp16 || N == 0 || D <= 0) return;
        buildImpl(
            [&](size_t id, float* dst) {
                const uint16_t* src = raw_fp16 + id * static_cast<size_t>(D);
                int j = 0;
#if defined(__AVX512F__)
                for (; j + 16 <= D; j += 16)
                    _mm512_storeu_ps(dst + j,
                                     _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + j))));
#elif defined(__AVX2__) && defined(__F16C__)
                for (; j + 8 <= D; j += 8)
                    _mm256_storeu_ps(dst + j,
                                     _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + j))));
#endif
                for (; j < D; ++j) dst[j] = fp16_to_float(src[j]);
            },
            N, D, p, alive);
    }

    bool empty() const noexcept { return K_ == 0 || medoid_ids_.empty(); }
    uint32_t numMedoids() const noexcept { return K_; }
    int dim() const noexcept { return D_; }
    int numLevels() const noexcept { return (S_ > 0) ? 2 : (K_ > 0 ? 1 : 0); }
    int seedsPerCluster() const noexcept { return seeds_per_cluster_; }

    size_t memoryBytes() const noexcept {
        return centroids_sq8_.size() + super_sq8_.size() +
               (c_nsq_.size() + super_nsq_.size() + mean_.size()) * sizeof(float) +
               (medoid_ids_.size() + cluster_seeds_.size() + super_off_.size()) * sizeof(uint32_t);
    }

    // Build an OOD query-space router: clusters sample learn queries into K centroids
    // and maps each centroid to the top `seeds_per_cluster` most frequent valid GT base IDs
    // observed in `learn_nbrs` for queries assigned to that centroid.
    void buildFromOodQueries(const float* learn_data, size_t n_learn, const int32_t* learn_nbrs, int k_nbrs, int D,
                             size_t N, int k_clusters, bool normalize_unit, int seeds_per_cluster = 4,
                             const std::vector<char>* alive = nullptr, uint64_t seed = 42, size_t max_train = 65536) {
        clear();
        if (!learn_data || !learn_nbrs || n_learn == 0 || k_nbrs <= 0 || D <= 0 || N == 0 || k_clusters <= 0) return;

        const int spc = std::clamp(seeds_per_cluster, 1, 8);
        const uint32_t K = static_cast<uint32_t>(
            std::min<size_t>(std::min(n_learn, static_cast<size_t>(512)), static_cast<size_t>(k_clusters)));
        if (K == 0) return;

        const size_t M = std::min(n_learn, std::max<size_t>(max_train, K));
        const int d_pad = ((D + 63) / 64) * 64;
        D_ = D;
        d_pad_ = d_pad;
        K_ = K;
        seeds_per_cluster_ = spc;
        metric_ = normalize_unit ? Metric::Angular : Metric::L2;
        const bool is_ang = normalize_unit;
        const bool is_l2 = !is_ang;

        std::vector<float> train_q(M * static_cast<size_t>(D));
        std::vector<size_t> train_idx(M);
        for (size_t i = 0; i < M; ++i) {
            const size_t src_i = (M == n_learn) ? i : static_cast<size_t>((static_cast<__uint128_t>(i) * n_learn) / M);
            train_idx[i] = src_i;
            float* dst = train_q.data() + i * static_cast<size_t>(D);
            std::memcpy(dst, learn_data + src_i * static_cast<size_t>(D), static_cast<size_t>(D) * sizeof(float));
            if (is_ang) normalize_row(dst, D);
        }

        if (is_l2) {
            mean_.assign(static_cast<size_t>(D), 0.0f);
            for (size_t i = 0; i < M; ++i) {
                KMeansCentering::accum_vec(mean_.data(), train_q.data() + i * static_cast<size_t>(D), D);
            }
            KMeansCentering::scale_vec(mean_.data(), 1.0f / static_cast<float>(M), D);
            for (size_t i = 0; i < M; ++i) {
                float* row = train_q.data() + i * static_cast<size_t>(D);
                for (int d = 0; d < D; ++d) row[d] -= mean_[static_cast<size_t>(d)];
            }
        }

        std::vector<float> cent(static_cast<size_t>(K) * static_cast<size_t>(D), 0.0f);
        std::mt19937_64 rng(seed);
        for (uint32_t k = 0; k < K; ++k) {
            const size_t lo = (static_cast<size_t>(k) * M) / K;
            const size_t hi = std::max(lo + 1, (static_cast<size_t>(k + 1) * M) / K);
            const size_t pick = lo + (rng() % (hi - lo));
            std::memcpy(cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D),
                        train_q.data() + pick * static_cast<size_t>(D), static_cast<size_t>(D) * sizeof(float));
        }

        std::vector<uint32_t> assign(M, 0);
        std::vector<float> new_cent(static_cast<size_t>(K) * static_cast<size_t>(D), 0.0f);
        std::vector<uint32_t> cnt(K, 0);
        constexpr int n_iter = 5;
        for (int iter = 0; iter < n_iter; ++iter) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M >= 1024 && K >= 32)
#endif
            for (size_t i = 0; i < M; ++i) {
                const float* x = train_q.data() + i * static_cast<size_t>(D);
                float bd = std::numeric_limits<float>::max();
                uint32_t bk = 0;
                for (uint32_t k = 0; k < K; ++k) {
                    const float d =
                        row_dist_f32(x, cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D), D, metric_);
                    if (d < bd) {
                        bd = d;
                        bk = k;
                    }
                }
                assign[i] = bk;
            }
            if (iter + 1 == n_iter) break;
            std::fill(new_cent.begin(), new_cent.end(), 0.0f);
            std::fill(cnt.begin(), cnt.end(), 0u);
            for (size_t i = 0; i < M; ++i) {
                const uint32_t k = assign[i];
                KMeansCentering::accum_vec(new_cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D),
                                           train_q.data() + i * static_cast<size_t>(D), D);
                ++cnt[k];
            }
            for (uint32_t k = 0; k < K; ++k) {
                float* dst = new_cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D);
                if (cnt[k] == 0) {
                    const size_t pick = rng() % M;
                    std::memcpy(dst, train_q.data() + pick * static_cast<size_t>(D),
                                static_cast<size_t>(D) * sizeof(float));
                } else {
                    KMeansCentering::scale_vec(dst, 1.0f / static_cast<float>(cnt[k]), D);
                    if (is_ang) normalize_row(dst, D);
                }
            }
            cent.swap(new_cent);
        }

        // Map each query centroid to top-spc GT base IDs using rank-weighted 1/(r+1) voting.
        const int k_vote = std::min(k_nbrs, 10);
        std::vector<std::vector<std::pair<uint32_t, float>>> c_votes(K);
        for (size_t i = 0; i < M; ++i) {
            const uint32_t k = assign[i];
            const int32_t* row = learn_nbrs + train_idx[i] * static_cast<size_t>(k_nbrs);
            auto& cv = c_votes[k];
            for (int r = 0; r < k_vote; ++r) {
                const int32_t gid = row[r];
                if (gid < 0 || static_cast<size_t>(gid) >= N) continue;
                if (alive && static_cast<size_t>(gid) < alive->size() && !(*alive)[static_cast<size_t>(gid)]) continue;
                cv.emplace_back(static_cast<uint32_t>(gid), 1.0f / static_cast<float>(r + 1));
            }
        }
        medoid_ids_.assign(K, UINT32_MAX);
        cluster_seeds_.assign(static_cast<size_t>(K) * static_cast<size_t>(spc), UINT32_MAX);
        for (uint32_t k = 0; k < K; ++k) {
            auto& cv = c_votes[k];
            if (cv.empty()) continue;
            std::sort(cv.begin(), cv.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            std::vector<std::pair<float, uint32_t>> weighted;
            weighted.reserve(cv.size());
            for (size_t a = 0; a < cv.size();) {
                float wsum = cv[a].second;
                size_t b = a + 1;
                while (b < cv.size() && cv[b].first == cv[a].first) {
                    wsum += cv[b].second;
                    ++b;
                }
                weighted.emplace_back(wsum, cv[a].first);
                a = b;
            }
            std::sort(weighted.begin(), weighted.end(), [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            medoid_ids_[k] = weighted[0].second;
            const size_t n_take = std::min<size_t>(weighted.size(), static_cast<size_t>(spc));
            for (size_t s = 0; s < n_take; ++s) {
                cluster_seeds_[static_cast<size_t>(k) * static_cast<size_t>(spc) + s] = weighted[s].second;
            }
        }

        // Quantize query centroids (2-level super-centroid CSR when K * d_pad > 128 KiB).
        float lo = std::numeric_limits<float>::max();
        float hi = std::numeric_limits<float>::lowest();
        for (float v : cent) {
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        if (!(hi > lo)) hi = lo + 1e-6f;
        lo_ = lo;
        step_ = std::max((hi - lo) / 255.0f, 1e-12f);
        const float inv_step = 1.0f / step_;
        auto encode_sq8 = [&](const float* src, uint8_t* dst) {
            for (int d = 0; d < D; ++d) {
                dst[d] = static_cast<uint8_t>(std::lround(std::clamp((src[d] - lo_) * inv_step, 0.0f, 255.0f)));
            }
            for (int d = D; d < d_pad_; ++d) dst[d] = 0;
        };

        const bool want_2level = (K >= 16u && (static_cast<size_t>(K) * static_cast<size_t>(d_pad_)) > (128u << 10));
        if (!want_2level) {
            S_ = 0;
            super_probe_ = 0;
            centroids_sq8_.assign(static_cast<size_t>(K) * static_cast<size_t>(d_pad_), uint8_t{0});
            c_nsq_.assign(K, 0.0f);
            for (uint32_t k = 0; k < K; ++k) {
                const float* ck = cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D);
                encode_sq8(ck, centroids_sq8_.data() + static_cast<size_t>(k) * static_cast<size_t>(d_pad_));
                if (is_l2) c_nsq_[k] = ip_f32(ck, ck, D);
            }
            return;
        }

        uint32_t S = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(K))));
        S = std::clamp(S, 8u, std::min(32u, K));
        std::vector<float> sup(static_cast<size_t>(S) * static_cast<size_t>(D), 0.0f);
        for (uint32_t s = 0; s < S; ++s) {
            const uint32_t src = static_cast<uint32_t>((static_cast<uint64_t>(s) * K) / S);
            std::memcpy(sup.data() + static_cast<size_t>(s) * static_cast<size_t>(D),
                        cent.data() + static_cast<size_t>(src) * static_cast<size_t>(D),
                        static_cast<size_t>(D) * sizeof(float));
        }
        std::vector<uint32_t> c_assign(K, 0);
        std::vector<float> new_sup(static_cast<size_t>(S) * static_cast<size_t>(D), 0.0f);
        std::vector<uint32_t> s_cnt(S, 0);
        for (int iter = 0; iter < 5; ++iter) {
            bool changed = false;
            for (uint32_t k = 0; k < K; ++k) {
                const float* ck = cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D);
                float bd = std::numeric_limits<float>::max();
                uint32_t bs = 0;
                for (uint32_t s = 0; s < S; ++s) {
                    const float d =
                        row_dist_f32(ck, sup.data() + static_cast<size_t>(s) * static_cast<size_t>(D), D, metric_);
                    if (d < bd) {
                        bd = d;
                        bs = s;
                    }
                }
                if (c_assign[k] != bs) {
                    c_assign[k] = bs;
                    changed = true;
                }
            }
            if (!changed && iter > 0) break;
            std::fill(new_sup.begin(), new_sup.end(), 0.0f);
            std::fill(s_cnt.begin(), s_cnt.end(), 0u);
            for (uint32_t k = 0; k < K; ++k) {
                KMeansCentering::accum_vec(new_sup.data() + static_cast<size_t>(c_assign[k]) * static_cast<size_t>(D),
                                           cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D), D);
                ++s_cnt[c_assign[k]];
            }
            for (uint32_t s = 0; s < S; ++s) {
                float* dst = new_sup.data() + static_cast<size_t>(s) * static_cast<size_t>(D);
                if (s_cnt[s] == 0) {
                    std::memcpy(dst, cent.data() + static_cast<size_t>(s % K) * static_cast<size_t>(D),
                                static_cast<size_t>(D) * sizeof(float));
                } else {
                    KMeansCentering::scale_vec(dst, 1.0f / static_cast<float>(s_cnt[s]), D);
                    if (is_ang) normalize_row(dst, D);
                }
            }
            sup.swap(new_sup);
        }

        super_off_.assign(S + 1, 0u);
        for (uint32_t k = 0; k < K; ++k) ++super_off_[c_assign[k] + 1];
        for (uint32_t s = 0; s < S; ++s) super_off_[s + 1] += super_off_[s];
        std::vector<uint32_t> cur(super_off_.begin(), super_off_.end() - 1);
        std::vector<uint32_t> new_medoids(K, UINT32_MAX);
        std::vector<uint32_t> new_seeds(static_cast<size_t>(K) * static_cast<size_t>(spc), UINT32_MAX);
        centroids_sq8_.assign(static_cast<size_t>(K) * static_cast<size_t>(d_pad_), uint8_t{0});
        c_nsq_.assign(K, 0.0f);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t pos = cur[c_assign[k]]++;
            const float* ck = cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D);
            new_medoids[pos] = medoid_ids_[k];
            std::memcpy(new_seeds.data() + static_cast<size_t>(pos) * static_cast<size_t>(spc),
                        cluster_seeds_.data() + static_cast<size_t>(k) * static_cast<size_t>(spc),
                        static_cast<size_t>(spc) * sizeof(uint32_t));
            encode_sq8(ck, centroids_sq8_.data() + static_cast<size_t>(pos) * static_cast<size_t>(d_pad_));
            if (is_l2) c_nsq_[pos] = ip_f32(ck, ck, D);
        }
        medoid_ids_.swap(new_medoids);
        cluster_seeds_.swap(new_seeds);

        super_sq8_.assign(static_cast<size_t>(S) * static_cast<size_t>(d_pad_), uint8_t{0});
        super_nsq_.assign(S, 0.0f);
        for (uint32_t s = 0; s < S; ++s) {
            const float* sv = sup.data() + static_cast<size_t>(s) * static_cast<size_t>(D);
            encode_sq8(sv, super_sq8_.data() + static_cast<size_t>(s) * static_cast<size_t>(d_pad_));
            if (is_l2) super_nsq_[s] = ip_f32(sv, sv, D);
        }
        S_ = S;
        super_probe_ = std::max<uint32_t>(4u, S / 4u);
    }

    // Returns count of valid vertex IDs written to out_ids (<= min(max_results, K_)).
    // Zero-allocation fast path for D <= 4096 and max_results <= 64.
    int select(const float* query, int max_results, uint32_t* out_ids, int super_probe_override = 0) const noexcept {
        if (!query || !out_ids || max_results <= 0 || K_ == 0) return 0;
        const int want = std::min(max_results, static_cast<int>(K_));
        const int d_pad = d_pad_;
        const int D = D_;

        alignas(64) int8_t q_stack[4096];
        std::vector<int8_t, AlignedAlloc<int8_t, 64>> q_heap;
        int8_t* q_s8 = q_stack;
        if (d_pad > 4096) {
            q_heap.assign(static_cast<size_t>(d_pad), int8_t{0});
            q_s8 = q_heap.data();
        }

        const bool subtract_mean = (metric_ == Metric::L2 && !mean_.empty());
        float q_abs_max = 0.0f;
        int d0 = 0;
#if defined(__AVX512F__)
        if (D >= 16) {
            const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
            __m512 vmax = _mm512_setzero_ps();
            for (; d0 + 16 <= D; d0 += 16) {
                __m512 v = _mm512_loadu_ps(query + d0);
                if (subtract_mean) v = _mm512_sub_ps(v, _mm512_loadu_ps(mean_.data() + d0));
                vmax = _mm512_max_ps(vmax, _mm512_and_ps(v, vabs));
            }
            q_abs_max = _mm512_reduce_max_ps(vmax);
        }
#elif defined(__AVX2__)
        if (D >= 8) {
            const __m256 vabs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
            __m256 vmax = _mm256_setzero_ps();
            for (; d0 + 8 <= D; d0 += 8) {
                __m256 v = _mm256_loadu_ps(query + d0);
                if (subtract_mean) v = _mm256_sub_ps(v, _mm256_loadu_ps(mean_.data() + d0));
                vmax = _mm256_max_ps(vmax, _mm256_and_ps(v, vabs));
            }
            __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
            m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
            m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
            q_abs_max = _mm_cvtss_f32(m128);
        }
#endif
        for (int d = d0; d < D; ++d) {
            const float v = subtract_mean ? (query[d] - mean_[static_cast<size_t>(d)]) : query[d];
            const float av = std::fabs(v);
            if (av > q_abs_max) q_abs_max = av;
        }
        if (!(q_abs_max > 0.0f) || !std::isfinite(q_abs_max)) {
            int n_out = 0;
            for (uint32_t k = 0; k < K_ && n_out < want; ++k) {
                if (medoid_ids_[k] != UINT32_MAX) out_ids[n_out++] = medoid_ids_[k];
            }
            return n_out;
        }

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        constexpr float kQMaxInt = 127.0f;
#else
        constexpr float kQMaxInt = 63.0f; // prevent int16 pair-sum overflow in maddubs (2*255*63=32130<32767)
#endif
        const float q_scale = q_abs_max / kQMaxInt;
        const float q_inv = 1.0f / q_scale;
        int dq = 0;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
        const __m512 vqinv = _mm512_set1_ps(q_inv);
        const __m512 vqlo = _mm512_set1_ps(-kQMaxInt);
        const __m512 vqhi = _mm512_set1_ps(kQMaxInt);
        for (; dq + 16 <= D; dq += 16) {
            __m512 v = _mm512_loadu_ps(query + dq);
            if (subtract_mean) v = _mm512_sub_ps(v, _mm512_loadu_ps(mean_.data() + dq));
            v = _mm512_min_ps(vqhi, _mm512_max_ps(vqlo, _mm512_mul_ps(v, vqinv)));
            const __m512i qi = _mm512_cvtps_epi32(v);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(q_s8 + dq), _mm512_cvtsepi32_epi8(qi));
        }
#elif defined(__AVX2__)
        const __m256 vqinv = _mm256_set1_ps(q_inv);
        const __m256 vqlo = _mm256_set1_ps(-kQMaxInt);
        const __m256 vqhi = _mm256_set1_ps(kQMaxInt);
        for (; dq + 8 <= D; dq += 8) {
            __m256 v = _mm256_loadu_ps(query + dq);
            if (subtract_mean) v = _mm256_sub_ps(v, _mm256_loadu_ps(mean_.data() + dq));
            v = _mm256_min_ps(vqhi, _mm256_max_ps(vqlo, _mm256_mul_ps(v, vqinv)));
            const __m256i qi = _mm256_cvtps_epi32(v);
            const __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
            const __m128i p8 = _mm_packs_epi16(p16, p16);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(q_s8 + dq), p8);
        }
#endif
        for (; dq < D; ++dq) {
            const float v = subtract_mean ? (query[dq] - mean_[static_cast<size_t>(dq)]) : query[dq];
            const float sc = std::clamp(v * q_inv, -kQMaxInt, kQMaxInt);
            q_s8[dq] = static_cast<int8_t>(std::lrintf(sc));
        }
        for (int d = D; d < d_pad; ++d) q_s8[d] = 0;

        const bool is_l2 = (metric_ == Metric::L2);
        const float two_step_qscale = 2.0f * step_ * q_scale;

        // Small fixed top-R insertion buffer (avoids heap overhead for R <= 64).
        constexpr int kMaxTopStack = 64;
        float top_s_stack[kMaxTopStack];
        uint32_t top_i_stack[kMaxTopStack];
        std::vector<float> top_s_heap;
        std::vector<uint32_t> top_i_heap;
        float* top_s = top_s_stack;
        uint32_t* top_i = top_i_stack;
        if (want > kMaxTopStack) {
            top_s_heap.resize(static_cast<size_t>(want));
            top_i_heap.resize(static_cast<size_t>(want));
            top_s = top_s_heap.data();
            top_i = top_i_heap.data();
        }
        int top_n = 0;
        auto push_top = [&](float score, uint32_t vid) noexcept {
            if (vid == UINT32_MAX) return;
            if (top_n == want && score >= top_s[top_n - 1]) return;
            int pos = (top_n < want) ? top_n++ : (want - 1);
            while (pos > 0 && score < top_s[pos - 1]) {
                top_s[pos] = top_s[pos - 1];
                top_i[pos] = top_i[pos - 1];
                --pos;
            }
            top_s[pos] = score;
            top_i[pos] = vid;
        };

        auto score_range = [&](uint32_t begin, uint32_t end) noexcept {
            const uint8_t* base = centroids_sq8_.data();
            const size_t stride = static_cast<size_t>(d_pad);
            uint32_t k = begin;
            for (; k + 4 <= end; k += 4) {
                if (k + 8 <= end) {
                    __builtin_prefetch(base + static_cast<size_t>(k + 4) * stride, 0, 1);
                    __builtin_prefetch(base + static_cast<size_t>(k + 5) * stride, 0, 1);
                    __builtin_prefetch(base + static_cast<size_t>(k + 6) * stride, 0, 1);
                    __builtin_prefetch(base + static_cast<size_t>(k + 7) * stride, 0, 1);
                }
                int32_t dots[4];
                dot_u8_s8_4x(base + static_cast<size_t>(k) * stride, base + static_cast<size_t>(k + 1) * stride,
                             base + static_cast<size_t>(k + 2) * stride, base + static_cast<size_t>(k + 3) * stride,
                             q_s8, d_pad, dots);
                for (int b = 0; b < 4; ++b) {
                    const uint32_t kk = k + static_cast<uint32_t>(b);
                    const float sc = is_l2 ? (c_nsq_[kk] - two_step_qscale * static_cast<float>(dots[b]))
                                           : -static_cast<float>(dots[b]);
                    push_top(sc, (seeds_per_cluster_ > 1) ? kk : medoid_ids_[kk]);
                }
            }
            for (; k < end; ++k) {
                const int32_t dot = dot_u8_s8(base + static_cast<size_t>(k) * stride, q_s8, d_pad);
                const float sc =
                    is_l2 ? (c_nsq_[k] - two_step_qscale * static_cast<float>(dot)) : -static_cast<float>(dot);
                push_top(sc, (seeds_per_cluster_ > 1) ? k : medoid_ids_[k]);
            }
        };

        if (S_ == 0) {
            score_range(0, K_);
        } else {
            const uint32_t probe =
                std::min(S_, super_probe_override > 0 ? static_cast<uint32_t>(super_probe_override) : super_probe_);
            float sup_s[32];
            uint32_t sup_i[32];
            uint32_t sup_n = 0;
            const uint8_t* sbase = super_sq8_.data();
            for (uint32_t s = 0; s < S_; ++s) {
                const int32_t dot = dot_u8_s8(sbase + static_cast<size_t>(s) * static_cast<size_t>(d_pad), q_s8, d_pad);
                const float sc =
                    is_l2 ? (super_nsq_[s] - two_step_qscale * static_cast<float>(dot)) : -static_cast<float>(dot);
                if (sup_n == probe && sc >= sup_s[sup_n - 1]) continue;
                uint32_t pos = (sup_n < probe) ? sup_n++ : (probe - 1);
                while (pos > 0 && sc < sup_s[pos - 1]) {
                    sup_s[pos] = sup_s[pos - 1];
                    sup_i[pos] = sup_i[pos - 1];
                    --pos;
                }
                sup_s[pos] = sc;
                sup_i[pos] = s;
            }
            for (uint32_t p = 0; p < sup_n; ++p) {
                const uint32_t s = sup_i[p];
                score_range(super_off_[s], super_off_[s + 1]);
            }
            // Guarantee we fill up to `want` if probed super-buckets had fewer live medoids.
            if (top_n < want) {
                for (uint32_t k = 0; k < K_ && top_n < want; ++k) {
                    if (medoid_ids_[k] == UINT32_MAX) continue;
                    const uint32_t entry = (seeds_per_cluster_ > 1) ? k : medoid_ids_[k];
                    bool dup = false;
                    for (int t = 0; t < top_n; ++t) {
                        if (top_i[t] == entry) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        top_s[top_n] = std::numeric_limits<float>::infinity();
                        top_i[top_n] = entry;
                        ++top_n;
                    }
                }
            }
        }

        if (seeds_per_cluster_ > 1 && !cluster_seeds_.empty()) {
            int n_out = 0;
            for (int i = 0; i < top_n && n_out < want; ++i) {
                const uint32_t ck = top_i[i];
                if (ck >= K_) continue;
                const size_t base_off = static_cast<size_t>(ck) * static_cast<size_t>(seeds_per_cluster_);
                for (int s = 0; s < seeds_per_cluster_ && n_out < want; ++s) {
                    const uint32_t vid = cluster_seeds_[base_off + static_cast<size_t>(s)];
                    if (vid == UINT32_MAX) continue;
                    bool dup = false;
                    for (int t = 0; t < n_out; ++t) {
                        if (out_ids[t] == vid) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) out_ids[n_out++] = vid;
                }
            }
            return n_out;
        }
        for (int i = 0; i < top_n; ++i) out_ids[i] = top_i[i];
        return top_n;
    }

    void remap(const std::vector<uint32_t>& old_to_new, size_t new_n) {
        for (uint32_t& id : medoid_ids_) {
            if (id == UINT32_MAX || id >= old_to_new.size()) {
                id = UINT32_MAX;
                continue;
            }
            const uint32_t nid = old_to_new[id];
            id = (nid < new_n) ? nid : UINT32_MAX;
        }
        for (uint32_t& id : cluster_seeds_) {
            if (id == UINT32_MAX || id >= old_to_new.size()) {
                id = UINT32_MAX;
                continue;
            }
            const uint32_t nid = old_to_new[id];
            id = (nid < new_n) ? nid : UINT32_MAX;
        }
    }

    void clear() noexcept {
        K_ = 0;
        S_ = 0;
        D_ = 0;
        d_pad_ = 0;
        seeds_per_cluster_ = 1;
        super_probe_ = 0;
        lo_ = 0.0f;
        step_ = 0.0f;
        metric_ = Metric::L2;
        centroids_sq8_.clear();
        super_sq8_.clear();
        c_nsq_.clear();
        super_nsq_.clear();
        mean_.clear();
        medoid_ids_.clear();
        cluster_seeds_.clear();
        super_off_.clear();
    }

private:
    static inline __attribute__((always_inline)) int32_t dot_u8_s8(const uint8_t* __restrict c,
                                                                   const int8_t* __restrict q, int d_pad) noexcept {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i acc = _mm512_setzero_si512();
        for (int d = 0; d < d_pad; d += 64) {
            const __m512i vc = _mm512_load_si512(reinterpret_cast<const void*>(c + d));
            const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(q + d));
            acc = _mm512_dpbusd_epi32(acc, vc, vq);
        }
        return _mm512_reduce_add_epi32(acc);
#elif defined(__AVX512BW__)
        const __m512i ones = _mm512_set1_epi16(1);
        __m512i acc = _mm512_setzero_si512();
        for (int d = 0; d < d_pad; d += 64) {
            const __m512i vc = _mm512_load_si512(reinterpret_cast<const void*>(c + d));
            const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(q + d));
            const __m512i p16 = _mm512_maddubs_epi16(vc, vq);
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(p16, ones));
        }
        return _mm512_reduce_add_epi32(acc);
#elif defined(__AVX2__)
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i acc = _mm256_setzero_si256();
        for (int d = 0; d < d_pad; d += 32) {
            const __m256i vc = _mm256_load_si256(reinterpret_cast<const __m256i*>(c + d));
            const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + d));
            const __m256i p16 = _mm256_maddubs_epi16(vc, vq);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
        }
        const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        const __m128i s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
        const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1)));
        return _mm_cvtsi128_si32(s32);
#else
        int32_t acc = 0;
        for (int d = 0; d < d_pad; ++d) acc += static_cast<int32_t>(c[d]) * static_cast<int32_t>(q[d]);
        return acc;
#endif
    }

    static inline __attribute__((always_inline)) void dot_u8_s8_4x(
        const uint8_t* __restrict c0, const uint8_t* __restrict c1, const uint8_t* __restrict c2,
        const uint8_t* __restrict c3, const int8_t* __restrict q, int d_pad, int32_t out[4]) noexcept {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i a0 = _mm512_setzero_si512();
        __m512i a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512();
        __m512i a3 = _mm512_setzero_si512();
        for (int d = 0; d < d_pad; d += 64) {
            const __m512i vq = _mm512_loadu_si512(reinterpret_cast<const void*>(q + d));
            a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512(reinterpret_cast<const void*>(c0 + d)), vq);
            a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512(reinterpret_cast<const void*>(c1 + d)), vq);
            a2 = _mm512_dpbusd_epi32(a2, _mm512_load_si512(reinterpret_cast<const void*>(c2 + d)), vq);
            a3 = _mm512_dpbusd_epi32(a3, _mm512_load_si512(reinterpret_cast<const void*>(c3 + d)), vq);
        }
        out[0] = _mm512_reduce_add_epi32(a0);
        out[1] = _mm512_reduce_add_epi32(a1);
        out[2] = _mm512_reduce_add_epi32(a2);
        out[3] = _mm512_reduce_add_epi32(a3);
#elif defined(__AVX2__)
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        for (int d = 0; d < d_pad; d += 32) {
            const __m256i vq = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + d));
            a0 = _mm256_add_epi32(
                a0, _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(c0 + d)), vq), ones));
            a1 = _mm256_add_epi32(
                a1, _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(c1 + d)), vq), ones));
            a2 = _mm256_add_epi32(
                a2, _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(c2 + d)), vq), ones));
            a3 = _mm256_add_epi32(
                a3, _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(c3 + d)), vq), ones));
        }
        auto hsum = [](__m256i acc) -> int32_t {
            const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            const __m128i s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
            const __m128i s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, _MM_SHUFFLE(2, 3, 0, 1)));
            return _mm_cvtsi128_si32(s32);
        };
        out[0] = hsum(a0);
        out[1] = hsum(a1);
        out[2] = hsum(a2);
        out[3] = hsum(a3);
#else
        out[0] = dot_u8_s8(c0, q, d_pad);
        out[1] = dot_u8_s8(c1, q, d_pad);
        out[2] = dot_u8_s8(c2, q, d_pad);
        out[3] = dot_u8_s8(c3, q, d_pad);
#endif
    }

    static float row_dist_f32(const float* a, const float* b, int D, Metric metric) noexcept {
        if (metric == Metric::L2) return l2_sq(a, b, D);
        return -ip_f32(a, b, D);
    }

    static bool normalize_row(float* v, int D) noexcept {
        const float n2 = ip_f32(v, v, D);
        if (!(n2 >= 1e-12f) || !std::isfinite(n2)) return false;
        const float inv = 1.0f / std::sqrt(n2);
        KMeansCentering::scale_vec(v, inv, D);
        return true;
    }

    template <typename RowLoader>
    void buildImpl(RowLoader&& load_row, size_t N, int D, const BuildParams& p, const std::vector<char>* alive) {
        metric_ = p.metric;
        D_ = D;
        d_pad_ = (D + 63) & ~63;
        const bool is_ang = (metric_ == Metric::Angular);
        const bool is_l2 = (metric_ == Metric::L2);

        const size_t max_train = std::min(N, std::max<size_t>(p.max_train, 1024));
        const size_t stride_s = std::max<size_t>(1, N / max_train);
        std::vector<uint32_t> train_ids;
        train_ids.reserve(max_train);
        std::vector<float> tmp(static_cast<size_t>(D));
        std::vector<float> train_data;
        train_data.reserve(max_train * static_cast<size_t>(D));

        auto try_add = [&](size_t id) {
            if (alive && id < alive->size() && !(*alive)[id]) return;
            load_row(id, tmp.data());
            bool finite = true;
            for (int d = 0; d < D; ++d) {
                if (!std::isfinite(tmp[static_cast<size_t>(d)])) {
                    finite = false;
                    break;
                }
            }
            if (!finite) return;
            if (is_ang && !normalize_row(tmp.data(), D)) return;
            train_ids.push_back(static_cast<uint32_t>(id));
            train_data.insert(train_data.end(), tmp.begin(), tmp.end());
        };

        for (size_t i = 0; i < N && train_ids.size() < max_train; i += stride_s) try_add(i);
        // If stride skipped too many tombstones/zero-norm rows, backfill sequentially.
        if (train_ids.size() < std::min<size_t>(N, std::max<uint32_t>(1u, std::min<uint32_t>(p.k_clusters, 512u)))) {
            train_ids.clear();
            train_data.clear();
            for (size_t i = 0; i < N && train_ids.size() < max_train; ++i) try_add(i);
        }
        const size_t M = train_ids.size();
        if (M == 0) return;

        const uint32_t k_req = std::max<uint32_t>(1u, std::min<uint32_t>(p.k_clusters, 512u));
        const uint32_t K = static_cast<uint32_t>(std::min<size_t>(M, k_req));
        K_ = K;

        // Center L2 coordinates around the sample mean to sharpen sq8 precision.
        if (is_l2) {
            mean_.assign(static_cast<size_t>(D), 0.0f);
            for (size_t i = 0; i < M; ++i) {
                KMeansCentering::accum_vec(mean_.data(), train_data.data() + i * static_cast<size_t>(D), D);
            }
            KMeansCentering::scale_vec(mean_.data(), 1.0f / static_cast<float>(M), D);
            for (size_t i = 0; i < M; ++i) {
                float* row = train_data.data() + i * static_cast<size_t>(D);
                for (int d = 0; d < D; ++d) row[d] -= mean_[static_cast<size_t>(d)];
            }
        }

        // Deterministic stratified initialization.
        std::vector<float> cent(static_cast<size_t>(K) * static_cast<size_t>(D), 0.0f);
        std::mt19937_64 rng(p.seed);
        for (uint32_t k = 0; k < K; ++k) {
            const size_t lo = (static_cast<size_t>(k) * M) / K;
            const size_t hi = std::max(lo + 1, (static_cast<size_t>(k + 1) * M) / K);
            const size_t pick = lo + (rng() % (hi - lo));
            std::memcpy(cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D),
                        train_data.data() + pick * static_cast<size_t>(D), static_cast<size_t>(D) * sizeof(float));
        }

        const int n_iter = std::max(0, p.n_iter);
        std::vector<uint32_t> assign(M, 0);
        std::vector<float> new_cent(static_cast<size_t>(K) * static_cast<size_t>(D), 0.0f);
        std::vector<uint32_t> cnt(K, 0);

        for (int iter = 0; iter < n_iter; ++iter) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M >= 1024 && K >= 32)
#endif
            for (size_t i = 0; i < M; ++i) {
                const float* x = train_data.data() + i * static_cast<size_t>(D);
                float bd = std::numeric_limits<float>::max();
                uint32_t bk = 0;
                for (uint32_t k = 0; k < K; ++k) {
                    const float d =
                        row_dist_f32(x, cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D), D, metric_);
                    if (d < bd) {
                        bd = d;
                        bk = k;
                    }
                }
                assign[i] = bk;
            }
            std::fill(new_cent.begin(), new_cent.end(), 0.0f);
            std::fill(cnt.begin(), cnt.end(), 0u);
            for (size_t i = 0; i < M; ++i) {
                const uint32_t k = assign[i];
                KMeansCentering::accum_vec(new_cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D),
                                           train_data.data() + i * static_cast<size_t>(D), D);
                ++cnt[k];
            }
            for (uint32_t k = 0; k < K; ++k) {
                float* dst = new_cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D);
                if (cnt[k] == 0) {
                    const size_t pick = rng() % M;
                    std::memcpy(dst, train_data.data() + pick * static_cast<size_t>(D),
                                static_cast<size_t>(D) * sizeof(float));
                } else {
                    KMeansCentering::scale_vec(dst, 1.0f / static_cast<float>(cnt[k]), D);
                    if (is_ang) normalize_row(dst, D);
                }
            }
            cent.swap(new_cent);
        }

        // Snap each centroid to its nearest live graph vertex (medoid), avoiding duplicate IDs when possible.
        medoid_ids_.assign(K, UINT32_MAX);
        std::vector<uint8_t> used(M, 0);
        for (uint32_t k = 0; k < K; ++k) {
            const float* ck = cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D);
            float bd_free = std::numeric_limits<float>::max();
            float bd_any = std::numeric_limits<float>::max();
            size_t bi_free = M;
            size_t bi_any = 0;
            for (size_t i = 0; i < M; ++i) {
                const float d = row_dist_f32(train_data.data() + i * static_cast<size_t>(D), ck, D, metric_);
                if (d < bd_any) {
                    bd_any = d;
                    bi_any = i;
                }
                if (!used[i] && d < bd_free) {
                    bd_free = d;
                    bi_free = i;
                }
            }
            const size_t chosen = (bi_free < M) ? bi_free : bi_any;
            used[chosen] = 1;
            medoid_ids_[k] = train_ids[chosen];
            // Keep the exact medoid vector as the quantized representative so query scoring matches graph seeds.
            std::memcpy(cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D),
                        train_data.data() + chosen * static_cast<size_t>(D), static_cast<size_t>(D) * sizeof(float));
        }

        // Decide 1-level vs 2-level cache-adaptive layout.
        const bool want_2level =
            (p.force_levels == 2) ||
            (p.force_levels == 0 && K >= 128u && (static_cast<size_t>(K) * static_cast<size_t>(d_pad_)) > (128u << 10));

        // Compute global scalar affine bounds across all medoids (and super-centroids).
        float lo = std::numeric_limits<float>::max();
        float hi = std::numeric_limits<float>::lowest();
        for (float v : cent) {
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        if (!(hi > lo)) hi = lo + 1e-6f;
        lo_ = lo;
        step_ = std::max((hi - lo) / 255.0f, 1e-12f);
        const float inv_step = 1.0f / step_;

        auto encode_sq8 = [&](const float* src, uint8_t* dst) {
            for (int d = 0; d < D; ++d) {
                const float scaled = std::clamp((src[d] - lo_) * inv_step, 0.0f, 255.0f);
                dst[d] = static_cast<uint8_t>(std::lround(scaled));
            }
            for (int d = D; d < d_pad_; ++d) dst[d] = 0;
        };

        if (!want_2level) {
            S_ = 0;
            super_probe_ = 0;
            centroids_sq8_.assign(static_cast<size_t>(K) * static_cast<size_t>(d_pad_), uint8_t{0});
            c_nsq_.assign(K, 0.0f);
            for (uint32_t k = 0; k < K; ++k) {
                const float* ck = cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D);
                encode_sq8(ck, centroids_sq8_.data() + static_cast<size_t>(k) * static_cast<size_t>(d_pad_));
                if (is_l2) c_nsq_[k] = ip_f32(ck, ck, D);
            }
            return;
        }

        // 2-level CSR super-centroid packing for L2-friendly scans on high-D datasets.
        uint32_t S = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(K))));
        S = std::clamp(S, 8u, std::min(32u, K));
        std::vector<float> sup(static_cast<size_t>(S) * static_cast<size_t>(D), 0.0f);
        for (uint32_t s = 0; s < S; ++s) {
            const uint32_t src = static_cast<uint32_t>((static_cast<uint64_t>(s) * K) / S);
            std::memcpy(sup.data() + static_cast<size_t>(s) * static_cast<size_t>(D),
                        cent.data() + static_cast<size_t>(src) * static_cast<size_t>(D),
                        static_cast<size_t>(D) * sizeof(float));
        }
        std::vector<uint32_t> c_assign(K, 0);
        std::vector<float> new_sup(static_cast<size_t>(S) * static_cast<size_t>(D), 0.0f);
        std::vector<uint32_t> s_cnt(S, 0);
        for (int iter = 0; iter < 5; ++iter) {
            bool changed = false;
            for (uint32_t k = 0; k < K; ++k) {
                const float* ck = cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D);
                float bd = std::numeric_limits<float>::max();
                uint32_t bs = 0;
                for (uint32_t s = 0; s < S; ++s) {
                    const float d =
                        row_dist_f32(ck, sup.data() + static_cast<size_t>(s) * static_cast<size_t>(D), D, metric_);
                    if (d < bd) {
                        bd = d;
                        bs = s;
                    }
                }
                if (c_assign[k] != bs) {
                    c_assign[k] = bs;
                    changed = true;
                }
            }
            if (!changed && iter > 0) break;
            std::fill(new_sup.begin(), new_sup.end(), 0.0f);
            std::fill(s_cnt.begin(), s_cnt.end(), 0u);
            for (uint32_t k = 0; k < K; ++k) {
                KMeansCentering::accum_vec(new_sup.data() + static_cast<size_t>(c_assign[k]) * static_cast<size_t>(D),
                                           cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D), D);
                ++s_cnt[c_assign[k]];
            }
            for (uint32_t s = 0; s < S; ++s) {
                float* dst = new_sup.data() + static_cast<size_t>(s) * static_cast<size_t>(D);
                if (s_cnt[s] == 0) {
                    std::memcpy(dst, cent.data() + static_cast<size_t>(s % K) * static_cast<size_t>(D),
                                static_cast<size_t>(D) * sizeof(float));
                } else {
                    KMeansCentering::scale_vec(dst, 1.0f / static_cast<float>(s_cnt[s]), D);
                    if (is_ang) normalize_row(dst, D);
                }
            }
            sup.swap(new_sup);
        }

        super_off_.assign(S + 1, 0u);
        for (uint32_t k = 0; k < K; ++k) ++super_off_[c_assign[k] + 1];
        for (uint32_t s = 0; s < S; ++s) super_off_[s + 1] += super_off_[s];
        std::vector<uint32_t> cur(super_off_.begin(), super_off_.end() - 1);
        std::vector<uint32_t> new_medoids(K, UINT32_MAX);
        centroids_sq8_.assign(static_cast<size_t>(K) * static_cast<size_t>(d_pad_), uint8_t{0});
        c_nsq_.assign(K, 0.0f);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t pos = cur[c_assign[k]]++;
            const float* ck = cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D);
            new_medoids[pos] = medoid_ids_[k];
            encode_sq8(ck, centroids_sq8_.data() + static_cast<size_t>(pos) * static_cast<size_t>(d_pad_));
            if (is_l2) c_nsq_[pos] = ip_f32(ck, ck, D);
        }
        medoid_ids_.swap(new_medoids);

        super_sq8_.assign(static_cast<size_t>(S) * static_cast<size_t>(d_pad_), uint8_t{0});
        super_nsq_.assign(S, 0.0f);
        for (uint32_t s = 0; s < S; ++s) {
            const float* sv = sup.data() + static_cast<size_t>(s) * static_cast<size_t>(D);
            encode_sq8(sv, super_sq8_.data() + static_cast<size_t>(s) * static_cast<size_t>(d_pad_));
            if (is_l2) super_nsq_[s] = ip_f32(sv, sv, D);
        }
        S_ = S;
        super_probe_ = (p.super_probe > 0) ? std::min(p.super_probe, S) : std::max<uint32_t>(4u, S / 4u);
    }

    uint32_t K_ = 0;
    uint32_t S_ = 0;
    int D_ = 0;
    int d_pad_ = 0;
    int seeds_per_cluster_ = 1;
    uint32_t super_probe_ = 0;
    float lo_ = 0.0f;
    float step_ = 0.0f;
    Metric metric_ = Metric::L2;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> centroids_sq8_;
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> super_sq8_;
    std::vector<float> c_nsq_;
    std::vector<float> super_nsq_;
    std::vector<float> mean_;
    std::vector<uint32_t> medoid_ids_;
    std::vector<uint32_t> cluster_seeds_;
    std::vector<uint32_t> super_off_;
};

} // namespace ArcFlare
