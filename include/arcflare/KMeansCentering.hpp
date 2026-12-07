// include/arcflare/KMeansCentering.h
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
#include <cassert>
#include <cstring>
#include <mutex>
#include <numeric>
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__AVX__)
#  include <immintrin.h>
#endif
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/AlignedAlloc.hpp"

namespace ArcFlare {

// Default cluster count heuristic: one cluster per ~1000 vectors, clamped to [256, 4,000,000].
inline uint32_t select_k(uint64_t N) {
    uint64_t k = N / 1000;
    if (k < 256)      k = 256;
    if (k > 4000000)  k = 4000000;
    return (uint32_t)k;
}

class KMeansCentering {
public:
    KMeansCentering(uint32_t K, int D, uint64_t seed)
        : K_(K), D_(D), seed_(seed)
    {
        centroids_.resize((size_t)K * D, 0.f);
    }

    // Lloyd's algorithm: random init (uniform sample), then iterate assign/update until
    // convergence or max_iter. Sub-samples max_train_pts points when N is large to keep
    // training time bounded; Fisher–Yates shuffle for unbiased selection.
    void train(const float* data, size_t N, size_t max_train_pts = 262144, int max_iter = 25,
               bool spherical = false, float balance_alpha = 0.0f) {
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
        std::vector<float>    new_centroids((size_t)K_ * D_);
        std::vector<uint32_t> counts(K_);
        std::vector<uint16_t> cent_fp16((size_t)K_ * D_);
        std::vector<float>    bal_pen((balance_alpha > 0.0f) ? K_ : 0, 0.0f);
        auto nearest_fp16_local = [&](const float* x, const uint16_t* cp, const float* pen) -> uint32_t {
            float best_sq = std::numeric_limits<float>::max();
            uint32_t best = 0;
            uint32_t k = 0;
            for (; k + 4 <= K_; k += 4) {
                if (k + 16 < K_) {
                    __builtin_prefetch(cp + static_cast<size_t>(k + 12) * D_, 0, 1);
                    __builtin_prefetch(cp + static_cast<size_t>(k + 14) * D_, 0, 1);
                }
                float d4[4];
                l2_sq_f32_fp16_4x(x,
                    cp + static_cast<size_t>(k)     * D_, cp + static_cast<size_t>(k + 1) * D_,
                    cp + static_cast<size_t>(k + 2) * D_, cp + static_cast<size_t>(k + 3) * D_,
                    D_, d4);
                if (pen) {
                    for (int b = 0; b < 4; ++b) {
                        const float d = d4[b] + pen[k + static_cast<uint32_t>(b)];
                        if (d < best_sq) { best_sq = d; best = k + static_cast<uint32_t>(b); }
                    }
                } else {
                    for (int b = 0; b < 4; ++b)
                        if (d4[b] < best_sq) { best_sq = d4[b]; best = k + static_cast<uint32_t>(b); }
                }
            }
            for (; k < K_; ++k) {
                float d = l2_sq_f32_fp16(x, cp + static_cast<size_t>(k) * D_, D_);
                if (pen) d += pen[k];
                if (d < best_sq) { best_sq = d; best = k; }
            }
            return best;
        };

        for (int iter = 0; iter < max_iter; ++iter) {
            const size_t ctot = static_cast<size_t>(K_) * D_;
            for (size_t i = 0; i < ctot; ++i) cent_fp16[i] = float_to_fp16(centroids_[i]);

            const float* pen_ptr = nullptr;
            if (balance_alpha > 0.0f && iter >= 1) {
                const float avg_cnt = static_cast<float>(n) / static_cast<float>(K_);
                for (uint32_t k = 0; k < K_; ++k)
                    bal_pen[k] = balance_alpha * (static_cast<float>(counts[k]) / avg_cnt - 1.0f);
                pen_ptr = bal_pen.data();
            }

            int any_changed = 0;
#pragma omp parallel for schedule(static) reduction(|:any_changed)
            for (size_t i = 0; i < n; ++i) {
                uint32_t best = nearest_fp16_local(data + idx[i] * D_, cent_fp16.data(), pen_ptr);
                if (best != assignments[i]) { assignments[i] = best; any_changed = 1; }
            }
            if (!any_changed && iter > 0) break;

            std::fill(new_centroids.begin(), new_centroids.end(), 0.f);
            std::fill(counts.begin(), counts.end(), 0u);
            for (size_t i = 0; i < n; ++i) {
                uint32_t k = assignments[i];
                float* c = new_centroids.data() + k * D_;
                const float* v = data + idx[i] * D_;
#if defined(__AVX512F__)
                { int d = 0;
                  for (; d + 16 <= D_; d += 16)
                      _mm512_storeu_ps(c+d, _mm512_add_ps(_mm512_loadu_ps(c+d), _mm512_loadu_ps(v+d)));
                  for (; d+8<=D_; d+=8)
                      _mm256_storeu_ps(c+d,_mm256_add_ps(_mm256_loadu_ps(c+d),_mm256_loadu_ps(v+d)));
                  for (; d+4<=D_; d+=4)
                      _mm_storeu_ps(c+d,_mm_add_ps(_mm_loadu_ps(c+d),_mm_loadu_ps(v+d)));
                  for (; d < D_; ++d) c[d] += v[d]; }
#elif defined(__AVX2__)
                { int d = 0;
                  for (; d + 8 <= D_; d += 8)
                      _mm256_storeu_ps(c+d, _mm256_add_ps(_mm256_loadu_ps(c+d), _mm256_loadu_ps(v+d)));
                  for (; d+4<=D_; d+=4)
                      _mm_storeu_ps(c+d,_mm_add_ps(_mm_loadu_ps(c+d),_mm_loadu_ps(v+d)));
                  for (; d < D_; ++d) c[d] += v[d]; }
#else
                for (int d = 0; d < D_; ++d) c[d] += v[d];
#endif
                ++counts[k];
            }
            for (uint32_t k = 0; k < K_; ++k) {
                float* c = new_centroids.data() + k * D_;
                if (counts[k] == 0) {
                    const size_t src = idx[(static_cast<size_t>(iter) * 1315423911u + static_cast<size_t>(k) * 2654435761u) % n];
                    memcpy(c, data + src * D_, static_cast<size_t>(D_) * sizeof(float));
                } else {
                    float inv = 1.f / counts[k];
#if defined(__AVX512F__)
                    { __m512 vinv = _mm512_set1_ps(inv); int d = 0;
                      for (; d + 16 <= D_; d += 16)
                          _mm512_storeu_ps(c+d, _mm512_mul_ps(_mm512_loadu_ps(c+d), vinv));
                      { __m256 vi8=_mm256_set1_ps(inv);
                        for (; d+8<=D_; d+=8)
                          _mm256_storeu_ps(c+d,_mm256_mul_ps(_mm256_loadu_ps(c+d),vi8)); }
                      { __m128 vi4=_mm_set1_ps(inv);
                        for (; d+4<=D_; d+=4)
                          _mm_storeu_ps(c+d,_mm_mul_ps(_mm_loadu_ps(c+d),vi4)); }
                      for (; d < D_; ++d) c[d] *= inv; }
#elif defined(__AVX2__)
                    { __m256 vinv = _mm256_set1_ps(inv); int d = 0;
                      for (; d + 8 <= D_; d += 8)
                          _mm256_storeu_ps(c+d, _mm256_mul_ps(_mm256_loadu_ps(c+d), vinv));
                      { __m128 vi4=_mm_set1_ps(inv);
                        for (; d+4<=D_; d+=4)
                          _mm_storeu_ps(c+d,_mm_mul_ps(_mm_loadu_ps(c+d),vi4)); }
                      for (; d < D_; ++d) c[d] *= inv; }
#else
                    for (int d = 0; d < D_; ++d) c[d] *= inv;
#endif
                }
                if (spherical) {
                    float n2 = 0.f;
                    for (int d = 0; d < D_; ++d) n2 += c[d] * c[d];
                    if (n2 > 1e-12f) {
                        float r = 1.f / std::sqrt(n2);
                        for (int d = 0; d < D_; ++d) c[d] *= r;
                    }
                }
            }
            centroids_.swap(new_centroids);
        }
    }

    // Weighted Lloyd's algorithm: same as train() but each sample i has weight weights[i].
    // High-weight samples contribute proportionally more to centroid positions.
    // Weights need not be normalised; zero weight excludes a sample entirely.
    // Used for anisotropic RoutingPQ training: weight by ||x_sub||^p to bias centroids
    // toward high-energy sub-vectors (more likely to be true nearest-neighbour directions).
    void train_weighted(const float* data, size_t N, const float* weights,
                        size_t max_train_pts = 262144, int max_iter = 25) {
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

        // Initialise centroids from random samples (weight-proportional would be ideal,
        // but uniform gives a reasonable starting point for small weight variance).
        std::mt19937_64 rng2(seed_ ^ 0xDEADBEEF);
        std::uniform_int_distribution<size_t> unif(0, n - 1);
        for (uint32_t k = 0; k < K_; ++k) {
            size_t src = idx[unif(rng2)];
            memcpy(centroids_.data() + k * D_, data + src * D_, D_ * sizeof(float));
        }

        std::vector<uint32_t> assignments(n, 0);
        std::vector<float>    new_centroids((size_t)K_ * D_);
        std::vector<float>    weight_sums(K_);

        for (int iter = 0; iter < max_iter; ++iter) {
            int any_changed = 0;
#pragma omp parallel for schedule(static) reduction(|:any_changed)
            for (size_t i = 0; i < n; ++i) {
                uint32_t best = nearest(data + idx[i] * D_);
                if (best != assignments[i]) { assignments[i] = best; any_changed = 1; }
            }
            if (!any_changed && iter > 0) break;

            std::fill(new_centroids.begin(), new_centroids.end(), 0.f);
            std::fill(weight_sums.begin(),   weight_sums.end(),   0.f);
            for (size_t i = 0; i < n; ++i) {
                uint32_t k = assignments[i];
                float w = weights[idx[i]];
                if (w <= 0.f) continue;
                float* c = new_centroids.data() + k * D_;
                const float* v = data + idx[i] * D_;
#if defined(__AVX512F__)
                { __m512 vw = _mm512_set1_ps(w); int d = 0;
                  for (; d + 16 <= D_; d += 16)
                      _mm512_storeu_ps(c+d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(v+d), _mm512_loadu_ps(c+d)));
                  { __m256 vw8=_mm256_set1_ps(w);
                    for (; d+8<=D_; d+=8)
                      _mm256_storeu_ps(c+d,_mm256_fmadd_ps(vw8,_mm256_loadu_ps(v+d),_mm256_loadu_ps(c+d))); }
                  { __m128 vw4=_mm_set1_ps(w);
                    for (; d+4<=D_; d+=4)
                      _mm_storeu_ps(c+d,_mm_fmadd_ps(vw4,_mm_loadu_ps(v+d),_mm_loadu_ps(c+d))); }
                  for (; d < D_; ++d) c[d] += w * v[d]; }
#elif defined(__AVX2__) && defined(__FMA__)
                { __m256 vw = _mm256_set1_ps(w); int d = 0;
                  for (; d + 8 <= D_; d += 8)
                      _mm256_storeu_ps(c+d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v+d), _mm256_loadu_ps(c+d)));
                  { __m128 vw4=_mm_set1_ps(w);
                    for (; d+4<=D_; d+=4)
                      _mm_storeu_ps(c+d,_mm_fmadd_ps(vw4,_mm_loadu_ps(v+d),_mm_loadu_ps(c+d))); }
                  for (; d < D_; ++d) c[d] += w * v[d]; }
#else
                for (int d = 0; d < D_; ++d) c[d] += w * v[d];
#endif
                weight_sums[k] += w;
            }
            for (uint32_t k = 0; k < K_; ++k) {
                if (weight_sums[k] <= 0.f) continue;
                float inv = 1.f / weight_sums[k];
                float* c = new_centroids.data() + k * D_;
#if defined(__AVX512F__)
                { __m512 vinv = _mm512_set1_ps(inv); int d = 0;
                  for (; d + 16 <= D_; d += 16)
                      _mm512_storeu_ps(c+d, _mm512_mul_ps(_mm512_loadu_ps(c+d), vinv));
                  { __m256 vi8=_mm256_set1_ps(inv);
                    for (; d+8<=D_; d+=8)
                      _mm256_storeu_ps(c+d,_mm256_mul_ps(_mm256_loadu_ps(c+d),vi8)); }
                  { __m128 vi4=_mm_set1_ps(inv);
                    for (; d+4<=D_; d+=4)
                      _mm_storeu_ps(c+d,_mm_mul_ps(_mm_loadu_ps(c+d),vi4)); }
                  for (; d < D_; ++d) c[d] *= inv; }
#elif defined(__AVX2__)
                { __m256 vinv = _mm256_set1_ps(inv); int d = 0;
                  for (; d + 8 <= D_; d += 8)
                      _mm256_storeu_ps(c+d, _mm256_mul_ps(_mm256_loadu_ps(c+d), vinv));
                  { __m128 vi4=_mm_set1_ps(inv);
                    for (; d+4<=D_; d+=4)
                      _mm_storeu_ps(c+d,_mm_mul_ps(_mm_loadu_ps(c+d),vi4)); }
                  for (; d < D_; ++d) c[d] *= inv; }
#else
                for (int d = 0; d < D_; ++d) c[d] *= inv;
#endif
            }
            centroids_.swap(new_centroids);
        }
    }

    // Assign each of the N vectors to its nearest centroid and write the cluster ID into ids[].
    void assign(const float* data, size_t N, uint32_t* ids) const {
        for (size_t i = 0; i < N; ++i)
            ids[i] = nearest(data + i * D_);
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
                _mm512_storeu_ps(out + d,
                    _mm512_sub_ps(_mm512_loadu_ps(x + d), _mm512_loadu_ps(c + d)));
                _mm512_storeu_ps(out + d + 16,
                    _mm512_sub_ps(_mm512_loadu_ps(x + d + 16), _mm512_loadu_ps(c + d + 16)));
            }
            if (d < D_)
                _mm512_storeu_ps(out + d,
                    _mm512_sub_ps(_mm512_loadu_ps(x + d), _mm512_loadu_ps(c + d)));
            return;
        }
#endif
#if defined(__AVX2__)
        if (D_ % 8 == 0) {
            for (int d = 0; d < D_; d += 8)
                _mm256_storeu_ps(out + d,
                    _mm256_sub_ps(_mm256_loadu_ps(x + d), _mm256_loadu_ps(c + d)));
            return;
        }
#endif
        for (int d = 0; d < D_; ++d) out[d] = x[d] - c[d];
    }

    const float* centroid(uint32_t id) const {
        return centroids_.data() + id * D_;
    }

    // Return the nearest centroid index. Public-facing wrapper used for beam seeding.
    uint32_t nearest_public(const float* x) const {
        return nearest(x);
    }

    // Return the nearest centroid index excluding exclude_id.
    // Used by SOAR to find the secondary cluster for the orthogonal residual component.
    uint32_t nearest_public_except(const float* x, uint32_t exclude_id) const {
        float best_dist = std::numeric_limits<float>::max();
        uint32_t best = exclude_id; // fallback: return exclude_id if K==1
        const float* cp = centroids_.data();
        constexpr int PREFETCH_DIST = 24;
        for (uint32_t k = 0; k < K_; ++k) {
            if (k == exclude_id) continue;
            if (k + PREFETCH_DIST < K_) {
                const float* pp = cp + (k + PREFETCH_DIST) * D_;
                __builtin_prefetch(pp,      0, 1);
                __builtin_prefetch(pp + 16, 0, 1);
            }
            float d = l2sq(x, cp + k * D_, D_);
            if (d < best_dist) { best_dist = d; best = k; }
        }
        return best;
    }

    // Return the nearest centroid using the fp16 centroid cache (built lazily on first call).
    // 4-way batch: l2_sq_f32_fp16_4x amortises the query load (D fp32 = 3.8KB for D=960)
    // across 4 centroids per call, ~2.5-3x speedup over single-call scan.
    // Prefetches 24 centroids ahead (absolute units) to hide DRAM latency.
    uint32_t nearest_fp16(const float* x) const {
        std::call_once(once_fp16_, [this]{ build_fp16_cache(); });
        float best_dist = std::numeric_limits<float>::max();
        uint32_t best = 0;
        const uint16_t* cp = centroids_fp16_.data();
        constexpr int PFAH = 24;
        uint32_t k = 0;
        // 4-way batch: amortise query loads (D fp32) across 4 fp16 centroids per call.
        for (; k + 4 <= K_; k += 4) {
            for (int pf = 0; pf < 4; ++pf) {
                uint32_t nxt = k + 4 + (uint32_t)pf + PFAH;
                if (nxt < K_)
                    __builtin_prefetch(cp + (size_t)nxt * D_, 0, 1);
            }
            float d4[4];
            l2_sq_f32_fp16_4x(x,
                cp + (size_t)k * D_,
                cp + (size_t)(k + 1) * D_,
                cp + (size_t)(k + 2) * D_,
                cp + (size_t)(k + 3) * D_,
                D_, d4);
            for (int b = 0; b < 4; ++b)
                if (d4[b] < best_dist) { best_dist = d4[b]; best = k + (uint32_t)b; }
        }
        // scalar tail for K not divisible by 4
        for (; k < K_; ++k) {
            if (k + PFAH < K_)
                __builtin_prefetch(cp + (size_t)(k + PFAH) * D_, 0, 1);
            float d = l2_sq_f32_fp16(x, cp + (size_t)k * D_, D_);
            if (d < best_dist) { best_dist = d; best = k; }
        }
        return best;
    }

    // MIPS (InnerProduct): nearest centroid minimizing -ip(x, centroid) via fp16 cache.
    uint32_t nearest_ip_fp16(const float* x) const {
        std::call_once(once_fp16_, [this]{ build_fp16_cache(); });
        float best_dist = std::numeric_limits<float>::max();
        uint32_t best = 0;
        const uint16_t* cp = centroids_fp16_.data();
        constexpr int PFAH = 24;
        uint32_t k = 0;
        for (; k + 4 <= K_; k += 4) {
            for (int pf = 0; pf < 4; ++pf) {
                uint32_t nxt = k + 4 + (uint32_t)pf + PFAH;
                if (nxt < K_)
                    __builtin_prefetch(cp + (size_t)nxt * D_, 0, 1);
            }
            float d4[4];
            ip_f32_fp16_4x(x,
                cp + (size_t)k * D_,
                cp + (size_t)(k + 1) * D_,
                cp + (size_t)(k + 2) * D_,
                cp + (size_t)(k + 3) * D_,
                D_, d4);
            for (int b = 0; b < 4; ++b) {
                float d = -d4[b];
                if (d < best_dist) { best_dist = d; best = k + (uint32_t)b; }
            }
        }
        for (; k < K_; ++k) {
            if (k + PFAH < K_)
                __builtin_prefetch(cp + (size_t)(k + PFAH) * D_, 0, 1);
            float d = -ip_f32_fp16(x, cp + (size_t)k * D_, D_);
            if (d < best_dist) { best_dist = d; best = k; }
        }
        return best;
    }

    static void quantize_query_u8_to(const float* __restrict x, int D, int Ds,
                                    float& q_step, float& q_min, uint8_t* __restrict u_q) {
        float qmin = x[0], qmax = x[0];
        for (int d = 1; d < D; ++d) {
            if (x[d] < qmin) qmin = x[d];
            if (x[d] > qmax) qmax = x[d];
        }
        q_min = qmin;
        q_step = (qmax - qmin > 1e-12f) ? ((qmax - qmin) / 127.0f) : 1.0f;
        const float q_inv = 1.0f / q_step;
        for (int d = 0; d < D; ++d) {
            int v = static_cast<int>((x[d] - qmin) * q_inv + 0.5f);
            u_q[d] = static_cast<uint8_t>(v < 0 ? 0 : (v > 127 ? 127 : v));
        }
        for (int d = D; d < Ds; ++d) u_q[d] = 0;
    }

    static uint8_t* quantize_query_u8(const float* __restrict x, int D, int Ds,
                                      float& q_step, float& q_min) {
        static thread_local std::vector<uint8_t> tl_uq;
        if ((int)tl_uq.size() < Ds) tl_uq.resize(static_cast<size_t>(Ds), 0);
        quantize_query_u8_to(x, D, Ds, q_step, q_min, tl_uq.data());
        return tl_uq.data();
    }

    // 4-way AVX-512VNNI / AVX2 SQ8 block scorer: computes L2^2 or -IP across `cnt` contiguous int8 rows.
    void score_sq8_block(const uint8_t* __restrict u_q, float q_step, float q_min, bool is_ip,
                         const int8_t* __restrict cbase, const float* __restrict csc,
                         const float* __restrict cisum, const float* __restrict cnorm,
                         uint32_t cnt, float* __restrict out_d) const {
        const int Ds = D_sq8_;
        uint32_t k = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        const __m256i ones = _mm256_set1_epi16(1);
        const __m128 vqstep = _mm_set1_ps(q_step);
        const __m128 vqmin  = _mm_set1_ps(q_min);
        const __m128 vm2    = _mm_set1_ps(-2.0f);
        auto fold512 = [](__m512i v) __attribute__((always_inline)) -> __m256i {
            return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti32x8_epi32(v, 1));
        };
        for (; k + 4 <= cnt; k += 4) {
            if (k + 16 < cnt) {
                for (int pf = 0; pf < 4; ++pf)
                    __builtin_prefetch(cbase + static_cast<size_t>(k + 12 + pf) * Ds, 0, 1);
            }
            const int8_t* p0 = cbase + static_cast<size_t>(k    ) * Ds;
            const int8_t* p1 = cbase + static_cast<size_t>(k + 1) * Ds;
            const int8_t* p2 = cbase + static_cast<size_t>(k + 2) * Ds;
            const int8_t* p3 = cbase + static_cast<size_t>(k + 3) * Ds;
            __m512i z0 = _mm512_setzero_si512(), z1 = _mm512_setzero_si512();
            __m512i z2 = _mm512_setzero_si512(), z3 = _mm512_setzero_si512();
            int d = 0;
            for (; d + 64 <= Ds; d += 64) {
                const __m512i qu = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q + d));
                z0 = _mm512_dpbusd_epi32(z0, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p0 + d)));
                z1 = _mm512_dpbusd_epi32(z1, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p1 + d)));
                z2 = _mm512_dpbusd_epi32(z2, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p2 + d)));
                z3 = _mm512_dpbusd_epi32(z3, qu, _mm512_loadu_si512(reinterpret_cast<const void*>(p3 + d)));
            }
            __m256i a0 = fold512(z0), a1 = fold512(z1), a2 = fold512(z2), a3 = fold512(z3);
            if (d + 32 <= Ds) {
                const __m256i qu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q + d));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + d))), ones));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + d))), ones));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + d))), ones));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(qu, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + d))), ones));
            }
            __m256i s01 = _mm256_hadd_epi32(a0, a1);
            __m256i s23 = _mm256_hadd_epi32(a2, a3);
            __m256i s0123 = _mm256_hadd_epi32(s01, s23);
            __m128 f0 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(s0123),
                                                       _mm256_extracti128_si256(s0123, 1)));
            __m128 ip0 = _mm_fmadd_ps(_mm_mul_ps(vqstep, _mm_loadu_ps(csc + k)), f0,
                                      _mm_mul_ps(vqmin, _mm_loadu_ps(cisum + k)));
            __m128 d0 = is_ip ? _mm_sub_ps(_mm_setzero_ps(), ip0)
                              : _mm_fmadd_ps(vm2, ip0, _mm_loadu_ps(cnorm + k));
            _mm_storeu_ps(out_d + k, d0);
        }
#elif defined(__AVX2__)
        const __m256i ones = _mm256_set1_epi16(1);
        const __m128 vqstep = _mm_set1_ps(q_step);
        const __m128 vqmin  = _mm_set1_ps(q_min);
        const __m128 vm2    = _mm_set1_ps(-2.0f);
        for (; k + 4 <= cnt; k += 4) {
            if (k + 16 < cnt) {
                for (int pf = 0; pf < 4; ++pf)
                    __builtin_prefetch(cbase + static_cast<size_t>(k + 12 + pf) * Ds, 0, 1);
            }
            const int8_t* p0 = cbase + static_cast<size_t>(k    ) * Ds;
            const int8_t* p1 = cbase + static_cast<size_t>(k + 1) * Ds;
            const int8_t* p2 = cbase + static_cast<size_t>(k + 2) * Ds;
            const int8_t* p3 = cbase + static_cast<size_t>(k + 3) * Ds;
            __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
            for (int d = 0; d < Ds; d += 32) {
                const __m256i qu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u_q + d));
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p0 + d))), ones));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p1 + d))), ones));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p2 + d))), ones));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(qu, _mm256_load_si256(reinterpret_cast<const __m256i*>(p3 + d))), ones));
            }
            __m256i s01 = _mm256_hadd_epi32(a0, a1);
            __m256i s23 = _mm256_hadd_epi32(a2, a3);
            __m256i s0123 = _mm256_hadd_epi32(s01, s23);
            __m128 f0 = _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(s0123),
                                                       _mm256_extracti128_si256(s0123, 1)));
            __m128 ip0 = _mm_fmadd_ps(_mm_mul_ps(vqstep, _mm_loadu_ps(csc + k)), f0,
                                      _mm_mul_ps(vqmin, _mm_loadu_ps(cisum + k)));
            __m128 d0 = is_ip ? _mm_sub_ps(_mm_setzero_ps(), ip0)
                              : _mm_fmadd_ps(vm2, ip0, _mm_loadu_ps(cnorm + k));
            _mm_storeu_ps(out_d + k, d0);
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

    // Wave 3: Flat 4-way AVX2 SQ8 coarse scoring across all K_ centroids (no heap inside loop).
    void score_all_sq8(const float* x, bool is_ip,
                       std::vector<std::pair<float, uint32_t>>& scores) const {
        std::call_once(once_sq8_, [this]{ build_sq8_cache(); });
        float q_step = 1.0f, q_min = 0.0f;
        const uint8_t* u_q = quantize_query_u8(x, D_, D_sq8_, q_step, q_min);
        static thread_local std::vector<float> tl_d;
        tl_d.resize(K_);
        score_sq8_block(u_q, q_step, q_min, is_ip,
                        centroids_sq8_.data(), centroids_sq8_scale_.data(),
                        centroids_sq8_isum_.data(), centroids_sq8_normsq_.data(),
                        K_, tl_d.data());
        scores.resize(K_);
        auto* sp = scores.data();
        for (uint32_t k = 0; k < K_; ++k) sp[k] = {tl_d[k], k};
    }

    // Pure SQ8 coarse top-n routing without fp16 rescore (for ScanTier when out_dists == nullptr).
    // 2-level CSR SQ8 routing is opt-in via AF_ROUTE_2L=1 (default off: loses ~0.009 recall on Angular).
    int nearest_n_sq8(const float* x, int n, uint32_t* out, bool is_ip = false,
                      bool force_2l = false) const {
        if (n <= 0) return 0;
        const int K = static_cast<int>(K_);
        if (K < 256) {
            return is_ip ? nearest_n_ip_fp16(x, n, out, nullptr)
                         : nearest_n_fp16(x, n, out, nullptr);
        }
        std::call_once(once_sq8_, [this]{ build_sq8_cache(); });
        n = std::min(n, K);
        using Entry = std::pair<float, uint32_t>;
        static thread_local std::vector<Entry> tl_scores;
        static const int use_2l_env = []() { const char* s = getenv("AF_ROUTE_2L"); return s ? atoi(s) : 0; }();
        const bool use_2l = force_2l || (use_2l_env != 0);
        if (use_2l && S_ > 0 && !super_sq8_.empty() && !members_sq8_.empty() && n <= K / 3) {
            float q_step = 1.0f, q_min = 0.0f;
            const uint8_t* u_q = quantize_query_u8(x, D_, D_sq8_, q_step, q_min);
            static thread_local std::vector<float> tl_sd, tl_fd;
            static thread_local std::vector<Entry> tl_sup;
            tl_sd.resize(S_);
            score_sq8_block(u_q, q_step, q_min, is_ip,
                            super_sq8_.data(), super_sq8_scale_.data(),
                            super_sq8_isum_.data(), super_sq8_normsq_.data(),
                            S_, tl_sd.data());
            tl_sup.resize(S_);
            for (uint32_t s = 0; s < S_; ++s) tl_sup[s] = {tl_sd[s], s};
            const int P = std::min<int>(static_cast<int>(S_),
                std::max(16, (n * static_cast<int>(S_) * 3) / (2 * K) + 14));
            if (P < static_cast<int>(S_))
                std::nth_element(tl_sup.begin(), tl_sup.begin() + P, tl_sup.end());
            tl_scores.clear();
            if ((int)tl_scores.capacity() < K) tl_scores.reserve(K_);
            for (int pi = 0; pi < P; ++pi) {
                const uint32_t s  = tl_sup[static_cast<size_t>(pi)].second;
                const uint32_t lo = super_off_[s], hi = super_off_[s + 1];
                const uint32_t cnt = hi - lo;
                if (cnt == 0) continue;
                tl_fd.resize(cnt);
                score_sq8_block(u_q, q_step, q_min, is_ip,
                                members_sq8_.data() + static_cast<size_t>(lo) * D_sq8_,
                                members_sq8_scale_.data() + lo,
                                members_sq8_isum_.data() + lo,
                                members_sq8_normsq_.data() + lo,
                                cnt, tl_fd.data());
                for (uint32_t i = 0; i < cnt; ++i)
                    tl_scores.push_back({tl_fd[i], super_members_[lo + i]});
            }
            const int tot = static_cast<int>(tl_scores.size());
            if (tot >= n) {
                if (n < tot)
                    std::nth_element(tl_scores.begin(), tl_scores.begin() + n, tl_scores.end());
                const int s_k = std::min(n, 32);
                std::partial_sort(tl_scores.begin(), tl_scores.begin() + s_k, tl_scores.begin() + n);
                for (int i = 0; i < n; ++i) out[i] = tl_scores[static_cast<size_t>(i)].second;
                return n;
            }
        }
        static thread_local std::vector<float> tl_d;
        tl_d.resize(K_);
        float q_step = 1.0f, q_min = 0.0f;
        const uint8_t* u_q = quantize_query_u8(x, D_, D_sq8_, q_step, q_min);
        score_sq8_block(u_q, q_step, q_min, is_ip,
                        centroids_sq8_.data(), centroids_sq8_scale_.data(),
                        centroids_sq8_isum_.data(), centroids_sq8_normsq_.data(),
                        K_, tl_d.data());
        select_top_n_fast(tl_d.data(), K, n, out, route_sort_k(32));
        return n;
    }

    static inline uint64_t pack_score_key(float d, uint32_t id) noexcept {
        if (d == 0.f) d = 0.f;
        uint32_t u;
        std::memcpy(&u, &d, 4);
        const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(u >> 31)) | 0x80000000u;
        return (static_cast<uint64_t>(u ^ mask) << 32) | static_cast<uint64_t>(id);
    }

    static inline void select_top_n_fast(const float* __restrict td, int K, int n,
                                           uint32_t* __restrict out, int sort_k) {
        static thread_local std::vector<uint64_t> tl_keys;
        tl_keys.clear();
        if (K >= 512 && n < K / 2) {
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
                const float inv_w = 255.0f / range;
                int b0[256] = {}, b1[256] = {}, b2[256] = {}, b3[256] = {};
                int hk = 0;
#if defined(__AVX2__)
                const __m256 vdmin = _mm256_set1_ps(dmin);
                const __m256 vinvw = _mm256_set1_ps(inv_w);
                const __m256i vzero = _mm256_setzero_si256();
                const __m256i v255  = _mm256_set1_epi32(255);
                for (; hk + 8 <= K; hk += 8) {
                    const __m256 x = _mm256_loadu_ps(td + hk);
                    const __m256i bi = _mm256_min_epi32(v255, _mm256_max_epi32(vzero,
                        _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(x, vdmin), vinvw))));
                    alignas(32) int idx8[8];
                    _mm256_store_si256(reinterpret_cast<__m256i*>(idx8), bi);
                    ++b0[idx8[0]]; ++b1[idx8[1]]; ++b2[idx8[2]]; ++b3[idx8[3]];
                    ++b0[idx8[4]]; ++b1[idx8[5]]; ++b2[idx8[6]]; ++b3[idx8[7]];
                }
#endif
                for (; hk < K; ++hk) {
                    int b = static_cast<int>((td[static_cast<size_t>(hk)] - dmin) * inv_w);
                    if (b < 0) b = 0;
                    else if (b > 255) b = 255;
                    ++b0[b];
                }
                int cum = 0, b_cut = 0;
                while (b_cut < 255) {
                    cum += b0[b_cut] + b1[b_cut] + b2[b_cut] + b3[b_cut];
                    if (cum >= n) break;
                    ++b_cut;
                }
                const float thresh = dmin + static_cast<float>(b_cut + 1) * (range / 255.0f) + 1e-5f * range;
                if (static_cast<int>(tl_keys.capacity()) < cum + 32)
                    tl_keys.reserve(static_cast<size_t>(cum + 32));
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
        if (n < static_cast<int>(tl_keys.size()))
            std::nth_element(tl_keys.begin(), tl_keys.begin() + n, tl_keys.end());
        const int s_k = std::min(n, sort_k);
        if (s_k > 1)
            std::partial_sort(tl_keys.begin(), tl_keys.begin() + s_k, tl_keys.begin() + n);
        for (int i = 0; i < n; ++i) out[i] = static_cast<uint32_t>(tl_keys[static_cast<size_t>(i)]);
    }

    static inline int route_sort_k(int def_k = 32) {
        static const int env_sk = []() -> int {
            const char* s = getenv("AF_ROUTE_SORTK");
            return s ? std::max(1, atoi(s)) : 0;
        }();
        return (env_sk > 0) ? env_sk : def_k;
    }

    // 4-query shared-centroid SQ8 block scorer: loads each centroid row once for 4 queries.
    void score_sq8_block_4q(const uint8_t* const u_q[4],
                            const float q_step[4], const float q_min[4], bool is_ip,
                            const int8_t* __restrict cbase, const float* __restrict csc,
                            const float* __restrict cisum, const float* __restrict cnorm,
                            uint32_t cnt, float* const out_d[4]) const {
        const int Ds = D_sq8_;
        uint32_t k = 0;
#if (defined(__AVX512VNNI__) && defined(__AVX512BW__)) || defined(__AVX2__)
        const __m128 vqstep4 = _mm_loadu_ps(q_step);
        const __m128 vqmin4  = _mm_loadu_ps(q_min);
        const __m128 vm2     = _mm_set1_ps(-2.0f);
        auto store_row = [&](uint32_t kk, __m128i dot4) __attribute__((always_inline)) {
            const __m128 f4   = _mm_cvtepi32_ps(dot4);
            const __m128 ip4  = _mm_fmadd_ps(_mm_mul_ps(vqstep4, _mm_set1_ps(csc[kk])), f4,
                                             _mm_mul_ps(vqmin4,  _mm_set1_ps(cisum[kk])));
            const __m128 d4   = is_ip ? _mm_sub_ps(_mm_setzero_ps(), ip4)
                                      : _mm_fmadd_ps(vm2, ip4, _mm_set1_ps(cnorm[kk]));
            alignas(16) float tmp[4];
            _mm_store_ps(tmp, d4);
            out_d[0][kk] = tmp[0];
            out_d[1][kk] = tmp[1];
            out_d[2][kk] = tmp[2];
            out_d[3][kk] = tmp[3];
        };
#endif
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        for (; k + 4 <= cnt; k += 4) {
            if (k + 16 < cnt) {
                __builtin_prefetch(cbase + static_cast<size_t>(k + 12) * Ds, 0, 1);
                __builtin_prefetch(cbase + static_cast<size_t>(k + 13) * Ds, 0, 1);
                __builtin_prefetch(cbase + static_cast<size_t>(k + 14) * Ds, 0, 1);
                __builtin_prefetch(cbase + static_cast<size_t>(k + 15) * Ds, 0, 1);
            }
            const int8_t* p0 = cbase + static_cast<size_t>(k)     * Ds;
            const int8_t* p1 = cbase + static_cast<size_t>(k + 1) * Ds;
            const int8_t* p2 = cbase + static_cast<size_t>(k + 2) * Ds;
            const int8_t* p3 = cbase + static_cast<size_t>(k + 3) * Ds;
            __m512i z00 = _mm512_setzero_si512(), z01 = _mm512_setzero_si512(),
                    z02 = _mm512_setzero_si512(), z03 = _mm512_setzero_si512();
            __m512i z10 = _mm512_setzero_si512(), z11 = _mm512_setzero_si512(),
                    z12 = _mm512_setzero_si512(), z13 = _mm512_setzero_si512();
            __m512i z20 = _mm512_setzero_si512(), z21 = _mm512_setzero_si512(),
                    z22 = _mm512_setzero_si512(), z23 = _mm512_setzero_si512();
            __m512i z30 = _mm512_setzero_si512(), z31 = _mm512_setzero_si512(),
                    z32 = _mm512_setzero_si512(), z33 = _mm512_setzero_si512();
            int d = 0;
            for (; d + 64 <= Ds; d += 64) {
                const __m512i c0 = _mm512_loadu_si512(reinterpret_cast<const void*>(p0 + d));
                const __m512i c1 = _mm512_loadu_si512(reinterpret_cast<const void*>(p1 + d));
                const __m512i c2 = _mm512_loadu_si512(reinterpret_cast<const void*>(p2 + d));
                const __m512i c3 = _mm512_loadu_si512(reinterpret_cast<const void*>(p3 + d));
                const __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[0] + d));
                z00 = _mm512_dpbusd_epi32(z00, q0, c0); z10 = _mm512_dpbusd_epi32(z10, q0, c1);
                z20 = _mm512_dpbusd_epi32(z20, q0, c2); z30 = _mm512_dpbusd_epi32(z30, q0, c3);
                const __m512i q1 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[1] + d));
                z01 = _mm512_dpbusd_epi32(z01, q1, c0); z11 = _mm512_dpbusd_epi32(z11, q1, c1);
                z21 = _mm512_dpbusd_epi32(z21, q1, c2); z31 = _mm512_dpbusd_epi32(z31, q1, c3);
                const __m512i q2 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[2] + d));
                z02 = _mm512_dpbusd_epi32(z02, q2, c0); z12 = _mm512_dpbusd_epi32(z12, q2, c1);
                z22 = _mm512_dpbusd_epi32(z22, q2, c2); z32 = _mm512_dpbusd_epi32(z32, q2, c3);
                const __m512i q3 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[3] + d));
                z03 = _mm512_dpbusd_epi32(z03, q3, c0); z13 = _mm512_dpbusd_epi32(z13, q3, c1);
                z23 = _mm512_dpbusd_epi32(z23, q3, c2); z33 = _mm512_dpbusd_epi32(z33, q3, c3);
            }
            if (d + 32 <= Ds) {
                constexpr __mmask64 km32 = 0x00000000FFFFFFFFULL;
                const __m512i c0 = _mm512_maskz_loadu_epi8(km32, p0 + d);
                const __m512i c1 = _mm512_maskz_loadu_epi8(km32, p1 + d);
                const __m512i c2 = _mm512_maskz_loadu_epi8(km32, p2 + d);
                const __m512i c3 = _mm512_maskz_loadu_epi8(km32, p3 + d);
                const __m512i q0 = _mm512_maskz_loadu_epi8(km32, u_q[0] + d);
                z00 = _mm512_dpbusd_epi32(z00, q0, c0); z10 = _mm512_dpbusd_epi32(z10, q0, c1);
                z20 = _mm512_dpbusd_epi32(z20, q0, c2); z30 = _mm512_dpbusd_epi32(z30, q0, c3);
                const __m512i q1 = _mm512_maskz_loadu_epi8(km32, u_q[1] + d);
                z01 = _mm512_dpbusd_epi32(z01, q1, c0); z11 = _mm512_dpbusd_epi32(z11, q1, c1);
                z21 = _mm512_dpbusd_epi32(z21, q1, c2); z31 = _mm512_dpbusd_epi32(z31, q1, c3);
                const __m512i q2 = _mm512_maskz_loadu_epi8(km32, u_q[2] + d);
                z02 = _mm512_dpbusd_epi32(z02, q2, c0); z12 = _mm512_dpbusd_epi32(z12, q2, c1);
                z22 = _mm512_dpbusd_epi32(z22, q2, c2); z32 = _mm512_dpbusd_epi32(z32, q2, c3);
                const __m512i q3 = _mm512_maskz_loadu_epi8(km32, u_q[3] + d);
                z03 = _mm512_dpbusd_epi32(z03, q3, c0); z13 = _mm512_dpbusd_epi32(z13, q3, c1);
                z23 = _mm512_dpbusd_epi32(z23, q3, c2); z33 = _mm512_dpbusd_epi32(z33, q3, c3);
            }
            alignas(16) int32_t d0[4], d1[4], d2[4], d3[4];
            hsum4_i32_avx512(z00, z01, z02, z03, d0);
            hsum4_i32_avx512(z10, z11, z12, z13, d1);
            hsum4_i32_avx512(z20, z21, z22, z23, d2);
            hsum4_i32_avx512(z30, z31, z32, z33, d3);
            store_row(k,     _mm_load_si128(reinterpret_cast<const __m128i*>(d0)));
            store_row(k + 1, _mm_load_si128(reinterpret_cast<const __m128i*>(d1)));
            store_row(k + 2, _mm_load_si128(reinterpret_cast<const __m128i*>(d2)));
            store_row(k + 3, _mm_load_si128(reinterpret_cast<const __m128i*>(d3)));
        }
        const __m256i ones = _mm256_set1_epi16(1);
        auto fold512 = [](__m512i v) __attribute__((always_inline)) -> __m256i {
            return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti32x8_epi32(v, 1));
        };
        auto hsum4_256 = [](__m256i x0, __m256i x1, __m256i x2, __m256i x3) __attribute__((always_inline)) -> __m128i {
            __m256i s01   = _mm256_hadd_epi32(x0, x1);
            __m256i s23   = _mm256_hadd_epi32(x2, x3);
            __m256i s0123 = _mm256_hadd_epi32(s01, s23);
            return _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
        };
        for (; k + 2 <= cnt; k += 2) {
            if (k + 12 < cnt) {
                __builtin_prefetch(cbase + static_cast<size_t>(k + 10) * Ds, 0, 1);
                __builtin_prefetch(cbase + static_cast<size_t>(k + 11) * Ds, 0, 1);
            }
            const int8_t* p0 = cbase + static_cast<size_t>(k)     * Ds;
            const int8_t* p1 = cbase + static_cast<size_t>(k + 1) * Ds;
            __m512i z00 = _mm512_setzero_si512(), z01 = _mm512_setzero_si512(),
                    z02 = _mm512_setzero_si512(), z03 = _mm512_setzero_si512();
            __m512i z10 = _mm512_setzero_si512(), z11 = _mm512_setzero_si512(),
                    z12 = _mm512_setzero_si512(), z13 = _mm512_setzero_si512();
            int d = 0;
            for (; d + 64 <= Ds; d += 64) {
                const __m512i c0 = _mm512_loadu_si512(reinterpret_cast<const void*>(p0 + d));
                const __m512i c1 = _mm512_loadu_si512(reinterpret_cast<const void*>(p1 + d));
                const __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[0] + d));
                z00 = _mm512_dpbusd_epi32(z00, q0, c0); z10 = _mm512_dpbusd_epi32(z10, q0, c1);
                const __m512i q1 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[1] + d));
                z01 = _mm512_dpbusd_epi32(z01, q1, c0); z11 = _mm512_dpbusd_epi32(z11, q1, c1);
                const __m512i q2 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[2] + d));
                z02 = _mm512_dpbusd_epi32(z02, q2, c0); z12 = _mm512_dpbusd_epi32(z12, q2, c1);
                const __m512i q3 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[3] + d));
                z03 = _mm512_dpbusd_epi32(z03, q3, c0); z13 = _mm512_dpbusd_epi32(z13, q3, c1);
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
            store_row(k,     hsum4_256(a00, a01, a02, a03));
            store_row(k + 1, hsum4_256(a10, a11, a12, a13));
        }
#elif defined(__AVX2__)
        const __m256i ones = _mm256_set1_epi16(1);
        auto hsum4_256 = [](__m256i x0, __m256i x1, __m256i x2, __m256i x3) __attribute__((always_inline)) -> __m128i {
            __m256i s01   = _mm256_hadd_epi32(x0, x1);
            __m256i s23   = _mm256_hadd_epi32(x2, x3);
            __m256i s0123 = _mm256_hadd_epi32(s01, s23);
            return _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
        };
        for (; k + 2 <= cnt; k += 2) {
            if (k + 12 < cnt) {
                __builtin_prefetch(cbase + static_cast<size_t>(k + 10) * Ds, 0, 1);
                __builtin_prefetch(cbase + static_cast<size_t>(k + 11) * Ds, 0, 1);
            }
            const int8_t* p0 = cbase + static_cast<size_t>(k)     * Ds;
            const int8_t* p1 = cbase + static_cast<size_t>(k + 1) * Ds;
            __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256(),
                    a02 = _mm256_setzero_si256(), a03 = _mm256_setzero_si256();
            __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256(),
                    a12 = _mm256_setzero_si256(), a13 = _mm256_setzero_si256();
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
            store_row(k,     hsum4_256(a00, a01, a02, a03));
            store_row(k + 1, hsum4_256(a10, a11, a12, a13));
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
    int nearest_n_sq8_4q(const float* const x[4], int n, uint32_t* const out[4],
                         bool is_ip = false) const {
        if (n <= 0) return 0;
        const int K = static_cast<int>(K_);
        static const int use_2l_env = []() { const char* s = getenv("AF_ROUTE_2L"); return s ? atoi(s) : 0; }();
        if (K < 256 || (use_2l_env != 0 && S_ > 0 && !super_sq8_.empty() && !members_sq8_.empty() && n <= K / 3)) {
            int ret = 0;
            for (int q = 0; q < 4; ++q) ret = nearest_n_sq8(x[q], n, out[q], is_ip, false);
            return ret;
        }
        std::call_once(once_sq8_, [this]{ build_sq8_cache(); });
        n = std::min(n, K);
        static thread_local std::vector<uint8_t> tl_uq4;
        static thread_local std::vector<float>   tl_d4;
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
        score_sq8_block_4q(uq_ptrs, q_step, q_min, is_ip,
                           centroids_sq8_.data(), centroids_sq8_scale_.data(),
                           centroids_sq8_isum_.data(), centroids_sq8_normsq_.data(),
                           K_, d_ptrs);

        const int s_k = route_sort_k(4);
        for (int q = 0; q < 4; ++q)
            select_top_n_fast(d_ptrs[q], K, n, out[q], s_k);
        return n;
    }

    // 8-query shared-centroid SQ8 block scorer: loads each centroid row once for 8 queries.
    void score_sq8_block_8q(const uint8_t* const u_q[8],
                            const float q_step[8], const float q_min[8], bool is_ip,
                            const int8_t* __restrict cbase, const float* __restrict csc,
                            const float* __restrict cisum, const float* __restrict cnorm,
                            uint32_t cnt, float* const out_d[8]) const {
        const int Ds = D_sq8_;
        uint32_t k = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
        auto store_row4 = [&](uint32_t kk, int off_q, __m128i dot4) __attribute__((always_inline)) {
            const __m128 vqs = _mm_loadu_ps(q_step + off_q);
            const __m128 vqm = _mm_loadu_ps(q_min + off_q);
            const __m128 vm2 = _mm_set1_ps(-2.0f);
            const __m128 f4  = _mm_cvtepi32_ps(dot4);
            const __m128 ip4 = _mm_fmadd_ps(_mm_mul_ps(vqs, _mm_set1_ps(csc[kk])), f4,
                                            _mm_mul_ps(vqm, _mm_set1_ps(cisum[kk])));
            const __m128 d4  = is_ip ? _mm_sub_ps(_mm_setzero_ps(), ip4)
                                     : _mm_fmadd_ps(vm2, ip4, _mm_set1_ps(cnorm[kk]));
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
            const int8_t* p0 = cbase + static_cast<size_t>(k)     * Ds;
            const int8_t* p1 = cbase + static_cast<size_t>(k + 1) * Ds;
            __m512i z00 = _mm512_setzero_si512(), z01 = _mm512_setzero_si512(),
                    z02 = _mm512_setzero_si512(), z03 = _mm512_setzero_si512(),
                    z04 = _mm512_setzero_si512(), z05 = _mm512_setzero_si512(),
                    z06 = _mm512_setzero_si512(), z07 = _mm512_setzero_si512();
            __m512i z10 = _mm512_setzero_si512(), z11 = _mm512_setzero_si512(),
                    z12 = _mm512_setzero_si512(), z13 = _mm512_setzero_si512(),
                    z14 = _mm512_setzero_si512(), z15 = _mm512_setzero_si512(),
                    z16 = _mm512_setzero_si512(), z17 = _mm512_setzero_si512();
            int d = 0;
            for (; d + 64 <= Ds; d += 64) {
                const __m512i c0 = _mm512_loadu_si512(reinterpret_cast<const void*>(p0 + d));
                const __m512i c1 = _mm512_loadu_si512(reinterpret_cast<const void*>(p1 + d));
                const __m512i q0 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[0] + d));
                z00 = _mm512_dpbusd_epi32(z00, q0, c0); z10 = _mm512_dpbusd_epi32(z10, q0, c1);
                const __m512i q1 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[1] + d));
                z01 = _mm512_dpbusd_epi32(z01, q1, c0); z11 = _mm512_dpbusd_epi32(z11, q1, c1);
                const __m512i q2 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[2] + d));
                z02 = _mm512_dpbusd_epi32(z02, q2, c0); z12 = _mm512_dpbusd_epi32(z12, q2, c1);
                const __m512i q3 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[3] + d));
                z03 = _mm512_dpbusd_epi32(z03, q3, c0); z13 = _mm512_dpbusd_epi32(z13, q3, c1);
                const __m512i q4 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[4] + d));
                z04 = _mm512_dpbusd_epi32(z04, q4, c0); z14 = _mm512_dpbusd_epi32(z14, q4, c1);
                const __m512i q5 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[5] + d));
                z05 = _mm512_dpbusd_epi32(z05, q5, c0); z15 = _mm512_dpbusd_epi32(z15, q5, c1);
                const __m512i q6 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[6] + d));
                z06 = _mm512_dpbusd_epi32(z06, q6, c0); z16 = _mm512_dpbusd_epi32(z16, q6, c1);
                const __m512i q7 = _mm512_loadu_si512(reinterpret_cast<const void*>(u_q[7] + d));
                z07 = _mm512_dpbusd_epi32(z07, q7, c0); z17 = _mm512_dpbusd_epi32(z17, q7, c1);
            }
            if (d + 32 <= Ds) {
                constexpr __mmask64 km32 = 0x00000000FFFFFFFFULL;
                const __m512i c0 = _mm512_maskz_loadu_epi8(km32, p0 + d);
                const __m512i c1 = _mm512_maskz_loadu_epi8(km32, p1 + d);
                const __m512i q0 = _mm512_maskz_loadu_epi8(km32, u_q[0] + d);
                z00 = _mm512_dpbusd_epi32(z00, q0, c0); z10 = _mm512_dpbusd_epi32(z10, q0, c1);
                const __m512i q1 = _mm512_maskz_loadu_epi8(km32, u_q[1] + d);
                z01 = _mm512_dpbusd_epi32(z01, q1, c0); z11 = _mm512_dpbusd_epi32(z11, q1, c1);
                const __m512i q2 = _mm512_maskz_loadu_epi8(km32, u_q[2] + d);
                z02 = _mm512_dpbusd_epi32(z02, q2, c0); z12 = _mm512_dpbusd_epi32(z12, q2, c1);
                const __m512i q3 = _mm512_maskz_loadu_epi8(km32, u_q[3] + d);
                z03 = _mm512_dpbusd_epi32(z03, q3, c0); z13 = _mm512_dpbusd_epi32(z13, q3, c1);
                const __m512i q4 = _mm512_maskz_loadu_epi8(km32, u_q[4] + d);
                z04 = _mm512_dpbusd_epi32(z04, q4, c0); z14 = _mm512_dpbusd_epi32(z14, q4, c1);
                const __m512i q5 = _mm512_maskz_loadu_epi8(km32, u_q[5] + d);
                z05 = _mm512_dpbusd_epi32(z05, q5, c0); z15 = _mm512_dpbusd_epi32(z15, q5, c1);
                const __m512i q6 = _mm512_maskz_loadu_epi8(km32, u_q[6] + d);
                z06 = _mm512_dpbusd_epi32(z06, q6, c0); z16 = _mm512_dpbusd_epi32(z16, q6, c1);
                const __m512i q7 = _mm512_maskz_loadu_epi8(km32, u_q[7] + d);
                z07 = _mm512_dpbusd_epi32(z07, q7, c0); z17 = _mm512_dpbusd_epi32(z17, q7, c1);
            }
            alignas(16) int32_t d00[4], d01[4], d10[4], d11[4];
            hsum4_i32_avx512(z00, z01, z02, z03, d00);
            hsum4_i32_avx512(z04, z05, z06, z07, d01);
            hsum4_i32_avx512(z10, z11, z12, z13, d10);
            hsum4_i32_avx512(z14, z15, z16, z17, d11);
            store_row4(k,     0, _mm_load_si128(reinterpret_cast<const __m128i*>(d00)));
            store_row4(k,     4, _mm_load_si128(reinterpret_cast<const __m128i*>(d01)));
            store_row4(k + 1, 0, _mm_load_si128(reinterpret_cast<const __m128i*>(d10)));
            store_row4(k + 1, 4, _mm_load_si128(reinterpret_cast<const __m128i*>(d11)));
        }
#endif
        if (k < cnt) {
            const uint32_t rem = cnt - k;
            float* out0[4] = {out_d[0] + k, out_d[1] + k, out_d[2] + k, out_d[3] + k};
            float* out1[4] = {out_d[4] + k, out_d[5] + k, out_d[6] + k, out_d[7] + k};
            const int8_t* cr = cbase + static_cast<size_t>(k) * Ds;
            score_sq8_block_4q(u_q,     q_step,     q_min,     is_ip, cr, csc + k, cisum + k, cnorm + k, rem, out0);
            score_sq8_block_4q(u_q + 4, q_step + 4, q_min + 4, is_ip, cr, csc + k, cisum + k, cnorm + k, rem, out1);
        }
    }

    // 8-query batched SQ8 coarse routing (bit-identical to 8x nearest_n_sq8).
    int nearest_n_sq8_8q(const float* const x[8], int n, uint32_t* const out[8],
                         bool is_ip = false,
                         uint64_t* score_ns = nullptr,
                         uint64_t* select_ns = nullptr) const {
        if (n <= 0) return 0;
        const int K = static_cast<int>(K_);
        static const int use_2l_env = []() { const char* s = getenv("AF_ROUTE_2L"); return s ? atoi(s) : 0; }();
        if (K < 256 || (use_2l_env != 0 && S_ > 0 && !super_sq8_.empty() && !members_sq8_.empty() && n <= K / 3)) {
            int ret = 0;
            for (int q = 0; q < 8; ++q) ret = nearest_n_sq8(x[q], n, out[q], is_ip, false);
            return ret;
        }
        std::call_once(once_sq8_, [this]{ build_sq8_cache(); });
        n = std::min(n, K);
        const auto tp0 = score_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        static thread_local std::vector<uint8_t> tl_uq8;
        static thread_local std::vector<float>   tl_d8;
        if ((int)tl_uq8.size() < 8 * D_sq8_) tl_uq8.resize(static_cast<size_t>(8) * D_sq8_, 0);
        if (tl_d8.size() < static_cast<size_t>(8) * K_) tl_d8.resize(static_cast<size_t>(8) * K_);
        float q_step[8], q_min[8];
        const uint8_t* uq_ptrs[8];
        float* d_ptrs[8];
        for (int q = 0; q < 8; ++q) {
            uint8_t* dst_u = tl_uq8.data() + static_cast<size_t>(q) * D_sq8_;
            quantize_query_u8_to(x[q], D_, D_sq8_, q_step[q], q_min[q], dst_u);
            uq_ptrs[q] = dst_u;
            d_ptrs[q] = tl_d8.data() + static_cast<size_t>(q) * K_;
        }
        score_sq8_block_8q(uq_ptrs, q_step, q_min, is_ip,
                           centroids_sq8_.data(), centroids_sq8_scale_.data(),
                           centroids_sq8_isum_.data(), centroids_sq8_normsq_.data(),
                           K_, d_ptrs);
        if (score_ns) {
            *score_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tp0).count());
        }

        const auto tp1 = select_ns ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const int s_k = route_sort_k(4);
        for (int q = 0; q < 8; ++q)
            select_top_n_fast(d_ptrs[q], K, n, out[q], s_k);
        if (select_ns) {
            *select_ns += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tp1).count());
        }
        return n;
    }

    // Wave 3: Fast SQ8 int8 coarse scan selecting top cand_n candidates, then exact fp16 rescore.
    int nearest_n_sq8_rerank(const float* x, int n, uint32_t* out,
                             float* out_dists = nullptr, bool is_ip = false) const {
        if (n <= 0) return 0;
        const int K = static_cast<int>(K_);
        if (K < 256) {
            return is_ip ? nearest_n_ip_fp16(x, n, out, out_dists)
                         : nearest_n_fp16(x, n, out, out_dists);
        }
        std::call_once(once_fp16_, [this]{ build_fp16_cache(); });
        n = std::min(n, K);
        const int cand_n = std::min(K, n + std::max(32, n / 4));

        using Entry = std::pair<float, uint32_t>;
        static thread_local std::vector<Entry> tl_cand;
        score_all_sq8(x, is_ip, tl_cand);
        if (cand_n < K)
            std::nth_element(tl_cand.begin(), tl_cand.begin() + cand_n, tl_cand.end());

        // Exact fp16 rescore of the cand_n candidates into final top-n heap.
        static thread_local std::vector<Entry> tl_top;
        tl_top.clear();
        if ((int)tl_top.capacity() < n) tl_top.reserve(static_cast<size_t>(n));
        auto push_top = [&](float d, uint32_t idx) {
            if ((int)tl_top.size() < n) {
                tl_top.push_back({d, idx});
                if ((int)tl_top.size() == n) std::make_heap(tl_top.begin(), tl_top.end());
            } else if (d < tl_top[0].first) {
                std::pop_heap(tl_top.begin(), tl_top.end());
                tl_top.back() = {d, idx};
                std::push_heap(tl_top.begin(), tl_top.end());
            }
        };
        const uint16_t* cp = centroids_fp16_.data();
        int ci = 0;
        for (; ci + 8 <= cand_n; ci += 8) {
            float d8[8];
            if (is_ip) {
                ip_f32_fp16_8x(x,
                    cp + (size_t)tl_cand[ci  ].second * D_, cp + (size_t)tl_cand[ci+1].second * D_,
                    cp + (size_t)tl_cand[ci+2].second * D_, cp + (size_t)tl_cand[ci+3].second * D_,
                    cp + (size_t)tl_cand[ci+4].second * D_, cp + (size_t)tl_cand[ci+5].second * D_,
                    cp + (size_t)tl_cand[ci+6].second * D_, cp + (size_t)tl_cand[ci+7].second * D_,
                    D_, d8);
                for (int b = 0; b < 8; ++b) push_top(-d8[b], tl_cand[ci + b].second);
            } else {
                l2_sq_f32_fp16_8x(x,
                    cp + (size_t)tl_cand[ci  ].second * D_, cp + (size_t)tl_cand[ci+1].second * D_,
                    cp + (size_t)tl_cand[ci+2].second * D_, cp + (size_t)tl_cand[ci+3].second * D_,
                    cp + (size_t)tl_cand[ci+4].second * D_, cp + (size_t)tl_cand[ci+5].second * D_,
                    cp + (size_t)tl_cand[ci+6].second * D_, cp + (size_t)tl_cand[ci+7].second * D_,
                    D_, d8);
                for (int b = 0; b < 8; ++b) push_top(d8[b], tl_cand[ci + b].second);
            }
        }
        for (; ci < cand_n; ++ci) {
            uint32_t id = tl_cand[ci].second;
            float d = is_ip ? -ip_f32_fp16(x, cp + (size_t)id * D_, D_)
                            : l2_sq_f32_fp16(x, cp + (size_t)id * D_, D_);
            push_top(d, id);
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
        std::call_once(once_fp16_, [this]{ build_fp16_cache(); });
        if (n <= 0) return 0;
        const int K = static_cast<int>(K_);
        n = std::min(n, K);
        using Entry = std::pair<float, uint32_t>;
        static thread_local std::vector<Entry> tl_heap;
        tl_heap.clear();
        if ((int)tl_heap.capacity() < n) tl_heap.reserve(static_cast<size_t>(n));
        const uint16_t* cp = centroids_fp16_.data();
        constexpr int PFAH = 24;
        auto push = [&](float d, uint32_t idx) {
            if ((int)tl_heap.size() < n) {
                tl_heap.push_back({d, idx});
                if ((int)tl_heap.size() == n) std::make_heap(tl_heap.begin(), tl_heap.end());
            } else if (d < tl_heap[0].first) {
                std::pop_heap(tl_heap.begin(), tl_heap.end());
                tl_heap.back() = {d, idx};
                std::push_heap(tl_heap.begin(), tl_heap.end());
            }
        };
        uint32_t k = 0;
        for (; k + 8 <= K_; k += 8) {
            for (int pf = 0; pf < 8; ++pf) {
                uint32_t nxt = k + 8 + (uint32_t)pf + PFAH;
                if (nxt < K_)
                    __builtin_prefetch(cp + (size_t)nxt * D_, 0, 1);
            }
            float d8[8];
            ip_f32_fp16_8x(x,
                cp + (size_t)k       * D_, cp + (size_t)(k + 1) * D_,
                cp + (size_t)(k + 2) * D_, cp + (size_t)(k + 3) * D_,
                cp + (size_t)(k + 4) * D_, cp + (size_t)(k + 5) * D_,
                cp + (size_t)(k + 6) * D_, cp + (size_t)(k + 7) * D_,
                D_, d8);
            for (int b = 0; b < 8; ++b) push(-d8[b], k + (uint32_t)b);
        }
        for (; k + 4 <= K_; k += 4) {
            float d4[4];
            ip_f32_fp16_4x(x,
                cp + (size_t)k       * D_, cp + (size_t)(k + 1) * D_,
                cp + (size_t)(k + 2) * D_, cp + (size_t)(k + 3) * D_,
                D_, d4);
            for (int b = 0; b < 4; ++b) push(-d4[b], k + (uint32_t)b);
        }
        for (; k < K_; ++k)
            push(-ip_f32_fp16(x, cp + (size_t)k * D_, D_), k);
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
        std::call_once(once_fp16_, [this]{ build_fp16_cache(); });
        if (n <= 0) return 0;
        const int K = static_cast<int>(K_);
        n = std::min(n, K);
        using Entry = std::pair<float, uint32_t>;
        static thread_local std::vector<Entry> tl_heap;
        tl_heap.clear();
        if ((int)tl_heap.capacity() < n) tl_heap.reserve(static_cast<size_t>(n));
        const uint16_t* cp = centroids_fp16_.data();
        constexpr int PFAH = 24;

        // Max-heap update: maintain top-n heap (max at tl_heap[0]).
        auto push = [&](float d, uint32_t idx) {
            if ((int)tl_heap.size() < n) {
                tl_heap.push_back({d, idx});
                if ((int)tl_heap.size() == n)
                    std::make_heap(tl_heap.begin(), tl_heap.end());
            } else if (d < tl_heap[0].first) {
                std::pop_heap(tl_heap.begin(), tl_heap.end());
                tl_heap.back() = {d, idx};
                std::push_heap(tl_heap.begin(), tl_heap.end());
            }
        };

        std::call_once(once_2level_, [this]{ build_2level(); });
        if (S_ > 0) {
            const uint16_t* mf  = members_fp16_.data();        // fine centroids in CSR (super) order
            const uint16_t* scp = super_centroids_fp16_.data();
            const uint32_t  S   = S_;
            struct SD { float dq; uint32_t s; };
            SD sd[256];   // S_ = round(sqrt(K)) ∈ [8,256]
            uint32_t s = 0;
            for (; s + 8 <= S; s += 8) {
                float d8[8];
                l2_sq_f32_fp16_8x(x,
                    scp + (size_t)s       * D_, scp + (size_t)(s + 1) * D_,
                    scp + (size_t)(s + 2) * D_, scp + (size_t)(s + 3) * D_,
                    scp + (size_t)(s + 4) * D_, scp + (size_t)(s + 5) * D_,
                    scp + (size_t)(s + 6) * D_, scp + (size_t)(s + 7) * D_,
                    D_, d8);
                for (uint32_t b = 0; b < 8; ++b) {
                    sd[s + b].dq = std::sqrt(d8[b]);
                    sd[s + b].s  = s + b;
                }
            }
            for (; s + 4 <= S; s += 4) {
                float d4[4];
                l2_sq_f32_fp16_4x(x,
                    scp + (size_t)s       * D_, scp + (size_t)(s + 1) * D_,
                    scp + (size_t)(s + 2) * D_, scp + (size_t)(s + 3) * D_,
                    D_, d4);
                for (uint32_t b = 0; b < 4; ++b) {
                    sd[s + b].dq = std::sqrt(d4[b]);
                    sd[s + b].s  = s + b;
                }
            }
            for (; s < S; ++s) {
                sd[s].dq = std::sqrt(l2_sq_f32_fp16(x, scp + (size_t)s * D_, D_));
                sd[s].s  = s;
            }
            std::sort(sd, sd + S, [](const SD& a, const SD& b) { return a.dq < b.dq; });
            constexpr float EPS = 2e-3f;   // guards fp16 rounding of dq (same as nearest_full_bounded)
            for (uint32_t i = 0; i < S; ++i) {
                const uint32_t ss = sd[i].s; const float dq = sd[i].dq;
                if ((int)tl_heap.size() == n) {
                    const float thr = std::sqrt(tl_heap[0].first);   // current n-th best distance
                    if (dq * (1.f - EPS) - super_radius_max_ > thr) break;    // global early break
                    if (dq * (1.f - EPS) - super_radius_[ss] > thr) continue; // per-super skip
                }
                const uint32_t lo = super_off_[ss], hi = super_off_[ss + 1];
                uint32_t m = lo;
                for (; m + 8 <= hi; m += 8) {
                    float d8[8];
                    l2_sq_f32_fp16_8x(x,
                        mf + (size_t)m       * D_, mf + (size_t)(m + 1) * D_,
                        mf + (size_t)(m + 2) * D_, mf + (size_t)(m + 3) * D_,
                        mf + (size_t)(m + 4) * D_, mf + (size_t)(m + 5) * D_,
                        mf + (size_t)(m + 6) * D_, mf + (size_t)(m + 7) * D_,
                        D_, d8);
                    for (uint32_t b = 0; b < 8; ++b) push(d8[b], super_members_[m + b]);
                }
                for (; m + 4 <= hi; m += 4) {
                    float d4[4];
                    l2_sq_f32_fp16_4x(x, mf + (size_t)m * D_,       mf + (size_t)(m + 1) * D_,
                                         mf + (size_t)(m + 2) * D_, mf + (size_t)(m + 3) * D_, D_, d4);
                    push(d4[0], super_members_[m]);     push(d4[1], super_members_[m + 1]);
                    push(d4[2], super_members_[m + 2]); push(d4[3], super_members_[m + 3]);
                }
                for (; m < hi; ++m)
                    push(l2_sq_f32_fp16(x, mf + (size_t)m * D_, D_), super_members_[m]);
            }
        } else {
            uint32_t k = 0;
            for (; k + 8 <= K_; k += 8) {
                for (int pf = 0; pf < 8; ++pf) {
                    uint32_t nxt = k + 8 + (uint32_t)pf + PFAH;
                    if (nxt < K_)
                        __builtin_prefetch(cp + (size_t)nxt * D_, 0, 1);
                }
                float d8[8];
                l2_sq_f32_fp16_8x(x,
                    cp + (size_t)k       * D_, cp + (size_t)(k + 1) * D_,
                    cp + (size_t)(k + 2) * D_, cp + (size_t)(k + 3) * D_,
                    cp + (size_t)(k + 4) * D_, cp + (size_t)(k + 5) * D_,
                    cp + (size_t)(k + 6) * D_, cp + (size_t)(k + 7) * D_,
                    D_, d8);
                for (int b = 0; b < 8; ++b) push(d8[b], k + (uint32_t)b);
            }
            for (; k + 4 <= K_; k += 4) {
                float d4[4];
                l2_sq_f32_fp16_4x(x,
                    cp + (size_t)k * D_,
                    cp + (size_t)(k + 1) * D_,
                    cp + (size_t)(k + 2) * D_,
                    cp + (size_t)(k + 3) * D_,
                    D_, d4);
                for (int b = 0; b < 4; ++b) push(d4[b], k + (uint32_t)b);
            }
            for (; k < K_; ++k)
                push(l2_sq_f32_fp16(x, cp + (size_t)k * D_, D_), k);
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
        const uint16_t* mf  = members_fp16_.data();        // fine centroids in CSR (super) order
        const uint16_t* scp = super_centroids_fp16_.data();
        const uint32_t S = S_;
        // 1) query-super distances (fp16), as sqrt for the triangle bound; sort ascending.
        struct SD { float dq; uint32_t s; };
        SD sd[256];
        for (uint32_t s = 0; s < S; ++s) {
            float dsq = l2_sq_f32_fp16(x, scp + (size_t)s * D_, D_);
            sd[s].dq = std::sqrt(dsq);
            sd[s].s  = s;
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
            for (; m + 4 <= hi; m += 4) {
                float d4[4];
                l2_sq_f32_fp16_4x(x, mf + (size_t)m * D_,       mf + (size_t)(m + 1) * D_,
                                     mf + (size_t)(m + 2) * D_, mf + (size_t)(m + 3) * D_, D_, d4);
                if (d4[0] < best_sq) { best_sq = d4[0]; best = super_members_[m];     }
                if (d4[1] < best_sq) { best_sq = d4[1]; best = super_members_[m + 1]; }
                if (d4[2] < best_sq) { best_sq = d4[2]; best = super_members_[m + 2]; }
                if (d4[3] < best_sq) { best_sq = d4[3]; best = super_members_[m + 3]; }
            }
            for (; m < hi; ++m) {
                float d = l2_sq_f32_fp16(x, mf + (size_t)m * D_, D_);
                if (d < best_sq) { best_sq = d; best = super_members_[m]; }
            }
        }
        return best;
    }

    // Return the nearest centroid via 2-level hierarchical search.
    // Finds the P closest super-centroids, then linear-scans all their member fine-centroids.
    // Falls back to nearest_fp16() when K < 64 (no super-structure built).
    // probe: number of super-centroids to expand (clamped to [1, 32]).
    uint32_t nearest_2level(const float* x, int probe = 4) const {
        std::call_once(once_2level_, [this]{ build_2level(); });
        if (S_ == 0) return nearest_fp16(x);
        constexpr int MAXP = 32;
        int P = probe < 1 ? 1 : (probe > MAXP ? MAXP : probe);
        if (P > (int)S_) P = (int)S_;
        // Full coverage (P == S_): every super expanded => every fine centroid scanned. Replace
        // the unconditional fp32 gather with an exact bound-pruned fp16 scan (same result, fewer
        // bytes touched). This is the routing case for all K<=1024 indices (S_ <= 32 = MAXP).
        if (P >= (int)S_) return nearest_full_bounded(x);
        float bestd[MAXP]; uint32_t besti[MAXP];
        for (int i = 0; i < P; ++i) { bestd[i] = std::numeric_limits<float>::max(); besti[i] = 0; }
        for (uint32_t s = 0; s < S_; ++s) {
            float d = l2_sq(x, super_centroids_.data() + (size_t)s * D_, D_);
            if (d < bestd[P - 1]) {
                int j = P - 1;
                while (j > 0 && bestd[j - 1] > d) { bestd[j] = bestd[j - 1]; besti[j] = besti[j - 1]; --j; }
                bestd[j] = d; besti[j] = s;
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
                if (d < best_dist) { best_dist = d; best = c; }
            }
        }
        return best;
    }

    // Pre-build the 2-level super-centroid structure. Called explicitly after training
    // to pay the build cost offline rather than on the first query.
    void buildCoarseQuantizer() const { std::call_once(once_2level_, [this]{ build_2level(); }); }

    uint32_t num_clusters() const { return K_; }
    int dim() const { return D_; }

    const std::vector<float>& centroids_data() const { return centroids_; }
    void set_centroids(std::vector<float>&& c) { centroids_ = std::move(c); }

    static float l2sq(const float* __restrict__ a, const float* __restrict__ b, int D) {
        return l2_sq(a, b, D);
    }

private:
    uint32_t K_;
    int D_;
    uint64_t seed_;
    std::vector<float> centroids_;
    mutable std::vector<uint16_t> centroids_fp16_;

    mutable uint32_t              S_ = 0;
    mutable std::vector<float>    super_centroids_;
    mutable std::vector<uint32_t> super_off_;
    mutable std::vector<uint32_t> super_members_;
    // Bound-pruning metadata (built alongside the 2-level structure):
    //   super_centroids_fp16_ : fp16 pack of super_centroids_ for fast query-super distance.
    //   super_radius_[s]      : max ||S_s - c_m|| over members m of super s (fp32, exact).
    //   super_radius_max_     : max_s super_radius_[s] (for the global early-break).
    mutable std::vector<uint16_t> super_centroids_fp16_;
    mutable std::vector<float>    super_radius_;
    mutable float                 super_radius_max_ = 0.f;
    // fp16 fine centroids re-packed in super-member (CSR) order, so each super's members form a
    // contiguous block: members_fp16_[super_off_[s]*D .. super_off_[s+1]*D). Scanned sequentially
    // in nearest_full_bounded so the hardware prefetcher stays effective even when pruning is weak
    // (e.g. angular data) — the bounded scan is then never slower than a flat scan. Position p in
    // this array maps back to the fine-centroid id via super_members_[p].
    mutable std::vector<uint16_t> members_fp16_;
    mutable std::once_flag        once_2level_;
    mutable std::once_flag        once_fp16_;
    mutable std::once_flag        once_sq8_;
    mutable int                   D_sq8_ = 0;
    mutable std::vector<int8_t, AlignedAlloc<int8_t, 64>> centroids_sq8_;
    mutable std::vector<float>    centroids_sq8_scale_;
    mutable std::vector<float>    centroids_sq8_isum_;
    mutable std::vector<float>    centroids_sq8_normsq_;
    mutable std::vector<int8_t, AlignedAlloc<int8_t, 64>> super_sq8_;
    mutable std::vector<float>    super_sq8_scale_;
    mutable std::vector<float>    super_sq8_isum_;
    mutable std::vector<float>    super_sq8_normsq_;
    mutable std::vector<int8_t, AlignedAlloc<int8_t, 64>> members_sq8_;
    mutable std::vector<float>    members_sq8_scale_;
    mutable std::vector<float>    members_sq8_isum_;
    mutable std::vector<float>    members_sq8_normsq_;

    static void quantize_sq8_rows(const float* src, uint32_t count, int D, int Ds,
                                  std::vector<int8_t, AlignedAlloc<int8_t, 64>>& codes,
                                  std::vector<float>& scales,
                                  std::vector<float>& isums,
                                  std::vector<float>& norms) {
        codes.assign(static_cast<size_t>(count) * Ds, 0);
        scales.assign(count, 1.0f);
        isums.assign(count, 0.0f);
        norms.assign(count, 0.0f);
        for (uint32_t k = 0; k < count; ++k) {
            const float* c = src + static_cast<size_t>(k) * D;
            float mabs = 0.0f, n2 = 0.0f;
            for (int d = 0; d < D; ++d) {
                float a = std::fabs(c[d]);
                if (a > mabs) mabs = a;
                n2 += c[d] * c[d];
            }
            const float sc  = (mabs > 1e-12f) ? (mabs / 127.0f) : 1.0f;
            const float inv = 1.0f / sc;
            int32_t isum = 0;
            int8_t* dst = codes.data() + static_cast<size_t>(k) * Ds;
            for (int d = 0; d < D; ++d) {
                long q = std::lround(c[d] * inv);
                int8_t qi = static_cast<int8_t>(q < -127 ? -127 : (q > 127 ? 127 : q));
                dst[d] = qi;
                isum += qi;
            }
            scales[k] = sc;
            isums[k]  = sc * static_cast<float>(isum);
            norms[k]  = n2;
        }
    }

    void build_sq8_cache() const {
        const int Ds = (D_ + 31) & ~31;
        D_sq8_ = Ds;
        quantize_sq8_rows(centroids_.data(), K_, D_, Ds,
                          centroids_sq8_, centroids_sq8_scale_,
                          centroids_sq8_isum_, centroids_sq8_normsq_);
        if (K_ >= 1024) {
            std::call_once(once_2level_, [this]{ build_2level(); });
            if (S_ > 0 && super_members_.size() == K_) {
                quantize_sq8_rows(super_centroids_.data(), S_, D_, Ds,
                                  super_sq8_, super_sq8_scale_,
                                  super_sq8_isum_, super_sq8_normsq_);
                members_sq8_.assign(static_cast<size_t>(K_) * Ds, 0);
                members_sq8_scale_.resize(K_);
                members_sq8_isum_.resize(K_);
                members_sq8_normsq_.resize(K_);
                for (uint32_t p = 0; p < K_; ++p) {
                    const uint32_t id = super_members_[p];
                    std::memcpy(members_sq8_.data() + static_cast<size_t>(p) * Ds,
                                centroids_sq8_.data() + static_cast<size_t>(id) * Ds,
                                static_cast<size_t>(Ds));
                    members_sq8_scale_[p]  = centroids_sq8_scale_[id];
                    members_sq8_isum_[p]   = centroids_sq8_isum_[id];
                    members_sq8_normsq_[p] = centroids_sq8_normsq_[id];
                }
            }
        }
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
            __m256i ph = _mm512_cvtps_ph(_mm512_loadu_ps(centroids_.data() + i),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_storeu_si256((__m256i*)(tmp.data() + i), ph);
        }
        for (; i < total; ++i) tmp[i] = float_to_fp16(centroids_[i]);
#elif defined(__F16C__)
        size_t i = 0;
        for (; i + 8 <= total; i += 8) {
            __m128i ph = _mm256_cvtps_ph(_mm256_loadu_ps(centroids_.data() + i),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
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
        if (K_ < 64) { S_ = 0; return; }
        uint32_t S = (uint32_t)std::lround(std::sqrt((double)K_));
        if (S < 8) S = 8; if (S > 256) S = 256;
        std::vector<float> sc((size_t)S * D_);
        for (uint32_t s = 0; s < S; ++s) {
            uint32_t src = (uint32_t)((uint64_t)s * K_ / S);
            std::memcpy(sc.data() + (size_t)s * D_, centroids_.data() + (size_t)src * D_,
                        (size_t)D_ * sizeof(float));
        }
        std::vector<uint32_t> assign(K_, 0);
        std::vector<float> newc((size_t)S * D_);
        std::vector<uint32_t> cnt(S);
        for (int iter = 0; iter < 8; ++iter) {
            bool changed = false;
            for (uint32_t c = 0; c < K_; ++c) {
                const float* cv = centroids_.data() + (size_t)c * D_;
                float bd = std::numeric_limits<float>::max(); uint32_t bs = 0;
                for (uint32_t s = 0; s < S; ++s) {
                    float d = l2_sq(cv, sc.data() + (size_t)s * D_, D_);
                    if (d < bd) { bd = d; bs = s; }
                }
                if (assign[c] != bs) { assign[c] = bs; changed = true; }
            }
            if (!changed && iter > 0) break;
            std::fill(newc.begin(), newc.end(), 0.f);
            std::fill(cnt.begin(), cnt.end(), 0u);
            for (uint32_t c = 0; c < K_; ++c) {
                float* acc = newc.data() + (size_t)assign[c] * D_;
                const float* cv = centroids_.data() + (size_t)c * D_;
#if defined(__AVX512F__)
                { int d = 0;
                  for (; d + 16 <= D_; d += 16)
                      _mm512_storeu_ps(acc+d, _mm512_add_ps(_mm512_loadu_ps(acc+d), _mm512_loadu_ps(cv+d)));
                  for (; d + 8 <= D_; d += 8)
                      _mm256_storeu_ps(acc+d,_mm256_add_ps(_mm256_loadu_ps(acc+d),_mm256_loadu_ps(cv+d)));
                  for (; d + 4 <= D_; d += 4)
                      _mm_storeu_ps(acc+d,_mm_add_ps(_mm_loadu_ps(acc+d),_mm_loadu_ps(cv+d)));
                  for (; d < D_; ++d) acc[d] += cv[d]; }
#elif defined(__AVX2__)
                { int d = 0;
                  for (; d + 8 <= D_; d += 8)
                      _mm256_storeu_ps(acc+d, _mm256_add_ps(_mm256_loadu_ps(acc+d), _mm256_loadu_ps(cv+d)));
                  for (; d + 4 <= D_; d += 4)
                      _mm_storeu_ps(acc+d,_mm_add_ps(_mm_loadu_ps(acc+d),_mm_loadu_ps(cv+d)));
                  for (; d < D_; ++d) acc[d] += cv[d]; }
#else
                for (int d = 0; d < D_; ++d) acc[d] += cv[d];
#endif
                ++cnt[assign[c]];
            }
            for (uint32_t s = 0; s < S; ++s) {
                if (cnt[s] == 0) {
                    std::memcpy(newc.data() + (size_t)s * D_,
                                centroids_.data() + (size_t)(s % K_) * D_,
                                (size_t)D_ * sizeof(float));
                    continue;
                }
                float inv = 1.f / cnt[s];
                float* acc = newc.data() + (size_t)s * D_;
#if defined(__AVX512F__)
                { __m512 vinv = _mm512_set1_ps(inv); int d = 0;
                  for (; d + 16 <= D_; d += 16)
                      _mm512_storeu_ps(acc+d, _mm512_mul_ps(_mm512_loadu_ps(acc+d), vinv));
                  { __m256 vi8=_mm256_set1_ps(inv);
                    for (; d + 8 <= D_; d += 8)
                      _mm256_storeu_ps(acc+d,_mm256_mul_ps(_mm256_loadu_ps(acc+d),vi8)); }
                  { __m128 vi4=_mm_set1_ps(inv);
                    for (; d + 4 <= D_; d += 4)
                      _mm_storeu_ps(acc+d,_mm_mul_ps(_mm_loadu_ps(acc+d),vi4)); }
                  for (; d < D_; ++d) acc[d] *= inv; }
#elif defined(__AVX2__)
                { __m256 vinv = _mm256_set1_ps(inv); int d = 0;
                  for (; d + 8 <= D_; d += 8)
                      _mm256_storeu_ps(acc+d, _mm256_mul_ps(_mm256_loadu_ps(acc+d), vinv));
                  { __m128 vi4=_mm_set1_ps(inv);
                    for (; d + 4 <= D_; d += 4)
                      _mm_storeu_ps(acc+d,_mm_mul_ps(_mm_loadu_ps(acc+d),vi4)); }
                  for (; d < D_; ++d) acc[d] *= inv; }
#else
                for (int d = 0; d < D_; ++d) acc[d] *= inv;
#endif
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
            for (size_t i = 0; i < tot; ++i) sf[i] = float_to_fp16(super_centroids_[i]);
            super_centroids_fp16_.swap(sf);
        }
        // fp16 fine centroids re-packed in CSR (super-member) order for contiguous L2 scans.
        // Gather the exact fp16 bytes from centroids_fp16_ (not a fresh float->fp16 conversion) so
        // members_fp16_[p] is bit-identical to what nearest_fp16 scans — the bounded scan then
        // returns the identical centroid a flat fp16 scan would (verified mism=0).
        std::call_once(once_fp16_, [this]{ build_fp16_cache(); });
        {
            std::vector<uint16_t> mf((size_t)K_ * D_);
            for (uint32_t p = 0; p < K_; ++p)
                std::memcpy(mf.data() + (size_t)p * D_,
                            centroids_fp16_.data() + (size_t)super_members_[p] * D_,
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
                __builtin_prefetch(pp,      0, 1);
                __builtin_prefetch(pp + 16, 0, 1);
            }
            float d = l2sq(x, cp + k * D_, D_);
            if (d < best_dist) { best_dist = d; best = k; }
        }
        return best;
    }
};

} // namespace ArcFlare
