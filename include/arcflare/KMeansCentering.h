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
#include "arcflare/SIMDUtils.h"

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
    void train(const float* data, size_t N, size_t max_train_pts = 262144, int max_iter = 25) {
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

        for (int iter = 0; iter < max_iter; ++iter) {
            int any_changed = 0;
#pragma omp parallel for schedule(static) reduction(|:any_changed)
            for (size_t i = 0; i < n; ++i) {
                uint32_t best = nearest(data + idx[i] * D_);
                if (best != assignments[i]) { assignments[i] = best; any_changed = 1; }
            }
            if (!any_changed && iter > 0) break;

            std::fill(new_centroids.begin(), new_centroids.end(), 0.f);
            std::fill(counts.begin(), counts.end(), 0u);
            for (size_t i = 0; i < n; ++i) {
                uint32_t k = assignments[i];
                float* c = new_centroids.data() + k * D_;
                const float* v = data + idx[i] * D_;
                for (int d = 0; d < D_; ++d) c[d] += v[d];
                ++counts[k];
            }
            for (uint32_t k = 0; k < K_; ++k) {
                if (counts[k] == 0) continue;
                float inv = 1.f / counts[k];
                float* c = new_centroids.data() + k * D_;
                for (int d = 0; d < D_; ++d) c[d] *= inv;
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
                for (int d = 0; d < D_; ++d) c[d] += w * v[d];
                weight_sums[k] += w;
            }
            for (uint32_t k = 0; k < K_; ++k) {
                if (weight_sums[k] <= 0.f) continue;
                float inv = 1.f / weight_sums[k];
                float* c = new_centroids.data() + k * D_;
                for (int d = 0; d < D_; ++d) c[d] *= inv;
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

    // Return the top-n nearest centroids using fp16 cache, sorted ascending by distance.
    // 4-way batch: l2_sq_f32_fp16_4x amortises query loads across 4 centroids per call.
    // out must hold at least n entries. If out_dists != nullptr it receives the corresponding
    // distances (same length as out). Returns actual count written (min(n, K_)).
    int nearest_n_fp16(const float* x, int n, uint32_t* out, float* out_dists = nullptr) const {
        std::call_once(once_fp16_, [this]{ build_fp16_cache(); });
        if (n <= 0) return 0;
        const int K = static_cast<int>(K_);
        n = std::min(n, K);
        using Entry = std::pair<float, uint32_t>;
        std::vector<Entry> heap;
        heap.reserve(static_cast<size_t>(n));
        const uint16_t* cp = centroids_fp16_.data();
        constexpr int PFAH = 24;

        // Max-heap update: maintain top-n heap (max at heap[0]).
        auto push = [&](float d, uint32_t idx) {
            if ((int)heap.size() < n) {
                heap.push_back({d, idx});
                if ((int)heap.size() == n)
                    std::make_heap(heap.begin(), heap.end());
            } else if (d < heap[0].first) {
                std::pop_heap(heap.begin(), heap.end());
                heap.back() = {d, idx};
                std::push_heap(heap.begin(), heap.end());
            }
        };

        uint32_t k = 0;
        // 4-way batch: amortise query loads across 4 fp16 centroids per call.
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
            for (int b = 0; b < 4; ++b) push(d4[b], k + (uint32_t)b);
        }
        // scalar tail
        for (; k < K_; ++k) {
            if (k + PFAH < K_)
                __builtin_prefetch(cp + (size_t)(k + PFAH) * D_, 0, 1);
            push(l2_sq_f32_fp16(x, cp + (size_t)k * D_, D_), k);
        }

        std::sort_heap(heap.begin(), heap.end());
        const int cnt = static_cast<int>(heap.size());
        for (int i = 0; i < cnt; ++i) {
            out[i] = heap[i].second;
            if (out_dists) out_dists[i] = heap[i].first;
        }
        return cnt;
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
    mutable std::once_flag        once_2level_;
    mutable std::once_flag        once_fp16_;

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
                for (int d = 0; d < D_; ++d) acc[d] += cv[d];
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
                for (int d = 0; d < D_; ++d) acc[d] *= inv;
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
