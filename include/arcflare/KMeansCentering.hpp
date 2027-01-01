// include/arcflare/KMeansCentering.hpp
// Cache-adaptive quantized medoid entry router (QuantizedMedoidRouter / e-means).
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
#include <istream>
#include <mutex>
#include <numeric>
#include <ostream>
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
                accum_vec(mean_.data(), train_q.data() + i * static_cast<size_t>(D), D);
            }
            scale_vec(mean_.data(), 1.0f / static_cast<float>(M), D);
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
                accum_vec(new_cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D),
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
                    scale_vec(dst, 1.0f / static_cast<float>(cnt[k]), D);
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
                accum_vec(new_sup.data() + static_cast<size_t>(c_assign[k]) * static_cast<size_t>(D),
                          cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D), D);
                ++s_cnt[c_assign[k]];
            }
            for (uint32_t s = 0; s < S; ++s) {
                float* dst = new_sup.data() + static_cast<size_t>(s) * static_cast<size_t>(D);
                if (s_cnt[s] == 0) {
                    std::memcpy(dst, cent.data() + static_cast<size_t>(s % K) * static_cast<size_t>(D),
                                static_cast<size_t>(D) * sizeof(float));
                } else {
                    scale_vec(dst, 1.0f / static_cast<float>(s_cnt[s]), D);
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

    __attribute__((noinline, cold)) void serialize(std::ostream& os) const {
        auto wr = [&](const auto& v) { os.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        auto wr_vec = [&](const auto& vec) {
            const uint64_t n = static_cast<uint64_t>(vec.size());
            wr(n);
            if (n > 0) {
                os.write(reinterpret_cast<const char*>(vec.data()), static_cast<std::streamsize>(n * sizeof(vec[0])));
            }
        };
        constexpr uint32_t kMagic = 0x524D4641u; // "AFMR"
        constexpr uint32_t kVer = 1u;
        wr(kMagic);
        wr(kVer);
        wr(K_);
        wr(S_);
        wr(D_);
        wr(d_pad_);
        wr(seeds_per_cluster_);
        wr(super_probe_);
        wr(lo_);
        wr(step_);
        const int32_t m = static_cast<int32_t>(metric_);
        wr(m);
        wr_vec(centroids_sq8_);
        wr_vec(super_sq8_);
        wr_vec(c_nsq_);
        wr_vec(super_nsq_);
        wr_vec(mean_);
        wr_vec(medoid_ids_);
        wr_vec(cluster_seeds_);
        wr_vec(super_off_);
    }

    __attribute__((noinline, cold)) bool deserialize(std::istream& is, size_t max_node_id) {
        clear();
        auto rd = [&](auto& v) -> bool {
            is.read(reinterpret_cast<char*>(&v), sizeof(v));
            return static_cast<bool>(is);
        };
        auto rd_vec = [&](auto& vec, uint64_t max_elems) -> bool {
            uint64_t n = 0;
            if (!rd(n) || n > max_elems) return false;
            vec.resize(static_cast<size_t>(n));
            if (n == 0) return true;
            is.read(reinterpret_cast<char*>(vec.data()), static_cast<std::streamsize>(n * sizeof(vec[0])));
            return static_cast<bool>(is);
        };
        uint32_t magic = 0, ver = 0;
        int32_t m = -1;
        if (!rd(magic) || !rd(ver) || magic != 0x524D4641u || ver != 1u) return false;
        if (!rd(K_) || !rd(S_) || !rd(D_) || !rd(d_pad_) || !rd(seeds_per_cluster_) || !rd(super_probe_) || !rd(lo_) ||
            !rd(step_) || !rd(m)) {
            clear();
            return false;
        }
        if (K_ == 0 || K_ > 65536u || D_ <= 0 || D_ > 65536 || d_pad_ < D_ || (d_pad_ % 64) != 0 ||
            seeds_per_cluster_ < 1 || seeds_per_cluster_ > 64 || !std::isfinite(lo_) || !(step_ > 0.0f) ||
            !std::isfinite(step_) || m < 0 || m > 2 || S_ > K_) {
            clear();
            return false;
        }
        metric_ = static_cast<Metric>(m);
        const uint64_t k_dp = static_cast<uint64_t>(K_) * static_cast<uint64_t>(d_pad_);
        const uint64_t s_dp = static_cast<uint64_t>(S_) * static_cast<uint64_t>(d_pad_);
        const uint64_t max_seeds = static_cast<uint64_t>(K_) * static_cast<uint64_t>(seeds_per_cluster_);
        if (!rd_vec(centroids_sq8_, k_dp) || centroids_sq8_.size() != k_dp || !rd_vec(super_sq8_, s_dp) ||
            super_sq8_.size() != s_dp || !rd_vec(c_nsq_, K_) || (!c_nsq_.empty() && c_nsq_.size() != K_) ||
            !rd_vec(super_nsq_, S_) || (!super_nsq_.empty() && super_nsq_.size() != S_) ||
            !rd_vec(mean_, static_cast<uint64_t>(D_)) || (!mean_.empty() && mean_.size() != static_cast<size_t>(D_)) ||
            !rd_vec(medoid_ids_, K_) || medoid_ids_.size() != K_ || !rd_vec(cluster_seeds_, max_seeds) ||
            (!cluster_seeds_.empty() && cluster_seeds_.size() != max_seeds) ||
            !rd_vec(super_off_, S_ > 0 ? static_cast<uint64_t>(S_) + 1u : 0u)) {
            clear();
            return false;
        }
        if (S_ > 0) {
            if (super_off_.size() != static_cast<size_t>(S_) + 1u || super_off_[0] != 0 || super_off_[S_] != K_) {
                clear();
                return false;
            }
            for (uint32_t s = 0; s < S_; ++s) {
                if (super_off_[s] > super_off_[s + 1]) {
                    clear();
                    return false;
                }
            }
            if (super_probe_ > S_) {
                clear();
                return false;
            }
        }
        for (uint32_t id : medoid_ids_) {
            if (id != UINT32_MAX && static_cast<size_t>(id) >= max_node_id) {
                clear();
                return false;
            }
        }
        for (uint32_t id : cluster_seeds_) {
            if (id != UINT32_MAX && static_cast<size_t>(id) >= max_node_id) {
                clear();
                return false;
            }
        }
        return true;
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
        scale_vec(v, inv, D);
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
                accum_vec(mean_.data(), train_data.data() + i * static_cast<size_t>(D), D);
            }
            scale_vec(mean_.data(), 1.0f / static_cast<float>(M), D);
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
                accum_vec(new_cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D),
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
                    scale_vec(dst, 1.0f / static_cast<float>(cnt[k]), D);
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
                accum_vec(new_sup.data() + static_cast<size_t>(c_assign[k]) * static_cast<size_t>(D),
                          cent.data() + static_cast<size_t>(k) * static_cast<size_t>(D), D);
                ++s_cnt[c_assign[k]];
            }
            for (uint32_t s = 0; s < S; ++s) {
                float* dst = new_sup.data() + static_cast<size_t>(s) * static_cast<size_t>(D);
                if (s_cnt[s] == 0) {
                    std::memcpy(dst, cent.data() + static_cast<size_t>(s % K) * static_cast<size_t>(D),
                                static_cast<size_t>(D) * sizeof(float));
                } else {
                    scale_vec(dst, 1.0f / static_cast<float>(s_cnt[s]), D);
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

    static void accum_vec(float* dst, const float* src, int D) noexcept {
        for (int d = 0; d < D; ++d) dst[d] += src[d];
    }
    static void scale_vec(float* dst, float s, int D) noexcept {
        for (int d = 0; d < D; ++d) dst[d] *= s;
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
