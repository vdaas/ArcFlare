#pragma once
// include/arcflare/RuntimeTuning.hpp
// Header-only runtime dataset profiling, E-Means medoid entry selection, and prefetch calibration.

#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/ArcFlare.hpp"
#include "arcflare/SIMDUtils.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace ArcFlare {

namespace detail {

template <typename Q = Quantization> inline constexpr Quantization quantUint7() noexcept {
    if constexpr (requires { Q::Uint7; }) {
        return Q::Uint7;
    } else {
        return static_cast<Quantization>(6);
    }
}

inline uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline float evalDist(const float* a, const float* b, int dim, Metric metric) noexcept {
    if (metric == Metric::InnerProduct || metric == Metric::Cosine) {
        return -ip_f32(a, b, dim);
    }
    return l2_sq(a, b, dim);
}

} // namespace detail

// -----------------------------------------------------------------------------
// 1. DatasetProfile & profileDataset
// -----------------------------------------------------------------------------

struct DatasetProfile {
    size_t n_vectors = 0;
    size_t n_sampled = 0;
    int dim = 0;
    Metric metric = Metric::L2;

    // Normalized participation ratio in (0, 1]: higher => more isotropic / higher intrinsic rank.
    float participation_ratio = 1.0f;
    // Relative contrast (mean_dist / min_dist) over sampled probes: ~1.0 => isotropic, >1.5 => clustered.
    float rel_contrast_1 = 1.0f;
    // Coefficient of variation of per-dimension (and 16-dim block) variances: >1.0 => strongly anisotropic.
    float d16_skew = 0.0f;

    Quantization recommendQuantizer() const noexcept {
        if (metric == Metric::Hamming) {
            return Quantization::Auto;
        }
        if ((metric == Metric::InnerProduct && dim <= 256) || d16_skew > 1.0f) {
            return Quantization::PerDimSQ8;
        }
        if (rel_contrast_1 < 1.30f && participation_ratio > 0.40f) {
            return detail::quantUint7();
        }
        return Quantization::SQ4U;
    }
};

inline DatasetProfile profileDataset(const float* data, size_t n, int dim, Metric metric = Metric::L2,
                                     uint64_t seed = 42) {
    DatasetProfile prof;
    prof.n_vectors = n;
    prof.dim = dim;
    prof.metric = metric;

    if (!data || n == 0 || dim <= 0 || metric == Metric::Hamming) {
        return prof;
    }

    constexpr size_t kMaxSamples = 16000;
    const size_t s_cnt = std::min(n, kMaxSamples);
    prof.n_sampled = s_cnt;

    std::vector<size_t> sample_idx(s_cnt);
    if (s_cnt == n) {
        std::iota(sample_idx.begin(), sample_idx.end(), size_t(0));
    } else {
        uint64_t rng = seed;
        for (size_t i = 0; i < s_cnt; ++i) {
            // Deterministic stratified + jittered sampling across [0, n).
            const size_t lo = (i * n) / s_cnt;
            const size_t hi = ((i + 1) * n) / s_cnt;
            const size_t span = (hi > lo) ? (hi - lo) : 1;
            sample_idx[i] = lo + (detail::splitmix64(rng) % span);
        }
    }

    // Per-dimension mean and variance for d16_skew.
    std::vector<double> mean(static_cast<size_t>(dim), 0.0);
    std::vector<double> m2(static_cast<size_t>(dim), 0.0);
    for (size_t i = 0; i < s_cnt; ++i) {
        const float* v = data + sample_idx[i] * static_cast<size_t>(dim);
        const double inv_i = 1.0 / static_cast<double>(i + 1);
        for (int d = 0; d < dim; ++d) {
            const double x = static_cast<double>(v[d]);
            const double delta = x - mean[d];
            mean[d] += delta * inv_i;
            m2[d] += delta * (x - mean[d]);
        }
    }

    std::vector<double> var(static_cast<size_t>(dim), 0.0);
    double var_sum = 0.0;
    for (int d = 0; d < dim; ++d) {
        var[d] = (s_cnt > 1) ? (m2[d] / static_cast<double>(s_cnt - 1)) : 0.0;
        var_sum += var[d];
    }
    const double var_mean = var_sum / static_cast<double>(dim);
    if (var_mean > 1e-12) {
        double var_sq_diff = 0.0;
        for (int d = 0; d < dim; ++d) {
            const double diff = var[d] - var_mean;
            var_sq_diff += diff * diff;
        }
        const double dim_cv = std::sqrt(var_sq_diff / static_cast<double>(dim)) / var_mean;

        // Also compute 16-dim block energy skew so block-level anisotropy is captured.
        const int n_blocks = (dim + 15) / 16;
        double block_sq_diff = 0.0;
        const double block_mean = var_sum / static_cast<double>(n_blocks);
        for (int b = 0; b < n_blocks; ++b) {
            double b_sum = 0.0;
            const int d_end = std::min(dim, (b + 1) * 16);
            for (int d = b * 16; d < d_end; ++d) b_sum += var[d];
            const double diff = b_sum - block_mean;
            block_sq_diff += diff * diff;
        }
        const double block_cv =
            (n_blocks > 1 && block_mean > 1e-12) ? (std::sqrt(block_sq_diff / n_blocks) / block_mean) : 0.0;
        prof.d16_skew = static_cast<float>(std::max(dim_cv, block_cv));
    } else {
        prof.d16_skew = 0.0f;
    }

    // Participation ratio from centered Gram matrix of M <= 128 samples:
    // PR = (tr(G)^2 / ||G||_F^2) / M, capturing both cluster collapse and subspace rank.
    const size_t gram_m = std::min<size_t>(s_cnt, 128);
    if (gram_m >= 2) {
        std::vector<float, AlignedAlloc<float, 64>> centered(gram_m * static_cast<size_t>(dim));
        for (size_t i = 0; i < gram_m; ++i) {
            const size_t si = (i * s_cnt) / gram_m;
            const float* src = data + sample_idx[si] * static_cast<size_t>(dim);
            float* dst = centered.data() + i * static_cast<size_t>(dim);
            for (int d = 0; d < dim; ++d) {
                dst[d] = src[d] - static_cast<float>(mean[d]);
            }
        }
        double tr = 0.0;
        double frob2 = 0.0;
        for (size_t i = 0; i < gram_m; ++i) {
            const float* xi = centered.data() + i * static_cast<size_t>(dim);
            const double gii = static_cast<double>(ip_f32(xi, xi, dim));
            tr += gii;
            frob2 += gii * gii;
            for (size_t j = i + 1; j < gram_m; ++j) {
                const float* xj = centered.data() + j * static_cast<size_t>(dim);
                const double gij = static_cast<double>(ip_f32(xi, xj, dim));
                frob2 += 2.0 * gij * gij;
            }
        }
        if (frob2 > 1e-18) {
            const double pr_raw = (tr * tr) / frob2;
            prof.participation_ratio = static_cast<float>(std::clamp(pr_raw / static_cast<double>(gram_m), 0.0, 1.0));
        }
    }

    // Relative contrast (mean_dist / min_dist) over up to 64 probes against up to 2048 reference vectors.
    const size_t ref_cnt = std::min<size_t>(s_cnt, 2048);
    const size_t probe_cnt = std::min<size_t>(ref_cnt, 64);
    if (ref_cnt >= 4 && probe_cnt >= 1) {
        double rc_sum = 0.0;
        size_t rc_valid = 0;
        for (size_t p = 0; p < probe_cnt; ++p) {
            const size_t q_local = (p * ref_cnt) / probe_cnt;
            const float* q = data + sample_idx[q_local] * static_cast<size_t>(dim);
            double d_min = std::numeric_limits<double>::max();
            double d_sum = 0.0;
            size_t cnt = 0;
            for (size_t r = 0; r < ref_cnt; ++r) {
                if (r == q_local) continue;
                const float* x = data + sample_idx[r] * static_cast<size_t>(dim);
                float d = (metric == Metric::InnerProduct || metric == Metric::Cosine)
                              ? l2_sq(q, x, dim) // geometric contrast in embedding space
                              : l2_sq(q, x, dim);
                d = std::sqrt(std::max(0.0f, d));
                if (d > 1e-7f) {
                    d_min = std::min(d_min, static_cast<double>(d));
                }
                d_sum += static_cast<double>(d);
                ++cnt;
            }
            if (cnt > 0 && d_min < std::numeric_limits<double>::max() && d_min > 1e-7) {
                rc_sum += (d_sum / static_cast<double>(cnt)) / d_min;
                ++rc_valid;
            }
        }
        if (rc_valid > 0) {
            prof.rel_contrast_1 = static_cast<float>(rc_sum / static_cast<double>(rc_valid));
        }
    }

    return prof;
}

// -----------------------------------------------------------------------------
// 2. MedoidEntrySelector (E-Means)
// -----------------------------------------------------------------------------

class MedoidEntrySelector {
public:
    static constexpr int kMinK = 16;
    static constexpr int kMaxK = 64;
    static constexpr int kDefaultIters = 5;

    MedoidEntrySelector() = default;

    void clear() noexcept {
        k_ = 0;
        dim_ = 0;
        metric_ = Metric::L2;
        medoid_ids_.clear();
        medoid_vecs_.clear();
        medoid_inv_norms_.clear();
    }

    void build(const float* data, size_t n, int dim, Metric metric = Metric::L2, int k = 32, uint64_t seed = 42) {
        clear();
        if (!data || n == 0 || dim <= 0 || metric == Metric::Hamming) {
            return;
        }

        dim_ = dim;
        metric_ = metric;
        k_ = std::clamp(k, kMinK, kMaxK);
        if (n < static_cast<size_t>(k_)) {
            k_ = static_cast<int>(n);
        }

        std::vector<float, AlignedAlloc<float, 64>> centroids(static_cast<size_t>(k_) * dim_, 0.0f);
        std::vector<uint32_t> counts(static_cast<size_t>(k_), 0);

        // Deterministic stratified initialization.
        uint64_t rng = seed;
        for (int c = 0; c < k_; ++c) {
            const size_t lo = (static_cast<size_t>(c) * n) / static_cast<size_t>(k_);
            const size_t hi = (static_cast<size_t>(c + 1) * n) / static_cast<size_t>(k_);
            const size_t span = (hi > lo) ? (hi - lo) : 1;
            const size_t idx = lo + (detail::splitmix64(rng) % span);
            std::memcpy(centroids.data() + static_cast<size_t>(c) * dim_, data + idx * static_cast<size_t>(dim_),
                        static_cast<size_t>(dim_) * sizeof(float));
        }

        // Mini-Batch K-Means: 5 iterations.
        const size_t batch_size = std::min<size_t>(n, std::max<size_t>(256, static_cast<size_t>(k_) * 16));
        std::vector<int> assign(batch_size);
        std::vector<size_t> batch_idx(batch_size);

        for (int iter = 0; iter < kDefaultIters; ++iter) {
            for (size_t b = 0; b < batch_size; ++b) {
                batch_idx[b] = (batch_size == n) ? b : (detail::splitmix64(rng) % n);
                const float* x = data + batch_idx[b] * static_cast<size_t>(dim_);
                int best_c = 0;
                float best_d = std::numeric_limits<float>::max();
                for (int c = 0; c < k_; ++c) {
                    const float d =
                        detail::evalDist(x, centroids.data() + static_cast<size_t>(c) * dim_, dim_, metric_);
                    if (d < best_d) {
                        best_d = d;
                        best_c = c;
                    }
                }
                assign[b] = best_c;
            }

            for (size_t b = 0; b < batch_size; ++b) {
                const int c = assign[b];
                counts[c] += 1;
                const float eta = 1.0f / static_cast<float>(counts[c]);
                const float one_minus_eta = 1.0f - eta;
                const float* x = data + batch_idx[b] * static_cast<size_t>(dim_);
                float* cp = centroids.data() + static_cast<size_t>(c) * dim_;
                for (int d = 0; d < dim_; ++d) {
                    cp[d] = one_minus_eta * cp[d] + eta * x[d];
                }
            }
        }

        // Snap each centroid to its nearest actual dataset medoid (unique when n >= k_).
        const size_t snap_n = std::min<size_t>(n, 16384);
        std::vector<size_t> snap_idx(snap_n);
        if (snap_n == n) {
            std::iota(snap_idx.begin(), snap_idx.end(), size_t(0));
        } else {
            for (size_t i = 0; i < snap_n; ++i) {
                snap_idx[i] = (i * n) / snap_n;
            }
        }

        medoid_ids_.resize(static_cast<size_t>(k_));
        medoid_vecs_.resize(static_cast<size_t>(k_) * dim_);
        medoid_inv_norms_.resize(static_cast<size_t>(k_), 1.0f);

        std::vector<uint8_t> used(snap_n, 0);
        for (int c = 0; c < k_; ++c) {
            const float* cp = centroids.data() + static_cast<size_t>(c) * dim_;
            size_t best_si = 0;
            float best_d = std::numeric_limits<float>::max();
            for (size_t si = 0; si < snap_n; ++si) {
                if (used[si]) continue;
                const float* x = data + snap_idx[si] * static_cast<size_t>(dim_);
                const float d = detail::evalDist(cp, x, dim_, metric_);
                if (d < best_d) {
                    best_d = d;
                    best_si = si;
                }
            }
            used[best_si] = 1;
            const uint32_t id = static_cast<uint32_t>(snap_idx[best_si]);
            medoid_ids_[c] = id;
            float* dst = medoid_vecs_.data() + static_cast<size_t>(c) * dim_;
            std::memcpy(dst, data + static_cast<size_t>(id) * dim_, static_cast<size_t>(dim_) * sizeof(float));
            if (metric_ == Metric::Cosine) {
                const float norm2 = ip_f32(dst, dst, dim_);
                medoid_inv_norms_[c] = (norm2 > 1e-12f) ? (1.0f / std::sqrt(norm2)) : 1.0f;
            }
        }
    }

    // 1-scan SIMD routing over 64B-aligned contiguous medoids. Returns number of IDs written.
    int selectEntries(const float* query, int top_m, uint32_t* out_ids) const noexcept {
        if (!query || !out_ids || top_m <= 0 || k_ <= 0) {
            return 0;
        }
        const int m = std::min(top_m, k_);
        std::pair<float, uint32_t> scored[kMaxK];

        const float* base = medoid_vecs_.data();
        for (int c = 0; c < k_; ++c) {
            if (c + 1 < k_) {
                __builtin_prefetch(base + static_cast<size_t>(c + 1) * dim_, 0, 3);
            }
            const float* mp = base + static_cast<size_t>(c) * dim_;
            float d = 0.0f;
            if (metric_ == Metric::InnerProduct) {
                d = -ip_f32(query, mp, dim_);
            } else if (metric_ == Metric::Cosine) {
                d = -ip_f32(query, mp, dim_) * medoid_inv_norms_[c];
            } else {
                d = l2_sq(query, mp, dim_);
            }
            scored[c] = {d, medoid_ids_[c]};
        }

        std::partial_sort(scored, scored + m, scored + k_,
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        for (int i = 0; i < m; ++i) {
            out_ids[i] = scored[i].second;
        }
        return m;
    }

    int numMedoids() const noexcept { return k_; }
    int dim() const noexcept { return dim_; }
    Metric metric() const noexcept { return metric_; }
    const uint32_t* medoidIds() const noexcept { return medoid_ids_.data(); }
    const float* medoidVecs() const noexcept { return medoid_vecs_.data(); }

private:
    int k_ = 0;
    int dim_ = 0;
    Metric metric_ = Metric::L2;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> medoid_ids_;
    std::vector<float, AlignedAlloc<float, 64>> medoid_vecs_;
    std::vector<float, AlignedAlloc<float, 64>> medoid_inv_norms_;
};

// -----------------------------------------------------------------------------
// 3. PrefetchCalibration & calibratePrefetch
// -----------------------------------------------------------------------------

struct PrefetchCalibration {
    int pf_ahead = 4;         // bounded in [1, 16]
    int coloc_pf_bytes = 256; // bounded in [64, 512], multiple of 64
    double best_ns_per_vec = 0.0;
    double elapsed_ms = 0.0;
};

inline PrefetchCalibration calibratePrefetch(const float* data = nullptr, size_t n = 0, int dim = 128,
                                             uint64_t seed = 42) {
    PrefetchCalibration res;
    const auto t_start = std::chrono::steady_clock::now();

    constexpr size_t kNumOffsets = 256;
    const int eff_dim = (dim > 0) ? dim : 128;
    const size_t row_bytes = static_cast<size_t>(eff_dim) * sizeof(float);

    // Use provided data if large enough; otherwise allocate a 16 MiB cache-busting scratch buffer.
    std::vector<uint8_t, AlignedAlloc<uint8_t, 64>> scratch;
    const uint8_t* base = nullptr;
    size_t n_rows = 0;
    size_t stride_bytes = row_bytes;

    if (data && n >= kNumOffsets) {
        base = reinterpret_cast<const uint8_t*>(data);
        n_rows = n;
    } else {
        stride_bytes = std::max<size_t>(512, (row_bytes + 63) & ~size_t(63));
        n_rows = (size_t(16) << 20) / stride_bytes;
        scratch.resize(n_rows * stride_bytes, 0x3F);
        base = scratch.data();
    }

    uint32_t offsets[kNumOffsets];
    uint64_t rng = seed;
    for (size_t i = 0; i < kNumOffsets; ++i) {
        offsets[i] = static_cast<uint32_t>(detail::splitmix64(rng) % n_rows);
    }

    constexpr int kPfAheadCandidates[] = {4, 2, 8};
    constexpr int kColocBytesCandidates[] = {256, 64, 128, 512};
    constexpr int kRepeats = 128;
    constexpr int kTrials = 5;

    auto bench_pair = [&](int pf_ahead, int coloc_bytes) -> double {
        const size_t read_bytes = std::min(static_cast<size_t>(coloc_bytes), stride_bytes);
        double trial_ns[kTrials];
        volatile uint64_t sink = 0;

        // Warmup 1 pass to stabilize instruction/TLB state.
        {
            uint64_t acc = 0;
            for (size_t i = 0; i < kNumOffsets; ++i) {
                const uint8_t* p = base + static_cast<size_t>(offsets[i]) * stride_bytes;
                for (size_t off = 0; off < read_bytes; off += 64) {
                    acc += *reinterpret_cast<const uint64_t*>(p + off);
                }
            }
            sink ^= acc;
        }

        for (int t = 0; t < kTrials; ++t) {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t acc = 0;
            for (int rep = 0; rep < kRepeats; ++rep) {
                for (size_t i = 0; i < kNumOffsets; ++i) {
                    if (i + static_cast<size_t>(pf_ahead) < kNumOffsets) {
                        const uint8_t* pf_p = base + static_cast<size_t>(offsets[i + pf_ahead]) * stride_bytes;
                        for (size_t off = 0; off < static_cast<size_t>(coloc_bytes); off += 64) {
                            __builtin_prefetch(pf_p + off, 0, 1);
                        }
                    }
                    const uint8_t* p = base + static_cast<size_t>(offsets[i]) * stride_bytes;
                    for (size_t off = 0; off < read_bytes; off += 64) {
                        acc += *reinterpret_cast<const uint64_t*>(p + off);
                    }
                }
            }
            sink ^= acc;
            const auto t1 = std::chrono::steady_clock::now();
            const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
            trial_ns[t] = ns / static_cast<double>(kRepeats * kNumOffsets);
        }
        std::sort(trial_ns, trial_ns + kTrials);
        return trial_ns[kTrials / 2]; // median of 5
    };

    // Coordinate-descent: 1) select coloc_pf_bytes at pf_ahead=4, 2) select pf_ahead at best_coloc.
    double best_ns = bench_pair(4, 256);
    int best_pf = 4;
    int best_coloc = 256;

    for (int cb : kColocBytesCandidates) {
        if (cb == 256) continue;
        const double ns = bench_pair(4, cb);
        if (ns < best_ns * 0.85) {
            best_ns = ns;
            best_coloc = cb;
        }
    }

    for (int pf : kPfAheadCandidates) {
        if (pf == 4) continue;
        const double ns = bench_pair(pf, best_coloc);
        if (ns < best_ns * 0.85) {
            best_ns = ns;
            best_pf = pf;
        }
    }

    res.pf_ahead = std::clamp(best_pf, 1, 16);
    res.coloc_pf_bytes = std::clamp(best_coloc, 64, 512);
    res.best_ns_per_vec = best_ns;
    const auto t_end = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return res;
}

} // namespace ArcFlare
