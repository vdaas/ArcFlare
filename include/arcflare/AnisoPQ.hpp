#pragma once
// include/arcflare/AnisoPQ.hpp
// Score-aware Anisotropic Vector Quantization for RoutingPQ (ScaNN; Guo et al. 2020,
// "Accelerating Large-Scale Inference with Anisotropic Vector Quantization").
//
// The RoutingPQ codebook minimizes squared-L2 reconstruction, which is score-agnostic:
// it spends equal error budget on the component of the residual parallel to the datapoint
// (which directly perturbs <q,x>) and the orthogonal component (which mostly does not).
// AVQ reweights the loss:
//     L(x, x̃) = Σ_s ||r_s||²  +  w · ( Σ_s <r_s, x_s> )²      r_s = x_s − c_{code_s}
// where the parallel term uses the FULL datapoint direction (coupling all M subspaces),
// w = (η−1)/||x||², and η = (d−1)·T²/(1−T²)  (score threshold T, dimension d = M·D_sub).
// Because the parallel term couples subspaces, assignment is done by coordinate descent
// over subspaces and the per-cluster centroid update is the closed-form (D_sub×D_sub)
// solve of Thm 4.2:  ( Σ_i I + w_i s_i s_iᵀ ) c = Σ_i (1 + w_i(P⁻ᵢ + ||s_i||²)) s_i.
//
// avq_threshold = NaN selects the historical per-subspace min-L2 path (rpq_train_minL2 +
// rpq_encode_minL2), which is bit-identical to plain per-subspace k-means.

#include <vector>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <random>
#include <utility>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include "arcflare/KMeansCentering.hpp"
#include "arcflare/RoutingPQ.hpp"

namespace ArcFlare {

// η = (d−1)·T²/(1−T²) for angular/normalized score-aware loss. Guarded for T²≥1.
inline double avq_eta(int d_used, float T) {
    double Tsq = (double)T * (double)T;
    if (!(Tsq < 1.0)) return 1.0;
    return (double)(d_used - 1) * Tsq / (1.0 - Tsq);
}

// ---- Baseline (min-L2) RoutingPQ training / encoding ------------------------------------
// Per-subspace Lloyd k-means; seed convention (s+1000) matches the historical code path so
// avq_threshold=NaN reproduces the previous codebook bit-for-bit on identical input data.
inline void rpq_train_minL2(const std::vector<std::vector<float>>& sub_data,
                            size_t N, int M, int D_sub, int K,
                            std::vector<float>& codebook,
                            size_t max_train = 262144, int iters = 25) {
    codebook.assign((size_t)M * K * D_sub, 0.f);
    for (int s = 0; s < M; ++s) {
        KMeansCentering km(K, D_sub, (uint64_t)(s + 1000));
        km.train(sub_data[s].data(), N, max_train, iters);
        const float* c = km.centroids_data().data();
        std::copy(c, c + (size_t)K * D_sub, codebook.data() + (size_t)s * K * D_sub);
    }
}

// Min-L2 encode via gpq4_encode_sub (K = ROUTING_PQ_K = 16). codes:[N*M], normsq:[N].
inline void rpq_encode_minL2(const std::vector<std::vector<float>>& sub_data,
                             size_t N, int M, int D_sub, int K,
                             const std::vector<float>& codebook,
                             const std::vector<char>& alive,
                             std::vector<uint8_t>& codes, std::vector<float>& normsq) {
    (void)K;
    codes.assign((size_t)N * M, uint8_t(0));
    normsq.assign(N, 0.f);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1024)
#endif
    for (size_t i = 0; i < N; ++i) {
        if (!alive[i]) continue;
        float ns = 0.f;
        for (int s = 0; s < M; ++s) {
            const float* sv = sub_data[s].data() + i * (size_t)D_sub;
            const float* cb = codebook.data() + (size_t)s * ROUTING_PQ_K * D_sub;
            float recon = 0.f;
            codes[i * (size_t)M + s] = gpq4_encode_sub(sv, cb, D_sub, recon);
            ns += recon;
        }
        normsq[i] = ns;
    }
}

// ---- AVQ internals ----------------------------------------------------------------------
// Small dense SPD solve A x = b (A row-major DxD, D small) via Gaussian elimination with
// partial pivoting. Returns false if singular.
inline bool avq_solve(double* A, double* b, int D, float* out) {
    for (int col = 0; col < D; ++col) {
        int piv = col; double best = std::fabs(A[col * D + col]);
        for (int r = col + 1; r < D; ++r) {
            double v = std::fabs(A[r * D + col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-18) return false;
        if (piv != col) {
            for (int c = 0; c < D; ++c) std::swap(A[col * D + c], A[piv * D + c]);
            std::swap(b[col], b[piv]);
        }
        double d = A[col * D + col];
        for (int r = 0; r < D; ++r) {
            if (r == col) continue;
            double f = A[r * D + col] / d;
            for (int c = col; c < D; ++c) A[r * D + c] -= f * A[col * D + c];
            b[r] -= f * b[col];
        }
    }
    for (int i = 0; i < D; ++i) out[i] = (float)(b[i] / A[i * D + i]);
    return true;
}

// Coordinate-descent assignment of one datapoint across M subspaces. codes[M] is updated
// in place; returns the final parallel-IP total P = Σ_s <x_s − c_{code_s}, u_s>, where
// u_s (dir_base) defaults to x_s (base) for non-residual AVQ or is the original vector for residual AVQ.
inline float avq_assign_one(const float* const* base, const float* const* dir_base,
                            size_t i, int M, int D_sub, int K,
                            const float* codebook, float w, uint8_t* codes, int n_rounds) {
    float P = 0.f;
    for (int s = 0; s < M; ++s) {
        const float* xs = base[s] + i * (size_t)D_sub;
        const float* us = dir_base[s] + i * (size_t)D_sub;
        const float* c  = codebook + ((size_t)s * K + codes[s]) * D_sub;
        float a = 0.f; for (int d = 0; d < D_sub; ++d) a += (xs[d] - c[d]) * us[d];
        P += a;
    }
    for (int r = 0; r < n_rounds; ++r) {
        bool changed = false;
        for (int s = 0; s < M; ++s) {
            const float* xs = base[s] + i * (size_t)D_sub;
            const float* us = dir_base[s] + i * (size_t)D_sub;
            const float* ccur = codebook + ((size_t)s * K + codes[s]) * D_sub;
            float acur = 0.f; for (int d = 0; d < D_sub; ++d) acur += (xs[d] - ccur[d]) * us[d];
            const float Pm = P - acur;
            int best = codes[s]; float bcost = std::numeric_limits<float>::max(); float bA = acur;
            for (int k = 0; k < K; ++k) {
                const float* c = codebook + ((size_t)s * K + k) * D_sub;
                float dk = 0.f, ak = 0.f;
                for (int d = 0; d < D_sub; ++d) { float df = xs[d] - c[d]; dk += df * df; ak += df * us[d]; }
                float pp = Pm + ak; float cost = dk + w * pp * pp;
                if (cost < bcost) { bcost = cost; best = k; bA = ak; }
            }
            if (best != codes[s]) changed = true;
            codes[s] = (uint8_t)best;
            P = Pm + bA;
        }
        if (!changed && r > 0) break;
    }
    return P;
}

// Anisotropic loss of one datapoint under a codebook + assignment (for diagnostics/tests).
inline double avq_point_loss(const std::vector<std::vector<float>>& sub_data, size_t i,
                             int M, int D_sub, int K, const float* codebook,
                             const uint8_t* codes, float w,
                             const std::vector<std::vector<float>>* dir_data = nullptr) {
    const auto& u_data = dir_data ? *dir_data : sub_data;
    double ssq = 0.0, P = 0.0;
    for (int s = 0; s < M; ++s) {
        const float* xs = sub_data[s].data() + i * (size_t)D_sub;
        const float* us = u_data[s].data() + i * (size_t)D_sub;
        const float* c  = codebook + ((size_t)s * K + codes[s]) * D_sub;
        double a = 0.0;
        for (int d = 0; d < D_sub; ++d) { double rr = xs[d] - c[d]; ssq += rr * rr; a += rr * us[d]; }
        P += a;
    }
    return ssq + (double)w * P * P;
}

// ---- AVQ training + full assignment -----------------------------------------------------
// sub_data[s] = [N*D_sub] transformed (BAPQ+SAQ or residual) subspace data. alive[i]!=0 → live.
// Optional dir_data provides the parallel inner-product direction (e.g., original uncentered x
// when sub_data contains residuals x - c). When null, dir_data defaults to sub_data.
// On return: codebook[M*K*D_sub], codes[N*M], normsq[N] (=Σ_s ||chosen centroid||²,
// matching gpq4_encode_sub's recon_norm_sq convention).
inline void avq_train_and_assign(
        const std::vector<std::vector<float>>& sub_data,
        size_t N, int M, int D_sub, int K, float T,
        const std::vector<char>& alive,
        std::vector<float>& codebook, std::vector<uint8_t>& codes, std::vector<float>& normsq,
        uint64_t seed = 12345ull, int train_rounds = 10, int final_rounds = 3,
        size_t max_train = 262144,
        const std::vector<std::vector<float>>* dir_data = nullptr) {
    if (M <= 0 || D_sub <= 0 || K <= 0)
        throw std::invalid_argument("avq_train_and_assign: M, D_sub, and K must be positive");
    if (N == 0) {
        codebook.assign(static_cast<size_t>(M) * K * D_sub, 0.f);
        codes.clear();
        normsq.clear();
        return;
    }
    const int d_used = M * D_sub;
    const double eta = avq_eta(d_used, T);
    const auto& u_src = dir_data ? *dir_data : sub_data;

    // Per-point excess parallel weight w_i and the list of live points.
    std::vector<float> wgt(N, 0.f);
    std::vector<uint32_t> live; live.reserve(N);
    for (size_t i = 0; i < N; ++i) {
        if (!alive[i]) continue;
        double n2 = 0.0;
        for (int s = 0; s < M; ++s) {
            const float* v = u_src[s].data() + i * (size_t)D_sub;
            for (int d = 0; d < D_sub; ++d) n2 += (double)v[d] * v[d];
        }
        if (n2 <= 1e-12) continue;
        wgt[i] = (float)((eta - 1.0) / n2);
        live.push_back((uint32_t)i);
    }

    // Warm start: per-subspace min-L2 codebook.
    rpq_train_minL2(sub_data, N, M, D_sub, K, codebook, max_train, 25);

    std::vector<const float*> base(M), dir_base(M);
    for (int s = 0; s < M; ++s) {
        base[s] = sub_data[s].data();
        dir_base[s] = u_src[s].data();
    }

    // Training subsample of live points.
    std::vector<uint32_t> tr = live;
    if (tr.size() > max_train) {
        std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ull);
        for (size_t i = 0; i < max_train; ++i) {
            size_t j = i + (rng() % (tr.size() - i));
            std::swap(tr[i], tr[j]);
        }
        tr.resize(max_train);
    }
    const size_t Tn = tr.size();

    std::vector<uint8_t> tcodes((size_t)Tn * M, 0);
    std::vector<float>   tP(Tn, 0.f);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (Tn >= 256)
#endif
    for (size_t t = 0; t < Tn; ++t)
        tP[t] = avq_assign_one(base.data(), dir_base.data(), tr[t], M, D_sub, K, codebook.data(),
                               wgt[tr[t]], &tcodes[t * M], 4);

    double prev_loss = std::numeric_limits<double>::max();
    for (int rd = 0; rd < train_rounds; ++rd) {
        // Closed-form centroid update (Thm 4.2) per subspace/cluster over the frozen
        // assignment+parallel-IP from the previous coordinate-descent pass:
        //   (Σ I + w u uᵀ) c = Σ (x + w (Pm + <x, u>) u)
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) if (M > 1)
#endif
        for (int s = 0; s < M; ++s) {
            std::vector<double> A_buf(static_cast<size_t>(D_sub) * D_sub);
            std::vector<double> b_buf(static_cast<size_t>(D_sub));
            std::vector<float>  sol_buf(static_cast<size_t>(D_sub));
            std::vector<double> Aacc((size_t)K * D_sub * D_sub, 0.0);
            std::vector<double> bacc((size_t)K * D_sub, 0.0);
            std::vector<int>    cnt(K, 0);
            for (size_t t = 0; t < Tn; ++t) {
                const uint32_t i = tr[t];
                const uint8_t kk = tcodes[t * M + s];
                const float w = wgt[i];
                const float* xs = base[s] + i * (size_t)D_sub;
                const float* us = dir_base[s] + i * (size_t)D_sub;
                const float* ccur = codebook.data() + ((size_t)s * K + kk) * D_sub;
                float acur = 0.f, ru = 0.f;
                for (int d = 0; d < D_sub; ++d) {
                    acur += (xs[d] - ccur[d]) * us[d];
                    ru   += xs[d] * us[d];
                }
                const double Pm = (double)tP[t] - (double)acur;
                double* A = Aacc.data() + (size_t)kk * D_sub * D_sub;
                double* b = bacc.data() + (size_t)kk * D_sub;
                const double ucoef = (double)w * (Pm + (double)ru);
                for (int a = 0; a < D_sub; ++a) {
                    b[a] += (double)xs[a] + ucoef * (double)us[a];
                    for (int c = 0; c < D_sub; ++c)
                        A[a * D_sub + c] += (double)w * (double)us[a] * (double)us[c];
                    A[a * D_sub + a] += 1.0;   // + I
                }
                ++cnt[kk];
            }
            for (int kk = 0; kk < K; ++kk) {
                if (cnt[kk] == 0) continue;   // keep current centroid for empty clusters
                std::memcpy(A_buf.data(), Aacc.data() + (size_t)kk * D_sub * D_sub,
                            sizeof(double) * (size_t)D_sub * D_sub);
                std::memcpy(b_buf.data(), bacc.data() + (size_t)kk * D_sub,
                            sizeof(double) * (size_t)D_sub);
                if (avq_solve(A_buf.data(), b_buf.data(), D_sub, sol_buf.data()))
                    std::copy(sol_buf.data(), sol_buf.data() + D_sub,
                              codebook.data() + ((size_t)s * K + kk) * D_sub);
            }
        }
        // Re-assign all training points and measure total loss for convergence.
        double loss = 0.0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) reduction(+:loss) if (Tn >= 256)
#endif
        for (size_t t = 0; t < Tn; ++t) {
            tP[t] = avq_assign_one(base.data(), dir_base.data(), tr[t], M, D_sub, K, codebook.data(),
                                   wgt[tr[t]], &tcodes[t * M], 4);
            loss += avq_point_loss(sub_data, tr[t], M, D_sub, K, codebook.data(),
                                   &tcodes[t * M], wgt[tr[t]], dir_data);
        }
        if (prev_loss - loss < 1e-6 * prev_loss && rd > 0) break;
        prev_loss = loss;
    }

    // Final assignment of ALL live points with the trained codebook.
    codes.assign((size_t)N * M, uint8_t(0));
    normsq.assign(N, 0.f);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 4096)
#endif
    for (size_t li = 0; li < live.size(); ++li) {
        const uint32_t i = live[li];
        uint8_t* cd = codes.data() + i * (size_t)M;
        avq_assign_one(base.data(), dir_base.data(), i, M, D_sub, K, codebook.data(), wgt[i], cd, final_rounds);
        float ns = 0.f;
        for (int s = 0; s < M; ++s) {
            const float* c = codebook.data() + ((size_t)s * K + cd[s]) * D_sub;
            for (int d = 0; d < D_sub; ++d) ns += c[d] * c[d];
        }
        normsq[i] = ns;
    }
}

} // namespace ArcFlare
