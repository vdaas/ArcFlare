// include/arcflare/PCAProjector.hpp
// Top-K PCA via full covariance matrix (D×D) and deflated power iteration eigensolver.
//
// Used optionally before SRHT to reduce input dimensionality, lowering memory and compute costs.
// Fit computes the exact D×D covariance, then extracts the top_k eigenvectors one at a time
// via power iteration with deflation (each solved eigenvector is projected out before the next).
#pragma once
#include <cstdint>
#include <vector>
#include <cmath>
#include <cassert>
#include <algorithm>
#include <cstring>
#include <random>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#include "arcflare/SIMDUtils.hpp"

namespace ArcFlare {

class PCAProjector {
public:
    // D: input dimension. top_k: number of principal components to retain.
    // seed: RNG seed for random initial vectors in power iteration.
    PCAProjector(int D, int top_k, uint64_t seed) : D_(D), top_k_(top_k), seed_(seed), fitted_(false) {
        components_.resize((size_t)top_k * D, 0.f);
        mean_.resize(D, 0.f);
        eigenvalues_.resize(top_k, 0.f);
    }

    // Compute top_k principal components from N data vectors.
    // Step 1: compute the mean and subtract it (center the data).
    // Step 2: form the D×D covariance matrix C = (1/N) · X^T X (upper triangle, then symmetrize).
    // Step 3: for each of the top_k components, run power iteration on C with deflation —
    //         subtract projections onto previously found eigenvectors to prevent collapse.
    // Convergence: stop when |λ - λ_prev| < 1e-6 · λ or after 300 iterations.
    void fit(const float* data, size_t N) {
        assert(N > (size_t)D_);

        std::fill(mean_.begin(), mean_.end(), 0.f);
        std::vector<double> mean_d(static_cast<size_t>(D_), 0.0);
#ifdef _OPENMP
        const int nt_pca = (N * static_cast<size_t>(D_) >= 65536) ? std::min(omp_get_max_threads(), 32) : 1;
#else
        const int nt_pca = 1;
#endif
        if (nt_pca > 1) {
            std::vector<std::vector<double>> tl_mean(static_cast<size_t>(nt_pca),
                                                     std::vector<double>(static_cast<size_t>(D_), 0.0));
#ifdef _OPENMP
#pragma omp parallel num_threads(nt_pca)
#endif
            {
#ifdef _OPENMP
                const int tid = omp_get_thread_num();
#pragma omp for schedule(static)
#else
                const int tid = 0;
#endif
                for (size_t i = 0; i < N; ++i) {
                    const float* row = data + i * static_cast<size_t>(D_);
                    double* m = tl_mean[static_cast<size_t>(tid)].data();
                    for (int d = 0; d < D_; ++d) m[d] += static_cast<double>(row[d]);
                }
            }
            for (int t = 0; t < nt_pca; ++t)
                for (int d = 0; d < D_; ++d) mean_d[d] += tl_mean[static_cast<size_t>(t)][d];
        } else {
            for (size_t i = 0; i < N; ++i) {
                const float* row = data + i * static_cast<size_t>(D_);
                for (int d = 0; d < D_; ++d) mean_d[d] += static_cast<double>(row[d]);
            }
        }
        for (int d = 0; d < D_; ++d) mean_[d] = static_cast<float>(mean_d[d] / static_cast<double>(N));

        // Blocked SYRK directly on row-major chunks (eliminates [D x N] transpose).
        std::vector<double> cov(static_cast<size_t>(D_) * D_, 0.0);
        constexpr size_t kChunkRows = 256;
        const size_t n_chunks = (N + kChunkRows - 1) / kChunkRows;
        std::vector<std::vector<double>> tl_cov(static_cast<size_t>(nt_pca),
                                                std::vector<double>(static_cast<size_t>(D_) * D_, 0.0));
#ifdef _OPENMP
#pragma omp parallel num_threads(nt_pca) if (nt_pca > 1)
#endif
        {
#ifdef _OPENMP
            const int tid = (nt_pca > 1) ? omp_get_thread_num() : 0;
#else
            const int tid = 0;
#endif
            double* c_local = tl_cov[static_cast<size_t>(tid)].data();
            std::vector<float> Xb(kChunkRows * static_cast<size_t>(D_));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (size_t ci = 0; ci < n_chunks; ++ci) {
                const size_t i0 = ci * kChunkRows;
                const size_t rows = std::min(kChunkRows, N - i0);
                for (size_t r = 0; r < rows; ++r) {
                    const float* src = data + (i0 + r) * static_cast<size_t>(D_);
                    float* dst = Xb.data() + r * static_cast<size_t>(D_);
                    int d = 0;
#if defined(__AVX512F__)
                    for (; d + 16 <= D_; d += 16)
                        _mm512_storeu_ps(dst + d,
                                         _mm512_sub_ps(_mm512_loadu_ps(src + d), _mm512_loadu_ps(mean_.data() + d)));
#elif defined(__AVX2__)
                    for (; d + 8 <= D_; d += 8)
                        _mm256_storeu_ps(dst + d,
                                         _mm256_sub_ps(_mm256_loadu_ps(src + d), _mm256_loadu_ps(mean_.data() + d)));
#endif
                    for (; d < D_; ++d) dst[d] = src[d] - mean_[d];
                }
                const float* xp = Xb.data();
                int a = 0;
#if defined(__AVX512F__)
                for (; a + 4 <= D_; a += 4) {
                    int b = a;
                    for (; b + 32 <= D_; b += 32) {
                        __m512 s00 = _mm512_setzero_ps(), s01 = _mm512_setzero_ps();
                        __m512 s10 = _mm512_setzero_ps(), s11 = _mm512_setzero_ps();
                        __m512 s20 = _mm512_setzero_ps(), s21 = _mm512_setzero_ps();
                        __m512 s30 = _mm512_setzero_ps(), s31 = _mm512_setzero_ps();
                        for (size_t r = 0; r < rows; ++r) {
                            const float* xr = xp + r * static_cast<size_t>(D_);
                            const __m512 vb0 = _mm512_loadu_ps(xr + b);
                            const __m512 vb1 = _mm512_loadu_ps(xr + b + 16);
                            const __m512 va0 = _mm512_set1_ps(xr[a]);
                            const __m512 va1 = _mm512_set1_ps(xr[a + 1]);
                            const __m512 va2 = _mm512_set1_ps(xr[a + 2]);
                            const __m512 va3 = _mm512_set1_ps(xr[a + 3]);
                            s00 = _mm512_fmadd_ps(va0, vb0, s00);
                            s01 = _mm512_fmadd_ps(va0, vb1, s01);
                            s10 = _mm512_fmadd_ps(va1, vb0, s10);
                            s11 = _mm512_fmadd_ps(va1, vb1, s11);
                            s20 = _mm512_fmadd_ps(va2, vb0, s20);
                            s21 = _mm512_fmadd_ps(va2, vb1, s21);
                            s30 = _mm512_fmadd_ps(va3, vb0, s30);
                            s31 = _mm512_fmadd_ps(va3, vb1, s31);
                        }
                        alignas(64) float tmp[4][32];
                        _mm512_store_ps(tmp[0], s00);
                        _mm512_store_ps(tmp[0] + 16, s01);
                        _mm512_store_ps(tmp[1], s10);
                        _mm512_store_ps(tmp[1] + 16, s11);
                        _mm512_store_ps(tmp[2], s20);
                        _mm512_store_ps(tmp[2] + 16, s21);
                        _mm512_store_ps(tmp[3], s30);
                        _mm512_store_ps(tmp[3] + 16, s31);
                        for (int ka = 0; ka < 4; ++ka) {
                            double* dst = c_local + static_cast<size_t>(a + ka) * D_;
                            const int j0 = (b == a) ? ka : 0;
                            for (int j = j0; j < 32; ++j) dst[b + j] += static_cast<double>(tmp[ka][j]);
                        }
                    }
                    for (; b + 16 <= D_; b += 16) {
                        __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                        __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
                        for (size_t r = 0; r < rows; ++r) {
                            const float* xr = xp + r * static_cast<size_t>(D_);
                            const __m512 vb = _mm512_loadu_ps(xr + b);
                            s0 = _mm512_fmadd_ps(_mm512_set1_ps(xr[a]), vb, s0);
                            s1 = _mm512_fmadd_ps(_mm512_set1_ps(xr[a + 1]), vb, s1);
                            s2 = _mm512_fmadd_ps(_mm512_set1_ps(xr[a + 2]), vb, s2);
                            s3 = _mm512_fmadd_ps(_mm512_set1_ps(xr[a + 3]), vb, s3);
                        }
                        alignas(64) float tmp[4][16];
                        _mm512_store_ps(tmp[0], s0);
                        _mm512_store_ps(tmp[1], s1);
                        _mm512_store_ps(tmp[2], s2);
                        _mm512_store_ps(tmp[3], s3);
                        for (int ka = 0; ka < 4; ++ka) {
                            double* dst = c_local + static_cast<size_t>(a + ka) * D_;
                            const int j0 = (b == a) ? ka : 0;
                            for (int j = j0; j < 16; ++j) dst[b + j] += static_cast<double>(tmp[ka][j]);
                        }
                    }
                    for (int ka = 0; ka < 4; ++ka) {
                        double* dst = c_local + static_cast<size_t>(a + ka) * D_;
                        const int b0 = std::max(b, a + ka);
                        for (int j = b0; j < D_; ++j) {
                            double acc = 0.0;
                            for (size_t r = 0; r < rows; ++r) {
                                const float* xr = xp + r * static_cast<size_t>(D_);
                                acc += static_cast<double>(xr[a + ka]) * static_cast<double>(xr[j]);
                            }
                            dst[j] += acc;
                        }
                    }
                }
#elif defined(__AVX__)
                for (; a + 4 <= D_; a += 4) {
                    int b = a;
                    for (; b + 16 <= D_; b += 16) {
                        __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
                        __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
                        __m256 s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps();
                        __m256 s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps();
                        for (size_t r = 0; r < rows; ++r) {
                            const float* xr = xp + r * static_cast<size_t>(D_);
                            const __m256 vb0 = _mm256_loadu_ps(xr + b);
                            const __m256 vb1 = _mm256_loadu_ps(xr + b + 8);
                            const __m256 va0 = _mm256_set1_ps(xr[a]);
                            const __m256 va1 = _mm256_set1_ps(xr[a + 1]);
                            const __m256 va2 = _mm256_set1_ps(xr[a + 2]);
                            const __m256 va3 = _mm256_set1_ps(xr[a + 3]);
                            s00 = af_fmadd256(va0, vb0, s00);
                            s01 = af_fmadd256(va0, vb1, s01);
                            s10 = af_fmadd256(va1, vb0, s10);
                            s11 = af_fmadd256(va1, vb1, s11);
                            s20 = af_fmadd256(va2, vb0, s20);
                            s21 = af_fmadd256(va2, vb1, s21);
                            s30 = af_fmadd256(va3, vb0, s30);
                            s31 = af_fmadd256(va3, vb1, s31);
                        }
                        alignas(32) float tmp[4][16];
                        _mm256_store_ps(tmp[0], s00);
                        _mm256_store_ps(tmp[0] + 8, s01);
                        _mm256_store_ps(tmp[1], s10);
                        _mm256_store_ps(tmp[1] + 8, s11);
                        _mm256_store_ps(tmp[2], s20);
                        _mm256_store_ps(tmp[2] + 8, s21);
                        _mm256_store_ps(tmp[3], s30);
                        _mm256_store_ps(tmp[3] + 8, s31);
                        for (int ka = 0; ka < 4; ++ka) {
                            double* dst = c_local + static_cast<size_t>(a + ka) * D_;
                            const int j0 = (b == a) ? ka : 0;
                            for (int j = j0; j < 16; ++j) dst[b + j] += static_cast<double>(tmp[ka][j]);
                        }
                    }
                    for (int ka = 0; ka < 4; ++ka) {
                        double* dst = c_local + static_cast<size_t>(a + ka) * D_;
                        const int b0 = std::max(b, a + ka);
                        for (int j = b0; j < D_; ++j) {
                            double acc = 0.0;
                            for (size_t r = 0; r < rows; ++r) {
                                const float* xr = xp + r * static_cast<size_t>(D_);
                                acc += static_cast<double>(xr[a + ka]) * static_cast<double>(xr[j]);
                            }
                            dst[j] += acc;
                        }
                    }
                }
#endif
                for (; a < D_; ++a) {
                    double* dst = c_local + static_cast<size_t>(a) * D_;
                    for (int j = a; j < D_; ++j) {
                        double acc = 0.0;
                        for (size_t r = 0; r < rows; ++r) {
                            const float* xr = xp + r * static_cast<size_t>(D_);
                            acc += static_cast<double>(xr[a]) * static_cast<double>(xr[j]);
                        }
                        dst[j] += acc;
                    }
                }
            }
        }
        const double inv_N = 1.0 / static_cast<double>(N);
        for (int t = 0; t < nt_pca; ++t) {
            const double* src = tl_cov[static_cast<size_t>(t)].data();
            for (int a = 0; a < D_; ++a)
                for (int b = a; b < D_; ++b)
                    cov[static_cast<size_t>(a) * D_ + b] += src[static_cast<size_t>(a) * D_ + b];
        }
        for (int a = 0; a < D_; ++a) {
            for (int b = a; b < D_; ++b) {
                const double c = cov[static_cast<size_t>(a) * D_ + b] * inv_N;
                cov[static_cast<size_t>(a) * D_ + b] = c;
                cov[static_cast<size_t>(b) * D_ + a] = c;
            }
        }

        std::mt19937_64 rng(seed_);
        std::vector<float> cov_f(static_cast<size_t>(D_) * D_);
        for (size_t ci = 0; ci < static_cast<size_t>(D_) * D_; ++ci) cov_f[ci] = static_cast<float>(cov[ci]);

        // Blocked simultaneous subspace iteration (OpenMP-parallel SGEMM) + Rayleigh-Ritz Jacobi eigensolver.
        const int K = top_k_;
        // Q[k * D_ + d] (row-major K x D_) and Y[k * D_ + d]
        std::vector<float> Q(static_cast<size_t>(K) * D_);
        std::vector<float> Y(static_cast<size_t>(K) * D_);
        auto mgs_orthonormalize = [&](std::vector<float>& M) {
            for (int k = 0; k < K; ++k) {
                float* vk = M.data() + static_cast<size_t>(k) * D_;
                for (int j = 0; j < k; ++j) {
                    const float* vj = M.data() + static_cast<size_t>(j) * D_;
                    const float dot = ip_f32(vk, vj, D_);
                    for (int d = 0; d < D_; ++d) vk[d] -= dot * vj[d];
                }
                const float nrm = std::sqrt(norm_sq_f32(vk, D_));
                if (nrm > 1e-12f) {
                    const float inv = 1.0f / nrm;
                    for (int d = 0; d < D_; ++d) vk[d] *= inv;
                }
            }
        };
        for (int k = 0; k < K; ++k) {
            float* qk = Q.data() + static_cast<size_t>(k) * D_;
            for (int d = 0; d < D_; ++d) qk[d] = static_cast<float>(static_cast<int>(rng() % 1000) - 500);
        }
        mgs_orthonormalize(Q);

        auto spmm_cov_Q = [&](const std::vector<float>& Qin, std::vector<float>& Yout) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt_pca) if (nt_pca > 1 && D_ >= 32)
#endif
            for (int a = 0; a < D_; ++a) {
                const float* row = cov_f.data() + static_cast<size_t>(a) * D_;
                for (int k = 0; k < K; ++k) {
                    Yout[static_cast<size_t>(k) * D_ + a] = ip_f32(row, Qin.data() + static_cast<size_t>(k) * D_, D_);
                }
            }
        };

        std::vector<float> prev_diag(K, -1.0f);
        for (int iter = 0; iter < 60; ++iter) {
            spmm_cov_Q(Q, Y);
            float max_rel = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float rq =
                    ip_f32(Q.data() + static_cast<size_t>(k) * D_, Y.data() + static_cast<size_t>(k) * D_, D_);
                if (iter > 0 && std::abs(rq) > 1e-12f) {
                    max_rel = std::max(max_rel, std::abs(rq - prev_diag[k]) / std::abs(rq));
                }
                prev_diag[k] = rq;
            }
            mgs_orthonormalize(Y);
            Q.swap(Y);
            if (iter >= 8 && max_rel < 1e-5f) break;
        }

        // Rayleigh-Ritz: H = Q * cov_f * Q^T (K x K symmetric)
        spmm_cov_Q(Q, Y);
        std::vector<double> H(static_cast<size_t>(K) * K, 0.0);
        std::vector<double> U(static_cast<size_t>(K) * K, 0.0);
        for (int i = 0; i < K; ++i) {
            U[static_cast<size_t>(i) * K + i] = 1.0;
            for (int j = i; j < K; ++j) {
                const double hij = static_cast<double>(
                    ip_f32(Q.data() + static_cast<size_t>(i) * D_, Y.data() + static_cast<size_t>(j) * D_, D_));
                H[static_cast<size_t>(i) * K + j] = hij;
                H[static_cast<size_t>(j) * K + i] = hij;
            }
        }
        // Symmetric Jacobi eigensolver on K x K matrix H
        for (int sweep = 0; sweep < 32; ++sweep) {
            double off = 0.0;
            for (int p = 0; p < K; ++p)
                for (int q = p + 1; q < K; ++q) off += std::abs(H[static_cast<size_t>(p) * K + q]);
            if (off < 1e-12) break;
            for (int p = 0; p < K; ++p) {
                for (int q = p + 1; q < K; ++q) {
                    const double hpq = H[static_cast<size_t>(p) * K + q];
                    if (std::abs(hpq) < 1e-14) continue;
                    const double hpp = H[static_cast<size_t>(p) * K + p];
                    const double hqq = H[static_cast<size_t>(q) * K + q];
                    const double tau = (hqq - hpp) / (2.0 * hpq);
                    const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                                  : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    const double c = 1.0 / std::sqrt(1.0 + t * t);
                    const double s = t * c;
                    H[static_cast<size_t>(p) * K + p] = hpp - t * hpq;
                    H[static_cast<size_t>(q) * K + q] = hqq + t * hpq;
                    H[static_cast<size_t>(p) * K + q] = 0.0;
                    H[static_cast<size_t>(q) * K + p] = 0.0;
                    for (int r = 0; r < K; ++r) {
                        if (r == p || r == q) continue;
                        const double hrp = H[static_cast<size_t>(r) * K + p];
                        const double hrq = H[static_cast<size_t>(r) * K + q];
                        const double nrp = c * hrp - s * hrq;
                        const double nrq = s * hrp + c * hrq;
                        H[static_cast<size_t>(r) * K + p] = H[static_cast<size_t>(p) * K + r] = nrp;
                        H[static_cast<size_t>(r) * K + q] = H[static_cast<size_t>(q) * K + r] = nrq;
                    }
                    for (int r = 0; r < K; ++r) {
                        const double urp = U[static_cast<size_t>(r) * K + p];
                        const double urq = U[static_cast<size_t>(r) * K + q];
                        U[static_cast<size_t>(r) * K + p] = c * urp - s * urq;
                        U[static_cast<size_t>(r) * K + q] = s * urp + c * urq;
                    }
                }
            }
        }
        std::vector<int> order(K);
        for (int k = 0; k < K; ++k) order[k] = k;
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return H[static_cast<size_t>(a) * K + a] > H[static_cast<size_t>(b) * K + b]; });
        for (int k = 0; k < K; ++k) {
            const int idx = order[k];
            eigenvalues_[k] = std::max(0.0f, static_cast<float>(H[static_cast<size_t>(idx) * K + idx]));
            float* dst = components_.data() + static_cast<size_t>(k) * D_;
            std::memset(dst, 0, static_cast<size_t>(D_) * sizeof(float));
            for (int j = 0; j < K; ++j) {
                const float ujk = static_cast<float>(U[static_cast<size_t>(j) * K + idx]);
                const float* qj = Q.data() + static_cast<size_t>(j) * D_;
                for (int d = 0; d < D_; ++d) dst[d] += ujk * qj[d];
            }
        }
        fitted_ = true;
    }

    // Project x (D-dimensional) to out (top_k-dimensional): out[k] = dot(x - mean, component_k).
    void project(const float* x, float* out) const {
        assert(fitted_);
        int k = 0;
        for (; k + 4 <= top_k_; k += 4) {
            const float* c0 = components_.data() + (k + 0) * D_;
            const float* c1 = components_.data() + (k + 1) * D_;
            const float* c2 = components_.data() + (k + 2) * D_;
            const float* c3 = components_.data() + (k + 3) * D_;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            int d = 0;
#if defined(__AVX512F__)
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(),
                   a3 = _mm512_setzero_ps();
            for (; d + 16 <= D_; d += 16) {
                const __m512 dx = _mm512_sub_ps(_mm512_loadu_ps(x + d), _mm512_loadu_ps(mean_.data() + d));
                a0 = _mm512_fmadd_ps(dx, _mm512_loadu_ps(c0 + d), a0);
                a1 = _mm512_fmadd_ps(dx, _mm512_loadu_ps(c1 + d), a1);
                a2 = _mm512_fmadd_ps(dx, _mm512_loadu_ps(c2 + d), a2);
                a3 = _mm512_fmadd_ps(dx, _mm512_loadu_ps(c3 + d), a3);
            }
            s0 = _mm512_reduce_add_ps(a0);
            s1 = _mm512_reduce_add_ps(a1);
            s2 = _mm512_reduce_add_ps(a2);
            s3 = _mm512_reduce_add_ps(a3);
#elif defined(__AVX__)
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(),
                   a3 = _mm256_setzero_ps();
            for (; d + 8 <= D_; d += 8) {
                const __m256 dx = _mm256_sub_ps(_mm256_loadu_ps(x + d), _mm256_loadu_ps(mean_.data() + d));
                a0 = af_fmadd256(dx, _mm256_loadu_ps(c0 + d), a0);
                a1 = af_fmadd256(dx, _mm256_loadu_ps(c1 + d), a1);
                a2 = af_fmadd256(dx, _mm256_loadu_ps(c2 + d), a2);
                a3 = af_fmadd256(dx, _mm256_loadu_ps(c3 + d), a3);
            }
            float s4[4];
            hsum4_ps_avx2(a0, a1, a2, a3, s4);
            s0 = s4[0];
            s1 = s4[1];
            s2 = s4[2];
            s3 = s4[3];
#endif
            for (; d < D_; ++d) {
                const float dx = x[d] - mean_[d];
                s0 += dx * c0[d];
                s1 += dx * c1[d];
                s2 += dx * c2[d];
                s3 += dx * c3[d];
            }
            out[k + 0] = s0;
            out[k + 1] = s1;
            out[k + 2] = s2;
            out[k + 3] = s3;
        }
        for (; k < top_k_; ++k) {
            const float* comp = components_.data() + k * D_;
            float dot = 0.f;
            for (int d = 0; d < D_; ++d) dot += (x[d] - mean_[d]) * comp[d];
            out[k] = dot;
        }
    }

    // Fraction of total variance explained by component k: eigenvalue[k] / sum(eigenvalues).
    float variance_ratio(int k) const {
        float total = 0.f;
        for (float v : eigenvalues_) total += v;
        return (total > 0.f) ? eigenvalues_[k] / total : 0.f;
    }

    const std::vector<float>& components() const { return components_; }
    const std::vector<float>& eigenvalues() const { return eigenvalues_; }

private:
    int D_, top_k_;
    uint64_t seed_;
    bool fitted_;
    std::vector<float> components_, mean_, eigenvalues_;
};

} // namespace ArcFlare
