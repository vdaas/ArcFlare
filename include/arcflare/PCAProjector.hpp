// include/arcflare/PCAProjector.h
// Top-K PCA via full covariance matrix (D×D) and deflated power iteration eigensolver.
//
// Used optionally before SRHT to reduce input dimensionality, lowering memory and compute costs.
// Fit computes the exact D×D covariance, then extracts the top_k eigenvectors one at a time
// via power iteration with deflation (each solved eigenvector is projected out before the next).
//
// whiten=true divides projected coordinates by sqrt(eigenvalue), making the distribution
// spherical — may improve SRHT sign quantization quality when eigenvalue spread is large.
#pragma once
#include <vector>
#include <cmath>
#include <cassert>
#include <algorithm>
#include <cstring>
#include <random>
#ifdef _OPENMP
#  include <omp.h>
#endif
#if defined(__AVX512F__) || defined(__AVX2__)
#  include <immintrin.h>
#endif

namespace ArcFlare {

class PCAProjector {
public:
    // D: input dimension. top_k: number of principal components to retain.
    // seed: RNG seed for random initial vectors in power iteration.
    // whiten: if true, divide projected output by sqrt(eigenvalue) (spherical normalization).
    PCAProjector(int D, int top_k, uint64_t seed, bool whiten = false)
        : D_(D), top_k_(top_k), seed_(seed), whiten_(whiten), fitted_(false)
    {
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
        std::vector<double> mean_d((size_t)D_, 0.0);
        for (size_t i = 0; i < N; ++i)
            for (int d = 0; d < D_; ++d)
                mean_d[d] += (double)data[i * D_ + d];
        for (int d = 0; d < D_; ++d) mean_[d] = (float)(mean_d[d] / (double)N);

        // Transpose centered data to [D_ x N] so each covariance entry cov[a,b] = dot(row_a, row_b)
        // streams sequentially across L1/L2 and parallelizes deterministically over `a`.
        std::vector<float> X_T((size_t)D_ * N);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (N * (size_t)D_ >= 65536)
#endif
        for (int64_t ii = 0; ii < (int64_t)N; ++ii) {
            const size_t i = static_cast<size_t>(ii);
            const float* src = data + i * (size_t)D_;
            for (int d = 0; d < D_; ++d)
                X_T[(size_t)d * N + i] = src[d] - mean_[d];
        }

        std::vector<double> cov((size_t)D_ * D_, 0.0);
        auto dot_f64_chunked = [](const float* a, const float* b, size_t n) -> double {
            double total = 0.0;
            constexpr size_t kChunk = 256;
            for (size_t base = 0; base < n; base += kChunk) {
                const size_t lim = std::min(n, base + kChunk);
                size_t j = base;
#if defined(__AVX512F__)
                __m512 acc0 = _mm512_setzero_ps();
                __m512 acc1 = _mm512_setzero_ps();
                for (; j + 32 <= lim; j += 32) {
                    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j),      _mm512_loadu_ps(b + j),      acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j + 16), _mm512_loadu_ps(b + j + 16), acc1);
                }
                acc0 = _mm512_add_ps(acc0, acc1);
                for (; j + 16 <= lim; j += 16)
                    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j), _mm512_loadu_ps(b + j), acc0);
                float sub = _mm512_reduce_add_ps(acc0);
                for (; j < lim; ++j) sub += a[j] * b[j];
                total += (double)sub;
#elif defined(__AVX2__) && defined(__FMA__)
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                for (; j + 16 <= lim; j += 16) {
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j),     _mm256_loadu_ps(b + j),     acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8), acc1);
                }
                acc0 = _mm256_add_ps(acc0, acc1);
                for (; j + 8 <= lim; j += 8)
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), acc0);
                __m128 lo = _mm256_castps256_ps128(acc0);
                __m128 hi = _mm256_extractf128_ps(acc0, 1);
                __m128 s = _mm_add_ps(lo, hi);
                s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                float sub = _mm_cvtss_f32(s);
                for (; j < lim; ++j) sub += a[j] * b[j];
                total += (double)sub;
#else
                double sub = 0.0;
                for (; j < lim; ++j) sub += (double)a[j] * (double)b[j];
                total += sub;
#endif
            }
            return total;
        };

        const double inv_N = 1.0 / (double)N;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 4) if ((size_t)D_ * D_ * N >= 1000000ULL)
#endif
        for (int a = 0; a < D_; ++a) {
            const float* ra = X_T.data() + (size_t)a * N;
            for (int b = a; b < D_; ++b) {
                const double c = dot_f64_chunked(ra, X_T.data() + (size_t)b * N, N) * inv_N;
                cov[(size_t)a * D_ + b] = c;
            }
        }
        for (int a = 0; a < D_; ++a)
            for (int b = a + 1; b < D_; ++b)
                cov[(size_t)b * D_ + a] = cov[(size_t)a * D_ + b];

        std::mt19937_64 rng(seed_);
        std::vector<float> v(D_), Av(D_);
        // Convert cov to float for SIMD; float precision is sufficient for power iteration.
        std::vector<float> cov_f((size_t)D_ * D_);
        for (size_t ci = 0; ci < (size_t)D_ * D_; ++ci) cov_f[ci] = (float)cov[ci];

        for (int k = 0; k < top_k_; ++k) {
            for (int d = 0; d < D_; ++d)
                v[d] = (float)((int)(rng() % 1000) - 500);
            normalize(v);

            float prev_lambda = -1.f;
            for (int iter = 0; iter < 300; ++iter) {
                // GEMV: Av = cov_f · v
#if defined(__AVX512F__)
                for (int d = 0; d < D_; ++d) {
                    const float* row = cov_f.data() + d * D_;
                    __m512 s0=_mm512_setzero_ps(), s1=_mm512_setzero_ps(),
                           s2=_mm512_setzero_ps(), s3=_mm512_setzero_ps();
                    int j = 0;
                    for (; j + 64 <= D_; j += 64) {
                        s0=_mm512_fmadd_ps(_mm512_loadu_ps(row+j+ 0),_mm512_loadu_ps(v.data()+j+ 0),s0);
                        s1=_mm512_fmadd_ps(_mm512_loadu_ps(row+j+16),_mm512_loadu_ps(v.data()+j+16),s1);
                        s2=_mm512_fmadd_ps(_mm512_loadu_ps(row+j+32),_mm512_loadu_ps(v.data()+j+32),s2);
                        s3=_mm512_fmadd_ps(_mm512_loadu_ps(row+j+48),_mm512_loadu_ps(v.data()+j+48),s3);
                    }
                    s0=_mm512_add_ps(s0,s1); s2=_mm512_add_ps(s2,s3); s0=_mm512_add_ps(s0,s2);
                    for (; j+16<=D_; j+=16) s0=_mm512_fmadd_ps(_mm512_loadu_ps(row+j),_mm512_loadu_ps(v.data()+j),s0);
                    float sv=_mm512_reduce_add_ps(s0);
                    { __m256 t8=_mm256_setzero_ps();
                      for (; j+8<=D_; j+=8) t8=_mm256_fmadd_ps(_mm256_loadu_ps(row+j),_mm256_loadu_ps(v.data()+j),t8);
                      __m128 lo=_mm256_castps256_ps128(t8),hi=_mm256_extractf128_ps(t8,1);
                      __m128 r=_mm_add_ps(lo,hi); r=_mm_add_ps(r,_mm_movehl_ps(r,r));
                      sv+=_mm_cvtss_f32(_mm_add_ss(r,_mm_shuffle_ps(r,r,1))); }
                    { __m128 t4=_mm_setzero_ps();
                      for (; j+4<=D_; j+=4) t4=_mm_fmadd_ps(_mm_loadu_ps(row+j),_mm_loadu_ps(v.data()+j),t4);
                      t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
                      sv+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
                    for (; j<D_; ++j) sv+=row[j]*v[j];
                    Av[d]=sv;
                }
#elif defined(__AVX2__) && defined(__FMA__)
                for (int d = 0; d < D_; ++d) {
                    const float* row = cov_f.data() + d * D_;
                    __m256 s0=_mm256_setzero_ps(), s1=_mm256_setzero_ps();
                    int j = 0;
                    for (; j+16<=D_; j+=16) {
                        s0=_mm256_fmadd_ps(_mm256_loadu_ps(row+j  ),_mm256_loadu_ps(v.data()+j  ),s0);
                        s1=_mm256_fmadd_ps(_mm256_loadu_ps(row+j+8),_mm256_loadu_ps(v.data()+j+8),s1);
                    }
                    s0=_mm256_add_ps(s0,s1);
                    for (; j+8<=D_; j+=8) s0=_mm256_fmadd_ps(_mm256_loadu_ps(row+j),_mm256_loadu_ps(v.data()+j),s0);
                    __m128 lo=_mm256_castps256_ps128(s0),hi=_mm256_extractf128_ps(s0,1);
                    __m128 sv=_mm_add_ps(lo,hi); sv=_mm_add_ps(sv,_mm_movehl_ps(sv,sv));
                    sv=_mm_add_ss(sv,_mm_shuffle_ps(sv,sv,1));
                    float sf=_mm_cvtss_f32(sv);
                    { __m128 t4=_mm_setzero_ps();
                      for (; j+4<=D_; j+=4) t4=_mm_fmadd_ps(_mm_loadu_ps(row+j),_mm_loadu_ps(v.data()+j),t4);
                      t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
                      sf+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
                    for (; j<D_; ++j) sf+=row[j]*v[j];
                    Av[d]=sf;
                }
#else
                for (int d = 0; d < D_; ++d) {
                    double s = 0.0;
                    for (int j = 0; j < D_; ++j) s += cov[d*D_+j] * v[j];
                    Av[d] = (float)s;
                }
#endif
                for (int j = 0; j < k; ++j) {
                    float dot = 0.f;
                    const float* ej = components_.data() + j * D_;
#if defined(__AVX512F__)
                    { __m512 a=_mm512_setzero_ps(); int d=0;
                      for (; d+16<=D_; d+=16) a=_mm512_fmadd_ps(_mm512_loadu_ps(Av.data()+d),_mm512_loadu_ps(ej+d),a);
                      dot=_mm512_reduce_add_ps(a);
                      { __m256 t8=_mm256_setzero_ps();
                        for (; d+8<=D_; d+=8) t8=_mm256_fmadd_ps(_mm256_loadu_ps(Av.data()+d),_mm256_loadu_ps(ej+d),t8);
                        __m128 lo=_mm256_castps256_ps128(t8),hi=_mm256_extractf128_ps(t8,1);
                        __m128 r=_mm_add_ps(lo,hi); r=_mm_add_ps(r,_mm_movehl_ps(r,r));
                        dot+=_mm_cvtss_f32(_mm_add_ss(r,_mm_shuffle_ps(r,r,1))); }
                      { __m128 t4=_mm_setzero_ps();
                        for (; d+4<=D_; d+=4) t4=_mm_fmadd_ps(_mm_loadu_ps(Av.data()+d),_mm_loadu_ps(ej+d),t4);
                        t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
                        dot+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
                      for (; d<D_; ++d) dot+=Av[d]*ej[d]; }
                    { __m512 vd=_mm512_set1_ps(dot); int d=0;
                      for (; d+16<=D_; d+=16)
                        _mm512_storeu_ps(Av.data()+d,_mm512_fnmadd_ps(vd,_mm512_loadu_ps(ej+d),_mm512_loadu_ps(Av.data()+d)));
                      { __m256 vd8=_mm256_set1_ps(dot);
                        for (; d+8<=D_; d+=8)
                          _mm256_storeu_ps(Av.data()+d,_mm256_fnmadd_ps(vd8,_mm256_loadu_ps(ej+d),_mm256_loadu_ps(Av.data()+d))); }
                      { __m128 vd4=_mm_set1_ps(dot);
                        for (; d+4<=D_; d+=4)
                          _mm_storeu_ps(Av.data()+d,_mm_fnmadd_ps(vd4,_mm_loadu_ps(ej+d),_mm_loadu_ps(Av.data()+d))); }
                      for (; d<D_; ++d) Av[d]-=dot*ej[d]; }
#elif defined(__AVX2__) && defined(__FMA__)
                    { __m256 a=_mm256_setzero_ps(); int d=0;
                      for (; d+8<=D_; d+=8) a=_mm256_fmadd_ps(_mm256_loadu_ps(Av.data()+d),_mm256_loadu_ps(ej+d),a);
                      __m128 lo=_mm256_castps256_ps128(a),hi=_mm256_extractf128_ps(a,1);
                      __m128 sv=_mm_add_ps(lo,hi); sv=_mm_add_ps(sv,_mm_movehl_ps(sv,sv));
                      sv=_mm_add_ss(sv,_mm_shuffle_ps(sv,sv,1)); dot=_mm_cvtss_f32(sv);
                      { __m128 t4=_mm_setzero_ps();
                        for (; d+4<=D_; d+=4) t4=_mm_fmadd_ps(_mm_loadu_ps(Av.data()+d),_mm_loadu_ps(ej+d),t4);
                        t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
                        dot+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
                      for (; d<D_; ++d) dot+=Av[d]*ej[d]; }
                    { __m256 vd=_mm256_set1_ps(dot); int d=0;
                      for (; d+8<=D_; d+=8)
                        _mm256_storeu_ps(Av.data()+d,_mm256_fnmadd_ps(vd,_mm256_loadu_ps(ej+d),_mm256_loadu_ps(Av.data()+d)));
                      { __m128 vd4=_mm_set1_ps(dot);
                        for (; d+4<=D_; d+=4)
                          _mm_storeu_ps(Av.data()+d,_mm_fnmadd_ps(vd4,_mm_loadu_ps(ej+d),_mm_loadu_ps(Av.data()+d))); }
                      for (; d<D_; ++d) Av[d]-=dot*ej[d]; }
#else
                    for (int d = 0; d < D_; ++d) dot += Av[d] * ej[d];
                    for (int d = 0; d < D_; ++d) Av[d] -= dot * ej[d];
#endif
                }
                float lambda = norm_vec(Av);
                if (lambda < 1e-12f) break;
                for (int d = 0; d < D_; ++d) v[d] = Av[d] / lambda;
                if (std::abs(lambda - prev_lambda) < 1e-6f * lambda) break;
                prev_lambda = lambda;
            }
            eigenvalues_[k] = norm_vec(Av);
            normalize(v);
            memcpy(components_.data() + k * D_, v.data(), D_ * sizeof(float));
        }
        fitted_ = true;
    }

    // Project x (D-dimensional) to out (top_k-dimensional): out[k] = dot(x - mean, component_k).
    // If whiten_ is set, each output is further divided by sqrt(eigenvalue[k]).
    void project(const float* x, float* out) const {
        assert(fitted_);
        for (int k = 0; k < top_k_; ++k) {
            const float* comp = components_.data() + k * D_;
            float dot = 0.f;
#if defined(__AVX512F__)
            { __m512 a=_mm512_setzero_ps(); int d=0;
              for (; d+16<=D_; d+=16)
                a=_mm512_fmadd_ps(_mm512_sub_ps(_mm512_loadu_ps(x+d),_mm512_loadu_ps(mean_.data()+d)),
                                  _mm512_loadu_ps(comp+d), a);
              dot=_mm512_reduce_add_ps(a);
              { __m256 t8=_mm256_setzero_ps();
                for (; d+8<=D_; d+=8)
                  t8=_mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x+d),_mm256_loadu_ps(mean_.data()+d)),
                                     _mm256_loadu_ps(comp+d),t8);
                __m128 lo=_mm256_castps256_ps128(t8),hi=_mm256_extractf128_ps(t8,1);
                __m128 r=_mm_add_ps(lo,hi); r=_mm_add_ps(r,_mm_movehl_ps(r,r));
                dot+=_mm_cvtss_f32(_mm_add_ss(r,_mm_shuffle_ps(r,r,1))); }
              { __m128 t4=_mm_setzero_ps();
                for (; d+4<=D_; d+=4)
                  t4=_mm_fmadd_ps(_mm_sub_ps(_mm_loadu_ps(x+d),_mm_loadu_ps(mean_.data()+d)),
                                  _mm_loadu_ps(comp+d),t4);
                t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
                dot+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
              for (; d<D_; ++d) dot+=(x[d]-mean_[d])*comp[d]; }
#elif defined(__AVX2__) && defined(__FMA__)
            { __m256 a=_mm256_setzero_ps(); int d=0;
              for (; d+8<=D_; d+=8)
                a=_mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x+d),_mm256_loadu_ps(mean_.data()+d)),
                                  _mm256_loadu_ps(comp+d), a);
              __m128 lo=_mm256_castps256_ps128(a),hi=_mm256_extractf128_ps(a,1);
              __m128 sv=_mm_add_ps(lo,hi); sv=_mm_add_ps(sv,_mm_movehl_ps(sv,sv));
              sv=_mm_add_ss(sv,_mm_shuffle_ps(sv,sv,1)); dot=_mm_cvtss_f32(sv);
              { __m128 t4=_mm_setzero_ps();
                for (; d+4<=D_; d+=4)
                  t4=_mm_fmadd_ps(_mm_sub_ps(_mm_loadu_ps(x+d),_mm_loadu_ps(mean_.data()+d)),
                                  _mm_loadu_ps(comp+d),t4);
                t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
                dot+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
              for (; d<D_; ++d) dot+=(x[d]-mean_[d])*comp[d]; }
#else
            for (int d = 0; d < D_; ++d) dot += (x[d] - mean_[d]) * comp[d];
#endif
            if (whiten_ && eigenvalues_[k] > 1e-10f)
                dot /= std::sqrt(eigenvalues_[k]);
            out[k] = dot;
        }
    }

    // Fraction of total variance explained by component k: eigenvalue[k] / sum(eigenvalues).
    float variance_ratio(int k) const {
        float total = 0.f;
        for (float v : eigenvalues_) total += v;
        return (total > 0.f) ? eigenvalues_[k] / total : 0.f;
    }

    int out_dim() const { return top_k_; }
    int in_dim()  const { return D_; }
    const std::vector<float>& components()   const { return components_; }
    const std::vector<float>& mean()         const { return mean_; }
    const std::vector<float>& eigenvalues()  const { return eigenvalues_; }

    // Restore a previously serialized projector state (used during index deserialization).
    void set_state(std::vector<float>&& comp, std::vector<float>&& mean,
                   std::vector<float>&& eigenvals) {
        components_  = std::move(comp);
        mean_        = std::move(mean);
        eigenvalues_ = std::move(eigenvals);
        fitted_      = true;
    }

private:
    int D_, top_k_;
    uint64_t seed_;
    bool whiten_, fitted_;
    std::vector<float> components_, mean_, eigenvalues_;

    static float norm_vec(const std::vector<float>& v) {
        float s = 0.f; for (float x : v) s += x*x; return std::sqrt(s);
    }
    static void normalize(std::vector<float>& v) {
        float n = norm_vec(v);
        if (n > 1e-10f) for (float& x : v) x /= n;
    }
};

} // namespace ArcFlare
